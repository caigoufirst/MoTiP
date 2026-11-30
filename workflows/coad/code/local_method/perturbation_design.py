"""Original physical roles and four-arm masks with local training-selected IDs."""
from .runtime import *
from .query_design import motif_masks,global_masks,full_distance_oracle,Q,SEEDS
from collections import defaultdict
import itertools
import numpy as np


def triangle_roles(frame,loci):
    """PCP contact-source patches inside exact witness-cell parent support.

Returns pools for all observed AAB compositions, without outcome information.
Each entry retains the unique physical source-source edge and original locus.
"""
    state=dict(zip(frame.region_id.astype(int),frame.final_global_state.astype(int)))
    atoms_to_patches=defaultdict(list)
    for i,r in enumerate(frame.itertuples(index=False)):
        atoms_to_patches[int(r.region_id),(int(r.global_grid_column)+1)//2,(int(r.global_grid_row)+1)//2].append(i)
    pools=defaultdict(lambda:dict(role_indices=set(),locus_ids=[],relation_edges=set()))
    # Caller supplies canonical original windows, independent of target choice.
    windows=loci['windows']
    for r in loci['rows']:
        if int(r['view'])!=2 or int(r['c'])<0:continue
        ns=[int(r[k]) for k in ('a','b','c')];ss=[state[p] for p in ns]
        comp=tuple(sorted(ss));repeated=[s for s in set(ss) if ss.count(s)==2]
        if len(repeated)!=1 or len(set(ss))!=2:continue
        source=repeated[0];receiver=next(s for s in ss if s!=source)
        si=[i for i,s in enumerate(ss) if s==source];ri=ss.index(receiver)
        code=int(r['relation_code']);rr=np.zeros((3,3),np.int8)
        for (a,b),e in zip(itertools.combinations(range(3),2),[code%3,code//3%3,code//9%3]):rr[a,b]=rr[b,a]=e
        if rr[si[0],si[1]]!=2 or sorted(rr[si,ri])!=[1,2]:continue
        contact=next(i for i in si if rr[i,ri]==1);parent=ns[contact]
        cells={(int(windows[int(w)]['i'])+di,int(windows[int(w)]['j'])+dj) for w in r['window_ordinals'] for di,dj in ((0,0),(0,1),(1,0),(1,1))}
        indices={i for ci,cj in cells for i in atoms_to_patches.get((parent,ci,cj),())}
        if not indices:raise ValueError('Positive target role has no corresponding original patch support')
        if any(int(frame.final_global_state.iloc[i])!=source for i in indices):raise ValueError('Target role/source mismatch')
        p=pools[comp];p['source_state']=source;p['fixed_recipient_state']=receiver
        p['role_indices'].update(indices);p['locus_ids'].append(int(r['locus_id']));p['relation_edges'].add(tuple(sorted(ns[i] for i in si)))
    return {k:dict(v,role_indices=sorted(v['role_indices']),locus_ids=sorted(set(v['locus_ids'])),relation_edges=sorted(v['relation_edges'])) for k,v in sorted(pools.items())}


def four_arm_design(frame,assignment,target,role_indices,*,patient_id,wsi_id,dictionary_id,model_id,baseline_id):
    labels=np.asarray(assignment['labels'],int);runner=np.asarray(assignment['runner_up'],int)
    pixels=frame.effective_support_pixels.to_numpy(np.int64);parents=frame.region_id.to_numpy(int);ids=frame.patch_id.to_numpy()
    n=len(frame)
    if labels.shape!=(n,) or runner.shape!=(n,) or (pixels<=0).any():raise ValueError('Invalid original patch arrays')
    if not np.array_equal(labels,frame.final_global_state):raise ValueError('Baseline parent labels and frozen assignment differ')
    if np.any((runner<0)|(runner>=20)|(runner==labels)):raise ValueError('Invalid original runner-up')
    source=int(target['source_state']);receiver=int(target['fixed_recipient_state'])
    if source==receiver or min(source,receiver)<0 or max(source,receiver)>=20:raise ValueError('Invalid local source/receiver role')
    source_pixels=int(pixels[labels==source].sum());has_role=bool(role_indices);operable=source_pixels>0 and has_role
    identity=dict(patient_id=patient_id,wsi_id=wsi_id,dictionary_id=dictionary_id,model_id=model_id,baseline_id=baseline_id,
                  original_labels_sha256=array_sha(labels),patch_ids_sha256=array_sha(ids.astype(str)),original_source_pixels=source_pixels,
                  source_state=source,fixed_recipient_state=receiver)
    states={};aliases=[]
    def register(location,seed,mask,replacement):
        ix=np.sort(np.asarray(mask['indices'],int))
        if len(np.unique(ix))!=len(ix) or (len(ix) and (ix.min()<0 or ix.max()>=n)):raise ValueError('Invalid unique original patch mask')
        values=np.full(len(ix),receiver,np.int32) if replacement=='fixed' else runner[ix].astype(np.int32)
        if len(ix) and not np.all(labels[ix]==source):raise ValueError('Mask includes a non-source patch')
        if np.any(values==labels[ix]):raise ValueError('Selected unit makes no state change')
        area=int(pixels[ix].sum());q=float(mask['q'])
        if area!=mask['pixels'] or (source_pixels and area/source_pixels>q+1e-15):raise ValueError('Actual support exceeds original source-area budget')
        physical_identity={k:identity[k] for k in ['patient_id','wsi_id','dictionary_id','original_labels_sha256','patch_ids_sha256']}
        mid=object_sha(dict(physical_identity,indices=ix,new_labels=values))
        if mid not in states:states[mid]=dict(state_id=mid,indices=ix.tolist(),replacement_labels=values.tolist(),
            changed_pixels=area,changed_area_um2=area*.25,actual_fraction=area/source_pixels if source_pixels else None,
            original_labels_sha256=identity['original_labels_sha256'],baseline_id=baseline_id)
        status='original_source_state_absent' if source_pixels==0 else 'original_role_absent' if not has_role else 'no_action_within_budget' if not len(ix) else 'legal_nonzero'
        aliases.append(dict(patient_id=patient_id,location=location,replacement=replacement,seed=seed,q=q,state_id=mid,
                            mask_sha256=object_sha(ix.tolist()),changed_pixels=area,actual_fraction=area/source_pixels if source_pixels else None,
                            operable=operable,status=status,physical_forward_reusable=True))
    for seed in SEEDS:
        masks,_=motif_masks(labels,pixels,parents,ids,role_indices,source,wsi_id,seed)
        for mask in masks:
            ix=mask['indices']
            if len(set(parents[ix]))!=len(ix):raise AssertionError('Motif parent cap violated')
            for rule in ('fixed','next'):register('motif',seed,mask,rule)
    masks,plateaus=global_masks(labels,pixels,runner,np.asarray(assignment['gap']),source)
    for mask in masks:
        oracle=full_distance_oracle(np.asarray(assignment['squared_distances']),mask['h'],source)
        if not np.array_equal(np.flatnonzero(oracle!=labels),np.array(mask['indices'])):
            # Plateau enumeration is ordered by threshold; physical sets need
            # not be in row order. Compare actual identities, never only area.
            if set(np.flatnonzero(oracle!=labels))!=set(mask['indices']):raise AssertionError('Complete global plateau differs from full20 oracle')
        if not np.array_equal(oracle[mask['indices']],runner[mask['indices']]):raise AssertionError('Global recipient differs from original runner-up')
        for rule in ('fixed','next'):register('global',None,mask,rule)
    for location in ('motif','global'):
        relevant=[r for r in aliases if r['location']==location]
        grouped=defaultdict(list)
        for a in relevant:grouped[a['seed'],a['q']].append(a)
        if any(len(v)!=2 or v[0]['mask_sha256']!=v[1]['mask_sha256'] or v[0]['changed_pixels']!=v[1]['changed_pixels'] for v in grouped.values()):
            raise AssertionError('Two recipient rules must share the exact location mask and area')
    return dict(identity=identity,aliases=aliases,states=states,plateaus=plateaus,source_present=source_pixels>0,
                target_role_present=has_role,operable=operable,logical_queries=len(aliases),unique_physical_states=len(states),
                no_test_response_used_for_design=True,motif_max_patches_per_parent=1,global_parent_cap=None)


def persist_design(design,destination):
    out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    identity=dict(design_sha256=object_sha(design),code_sha256=sha(__file__))
    receipt=out/'COMPLETE.json'
    if reusable(receipt,identity):return read(receipt)
    if receipt.exists():raise ValueError('Existing committed design differs; preserve it and isolate')
    path=out/'design.json';atomic_json(path,design)
    result=dict(passed=True,input=identity,artifacts=[artifact(path)],at=now(),physical_forwards_computed=0,
                logical_queries=design['logical_queries'],unique_states=design['unique_physical_states'])
    atomic_json(receipt,result);return result
