#!/usr/bin/env python3
"""Independent checks of the three completed whole-slide engineering graphs.

Reads true packed pixels, committed arrays and native outputs. Does not call
parent_components, support_atoms, locus_footprints or the native AP enumerator.
"""
from local_method.runtime import *
single_threads()
import argparse
import itertools
import time
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from validate_full_measurement import ap_brute


def complete(path):
    r=read(path)
    if not reusable(path,r['input']):raise ValueError('Invalid committed receipt '+str(path))
    return r


def connected_masks(n,matrix):
    adj=[sum(1<<j for j in range(n) if matrix[i,j]) for i in range(n)]
    masks=[]
    for k in (4,5,6):
        for sub in itertools.combinations(range(n),k):
            mask=sum(1<<j for j in sub);seen=1<<sub[0];front=seen
            while front:
                b=front & -front;front^=b;new=adj[b.bit_length()-1]&mask&~seen
                seen|=new;front|=new
            if seen==mask:masks.append(mask)
    return masks


def verify(row):
    root=WORK/'datasets/engineering_graphs'/row['file_id'];done=root/'ENGINEERING_COMPLETE.json'
    if not done.exists():return dict(patient_id=row['patient_id'],status='pending_measurement',passed=None)
    identity=dict(engineering_receipt_sha256=sha(done),validator_sha256=sha(__file__))
    out=WORK/'audit/graph_pilot_independent'/row['file_id']/(object_sha(identity)+'.json')
    if out.exists():return read(out)
    checks=[]
    def ck(name,passed,**details):
        checks.append(dict(name=name,passed=bool(passed),**clean(details)))
        if not passed:raise AssertionError(name)
    try:
        original=complete(done)
        for sub in ('parents','windows','measurement'):complete(root/sub/'COMPLETE.json')
        for cp in (root/'windows/chunks').glob('*.json'):complete(cp)
        frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');regions=pd.read_parquet(root/'parents/regions.parquet')
        labels=frame.final_global_state.to_numpy(int);parent=frame.region_id.to_numpy(int)
        original_labels=np.load(WORK/'datasets/local_dictionary'/row['file_id']/'labels.npy')%20
        ck('engineering_label_identity_and_no_formal_dictionary',np.array_equal(labels,original_labels) and original['scientific_results'] is False)
        contacts=pd.read_parquet(WORK/'datasets/support'/row['file_id']/'actual_patch_contacts.parquet')
        links=defaultdict(list)
        for r in contacts.itertuples():
            a,b=int(r.patch_a),int(r.patch_b)
            if labels[a]==labels[b]:links[a].append(b);links[b].append(a)
        remaining=set(range(len(frame)));components=[]
        while remaining:
            start=min(remaining);remaining.remove(start);todo=[start];component=[]
            while todo:
                a=todo.pop();component.append(a)
                for b in links[a]:
                    if b in remaining:remaining.remove(b);todo.append(b)
            components.append(tuple(sorted(component)))
        actual=[tuple(np.flatnonzero(parent==p)) for p in np.unique(parent)]
        ck('all_parents_vs_independent_contact_BFS',sorted(actual)==sorted(components),parents=len(components))
        effective=np.load(WORK/'datasets/acquisition'/row['file_id']/'effective_core_support_global_0p5um.packbits.npy',mmap_mode='r')
        expected_atoms=defaultdict(lambda:np.zeros(3,np.int64))
        for r in frame.itertuples():
            gr,gc=int(r.global_grid_row),int(r.global_grid_column)
            patch=np.unpackbits(effective[gr*224:(gr+1)*224,gc*28:(gc+1)*28],axis=1,bitorder='little')
            row_mass=patch.sum(1,dtype=np.int64);col_mass=patch.sum(0,dtype=np.int64)
            vals=np.array([row_mass.sum(),np.dot(col_mass,2*(gc*224+np.arange(224))+1),np.dot(row_mass,2*(gr*224+np.arange(224))+1)],np.int64)
            expected_atoms[int(r.region_id),(gc+1)//2,(gr+1)//2]+=vals
        atoms=pd.read_parquet(root/'measurement/atoms.parquet').sort_values('atom_id')
        actual_atoms={(int(r.region_id),int(r.cell_i),int(r.cell_j)):(int(r.area_px),int(r.x_moment2),int(r.y_moment2)) for r in atoms.itertuples()}
        ck('every_atom_vs_independent_packed_pixel_moments',set(actual_atoms)==set(expected_atoms) and all(np.array_equal(actual_atoms[k],v) for k,v in expected_atoms.items()),atoms=len(atoms))
        obs=np.load(root/'windows/observations.npy',mmap_mode='r');ww=pd.read_parquet(root/'parents/windows.parquet').to_dict('records')
        groups=defaultdict(set);numeric={}
        for r in obs:
            key=tuple(map(int,r[:5]));groups[key].add(int(r[6]));numeric[key]=int(r[5])
        coord={(w['i'],w['j']):i for i,w in enumerate(ww)};expected_loci=set()
        for key,members in groups.items():
            todo=set(members)
            while todo:
                start=min(todo);todo.remove(start);pending=[start];component=[]
                while pending:
                    wi=pending.pop();component.append(wi);i,j=ww[wi]['i'],ww[wi]['j']
                    for xy in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                        u=coord.get(xy)
                        if u in todo:todo.remove(u);pending.append(u)
                expected_loci.add((*key,numeric[key],tuple(sorted(component))))
        loci=pd.read_parquet(root/'measurement/loci.parquet')
        actual_loci={tuple(int(getattr(r,k)) for k in ['a','b','c','view','relation_code','type_numeric'])+(tuple(map(int,r.window_ordinals)),) for r in loci.itertuples()}
        ck('all_spatial_loci_memberships_vs_independent_BFS',expected_loci==actual_loci and len(actual_loci)==len(loci),loci=len(loci))
        lookup={(int(r.region_id),int(r.cell_i),int(r.cell_j)):int(r.atom_id) for r in atoms.itertuples()}
        av=atoms[['area_px','x_moment2','y_moment2']].to_numpy(np.int64);all_support=True
        for r in loci.itertuples():
            cells={(ww[int(w)]['i']+di,ww[int(w)]['j']+dj) for w in r.window_ordinals for di,dj in ((0,0),(0,1),(1,0),(1,1))}
            ids=sorted(lookup[p,i,j] for p in (r.a,r.b,r.c) if p>=0 for i,j in cells if (p,i,j) in lookup)
            all_support &= ids==list(map(int,r.atom_ids)) and np.array_equal(av[ids].sum(0),[r.footprint_area_px,r.x_moment2,r.y_moment2])
        ck('every_locus_footprint_union_and_moments',all_support)
        paths=sorted((root/'measurement/ap_windows').glob('*.npz'));total=Counter();canon_windows=0;ap_instances=0
        samples=set(np.linspace(0,len(paths)-1,min(9,len(paths))).astype(int))
        for index,path in enumerate(paths):
            complete(path.with_suffix('.json'))
            with np.load(path) as z:
                parents=z['parents'];keys=z['keys'];masks=z['masks'];rr=z['matrix']
                expected=connected_masks(len(parents),rr)
                if len(expected)!=len(masks) or set(expected)!=set(map(int,masks)):
                    raise AssertionError('Incomplete or disconnected AP subset enumeration')
                if any(int(k)>>60!=int(m).bit_count() for k,m in zip(keys,masks)):
                    raise AssertionError('AP order/mask identity mismatch')
                ss=[int(regions.set_index('region_id').loc[int(p),'final_global_state']) for p in parents]
                if index in samples and len(parents)>=4:
                    expected_keys=ap_brute(ss,rr)
                    if expected_keys!=dict(zip(map(int,masks),map(int,keys))):raise AssertionError('Independent AP canonical key mismatch')
                    canon_windows+=1
                total.update(map(int,keys));ap_instances+=len(keys)
        summary=read(root/'measurement/measurements.json')
        ck('every_AP_window_complete_connected_subset_count',ap_instances==original['AP_instances'],windows=len(paths),instances=ap_instances)
        ck('canonical_AP_keys_on_fixed_systematic_windows',True,independently_canonicalized_windows=canon_windows,total_windows=len(paths))
        ck('AP_and_coarse_count_tables_exact_reduction',dict(total)=={int(k):v for k,v in summary['AP_all_counts'].items()} and Counter(map(int,loci.type_numeric))=={int(k):v for k,v in summary['type_counts'].items()})
        result=dict(at=now(),patient_id=row['patient_id'],input=identity,checks=checks,passed=True,status='engineering_graph_independently_verified',
                    scientific_model_or_response_accepted=False,scope='complete engineering-labelled graph input; numerical key spot checks explicitly counted')
    except Exception as ex:
        result=dict(at=now(),patient_id=row['patient_id'],input=identity,checks=checks,passed=False,status='failed_isolated',error=repr(ex))
    atomic_json(out,result);return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[19] if len(allowed)>19 else allowed[-1]});os.nice(10)
    while True:
        results=[verify(r) for r in read(WORK/'locks/pilot_plan.json')['patients']]
        passed=all(r.get('passed') is True for r in results)
        atomic_json(WORK/'audit/GRAPH_PILOT_INDEPENDENT_ACCEPTANCE.json',dict(at=now(),passed=passed,patients=results,
                    full_formal_model_pipeline_passed=False,GPU_release_ready=False,purpose='engineering_only'))
        log('graph_pilot_independent_audit',verified=sum(r.get('passed') is True for r in results),failed=sum(r.get('passed') is False for r in results),pending=sum(r.get('passed') is None for r in results))
        if not args.watch or passed or any(r.get('passed') is False for r in results):break
        time.sleep(45)


if __name__=='__main__':main()
