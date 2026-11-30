"""Original-only tissue masks, physical relation overrides and query identities.

Scientific definitions follow identification_efficiency/design.py, with states
provided by the corresponding training candidate. No response enters a plan.
"""
from collections import Counter,defaultdict
from copy import copy
import hashlib,itertools
import numpy as np
from algorithms.graph_primitives import ah,feature_hash,compare_features
from discovery import context_type
from endpoints import allowed

CONTEXTS=['PCC','PCP','PPP','0CC','0CP','0PP']

def order(*parts):return hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()

def physical_edges(graph,code=2,source=None):
    edges=set()
    for w,nodes in graph.nodes.items():
        a,b=np.nonzero(np.triu(graph.matrices[w]==code,1))
        for i,j in zip(a,b):
            x,y=map(int,(nodes[i],nodes[j]))
            if source is None or graph.states[x]==graph.states[y]==source:edges.add((x,y))
    return sorted(edges)

def auxiliary(graph):
    """Response factors saved for training calibration, never a fitted feature."""
    pairs=physical_edges(graph,2);counts=np.zeros(20,np.int64)
    for a,b in pairs:
        if graph.states[a]==graph.states[b]:counts[graph.states[a]]+=1
    return dict(state_area_pixels=np.bincount(graph.labels,weights=graph.src.pixels,minlength=20).astype(np.int64),
                same_state_P_pair_counts=counts)

def factors(features,source,recipient):
    counts=Counter()
    for key,n in features['type_counts'].items():
        context=context_type(key,source,recipient)
        if context:counts[context]+=n
    area=features['state_area_pixels'];total=int(area.sum())
    return np.array([area[source]/total,features['same_state_P_pair_counts'][source]/features['D_area_mm2'],
        (counts['PCP']-counts['PCC'])/(1+sum(counts.values()))],float)

def motif_memberships(graph,source,recipient):
    members=defaultdict(set);edges={c:set() for c in CONTEXTS[:3]};coverage=defaultdict(Counter)
    for r in graph.base_loci:
        context=context_type(r[5],source,recipient)
        if context not in edges:continue
        ss=tuple(int(p) for p in r[:3] if graph.states[p]==source);assert len(ss)==2
        pair=tuple(sorted(ss));edges[context].add(pair);coverage[pair][context]+=1
        if context!='PCP':continue
        other=next(p for p in r[:3] if graph.states[p]==recipient);w=r[6][0]
        pos={int(p):i for i,p in enumerate(graph.nodes[w])};rr=graph.matrices[w]
        targets=[p for p in ss if rr[pos[p],pos[other]]==1];assert len(targets)==1
        parent=targets[0]
        members[parent].update(p for p in graph.unit_support(r) if graph.patch_parent[p]==parent)
    return dict(members),edges,coverage

def global_platforms(labels,runner,d2,pixels,source,budgets):
    """Whole distance plateaus with original exact floating-boundary rule."""
    ii=np.arange(len(labels));gap=d2[ii,runner]-d2[ii,labels]
    assert np.all(gap>=0) and np.array_equal(np.argmin(d2,axis=1),labels)
    steps=defaultdict(list);total=int(pixels[labels==source].sum())
    for i in np.flatnonzero(labels==source):
        h=float(gap[i]) if runner[i]<source else float(np.nextafter(gap[i],np.inf))
        if h==0:h=float(np.nextafter(0.,np.inf))
        steps[h].append(int(i))
    cumulative=0;table=[dict(h=0.,h_hex=0..hex(),pixels=0,added=[])]
    for h,indices in sorted(steps.items()):
        cumulative+=int(pixels[indices].sum());table.append(dict(h=h,h_hex=h.hex(),pixels=cumulative,added=indices))
    choices=[]
    for q in budgets:
        best=max((r for r in table if allowed(r['pixels'],total,q)),key=lambda r:(r['pixels'],-r['h']));h=best['h']
        changed=(labels==source)&((h>gap)|((h==gap)&(runner<source))) if h>0 else np.zeros(len(labels),bool)
        expected=labels.copy();expected[changed]=runner[changed]
        centered=d2-d2.min(1)[:,None];centered[:,source]+=h;oracle=centered.argmin(1)
        assert np.array_equal(expected,oracle),'gap_vs_independent_all20_argmin'
        indices=np.flatnonzero(changed).tolist();assert int(pixels[indices].sum())==best['pixels']
        choices.append(dict(q=q,indices=indices,h=h,h_hex=h.hex(),changed_pixels=best['pixels'],complete_plateau=True))
    return choices,table

def plan(graph,runner,d2,primary,protocol,wsi):
    patient=graph.patient;labels=graph.labels;pixels=graph.src.pixels;states={};aliases=[]
    base_id=order('original',patient,wsi,graph.graph_hash,ah(labels));baseline='baseline_'+base_id
    states[baseline]=dict(state_id=baseline,kind='baseline',indices=[],before=[],after=[])
    result=dict(patient_id=patient,wsi_id=wsi,baseline_state_id=baseline,original_graph_hash=graph.graph_hash,
        original_labels_hash=ah(labels),states=states,area_aliases=aliases,queries={},responses_used=False,
        candidate=primary,status='no_training_candidate' if primary is None else 'pending')
    if primary is None:
        result['eligible']=False
        for location,to,seed,q in itertools.product(['motif','global'],['fixed','next'],protocol['editing']['seeds'],protocol['editing']['q_budgets']):
            aliases.append(dict(location=location,recipient=to,seed=seed,q=q,state_id=None,changed_pixels=None,actual_fraction=None,status='no_training_candidate'))
        result['queries']={m:[dict(slot=i,state_id=None,status='no_training_candidate') for i in range(1,6)] for m in ['M-ID','W-ID']}
        return result
    source=primary['source_state'];recipient=primary['recipient_state'];members,edges,coverage=motif_memberships(graph,source,recipient)
    total=int(pixels[labels==source].sum());eligible=bool(total and members)
    result.update(source_pixels=total,source_state=source,recipient_state=recipient,eligible=eligible,
        target_parents=len(members),status='eligible' if eligible else 'original_target_absent',parent_orders=[],global_platforms=[])
    def register_tissue(indices,to):
        indices=np.sort(np.asarray(indices,int));assert len(np.unique(indices))==len(indices)
        after=np.full(len(indices),recipient,np.int32) if to=='fixed' else runner[indices]
        assert np.all(labels[indices]==source) and np.all(after!=source)
        sid=baseline if not len(indices) else 'tissue_'+order(base_id,ah(indices),ah(after))
        states.setdefault(sid,dict(state_id=sid,kind='tissue',indices=indices.tolist(),before=labels[indices].tolist(),after=after.tolist()))
        return sid
    if eligible:
        for seed in protocol['editing']['seeds']:
            sequence=[]
            for parent,indices in sorted(members.items()):
                units=sorted(indices,key=lambda i:order('V1.21','patch',seed,wsi,parent,graph.src.ids[i]))
                first=next((i for i in units if allowed(int(pixels[i]),total,.025)),None)
                if first is not None:sequence.append((parent,int(first)))
            sequence.sort(key=lambda z:order('V1.21','parent',seed,wsi,z[0]))
            result['parent_orders'].append(dict(seed=seed,parent_patch_sequence=sequence))
            for q in protocol['editing']['q_budgets']:
                indices=[];area=0
                for parent,i in sequence:
                    if not allowed(area+int(pixels[i]),total,q):break
                    indices.append(i);area+=int(pixels[i])
                for to in ['fixed','next']:
                    aliases.append(dict(location='motif',recipient=to,seed=seed,q=q,state_id=register_tissue(indices,to),
                        changed_pixels=area,actual_fraction=area/total,status='legal_nonzero' if area else 'no_action_within_budget'))
        choices,table=global_platforms(labels,runner,d2,pixels,source,protocol['editing']['q_budgets']);result['global_platforms']=table
        for r in choices:
            for seed in protocol['editing']['seeds']:
                for to in ['fixed','next']:
                    aliases.append(dict(location='global',recipient=to,seed=seed,q=r['q'],state_id=register_tissue(r['indices'],to),
                        changed_pixels=r['changed_pixels'],actual_fraction=r['changed_pixels']/total,h_hex=r['h_hex'],
                        status='legal_nonzero' if r['indices'] else 'no_action_within_budget'))
        seed=protocol['editing']['seeds'][0]
        def query_area(location,to,q,slot):
            r=next(r for r in aliases if r['location']==location and r['recipient']==to and r['seed']==seed and r['q']==q)
            return dict(slot=slot,state_id=r['state_id'],status=r['status'],operator='tissue',q=q)
        result['queries']['W-ID']=[query_area('global','next',q,i+1) for i,q in enumerate(protocol['editing']['q_budgets'])]
        result['queries']['M-ID']=[query_area('motif','fixed',q,i+1) for i,q in enumerate([.005,.025])]
        for slot,context in enumerate(['PCP','PCC','PPP'],3):
            if not edges[context]:
                result['queries']['M-ID'].append(dict(slot=slot,state_id=None,status='original_background_absent',context=context));continue
            edge=min(edges[context],key=lambda p:order('V1.21','edge','G_TRI_'+context+'_OPEN',patient,wsi,*p))
            sid=register_relation(result,graph,[(edge,2,0)])
            result['queries']['M-ID'].append(dict(slot=slot,state_id=sid,status='available',context=context,edge=list(edge),
                multi_background_exposure=dict(coverage[edge]),selection='fixed_hash_first_legal_original_physical_edge'))
    else:
        for location,to,seed,q in itertools.product(['motif','global'],['fixed','next'],protocol['editing']['seeds'],protocol['editing']['q_budgets']):
            aliases.append(dict(location=location,recipient=to,seed=seed,q=q,state_id=None,changed_pixels=None,actual_fraction=None,status='original_target_absent'))
        for method in ['M-ID','W-ID']:result['queries'][method]=[dict(slot=i,state_id=None,status='original_target_absent') for i in range(1,6)]
    return result

def register_relation(plan,graph,edits):
    """An intervention names physical parent pairs and every eligible window."""
    deltas=[]
    for edge,before,after in edits:
        a,b=sorted(map(int,edge));assert before!=after
        for w,nodes in graph.nodes.items():
            pos={int(p):i for i,p in enumerate(nodes)}
            if a in pos and b in pos and graph.matrices[w][pos[a],pos[b]]==before:
                deltas.append((int(w),a,b,int(before),int(after)))
    deltas=sorted(set(deltas));assert deltas,'registered relation has no original eligible window'
    sid='relation_'+order(plan['baseline_state_id'],repr(deltas))
    plan['states'].setdefault(sid,dict(state_id=sid,kind='relation',window_edge_deltas=deltas,
        physical_edges=[dict(edge=list(edge),before=before,after=after) for edge,before,after in edits]))
    return sid

def relation_rebuild(base,deltas,restore=False):
    """Re-enumerate all changed windows, then recompute all spatial loci/inputs.

    A restoration applies the saved before-values to the edited graph. It is
    not a return of the old baseline object or a copy of baseline features.
    """
    graph=copy(base);graph.matrices=dict(base.matrices);graph.support_cache={};changed=set()
    for w,a,b,before,after in deltas:
        if w not in changed:graph.matrices[w]=base.matrices[w].copy();changed.add(w)
        pos={int(p):i for i,p in enumerate(graph.nodes[w])};i,j=pos[a],pos[b]
        expected,target=(after,before) if restore else (before,after)
        assert graph.matrices[w][i,j]==expected
        graph.matrices[w][i,j]=graph.matrices[w][j,i]=target
    graph.base_obs=dict(base.base_obs);graph.base_ap=dict(base.base_ap)
    for w in sorted(changed):
        graph.base_obs[w]=graph.enumerate23(w,graph.matrices[w]);graph.base_ap[w]=graph.ap(w,graph.matrices[w])
    graph.base_groups=graph.groups(graph.base_obs.values());graph.base_loci=graph.loci(graph.base_groups)
    graph.base_features=graph.summarize(graph.base_loci,graph.base_ap)
    ap=Counter()
    for keys,_ in graph.base_ap.values():ap.update(map(int,np.unique(keys)))
    graph.base_features.update(D_area_mm2=base.base_features['D_area_mm2'],AP_nwindows=base.base_features['AP_nwindows'],AP_window_counts=dict(ap),**auxiliary(graph))
    graph.input_hash=feature_hash(graph.base_features);graph.graph_hash=graph.canonical_graph_hash()
    return graph

def execute(base,state):
    kind=state['kind']
    if kind=='relation':
        edited=relation_rebuild(base,state['window_edge_deltas']);restored=relation_rebuild(edited,state['window_edge_deltas'],restore=True)
    else:
        labels=base.labels.copy();ii=state['indices'];assert np.array_equal(labels[ii],state['before'])
        labels[ii]=state['after'];edited=base.src.rebuild(labels,state['state_id']);labels[ii]=state['before']
        restored=base.src.rebuild(labels,'actual_restore_'+state['state_id'])
        edited.base_features.update(**auxiliary(edited));restored.base_features.update(**auxiliary(restored))
        edited.input_hash=feature_hash(edited.base_features);restored.input_hash=feature_hash(restored.base_features)
    compare_features(base.base_features,restored.base_features)
    assert restored.graph_hash==base.graph_hash and restored.canonical_loci()==base.canonical_loci()
    return edited,dict(passed=True,real_restore=True,restored_graph_hash=restored.graph_hash,restored_input_hash=restored.input_hash,
        original_graph_hash=base.graph_hash,original_input_hash=base.input_hash,edited_input_hash=edited.input_hash)

def same_instance(plan,graph,primary,wsi):
    """Original PCC instance; X: same-source P->0, Z: one fixed C->P."""
    if primary is None:return dict(status='no_training_candidate')
    source=primary['source_state'];recipient=primary['recipient_state'];candidates=[]
    for locus in graph.base_loci:
        if context_type(locus[5],source,recipient)!='PCC':continue
        ss=sorted((p for p in locus[:3] if graph.states[p]==source),key=lambda p:graph.parent_identity[p]);other=next(p for p in locus[:3] if graph.states[p]==recipient)
        nodes=(*ss,other);identity='|'.join(graph.parent_identity[p] for p in nodes)+'|'+str(tuple(locus[6]))
        key=order('OPT4_PCC',graph.patient,wsi,identity);candidates.append((key,locus,nodes,identity))
    if not candidates:return dict(status='original_PCC_absent')
    _,locus,(a,b,c),identity=min(candidates,key=lambda z:z[0])
    witness=min(locus[6],key=lambda w:order('OPT_witness',graph.patient,wsi,str((graph.windows[w]['i'],graph.windows[w]['j']))))
    x=((a,b),2,0);z=((b,c),1,2)
    states={'00':plan['baseline_state_id'],'10':register_relation(plan,graph,[x]),'01':register_relation(plan,graph,[z]),'11':register_relation(plan,graph,[x,z])}
    return dict(status='available',nodes=[int(a),int(b),int(c)],parent_identities=[graph.parent_identity[p] for p in [a,b,c]],
        original_locus_type=int(locus[5]),locus_windows=list(locus[6]),support_pixels=int(locus[7]),identity=identity,
        support_patch_ids=[str(graph.src.ids[p]) for p in graph.unit_support(locus)],witness_window=int(witness),
        states=states,expected_contexts={'00':'PCC','10':'0CC','01':'PCP','11':'0CP'})
