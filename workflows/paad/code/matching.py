"""Same-permission random and original-metadata-matched physical edge queries."""
from collections import defaultdict,Counter
import warnings
import numpy as np
from operators import physical_edges,register_relation,order

GEOMETRY=['log_area_min','log_area_max','C_degree_min','C_degree_max','P_degree_min','P_degree_max','U_degree_min','U_degree_max','min_gap_um']
COVARIATES=GEOMETRY+[f'neighbor_mean_{i}' for i in range(20)]+[f'neighbor_abs_difference_{i}' for i in range(20)]
SEEDS=list(range(2026102301,2026102306))

def covariates(graph,source,wsi):
    degrees={k:defaultdict(set) for k in ['C','P','U']};profile=defaultdict(list)
    for w,a,b,code,length,distance in graph.geometry_rows:
        profile[(a,b)].append((int(code),int(distance)))
        if code:
            name='CP'[code-1];degrees[name][a].add(b);degrees[name][b].add(a)
            degrees['U'][a].add(b);degrees['U'][b].add(a)
    hist={}
    for p in range(graph.np):
        v=np.bincount([graph.states[q] for q in degrees['U'][p]],minlength=20).astype(float)
        if v.sum():v/=v.sum()
        hist[p]=v
    rows=[]
    for a,b in physical_edges(graph,2,source):
        if graph.states[a]!=graph.states[b]:continue
        ds=[d for code,d in profile[(a,b)] if d>=0];gap=np.sqrt(min(ds))*.5 if ds else np.nan
        v=sorted(np.log1p(graph.parent_area[[a,b]]).tolist())
        for name in ['C','P','U']:v+=sorted([len(degrees[name][a]),len(degrees[name][b])])
        v+=[float(gap)];v+=list((hist[a]+hist[b])/2)+list(abs(hist[a]-hist[b]));assert len(v)==49
        rows.append(dict(patient_id=graph.patient,wsi_id=wsi,source_state=int(graph.states[a]),edge=[a,b],edge_id=f'{graph.patient}|{wsi}|{a}|{b}',values=v,
            windows=len(profile[(a,b)]),codes=dict(Counter(code for code,d in profile[(a,b)]))))
    return rows

def scale_fit(training_rows,training_ids):
    means=[];seconds=[];allvalues=[];counts={}
    for p in sorted(training_ids):
        rows=training_rows.get(p,[]);counts[p]=len(rows)
        if not rows:continue
        a=np.array([r['values'] for r in rows]);allvalues.append(a)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);means.append(np.nanmean(a,axis=0));seconds.append(np.nanmean(a*a,axis=0))
    if not means:return dict(status='no_training_candidate_edges',mean=np.full(49,np.nan),sd=np.full(49,np.nan),training_ids=sorted(training_ids),counts=counts,covariates=COVARIATES)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);mean=np.nanmean(means,axis=0);sd=np.sqrt(np.maximum(0,np.nanmean(seconds,axis=0)-mean*mean))
    a=np.concatenate(allvalues)
    for j in range(49):
        vals=np.unique(a[np.isfinite(a[:,j]),j])
        if len(vals)==1:sd[j]=0.
    return dict(status='available',mean=mean,sd=sd,training_ids=sorted(training_ids),counts=counts,covariates=COVARIATES,
        method='patient_equal_population_moments_of_all_original_source_source_P_pairs')

def extend(plan,graph,rows,scale):
    if not plan.get('eligible'):return dict(L_supported=False,status='original_target_absent',matching=[],arms=[])
    sd=np.asarray(scale['sd'],float);patient=graph.patient;bypair={tuple(r['edge']):r for r in rows};byid={r['edge_id']:r for r in rows}
    original=plan['queries']['M-ID'];arms=[];matching=[];failures=[]
    def register(row,slot,**extra):
        sid=register_relation(plan,graph,[(row['edge'],2,0)])
        return dict(slot=slot,state_id=sid,status='available',edge=row['edge'],edge_id=row['edge_id'],**extra)
    for seed in SEEDS:
        pool=sorted(rows,key=lambda r:(order('V1.23','R-edge',seed,patient,r['edge_id']),r['edge_id']))
        rr=[dict(q) for q in original[:2]]
        for j in range(3):rr.append(register(pool[j],j+3) if j<len(pool) else dict(slot=j+3,state_id=None,status='random_pool_exhausted'))
        arms.append(dict(method='R-edge',seed=seed,queries=rr))
        ll=[dict(q) for q in original[:2]];used=set()
        for target in original[2:]:
            slot=target['slot']
            if not target.get('state_id'):
                ll.append(dict(slot=slot,state_id=None,status='shared_original_M_empty_slot'));continue
            t=bypair[tuple(target['edge'])];tv=np.asarray(t['values'],float);options=[]
            if np.isfinite(tv[:9]).all() and np.isfinite(sd[:9]).all():
                for row in rows:
                    if row['edge_id']==t['edge_id'] or row['edge_id'] in used or row['wsi_id']!=t['wsi_id']:continue
                    rv=np.asarray(row['values'],float)
                    if not np.array_equal(np.isnan(tv),np.isnan(rv)):continue
                    finite=np.isfinite(tv)&np.isfinite(rv);zero=(sd==0)&finite
                    if np.any(tv[zero]!=rv[zero]) or np.any(finite&~np.isfinite(sd)):continue
                    delta=np.zeros(49);nz=(sd>0)&finite;delta[nz]=(rv[nz]-tv[nz])/sd[nz]
                    if np.any(abs(delta[:9])>1):continue
                    distance=float(np.mean(delta[:9]**2)+np.mean(delta[9:]**2));options.append((distance,row['edge_id']))
            options.sort();top=options[:10]
            if top:
                distance,eid=min(top,key=lambda z:(order('V1.23','L-edge',seed,patient,slot,z[1]),z[1]));used.add(eid)
                ll.append(register(byid[eid],slot,target_edge_id=t['edge_id'],distance=distance,nearest_top_k=[e for d,e in top]));status='available'
            else:
                status='mandatory_original_metadata_missing' if not np.isfinite(tv[:9]).all() else 'training_scale_unavailable' if not np.isfinite(sd[:9]).all() else 'no_caliper_matched_alternative'
                ll.append(dict(slot=slot,state_id=None,status=status,target_edge_id=t['edge_id']));failures.append(dict(seed=seed,slot=slot,reason=status))
            matching.append(dict(seed=seed,slot=slot,target_edge_id=t['edge_id'],caliper_candidates=len(options),top_k=len(top),status=status,
                selected_edge_id=ll[-1].get('edge_id'),distance=ll[-1].get('distance')))
        arms.append(dict(method='L-edge',seed=seed,queries=ll))
    return dict(L_supported=not failures,status='available' if not failures else 'matching_unavailable',failures=failures,arms=arms,matching=matching,
        candidate_edges=len(rows),seeds=SEEDS,matching_responses_used=False)
