"""Original R/L physical-edge controls with fold-local training calibration."""
from .runtime import *
single_threads()
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
from .query_design import hash_order
from .reusable_geometry import CachedGeometry

SEEDS=(2026102301,2026102302,2026102303,2026102304,2026102305)
GEOM=['log_area_min','log_area_max','C_degree_min','C_degree_max','P_degree_min','P_degree_max','U_degree_min','U_degree_max','minimum_boundary_gap_um']
COMP=[f'neighbor_mean_native_S{i}' for i in range(20)]+[f'neighbor_absdiff_S{i}' for i in range(20)]
COVARS=GEOM+COMP


def edge_covariates(task,geometry_directory,source_state):
    cache=CachedGeometry(task,geometry_directory);frame=cache.frame
    regions=frame.groupby('region_id',sort=True).agg(area_px=('effective_support_pixels','sum'),state=('final_global_state','first'))
    states=regions.state.to_dict();areas=(regions.area_px*.25).to_dict();degrees={k:defaultdict(set) for k in ('C','P','U')}
    profile=defaultdict(lambda:dict(codes=Counter(),minimum_distance_sq=None))
    ww=pd.read_parquet(Path(task['parent_region_dir'])/'windows.parquet')
    for w in ww.itertuples():
        g=cache.window((w.x0_px,w.y0_px,w.x1_px,w.y1_px))
        for e in g['edges']:
            a,b=e['a'],e['b'];code='0CP'.index(e['relation']);p=profile[a,b];p['codes'][code]+=1
            d=e['distance_sq'];p['minimum_distance_sq']=d if p['minimum_distance_sq'] is None else min(p['minimum_distance_sq'],d)
            for name in (e['relation'],'U'):degrees[name][a].add(b);degrees[name][b].add(a)
    hist={}
    for p in regions.index:
        v=np.bincount([int(states[q]) for q in degrees['U'][int(p)]],minlength=20).astype(float)
        if v.sum():v/=v.sum()
        hist[int(p)]=v
    rows=[]
    for (a,b),p in sorted(profile.items()):
        if p['codes'][2]==0 or states[a]!=source_state or states[b]!=source_state:continue
        v=sorted([np.log1p(areas[a]),np.log1p(areas[b])])
        for name in ('C','P','U'):v+=sorted([len(degrees[name][a]),len(degrees[name][b])])
        v+=[np.sqrt(p['minimum_distance_sq'])*.5]
        v+=list((hist[a]+hist[b])/2)+list(abs(hist[a]-hist[b]))
        rows.append(dict(patient_id=task['patient_id'],wsi_id=task['wsi_id'],edge_id=f'{task["patient_id"]}|{task["wsi_id"]}|{a}|{b}',a=a,b=b,
                          P_windows=p['codes'][2],C_windows=p['codes'][1],metadata_complete=bool(np.isfinite(v[:9]).all()),**dict(zip(COVARS,map(float,v)))))
    return pd.DataFrame(rows,columns=['patient_id','wsi_id','edge_id','a','b','P_windows','C_windows','metadata_complete',*COVARS])


def matching_scale(frames,training_ids):
    if len(frames)!=len(training_ids) or len(set(training_ids))!=len(training_ids):raise ValueError('Complete unique training matching ledger required')
    means=[];seconds=[];counts={};finite_values=[[] for _ in COVARS]
    for pid,frame in zip(training_ids,frames):
        if len(frame) and set(frame.patient_id)!={pid}:raise ValueError('Matching calibration contains a wrong patient')
        counts[pid]=len(frame)
        if not len(frame):continue
        a=frame[COVARS].to_numpy(float);means.append(np.nanmean(a,axis=0));seconds.append(np.nanmean(a*a,axis=0))
        for j in range(len(COVARS)):finite_values[j].extend(a[np.isfinite(a[:,j]),j].tolist())
    if not means:return dict(training_patient_ids=list(training_ids),per_patient_candidate_counts=counts,estimable=False,mean=None,sd=None,covariates=COVARS)
    mean=np.nanmean(means,axis=0);sd=np.sqrt(np.maximum(0,np.nanmean(seconds,axis=0)-mean*mean))
    for j,v in enumerate(finite_values):
        if len(set(v))==1:sd[j]=0.
    return dict(training_patient_ids=list(training_ids),per_patient_candidate_counts=counts,estimable=True,mean=mean,sd=sd,covariates=COVARS,
                method='patient_equal_population_mean_and_sd_of_all_original_source_source_P_pairs',outer_test_used=False)


def controls(frame,main_queries,scale,patient_id):
    records=frame.sort_values('edge_id').to_dict('records');bypair={(r['a'],r['b']):r for r in records};byid={r['edge_id']:r for r in records}
    sd=np.asarray(scale['sd'],float) if scale['estimable'] else None;arms=[];matching=[]
    def register(row,slot,**extra):
        return dict(slot=slot,status='available',edge_id=row['edge_id'],operations=[dict(a=int(row['a']),b=int(row['b']),before=2,after=0)],**extra)
    for seed in SEEDS:
        rr=[];ll=[];used=set()
        order=sorted(records,key=lambda r:(hash_order('V1.23','R-edge',seed,patient_id,r['edge_id']),r['edge_id']))
        for slot in (3,4,5):
            j=slot-3;rr.append(register(order[j],slot) if j<len(order) else dict(slot=slot,status='random_pool_exhausted',operations=[]))
        for mq in main_queries:
            slot=mq['query_slot']
            if not mq['edges']:
                ll.append(dict(slot=slot,status='shared_original_M_empty_slot',operations=[]));continue
            target=bypair.get(tuple(mq['edges'][0]))
            if target is None:raise ValueError('Original selected P edge missing from complete matching pool')
            if sd is None:
                ll.append(dict(slot=slot,status='training_match_scale_not_estimable',operations=[]));continue
            tv=np.array([target[k] for k in COVARS],float);options=[]
            if np.isfinite(tv[:9]).all():
                for r in records:
                    if r['edge_id']==target['edge_id'] or r['edge_id'] in used or r['wsi_id']!=target['wsi_id']:continue
                    rv=np.array([r[k] for k in COVARS],float)
                    if not np.array_equal(np.isnan(tv),np.isnan(rv)):continue
                    finite=np.isfinite(tv)&np.isfinite(rv);zero=(sd==0)&finite
                    if np.any(tv[zero]!=rv[zero]):continue
                    delta=np.zeros(len(sd));nz=(sd>0)&finite;delta[nz]=(rv[nz]-tv[nz])/sd[nz]
                    if np.any(abs(delta[:9])>1):continue
                    options.append((float(np.mean(delta[:9]**2)+np.mean(delta[9:]**2)),r['edge_id']))
            options.sort();top=options[:10]
            if top:
                distance,eid=min(top,key=lambda z:(hash_order('V1.23','L-edge',seed,patient_id,slot,z[1]),z[1]));used.add(eid)
                q=register(byid[eid],slot,target_edge_id=target['edge_id'],distance=distance,nearest_top_k=[e for _,e in top])
            else:q=dict(slot=slot,status='mandatory_original_metadata_missing' if not np.isfinite(tv[:9]).all() else 'no_caliper_matched_alternative',operations=[],target_edge_id=target['edge_id'])
            ll.append(q);matching.append(dict(seed=seed,slot=slot,caliper_candidates=len(options),top_k=len(top),status=q['status'],selected_edge_id=q.get('edge_id')))
        arms.extend([dict(method='R-edge',seed=seed,relation_queries=rr),dict(method='L-edge',seed=seed,relation_queries=ll)])
    return dict(arms=arms,matching=matching,seeds=SEEDS,L_supported_all_five_seeds=all(q['status'] in ('available','shared_original_M_empty_slot') for a in arms if a['method']=='L-edge' for q in a['relation_queries']),
                logical_budget=5,shared_tissue_queries=2,patient_is_unit=True,selection_uses_responses=False)
