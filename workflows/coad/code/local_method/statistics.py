"""Patient-paired, outer-fold-stratified summaries with shared bootstrap draws.

No prediction or fitting calls. Input completeness is checked before aggregation.
"""
from .runtime import *
single_threads()
import numpy as np
import pandas as pd
from .query_design import Q,SEEDS,endpoint

ARMS=('motif_fixed','motif_next','global_fixed','global_next')
ENDPOINTS=(('risk730_abs_0.001','delta_risk730',.001,True),
           ('risk730_abs_0.0005','delta_risk730',.0005,False),
           ('risk730_abs_0.002','delta_risk730',.002,False),
           ('eta_abs_0.005','delta_eta',.005,False))


def bootstrap_indices(patient_ids,folds,repeats=10000,seed=2026103002):
    ids=np.asarray(patient_ids);folds=np.asarray(folds)
    if len(ids)!=len(folds) or len(set(ids))!=len(ids) or not len(ids):raise ValueError('Unique nonempty patient sampling frame required')
    rng=np.random.RandomState(seed);blocks=[]
    for fold in sorted(set(folds)):
        ix=np.flatnonzero(folds==fold);blocks.append(ix[rng.randint(0,len(ix),(repeats,len(ix)))])
    return np.concatenate(blocks,axis=1)


def paired_interval(values,indices,confidence):
    """NA is excluded as a paired patient, never converted to a missed threshold."""
    v=np.asarray(values,float);finite=np.isfinite(v);valid=int(finite.sum())
    selected=v[indices];counts=np.isfinite(selected).sum(axis=1)
    total=np.nansum(selected,axis=1);draws=np.divide(total,counts,out=np.full(len(indices),np.nan),where=counts>0)
    kept=draws[np.isfinite(draws)]
    lo,hi=np.quantile(kept,[(1-confidence)/2,1-(1-confidence)/2],method='linear') if len(kept) else (np.nan,np.nan)
    return dict(estimate=float(v[finite].mean()) if valid else None,lower=clean(float(lo)),upper=clean(float(hi)),
                confidence=confidence,n_patients=valid,excluded_nonfinite_patients=len(v)-valid,
                bootstrap_replicates=len(indices),valid_replicates=len(kept)),draws


def ratio_interval(numerator,denominator,indices,confidence=.95):
    """Patient bootstrap of a conditional weighted distribution, not seeds."""
    n=np.asarray(numerator,float);d=np.asarray(denominator,float)
    if n.shape!=d.shape or np.any(d<0):raise ValueError('Invalid paired conditional weights')
    top=np.nansum(n[indices],axis=1);bottom=np.nansum(d[indices],axis=1)
    draws=np.divide(top,bottom,out=np.full(len(indices),np.nan),where=bottom>0);valid=draws[np.isfinite(draws)]
    lo,hi=np.quantile(valid,[(1-confidence)/2,1-(1-confidence)/2],method='linear') if len(valid) else (np.nan,np.nan)
    return dict(estimate=float(np.nansum(n)/np.nansum(d)) if np.nansum(d)>0 else None,lower=clean(float(lo)),upper=clean(float(hi)),confidence=confidence,
                contributing_patients=int((d>0).sum()),weighted_paths=float(np.nansum(d)),bootstrap_replicates=len(indices),valid_replicates=len(valid)),draws


def summarize(curves,patients,indices,*,primary_family=True):
    """All included patients remain in the input; eligibility is explicit.

    For target-absent patients callers provide protocol NA paths and a coverage
    flag, retaining their count. This function does not turn absence into a hit.
    """
    required={'patient_id','arm','seed','q','state_id','actual_fraction','delta_risk730','delta_eta'}
    if not required.issubset(curves):raise ValueError('Query curve schema incomplete')
    if curves.duplicated(['patient_id','arm','seed','q']).any():raise ValueError('Duplicate charged query alias')
    ids=patients.patient_id.astype(str).tolist()
    if set(curves.patient_id)!=set(ids):raise ValueError('Missing patient query paths')
    paths=[]
    for pid in ids:
        for arm in ARMS:
            seeds=SEEDS if arm.startswith('motif') else (-1,)
            for seed in seeds:
                g=curves[curves.patient_id.eq(pid)&curves.arm.eq(arm)&curves.seed.eq(seed)]
                if sorted(g.q)!=list(Q):raise ValueError(f'Incomplete five-query path: {pid}/{arm}/{seed}')
                for eid,field,threshold,primary in ENDPOINTS:
                    paths.append(dict(patient_id=pid,arm=arm,seed=seed,endpoint=eid,**endpoint(g.to_dict('records'),threshold,field)))
    paths=pd.DataFrame(paths);p=[]
    for (pid,arm,eid),g in paths.groupby(['patient_id','arm','endpoint'],sort=True):
        complete=g.E.notna().all()
        p.append(dict(patient_id=pid,arm=arm,endpoint=eid,E=float(g.E.mean()) if complete else np.nan,
            hit_fraction=float(g.hit.astype(float).mean()) if complete else np.nan,seed_paths=len(g),complete=complete,
            path_statuses='|'.join(sorted(set(g.status)))))
    pat=pd.DataFrame(p);contrasts=[];intervals=[];draws={};byfold=[]
    foldmap=patients.set_index('patient_id').fold.to_dict()
    for eid,field,threshold,primary in ENDPOINTS:
        d=pat[pat.endpoint.eq(eid)].pivot(index='patient_id',columns='arm',values='E').loc[ids]
        mf,mn,gf,gn=[d[a].to_numpy(float) for a in ARMS]
        values={'location_fixed':mf-gf,'location_next':mn-gn,'recipient_motif':mf-mn,
                'recipient_global':gf-gn,'interaction':(mf-gf)-(mn-gn),'strategy':mf-gn}
        for name,v in values.items():
            isprimary=primary_family and primary and name in ('location_fixed','location_next');level=.975 if isprimary else .95
            ci,boot=paired_interval(v,indices,level);intervals.append(dict(endpoint=eid,contrast=name,role='co_primary' if isprimary else 'secondary_descriptive',**ci))
            draws[eid+'|'+name]=boot
            contrasts.extend(dict(patient_id=pid,fold=foldmap[pid],endpoint=eid,contrast=name,value=clean(float(a))) for pid,a in zip(ids,v))
            for fold in sorted(set(foldmap.values())):
                x=v[np.array([foldmap[pid]==fold for pid in ids])];x=x[np.isfinite(x)]
                byfold.append(dict(endpoint=eid,contrast=name,fold=fold,n_patients=len(x),estimate=float(x.mean()) if len(x) else None))
    # Preserve original conditional distribution over hit paths (M seed weight 1/3).
    pair=[]
    lookup={(r.patient_id,r.arm,r.seed,r.endpoint):r for r in paths.itertuples()}
    for eid,_,_,_ in ENDPOINTS:
        for rule in ('fixed','next'):
            for pid in ids:
                w=lookup[pid,'global_'+rule,-1,eid]
                for seed in SEEDS:
                    m=lookup[pid,'motif_'+rule,seed,eid]
                    missing=pd.isna(m.hit) or pd.isna(w.hit)
                    if missing:
                        status={m.status,w.status}
                        category='not_applicable' if 'not_applicable_original_target_absent' in status else 'endpoint_not_estimable' if 'endpoint_not_estimable_730_day_support' in status else 'technical_missing'
                    else:category='both_hit' if m.hit and w.hit else 'M_only' if m.hit else 'W_only' if w.hit else 'neither_hit'
                    pair.append(dict(patient_id=pid,fold=foldmap[pid],endpoint=eid,rule=rule,seed=seed,weight=1/3,category=category,
                        area_difference=float(m.a_star-w.a_star) if category=='both_hit' else np.nan))
    hit_intervals=[];conditional=[];pair=pd.DataFrame(pair)
    for eid,_,_,_ in ENDPOINTS:
        for arm in ARMS:
            v=pat[pat.endpoint.eq(eid)&pat.arm.eq(arm)].set_index('patient_id').loc[ids,'hit_fraction'].to_numpy(float)
            ci,boot=paired_interval(v,indices,.95);hit_intervals.append(dict(endpoint=eid,arm=arm,**ci));draws[eid+'|hit_'+arm]=boot
        for rule in ('fixed','next'):
            d=pair[pair.endpoint.eq(eid)&pair.rule.eq(rule)];n=[];den=[]
            for pid in ids:
                h=d[d.patient_id.eq(pid)&d.category.eq('both_hit')];n.append(float((h.area_difference*h.weight).sum()));den.append(float(h.weight.sum()))
            ci,boot=ratio_interval(n,den,indices,.95);conditional.append(dict(endpoint=eid,rule=rule,conditioning='both_paths_attain',**ci));draws[eid+'|conditional_area_'+rule]=boot
    return dict(paths=paths,patient_arms=pat,patient_contrasts=pd.DataFrame(contrasts),intervals=pd.DataFrame(intervals),
                fold_directions=pd.DataFrame(byfold),paired_hit_paths=pair,bootstrap_draws=draws,
                hit_rate_intervals=pd.DataFrame(hit_intervals),conditional_area_intervals=pd.DataFrame(conditional))
