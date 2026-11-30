"""Observed-area endpoints and fold-stratified patient-paired uncertainty."""
from fractions import Fraction
import numpy as np

def allowed(pixels,total,q):
    f=Fraction(str(q));return int(pixels)*f.denominator<=int(total)*f.numerator

def path_endpoint(points,field,threshold,qmax=.025):
    if any(p.get('status') in ('no_target','no_training_candidate','original_target_absent') for p in points):
        return dict(status='NA_not_operable',efficiency=None,attained=None,a_star=None)
    if len(points)!=5 or any(p.get('technical_failure') or p.get(field) is None or not np.isfinite(p[field]) for p in points):
        return dict(status='NA_technical_incomplete',efficiency=None,attained=None,a_star=None)
    if any(not 0<=p['actual_fraction']<=qmax for p in points):raise ValueError('Actual area outside locked budget')
    hits=[p for p in points if abs(p[field])>=threshold]
    if not hits:return dict(status='complete_nonattainment',efficiency=0.,attained=False,a_star=None)
    chosen=min(hits,key=lambda p:(p['actual_fraction'],p['q'],p['state_id']))
    a=chosen['actual_fraction']
    return dict(status='complete_attainment',efficiency=1-a/qmax,attained=True,a_star=a,state_id=chosen['state_id'])

def bootstrap_indices(folds,replicates=10000,seed=2026103002):
    folds=np.asarray(folds);rng=np.random.default_rng(seed);out=np.empty((replicates,len(folds)),np.int32)
    for fold in sorted(set(folds)):
        index=np.flatnonzero(folds==fold);out[:,index]=index[rng.integers(0,len(index),size=(replicates,len(index)))]
    return out

def paired_estimate(values,indices,confidence):
    x=np.asarray(values,float);valid=np.isfinite(x);sample=x[indices];counts=np.isfinite(sample).sum(1)
    draws=np.divide(np.nansum(sample,axis=1),counts,out=np.full(len(indices),np.nan),where=counts>0)
    good=draws[np.isfinite(draws)];a=(1-confidence)/2
    return dict(estimate=float(x[valid].mean()) if valid.any() else None,
        lower=float(np.quantile(good,a,method='linear')) if len(good) else None,
        upper=float(np.quantile(good,1-a,method='linear')) if len(good) else None,
        n_patients=int(valid.sum()),valid_bootstrap_replicates=len(good),confidence=confidence)
