#!/usr/bin/env python3
"""Independent censoring weights and 730-day metric fixtures, no clinical fits."""
from local_method.runtime import *
single_threads()
import numpy as np
from sksurv.metrics import brier_score,concordance_index_ipcw


def main():
    dtype=[('event',bool),('time',float)]
    train=np.array([(1,100),(0,200),(1,400),(0,800),(1,900),(0,1000),(1,1100),(0,1400)],dtype=dtype)
    test=np.array([(1,150),(0,350),(1,700),(0,1200)],dtype=dtype);surv=np.array([.6,.8,.4,.9]);risk=1-surv
    def G(t):
        value=1.
        for r in sorted(train,key=lambda r:r['time']):
            if r['time']>t:break
            if not r['event']:value*=1-1/np.sum(train['time']>=r['time'])
        return value
    terms=[]
    for r,s in zip(test,surv):
        terms.append(s*s/G(r['time']) if r['event'] and r['time']<=730 else (1-s)**2/G(730) if r['time']>730 else 0.)
    independent_brier=float(np.mean(terms));_,scores=brier_score(train,test,surv,730)
    numerator=0.;denominator=0.
    for i,r in enumerate(test):
        if not r['event'] or r['time']>=730:continue
        weight=1/G(r['time'])**2
        for j,s in enumerate(test):
            if s['time']<=r['time']:continue
            denominator+=weight
            numerator+=weight*(.5 if abs(risk[i]-risk[j])<=1e-8 else float(risk[i]>risk[j]))
    independent_C=numerator/denominator;actual_C=concordance_index_ipcw(train,test,risk,tau=730)[0]
    unsupported=False
    try:brier_score(train,test,surv,1500)
    except ValueError:unsupported=True
    checks=[dict(name='730_day_Brier_vs_independent_censoring_KM',passed=abs(scores[0]-independent_brier)<1e-14,expected=independent_brier,actual=float(scores[0])),
            dict(name='IPCW_C730_vs_direct_weighted_patient_pairs',passed=abs(actual_C-independent_C)<1e-14,expected=independent_C,actual=float(actual_C)),
            dict(name='unsupported_horizon_not_silently_extrapolated',passed=unsupported)]
    result=dict(passed=all(c['passed'] for c in checks),checks=checks,at=now(),scope='synthetic survival metric validation only',code_sha256=sha(__file__))
    atomic_json(WORK/'audit/SURVIVAL_METRICS_VALIDATION.json',result)
    if not result['passed']:raise AssertionError(result)
    log('survival_metrics_checks_passed',checks=len(checks))


if __name__=='__main__':main()
