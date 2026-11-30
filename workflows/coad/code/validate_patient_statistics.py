#!/usr/bin/env python3
"""Patient-unit bootstrap and explicit unavailable/technical endpoint fixtures."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd
from local_method.statistics import summarize,bootstrap_indices,ARMS,SEEDS,Q


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[26] if len(cpus)>26 else cpus[-1]});os.nice(10)
    ids=[f'SYNTHETIC_STAT_{i}' for i in range(20)];patients=pd.DataFrame(dict(patient_id=ids,fold=np.arange(20)%5));rows=[];checks=[]
    def ck(name,test):
        checks.append(dict(name=name,passed=bool(test)))
        if not test:raise AssertionError(name)
    for i,pid in enumerate(ids):
        for arm in ARMS:
            for seed in SEEDS if arm.startswith('motif') else (-1,):
                for j,q in enumerate(Q):
                    hit_index=2 if arm.startswith('motif') else 3
                    v=.001 if j>=hit_index else .0001
                    if i==4:v=0.
                    failure=i==3 and j==4
                    rows.append(dict(patient_id=pid,arm=arm,seed=seed,q=q,state_id=f'{pid}_{arm}_{seed}_{j}',actual_fraction=q*.8,delta_risk730=None if failure else v,
                                     delta_eta=None if failure else 10*v,status='not_applicable_original_target_absent' if i==2 else 'no_action_within_budget' if i==4 else 'legal_nonzero',
                                     operable=i!=2,technical_failure=failure,risk730_supported=i!=1))
    curves=pd.DataFrame(rows);ix=bootstrap_indices(ids,patients.fold.to_numpy());result=summarize(curves,patients,ix)
    ck('10000_patient_draws_preserve_each_fold_size',ix.shape==(10000,20) and all(np.all((patients.fold.to_numpy()[ix]==f).sum(1)==4) for f in range(5)))
    arms=result['patient_arms'];risk=arms[arms.endpoint.eq('risk730_abs_0.001')]
    ck('structural_absence_and_technical_missing_are_NA',risk[risk.patient_id.isin([ids[1],ids[2],ids[3]])].E.isna().all())
    ck('true_nonattainment_remains_observed_zero',bool((risk[risk.patient_id.eq(ids[4])].E==0).all()))
    ck('three_motif_seeds_are_one_patient_row',len(risk)==80 and set(risk.seed_paths)=={1,3})
    expected=(.01-.005)*.8/.025*16/17
    ci=result['intervals'].query("endpoint == 'risk730_abs_0.001' and contrast == 'location_fixed'").iloc[0]
    ck('primary_effect_direct_patient_average',ci.n_patients==17 and abs(ci.estimate-expected)<1e-12 and ci.confidence==.975)
    area=result['conditional_area_intervals'].query("endpoint == 'risk730_abs_0.001' and rule == 'fixed'").iloc[0]
    ck('conditional_area_patient_bootstrap_uses_common_hit_paths',area.contributing_patients==16 and abs(area.estimate-(.005-.01)*.8)<1e-12 and abs(area.lower-area.upper)<1e-12)
    eta=arms[arms.endpoint.eq('eta_abs_0.005')&arms.patient_id.eq(ids[1])]
    ck('unsupported_risk_does_not_remove_eta_sensitivity',eta.E.notna().all())
    shuffled=curves.sample(frac=1,random_state=2);other=summarize(shuffled,patients,ix)
    pd.testing.assert_frame_equal(result['intervals'],other['intervals']);ck('query_row_order_cannot_change_statistics',True)
    duplicate=pd.concat([curves,curves.iloc[[0]]],ignore_index=True)
    try:summarize(duplicate,patients,ix)
    except ValueError:rejected=True
    else:rejected=False
    ck('duplicate_query_charge_rejected',rejected)
    sensitivity=summarize(curves,patients,ix,primary_family=False)
    ck('T_sensitivity_is_descriptive_95_percent',bool((sensitivity['intervals'].confidence==.95).all() and (sensitivity['intervals'].role=='secondary_descriptive').all()))
    atomic_json(WORK/'audit/PATIENT_STATISTICS_VALIDATION.json',dict(at=now(),passed=True,checks=checks,validator=artifact(__file__),code=artifact(WORK/'code/local_method/statistics.py'),real_patient_responses_used=False))
    log('patient_statistics_validation_passed',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/PATIENT_STATISTICS_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
