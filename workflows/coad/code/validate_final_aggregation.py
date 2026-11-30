#!/usr/bin/env python3
"""C5 integration and independent C6 replay, entirely engineering fixtures."""
from local_method.runtime import *
single_threads()
import copy
import pickle
import numpy as np
import pandas as pd
from local_method import experiment_statistics as production
from local_method import independent_acceptance as independent
from local_method.model_procedure import dump_pickle
from local_method.statistics import ARMS,Q,SEEDS


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[26] if len(cpus)>26 else cpus[-1]});os.nice(10)
    code={n:artifact(WORK/'code/local_method'/n) for n in ['experiment_statistics.py','independent_acceptance.py']}
    key=object_sha(dict(code=code,validator=artifact(__file__)))
    root=WORK/'datasets/final_aggregation_validation'/key;root.mkdir(parents=True,exist_ok=True)
    prior=read(WORK/'audit/PATIENT_PIPELINE_VALIDATION.json');assert prior['passed']
    fixture=Path(prior['result']['path']).parent
    forward=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json')
    with Path(forward['synthetic_models']['path']).open('rb') as h:models=pickle.load(h)
    row=read(WORK/'locks/pilot_plan.json')['patients'][2]
    acceptance=independent.patient(models,row,fixture,dict(age=60.,male=0.,stage='II'))
    if not acceptance['passed']:raise AssertionError('Independent engineering patient failed')
    ids=[f'SYNTHETIC_FINAL_{i:02d}' for i in range(20)];foldmap={pid:i%5 for i,pid in enumerate(ids)}
    lock=dict(frozen=True,complete_analysis_lock=True,engineering_only=True,cohort=dict(included_patient_ids=ids),
              scope_blueprint=dict(outer=[dict(fold=f,train=[i for i,p in enumerate(ids) if foldmap[p]!=f],test=[i for i,p in enumerate(ids) if foldmap[p]==f]) for f in range(5)]))
    clinical=pd.DataFrame([dict(patient_id=p,Age=40+i,Gender='MALE' if i%2 else 'FEMALE',Stage='II',fustat=int(i%3!=0),futime=100.+75*i) for i,p in enumerate(ids)])
    (root/'audit').mkdir(exist_ok=True);clinical.to_csv(root/'audit/patient_intake.tsv',sep='\t',index=False)
    sample=copy.deepcopy(models)
    for kind,m in sample.items():
        m['training_y']=np.array([(bool(i%3),100.+30*i) for i in range(80)],dtype=[('event',bool),('time',float)])
        m['panel']=dict(triangle=dict(main_target=dict(composition=m['increment']['state']['groups'][0]['composition'])))
    dump_pickle(root/'models/fixture.pkl',sample)
    atomic_json(root/'models/MODEL_REGISTRY.json',dict(engineering_only=True,folds=[dict(fold=f,models_pickle=artifact(root/'models/fixture.pkl')) for f in range(5)]))
    lp=root/'locks/ANALYSIS_LOCK.json';atomic_json(lp,lock)
    raw_scores=read(fixture/'identification/patient_scores.json')
    for i,pid in enumerate(ids):
        folder=root/'results/patients'/('fold_'+str(foldmap[pid]))/pid;folder.mkdir(parents=True,exist_ok=True)
        atomic_json(folder/'TASK_STATUS.json',dict(coverage=dict(operable=i!=2,inoperable_reason='synthetic_absence' if i==2 else None),failures=[dict(unit='synthetic_technical_missing')] if i==3 else []))
        atomic_json(folder/'physical_state_aliases.json',dict(baseline_id='synthetic_baseline'))
        atomic_json(folder/'identification/patient_scores.json',dict(raw_scores,patient_id=pid))
        for kind in ('CT','T'):
            rows=[]
            for arm in ARMS:
                for seed in SEEDS if arm.startswith('motif') else (-1,):
                    for j,q in enumerate(Q):
                        h=2 if arm.startswith('motif') else 3;value=.0011 if j>=h else .0001
                        if i==4:value=0.
                        failure=i==3 and j==4
                        rows.append(dict(patient_id=pid,kind=kind,arm=arm,seed=seed,q=q,state_id=f'{pid}_{arm}_{seed}_{j}',actual_fraction=q*.8,delta_risk730=None if failure else value,
                            delta_eta=None if failure else 10*value,status='not_applicable_original_target_absent' if i==2 else 'no_action_within_budget' if i==4 else 'legal_nonzero',operable=i!=2,technical_failure=failure,risk730_supported=i!=1))
            pd.DataFrame(rows).to_parquet(folder/('curves_'+kind+'.parquet'),index=False)
            atomic_json(folder/'four_state'/(kind+'.json'),dict(I_eta=(i-10)*.001,I_risk730=(i-10)*.0001,I_risk730_pp=(i-10)*.01,target_interaction=(i-10)*.0006,companion_interaction=(i-10)*.0004))
            dest=folder/'input_probes'/kind;dest.mkdir(parents=True,exist_ok=True)
            for name in ('aliases.parquet','states.parquet'):shutil.copyfile(fixture/'input_probes'/kind/name,dest/name)
            atomic_json(dest/'COMPLETE.json',dict(passed=True,input=dict(engineering_only=True),artifacts=[artifact(dest/n) for n in ('aliases.parquet','states.parquet')]))
            base=root/'results/forwards'/sample[kind]['model_id']/pid/'synthetic_baseline';base.mkdir(parents=True,exist_ok=True)
            prediction=dict(eta=np.array([i*.02]),risk730=np.array([.2+i*.015]),risk730_supported=True)
            dump_pickle(base/'forward.pkl',prediction);atomic_json(base/'COMPLETE.json',dict(passed=True,input=dict(engineering_only=True,patient_id=pid),artifacts=[artifact(base/'forward.pkl')]))
        paths=[p for p in folder.rglob('*') if p.is_file() and p.name not in ('PATIENT_COMPLETE.json','PATIENT_INCOMPLETE.json')]
        atomic_json(folder/('PATIENT_INCOMPLETE.json' if i==3 else 'PATIENT_COMPLETE.json'),dict(passed=i!=3,input=dict(engineering_only=True,patient_id=pid),artifacts=[artifact(p) for p in paths]))
    original=production.WORK
    try:
        production.WORK=root;result=production.run(lp);before=artifact(root/'results/statistics/COMPLETE.json');again=production.run(lp)
    finally:production.WORK=original
    if before!=artifact(root/'results/statistics/COMPLETE.json'):raise AssertionError('Statistics resume rewrote a verified result')
    checks=independent.statistics(lock,root=root/'results/statistics',audit_path=root/'INDEPENDENT_STATISTICS.json')
    if result['all_patient_tasks_complete']:raise AssertionError('Technical missing patient was incorrectly accepted')
    scores=pd.read_parquet(root/'results/statistics/source_tables/known_rule_patient_scores.parquet')
    if scores.duplicated(['patient_id','method','prefix','map','sigma']).any():raise AssertionError('Control seeds counted as independent patients')
    if not (scores[scores.method.eq('R-edge')&scores['map'].ne('nonlinear_mean')].seed_count==5).all():raise AssertionError('Five seed aggregation missing')
    atomic_json(WORK/'audit/FINAL_AGGREGATION_VALIDATION.json',dict(passed=True,at=now(),code=code,validator=artifact(__file__),synthetic_patients=20,actual_survival_outcomes_used=False,
        all_primary_and_sensitivity_intervals=len(checks['checks']),patient_seed_aggregation=True,technical_failure_not_success=True,resume_reused=True,
        complete_patient_replay=acceptance,statistics_receipt=artifact(root/'results/statistics/COMPLETE.json'),independent_statistics=artifact(root/'INDEPENDENT_STATISTICS.json')))
    log('final_aggregation_validation_passed',synthetic_patients=20,independent_intervals=len(checks['checks']))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/FINAL_AGGREGATION_VALIDATION.json',dict(passed=False,at=now(),error=repr(ex)));raise
