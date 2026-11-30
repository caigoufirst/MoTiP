#!/usr/bin/env python3
"""Existing three-image fold design plus isolated report and safety gates."""
from local_method.runtime import *
single_threads()
import copy
import pickle
import numpy as np
import pandas as pd
from local_method.measurement_binding import bind_coarse
from local_method.fold_design import prepare_fold
from local_method.analysis_seal import readiness
from local_method import final_delivery as delivery
from local_method.session_close import close_after_acceptance


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[27] if len(cpus)>27 else cpus[-1]});os.nice(10)
    names=['formal_pipeline.py','analysis_seal.py','fold_design.py','final_delivery.py','session_close.py'];code={n:artifact(WORK/'code/local_method'/n) for n in names}
    version=object_sha(dict(code=code,validator=artifact(__file__)));out=WORK/'datasets/orchestration_validation'/version;out.mkdir(parents=True,exist_ok=True)
    source=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json')
    with Path(source['synthetic_models']['path']).open('rb') as h:models=copy.deepcopy(pickle.load(h))
    fixture=Path(read(WORK/'audit/PATIENT_PIPELINE_VALIDATION.json')['result']['path']).parent;target=read(fixture.parent/'design/patients/TCGA-AA-3821.json')['target'];target['composition']='_'.join(map(str,sorted(target['states'])))
    rows=read(WORK/'locks/pilot_plan.json')['patients'];ids=tuple(r['patient_id'] for r in rows);physical=[]
    for row in rows:
        root=WORK/'datasets/engineering_complete_inputs'/row['file_id'];frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');labels=frame.final_global_state.to_numpy(np.int32);runner=(labels+1)%20;gap=1.+np.arange(len(frame))/len(frame)
        d2=np.full((len(frame),20),100.);d2[np.arange(len(frame)),labels]=0.;d2[np.arange(len(frame)),runner]=gap
        physical.append(dict(root=root,task=read(root/'parents/task.json'),summary=read(root/'measurement/measurements.json'),receipt=artifact(root/'measurement/COMPLETE.json'),
            assignment=dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2),dictionary_id=models['CT']['dictionary_id']))
    clinical=pd.DataFrame(dict(age=[60.]*3,male=[0.]*3,stage=['II']*3),index=ids);y=np.array([(False,1000.)]*3,dtype=[('event',bool),('time',float)])
    template=bind_coarse(ids,clinical,y,[p['summary'] for p in physical],[0,1],models['CT']['dictionary_id'],tuple(p['receipt']['sha256'] for p in physical),schema=models['CT']['coarse_keys'])
    lp=out/'engineering_design_lock.json';atomic_json(lp,dict(engineering_only=True,actual_survival_outcomes_used=False,source=source['synthetic_models']))
    class Provider:
        def __init__(self):self.rows=rows;self.patient_ids=ids;self.lock_path=lp
        def __call__(self,tr):return template
        def physical(self,tr,index,full=False):return physical[int(index)]
    for kind,m in models.items():
        m['model_id']='SYNTHETIC_FOLD_DESIGN_'+kind+'_'+version;m['panel']=dict(triangle=dict(main_target=target,legal_main_edit_candidates=1));m['training_patient_ids']=list(ids[:2])
    fold=dict(fold=-1,train=[0,1],test=[2],fit_seed=2026103001);provider=Provider()
    dr=prepare_fold(provider,models,fold,destination=out/'fold_design');before=artifact(dr/'COMPLETE.json');prepare_fold(provider,models,fold,destination=dr)
    if artifact(dr/'COMPLETE.json')!=before:raise AssertionError('Frozen response-free design was overwritten')
    cv=read(dr/'COVERAGE.json')
    if cv['all_included_test_patients']!=1 or cv['training_n']!=2 or not cv['diagnosis_only_no_selection_changes']:raise AssertionError('Fold coverage accounting mismatch')
    plan=read(dr/'patients'/(ids[2]+'.json'))
    if not plan['matching_pool'] or not Path(plan['matching_pool']['path']).exists():raise AssertionError('Complete matching candidate pool missing')
    if len(list((dr/'training_calibration').glob('*/COMPLETE.json')))!=2:raise AssertionError('Per-training-patient checkpoint missing')
    # Current real cohort must not be sealed just because files or scripts exist.
    ready=readiness()
    if ready['ready'] or read(WORK/'locks/ANALYSIS_LOCK.json')['frozen']:raise AssertionError('Incomplete actual cohort incorrectly admitted')
    try:close_after_acceptance()
    except ValueError:protected=True
    else:raise AssertionError('Incomplete actual task released GPU sessions')
    # Report integration uses the already independent synthetic C5 results.
    agg=read(WORK/'audit/FINAL_AGGREGATION_VALIDATION.json');scratch=Path(agg['statistics_receipt']['path']).parents[2]
    replica=out/'report_fixture';replica.mkdir(parents=True,exist_ok=True)
    for name in ('results/statistics','locks','models'):
        shutil.copytree(scratch/name,replica/name,dirs_exist_ok=True)
    (replica/'audit/fold_coverage').mkdir(parents=True,exist_ok=True)
    for f in range(5):atomic_json(replica/'audit/fold_coverage'/f'fold_{f}.json',dict(fold=f,training_n=16,all_included_test_patients=4,legal_candidates=1,main_target=target,test_operable=3 if f==2 else 4,test_actual_action_all_four_arms=3,same_instance_PCC=2))
    # Copied receipts legitimately refer to immutable original synthetic assets.
    registry=read(replica/'models/MODEL_REGISTRY.json');mr=replica/'models/COMPLETE.json';atomic_json(mr,dict(passed=True,input=dict(engineering_only=True),artifacts=[registry['folds'][0]['models_pickle']]))
    for r in registry['folds']:r.update(completion=artifact(mr),training_patients=['SYNTHETIC_TRAIN'],dictionary_id='SYNTHETIC',model_ids=dict(CT='SYNTHETIC_CT',T='SYNTHETIC_T'))
    atomic_json(replica/'models/MODEL_REGISTRY.json',registry)
    atomic_json(replica/'audit/FINAL_INDEPENDENT_ACCEPTANCE.json',dict(passed=False,full_experiment_completed=False,clinical_limitations=['Engineering fixture with one intentional technical failure'],engineering_only=True))
    for name in ('NUMERIC_ENVIRONMENT.json','TRAINING_ENVIRONMENT.json','CLINICAL_DEFINITION_EVIDENCE.json','STORAGE_CAPACITY_V2.json'):shutil.copyfile(WORK/'audit'/name,replica/'audit'/name)
    old_work,old_config=delivery.WORK,delivery.CONFIG
    try:
        delivery.WORK=replica;delivery.CONFIG=dict(CONFIG,output_root=str(out/'report'));result=delivery.deliver()
    finally:delivery.WORK,delivery.CONFIG=old_work,old_config
    if result['passed'] or (out/'report/DELIVERY_COMPLETE.json').exists():raise AssertionError('Incomplete report incorrectly marked complete')
    if not (out/'report/RESULTS.html').is_file() or not (out/'report/figures/CT_primary_positions.svg').is_file():raise AssertionError('Standalone report/figures missing')
    atomic_json(WORK/'audit/ORCHESTRATION_VALIDATION.json',dict(passed=True,at=now(),code=code,validator=artifact(__file__),
        response_free_design_resume=True,complete_matching_pools_saved=True,training_calibration_patient_checkpoints=True,
        incomplete_cohort_not_admitted=True,incomplete_task_cannot_release_GPU=True,incomplete_report_not_success=True,
        standalone_report_and_figure_source_tables=True,three_existing_fixed_images_only=True,actual_survival_outcomes_used=False,
        fold_design_receipt=before,engineering_report=artifact(out/'report/RESULTS.html')))
    log('orchestration_validation_passed')


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/ORCHESTRATION_VALIDATION.json',dict(passed=False,at=now(),error=repr(ex)));raise
