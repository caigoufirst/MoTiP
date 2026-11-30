#!/usr/bin/env python3
"""Exercise the complete C4 dispatcher on the existing fixed AA pilot.

All fitted coefficients, clinical values, and factor calibration are synthetic.
Original validated image states/forward receipts are reused when identical.
"""
from local_method.runtime import *
single_threads()
import pickle
import numpy as np
import pandas as pd
from local_method.measurement_binding import bind_coarse
from local_method.state_store import StateStore
from local_method.perturbation_design import triangle_roles,four_arm_design
from local_method.structural_queries import relation_plan,factors,factor_scale
from local_method.same_permission import edge_covariates,matching_scale,controls
from local_method.reusable_geometry import patch_pairs
from local_method.patient_experiments import execute_patient


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[20] if len(allowed)>20 else allowed[-1]});os.nice(10)
    accepted=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json');assert accepted['passed']
    with Path(accepted['synthetic_models']['path']).open('rb') as h:models=pickle.load(h)
    previous=Path(accepted['synthetic_models']['path']).parent
    row=read(WORK/'locks/pilot_plan.json')['patients'][2];pid=row['patient_id'];root=WORK/'datasets/engineering_complete_inputs'/row['file_id']
    summary=read(root/'measurement/measurements.json');frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');labels=frame.final_global_state.to_numpy(np.int32)
    runner=(labels+1)%20;gap=1.+np.arange(len(frame))/len(frame);d2=np.full((len(frame),20),100.);d2[np.arange(len(frame)),labels]=0;d2[np.arange(len(frame)),runner]=gap
    physical=dict(root=root,task=read(root/'parents/task.json'),summary=summary,receipt=artifact(root/'measurement/COMPLETE.json'),assignment=dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2),dictionary_id=models['CT']['dictionary_id'])
    clinical=pd.DataFrame(dict(age=[60.],male=[0.],stage=['II']),index=[pid]);y=np.array([(False,1000.)],dtype=[('event',bool),('time',float)])
    template=bind_coarse((pid,),clinical,y,[summary],[0],models['CT']['dictionary_id'],(physical['receipt']['sha256'],),schema=models['CT']['coarse_keys'])
    template.dictionary_training_patient_ids=tuple(models['CT']['training_patient_ids'])
    class Provider:
        def __init__(self):self.rows=[row];self.patient_ids=(pid,)
        def __call__(self,tr):return template
        def physical(self,tr,index,full=False):return physical
    provider=Provider();store=StateStore(provider,[],0)
    ww=pd.read_parquet(root/'parents/windows.parquet').to_dict('records');roles=triangle_roles(frame,dict(rows=pd.read_parquet(root/'measurement/loci.parquet').to_dict('records'),windows=ww))
    comp=min(roles,key=lambda c:(-len(roles[c]['role_indices']),c));role=roles[comp];target=dict(states=comp,source_state=role['source_state'],fixed_recipient_state=role['fixed_recipient_state'])
    design=four_arm_design(frame,physical['assignment'],target,role['role_indices'],patient_id=pid,wsi_id=row['slide_id'],dictionary_id=physical['dictionary_id'],model_id=models['CT']['model_id'],baseline_id=store.baseline_id)
    relation=relation_plan(root,target['source_state'],target['fixed_recipient_state'],pid,row['slide_id'])
    pool=edge_covariates(physical['task'],patch_pairs(row),target['source_state']);copy=pool.copy();copy['patient_id']='SYNTHETIC_MATCH'
    scale=matching_scale([copy],['SYNTHETIC_MATCH']);rl=controls(pool,relation['queries'],scale,pid)
    fs=factor_scale([dict(A=i,L=2*i,T=i/2) for i in range(12)],[f'SYNTHETIC_SCALE_{i}' for i in range(12)])
    code=artifact(WORK/'code/local_method/patient_experiments.py');version=object_sha(dict(validator=artifact(__file__),code=code))
    out=WORK/'datasets/patient_pipeline_validation'/version;dr=out/'design';dr.mkdir(parents=True,exist_ok=True)
    pp=dr/'patients'/(pid+'.json');cal=dr/'TRAINING_CALIBRATION_LOCK.json'
    plan=dict(patient_id=pid,patient_index=0,input=dict(fold_design_id=version,baseline_physical_id=store.baseline_id,baseline_receipt=store.base_state['receipt']),target=target,four_arms=design,relation=relation,same_permission=rl,
              original_factors=factors(root,summary,target['source_state'],target['fixed_recipient_state']),coverage=dict(operable=design['operable'],inoperable_reason=None,engineering_only=True),response_used=False)
    if not pp.exists():atomic_json(pp,plan)
    if not cal.exists():atomic_json(cal,dict(frozen=True,calibration=dict(factor_scale=fs,matching_scale=scale),synthetic=True))
    if not (dr/'COMPLETE.json').exists():atomic_json(dr/'COMPLETE.json',dict(passed=True,frozen=True,input=dict(engineering_only=True,version=version),artifacts=[artifact(pp),artifact(cal)],at=now()))
    fold=dict(fold=-1,train=[],test=[0],fit_seed=2026103001)
    result=execute_patient(provider,models,fold,dr,0,destination=out/'patient',state_output=previous/'states'/pid)
    if not result['passed']:raise AssertionError('C4 engineering failures: '+str(read(out/'patient/TASK_STATUS.json')['failures']))
    before=artifact(out/'patient/PATIENT_COMPLETE.json');again=execute_patient(provider,models,fold,dr,0,destination=out/'patient',state_output=previous/'states'/pid)
    if artifact(out/'patient/PATIENT_COMPLETE.json')!=before:raise AssertionError('Verified patient resume rewrote results')
    atomic_json(WORK/'audit/PATIENT_PIPELINE_VALIDATION.json',dict(at=now(),passed=True,validator=artifact(__file__),code=code,
                existing_fixed_real_patient=pid,actual_survival_outcomes_used=False,synthetic_models=True,all_registered_C4_tasks_executed=True,
                result=artifact(out/'patient/PATIENT_COMPLETE.json'),patient_resume_exactly_reused=True))
    log('patient_pipeline_validation_passed',patient_id=pid)


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/PATIENT_PIPELINE_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
