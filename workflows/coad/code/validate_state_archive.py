#!/usr/bin/env python3
"""Archive/replay the previously accepted AA engineering states, no new edits."""
from local_method.runtime import *
single_threads()
import pickle
import numpy as np
import pandas as pd
from local_method.measurement_binding import bind_coarse
from local_method.state_archive import archive_patient
from local_method.independent_acceptance import patient


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[28] if len(cpus)>28 else cpus[-1]});os.nice(10)
    accepted=read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json');mp=Path(accepted['synthetic_models']['path'])
    with mp.open('rb') as h:models=pickle.load(h)
    row=read(WORK/'locks/pilot_plan.json')['patients'][2];pid=row['patient_id'];root=WORK/'datasets/engineering_complete_inputs'/row['file_id'];summary=read(root/'measurement/measurements.json')
    frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');labels=frame.final_global_state.to_numpy(np.int32);runner=(labels+1)%20;gap=1.+np.arange(len(frame))/len(frame);d2=np.full((len(frame),20),100.);d2[np.arange(len(frame)),labels]=0;d2[np.arange(len(frame)),runner]=gap
    physical=dict(root=root,task=read(root/'parents/task.json'),summary=summary,receipt=artifact(root/'measurement/COMPLETE.json'),assignment=dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2),dictionary_id=models['CT']['dictionary_id'])
    clinical=pd.DataFrame(dict(age=[60.],male=[0.],stage=['II']),index=[pid]);y=np.array([(False,1000.)],dtype=[('event',bool),('time',float)])
    template=bind_coarse((pid,),clinical,y,[summary],[0],models['CT']['dictionary_id'],(physical['receipt']['sha256'],),schema=models['CT']['coarse_keys']);template.dictionary_training_patient_ids=tuple(models['CT']['training_patient_ids'])
    class Provider:
        rows=[row];patient_ids=(pid,)
        def __call__(self,tr):return template
        def physical(self,tr,index,full=False):return physical
    code=artifact(WORK/'code/local_method/state_archive.py');out=WORK/'datasets/state_archive_validation'/object_sha(dict(code=code,validator=artifact(__file__)))
    fixture=Path(read(WORK/'audit/PATIENT_PIPELINE_VALIDATION.json')['result']['path']).parent;state_root=mp.parent/'states'/pid;before={p.name for p in state_root.iterdir() if p.is_dir()}
    result=archive_patient(Provider(),models,dict(fold=-1,train=[],test=[0]),0,fixture,state_output=state_root,destination=out)
    if before!={p.name for p in state_root.iterdir() if p.is_dir()}:raise AssertionError('Archival introduced new intervention states')
    audit=patient(models,row,fixture,dict(age=60.,male=0.,stage='II'),archive_path=out/'ARCHIVE_COMPLETE.json')
    if not audit['passed'] or len(audit['compact_state_archives'])!=result['unique_physical_states']:raise AssertionError('Incomplete independent compact-state acceptance')
    original=artifact(out/'ARCHIVE_COMPLETE.json');archive_patient(Provider(),models,dict(fold=-1,train=[],test=[0]),0,fixture,state_output=state_root,destination=out)
    if original!=artifact(out/'ARCHIVE_COMPLETE.json'):raise AssertionError('Verified archive overwritten on resume')
    atomic_json(WORK/'audit/STATE_ARCHIVE_VALIDATION.json',dict(passed=True,at=now(),code=code,validator=artifact(__file__),actual_survival_outcomes_used=False,no_new_physical_edits=True,no_GPU_encoding=True,
        all_existing_physical_states=result['unique_physical_states'],all_CT_T_forwards=len(audit['raw_forward_checks']),independent_acceptance=audit,receipt=original,resume_preserved=True))
    log('state_archive_validation_passed',states=result['unique_physical_states'],forwards=len(audit['raw_forward_checks']))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/STATE_ARCHIVE_VALIDATION.json',dict(passed=False,at=now(),error=repr(ex)));raise
