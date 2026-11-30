#!/usr/bin/env python3
"""Complete physical graph engineering on the already locked <=3 pilot slides.

Labels are an explicitly non-scientific K50-ID modulo 20 fixture. They do not
constitute a fitted cohort dictionary or a candidate discovery result. These
assets must never enter model training or scientific evaluation.
"""
from local_method.runtime import *
single_threads()
import argparse
import fcntl
import subprocess
import sys
import time
import numpy as np
from local_method.graph_build import parents,windows
from local_method.full_measurement import measure


def worker(slot):
    allowed=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{allowed[20+slot] if len(allowed)>20+slot else allowed[-1]})
    os.nice(10)
    plan=read(WORK/'locks/pilot_plan.json'); assert 0<len(plan['patients'])<=3
    row=plan['patients'][slot]; root=WORK/'datasets/engineering_graphs'/row['file_id'];root.mkdir(parents=True,exist_ok=True)
    with (root/'run.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        validation=read(WORK/'audit/FULL_MEASUREMENT_VALIDATION.json')
        if not validation['passed'] or validation['code']['sha256']!=sha(WORK/'code/local_method/full_measurement.py'):
            raise ValueError('Current complete-measurement validation required')
        status=WORK/'audit'/f'GRAPH_PILOT_{slot}.json'
        label_path=WORK/'datasets/local_dictionary'/row['file_id']/'labels.npy'
        inp=dict(pilot_plan_sha256=sha(WORK/'locks/pilot_plan.json'),local_labels_sha256=sha(label_path),
                 label_rule='local_K50_integer_ID_modulo_20_NONSCIENTIFIC_FIXTURE',formal_fitting=False,
                 scientific_use_prohibited=True,code_sha256=sha(__file__),measurement_sha256=sha(WORK/'code/local_method/full_measurement.py'))
        rp=root/'ENGINEERING_COMPLETE.json'
        if reusable(rp,inp):
            atomic_json(status,dict(at=now(),pid=os.getpid(),slot=slot,patient_id=row['patient_id'],stage='complete_reused',passed=True,
                                    scientific_model_measurement=False,receipt=artifact(rp)))
            return
        started=time.monotonic()
        def progress(stage,**kw):
            atomic_json(status,dict(at=now(),pid=os.getpid(),slot=slot,patient_id=row['patient_id'],stage=stage,passed=None,
                                    scientific_model_measurement=False,elapsed_seconds=time.monotonic()-started,**kw))
        try:
            progress('parent_rebuild_non_scientific_label_fixture')
            labels=(np.load(label_path).astype(np.int32)%20)
            task=parents(row,labels,root/'parents','NONSCIENTIFIC_ENGINEERING_K50_MOD20')
            progress('complete_window_geometry_and_C_P_U_loci',expected_windows=task['expected_windows'],parents=task['expected_parents'])
            w=windows(task,root/'windows')
            progress('true_locus_support_local_distributions_and_AP',windows=w['window_count'],loci=w['physical_loci'])
            m=measure(task,root/'windows',root/'measurement')
            result=dict(passed=True,input=inp,at=now(),elapsed_seconds=time.monotonic()-started,
                        artifacts=[artifact(root/'parents/COMPLETE.json'),artifact(root/'windows/COMPLETE.json'),artifact(root/'measurement/COMPLETE.json')],
                        patient_id=row['patient_id'],purpose='engineering_only',scientific_results=False,
                        formal_dictionary_fitted=False,window_count=w['window_count'],loci=w['physical_loci'],AP_instances=m['AP_instances'])
            atomic_json(rp,result);progress('measurement_complete_independent_real_input_check_pending',receipt=artifact(rp))
        except Exception as ex:
            progress('failed_isolated',error=repr(ex));raise


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);args=ap.parse_args()
    if args.worker is not None:return worker(args.worker)
    lease=(WORK/'locks/graph_pilot_supervisor.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=read(WORK/'locks/pilot_plan.json')['patients']; assert 0<len(rows)<=3
    processes=[]
    for slot in range(len(rows)):
        log_file=(WORK/'logs'/f'graph_pilot_{slot}.log').open('a')
        p=subprocess.Popen([sys.executable,__file__,'--worker',str(slot)],cwd=WORK,stdin=subprocess.DEVNULL,stdout=log_file,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(p)
    atomic_json(WORK/'audit/GRAPH_PILOT_RUN.json',dict(at=now(),pid=os.getpid(),workers=[p.pid for p in processes],patients=len(rows),
                GPU_used=False,engineering_only=True,scientific_results=False))
    codes=[p.wait() for p in processes]
    atomic_json(WORK/'audit/GRAPH_PILOT_RUN.json',dict(at=now(),pid=os.getpid(),workers=[p.pid for p in processes],return_codes=codes,
                measurements_completed=all(v==0 for v in codes),independent_acceptance_passed=False,scientific_results=False))


if __name__=='__main__':main()
