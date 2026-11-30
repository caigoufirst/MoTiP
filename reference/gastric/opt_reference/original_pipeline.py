"""Bounded two-case-worker orchestration; each subprocess writes only this run."""
from common import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess
from worker_policy import WorkerGate

def run_case(patient,script,extra=()):
    with (RUN/'logs'/(Path(script).stem+'_'+patient+'.log')).open('a') as log:
        result=subprocess.run([sys.executable,'-B','-u',str(RUN/'code'/script),patient,*extra],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Technical failure; see log: '+script+' '+patient)
    return patient

def main():
    phase=sys.argv[1];assert phase in ['P1','P2']
    assert read(OUT/'P0_COMPLETE.json')['passed']
    cases=frame(OUT/'actual_cases.tsv')
    selected=cases[cases.anchor_v119] if phase=='P1' else cases[cases.cohort.eq('evaluation59')]
    if phase=='P2':
        assert read(OUT/'ENGINE_VALIDATION.json')['passed']
        assert read(OUT/'ENGINE_INDEPENDENT_SAVED_STATE_FIXTURE.json')['passed']
    patients=selected.patient_id.tolist();done=[]
    # Serial first case establishes peak RAM and replay behavior before two workers.
    if patients:
        run_case(patients[0],'prepare_original.py');done.append(patients[0])
        gate=WorkerGate(phase+'_ORIGINAL')
        def task(p):
            with gate.patient(p):return run_case(p,'prepare_original.py')
        with ThreadPoolExecutor(max_workers=gate.workers) as pool:
            for fut in as_completed([pool.submit(task,p) for p in patients[1:]]):
                done.append(fut.result());say(phase+'_ORIGINAL_PREPARED',completed=len(done),total=len(patients),patient=done[-1])
    js(OUT/(phase+'_ORIGINAL_COMPLETE.json'),dict(passed=True,at=now(),patients=done,workers_max=gate.workers,numeric_threads=1,new_nonzero_edits=0,worker_resource=gate.receipt()))

if __name__=='__main__':main()
