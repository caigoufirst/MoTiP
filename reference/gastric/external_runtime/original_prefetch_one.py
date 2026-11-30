"""Claim one idle original task; call the unchanged original implementation."""
from external_original import _run_original
from external_original import *

def run(patient):
    folder=RUN/'cache/tasklocks';folder.mkdir(exist_ok=True)
    with (folder/(patient+'_original.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if (RUN/'datasets/originals'/patient/'COMPLETE.json').exists():return
        try:_run_original(patient,False)
        except Exception as e:
            js(RUN/'results'/('ORIGINAL_FAILURE_'+patient+'.json'),dict(at=now(),patient_id=patient,error=repr(e),traceback=traceback.format_exc(),original_only_capacity_worker=True));raise

