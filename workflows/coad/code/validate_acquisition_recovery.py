#!/usr/bin/env python3
"""Terminate an owned pixel-QC process after a durable chunk, then resume it.

Runs on the first already-locked pilot only. Never sends signals to other jobs.
"""
from local_method.runtime import *
single_threads()
import signal
import subprocess
import sys
import time


def main():
    target=WORK/'audit/ACQUISITION_RECOVERY.json'
    if target.exists() and read(target).get('passed'):
        log('recovery_validation_reused');return
    plan=read(WORK/'locks/pilot_plan.json');row=plan['patients'][0]
    folder=WORK/'datasets/acquisition'/row['file_id'];chunks=folder/'chunks'
    if (folder/'COMPLETE.json').exists():
        raise RuntimeError('Cannot claim real interruption after acquisition is already complete')
    argv=[sys.executable,str(WORK/'code/run_cross_cancer.py'),'pilot-qc','--patient',row['patient_id'],'--workers','4']
    logpath=WORK/'logs/acquisition_interruption_attempt.log'
    with logpath.open('a') as stream:
        child=subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(WORK/'audit/RECOVERY_ACTIVE_PROCESS.json',dict(pid=child.pid,process_group=child.pid,argv=argv,at=now(),owned_by='validate_acquisition_recovery.py'))
        started=time.monotonic();frozen=[]
        while child.poll() is None:
            files=sorted(chunks.glob('*.json'))
            if files:
                r=read(files[0])
                if r.get('passed') and reusable(files[0],r['input']):
                    frozen=[artifact(files[0])]+[artifact(a['path']) for a in r['artifacts']]
                    os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=60)
                    break
            if time.monotonic()-started>1200:
                os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=60)
                raise TimeoutError('No durable acquisition chunk within 20 minutes; failure preserved')
            time.sleep(1)
        if not frozen:raise RuntimeError('Child exited before an actual checkpoint interruption could be observed')
    atomic_json(WORK/'audit/ACQUISITION_INTERRUPTION.json',dict(passed=True,patient_id=row['patient_id'],
        interrupted_pid=child.pid,returncode=child.returncode,signal='SIGTERM',preserved_artifacts=frozen,at=now()))
    log('owned_acquisition_process_interrupted',patient_id=row['patient_id'],pid=child.pid,durable_files=len(frozen))
    subprocess.run(argv,check=True)
    same=[artifact(r['path'])==r for r in frozen]
    receipt=read(folder/'COMPLETE.json');valid=reusable(folder/'COMPLETE.json',receipt['input'])
    result=dict(passed=all(same) and valid,patient_id=row['patient_id'],real_process_interruption=True,
        independent_restarted_process=True,completed_chunk_bytes_unchanged=all(same),
        final_acquisition_receipt_valid=valid,preserved_artifacts=frozen,at=now())
    atomic_json(target,result)
    if not result['passed']:raise AssertionError('Actual acquisition resume failed')
    log('actual_acquisition_recovery_passed',patient_id=row['patient_id'])


if __name__=='__main__':main()
