#!/usr/bin/env python3
"""Add 24 E5 case workers to a live 8-worker controller after user authorization.
All future case processes use per-patient exclusion; completed receipts are reused.
The original controller alone runs independent statistics and final delivery.
"""
from common import *
from run_ext_abl239 import invoke
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--additional-workers',type=int,default=24);a=ap.parse_args()
    assert a.additional_workers==24
    with (RUN/'locks/e5_supplement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (OUT/'E5_COMPLETE.json').exists()
        peak=max([read(OUT/'ENGINE_VALIDATION.json')['peak_bytes']]+[read(p)['peak_rss_bytes'] for p in (OUT/'E5_CASES').glob('*.json')])
        gate=resource_gate('E5_SCALE32',100_000_000,32,peak);assert gate['admitted_workers']==32
        # Exclude every already-started worker, including the eight live old-version
        # processes. Start at the queue's far end; all later processes use a lock.
        eligible=[p for p in reversed(PATIENTS) if not (OUT/'E5_CASES'/(p+'.json')).exists() and not (RUN/'logs'/('independent_validate_'+p+'.log')).exists()]
        js(OUT/'E5_SCALE32_START.json',dict(at=now(),base_workers=8,additional_workers=24,maximum_workers=32,eligible_patients=eligible,active_old_processes_excluded=True,per_patient_exclusion=True,new_scientific_states=0))
        with ThreadPoolExecutor(max_workers=24) as pool:
            futures={pool.submit(invoke,'independent_validate.py',p):p for p in eligible}
            for i,f in enumerate(as_completed(futures),1):
                try:f.result()
                except Exception:
                    for q in futures:q.cancel()
                    raise
                say('E5_SCALE32_PROGRESS',complete=i,total=len(eligible),patient=futures[f],additional_workers=24)
                if i%4==0:
                    assert mem_available()>=32*2**30
                    assert shutil.disk_usage(RUN).free>=20_000_000_000
        js(OUT/'E5_SCALE32_COMPLETE.json',dict(passed=True,at=now(),queued_patients=len(eligible),additional_workers=24,maximum_workers=32,controller_completes_stats_and_delivery=True))
if __name__=='__main__':
    try:main()
    except Exception as e:
        js(OUT/'E5_SCALE32_FAILURE.json',dict(at=now(),error=repr(e),traceback=traceback.format_exc()));raise
