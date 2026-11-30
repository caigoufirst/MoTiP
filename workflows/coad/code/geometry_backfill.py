#!/usr/bin/env python3
"""Additional bounded CPU geometry work; leaves the original worker running."""
from local_method.runtime import *
single_threads()
from local_method.support_guard import install
install()
import argparse
import fcntl
import time
from audit_feature_assets import inventory,validate_one
from local_method.reusable_geometry import patch_pairs


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--slot',type=int,required=True);args=ap.parse_args();slot=args.slot
    if slot not in range(4):raise ValueError('Four single-CPU backfill slots only')
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[22+slot] if len(allowed)>25 else allowed[-1]});os.nice(12)
    lease=(WORK/'locks'/f'geometry_backfill_{slot}.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gate=read(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json')
    assert gate['passed'] and gate['code']['sha256']==sha(WORK/'code/local_method/reusable_geometry.py')
    queue=sorted(inventory(),key=lambda r:r['file_id'],reverse=True)[slot::4];failures={};done={}
    while True:
        pending=0;worked=False
        for row in queue:
            fid=row['file_id'];root=WORK/'datasets/patch_geometry_v2'/fid
            if fid in done:continue
            if fid in failures:
                resolution=WORK/'audit/geometry_receipt_resolutions'/fid/'COMPLETE.json'
                if not resolution.exists() or not read(resolution).get('passed'):continue
                try:
                    patch_pairs(row);done[fid]='verified_resolved_cache';failures.pop(fid)
                except Exception:pass
                continue
            if (root/'COMPLETE.json').exists():
                receipt=read(root/'COMPLETE.json')
                if reusable(root/'COMPLETE.json',receipt['input']):
                    try:patch_pairs(row);done[fid]='verified_cached'
                    except Exception as ex:failures[fid]=repr(ex)
                    continue
                failures[fid]='invalid_committed_geometry';continue
            p=validate_one(row)
            if p['status']=='QC_ineligible_fewer_than_50_patches':done[fid]='QC_ineligible';continue
            pending+=1
            if p['status']!='verified_features_and_local_dictionary':continue
            try:room()
            except RuntimeError:break
            root.mkdir(exist_ok=True,parents=True)
            with (root/'run.lock').open('a') as probe:
                try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                fcntl.flock(probe,fcntl.LOCK_UN)
            atomic_json(WORK/'audit'/f'GEOMETRY_BACKFILL_{slot}.json',dict(at=now(),pid=os.getpid(),slot=slot,current_patient=row['patient_id'],stage='computing',done=len(done),failures=failures,no_GPU=True))
            try:
                result=patch_pairs(row);done[fid]=artifact(result/'COMPLETE.json');worked=True
            except Exception as ex:failures[fid]=repr(ex)
        atomic_json(WORK/'audit'/f'GEOMETRY_BACKFILL_{slot}.json',dict(at=now(),pid=os.getpid(),slot=slot,stage='waiting' if pending else 'finished',done=done,failures=failures,no_GPU=True))
        if not pending:break
        time.sleep(45)


if __name__=='__main__':main()
