#!/usr/bin/env python3
"""Complete CPU replays for mismatched receipt identities; preserve old assets."""
from local_method.runtime import *
single_threads()
from local_method.support_guard import install
install()
import argparse
import pandas as pd
from audit_feature_assets import inventory
from audit_support_assets import verify as verify_support
from local_method import reusable_geometry


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--file-id',required=True);ap.add_argument('--cpu',type=int,required=True);args=ap.parse_args()
    os.sched_setaffinity(0,{args.cpu});os.nice(10)
    row=next(r for r in inventory() if r['file_id']==args.file_id);old=WORK/'datasets/patch_geometry_v2'/args.file_id;rp=old/'COMPLETE.json';r=read(rp)
    if not reusable(rp,r['input']):raise ValueError('Original geometry numerical artifact corruption; no provenance-only repair')
    support=WORK/'datasets/support'/args.file_id/'COMPLETE.json';identity=dict(original_geometry=artifact(rp),current_support=artifact(support),guard_code=artifact(WORK/'code/local_method/support_guard.py'),geometry_code=artifact(reusable_geometry.__file__))
    out=WORK/'audit/geometry_receipt_resolutions'/args.file_id;receipt=out/'COMPLETE.json'
    if reusable(receipt,identity):log('geometry_receipt_resolution_reused',patient_id=row['patient_id']);return
    if receipt.exists():raise ValueError('Existing resolution changed; preserve it')
    independent=verify_support(row)
    if not independent.get('passed'):raise ValueError('Current support independent audit failed')
    atomic_json(out/'REPLAY_PROGRESS.json',dict(at=now(),status='full_CPU_geometry_replay_running',input=identity,pid=os.getpid(),patient_id=row['patient_id']))
    replay=WORK/'datasets/geometry_receipt_replays'/object_sha(identity)/args.file_id
    rebuilt=reusable_geometry.patch_pairs(row,destination=replay);fresh=read(rebuilt/'COMPLETE.json')
    if not reusable(rebuilt/'COMPLETE.json',fresh['input']) or fresh['input']['support_receipt']!=identity['current_support']:raise ValueError('Replayed geometry inputs changed')
    for name in ('pairs.parquet','patches.parquet'):
        pd.testing.assert_frame_equal(pd.read_parquet(old/name),pd.read_parquet(rebuilt/name),check_exact=True)
    if r['patches']!=fresh['patches'] or r['edges']!=fresh['edges'] or r['tested_near_pairs']!=fresh['tested_near_pairs']:raise AssertionError('Complete enumeration counts differ')
    atomic_json(out/'INDEPENDENT_SUPPORT.json',independent)
    atomic_json(receipt,dict(passed=True,input=identity,at=now(),patient_id=row['patient_id'],all_pairs_and_patch_rows_bitwise_equal=True,
        artifacts=[artifact(rebuilt/'COMPLETE.json'),artifact(rebuilt/'pairs.parquet'),artifact(rebuilt/'patches.parquet'),artifact(out/'INDEPENDENT_SUPPORT.json')],
        patches=r['patches'],edges=r['edges'],all_near_pairs_retested=True,old_geometry_and_support_receipts_not_modified=True,original_encoder_features_reused=True,GPU_used=False))
    if reusable_geometry.patch_pairs(row)!=old:raise AssertionError('Verified provenance resolution did not reuse original geometry')
    atomic_json(out/'REPLAY_PROGRESS.json',dict(at=now(),status='verified_resolution_complete',patient_id=row['patient_id'],receipt=artifact(receipt)))
    log('geometry_receipt_resolution_passed',patient_id=row['patient_id'],patches=r['patches'],edges=r['edges'])


if __name__=='__main__':main()
