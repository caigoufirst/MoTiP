#!/usr/bin/env python3
"""Publish exact CPU replay completion; no GPU or numerical computation."""
from local_method.runtime import *
import time


def main():
    rows=read(WORK/'audit/SUPPORT_RECEIPT_MISMATCH_SCAN.json')['items']
    while True:
        records=[]
        for row in rows:
            p=WORK/'audit/geometry_receipt_resolutions'/row['file_id']/'COMPLETE.json';r=read(p) if p.exists() else None
            passed=bool(r and reusable(p,r['input']) and r['all_pairs_and_patch_rows_bitwise_equal'])
            records.append(dict(file_id=row['file_id'],status='verified_equal_original_cache_reused' if passed else 'CPU_full_replay_pending',receipt=artifact(p) if p.exists() else None))
        done=sum(r['status'].startswith('verified') for r in records)
        result=dict(at=now(),pid=os.getpid(),affected=len(records),verified=done,records=records,original_assets_preserved=True,GPU_reencoding_required=False,all_replays_passed=done==len(records))
        atomic_json(WORK/'audit/GEOMETRY_RECEIPT_REPLAY_STATUS.json',result)
        if done==len(records):
            p=WORK/'audit/ANALYSIS_READINESS.json';r=read(p);r['pending']=[v for v in r['pending'] if not v.startswith('complete CPU replay')];r.update(at=now(),geometry_receipt_replays=artifact(WORK/'audit/GEOMETRY_RECEIPT_REPLAY_STATUS.json'));atomic_json(p,r)
            log('all_geometry_receipt_replays_passed',patients=done);return
        time.sleep(30)


if __name__=='__main__':main()
