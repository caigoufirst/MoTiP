#!/usr/bin/env python3
"""Read-only GDC WSI checksums with atomic, resumable per-file receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

WORK = Path(__file__).resolve().parents[1]
RAW = Path('/ics/yixuandai/MOTIF-TCGA-DATA/TCGA-COAD')


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.pending')
    with temp.open('w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check(row, source_manifest_hash):
    p = RAW / row['file_id'] / row['file_name']
    receipt = WORK / 'receipts/wsi_hashes' / (row['file_id'] + '.json')
    before = p.stat()
    identity = dict(path=str(p), bytes=before.st_size, mtime_ns=before.st_mtime_ns,
                    manifest_sha256=source_manifest_hash, expected_md5=row['md5sum'])
    if receipt.exists():
        try:
            previous = json.loads(receipt.read_text())
            if (previous['input'] == identity and previous['passed'] and
                    previous['observed_md5'] == row['md5sum'] and
                    len(previous['sha256']) == 64):
                return previous, True
        except (ValueError, KeyError, TypeError):
            pass
        quarantine = WORK / 'logs/invalid_receipts'
        quarantine.mkdir(exist_ok=True)
        receipt.replace(quarantine / (receipt.name + f'.{time.time_ns()}'))
    if shutil.disk_usage(WORK).free < 50 * 1024**3:
        raise RuntimeError('Disk reserve below 50 GiB; checkpoint retained')
    md5, sha = hashlib.md5(), hashlib.sha256()
    start = time.monotonic()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            md5.update(block)
            sha.update(block)
    after = p.stat()
    stable = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    result = dict(input=identity, file_id=row['file_id'], file_name=row['file_name'],
                  observed_md5=md5.hexdigest(), sha256=sha.hexdigest(),
                  expected_bytes=int(row['file_size']), source_unchanged_during_read=stable,
                  passed=stable and before.st_size == int(row['file_size']) and md5.hexdigest() == row['md5sum'],
                  elapsed_seconds=round(time.monotonic() - start, 4),
                  completed_at=datetime.now(timezone.utc).isoformat())
    atomic_json(receipt, result)
    return result, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if not 1 <= args.workers <= 4:
        ap.error('Preparation hashing is limited to 1–4 workers')
    source = RAW / 'metadata.cart.2023-04-26.json'
    rows = sorted(json.loads(source.read_text()), key=lambda x: x['file_id'])
    source_hash = digest(source)
    results, reused, errors = [], 0, []
    begin = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(check, r, source_hash): r['file_name'] for r in rows}
        for future in as_completed(futures):
            try:
                result, skipped = future.result()
                results.append(result)
                reused += int(skipped)
            except Exception as ex:
                errors.append(dict(file_name=futures[future], error=repr(ex)))
            count = len(results) + len(errors)
            if count % 25 == 0 or count == len(rows):
                print(json.dumps(dict(done=count, total=len(rows), reused=reused,
                                      failed=sum(not r['passed'] for r in results)+len(errors))), flush=True)
    results.sort(key=lambda x: x['file_id'])
    summary = dict(scope='all_local_WSI_full_bytes', total=len(rows), verified=len(results),
                   passed=len(results) == len(rows) and all(r['passed'] for r in results) and not errors,
                   reused_receipts=reused, errors=errors, workers=args.workers,
                   elapsed_seconds=round(time.monotonic()-begin, 4),
                   metadata_sha256=source_hash, total_bytes=sum(r['input']['bytes'] for r in results),
                   records=results)
    atomic_json(WORK / 'audit/wsi_integrity.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}), flush=True)
    return 0 if summary['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
