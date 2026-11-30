#!/usr/bin/env python3
"""Independent all-slide contact audit; never imports the graph implementation.

Reconstructs every positive shared pixel boundary directly from packed support.
Completed evidence is immutable and cached by receipt/content metadata identity.
"""
from local_method.runtime import *
single_threads()
import argparse
import fcntl
import time
import numpy as np
import pandas as pd
from audit_feature_assets import inventory,validate_one

POP = np.array([i.bit_count() for i in range(256)], np.uint8)


def verify(row):
    excluded=WORK/'datasets/features'/row['file_id']/'QC_EXCLUDED.json'
    if excluded.exists():
        check=validate_one(row)
        if check['status']!='QC_ineligible_fewer_than_50_patches':raise ValueError('Unverified QC exclusion cannot close support task')
        return dict(file_id=row['file_id'],patient_id=row['patient_id'],status='QC_ineligible_fewer_than_50_patches',passed=None,
                    prespecified_exclusion=True,exclusion_receipt=artifact(excluded),at=now())
    folder = WORK/'datasets/support'/row['file_id']
    rp = folder/'COMPLETE.json'
    if not rp.exists():
        return dict(file_id=row['file_id'], patient_id=row['patient_id'], status='pending_support', passed=None)
    acq = WORK/'datasets/acquisition'/row['file_id']
    receipt = read(rp)
    paths = [Path(a['path']) for a in receipt['artifacts']]
    paths += [acq/'valid_patch_manifest.parquet', acq/'effective_core_support_global_0p5um.packbits.npy']
    identity = dict(support_receipt_sha256=sha(rp), acquisition_receipt_sha256=sha(acq/'COMPLETE.json'),
                    validator_sha256=sha(__file__), artifacts=[
                        [str(p), p.stat().st_size, p.stat().st_mtime_ns] if p.exists() else [str(p), None, None]
                        for p in paths])
    dest = WORK/'audit/support_integrity'/row['file_id']/(object_sha(identity)+'.json')
    if dest.exists():
        return read(dest)
    result = dict(at=now(), file_id=row['file_id'], patient_id=row['patient_id'], input=identity)
    try:
        assert receipt['passed'] is True
        for a in receipt['artifacts']:
            p = Path(a['path']).resolve()
            assert p.is_relative_to(folder.resolve()) and p.stat().st_size == a['bytes'] and sha(p) == a['sha256']
        original = pd.read_parquet(acq/'valid_patch_manifest.parquet')
        frame = pd.read_parquet(folder/'valid_patch_support.parquet')
        assert len(frame) == len(original) and frame.patch_id.tolist() == original.patch_id.tolist()
        for c in ['global_grid_row', 'global_grid_column', 'effective_support_pixels']:
            assert np.array_equal(frame[c], original[c]), c
        eff = np.load(acq/'effective_core_support_global_0p5um.packbits.npy', mmap_mode='r')
        lookup = {(int(r.global_grid_row), int(r.global_grid_column)): i for i, r in enumerate(frame.itertuples())}
        assert len(lookup) == len(frame)
        expected = {}
        for (r, c), i in lookup.items():
            j = lookup.get((r, c+1))
            if j is not None:
                left = (eff[r*224:(r+1)*224, c*28+27] & 128) != 0
                right = (eff[r*224:(r+1)*224, (c+1)*28] & 1) != 0
                length = int((left & right).sum())
                if length:
                    expected[tuple(sorted((i, j)))] = length
            j = lookup.get((r+1, c))
            if j is not None:
                common = eff[r*224+223, c*28:(c+1)*28] & eff[(r+1)*224, c*28:(c+1)*28]
                length = int(POP[common].sum())
                if length:
                    expected[tuple(sorted((i, j)))] = length
        contacts = pd.read_parquet(folder/'actual_patch_contacts.parquet')
        observed = {}
        for r in contacts.itertuples():
            a, b, length = int(r.patch_a), int(r.patch_b), float(r.length_um)*2
            assert 0 <= a < b < len(frame) and np.isfinite(length) and length > 0 and length == int(length)
            assert (a, b) not in observed
            observed[a, b] = int(length)
        assert observed == expected, 'Independent boundary contacts differ'
        result.update(passed=True, status='verified_all_positive_contacts', patches=len(frame), contact_edges=len(expected),
                      contact_pixel_length=sum(expected.values()), no_diagonal_contacts=True,
                      graph_implementation_imported=False, physical_units='0.5 um per pixel edge')
    except Exception as ex:
        result.update(passed=False, status='invalid_support', error=repr(ex))
    atomic_json(dest, result)
    return result


def cycle():
    rows = []
    for row in inventory():
        try:
            room()
            rows.append(verify(row))
        except Exception as ex:
            rows.append(dict(file_id=row['file_id'], patient_id=row['patient_id'], passed=False,
                             status='audit_error', error=repr(ex)))
    done = [r for r in rows if r.get('passed') is True]
    bad = [r for r in rows if r.get('passed') is False]
    excluded = [r for r in rows if r.get('prespecified_exclusion') is True]
    summary = dict(at=now(), pid=os.getpid(), expected_slides=len(rows), verified_slides=len(done),
                   invalid_or_audit_errors=bad, pending_slides=len(rows)-len(done)-len(bad)-len(excluded),QC_ineligible_slides=len(excluded),
                   verified_contact_edges=sum(r['contact_edges'] for r in done),
                   all_included_slides_checked=len(done)+len(excluded)==len(rows),all_candidate_slides_accounted=len(done)+len(excluded)==len(rows),full_model_measurement_checked=False,
                   GPU_release_ready=False, scope='independent positive-boundary contact reconstruction')
    atomic_json(WORK/'audit/SUPPORT_INTEGRITY_SUMMARY.json', summary)
    log('support_integrity_cycle', verified=len(done), invalid=len(bad), pending=summary['pending_slides'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--watch', action='store_true'); args = ap.parse_args()
    lease = (WORK/'locks/support_integrity.lock').open('a'); fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
    allowed = sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0, {allowed[18] if len(allowed)>18 else allowed[-1]})
    os.nice(10)
    while True:
        cycle()
        if not args.watch:
            break
        time.sleep(45)


if __name__ == '__main__':
    main()
