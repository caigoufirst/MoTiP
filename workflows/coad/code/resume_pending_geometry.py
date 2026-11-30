#!/usr/bin/env python3
"""Resume one unfinished, outcome-free geometry unit after a capacity pause.

The previously validated numerical implementation and committed chunks are
unchanged. Capacity pauses retry; technical failures remain explicit failures.
"""
from local_method.runtime import *
single_threads()
from local_method.support_guard import install
install()
import argparse
import fcntl
import time
import traceback
from audit_feature_assets import inventory, validate_one
from local_method.reusable_geometry import patch_pairs


def run(file_id, cpu):
    if cpu not in os.sched_getaffinity(0):
        raise ValueError('Requested CPU is outside the existing allocation')
    os.sched_setaffinity(0, {cpu})
    os.nice(10)
    root = WORK/'audit/geometry_capacity_recovery'/file_id
    root.mkdir(parents=True, exist_ok=True)
    with (root/'run.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate = read(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json')
        if not gate['passed'] or gate['code']['sha256'] != sha(WORK/'code/local_method/reusable_geometry.py'):
            raise ValueError('Validated geometry code is required')
        matches = [r for r in inventory() if r['file_id'] == file_id]
        if len(matches) != 1:
            raise ValueError('Exactly one registered candidate slide is required')
        row = matches[0]
        checked = validate_one(row)
        if checked['status'] != 'verified_features_and_local_dictionary':
            raise ValueError('Feature and local dictionary verification must pass')
        identity = dict(file_id=file_id, patient_id=row['patient_id'],
                        code=artifact(__file__), validation=artifact(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json'),
                        support=artifact(WORK/'datasets/support'/file_id/'COMPLETE.json'))
        if reusable(root/'COMPLETE.json', identity):
            return read(root/'COMPLETE.json')
        if (root/'COMPLETE.json').exists():
            raise ValueError('Committed recovery record changed; preserve it for diagnosis')
        attempt = 0
        while True:
            attempt += 1
            state = dict(at=now(), pid=os.getpid(), input=identity, attempt=attempt,
                         CPU_affinity=[cpu], no_GPU_use=True,
                         original_committed_assets_preserved=True)
            try:
                resources = room()
                atomic_json(root/'STATUS.json', dict(state, stage='resuming_verified_chunks', resources=resources))
                directory = patch_pairs(row)
                receipt = read(directory/'COMPLETE.json')
                if not reusable(directory/'COMPLETE.json', receipt['input']):
                    raise ValueError('Recovered geometry failed its receipt checksum')
                value = dict(state, at=now(), passed=True, stage='verified_complete',
                             artifacts=[artifact(directory/'COMPLETE.json'), *receipt['artifacts']],
                             patches=receipt['patches'], edges=receipt['edges'])
                atomic_json(root/'COMPLETE.json', value)
                atomic_json(root/'STATUS.json', value)
                log('geometry_capacity_recovery_complete', file_id=file_id, patches=receipt['patches'])
                return value
            except ResourceCheckpoint as exc:
                pause = dict(state, at=now(), stage='capacity_pause', passed=False, error=repr(exc))
                atomic_json(root/'pauses'/f'{attempt:06d}.json', pause)
                atomic_json(root/'STATUS.json', pause)
                time.sleep(45)
            except Exception as exc:
                failure = dict(state, at=now(), stage='technical_failure', passed=False,
                               error=repr(exc), traceback=traceback.format_exc())
                atomic_json(root/'failures'/(object_sha(failure)+'.json'), failure)
                atomic_json(root/'STATUS.json', failure)
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file-id', required=True)
    parser.add_argument('--cpu', required=True, type=int)
    args = parser.parse_args()
    run(args.file_id, args.cpu)
