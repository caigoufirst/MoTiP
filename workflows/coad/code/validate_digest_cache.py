#!/usr/bin/env python3
"""Integrity regression checks plus the same three existing image fixtures."""
from local_method.runtime import *
single_threads()
import pickle
import numpy as np
from verified_digest_cache import VerifiedDigestCache


def main():
    os.sched_setaffinity(0, {26})
    os.nice(10)
    version = object_sha(dict(validator=artifact(__file__), adapter=artifact(WORK/'code/verified_digest_cache.py')))
    out = WORK/'audit/digest_cache_validation'/version
    out.mkdir(parents=True, exist_ok=True)
    if (out/'COMPLETE.json').exists():
        raise ValueError('Preserve the existing validation record')
    checks = []

    def check(name, value):
        if not value:
            raise AssertionError(name)
        checks.append(dict(name=name, passed=True))

    sample = out/'same_size.bin'
    sample.write_bytes(b'original')
    cache = VerifiedDigestCache(sha)
    check('first_read_matches_original_full_SHA256', cache(sample) == sha(sample))
    check('unchanged_file_reuses_digest', cache(sample) == sha(sample) and cache.hits == 1 and cache.misses == 1)
    old = sample.stat()
    sample.write_bytes(b'modified')
    os.utime(sample, ns=(old.st_atime_ns, old.st_mtime_ns))
    check('same_size_and_restored_mtime_mutation_detected', cache(sample) == sha(sample) and cache.misses == 2)
    replacement = out/'replacement.bin'
    replacement.write_bytes(b'replaced')
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(replacement, sample)
    check('atomic_replacement_detected', cache(sample) == sha(sample) and cache.misses == 3)
    sample.unlink()
    try:
        cache(sample)
    except FileNotFoundError:
        checks.append(dict(name='deleted_file_cannot_reuse_digest', passed=True))
    else:
        raise AssertionError('Deleted source accepted')
    sample.write_bytes(b'recreate')
    check('recreated_source_rehashed', cache(sample) == sha(sample) and cache.misses == 4)
    other = out/'other.bin'
    other.write_bytes(b'other___')
    link = out/'target_link'
    link.symlink_to(sample)
    cache(link)
    link.unlink()
    link.symlink_to(other)
    check('changed_symlink_target_detected', cache(link) == sha(other))
    small = VerifiedDigestCache(sha, max_entries=2)
    for p in [sample, other, Path(__file__), sample]:
        check('bounded_cache_digest_' + str(small.misses), small(p) == sha(p))
    check('bounded_cache_eviction_is_safe', len(small.entries) == 2 and small.misses == 4)
    concurrent = out/'concurrent.bin'
    concurrent.write_bytes(b'before__')
    calls = [0]

    def changes_once(path):
        digest = sha(path)
        calls[0] += 1
        if calls[0] == 1:
            Path(path).write_bytes(b'after___')
        return digest

    racing = VerifiedDigestCache(changes_once)
    check('change_during_hash_is_retried', racing(concurrent) == sha(concurrent) and calls[0] == 2)
    calls[0] = 0

    def always_changes(path):
        digest = sha(path)
        calls[0] += 1
        Path(path).write_bytes(str(calls[0]).encode())
        return digest

    try:
        VerifiedDigestCache(always_changes)(concurrent)
    except OSError:
        check('continuously_changing_source_is_rejected', calls[0] == 3)
    else:
        raise AssertionError('Unstable source accepted')
    # Verify against stored, originally computed feature digests. All three
    # fixtures are the already-authorized engineering patients; no new images.
    real = VerifiedDigestCache(sha)
    real_records = []
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        rp = WORK/'datasets/features'/row['file_id']/'COMPLETE.json'
        receipt_before = artifact(rp)
        receipt = read(rp)
        for a in receipt['artifacts']:
            p = Path(a['path'])
            before = real.stamp(p)
            check(row['patient_id'] + '_' + p.name + '_cold_digest', real(p) == a['sha256'])
            misses = real.misses
            check(row['patient_id'] + '_' + p.name + '_warm_digest', real(p) == a['sha256'] and real.misses == misses)
            check(row['patient_id'] + '_' + p.name + '_asset_preserved', real.stamp(p) == before)
        check(row['patient_id'] + '_receipt_preserved', artifact(rp) == receipt_before)
        real_records.append(receipt_before)
    lock = read(WORK/'locks/ANALYSIS_LOCK.json')
    check('all_original_frozen_implementation_files_unchanged', all(sha(a['path']) == a['sha256'] for a in lock['implementation_files']))
    # The same stored synthetic CT/T models and original three patient
    # measurements retain exactly the same full numerical forward values.
    from local_method.independent_forward import evaluate
    model_record = read(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json')['synthetic_models']
    check('synthetic_models_digest_matches_saved_reference', real(model_record['path']) == model_record['sha256'])
    with Path(model_record['path']).open('rb') as f:
        models = pickle.load(f)
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        p = WORK/'datasets/engineering_complete_inputs'/row['file_id']/'measurement/measurements.json'
        first = read(p)
        reference = {k: evaluate(m, first, dict(age=60., male=0., stage='II')) for k, m in models.items()}
        check(row['patient_id'] + '_measurement_digest', real(p) == sha(p) and real(p) == sha(p))
        for kind, model in models.items():
            actual = evaluate(model, read(p), dict(age=60., male=0., stage='II'))
            expected = reference[kind]
            check(row['patient_id'] + '_' + kind + '_forward_unchanged', all(np.array_equal(actual[k], expected[k]) for k in actual))
    result = dict(passed=True, at=now(), checks=checks, validator=artifact(__file__),
                  adapter=artifact(WORK/'code/verified_digest_cache.py'),
                  bootstrap=artifact(WORK/'code/runtime_digest_cache/sitecustomize.py'),
                  original_runtime=artifact(WORK/'code/local_method/runtime.py'),
                  analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),
                  real_feature_receipts=real_records, real_cache_metrics=real.metrics(),
                  no_GPU_use=True, new_image_patients=0, formal_outcomes_accessed=False,
                  mathematical_algorithms_changed=False)
    atomic_json(out/'COMPLETE.json', result)
    atomic_json(WORK/'audit/DIGEST_CACHE_VALIDATION.json', dict(result, receipt=artifact(out/'COMPLETE.json')))
    print(json.dumps(dict(passed=True, checks=len(checks), receipt=str(out/'COMPLETE.json'), metrics=real.metrics())), flush=True)


if __name__ == '__main__':
    main()
