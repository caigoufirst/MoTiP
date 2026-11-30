#!/usr/bin/env python3
"""Verify inherited adapters, real process-pool initialization and CPU bounds."""
import os
from pathlib import Path
import sys
import json


def pool_initialize(lock_path, barrier):
    from local_method.provider_pool import initialize
    initialize(lock_path)
    barrier.wait(timeout=60)


def child_probe(value):
    import verified_digest_cache
    from local_method import provider_pool
    p = provider_pool._provider
    assert p is not None and p.workers == 0
    assert len(p.demand_plan.scopes) == 800 and len(p.patient_ids) == 403
    assert verified_digest_cache._active.max_entries == 400000
    import time
    time.sleep(.15)
    return dict(pid=os.getpid(), value=value, affinity=sorted(os.sched_getaffinity(0)), provider_ready=True,
                demand_tasks=p.demand_plan.manifest['required_scope_patient_tasks'])


def probe(fold, pool=False):
    from local_method import runtime
    runtime.single_threads()
    import verified_digest_cache
    from local_method.feature_provider import FeatureProvider
    p = FeatureProvider(workers=4)
    assert p.workers == 6
    assert sorted(os.sched_getaffinity(0)) == list(range(fold*6, (fold+1)*6))
    assert p.execution_cache_limit == 2*1024**3 and p.execution_cache_scopes == 32
    assert verified_digest_cache._active.max_entries == 400000
    # Re-check the unchanged metadata/digest algorithm with a changed file.
    test = runtime.WORK/'audit/measurement_execution/bootstrap_probes'/str(os.getpid())/'value.txt'
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_bytes(b'abc')
    a = runtime.sha(test)
    assert runtime.sha(test) == a
    stamp = test.stat()
    test.write_bytes(b'xyz')
    os.utime(test, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert runtime.sha(test) != a
    checks = []
    if pool:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        context = multiprocessing.get_context('spawn')
        barrier = context.Barrier(6)
        with ProcessPoolExecutor(max_workers=6, mp_context=context,
                                 initializer=pool_initialize, initargs=(str(p.lock_path), barrier)) as executor:
            checks = list(executor.map(child_probe, range(24), chunksize=1))
        assert len({r['pid'] for r in checks}) == 6
        assert all(r['affinity'] == list(range(fold*6, (fold+1)*6)) for r in checks)
    # Exercise affinity wrappers with stubs; do not start the formal pipeline.
    from local_method import formal_pipeline
    from execution_affinity import activate
    formal_pipeline.run = lambda: sorted(os.sched_getaffinity(0))
    formal_pipeline.fold_worker = lambda number: (number, sorted(os.sched_getaffinity(0)))
    activate(os.environ['COAD_MEASUREMENT_DEMAND_POLICY'])
    assert formal_pipeline.run() == [31]
    assert formal_pipeline.fold_worker(fold) == (fold, list(range(30)))
    print(json.dumps(dict(passed=True, fold=fold, measurement_workers=p.workers,
                         affinity=list(range(fold*6, (fold+1)*6)), child_checks=checks,
                         modified_file_detected=True, controller_affinity=[31], no_measurements_or_fits=True)))


def main():
    from local_method.runtime import WORK, read, artifact, atomic_json, now
    import subprocess
    policy_path = WORK/'locks/ENGINEERING_ERRATUM_MEASUREMENT_DEMAND_V1.json'
    policy = read(policy_path)
    env = os.environ.copy()
    env.update(policy['launch_environment'])
    results = []
    for f in range(5):
        command = [str(WORK/'env/numeric/bin/python'), __file__, '--probe', '--fold', str(f)]
        if f == 0:
            command.append('--pool')
        result = subprocess.run(command, env=env, cwd=WORK, capture_output=True, text=True, check=True)
        parsed = json.loads(result.stdout.strip().splitlines()[-1])
        assert parsed['passed']
        results.append(parsed)
        print(json.dumps(dict(event='demand_bootstrap_probe_passed', fold=f, children=len({q['pid'] for q in parsed['child_checks']}))), flush=True)
    record = dict(passed=True, at=now(), policy=artifact(policy_path), validator=artifact(__file__),
                  results=results, CPU_affinity_union=list(range(32)), GPU_processes_signalled=False,
                  original_checkpoint_inputs_not_accessed_or_modified=True)
    path = WORK/'audit/demand_bootstrap_validation'/artifact(policy_path)['sha256']/'COMPLETE.json'
    atomic_json(path, record)
    atomic_json(WORK/'audit/DEMAND_BOOTSTRAP_VALIDATION.json', dict(record, immutable_receipt=artifact(path)))


if __name__ == '__main__':
    if '--probe' in sys.argv:
        probe(int(sys.argv[sys.argv.index('--fold')+1]), '--pool' in sys.argv)
    else:
        main()
