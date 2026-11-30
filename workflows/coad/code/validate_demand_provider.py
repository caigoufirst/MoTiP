#!/usr/bin/env python3
"""Exercise the real provider against already-verified pilot inputs only."""
from local_method.runtime import *
single_threads()
import time
import numpy as np
from verified_digest_cache import activate as activate_digest


def main():
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {27 if 27 in cpus else cpus[-1]})
    os.nice(10)
    activate_digest(WORK/'locks/ENGINEERING_ERRATUM_DIGEST_CACHE_V1.json')
    from local_method.support_guard import install
    install()
    from local_method.feature_provider import FeatureProvider
    from measurement_demand import from_blueprint, DemandPlan
    from demand_execution import install_provider, install_guards, assert_measured
    lock = read(WORK/'locks/ANALYSIS_LOCK.json')
    plan = DemandPlan(from_blueprint(lock['scope_blueprint']))
    tr = lock['scope_blueprint']['outer'][0]['train']
    old = FeatureProvider(workers=0)
    pilots = read(WORK/'locks/pilot_plan.json')['patients']
    checks, before, timings = [], {}, []
    for row in pilots:
        index = old.patient_ids.index(row['patient_id'])
        d = old.dictionary(tr)
        rp = WORK/'datasets/representations'/d['id']/old.rows[index]['file_id']/'measurement/COARSE_COMPLETE.json'
        if not rp.exists():
            raise ValueError('Only an existing committed pilot input may be used')
        original_receipt = artifact(rp)
        start = time.monotonic()
        result = old.physical(tr, index, full=False)
        elapsed = time.monotonic()-start
        assert artifact(rp) == original_receipt
        before[index] = dict(summary_sha=object_sha(result['summary']), assignment=result['assignment'], receipt=result['receipt'],
                             dictionary_id=result['dictionary_id'], task=result['task'])
        timings.append(dict(patient_id=row['patient_id'], original_verified_read_seconds=elapsed))
        log('demand_provider_original_pilot_read', patient_id=row['patient_id'], seconds=elapsed)
    options = dict(workers_per_fold=6, scope_cache_max_scopes=32, scope_cache_bytes_per_fold=2*1024**3,
                   fold_cpu_affinity={str(f): list(range(f*6, (f+1)*6)) for f in range(5)})
    install_provider(plan, options)
    install_guards()
    new = FeatureProvider(workers=0)
    new.loaded_clusters = old.loaded_clusters
    new.dictionary_cache = old.dictionary_cache
    for j, (index, saved) in enumerate(before.items()):
        start = time.monotonic()
        result = new.physical(tr, index, full=False)
        timings[j]['adapted_verified_read_seconds'] = time.monotonic()-start
        assert object_sha(result['summary']) == saved['summary_sha']
        assert result['receipt'] == saved['receipt'] and result['dictionary_id'] == saved['dictionary_id']
        assert result['task'] == saved['task']
        for key, value in saved['assignment'].items():
            np.testing.assert_array_equal(value, result['assignment'][key])
        checks.append(dict(name='unchanged_real_pilot_summary_states_graph_identity_and_receipt', patient_id=new.patient_ids[index], passed=True))
    deep = next(s for s in plan.scopes.values() if len(s['measurement_rows']) < len(plan.patient_ids))
    absent = next(i for i in range(len(plan.patient_ids)) if i not in deep['measurement_rows'])
    try:
        new.physical(deep['training_rows'], absent)
        raise AssertionError('Unneeded scope-patient physical computation was accepted')
    except ValueError as exc:
        assert 'Unmeasured rows requested' in str(exc)
        checks.append(dict(name='real_provider_rejects_unregistered_scope_patient_before_dictionary_or_IO', passed=True))
    # Exercise exactly the installed batch dispatch logic, with a recording
    # executor instead of running additional patient computation.
    class RecordingPool:
        def __init__(self): self.jobs = []
        def map(self, fn, jobs, chunksize):
            assert chunksize == 1
            self.jobs = list(jobs)
            return iter((job[1], {'mock': True}, 'mock_not_a_receipt') for job in self.jobs)
    recorded = RecordingPool()
    new.pool, new.workers = recorded, 6
    original_dictionary = new.dictionary
    new.dictionary = lambda _: {'mock_dispatch_only': True}
    result = list(new.batch(deep['training_rows']))
    assert [r[0] for r in result] == deep['measurement_rows']
    assert all(tuple(job[0]) == tuple(deep['training_rows']) for job in recorded.jobs)
    new.dictionary, new.pool, new.workers = original_dictionary, None, 0
    checks.append(dict(name='installed_six_worker_dispatch_uses_exact_demand_rows_and_original_training_rows', passed=True,
                       dispatched=len(result), full_cohort=len(plan.patient_ids), mock_dispatch_only_no_saved_physical_results=True))
    assert new.execution_cache_limit == 2*1024**3 and new.execution_cache_scopes == 32
    version = object_sha(dict(validator=artifact(__file__), adapter=artifact(WORK/'code/demand_execution.py')))
    output = WORK/'audit/demand_provider_validation'/version/'COMPLETE.json'
    record = dict(at=now(), passed=True, checks=checks, timing_caveat='existing cache reads; not new-computation throughput', timings=timings,
                  adapter=artifact(WORK/'code/demand_execution.py'), validator=artifact(__file__),
                  analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'), real_patients_with_new_encoding=0,
                  formal_fits_or_outer_test_results=0, existing_pilot_measurements_unchanged=True)
    atomic_json(output, record)
    atomic_json(WORK/'audit/DEMAND_PROVIDER_VALIDATION.json', dict(record, immutable_receipt=artifact(output)))
    log('demand_provider_validation_passed', checks=len(checks))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        import traceback
        atomic_json(WORK/'audit/DEMAND_PROVIDER_VALIDATION.json', dict(at=now(), passed=False, error=repr(exc), traceback=traceback.format_exc()))
        raise
