#!/usr/bin/env python3
from local_method.runtime import *
single_threads()
import sys
import subprocess
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def probe():
    os.sched_setaffinity(0,{31})
    import ap_execution as ap
    import packed_ap_measurement as packed
    import demand_execution
    from local_method import feature_provider as fp, full_measurement as fm, state_store, provider_pool, training_panel, complete_model
    assert ap._installed and demand_execution._installed
    assert fp.measure.__wrapped__ is packed.measure and fm.measure is packed.measure and state_store.measure is packed.measure
    assert training_panel.select_panel is complete_model.select_panel
    assert demand_execution.materialize_required is ap.materialize_required
    p=fp.FeatureProvider(workers=0);tr=p.lock['scope_blueprint']['outer'][0]['train']
    values=[]
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        index=p.patient_ids.index(row['patient_id']);tick=time.monotonic();token=ap._training.set(True)
        try:r=p.physical(tr,index,full=True)
        finally:ap._training.reset(token)
        assert not ap._training.get()
        values.append(dict(patient_id=row['patient_id'],receipt=r['receipt'],summary_sha256=object_sha(r['summary']),seconds=time.monotonic()-tick))
    row=read(WORK/'locks/pilot_plan.json')['patients'][2];index=p.patient_ids.index(row['patient_id'])
    with ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),initializer=provider_pool.initialize,initargs=(str(p.lock_path),)) as pool:
        i,summary,digest=pool.submit(ap.materialize_required,(tr,index,True)).result(timeout=900)
    assert i==index and digest==values[2]['receipt']['sha256'] and object_sha(summary)==values[2]['summary_sha256']
    deep=next(s for s in p.demand_plan.scopes.values() if len(s['measurement_rows'])<len(p.patient_ids))
    unused=next(i for i in range(len(p.patient_ids)) if i not in deep['measurement_rows'])
    try:p.physical(deep['training_rows'],unused,full=True)
    except ValueError as exc:assert 'Unmeasured rows requested' in str(exc)
    else:raise AssertionError('Unused patient accepted')
    atomic_json(WORK/'audit/AP_BOOTSTRAP_PROBE.json',dict(passed=True,at=now(),pid=os.getpid(),readings=values,
                spawn_worker_full_input_identical=True,context_reset_verified=True,demand_guard_passed=True,
                graph_measurement_aliases_verified=True,CPU_affinity=sorted(os.sched_getaffinity(0))))


def main():
    pp=WORK/'locks/ENGINEERING_ERRATUM_AP_EXECUTION_V1.json';policy=read(pp)
    env=os.environ.copy();env.update(policy['launch_environment'])
    subprocess.run([str(WORK/'env/numeric/bin/python'),__file__,'--probe'],cwd=WORK,env=env,check=True)
    result=read(WORK/'audit/AP_BOOTSTRAP_PROBE.json');assert result['passed']
    for r in result['readings']:
        assert artifact(r['receipt']['path'])==r['receipt']
        assert object_sha(read(Path(r['receipt']['path']).parent/'measurements.json'))==r['summary_sha256']
    atomic_json(WORK/'audit/AP_BOOTSTRAP_VALIDATION.json',dict(passed=True,at=now(),policy=artifact(pp),
                probe=artifact(WORK/'audit/AP_BOOTSTRAP_PROBE.json'),validator=artifact(__file__),GPU_processes_touched=False))
    log('AP_bootstrap_validation_passed',readings=len(result['readings']))

if __name__=='__main__':
    if '--probe' in sys.argv:probe()
    else:main()
