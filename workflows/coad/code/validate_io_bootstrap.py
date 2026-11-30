#!/usr/bin/env python3
"""Fresh interpreter smoke check of the exact inherited formal I/O environment."""
from local_method.runtime import *
single_threads()
import subprocess
import sys
import time


def probe():
    os.sched_setaffinity(0,{31})
    import io_execution, demand_execution
    from local_method.feature_provider import FeatureProvider
    assert io_execution._installed and demand_execution._installed
    provider=FeatureProvider(workers=0)
    tr=provider.lock['scope_blueprint']['outer'][0]['train']
    values=[]
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        i=provider.patient_ids.index(row['patient_id']);tick=time.monotonic()
        r=provider.physical(tr,i,full=False)
        values.append(dict(patient_id=row['patient_id'],receipt=r['receipt'],summary_sha256=object_sha(r['summary']),seconds=time.monotonic()-tick))
    deep=next(s for s in provider.demand_plan.scopes.values() if len(s['measurement_rows'])<len(provider.patient_ids))
    i=next(i for i in range(len(provider.patient_ids)) if i not in deep['measurement_rows'])
    try:provider.physical(deep['training_rows'],i)
    except ValueError as exc:assert 'Unmeasured rows requested' in str(exc)
    else:raise AssertionError('Unneeded patient accepted')
    atomic_json(WORK/'audit/IO_BOOTSTRAP_PROBE.json',dict(passed=True,at=now(),pid=os.getpid(),readings=values,
                demanded_patient_guard_passed=True,all_adapters_active=True,CPU_affinity=sorted(os.sched_getaffinity(0))))


def main():
    pp=WORK/'locks/ENGINEERING_ERRATUM_IO_EXECUTION_V1.json';policy=read(pp)
    env=os.environ.copy();env.update(policy['launch_environment'])
    subprocess.run([str(WORK/'env/numeric/bin/python'),__file__,'--probe'],cwd=WORK,env=env,check=True)
    result=read(WORK/'audit/IO_BOOTSTRAP_PROBE.json');assert result['passed']
    for r in result['readings']:
        assert artifact(r['receipt']['path'])==r['receipt']
        assert object_sha(read(Path(r['receipt']['path']).parent/'coarse_measurements.json'))==r['summary_sha256']
    atomic_json(WORK/'audit/IO_BOOTSTRAP_VALIDATION.json',dict(passed=True,at=now(),policy=artifact(pp),probe=artifact(WORK/'audit/IO_BOOTSTRAP_PROBE.json'),validator=artifact(__file__),GPU_processes_touched=False))
    log('io_bootstrap_validation_passed',readings=len(result['readings']))

if __name__=='__main__':
    if '--probe' in sys.argv:probe()
    else:main()
