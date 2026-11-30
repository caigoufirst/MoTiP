#!/usr/bin/env python3
"""Three-process complete measurement equality on the existing three pilots."""
from local_method.runtime import *
single_threads()
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from local_method.provider_pool import engineering_job


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(cpus[27:30]) if len(cpus)>=30 else {cpus[-1]});os.nice(10)
    version=object_sha(dict(validator=artifact(__file__),pool=artifact(WORK/'code/local_method/provider_pool.py')))
    tasks=[];expected={}
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        baseline=WORK/'datasets/engineering_complete_inputs'/row['file_id'];task=read(baseline/'parents/task.json')
        tasks.append((row,task,WORK/'datasets/provider_pool_validation'/version/row['file_id']))
        expected[row['file_id']]=object_sha(read(baseline/'measurement/measurements.json'))
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:actual=dict(pool.map(engineering_job,tasks))
    if actual!=expected:raise AssertionError('Process-isolated full input differs from independently verified serial baseline')
    atomic_json(WORK/'audit/PROVIDER_POOL_VALIDATION.json',dict(at=now(),passed=True,fixed_image_patients=3,checks=[dict(name='full_physical_measurements_bitwise_equal_serial',passed=True)],
                validator=artifact(__file__),pool=artifact(WORK/'code/local_method/provider_pool.py'),provider=artifact(WORK/'code/local_method/feature_provider.py'),actual=actual,formal_dictionary_fits=0))
    log('provider_pool_validation_passed')


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/PROVIDER_POOL_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
