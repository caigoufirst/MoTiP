#!/usr/bin/env python3
"""GPU admission and persistent-controller checks using isolated synthetic hosts."""
from local_method.runtime import *
single_threads()
from types import SimpleNamespace
from unittest.mock import patch
import importlib
import subprocess
import tempfile
import threading


def main():
    from local_method import encoder
    controller=importlib.import_module('continue_engineering')
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    def snapshot(gpu_line,process_line=''):
        with patch.object(encoder.subprocess,'run',side_effect=[
            SimpleNamespace(returncode=0,stdout=gpu_line,stderr=''),
            SimpleNamespace(returncode=0,stdout=process_line,stderr='')]):
            return encoder.gpu_snapshot()
    check('idle_host_eligible',snapshot('0, GPU-a, synthetic, 0, 32000, 32000, 0')['devices'][0]['idle'])
    check('zero_utilization_existing_process_rejected',not snapshot('0, GPU-a, synthetic, 100, 31900, 32000, 0','GPU-a, 123')['devices'][0]['idle'])
    check('unused_memory_not_sufficient_when_compute_busy',not snapshot('0, GPU-a, synthetic, 100, 31900, 32000, 100')['devices'][0]['idle'])
    check('orphan_memory_occupancy_rejected',not snapshot('0, GPU-a, synthetic, 512, 31488, 32000, 0')['devices'][0]['idle'])
    with patch.object(encoder.subprocess,'run',return_value=SimpleNamespace(returncode=1,stdout='',stderr='synthetic unavailable')):
        try:encoder.gpu_snapshot()
        except RuntimeError:unavailable=True
        else:unavailable=False
    check('NVML_failure_never_admits',unavailable)
    with patch.object(encoder.subprocess,'run',side_effect=[SimpleNamespace(returncode=0,stdout='0, GPU-a, synthetic, 0, 32000, 32000, 0',stderr=''),subprocess.CalledProcessError(1,['synthetic'])]):
        try:encoder.gpu_snapshot()
        except subprocess.CalledProcessError:unknown=True
        else:unknown=False
    check('unknown_compute_inventory_never_admits',unknown)

    # Exercise real queue control with fake executables and synthetic host states.
    # All fixture files live in an isolated directory and never become receipts
    # for real data, an installed environment, or a CUDA numerical validation.
    for failure in (False,True):
        with tempfile.TemporaryDirectory(prefix='gpu_monitor_fixture_',dir=WORK/'audit') as directory:
            fixture=Path(directory)
            for rel in ['locks','audit','logs','env/locked_wheelhouse','env/local_training','code']:(fixture/rel).mkdir(parents=True,exist_ok=True)
            (fixture/'env/local_training/uv.lock').write_text('synthetic lock, not an environment')
            (fixture/'env/local_training.lock.txt').write_text('torch==synthetic\ntorchvision==synthetic\n')
            records=[]
            for name in ('torch','torchvision'):
                p=fixture/'env/locked_wheelhouse'/(name+'.whl');p.write_bytes(b'SYNTHETIC NOT A WHEEL')
                records.append(dict(name=name,path=str(p),sha256=sha(p)))
            for name in ['NUMERIC_DOWNLOAD_RECEIPT.json','DOWNLOAD_RECEIPT.json','TRAINING_EXTRA_DOWNLOAD_RECEIPT.json']:
                atomic_json(fixture/'env/locked_wheelhouse'/name,dict(passed=True,lock_sha256=sha(fixture/'env/local_training/uv.lock'),records=records))
            rows=[dict(patient_id='SYNTHETIC_'+str(i),file_id='fixture_'+str(i)) for i in range(3)]
            atomic_json(fixture/'locks/pilot_plan.json',dict(patients=rows))
            calls=[];snapshots=[];encode_calls=[];mutex=threading.Lock()
            def fake_snapshot():
                with mutex:
                    idle=len(snapshots)>=5;snapshots.append(idle)
                return dict(at=now(),devices=[dict(uuid='SYNTHETIC_GPU',idle=idle)],policy='SYNTHETIC TEST')
            class FakeChild:
                def __init__(self,argv,**kwargs):
                    calls.append(argv);self.pid=-1;self.returncode=0
                    if 'pilot-encode' in argv:
                        encode_calls.append(argv)
                        if failure:self.returncode=2
                        elif len(encode_calls)==1:self.returncode=75
                def poll(self):return self.returncode
            with patch.object(controller,'WORK',fixture),patch.object(controller,'POLL_SECONDS',0.005),patch.object(encoder,'gpu_snapshot',side_effect=fake_snapshot),patch.object(controller.subprocess,'Popen',side_effect=FakeChild),patch.object(controller.subprocess,'run',return_value=SimpleNamespace(returncode=0)),patch.object(controller.signal,'signal'):
                try:controller.main()
                except RuntimeError:
                    if not failure:raise
            state=read(fixture/'audit/ENGINEERING_CONTINUATION.json')
            monitor=read(fixture/'audit/GPU_MONITOR.json')
            if failure:
                check('real_job_failure_is_not_silently_retried',len(encode_calls)==1 and state['stage']=='checkpoint_failure' and not monitor['active'])
            else:
                check('busy_wait_then_launch_race_retries_three_locked_patients',len(encode_calls)==4 and state['stage']=='checkpoint_engineering_graph_and_analysis_rule_pending')
                check('queue_stops_monitor_after_completion',not monitor['active'] and monitor['controller_outcome']=='engineering_GPU_queue_completed')
                check('local_dictionary_runs_once_after_all_encoders',sum('pilot-local' in a for a in calls)==1 and 'pilot-local' in calls[-1])
                check('monitor_persists_multiple_busy_and_idle_samples',len(snapshots)>5 and monitor['CUDA_context_created_by_monitor'] is False)
    result=dict(at=now(),passed=True,checks=checks,scope='synthetic GPU admission and scheduler only; no CUDA or COAD response generated',
        code_hashes={str(p.relative_to(WORK)):sha(p) for p in [Path(__file__),WORK/'code/continue_engineering.py',WORK/'code/local_method/encoder.py',WORK/'code/run_cross_cancer.py']})
    atomic_json(WORK/'audit/GPU_MONITOR_VALIDATION.json',result)
    log('GPU_monitor_validation_passed',checks=len(checks))


if __name__=='__main__':main()
