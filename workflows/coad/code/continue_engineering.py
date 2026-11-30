#!/usr/bin/env python3
"""Continuously watch host GPUs and resume the three locked engineering pilots.

The resource monitor never creates a CUDA context. Occupied devices cause a
persistent wait, not an exit. Numerical/implementation failures remain failures.
The missing formal analysis rules are not bypassed by this engineering queue.
"""
from local_method.runtime import *
single_threads()
import fcntl
import re
import signal
import subprocess
import sys
import threading
import time

POLL_SECONDS=60


def main():
    lease=(WORK/'locks/engineering_continuation.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
    from local_method.encoder import gpu_snapshot
    wh=WORK/'env/locked_wheelhouse';statepath=WORK/'audit/ENGINEERING_CONTINUATION.json'
    if statepath.exists():
        previous=read(statepath)
        atomic_json(WORK/'audit'/('ENGINEERING_CONTINUATION.previous.'+str(previous['pid'])+'.json'),previous)
    base=dict(pid=os.getpid(),pid_namespace=str(Path('/proc/self/ns/pid').readlink()),
        started_at=now(),script_sha256=sha(__file__),patient_limit=3,formal_fitting_allowed=False,
        max_GPU=1,pilot_CPU_workers=4,numeric_threads=1,poll_seconds=POLL_SECONDS,
        active_CPU_affinity=sorted(os.sched_getaffinity(0)),busy_GPU_action='wait_and_retry')
    stop=threading.Event();monitor_path=WORK/'audit/GPU_MONITOR.json';outcome='interrupted'
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())

    def state(stage,**kw):
        atomic_json(statepath,dict(base,at=now(),stage=stage,**kw))
        log('engineering_continuation',stage=stage,**kw)

    def monitor():
        sequence=0
        while not stop.is_set():
            sequence+=1
            try:
                snapshot=gpu_snapshot()
                record=dict(base,**snapshot,active=True,poll_ok=True,sequence=sequence,
                    idle_devices=[g['uuid'] for g in snapshot['devices'] if g['idle']],
                    CUDA_context_created_by_monitor=False)
            except Exception as ex:
                record=dict(base,at=now(),active=True,poll_ok=False,sequence=sequence,
                    error=repr(ex),idle_devices=[],CUDA_context_created_by_monitor=False)
            atomic_json(monitor_path,record)
            with (WORK/'logs/GPU_MONITOR.jsonl').open('a') as f:
                f.write(json.dumps(record,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
            stop.wait(POLL_SECONDS)

    def run(argv,label,retry_resource=False):
        if stop.is_set():raise InterruptedError('Controller stop requested')
        state(label,argv=list(map(str,argv)))
        with (WORK/'logs'/('continuation_'+label+'.log')).open('a') as logf:
            logf.write('\n'+json.dumps(dict(at=now(),controller_pid=os.getpid(),argv=list(map(str,argv))))+'\n')
            logf.flush()
            child=subprocess.Popen(list(map(str,argv)),stdout=logf,stderr=subprocess.STDOUT,
                cwd=WORK,start_new_session=True)
            try:
                while child.poll() is None:
                    if stop.wait(1):raise InterruptedError('Controller stop requested')
            finally:
                if child.poll() is None:
                    # Only this controller's own process group is managed.
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait()
        if retry_resource and child.returncode==75:return False
        if child.returncode:raise RuntimeError(f'{label} failed with exit {child.returncode}; log preserved')
        return True

    def wait_resources(patient):
        while not stop.is_set():
            try:
                available=room();snapshot=gpu_snapshot()
                idle=[g for g in snapshot['devices'] if g['idle']]
                if idle:
                    state('GPU_available',patient_id=patient,eligible_GPU_UUIDs=[g['uuid'] for g in idle],**available)
                    return
                reason='No unoccupied GPU; all other compute jobs remain untouched'
            except Exception as ex:reason=repr(ex)
            state('waiting_for_GPU',patient_id=patient,reason=reason,next_check_seconds=POLL_SECONDS)
            if stop.wait(POLL_SECONDS):break
        raise InterruptedError('Controller stop requested')

    thread=threading.Thread(target=monitor,name='COAD_GPU_monitor',daemon=True);thread.start()
    try:
        receipt_names=['NUMERIC_DOWNLOAD_RECEIPT.json','DOWNLOAD_RECEIPT.json','TRAINING_EXTRA_DOWNLOAD_RECEIPT.json']
        while True:
            missing=[name for name in receipt_names if not (wh/name).exists() or not read(wh/name).get('passed')]
            if not missing:break
            active=[]
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:
                    args=(proc/'cmdline').read_bytes().split(b'\0')
                    if any(a.endswith(b'/download_locked_wheels.py') for a in args):active.append(int(proc.name))
                except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if not active:raise RuntimeError('No downloader remains for missing verified receipts: '+str(missing))
            state('waiting_for_verified_training_wheels',downloader_pids=active,missing_receipts=missing)
            if stop.wait(POLL_SECONDS):raise InterruptedError('Controller stop requested')
        inputs=[];expected_lock=sha(WORK/'env/local_training/uv.lock')
        for name in receipt_names:
            r=read(wh/name)
            if r['lock_sha256']!=expected_lock:raise RuntimeError('Downloader used a different frozen environment lock')
            inputs.extend(r['records'])
        local={x['name'].lower():x for x in inputs}
        if 'torch' not in local or 'torchvision' not in local:raise RuntimeError('Frozen CUDA wheels are absent')
        room()
        for x in inputs:
            if sha(x['path'])!=x['sha256']:raise RuntimeError('Local wheel changed after download receipt')
        source=(WORK/'env/local_training.lock.txt').read_text();blocks=[]
        for block in re.split(r'(?=^[A-Za-z0-9_-]+==)',source,flags=re.M):
            m=re.match(r'([A-Za-z0-9_-]+)==',block)
            if m and m[1].lower() in local:
                x=local[m[1].lower()];blocks.append(f'{m[1]} @ {Path(x["path"]).as_uri()} --hash=sha256:{x["sha256"]}\n')
            else:blocks.append(block)
        lock=WORK/'env/local_training.local.lock.txt';lock.write_text(''.join(blocks))
        py=WORK/'env/training/bin/python';uv=WORK/'env/bootstrap/bin/uv'
        run([uv,'pip','sync',lock,'--python',py,'--default-index','https://pypi.org/simple','--offline',
            '--require-hashes','--only-binary',':all:','--cache-dir',WORK/'env/cache'],'install_training_environment')
        run([py,WORK/'code/audit_training_environment.py'],'validate_training_environment')
        rows=read(WORK/'locks/pilot_plan.json')['patients']
        if not 1<=len(rows)<=3:raise ValueError('Locked engineering patient ceiling violated')
        for row in rows:
            patient=row['patient_id'];label='encode_'+patient
            argv=[py,WORK/'code/run_cross_cancer.py','pilot-encode','--patient',patient,'--batch','8']
            # A prior completion is validated by the encoder before any GPU check.
            # Otherwise no CUDA child is started until an idle card is observed.
            if (WORK/'datasets/features'/row['file_id']/'COMPLETE.json').exists():
                if run(argv,label,retry_resource=True):continue
            while True:
                wait_resources(patient)
                if run(argv,label,retry_resource=True):break
                state('GPU_launch_race_retry',patient_id=patient,exit_code=75)
                if stop.wait(POLL_SECONDS):raise InterruptedError('Controller stop requested')
        run([py,WORK/'code/run_cross_cancer.py','pilot-local'],'local_K50_three_locked_pilots')
        outcome='engineering_GPU_queue_completed'
        state('checkpoint_engineering_graph_and_analysis_rule_pending',
            reason='Three encodings and local dictionaries complete; full graph/perturbation pilot and missing reference rules remain',passed=False)
    except InterruptedError as ex:
        state('checkpoint_interrupted',error=repr(ex),passed=False)
    except Exception as ex:
        outcome='checkpoint_failure';state(outcome,error=repr(ex),passed=False);raise
    finally:
        stop.set();thread.join(timeout=45)
        latest=read(monitor_path) if monitor_path.exists() else {}
        atomic_json(monitor_path,dict(latest,at=now(),active=False,controller_outcome=outcome))
        subprocess.run([sys.executable,str(WORK/'code/write_status_report.py')],cwd=WORK)


if __name__=='__main__':main()
