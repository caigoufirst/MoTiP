"""One-shot official CuPy entry; old WSI inference contracts remain intact.
This new version is not an automatic restart or a hot source replacement.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import stat
import subprocess
import time

import psutil

from .execution_policy import apply_memory_policy

SOURCE_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path('/data01/yixuandai/project/routes/contextmotifsurv_v1_6')
NAMESPACE = 'v16_3t_development_cell_graphs_2tb_v1'
SCHEMA = 'v16_3t_runtime_cpu_efficiency.1'
VERSIONED_ENTRY = 'scripts/v16_3t_efficient_run.py'
LOG_BOUND = 64 << 20
RECORD_BOUND = 64 << 10
REQUIRED_SOURCES = {
    'scripts/run_python_v16_3p.sh', 'scripts/v16_3t_run.py', 'scripts/v16_3t_infer.py',
    'scripts/v16_3t_supervise.py',
    *('src/contextmotifsurv_v16/v16_3t/'+name for name in (
        'controller.py','inference.py','context.py','replay.py','verification.py',
        'inference_parallel.py','inference_parallel_recovery_v2.py',
        'execution_policy.py','runtime_recovery_v3.py'))}

REQUIRED_SOURCES.update({'scripts/v16_3t_official_run.py', 'src/contextmotifsurv_v16/v16_3t/controller_batch4.py', 'src/contextmotifsurv_v16/v16_3t/runtime_batch4.py', 'src/contextmotifsurv_v16/v16_3t/cpu_pool.py', 'src/contextmotifsurv_v16/v16_3t/batch4_compute.py', 'src/contextmotifsurv_v16/v16_3t/setup_batch4.py', 'src/contextmotifsurv_v16/v16_3t/inference_parallel_spill_lean.py', 'src/contextmotifsurv_v16/v16_3t/throughput_commit.py', 'scripts/v16_3t_batch4_supervise.py', 'src/contextmotifsurv_v16/v16_3t/throughput_compute.py', 'src/contextmotifsurv_v16/v16_3t/inference_parallel_spill_batch4.py', 'src/contextmotifsurv_v16/v16_3t/inference_parallel_batch4.py', 'src/contextmotifsurv_v16/v16_3t/inference_parallel_lean.py'})

REQUIRED_SOURCES.update({'src/contextmotifsurv_v16/v16_3t/'+p for p in ('official_cupy.py','official_cupy_worker.py','official_pipeline.py','setup_official.py','controller_official.py','inference_parallel_official.py','inference_parallel_spill_official.py','runtime_official.py')})
REQUIRED_SOURCES.add('scripts/v16_3t_official_supervise.py')
REQUIRED_SOURCES.update({'src/contextmotifsurv_v16/v16_3t/'+p for p in (
    'streaming_commit.py', 'setup_streaming.py', 'controller_streaming.py',
    'inference_parallel_streaming.py', 'inference_parallel_spill_streaming.py', 'runtime_streaming.py')})
REQUIRED_SOURCES.update({'scripts/v16_3t_efficient_run.py', 'scripts/v16_3t_streaming_supervise.py'})
REQUIRED_SOURCES.update({'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'efficient_runtime.py', 'efficient_worker_logs.py', 'efficient_cpu_pool.py', 'efficiency_metrics.py',
    'efficient_tile_budget.py', 'efficient_commit.py', 'setup_efficient.py', 'controller_efficient.py',
    'runtime_efficient.py', 'inference_parallel_efficient.py', 'inference_parallel_spill_efficient.py')})
REQUIRED_SOURCES.update({'scripts/v16_3t_efficient_supervise.py', 'scripts/v16_3t_streaming_run.py'})

def regular(path):
    path = Path(path)
    value = path.lstat()
    if (path.resolve() != path or not stat.S_ISREG(value.st_mode)
            or value.st_nlink != 1 or value.st_uid != os.getuid()):
        raise ValueError('unshared owned regular recovery file required: '+str(path))
    return value


class PreallocatedOutput:
    def __init__(self, path, bound):
        self.path, self.bound, self.position = Path(path), bound, 0
        value = regular(self.path)
        if value.st_size != bound or value.st_blocks*512 < bound:
            raise ValueError('recovery output must be fully allocated and charged before launch')
        self.fd = os.open(self.path, os.O_RDWR | os.O_NOFOLLOW)
        opened = os.fstat(self.fd)
        if (opened.st_dev,opened.st_ino)!=(value.st_dev,value.st_ino):
            os.close(self.fd)
            raise ValueError('recovery output identity changed while opening')

    def write(self, data):
        if self.position+len(data)>self.bound:
            raise ValueError('controller stdout exceeded its finite allocated log')
        pending=memoryview(data)
        while pending:
            count=os.pwrite(self.fd,pending,self.position)
            if count<=0:raise OSError('short recovery log write')
            self.position+=count
            pending=pending[count:]

    def record(self, value):
        payload=(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
        if len(payload)>self.bound:raise ValueError('recovery receipt exceeds finite allocation')
        self.position=0
        self.write(payload.ljust(self.bound,b' '))
        os.fsync(self.fd)

    def close(self):
        if self.fd is not None:
            try:os.fsync(self.fd)
            finally:os.close(self.fd);self.fd=None


def other_route_processes():
    found=[]
    for process in psutil.process_iter():
        try:
            if process.pid==os.getpid() or process.uids().real!=os.getuid():continue
            command=process.cmdline()
            if 'python' not in process.name().lower() and not (
                    command and 'python' in Path(command[0]).name.lower()):continue
            if Path(process.cwd()).resolve().is_relative_to(SOURCE_ROOT):
                found.append({'pid':process.pid,'create_time':process.create_time()})
        except psutil.NoSuchProcess:continue
        except psutil.AccessDenied as error:raise RuntimeError('cannot establish a clean launch boundary') from error
    return found


def stop_owned(process, created):
    """Failure cleanup affects only this exact, newly launched child tree."""
    if process is None:return
    try:
        parent=psutil.Process(process.pid)
        if parent.create_time()!=created:raise RuntimeError('owned controller identity changed')
        owned=parent.children(recursive=True)+[parent]
    except psutil.NoSuchProcess:return
    for item in owned:
        try:item.terminate()
        except psutil.NoSuchProcess:pass
    _, alive=psutil.wait_procs(owned,timeout=10)
    for item in alive:
        try:item.kill()
        except psutil.NoSuchProcess:pass
    process.wait(timeout=10)


def launch_controller(allowed_cpus, environment):
    def child_setup():
        os.sched_setaffinity(0,allowed_cpus)
        signal.signal(signal.SIGINT,signal.SIG_DFL)
    with (SOURCE_ROOT/VERSIONED_ENTRY).open('rb') as program:
        return subprocess.Popen(['bash','scripts/run_python_v16_3p.sh'],
            stdin=program,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            cwd=SOURCE_ROOT,env=environment,start_new_session=True,preexec_fn=child_setup)


def supervise(directory, allowed_cpus, bindings):
    """All paths have been provisioned through the shared allocator beforehand."""
    directory=Path(directory)
    if other_route_processes():raise RuntimeError('another route Python is still alive; no launch')
    for name,expected in bindings.items():
        path=SOURCE_ROOT/name
        regular(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('recovery source binding changed: '+name)
    policy=apply_memory_policy()
    # It is a counted, single-core helper, with no periodic monitoring loop.
    if len(os.sched_getaffinity(0))!=1:raise ValueError('supervisor requires one CPU')
    outputs=[]
    process=created=None
    failure=None
    returncode=None
    try:
        for name,bound in (('controller.log',LOG_BOUND),('started.json',RECORD_BOUND),('finished.json',RECORD_BOUND)):
            outputs.append(PreallocatedOutput(directory/name,bound))
        log,started,finished=outputs
        environment=os.environ.copy()
        environment.pop('V16_EFFICIENCY_STAGED', None)
        environment.update(NUMPY_MADVISE_HUGEPAGE='0',V16_CPU_AFFINITY='0')
        started.record({'schema':SCHEMA,'status':'launching','UTC_epoch':time.time(),
            'supervisor_pid':os.getpid(),'automatic_restart':False})
        process=launch_controller(allowed_cpus,environment)
        created=psutil.Process(process.pid).create_time()
        identity={'pid':process.pid,'create_time':created}
        started.record({'schema':SCHEMA,'status':'running','UTC_epoch':time.time(),
            'controller':identity,'supervisor':{'pid':os.getpid(),'create_time':psutil.Process().create_time()},
            'memory_policy':policy,'official_entry_unchanged':False,'frozen_original_entry_files_unchanged':True,
            'versioned_entry':VERSIONED_ENTRY,'log_bound':LOG_BOUND,
            'maximum_all_task_python_processes':48,'extra_resident_python_processes':1})
        while True:
            block=os.read(process.stdout.fileno(),65536)
            if not block:break
            log.write(block)
        returncode=process.wait()
    except BaseException as error:
        failure=repr(error)
        stop_owned(process,created)
        raise
    finally:
        if len(outputs)==3:
            outputs[2].record({'schema':SCHEMA,'status':'supervisor_failure' if failure else
                ('controller_exited_successfully' if returncode==0 else 'controller_exited_with_failure'),
                'UTC_epoch':time.time(),'controller_pid':process.pid if process else None,
                'controller_create_time':created,'returncode':returncode,'error':failure,
                'log_bytes_written':outputs[0].position,'log_bound':LOG_BOUND,
                'automatic_restart':False})
        for output in outputs:output.close()
        if process is not None and process.stdout is not None:process.stdout.close()
    return returncode


def main():
    path=Path(os.environ['V16_3T_STREAMING_SPEC'])
    regular(path)
    permitted=DATA_ROOT/'provenance'/NAMESPACE/'engineering'
    if not path.is_relative_to(permitted):raise ValueError('recovery spec is outside charged provenance')
    spec=json.loads(path.read_text())
    if (spec.get('schema')!=SCHEMA or spec.get('source_root')!=str(SOURCE_ROOT)
            or spec.get('versioned_entry') != VERSIONED_ENTRY
            or spec.get('launch_once') is not True or spec.get('maximum_task_python_processes')!=48
            or spec.get('log_bound')!=LOG_BOUND or spec.get('record_bound')!=RECORD_BOUND
            or spec.get('batch4_only_for_fresh_WSIs') is not True
            or spec.get('official_cupy_only_for_fresh_WSIs') is not True
            or spec.get('streaming_commit_only_for_fresh_WSIs') is not True):
        raise ValueError('invalid exact recovery launch policy')
    bindings=spec['source_sha256']
    if (not REQUIRED_SOURCES.issubset(bindings) or any(Path(p).is_absolute() or '..' in Path(p).parts for p in bindings)):
        raise ValueError('recovery launch source set incomplete')
    from .official_cupy import upstream_binding
    if spec.get('official_cupy_binding') != upstream_binding():
        raise ValueError('official upstream or CuPy runtime differs from tested launch binding')
    cpus=spec['original_allowed_cpus']
    if (not cpus or any(type(cpu) is not int or cpu<0 for cpu in cpus) or 0 not in cpus
            or not set(os.sched_getaffinity(0)).issubset(cpus)):
        raise ValueError('invalid frozen host CPU allowance')
    lock_path=path.parent/'launch.lock'
    regular(lock_path)
    with lock_path.open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=json.loads((path.parent/'started.json').read_text())
        if started!={'status':'not_started'}:raise RuntimeError('one-shot recovery already attempted')
        return supervise(path.parent,cpus,bindings)
