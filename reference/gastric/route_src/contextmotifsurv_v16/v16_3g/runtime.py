"""Single-core stdin Python execution, reservation, and bounded resource records."""
import os
import json
import time
import threading
import traceback
import fcntl
from pathlib import Path
import psutil
from . import common as c

THREAD_ENV = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS',
              'OMP_THREAD_LIMIT','ARROW_NUM_THREADS')

def configure():
    for key in THREAD_ENV: os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from ..execution_resources import python_identity, validate_worker_pools
    python_identity()
    assert psutil.Process().cmdline() == ['python']
    assert len(os.sched_getaffinity(0)) == 1
    validate_worker_pools([1])
    import pyarrow as pa
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1)

def tree_bytes(root):
    if not root.exists(): return 0
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())

class Monitor:
    def __init__(self, task):
        self.task = task.replace('/', '__')
        self.pid = os.getpid(); self.start = time.monotonic()
        self.p = psutil.Process(); self.last = {}; self.stop = threading.Event()
        self.rows = []; self.violation = None
        self.path = c.LOG/'resources'/f'{self.task}.{self.pid}.{time.time_ns()}'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.disk_before = tree_bytes(c.RESULT)
        self.disk_tick = self.start
        self.disk_current = self.disk_before
        self.cpu_before = sum(self.p.cpu_times()[:2])
    def sample(self):
        tick = time.monotonic()
        if tick-self.disk_tick >= 30:
            self.disk_current = tree_bytes(c.RESULT)
            self.disk_tick = tick
        processes = [self.p] + self.p.children(recursive=True)
        if len(processes) > 32: raise RuntimeError('process tree exceeds worker allowance')
        for proc in processes:
            try:
                cpu = sum(proc.cpu_times()[:2]); old = self.last.get(proc.pid)
                dt = None if old is None else tick-old[0]
                pct = None if dt is None or dt < .25 else 100*(cpu-old[1])/dt
                self.last[proc.pid] = (tick,cpu)
                row = {'UTC':c.now(),'task':self.task,'pid':proc.pid,
                       'comm':proc.name(),'cmdline':proc.cmdline(),'threads':proc.num_threads(),
                       'CPU_percent':pct,'cpu_seconds':cpu,'rss_bytes':proc.memory_info().rss,
                       'affinity':proc.cpu_affinity(),'elapsed_seconds':tick-self.start,
                       'result_disk_bytes_last_sample':self.disk_current,
                       'disk_sample_age_seconds':tick-self.disk_tick}
            except (psutil.NoSuchProcess, psutil.ZombieProcess): continue
            self.rows.append(row)
            with Path(str(self.path)+'.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            if row['comm'] != 'python' or row['cmdline'] != ['python'] or len(row['affinity']) != 1 or (pct is not None and pct > 200):
                self.violation = row
                c.write_json(Path(str(self.path)+'.violation.json'),row)
                os.kill(self.pid,15)
    def loop(self):
        while not self.stop.wait(1): self.sample()
    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop,daemon=True); self.thread.start()
        return self
    def __exit__(self,*exc):
        self.stop.set(); self.thread.join(); self.sample()
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
        c.write_json(Path(str(self.path)+'.summary.json'),{
            'task':self.task,'pid':self.pid,'wall_seconds':time.monotonic()-self.start,
            'cpu_seconds_interval':sum(self.p.cpu_times()[:2])-self.cpu_before,
            'cpu_seconds_process_cumulative':sum(self.p.cpu_times()[:2]),
            'peak_CPU_percent':max((r['CPU_percent'] for r in self.rows if r['CPU_percent'] is not None),default=None),
            'peak_rss_bytes':max(r['rss_bytes'] for r in self.rows),
            'peak_threads':max(r['threads'] for r in self.rows),'samples':len(self.rows),
            'disk_bytes_before':self.disk_before,'disk_bytes_after':tree_bytes(c.RESULT),
            'library_pools':pools,'all_library_threads_one':all(x['num_threads']==1 for x in pools),
            'violation':self.violation,'GPU_count':0,
            'monitor_scope':'execution interval; imports before configure and editor/tool/agent reading outside this interval are not monitored'})

def execute(task, function):
    limits = configure()
    c.LOG.mkdir(parents=True, exist_ok=True)
    # A single execution process initially; reservation prevents accidental double driver starts.
    lock = (c.LOG/(task.replace('/','__')+'.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with Monitor(task):
        try: return function()
        except BaseException as exc:
            c.write_json(c.LOG/'failures'/f'{task.replace("/","__")}.{time.time_ns()}.json',
                {'UTC':c.now(),'task':task,'error':repr(exc),'traceback':traceback.format_exc(),
                 'same_scientific_configuration_recovery_only':True})
            raise
