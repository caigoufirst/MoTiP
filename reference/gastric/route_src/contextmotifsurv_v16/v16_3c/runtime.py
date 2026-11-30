"""One-core, parameter-free Python workers and per-PID resource evidence."""
import os
import sys
import json
import time
import threading
import traceback
import subprocess
from pathlib import Path
import psutil
from . import common as c

THREAD_ENV = ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
              'NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','ARROW_NUM_THREADS']

def configure():
    for key in THREAD_ENV: os.environ[key]='1'
    import pyarrow as pa
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    from threadpoolctl import threadpool_limits
    limits=threadpool_limits(limits=1)
    if len(os.sched_getaffinity(0))>2: raise RuntimeError('affinity exceeds two logical CPUs')
    p=psutil.Process()
    if p.name()!='python' or p.cmdline()!=['python']: raise RuntimeError(f'raw identity violation: {p.name()} {p.cmdline()}')
    return limits

class Monitor:
    def __init__(self, task):
        task = task.replace('/', '__')
        self.task=task; self.pid=os.getpid(); self.started=time.monotonic(); self.stop=threading.Event()
        self.path=c.LOG/'resources'/f'{task}.{self.pid}.{time.time_ns()}'
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.records=[]; self.violation=None; self.p=psutil.Process(); self.last=None
    def sample(self):
        now=time.monotonic(); t=self.p.cpu_times(); cpu=t.user+t.system
        elapsed=None if self.last is None else now-self.last[0]
        # Linux CPU counters are quantized; sub-250ms endpoint deltas are not rates.
        usage=None if elapsed is None or elapsed<.25 else 100*(cpu-self.last[1])/elapsed
        self.last=(now,cpu)
        row={'UTC':c.now(),'task':self.task,'pid':self.pid,'comm':self.p.name(),'cmdline':self.p.cmdline(),
             'CPU_percent':usage,'cpu_seconds':cpu,'threads':self.p.num_threads(),
             'affinity':self.p.cpu_affinity(),'rss_bytes':self.p.memory_info().rss}
        self.records.append(row)
        with Path(str(self.path)+'.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        if len(row['affinity'])>2 or row['comm']!='python' or row['cmdline']!=['python'] or (usage is not None and usage>200):
            self.violation=row
            c.write_json(Path(str(self.path)+'.violation.json'),row)
            os.kill(self.pid,15)
    def loop(self):
        while not self.stop.wait(1): self.sample()
    def __enter__(self):
        self.sample(); self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start(); return self
    def __exit__(self,*exc):
        self.stop.set(); self.thread.join(); self.sample()
        from threadpoolctl import threadpool_info
        pools=threadpool_info()
        summary={'task':self.task,'pid':self.pid,'wall_seconds':time.monotonic()-self.started,
                 'peak_CPU_percent':max((r['CPU_percent'] for r in self.records if r['CPU_percent'] is not None), default=None),
                 'peak_rss_bytes':max(r['rss_bytes'] for r in self.records),'cpu_seconds':self.records[-1]['cpu_seconds'],
                 'peak_threads':max(r['threads'] for r in self.records),'samples':len(self.records),
                 'violation':self.violation,'library_pools':pools,'all_library_threads_one':all(p['num_threads']==1 for p in pools),
                 'raw_identity_verified':True,'affinity':self.p.cpu_affinity()}
        c.write_json(Path(str(self.path)+'.summary.json'),summary)

def execute(task, function):
    limits=configure()
    with Monitor(task):
        try: return function()
        except BaseException as exc:
            c.write_json(c.LOG/'failures'/f'{task}.{os.getpid()}.{time.time_ns()}.json',
                         {'task':task,'UTC':c.now(),'error':repr(exc),'traceback':traceback.format_exc(),'same_configuration_recovery_only':True})
            raise

def available_cpus():
    result=[]
    for part in os.environ.get('V16_ORIGINAL_ALLOWED_CPUS','0').split(','):
        ab=part.split('-'); result.extend(range(int(ab[0]),int(ab[-1])+1))
    return result

def spawn(code, task, cpu, extra_env=None):
    task = task.replace('/', '__')
    env=os.environ.copy(); env.update({k:'1' for k in THREAD_ENV})
    env['V16_TASK_NAME']=task
    if extra_env: env.update({str(k):str(v) for k,v in extra_env.items()})
    env['PYTHONDONTWRITEBYTECODE']='1'; env['PYTHONNOUSERSITE']='1'
    env['CUDA_VISIBLE_DEVICES']=''
    logfile=c.LOG/'worker_stdout'/f'{task}.{time.time_ns()}.log'; logfile.parent.mkdir(parents=True,exist_ok=True)
    prefix=f'import os\nos.sched_setaffinity(0, [{int(cpu)}])\n'
    stream=logfile.open('w')
    proc=subprocess.Popen(['python'],executable=str(c.PYTHON),stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=c.ROOT)
    proc.stdin.write((prefix+code+'\n').encode()); proc.stdin.close(); stream.close()
    return proc,logfile

def pool(jobs,workers=12):
    """jobs is (task, Python source); children all use stdin with no arguments."""
    assert 1<=workers<=28
    cpus=available_cpus(); pending=list(jobs); running={}; receipts=[]
    while pending or running:
        used={v[2] for v in running.values()}
        while pending and len(running)<workers:
            task,code=pending.pop(0); cpu=next(x for x in cpus[1:] if x not in used)
            proc,log=spawn(code,task,cpu); running[proc.pid]=(proc,task,cpu,log); used.add(cpu)
            c.write_json(c.LOG/'live_workers.json',{'UTC':c.now(),'workers':[{'pid':k,'task':v[1],'cpu':v[2]} for k,v in running.items()]})
        for pid,(proc,task,cpu,log) in list(running.items()):
            rc=proc.poll()
            if rc is not None:
                receipts.append({'task':task,'pid':pid,'returncode':rc,'log':str(log),'UTC':c.now()}); del running[pid]
                c.write_json(c.LOG/f'pool_receipts.{os.getpid()}.json',receipts)
                if rc != 0:
                    for other,_,_,_ in running.values(): other.terminate()
                    for other,_,_,_ in running.values(): other.wait()
                    c.write_json(c.LOG/'pool_stopped.json',{'UTC':c.now(),'failed_task':task,'pending':[x[0] for x in pending],'terminated':[v[1] for v in running.values()]})
                    raise RuntimeError(f'worker failed; affected pool stopped: {task}, {log}')
        if running: time.sleep(1)
    c.write_json(c.LOG/'live_workers.json',{'UTC':c.now(),'workers':[]})
    return receipts
