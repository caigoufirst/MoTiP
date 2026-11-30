"""P execution accounting; never writes to older scientific namespaces."""
import os, sys, time, json, threading, traceback, subprocess, fcntl
from pathlib import Path
from datetime import datetime, timezone
import psutil

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_3p_br_uncolored_opportunity_v1'
RESULT = ROOT / 'results' / RUN_ID
MANIFEST = ROOT / 'manifests' / RUN_ID
LOG = ROOT / 'logs' / RUN_ID
PROVENANCE = ROOT / 'provenance' / RUN_ID
PYTHON = ROOT.parents[1] / 'envs/contextmotifsurv-v16-3p-v1/bin/python'
THREAD_ENV = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
              'NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','ARROW_NUM_THREADS')

def now(): return datetime.now(timezone.utc).isoformat()

def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    def encode(v):
        if hasattr(v,'item'): return v.item()
        if hasattr(v,'tolist'): return v.tolist()
        if isinstance(v,Path): return str(v)
        raise TypeError(type(v).__name__)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=encode)+'\n')
    tmp.replace(path)

def configure():
    assert sys.version_info[:3]==(3,11,4),sys.version
    for key in THREAD_ENV: os.environ[key]='1'
    from ..execution_resources import python_identity,validate_worker_pools
    python_identity(); validate_worker_pools([1])
    p=psutil.Process(); assert p.cmdline()==['python'] and len(p.cpu_affinity())==1
    import pyarrow as pa
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1)

class Monitor:
    def __init__(self,task):
        self.task=task; self.p=psutil.Process(); self.start=time.monotonic()
        self.stop=threading.Event(); self.last=None; self.peak_cpu=0.; self.peak_rss=0; self.samples=0
        self.path=LOG/'resources'/f'{task.replace("/","__")}.{os.getpid()}.{time.time_ns()}.jsonl'
        self.path.parent.mkdir(parents=True,exist_ok=True)
    def sample(self):
        t=time.monotonic(); cpu=sum(self.p.cpu_times()[:2]); dt=t-self.last[0] if self.last else 0
        pct=100*(cpu-self.last[1])/dt if dt>=.25 else None; self.last=(t,cpu)
        row={'UTC':now(),'task':self.task,'pid':self.p.pid,'comm':self.p.name(),'cmdline':self.p.cmdline(),
             'CPU_percent':pct,'cpu_seconds':cpu,'rss_bytes':self.p.memory_info().rss,
             'affinity':self.p.cpu_affinity(),'threads':self.p.num_threads(),
             'filesystem_available_bytes':psutil.disk_usage(str(ROOT)).free}
        uuid=os.environ.get('CUDA_VISIBLE_DEVICES')
        if uuid and self.samples%10==0:
            try:
                row['GPU']=subprocess.check_output(['nvidia-smi','--id='+uuid,
                  '--query-gpu=uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
                  '--format=csv,noheader,nounits'],text=True,timeout=10).strip()
                row['GPU_compute_processes_raw']=subprocess.check_output(['nvidia-smi',
                  '--query-compute-apps=pid,process_name,gpu_uuid,used_gpu_memory',
                  '--format=csv,noheader,nounits'],text=True,timeout=10).strip()
            except Exception as exc: row['GPU_monitor_error']=repr(exc)
        with self.path.open('a') as f: f.write(json.dumps(row)+'\n')
        self.samples+=1; self.peak_cpu=max(self.peak_cpu,pct or 0); self.peak_rss=max(self.peak_rss,row['rss_bytes'])
        if row['comm']!='python' or row['cmdline']!=['python'] or len(row['affinity'])!=1 or (pct or 0)>200:
            write_json(self.path.with_suffix('.violation.json'),row); os.kill(os.getpid(),15)
    def loop(self):
        while not self.stop.wait(1): self.sample()
    def __enter__(self):
        self.sample(); self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        self.stop.set(); self.thread.join(); self.sample()
        from threadpoolctl import threadpool_info
        write_json(self.path.with_suffix('.summary.json'),{'task':self.task,'wall_seconds':time.monotonic()-self.start,
          'samples':self.samples,'peak_CPU_percent':self.peak_cpu,'peak_rss_bytes':self.peak_rss,
          'library_pools':threadpool_info(),'GPU_count':int(bool(os.environ.get('CUDA_VISIBLE_DEVICES'))),'monitor_scope':'this process only; editing, source reading, collaboration outside monitor'})

def execute(task,fn):
    limits=configure(); ident=f'{task.replace("/","__")}.{time.time_ns()}'
    receipt=LOG/'attempts'/f'{ident}.json'
    base={'task':task,'started_UTC':now(),'pid':os.getpid(),'status':'running','same_configuration_recovery_allowed':True}
    write_json(receipt,base)
    with Monitor(task):
        try:
            result=fn()
            write_json(receipt,{**base,'status':'complete','ended_UTC':now()})
            return result
        except BaseException as exc:
            write_json(receipt,{**base,'status':'failed','ended_UTC':now(),'error':repr(exc),'traceback':traceback.format_exc()})
            raise

def available_cpus():
    out=[]
    for part in os.environ.get('V16_ORIGINAL_ALLOWED_CPUS','0').split(','):
        ab=part.split('-'); out.extend(range(int(ab[0]),int(ab[-1])+1))
    return out

def pool(jobs,workers=12):
    from ..execution_resources import validate_worker_pools
    cpus=available_cpus(); validate_worker_pools([workers,1],len(cpus))
    LOG.mkdir(parents=True,exist_ok=True)
    lock=(LOG/'driver.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending=iter(jobs); running={}; exhausted=False; receipts=[]
    while running or not exhausted:
        used={v[2] for v in running.values()}
        while len(running)<workers and not exhausted:
            try: task,code=next(pending)
            except StopIteration: exhausted=True; break
            cpu=next(x for x in cpus[1:workers+1] if x not in used)
            env=os.environ.copy(); env.update({k:'1' for k in THREAD_ENV})
            logfile=LOG/'worker_stdout'/f'{task.replace("/","__")}.{time.time_ns()}.log'
            logfile.parent.mkdir(parents=True,exist_ok=True)
            with logfile.open('w') as stream:
                p=subprocess.Popen(['python'],executable=str(PYTHON),stdin=subprocess.PIPE,
                  stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
            p.stdin.write((f'import os,sys\nos.sched_setaffinity(0,[{cpu}])\nsys.path.insert(0,"src")\n'+code+'\n').encode()); p.stdin.close()
            running[p.pid]=(p,task,cpu,str(logfile)); used.add(cpu)
        for pid,(p,task,cpu,log) in list(running.items()):
            rc=p.poll()
            if rc is not None:
                receipts.append({'task':task,'pid':pid,'returncode':rc,'log':log,'UTC':now()}); del running[pid]
                write_json(LOG/f'pool_receipts.{os.getpid()}.json',receipts)
                print(json.dumps(receipts[-1]),flush=True)
        write_json(LOG/'live_workers.json',{'UTC':now(),'workers':[{'pid':pid,'task':v[1],'cpu':v[2]} for pid,v in running.items()]})
        if running: time.sleep(1)
    return receipts
