"""Q-only runtime logs and atomic attempt accounting."""
import os, sys, time, threading, traceback
from pathlib import Path
import psutil
import pyarrow as pa
from threadpoolctl import threadpool_limits, threadpool_info
from ..execution_resources import python_identity, validate_worker_pools
from . import common as c

class Monitor:
    def __init__(self,name):
        self.name=name; self.proc=psutil.Process(); self.done=threading.Event(); self.last=None
        self.start=time.monotonic(); self.cpu0=sum(self.proc.cpu_times()[:2]); self.samples=[]
        self.monitor_error=None
        self.path=c.RESULT/'resources'/f'{name}.{os.getpid()}.{time.time_ns()}.json'
    def sample(self):
        t=time.monotonic(); cpu=sum(self.proc.cpu_times()[:2]); rss=self.proc.memory_info().rss
        pct=None if self.last is None or t-self.last[0]<.25 else 100*(cpu-self.last[1])/(t-self.last[0])
        self.last=t,cpu
        self.samples.append({'UTC':c.now(),'cpu_percent':pct,'rss_bytes':rss,'cpu_seconds':cpu,
                             'threads':self.proc.num_threads(),'affinity':self.proc.cpu_affinity(),
                             'disk_free_bytes':psutil.disk_usage(str(c.ROOT)).free})
        if pct is not None and pct>200: raise RuntimeError('CPU resource violation')
    def loop(self):
        try:
            while not self.done.wait(1): self.sample()
        except BaseException:
            self.monitor_error=traceback.format_exc()
    def __enter__(self):
        assert sys.version_info[:3]==(3,11,4)
        self.identity=python_identity(); assert len(self.proc.cpu_affinity())==1
        if (c.MANIFEST/'config.json').exists():
            assert self.proc.cpu_affinity()==c.read_json(c.MANIFEST/'config.json')['fixed_own_cpu_affinity']
        validate_worker_pools([1],affinity_count=1)
        pa.set_cpu_count(1); pa.set_io_thread_count(1); self.limits=threadpool_limits(1)
        self.sample(); self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start(); return self
    def __exit__(self,*exc):
        self.done.set(); self.thread.join()
        try: self.sample()
        except BaseException: self.monitor_error=traceback.format_exc()
        c.write_json(self.path,{'phase':self.name,'UTC':c.now(),'pid':os.getpid(),'identity':self.identity,
            'wall_seconds':time.monotonic()-self.start,'cpu_seconds':sum(self.proc.cpu_times()[:2])-self.cpu0,
            'peak_rss_bytes':max(s['rss_bytes'] for s in self.samples),
            'peak_cpu_percent':max((s['cpu_percent'] or 0) for s in self.samples),
            'samples':self.samples,'library_pools':threadpool_info(),'gpu_count':0,
            'status':'failed' if exc[0] or self.monitor_error else 'complete','monitor_error':self.monitor_error,
            'scope':'own CPU computation; editing, inspection, collaboration outside monitor'})
        if self.monitor_error and not exc[0]: raise RuntimeError(self.monitor_error)

def execute(name,fn):
    p=c.RESULT/'attempts'/name; p.mkdir(parents=True,exist_ok=True)
    attempt=1+len(list(p.glob('attempt*.json')))
    record={'attempt':attempt,'started':c.now(),'status':'running','same_fixed_scientific_config':True}
    path=p/f'attempt{attempt:03d}.json'; c.write_json(path,record)
    try:
        with Monitor(name): result=fn()
        record.update(status='complete',ended=c.now()); c.write_json(path,record); return result
    except BaseException:
        record.update(status='failed',ended=c.now(),traceback=traceback.format_exc()); c.write_json(path,record); raise
