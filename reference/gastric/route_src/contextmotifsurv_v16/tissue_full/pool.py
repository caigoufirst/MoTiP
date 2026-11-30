"""Sixteen independent fixed processes; fork before scientific imports.

No replacement workers, child pools, manager or resource-tracker process.
One bounded request/reply per pipe. Worker death stops new submissions.
"""
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import time
import traceback

CPUS=tuple(range(64,80))

class WorkerFailure(RuntimeError):
    def __init__(self,result):
        super().__init__(result.get('error','worker failed'))
        self.result=result

def _operation(job):
    from .inputs import TaskContext,build_parents
    from . import runner,graphs
    from .resources import runtime_snapshot
    op=job['op']
    if op=='selftest':
        from .resources import write_credit
        with write_credit('bounded_concurrent_worker_selftest',1024**2): runtime_snapshot('worker_start')
        return {'pid':os.getpid(),'CPU':list(os.sched_getaffinity(0))}
    if op=='parents': return build_parents(TaskContext(job['task'])).task
    if op=='graph': return graphs.graph_shard(job['task_id'],job['shard'],16)
    if op=='merge': return graphs.merge_graph(job['task_id'],16)
    if op=='enumerate': return graphs.enumerate_task(job['task_id'])
    ctx=TaskContext(job['task'])
    if op=='support': return runner.support_and_queries(ctx)
    if op=='verify': return runner.verify_one(ctx)
    if op=='features':
        result=runner.features(ctx); runner.atlas(ctx)
        return result
    if op=='whole_wsi': return runner.process(ctx)
    raise ValueError('unknown bounded worker operation')

def _worker(index,pipes):
    own=pipes[index][1]
    for k,(parent,child) in enumerate(pipes):
        parent.close()
        if k!=index: child.close()
    cpu=CPUS[index]
    os.sched_setaffinity(0,{cpu})
    os.environ['TISSUE_WORKER_CPU']=str(cpu)
    import psutil
    own.send({'pid':os.getpid(),'create_time':psutil.Process().create_time(),'CPU':cpu})
    if own.recv()!='admission_released': raise RuntimeError('unexpected bootstrap command')
    from .resources import scientific_init,usage,write_credit
    limits=scientific_init()
    own.send({'status':'scientific_ready','pid':os.getpid()})
    while True:
        try: job=own.recv()
        except EOFError: break
        if job is None: break
        start=time.monotonic(); before=usage()['cpu_seconds']
        try:
            if job['op'] in ('whole_wsi','selftest'):
                value=_operation(job)
            else:
                with write_credit(job['op']+'/'+str(job.get('task_id',job.get('task',{}).get('wsi_id'))),16*1024**3):
                    value=_operation(job)
            result={'ok':True,'value':value}
        except BaseException as error:
            result={'ok':False,'error':repr(error),'scientific_failure':isinstance(error,AssertionError),
                    'traceback':traceback.format_exc()}
        result.update(index=index,pid=os.getpid(),CPU=cpu,wall_seconds=time.monotonic()-start,
                      cpu_seconds=usage()['cpu_seconds']-before,peak_rss_bytes=usage()['peak_rss_bytes'])
        own.send(result)
    own.close()

class FixedPool:
    def __init__(self):
        context=mp.get_context('fork')
        self.pipes=[context.Pipe(duplex=True) for _ in CPUS]
        self.processes=[]; self.busy={}; self.cpu_seconds=0.; self.peak_rss={}
        for index in range(len(CPUS)):
            process=context.Process(target=_worker,args=(index,self.pipes),daemon=True)
            process.start(); self.processes.append(process)
        for parent,child in self.pipes: child.close()
        self.identities=[]
        for parent,_ in self.pipes:
            if not parent.poll(5): raise RuntimeError('bounded worker bootstrap deadline')
            self.identities.append(parent.recv())

    def release(self):
        for parent,_ in self.pipes: parent.send('admission_released')
        for parent,_ in self.pipes:
            if not parent.poll(60): raise RuntimeError('worker scientific initialization timed out')
            if parent.recv()['status']!='scientific_ready': raise RuntimeError('worker failed to initialize')

    def submit(self,index,job):
        if index in self.busy: raise RuntimeError('more than one inflight request per worker')
        if not self.processes[index].is_alive(): raise RuntimeError('fixed worker exited; no automatic replacement')
        self.busy[index]=job
        self.pipes[index][0].send(job)

    def collect(self):
        while self.busy:
            for index in self.busy:
                if not self.processes[index].is_alive():
                    raise RuntimeError('fixed worker died; checkpoints retained; no hidden respawn')
            ready=wait([self.pipes[i][0] for i in self.busy],timeout=5)
            if not ready: continue
            for index in list(self.busy):
                if self.pipes[index][0] in ready:
                    job=self.busy.pop(index); result=self.pipes[index][0].recv()
                    self.cpu_seconds+=result['cpu_seconds']
                    self.peak_rss[index]=max(self.peak_rss.get(index,0),result['peak_rss_bytes'])
                    return index,job,result
        raise RuntimeError('no inflight worker request')

    def call(self,job,index=0):
        if self.busy: raise RuntimeError('sequential request requires idle pool')
        self.submit(index,job)
        _,_,result=self.collect()
        if not result['ok']: raise WorkerFailure(result)
        return result['value']

    def map(self,jobs):
        if self.busy or len(jobs)>len(CPUS): raise RuntimeError('bounded map requires idle pool')
        for index,job in enumerate(jobs): self.submit(index,job)
        results=[]
        while self.busy: results.append(self.collect())
        results.sort()
        for _,_,result in results:
            if not result['ok']: raise WorkerFailure(result)
        return [result['value'] for _,_,result in results]

    def close(self):
        # Production drains inflight requests before this normal close.
        for parent,_ in self.pipes:
            try: parent.send(None)
            except (BrokenPipeError,EOFError): pass
        for process in self.processes: process.join(timeout=5)
        for parent,_ in self.pipes: parent.close()
