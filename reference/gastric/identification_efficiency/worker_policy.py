"""Explicit user worker override, bounded by observed RAM and a persistent admission log."""
from common import *
from threading import Condition
from contextlib import contextmanager

def policy():
    p=RUN/'results/RUNTIME_WORKER_CONFIG.json'
    cfg=read(p) if p.exists() else dict(max_case_workers=2,numeric_threads=1)
    assert 1<=cfg['max_case_workers']<=32 and cfg['numeric_threads']==1
    if cfg['max_case_workers']>2:
        assert cfg['authorization']=='User explicitly authorized 32 CPU workers: 你可以使用32个cpuworker'
    return cfg

def available_memory():
    return int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024

class WorkerGate:
    def __init__(self,phase):
        self.phase=phase;self.cfg=policy();self.workers=min(self.cfg['max_case_workers'],os.cpu_count() or 1)
        self.reserve=30*2**30;available=available_memory();self.budget=min(available*.8,available-self.reserve)
        assert self.budget>=5*2**30
        self.condition=Condition();self.active={};self.max_active=0;self.max_reserved=0
        ratios=[]
        for p in (RUN/'datasets/patients').glob('*/P1_COMPLETE.json'):
            receipt=read(p);prep=RUN/'cache'/receipt['patient_id']/'PREPARED_STATS.json'
            if prep.exists():ratios.append(receipt['peak_rss_bytes']/read(prep)['peak_rss_bytes']*1.25)
        self.factor=max([1.6,*ratios])
    def estimate(self,patient):
        if 'DESIGN' in self.phase:return 5*2**30
        p=RUN/'cache'/patient/'PREPARED_STATS.json'
        if p.exists():return max(5*2**30,read(p)['peak_rss_bytes']*self.factor)
        return 20*2**30
    def log(self,event,patient,predicted):
        row=dict(at=now(),phase=self.phase,event=event,patient_id=patient,predicted_peak_bytes=predicted,
            active_workers=len(self.active),reserved_bytes=sum(self.active.values()),pool_ceiling=self.workers)
        with (RUN/'logs'/(self.phase+'_worker_admission.jsonl')).open('a') as f:f.write(json.dumps(row)+'\n')
    @contextmanager
    def patient(self,patient):
        estimate=self.estimate(patient);assert estimate<=self.budget,('single-case RAM gate',patient,estimate,self.budget)
        with self.condition:
            while sum(self.active.values())+estimate>self.budget or available_memory()<self.reserve+estimate:
                self.condition.wait(timeout=5)
            self.active[patient]=estimate;self.max_active=max(self.max_active,len(self.active));self.max_reserved=max(self.max_reserved,sum(self.active.values()))
            self.log('admit',patient,estimate)
        try:yield
        finally:
            with self.condition:
                self.active.pop(patient);self.log('release',patient,estimate);self.condition.notify_all()
    def receipt(self):
        return dict(worker_pool_ceiling=self.workers,numeric_threads=1,max_simultaneous_case_workers=self.max_active,
            max_reserved_RAM_bytes=self.max_reserved,memory_budget_bytes=self.budget,minimum_RAM_reserve_bytes=self.reserve,
            observed_peak_multiplier=self.factor,authorization_file=str(RUN/'results/RUNTIME_WORKER_CONFIG.json'))
