#!/usr/bin/env python3
"""Incremental task accounting; never reread complete growing logs each poll."""
import collections,datetime,fcntl,json,os,shutil,statistics,sys,time
from pathlib import Path
from zoneinfo import ZoneInfo
W=Path('/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1')
def read(p):return json.loads(Path(p).read_text())
def save(p,r):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
    with tmp.open('w') as h:json.dump(r,h,sort_keys=True,indent=2);h.write('\n');h.flush();os.fsync(h.fileno())
    os.replace(tmp,p)

class Monitor:
    def __init__(self):
        self.manifest=read(W/'locks/MEASUREMENT_DEMAND_V1.json');lock=read(W/'locks/ANALYSIS_LOCK.json')
        self.demand={r['scope_id']:set(r['measurement_patient_ids']) for r in self.manifest['scopes']}
        self.full_scopes=set(lock['full_measurement_scope_ids'])
        self.coarse=set();self.full=set();self.offsets={};self.events=[];self.seen=set()
        inv=read(W/'audit/AP_HANDOFF_INVENTORY.json');snap=read(inv['receipt']);self.inventory=inv
        for s,p,f in read(inv['known_completed_keys']):self.add(s,p,f)
        previous=read(snap['prior_verified_inventory'])['artifacts'];mapping={}
        rows={r['file_id']:r['patient_id'] for r in lock['cohort']['selected_slides']}
        for a in previous:
            p=Path(a['path'])
            if p.is_relative_to(W/'models/dictionaries') and p.name=='COMPLETE.json':
                mapping[p.parent.name]=read(p)['input']['scope_id']
        for a in previous:
            p=Path(a['path'])
            for kind in ('representations','compact_backbone_inputs_v2'):
                base=W/'datasets'/kind
                if not p.is_relative_to(base):continue
                rel=p.relative_to(base).parts
                if kind=='representations' and (len(rel)!=4 or rel[2]!='measurement' or rel[3] not in ('COMPLETE.json','COARSE_COMPLETE.json')):continue
                if kind=='compact_backbone_inputs_v2' and (len(rel)!=3 or rel[2]!='COMPLETE.json'):continue
                self.add(mapping.get(rel[0]),rows.get(rel[1]),kind=='representations' and rel[-1]=='COMPLETE.json')
        # A short overlapping tail prevents an append-at-snapshot race; event
        # keys and scope/patient sets remove duplicates.
        for a in snap['source_logs']:self.offsets[a['path']]=max(0,a['bytes_observed']-65536)
        self.source_inventory=inv['receipt'];self.last_io=0

    def add(self,s,p,f):
        if s not in self.demand or p not in self.demand[s]:return
        self.coarse.add((s,p))
        if f and s in self.full_scopes:self.full.add((s,p))

    def poll(self):
        launch=read(W/'audit/FORMAL_PIPELINE_LAUNCH.json');states=[read(W/'audit'/f'FORMAL_FOLD_{i}.json') for i in range(5)]
        owners={launch['pid'],*[r['pid'] for r in states]};active=[]
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                stat=(p/'stat').read_text().rsplit(')',1)[1].split();pid=int(p.name);ppid=int(stat[1])
                if pid in owners or ppid in owners:
                    cmd=(p/'cmdline').read_bytes();active.append((pid,cmd,stat[0]))
                    lp=W/'audit/measurement_execution'/f'{pid}.jsonl'
                    if lp.is_file():self.offsets.setdefault(str(lp),0)
            except (FileNotFoundError,ProcessLookupError):pass
        new_bytes=0;new_records=0
        for path,pos in list(self.offsets.items()):
            p=Path(path)
            if not p.exists():continue
            if p.stat().st_size<pos:raise ValueError('Execution log truncated: '+path)
            with p.open('rb') as h:
                h.seek(pos)
                while True:
                    start=h.tell();line=h.readline()
                    if not line:break
                    if not line.endswith(b'\n'):h.seek(start);break
                    try:r=json.loads(line)
                    except json.JSONDecodeError:continue
                    key=(r['pid'],r['at'],r.get('scope_id'),r.get('patient_id'),r.get('full'),r.get('status'))
                    if key in self.seen:continue
                    self.seen.add(key);new_records+=1
                    if r.get('status') in ('new_measurement','verified_cache_read'):self.add(r['scope_id'],r['patient_id'],r['full'])
                    self.events.append(r)
                end=h.tell();new_bytes+=end-pos;self.offsets[path]=end
        ap=read(W/'audit/AP_EXECUTION_CPU_HANDOFF.json') if (W/'audit/AP_EXECUTION_CPU_HANDOFF.json').exists() else None
        since=ap['new_controller']['at'] if ap else None
        timings=collections.defaultdict(list);failures=[];new_full=[]
        for r in self.events:
            if since is None or r['at']<since:continue
            if r.get('status')=='technical_failure':failures.append(r)
            key=r.get('status','unknown')+'/'+('full_AP' if r.get('full') else 'coarse')+'/'+r.get('execution_path','original_full_or_partial_resume')
            if 'wall_seconds' in r:timings[key].append(r['wall_seconds'])
            if r.get('full') and r.get('status')=='new_measurement':new_full.append(r)
        counts=collections.Counter(s for s,p in self.coarse)
        now=datetime.datetime.now(datetime.timezone.utc)
        mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith(('MemAvailable:','MemFree:'))}
        registry=W/'models/MODEL_REGISTRY.json'
        report=dict(at=now.isoformat(),at_Hong_Kong=now.astimezone(ZoneInfo('Asia/Hong_Kong')).isoformat(),
                    stage_by_fold={str(r['fold']):r['stage'] for r in states},formal_outer_models_complete=len(read(registry)['folds']) if registry.exists() else 0,
                    required_coarse_jobs=sum(map(len,self.demand.values())),completed_coarse_jobs=len(self.coarse),
                    required_full_AP_jobs=sum(len(self.demand[s]) for s in self.full_scopes),completed_full_AP_jobs=len(self.full),
                    completed_scopes=sum(counts[s]==len(v) for s,v in self.demand.items()),total_scopes=len(self.demand),
                    measurement_workers=sum(b'--multiprocessing-fork' in cmd for pid,cmd,state in active),
                    active_controller_pid=launch['pid'],AP_optimization_deployed=bool(ap),AP_launch_time=since,
                    free_disk_bytes=shutil.disk_usage(W).free,available_RAM_bytes=mem['MemAvailable'],
                    post_AP_timings={k:dict(n=len(v),mean_seconds=statistics.mean(v),median_seconds=statistics.median(v),sum_seconds=sum(v)) for k,v in timings.items()},
                    post_AP_technical_failures=failures,latest_new_full_AP=new_full[-10:],
                    monitor=dict(log_bytes_read_this_poll=new_bytes,new_records_this_poll=new_records,incremental=True,prior_inventory=self.source_inventory),
                    progress_is_measurement_fraction_not_whole_experiment_fraction=True,
                    completion_evidence='Previous checksum-verified receipts plus successful required-scope consumer records, deduplicated by scope and patient; no count from mere file existence')
        report['remaining_coarse_jobs']=report['required_coarse_jobs']-report['completed_coarse_jobs']
        report['remaining_full_AP_jobs']=report['required_full_AP_jobs']-report['completed_full_AP_jobs']
        dest=W/'audit/ap_execution/progress'/(now.isoformat().replace(':','-')+'.json');save(dest,report)
        save(W/'audit/AP_EXECUTION_PROGRESS.json',dict(report,immutable_report=str(dest)))
        print(json.dumps({k:v for k,v in report.items() if k not in ('post_AP_timings','latest_new_full_AP','post_AP_technical_failures')}),flush=True)
        return report

def main():
    os.sched_setaffinity(0,{31});os.nice(10)
    with (W/'locks/ap_progress_monitor.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);m=Monitor()
        while True:
            r=m.poll()
            if '--watch' not in sys.argv or read(W/'audit/FORMAL_PIPELINE.json').get('full_experiment_complete'):break
            for _ in range(4):time.sleep(30)

if __name__=='__main__':main()
