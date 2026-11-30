#!/usr/bin/env python3
"""Bounded I/O optimization monitor; separate cold reuse and new computation."""
from local_method.runtime import *
single_threads()
from collections import defaultdict,Counter
import statistics
import time
import psutil
import sys


def stats(a):
    return dict(n=len(a),mean_seconds=statistics.mean(a),median_seconds=statistics.median(a),
                minimum_seconds=min(a),maximum_seconds=max(a),sum_seconds=sum(a))


def report():
    launch=read(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json');state=read(WORK/'audit/FORMAL_PIPELINE.json')
    ctl=psutil.Process(launch['pid']);procs=[ctl,*ctl.children(recursive=True)]
    for p in procs:
        try:p.cpu_percent()
        except psutil.Error:pass
    time.sleep(2)
    values=[]
    for p in procs:
        try:values.append(dict(pid=p.pid,ppid=p.ppid(),CPU=p.cpu_percent(),rss=p.memory_info().rss,
                              io=p.io_counters()._asdict(),state=p.status(),command=p.cmdline()))
        except psutil.Error:pass
    pids={str(p['pid']) for p in values};counts=Counter();timing=defaultdict(list);new_pairs=set();cached_pairs=set();failures=[];latest=[]
    for pid in pids:
        path=WORK/'audit/measurement_execution'/(pid+'.jsonl')
        if not path.exists():continue
        for line in path.read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r['at']<launch['at']:continue
            key=r['status']+'/'+r.get('execution_path','original_full_or_partial_resume')
            counts[key]+=1;timing[key].append(r['wall_seconds'])
            pair=(r['scope_id'],r['patient_id'])
            if r['status']=='new_measurement':new_pairs.add(pair)
            if r['status']=='verified_cache_read':cached_pairs.add(pair)
            if r['status']=='technical_failure':failures.append(r)
            if r['status']=='new_measurement':latest.append(r)
    proofroot=WORK/'audit/shared_source_attestation_v1'/sha(WORK/'code/shared_source_attestation.py')
    source_count=sum((p/'COMPLETE.json').exists() for p in proofroot.iterdir()) if proofroot.exists() else 0
    workers=[v for v in values if '--multiprocessing-fork' in v['command']]
    now_at=now();age=(datetime.datetime.fromisoformat(now_at)-datetime.datetime.fromisoformat(launch['at'])).total_seconds()
    result=dict(at=now_at,launch=launch,stage=state['stage'],active_folds=state.get('active_folds',{}),
                isolated_failures=state.get('isolated_failures',{}),measurement_workers=len(workers),
                actual_CPU_core_equivalents=sum(v['CPU'] for v in values)/100,
                available_RAM_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(WORK).free,
                complete_shared_patient_source_proofs=source_count,patients=403,new_unique_measurements=len(new_pairs),
                verified_cached_inputs=len(cached_pairs),task_counts=dict(counts),timings={k:stats(v) for k,v in timing.items()},
                latest_new_tasks=sorted(latest,key=lambda x:x['at'])[-20:],technical_failures=failures,
                launch_age_seconds=age,cold_cache_initialization_is_not_steady_throughput=True,
                formal_outer_models_completed=len(read(WORK/'models/MODEL_REGISTRY.json')['folds']) if (WORK/'models/MODEL_REGISTRY.json').exists() else 0,
                full_experiment_complete=state.get('full_experiment_complete',False))
    dest=WORK/'audit/io_execution/progress'/(now_at.replace(':','-')+'.json');atomic_json(dest,result)
    atomic_json(WORK/'audit/IO_EXECUTION_PROGRESS.json',dict(result,snapshot=artifact(dest)))
    print(json.dumps({k:v for k,v in result.items() if k not in ['launch','latest_new_tasks','timings','technical_failures']},ensure_ascii=False),flush=True)
    return result


def main():
    os.sched_setaffinity(0,{31});os.nice(10)
    if '--watch' not in sys.argv:report();return
    import fcntl
    with (WORK/'locks/io_execution_monitor.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:r=report()
            except psutil.NoSuchProcess:break
            if r['full_experiment_complete']:break
            for _ in range(10):time.sleep(30)

if __name__=='__main__':main()
