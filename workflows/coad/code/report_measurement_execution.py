#!/usr/bin/env python3
"""Read-only compute sampling plus explicitly separated cache/new-task timing."""
from local_method.runtime import *
single_threads()
from collections import Counter, defaultdict
import statistics
import time
import psutil
import sys


def run():
    state = read(WORK/'audit/FORMAL_PIPELINE.json')
    pids = {int(state['pid']), *map(int, state.get('active_folds', {}).values())}
    for pid in list(pids):
        try:
            pids.update(p.pid for p in psutil.Process(pid).children(recursive=True))
        except psutil.Error:
            pass
    procs = []
    for pid in pids:
        try:
            p = psutil.Process(pid)
            p.cpu_percent()
            procs.append(p)
        except psutil.Error:
            pass
    time.sleep(2)
    processes = []
    for p in procs:
        try:
            processes.append(dict(pid=p.pid, ppid=p.ppid(), status=p.status(), cpu_percent=p.cpu_percent(),
                                  rss_bytes=p.memory_info().rss, affinity=p.cpu_affinity(), threads=p.num_threads(),
                                  IO=p.io_counters()._asdict(), command=p.cmdline()))
        except psutil.Error:
            pass
    timings, phase_values = defaultdict(list), defaultdict(list)
    measured_keys = defaultdict(set)
    for p in (WORK/'audit/measurement_execution').glob('*.jsonl'):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Bootstrap/pilot validation timing is excluded from formal ETA.
            if p.stem not in {str(i) for i in pids}:
                continue
            key = r['status'] + ('/full_AP' if r['full'] else '/coarse')
            timings[key].append(r['wall_seconds'])
            measured_keys[key].add((r['scope_id'], r['patient_id']))
            for phase, values in r['phases'].items():
                phase_values[key+'/'+phase].append(values['wall_seconds'])
    def stats(values):
        return dict(n=len(values), sum_seconds=sum(values), median_seconds=statistics.median(values),
                    mean_seconds=statistics.mean(values), max_seconds=max(values))
    scores = Counter()
    for p in (WORK/'models/backbones').glob('*/tuning/*/*.json'):
        scores[read(p)['score']['status']] += 1
    result = dict(at=now(), stage=state['stage'], active_folds=state.get('active_folds'),
                  processes=processes, CPU_sample_seconds=2, active_CPU_core_equivalents=sum(r['cpu_percent'] for r in processes)/100,
                  process_count=len(processes), RAM_available_bytes=psutil.virtual_memory().available,
                  disk_free_bytes=shutil.disk_usage(WORK).free, saved_tuning_scores=dict(scores),
                  task_timings={k:dict(stats(v), unique_scope_patient_pairs=len(measured_keys[k])) for k,v in timings.items()},
                  phase_timings={k:stats(v) for k,v in phase_values.items()},
                  cached_reads_are_not_new_measurements=True, original_14_to_21_day_ETA_withdrawn=True,
                  ETA_status='Await sufficient newly-computed demanded tasks and first C4 throughput; dense 800x403 extrapolation is invalid')
    out = WORK/'audit/measurement_execution/resource_samples'/(now().replace(':', '-')+'.json')
    atomic_json(out, result)
    atomic_json(WORK/'audit/MEASUREMENT_EXECUTION_PROGRESS.json', dict(result, archived_snapshot=artifact(out)))
    print(json.dumps({k:v for k,v in result.items() if k!='processes'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if '--watch' in sys.argv:
        import fcntl
        lease = (WORK/'locks/measurement_execution_monitor.lock').open('a')
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.sched_setaffinity(0, {31})
        os.nice(10)
        while True:
            run()
            state = read(WORK/'audit/FORMAL_PIPELINE.json')
            if state.get('full_experiment_complete'):
                break
            try:
                p = psutil.Process(read(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json')['pid'])
                if p.status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.NoSuchProcess:
                break
            for _ in range(10):
                time.sleep(30)
    else:
        run()
