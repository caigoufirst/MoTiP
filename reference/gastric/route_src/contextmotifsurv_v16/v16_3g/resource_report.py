"""Summarize measured intervals and retain monitoring limitations explicitly."""
import json
from datetime import datetime
from pathlib import Path
from . import common as c
from .runtime import tree_bytes

def summarize():
    summaries=[]; intervals=[]; gaps=[]; violations=[]; phase_rows=[]
    for path in sorted((c.LOG/'resources').glob('*.summary.json')):
        item=c.load_json(path); stem=str(path)[:-len('.summary.json')]
        log=Path(stem+'.jsonl')
        rows=[json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if not rows: continue
        timestamps=[datetime.fromisoformat(r['UTC']).timestamp() for r in rows]
        interval=(min(timestamps),max(timestamps),item['task'])
        intervals.append(interval)
        max_gap=max((b-a for a,b in zip(timestamps,timestamps[1:])),default=0)
        rate_max=max((r['CPU_percent'] for r in rows if r['CPU_percent'] is not None),default=None)
        identity=all(r['comm']=='python' and r['cmdline']==['python'] and len(r['affinity'])==1 for r in rows)
        if not identity or (rate_max is not None and rate_max>200) or not item['all_library_threads_one'] or item.get('violation'):
            violations.append(str(path))
        summary={**item,'receipt':str(path.relative_to(c.ROOT)),'first_sample_UTC':rows[0]['UTC'],
            'last_sample_UTC':rows[-1]['UTC'],'max_sample_gap_seconds':max_gap,
            'sampled_identity_and_affinity_pass':identity,
            'disk_snapshot_fields_present':any('result_disk_bytes_last_sample' in r for r in rows),
            'periodic_disk_growth_sampled':any(r.get('elapsed_seconds',0)>=30 and
                r.get('disk_sample_age_seconds',r.get('elapsed_seconds',0)) < r.get('elapsed_seconds',0)-1 for r in rows)}
        summaries.append(summary)
        phase_rows.append({k:summary.get(k) for k in ('task','pid','wall_seconds','cpu_seconds_interval',
            'peak_CPU_percent','peak_rss_bytes','peak_threads','samples','max_sample_gap_seconds',
            'disk_bytes_before','disk_bytes_after','periodic_disk_growth_sampled','receipt')})
    events=[]
    for a,b,name in intervals:
        events.extend([(a,1,name),(b,-1,name)])
    active=maximum=0
    for stamp,delta,name in sorted(events,key=lambda x:(x[0],x[1])):
        active+=delta; maximum=max(maximum,active)
    failure_paths=list((c.LOG/'failures').glob('*.json'))
    failures=[{'receipt':str(p.relative_to(c.ROOT)),**c.load_json(p)} for p in failure_paths]
    initial=c.load_json(c.RESULT/'resource_initial.json')
    result={
        'UTC':c.now(),'scope':'Completed monitored execution intervals, raw Python process identity and per-PID summed-thread CPU; not whole-session monitoring.',
        'gaps':['Editor/tool/agent reads and writes and imports before runtime.configure were outside resource monitoring.',
            'Initial registration, binding, assignment and initial geometry logged disk at endpoints; later phases added 30-second result-tree size samples.',
            'One 0.304-second synthetic JSON-serialization failure overlapped the initial assignment worker; both single-core, total workers below32. This is recorded as a deviation from intended serial start.',
            'Raw PIDs may repeat across isolated tool process namespaces; task plus timestamp identifies each monitored execution.',
            'CPU rates are undefined for intervals shorter than250ms; RSS peaks are sampled and may miss shorter transient peaks.',
            'No visible hard cgroup/user time, memory or disk quota was supplied; unknown limits remain null.'],
        'completed_monitored_intervals':len(summaries),'measured_task_wall_seconds_sum':sum(x['wall_seconds'] for x in summaries),
        'measured_CPU_seconds_sum':sum(x.get('cpu_seconds_interval',0) for x in summaries),
        'observed_execution_span_seconds':max(b for a,b,n in intervals)-min(a for a,b,n in intervals) if intervals else None,
        'peak_sampled_rss_bytes':max((x['peak_rss_bytes'] for x in summaries),default=None),
        'peak_sampled_CPU_percent':max((x['peak_CPU_percent'] for x in summaries if x['peak_CPU_percent'] is not None),default=None),
        'max_sample_gap_seconds':max((x['max_sample_gap_seconds'] for x in summaries),default=None),
        'max_overlapping_monitored_execution_processes':maximum,'CPU_workers_limit':32,'per_PID_CPU_percent_limit':200,
        'all_sampled_raw_identity_affinity_library_checks_passed':not violations,'violation_receipts':violations,
        'GPU_count':0,'projection_chunk_rows':256,'geometry_chunk_patches':64,
        'new_result_logical_bytes':tree_bytes(c.RESULT),'new_log_logical_bytes':tree_bytes(c.LOG),
        'initial_available_memory_bytes':initial['memory_available_bytes'],'initial_free_disk_bytes':initial['disk_free_bytes'],
        'hard_budget':None,'failure_receipts':failures,'intervals':summaries,
        'scientific_configuration_changed_for_recovery':False}
    c.write_tsv(c.RESULT/'resource_phase_summary.tsv',phase_rows)
    c.write_json(c.RESULT/'resource_summary.json',result)
    return result
