"""Read-only stage/attempt/resource audit of the full authorized K namespace.

Only small receipts, graph windows/metadata and resource JSONL are read. This
module neither reconstructs geometry nor infers process death from file times.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import sqlite3
import statistics

from . import common as c


def _time(value):
    if not value:return None
    try:return datetime.fromisoformat(str(value).replace('Z','+00:00')).timestamp()
    except ValueError:return None


def _read(path,errors):
    try:return c.read_json(path)
    except Exception as exc:
        errors.append({'path':str(path),'error':repr(exc)});return None


def _tsv(path,rows,columns=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=columns or sorted({key for row in rows for key in row})
    pending=path.with_suffix(path.suffix+'.tmp')
    with pending.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,delimiter='\t');writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    pending.replace(path)


def _attempt_task(row,fallback=None):
    task=row.get('task',row.get('task_id',fallback))
    return task.get('task_id',fallback) if isinstance(task,dict) else task


def classify_attempts(attempts,recoveries):
    """No timestamp-based liveness guessing; time only binds explicit takeover."""
    indexed=defaultdict(list)
    for row in attempts:indexed[(row['task_id'],row['attempt_kind'])].append(row)
    for row in attempts:
        status=row['recorded_status']
        row['effective_status']='running_recorded_liveness_unknown' if status=='running' else status
        row['recovery_evidence']=''
    for recovery in recoveries:
        evidence=recovery['record'];when=_time(evidence.get('UTC'))
        if evidence.get('original_producers_stopped') is not True or not evidence.get('producer_exit_codes'):
            continue
        for task in evidence.get('tasks',[]):
            candidates=[row for row in indexed[(task,'task_attempt')] if row['recorded_status']=='running' and _time(row.get('started_UTC')) is not None and when is not None and _time(row['started_UTC'])<=when]
            if not candidates:continue
            # The explicit task takeover concerns the currently latest recorded
            # producer. Earlier orphaned running receipts remain unknown.
            row=max(candidates,key=lambda r:_time(r['started_UTC']))
            row['effective_status']='interrupted_recovered'
            row['recovery_evidence']=recovery['path']
            row['recovery_meaning']='explicit producer stop and same-configuration takeover; downstream work may remain incomplete'
    return attempts


def inspect_task(task,result_root,errors):
    out=Path(task['output_dir']);expected=None
    row={key:task[key] for key in ('task_id','arm','kind','variant','patient_id','wsi_id','d_id','execution_order')}
    row.update({'manifest_input_status':task.get('input_status','unknown'),'fixed_old_baseline_denominator':356,
        'node_status':'not_started','graph_status':'not_started','observation_status':'not_started','locus_status':'not_started',
        'footprint_status':'not_started','Q':'not_measured','O':'not_measured','F':'not_measured','primary_host':'primary_context_not_frozen',
        'process_liveness':'not_inferred_from_receipts_or_mtime','overall_status':'registered_not_started'})
    component=out/'components'/'summary.json'
    if component.exists():
        r=_read(component,errors)
        row['node_status']=r.get('status','unknown') if r else 'unknown_unreadable'
        if r:
            row.update({'regions':r.get('region_count'),'support_pixels':r.get('support_pixels'),'D_area_um2':r.get('area_um2'),'node_receipt':str(component)})
    graph=out/'graph.sqlite'
    if graph.exists():
        conn=None
        try:
            conn=sqlite3.connect(f'file:{graph}?mode=ro',uri=True,timeout=2)
            tables={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'windows' in tables:
                statuses=dict(conn.execute('SELECT status,COUNT(*) FROM windows GROUP BY status'))
                complete=int(statuses.get('complete',0));persisted=sum(statuses.values())
                raw=conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone() if 'graph_metadata' in tables else None
                expected=json.loads(raw[0]).get('expected_windows') if raw else None
                row.update({'graph_status':'complete' if expected is not None and complete==expected and persisted==expected else 'partial_unknown_uncomputed_windows',
                    'expected_windows':expected,'persisted_windows':persisted,'complete_windows':complete,'graph_file':str(graph),'window_status_counts':statuses})
                known_windows={r[0] for r in conn.execute("SELECT window_id FROM windows WHERE status='complete'")}
            else:row['graph_status']='unknown_schema_incomplete';known_windows=set()
            conn.close()
        except Exception as exc:
            errors.append({'path':str(graph),'error':repr(exc)});row['graph_status']='unknown_read_failure';known_windows=set()
        finally:
            if conn is not None:conn.close()
    else:known_windows=set()
    compact=out/'compact';observations=compact/'observations'
    counts=Counter();seen=set();obs_complete=False;malformed=0
    if observations.exists():
        for receipt in sorted(observations.glob('w*.json')):
            data=_read(receipt,errors)
            if not data or not receipt.with_suffix('.parquet').exists():malformed+=1;continue
            ordinal=data.get('window_ordinal');wid=data.get('window_id')
            if ordinal in seen or wid not in known_windows:
                malformed+=1;errors.append({'path':str(receipt),'error':'duplicate ordinal or window not committed in graph snapshot'});continue
            n=int(data.get('observations',-1))
            if n<0 or n!=sum(map(int,data.get('type_counts',{}).values())) or n!=sum(map(int,data.get('view_counts',{}).values())):
                malformed+=1;errors.append({'path':str(receipt),'error':'observation receipt count mismatch'});continue
            seen.add(ordinal);counts['rows']+=n
            for view,value in data['view_counts'].items():counts['view_'+str(view)]+=int(value)
        obs_complete=expected is not None and seen==set(range(expected)) and not malformed and row['graph_status']=='complete'
        row.update({'observation_status':'complete' if obs_complete else 'partial_unknown_uncomputed_windows',
            'observation_windows_committed':len(seen),'observations_committed_lower_bound':counts['rows'],
            'observation_receipt_errors':malformed,'observation_view_counts':dict(counts)})
    if row['observation_status'].startswith('partial'):
        row['locus_status']='pending_incomplete_observations'
    complete_path=compact/'complete.json'
    if complete_path.exists():
        complete=_read(complete_path,errors)
        if complete:
            consistent=obs_complete and complete.get('observations')==counts['rows'] and complete.get('windows')==expected
            row.update({'locus_status':'complete' if consistent else 'unknown_receipt_inconsistency','loci':complete.get('loci'),
                'motif_types_observed':complete.get('observed_types'),'locus_receipt':str(complete_path)})
            if not consistent:errors.append({'path':str(complete_path),'error':'locus receipt inconsistent with current graph/observation snapshot'})
    elif obs_complete:row['locus_status']='pending_after_complete_observations'
    parallel=compact/'parallel_loci'
    if (parallel/'registration.json').exists() and not complete_path.exists():
        root_receipts=list((parallel/'roots').glob('*.json'))
        grouped=list((parallel/'grouped').glob('*.json'))
        finalized=list((parallel/'finalized').glob('*.json'))
        row.update({'parallel_roots_prepared':len(root_receipts),'parallel_leaves_grouped':len(grouped),'parallel_leaves_finalized':len(finalized)})
        plan=parallel/'leaf_plan.json'
        if plan.exists():
            data=_read(plan,errors)
            if data:row['parallel_expected_leaves']=len(data.get('leaves',[]))
        row['locus_status']='parallel_finalizing_partial' if finalized else 'parallel_grouping_partial' if grouped else 'parallel_partition_preparing'
    for stage,path in [('partition',compact/'partitions.json'),('parallel_loci_registration',compact/'parallel_loci'/'registration.json')]:
        row[stage+'_status']='receipt_present' if path.exists() else 'not_committed'
    footprint=out/'footprints'/'complete.json';panel=str(task.get('footprint_panel','')).lower()=='true'
    if footprint.exists():
        measure=_read(footprint,errors)
        if measure:
            row.update({'footprint_status':measure.get('status','unknown'),'footprint_loci_measured':measure.get('loci_measured'),
                        'footprint_receipt':str(footprint),'footprint_support_area_px':measure.get('support_area_px')})
    elif (out/'footprints'/'factorization.json').exists():row['footprint_status']='factorized_support_locus_measurement_pending'
    elif not panel and row['locus_status']=='complete':row['footprint_status']='queryable_reference_area_not_measured'
    receipt=out/'complete.json'
    if receipt.exists():
        data=_read(receipt,errors)
        row['task_completion_receipt_status']=data.get('status','unknown') if data else 'unknown_unreadable'
        row['overall_status']='task_receipt_complete' if data and data.get('status')=='complete' and row['locus_status']=='complete' else 'unknown_completion_inconsistency'
    elif any(row[k] not in ('not_started','not_committed') for k in ('node_status','graph_status','observation_status','locus_status','footprint_status')):
        row['overall_status']='partial_work_preserved'
    attempts=[]
    for kind,directory in [('task_attempt','attempts'),('graph_shard','graph_shard_attempts'),('observation_shard','observation_shard_attempts')]:
        for path in sorted((out/directory).glob('*.json')):
            data=_read(path,errors)
            if not data:continue
            attempts.append({'task_id':_attempt_task(data,task['task_id']),'patient_id':task['patient_id'],'arm':task['arm'],
                'attempt_kind':kind,'attempt_path':str(path),'recorded_status':data.get('status','unknown'),
                'started_UTC':data.get('started_UTC',data.get('UTC')),'ended_or_last_recorded_UTC':data.get('completed_UTC',data.get('UTC')),
                'shard_index':data.get('index'),'shard_count':data.get('count'),'error':data.get('error','')})
    row['attempt_records']=len(attempts)
    for path in sorted(compact.glob('observation_shard*_complete.json')):
        data=_read(path,errors)
        if not data:continue
        attempts.append({'task_id':task['task_id'],'patient_id':task['patient_id'],'arm':task['arm'],
            'attempt_kind':'observation_shard_stage_receipt','attempt_path':str(path),'recorded_status':data.get('status','unknown'),
            'started_UTC':None,'ended_or_last_recorded_UTC':data.get('UTC'),'shard_index':data.get('shard_index'),
            'shard_count':data.get('shard_count'),'error':''})
    row['attempt_records']=len(attempts)
    if not attempts and row['overall_status']=='registered_not_started':row['attempt_status']='not_started_not_failed'
    return row,attempts


def _resource_file(path,errors):
    first=last=None;previous=None;samples=invalid=0;intervals=Counter();gaps=[];maxgap=0.;peakcpu=0.;peakrss=0;peakthreads=0
    identity=affinity=cpu_violations=0;cpu_first=cpu_last=None;task='';pid=None
    with path.open() as stream:
        for line_number,line in enumerate(stream,1):
            try:row=json.loads(line)
            except Exception:
                invalid+=1;continue
            t=_time(row.get('UTC'))
            if t is None:invalid+=1;continue
            samples+=1;first=t if first is None else first;last=t;task=row.get('task',task);pid=row.get('pid',pid)
            if previous is not None:
                dt=t-previous
                if dt>=0:
                    bucket='final_or_short_lt0p5s' if dt<.5 else 'about1s' if dt<1.5 else 'about2s' if dt<2.5 else 'over2p5s'
                    intervals[bucket]+=1;maxgap=max(maxgap,dt)
                    if dt>2.5:gaps.append({'source':str(path),'from_UTC':datetime.fromtimestamp(previous,timezone.utc).isoformat(),'to_UTC':row['UTC'],'gap_seconds':dt})
            previous=t
            identity+=int(row.get('comm')!='python' or row.get('cmdline')!=['python'])
            affinity+=int(len(row.get('affinity',[]))!=1)
            pct=row.get('CPU_percent');peakcpu=max(peakcpu,pct or 0);cpu_violations+=int((pct or 0)>200)
            peakrss=max(peakrss,int(row.get('rss_bytes',0)));peakthreads=max(peakthreads,int(row.get('threads',0)))
            sec=row.get('cpu_seconds');cpu_first=sec if cpu_first is None else cpu_first;cpu_last=sec
    summary_path=path.with_suffix('.summary.json');summary=_read(summary_path,errors) if summary_path.exists() else None
    pools=summary.get('library_pools',[]) if summary else []
    wrong_pools=[p for p in pools if p.get('num_threads')!=1]
    return {'source':str(path),'task':task,'pid_namespace_local':pid,'sample_count':samples,'malformed_or_partial_lines':invalid,
        'first_UTC':datetime.fromtimestamp(first,timezone.utc).isoformat() if first else '',
        'last_UTC':datetime.fromtimestamp(last,timezone.utc).isoformat() if last else '',
        'sample_span_seconds':last-first if first is not None and last is not None else 0,
        'about1s_intervals':intervals['about1s'],'about2s_intervals':intervals['about2s'],'long_intervals_over2p5s':intervals['over2p5s'],
        'short_final_intervals':intervals['final_or_short_lt0p5s'],'maximum_sample_gap_seconds':maxgap,
        'observed_cpu_seconds_increment':max(0,cpu_last-cpu_first) if cpu_first is not None and cpu_last is not None else None,
        'peak_sample_CPU_percent':peakcpu,'peak_sample_rss_bytes':peakrss,'peak_OS_thread_count':peakthreads,
        'identity_violation_samples':identity,'affinity_violation_samples':affinity,'over200_CPU_samples':cpu_violations,
        'completion_summary_present':bool(summary),'liveness':'not_inferred','library_pools_not_single_thread':len(wrong_pools),
        'library_thread_validation':'summary_pools_single_thread' if summary and not wrong_pools else 'summary_pool_violation' if summary else 'unknown_no_completion_summary',
        'summary_wall_seconds':summary.get('wall_seconds') if summary else None},gaps,(first,last)


def resource_audit(log_root,output,errors):
    streams=[];gaps=[];intervals=[]
    files=sorted((Path(log_root)/'resources').glob('*.jsonl'))
    for path in files:
        row,missing,span=_resource_file(path,errors);streams.append(row);gaps.extend(missing)
        if span[0] is not None and span[1] is not None:intervals.append(span)
    matched_summaries={Path(row['source']).with_suffix('.summary.json') for row in streams}
    unmatched=[]
    for path in sorted((Path(log_root)/'resources').glob('*.summary.json')):
        if path in matched_summaries:continue
        data=_read(path,errors)
        unmatched.append({'source':str(path),'task':data.get('task') if data else None,'status':'summary_without_matching_raw_stream','cannot_verify_sample_gaps':True})
    _tsv(output/'resource_streams.tsv',streams)
    _tsv(output/'resource_unmatched_summaries.tsv',unmatched,['source','task','status','cannot_verify_sample_gaps'])
    _tsv(output/'resource_sample_gaps.tsv',gaps,['source','from_UTC','to_UTC','gap_seconds'])
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    coverage=sum(b-a for a,b in merged)
    report={'status':'snapshot_not_full_session_audit','resource_stream_files':len(streams),'sample_rows':sum(r['sample_count'] for r in streams),
        'streams_with_completion_summary':sum(r['completion_summary_present'] for r in streams),
        'streams_without_summary_liveness_unknown':sum(not r['completion_summary_present'] for r in streams),
        'summary_without_matching_raw_stream':len(unmatched),
        'about1s_intervals':sum(r['about1s_intervals'] for r in streams),'about2s_intervals':sum(r['about2s_intervals'] for r in streams),
        'long_intervals_over2p5s':len(gaps),'largest_internal_gap_seconds':max((r['gap_seconds'] for r in gaps),default=0),
        'identity_violation_samples':sum(r['identity_violation_samples'] for r in streams),'affinity_violation_samples':sum(r['affinity_violation_samples'] for r in streams),
        'over200_CPU_samples':sum(r['over200_CPU_samples'] for r in streams),'peak_sample_CPU_percent':max((r['peak_sample_CPU_percent'] for r in streams),default=0),
        'peak_sample_rss_bytes':max((r['peak_sample_rss_bytes'] for r in streams),default=0),
        'peak_OS_thread_count':max((r['peak_OS_thread_count'] for r in streams),default=0),
        'library_pool_non1_summary_count':sum(r['library_pools_not_single_thread'] for r in streams),
        'sum_per_stream_observed_cpu_seconds_increment':sum(r['observed_cpu_seconds_increment'] or 0 for r in streams),
        'any_stream_span_union_seconds':coverage,'any_stream_span_union_is_all_process_coverage':False,
        'full_session_monitoring_claim':False,'global_concurrent_process_bound_verified_from_streams':False,
        'limitations':['Source reading, editing, collaboration and work outside runtime.execute are not fully monitored.',
            'Old streams used about2-second sampling; later streams use about1 second. Long scheduling/I/O gaps are listed rather than hidden.',
            'No summary means open or interrupted stream; neither process liveness nor death is inferred from mtime.',
            'PID values can be local to separate sandbox namespaces, so cross-stream PID identity/concurrency is not proven.',
            'OS threads include resource monitor and I/O threads; library thread pools are checked separately when a completion summary exists.',
            'CPU increments cover logged endpoints only; they are not total full-session cost.'],
        'UTC':c.now()}
    c.write_json(output/'resource_audit.json',report)
    return report


def snapshot(manifest_path=None,result_root=None,log_root=None,output_dir=None,publish_namespace_ledgers=True):
    manifest_path=Path(manifest_path or c.MANIFEST/'tasks_377.tsv');result_root=Path(result_root or c.RESULT);log_root=Path(log_root or c.LOG)
    output=Path(output_dir or result_root/'progress_ledger');output.mkdir(parents=True,exist_ok=True);started=c.now();errors=[]
    with manifest_path.open() as stream:tasks=list(csv.DictReader(stream,delimiter='\t'))
    old=[t for t in tasks if t['arm']=='old' and t['kind']=='baseline'];panel=[t for t in tasks if str(t.get('footprint_panel','')).lower()=='true']
    counts=Counter((t['arm'],t['kind']) for t in tasks)
    assert len(tasks)==377 and len({t['task_id'] for t in tasks})==377 and len(old)==356 and len({t['patient_id'] for t in old})==356
    assert counts==Counter({('old','baseline'):356,('old','shift'):9,('G','baseline'):3,('G','shift'):9}) and len(panel)==24
    recoveries=[]
    for path in sorted(result_root.glob('engineering*.json')):
        r=_read(path,errors)
        if r:recoveries.append({'path':str(path),'record':r})
    ledger=[];attempts=[]
    for task in sorted(tasks,key=lambda t:int(t['execution_order'])):
        row,entries=inspect_task(task,result_root,errors);ledger.append(row);attempts.extend(entries)
        if len(ledger)<=24 or len(ledger)%50==0:
            c.write_json(output/'progress.json',{'status':'running_snapshot_not_done','tasks_inspected':len(ledger),'total_tasks':377,'last_task':task['task_id'],'read_errors_so_far':len(errors),'UTC':c.now()})
    attempts=classify_attempts(attempts,recoveries)
    pause_path=result_root/'user_scope_pause.json'
    pause=_read(pause_path,errors) if pause_path.exists() else None
    stop_path=result_root/'production_stop_receipt.json'
    stopped=_read(stop_path,errors) if stop_path.exists() else None
    for row in ledger:
        row['execution_control_status']='paused_by_user' if pause else 'authorized_execution_in_progress'
        row['pause_evidence']=str(pause_path) if pause else ''
        row['production_stop_receipt']=str(stop_path) if stopped else ''
        if pause:
            row['overall_status']='paused_by_user_before_start' if row['overall_status']=='registered_not_started' else 'paused_by_user_partial_work_preserved' if row['overall_status']=='partial_work_preserved' else row['overall_status']
    for attempt in attempts:
        attempt['execution_control_status']='paused_by_user' if pause else 'authorized_execution_in_progress'
        # An explicit failed receipt remains a failure, including faults that
        # happened before the user paused. Checkpoint intent is separate.
        attempt['pause_evidence']=str(pause_path) if pause else ''
        checkpoint_error='engineering checkpoint requested' in str(attempt.get('error',''))
        if pause and attempt['recorded_status']=='failed' and checkpoint_error and (_time(attempt.get('ended_or_last_recorded_UTC')) or 0)>=(_time(pause.get('UTC')) or float('inf')):
            attempt['effective_status']='interrupted_by_user_pause_checkpoint_preserved'
            attempt['recovery_evidence']=str(pause_path)
    bytask=defaultdict(Counter)
    for attempt in attempts:bytask[attempt['task_id']][attempt['effective_status']]+=1
    for row in ledger:row['attempt_status_counts']=dict(bytask[row['task_id']])
    repeats=[]
    for task in panel:
        if task['kind']!='shift':continue
        out=result_root/'repeat'/task['arm']/task['patient_id']/task['variant'];complete=out/'complete.json';r=_read(complete,errors) if complete.exists() else None
        repeats.append({'task_id':task['task_id'],'arm':task['arm'],'patient_id':task['patient_id'],'variant':task['variant'],
            'repeat_status':r.get('status','unknown') if r else 'not_completed_not_failed','complete_receipt':str(complete) if r else '',
            'process_liveness':'not_inferred'})
        for path in sorted((out/'attempts').glob('*/status.json')):
            data=_read(path,errors)
            if not data:continue
            status=data.get('status','unknown')
            attempts.append({'task_id':task['task_id'],'patient_id':task['patient_id'],'arm':task['arm'],
                'attempt_kind':'repeat_attempt','attempt_path':str(path),'recorded_status':status,
                'effective_status':'running_recorded_liveness_unknown' if status=='running' else status,
                'started_UTC':data.get('started_UTC'),'ended_or_last_recorded_UTC':data.get('completed_UTC'),
                'error':data.get('error',''),'recovery_evidence':''})
    _tsv(output/'task_ledger.tsv',ledger);_tsv(output/'attempts_ledger.tsv',attempts);_tsv(output/'repeat_ledger.tsv',repeats)
    seal_path=manifest_path.parent/'confirmation_seal.json';seal=_read(seal_path,errors) if seal_path.exists() else None
    intersection=sorted({t['patient_id'] for t in tasks}&set(seal.get('patients',[]) if seal else []))
    scope={'status':'paused_by_user_snapshot_not_build_complete' if pause else 'running_snapshot_not_final_done','snapshot_started_UTC':started,'snapshot_completed_UTC':c.now(),
        'manifest':str(manifest_path),'authorized_arm_configurations':377,'fixed_old_baseline_denominator':356,'old_shift_configurations':9,'G_authorized_configurations':12,
        'unique_D':len({t['d_id'] for t in tasks}),'footprint_panel_configurations':24,'repeat_pairs':18,
        'stage_status_counts':{key:dict(Counter(row[key] for row in ledger)) for key in ('node_status','graph_status','observation_status','locus_status','footprint_status','overall_status')},
        'attempt_effective_counts':dict(Counter(row['effective_status'] for row in attempts)),
        'repeat_status_counts':dict(Counter(row['repeat_status'] for row in repeats)),
        'confirmation_seal_source':str(seal_path),'confirmation_patient_count':seal.get('patient_count') if seal else None,
        'confirmation_all_metadata_WSI_count':seal.get('all_metadata_WSI_count') if seal else None,
        'confirmation_task_intersection':intersection,
        'all_confirmation_WSI_remain_sealed':bool(seal and seal.get('all_WSI_remain_sealed') and seal.get('patient_count')==6 and not intersection),
        'seal_evidence_scope':'registered seal metadata and actual authorized task set; no WSI header/pixel access performed by this ledger',
        'source_registered_header_or_pixel_access':seal.get('header_or_pixel_access_in_this_task') if seal else None,
        'G_other353_graphs':'not_authorized_not_run_in_manifest','old_reference6_included':False,
        'Q':'not_measured','O':'not_measured','F':'not_measured','formal_adoption':False,'selected_G':None,
        'primary_host':'primary_context_not_frozen','full_task_completed':False,
        'user_scope_pause':pause,'production_stop_receipt':stopped,
        'automatic_production_continuation_authorized':False if pause else True,
        'no_edges_or_large_arrays_read':True,'snapshot_is_cross_file_atomic':False,
        'read_errors':errors}
    scope['resource_audit']=resource_audit(log_root,output,errors)
    scope['resource_snapshot_completed_UTC']=c.now()
    c.write_json(output/'scope_seal_status.json',scope);c.write_json(output/'read_errors.json',errors)
    if publish_namespace_ledgers:
        # The initial registration ledger is historical evidence. Atomic
        # replacement protects any prior hard links to that original file.
        before=output/'before_first_publish';before.mkdir(exist_ok=True)
        for name in ('task_ledger.tsv','attempts_ledger.tsv','scope_seal_status.json'):
            target=result_root/name
            if target.exists() and not (before/name).exists():(before/name).write_bytes(target.read_bytes())
            pending=target.with_suffix(target.suffix+'.tmp');pending.write_bytes((output/name).read_bytes());pending.replace(target)
    return scope
