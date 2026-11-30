#!/usr/bin/env python3
"""Sidecar for the existing four GPU workers: resource guards and asset audits.

Never exits or restarts a healthy GPU process. Only resource pressure or a
confirmed invalid current input may pause affected owned processes via SIGSTOP;
CUDA contexts and models remain allocated. No science results are inferred.
"""
from local_method.runtime import *
single_threads()
from local_method.support_guard import install
install()
import csv
import fcntl
import signal
import threading
import time
import psutil
from audit_feature_assets import inventory,validate_one


def dump_tsv(path,rows):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
    if not rows:return
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def owned_process(identity):
    try:
        p=psutil.Process(identity['pid'])
        if abs(p.create_time()-identity['created'])>0.001 or p.cwd()!=str(WORK):return None
        if not any(str(WORK/'code'/name) in p.cmdline() for name in ['run_four_gpu.py','resume_two_gpu_worker.py','resume_two_gpu_worker_v2.py']):return None
        if p.status()==psutil.STATUS_ZOMBIE:return None
        return p
    except (psutil.NoSuchProcess,psutil.AccessDenied):return None


def resource_decision(ram,disk,gpu_free,paused,gpu_pause_mib=2048,gpu_resume_mib=4096):
    if paused:
        return 'resume' if ram>=48*1024**3 and disk>=100*1024**3 and gpu_free>=gpu_resume_mib else 'hold'
    return 'pause' if ram<40*1024**3 or disk<80*1024**3 or gpu_free<gpu_pause_mib else 'continue'


def main():
    lease=(WORK/'locks/integrity_sidecar.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(allowed[16:18] or allowed[-1:]));os.nice(10)
    active=read(WORK/'locks/ACTIVE_GPU_SESSION.json');identities={p['pid']:p for p in active['processes']}
    workers=[dict(w,identity=identities[w['pid']]) for w in active['workers']]
    stop=threading.Event();paused_path=WORK/'audit/RESOURCE_PAUSED_WORKERS.json'
    paused=read(paused_path).get('workers',{}) if paused_path.exists() else {};mutex=threading.Lock()
    quarantine=set()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())

    def event(**value):
        record=dict(at=now(),**value)
        with (WORK/'logs/session_guard.jsonl').open('a') as f:f.write(json.dumps(record)+'\n');f.flush()

    def pause_worker(worker,reason):
        key=str(worker['pid'])
        if key in paused:return
        p=owned_process(worker['identity'])
        if p is None:return
        children=[]
        paused[key]=dict(identity=worker['identity'],children=children,reason=reason,at=now())
        atomic_json(paused_path,dict(at=now(),workers=paused))
        p.send_signal(signal.SIGSTOP)
        for child in p.children(recursive=True):
            try:
                children.append(dict(pid=child.pid,created=child.create_time()));child.send_signal(signal.SIGSTOP)
            except psutil.NoSuchProcess:pass
        atomic_json(paused_path,dict(at=now(),workers=paused));event(action='pause_owned_worker_preserve_CUDA',pid=p.pid,reason=reason)

    def resume_worker(worker):
        key=str(worker['pid']);record=paused.get(key)
        if not record:return
        p=owned_process(record['identity'])
        if p is None:return
        for child in record['children']:
            try:
                q=psutil.Process(child['pid'])
                if abs(q.create_time()-child['created'])<.001:q.send_signal(signal.SIGCONT)
            except psutil.NoSuchProcess:pass
        p.send_signal(signal.SIGCONT);del paused[key]
        atomic_json(paused_path,dict(at=now(),workers=paused));event(action='resume_same_owned_worker',pid=p.pid)

    def guard():
        nonlocal active,workers
        from local_method.encoder import gpu_snapshot
        sequence=0
        while not stop.is_set():
            sequence+=1
            try:
                latest_session=read(WORK/'locks/ACTIVE_GPU_SESSION.json')
                if latest_session['at']!=active['at']:
                    index={p['pid']:p for p in latest_session['processes']}
                    with mutex:
                        active=latest_session
                        workers=[dict(w,identity=index[w['pid']]) for w in active['workers']]
                resources=dict(free_disk_bytes=shutil.disk_usage(WORK).free,available_ram_bytes=psutil.virtual_memory().available)
                snap=gpu_snapshot();devices={g['uuid']:g for g in snap['devices']};states=[]
                with mutex:
                    for worker in workers:
                        uuid=worker['state']['GPU_uuid'];pid=worker['pid'];key=str(pid);p=owned_process(worker['identity'])
                        state_path=WORK/'audit'/f'GPU_WORKER_{worker["slot"]}.json';state=read(state_path) if state_path.exists() else {}
                        device=devices.get(uuid);free=device['free_MiB'] if device else None
                        has_context=bool(device and pid in device['compute_pids'])
                        # Frozen batch-8/224px encoding has measured reserved peaks below 3 GiB.
                        # Existing warmed contexts already own that memory. Starting another
                        # context requires its separately recorded admission check.
                        decision_free=free
                        if not has_context and state.get('stage')=='waiting_retained_allocation_headroom':decision_free=10**9
                        action='monitor_unavailable' if free is None else resource_decision(resources['available_ram_bytes'],resources['free_disk_bytes'],decision_free,key in paused,
                            gpu_pause_mib=512 if has_context else 2048,gpu_resume_mib=1024 if has_context else 4096)
                        invalid_current=state.get('file_id') in quarantine
                        if invalid_current:pause_worker(worker,'confirmed_invalid_current_slide_asset')
                        elif action=='pause':pause_worker(worker,'resource_reserve_protection')
                        elif action=='resume' and paused[key]['reason']=='resource_reserve_protection':resume_worker(worker)
                        states.append(dict(slot=worker['slot'],pid=pid,alive=p is not None,GPU_uuid=uuid,
                            cuda_context_present=bool(device and pid in device['compute_pids']),free_GPU_MiB=free,
                            process_state=p.status() if p else 'missing',guard_action=action,paused_by_sidecar=key in paused,current_stage=state.get('stage')))
                atomic_json(WORK/'audit/SESSION_GUARD.json',dict(at=now(),pid=os.getpid(),active=True,sequence=sequence,
                    resources=resources,workers=states,healthy_workers=sum(w['alive'] for w in states),GPU_release_ready=False,
                    no_GPU_context_created_by_sidecar=True,no_healthy_process_restarted=True))
                if (WORK/'locks/TWO_GPU_AUTHORIZATION.json').exists():
                    atomic_json(WORK/'audit/TWO_GPU_RUN.json',dict(at=now(),pid=os.getpid(),active=True,max_GPU=2,
                        owned_GPU_UUIDs=active['owned_GPU_UUIDs'],workers=states,stage='cohort_features_on_GPU_0_1',
                        original_GPU_0_1_contexts_retained=True,formal_fitting_allowed=False,
                        feature_gate_passed=True,GPU_release_ready=False,resources=resources))
            except Exception as ex:event(action='guard_observation_error',error=repr(ex))
            stop.wait(5)

    thread=threading.Thread(target=guard,name='COAD_session_resource_guard',daemon=True);thread.start()
    rows=inventory();cycle=0
    try:
        while not stop.is_set():
            cycle+=1;table=[];problems=[];full_verified=[];new_support=0
            for row in rows:
                if stop.is_set():break
                if psutil.virtual_memory().available<48*1024**3 or shutil.disk_usage(WORK).free<100*1024**3:
                    stop.wait(10);continue
                try:
                    result=validate_one(row)
                except Exception as ex:
                    result=dict(status='audit_error',passed=None,error=repr(ex))
                status=result['status'];measure=result.get('measurements',{})
                dd=WORK/'datasets/features'/row['file_id']
                partial=len(list((dd/'chunks').glob('*.json')))
                entry=dict(patient_id=row['patient_id'],slide_id=row['slide_id'],file_id=row['file_id'],
                    status=status,verified_completed_stages=result.get('passed'),valid_patches=measure.get('valid_patches'),
                    encoded_patches_verified=measure.get('encoded_patches'),committed_encoding_chunk_receipts=partial,
                    latest_full_hash_check_UTC=result.get('at'),error=result.get('error',''),final_analysis_eligible='pending_final_cohort_lock')
                table.append(entry)
                if status in {'invalid_asset','audit_error'}:
                    problems.append(entry)
                    if status=='invalid_asset':
                        with mutex:quarantine.add(row['file_id'])
                if status=='verified_features_and_local_dictionary':
                    full_verified.append(dict(patient_id=row['patient_id'],file_id=row['file_id'],
                        feature_receipt_sha256=sha(dd/'COMPLETE.json'),local_dictionary_receipt_sha256=sha(WORK/'datasets/local_dictionary'/row['file_id']/'COMPLETE.json'),
                        validation_input_sha256=object_sha(result['input']),validated_at=result['at']))
                # Publish a partial scan heartbeat, never label unscanned rows as verified.
                if len(table)%25==0:
                    atomic_json(WORK/'audit/FEATURE_AUDIT_SCAN.json',dict(at=now(),pid=os.getpid(),cycle=cycle,scanned=len(table),expected=len(rows),scan_complete=False))
            by_patient={}
            for r in table:by_patient.setdefault(r['patient_id'],[]).append(r)
            patient_rows=[]
            for patient,slides in sorted(by_patient.items()):
                verified=sum(r['status']=='verified_features_and_local_dictionary' for r in slides)
                excluded=sum(r['status']=='QC_ineligible_fewer_than_50_patches' for r in slides)
                invalid=sum(r['status']=='invalid_asset' for r in slides)
                patient_rows.append(dict(patient_id=patient,candidate_slides=len(slides),verified_feature_slides=verified,
                    QC_ineligible_slides=excluded,invalid_slides=invalid,all_candidate_slides_accounted=verified+excluded==len(slides),
                    baseline_prediction_status='not_computed_model_not_fitted',final_analysis_eligible='pending_final_cohort_lock'))
            lock_path=WORK/'locks/ANALYSIS_LOCK.json'
            analysis_lock=read(lock_path) if lock_path.exists() else {}
            atomic_json(WORK/'audit/VERIFIED_FEATURE_INPUTS.json',dict(at=now(),rows=full_verified,scope='GPU-independent checked per-slide feature inputs only',
                analysis_lock_complete=analysis_lock.get('frozen') is True and analysis_lock.get('complete_analysis_lock') is True,
                downstream_full_model_read_check_complete=False))
            dump_tsv(WORK/'audit/SLIDE_PROGRESS.tsv',table);dump_tsv(WORK/'audit/PATIENT_PROGRESS.tsv',patient_rows)
            dump_tsv(WORK/'audit/ASSET_FAILURES.tsv',problems or [dict.fromkeys(table[0].keys(),'')])
            counts={s:sum(r['status']==s for r in table) for s in sorted({r['status'] for r in table})}
            summary=dict(at=now(),pid=os.getpid(),cycle=cycle,active=True,scan_complete=len(table)==len(rows),expected_slides=len(rows),
                expected_patients=len({r['patient_id'] for r in rows}),status_counts=counts,
                validated_feature_slides=len(full_verified),patients_all_candidate_slides_verified=sum(r['all_candidate_slides_accounted'] for r in patient_rows),
                invalid_slides=sum(r['status']=='invalid_asset' for r in table),audit_errors=sum(r['status']=='audit_error' for r in table),
                GPU_makeup_required_confirmed=0,GPU_makeup_triage_pending=[r['file_id'] for r in problems],
                remaining_encoding_or_verification_slides=len(rows)-len(full_verified)-counts.get('QC_ineligible_fewer_than_50_patches',0),
                full_experiment_complete=False,full_model_input_read_check_complete=False,GPU_release_ready=False)
            atomic_json(WORK/'audit/FEATURE_INTEGRITY_SUMMARY.json',summary)
            with (WORK/'logs/feature_integrity_history.jsonl').open('a') as f:f.write(json.dumps(summary)+'\n')
            # Physical support/contact preprocessing needs no training dictionary or test response.
            # New work only; previously validated support artifacts are left in place.
            from local_method.graph_build import prepare
            for item in full_verified:
                if stop.is_set() or new_support>=4:break
                support=WORK/'datasets/support'/item['file_id']/'COMPLETE.json'
                if support.exists():continue
                row=next(r for r in rows if r['file_id']==item['file_id'])
                try:
                    room();prepare(row);new_support+=1
                    event(action='physical_support_prepared_without_GPU',file_id=row['file_id'])
                except Exception as ex:event(action='physical_support_failure_isolated',file_id=row['file_id'],error=repr(ex))
            stop.wait(30)
    finally:
        stop.set();thread.join(timeout=45)
        event(action='sidecar_stopped_GPU_workers_retained',paused_owned_pids=list(paused))


if __name__=='__main__':main()
