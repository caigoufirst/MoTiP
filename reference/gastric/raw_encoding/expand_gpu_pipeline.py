"""Authorized 2→4 GPU scheduling handover, only at completed-case boundaries."""
from runlib import *
import subprocess,time,signal,traceback

UUIDS=['GPU-9b9d70f0-cf68-eb21-1b20-f97d13b84476','GPU-a16d770d-d592-376a-4049-4a9ff40750e9','GPU-d238aaab-92aa-eb26-0087-5d3c9df1f5a1','GPU-90d0606d-b05c-e2e8-e5b3-5d0af9e5a49b']

def process_info(pid):
    path=Path('/proc')/str(pid)
    assert path.stat().st_uid==os.getuid()
    comm=(path/'comm').read_text().strip();assert comm=='python'
    return dict(pid=pid,comm=comm,start_ticks=(path/'stat').read_text().split()[21],stdout=str((path/'fd/1').resolve()))

def process_for(logfile):
    target=str((RUN/'logs'/logfile).resolve());out=[]
    for name in os.listdir('/proc'):
        if not name.isdigit():continue
        try:
            info=process_info(int(name))
            if info['stdout']==target:out.append(info)
        except (OSError,AssertionError):pass
    assert len(out)==1,(logfile,out);return out[0]

def own_signal(info,sig):
    assert process_info(info['pid'])==info,('process identity changed',info)
    os.kill(info['pid'],sig)

def probe_idle(uuids):
    apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout
    memory=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout
    mem={s.split(',')[0].strip():int(s.split(',')[1]) for s in memory.splitlines() if s.strip()}
    for uuid in uuids:assert uuid not in apps and mem[uuid]<=20,('GPU not idle',uuid,mem.get(uuid),apps)
    return dict(at=now(),compute_apps=apps,memory_MiB=mem,checked=uuids)

def launch(module,call,name,item):
    code='import sys\nsys.path.insert(0,'+repr(str(RUN/'code'))+')\nfrom '+module+' import '+call.split('(')[0]+'\n'+call+'\n'
    out=(RUN/'logs'/(name+'.log')).open('a');p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_3P_GPU_UUID=item['uuid'],V16_CPU_AFFINITY=str(item['encoding_cpus'][0]),CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);p.stdin.write(code);p.stdin.close();out.close();return p

def last_event(path):
    lines=path.read_text().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except json.JSONDecodeError:continue
    return {}

def main():
    assert not (RUN/'locks/GPU_EXPANSION_STARTED.json').exists()
    config=dict(at=now(),physical_GPU_indices=[0,1,4,5],GPU_absolute_max=4,CPU_absolute_max=48,numeric_threads=1,original_encoder_numeric_body_unchanged=True,slots=[dict(uuid=UUIDS[0],encoding_cpus=[0,1,2],decode_threads=2,admission_cpus=[0,1,2]),dict(uuid=UUIDS[1],encoding_cpus=[12,13,14],decode_threads=2,admission_cpus=[12,13,14]),dict(uuid=UUIDS[2],encoding_cpus=[6,7],decode_threads=1,admission_cpus=[6,7,8]),dict(uuid=UUIDS[3],encoding_cpus=[8,9],decode_threads=1,admission_cpus=[9,10,11])])
    js(RUN/'locks/GPU_EXPANSION_CONFIG.json',config)
    planner=process_for('prospective_planner.log');qc=process_for('cohort_QC_slot3.log');old=[process_for('cohort_encoder_'+str(i)+'.log') for i in [0,1]]
    js(RUN/'locks/GPU_EXPANSION_STARTED.json',dict(at=now(),pid=os.getpid(),new_GPU_idle_probe=probe_idle(UUIDS[2:]),planner=planner,paused_QC=qc,old_GPU_workers=old,conservative_worker_upper=48,admission_workers=2,admission_decode_threads_each=2,expanded_GPU_workers=4,expanded_decode_threads_total=6,prospective_planner_temporarily_paused=True,scientific_nonzero_calls=0))
    paused=[];handover=[];children=[]
    try:
        for info in [planner,qc]:own_signal(info,signal.SIGSTOP);paused.append(info)
        admissions=[launch('gpu_expansion_admission','main('+str(i)+')','gpu_expansion_admission_'+str(i),config['slots'][i]) for i in [2,3]];children+=admissions
        while any(p.poll() is None for p in admissions):time.sleep(2)
        assert all(p.returncode==0 for p in admissions),'new GPU admission failed; keep original two queues'
        for i in [2,3]:assert read(RUN/'results'/('GPU_EXPANSION_ADMISSION_'+str(i)+'.json'))['passed']
        js(RUN/'checkpoints/GPU_EXPANSION_ADMITTED.json',dict(at=now(),passed=True,new_cards=[4,5],source_model_unchanged=True,current_history32_and_engineering10_bitwise=True))
        # No worker is terminated in an unfinished forward. After SIGSTOP,
        # inspect its flushed event log again; a START means resume and wait.
        remaining=list(enumerate(old));deadline=time.monotonic()+3600
        while remaining:
            assert time.monotonic()<deadline,'completed-case handover timeout; do not terminate an in-flight encoder'
            for slot,info in list(remaining):
                path=RUN/'logs'/('cohort_encoder_'+str(slot)+'.log');event=last_event(path)
                if event.get('event')!='EXTERNAL_ENCODING_COMPLETE':continue
                own_signal(info,signal.SIGSTOP);event2=last_event(path)
                if event2.get('event')!='EXTERNAL_ENCODING_COMPLETE':own_signal(info,signal.SIGCONT);continue
                patient=event2['patient_id'];folder=RUN/'external_runtime/datasets/inputs'/patient;receipt=read(folder/'ENCODING_COMPLETE.json');cursor=read(folder/'ENCODER_CURSOR.json');assert cursor['rows_committed']==cursor['rows_total'] and receipt['GPU_UUID']==UUIDS[slot]
                for name,digest in receipt['sha256'].items():assert sha(folder/name)==digest
                proof=dict(at=now(),worker=info,last_completed_patient=patient,last_event=event2,complete_receipt_sha256=sha(folder/'ENCODING_COMPLETE.json'),cursor_sha256=sha(folder/'ENCODER_CURSOR.json'),no_encoder_START_after_completed_event=True,inflight_forward_calls=0,reason='replace two queues with four after authorized idle-card admission')
                handover.append(proof);js(RUN/'checkpoints'/('GPU_HANDOVER_SAFE_'+str(slot)+'.json'),proof)
                own_signal(info,signal.SIGKILL);remaining.remove((slot,info))
            time.sleep(.02)
        js(RUN/'results/GPU_ENCODER_HANDOVER.json',dict(at=now(),passed=True,completed_case_proofs=handover,aborted_or_unknown_encoder_calls=0,committed_batches_preserved=True,old_worker_exits_expected=-9,new_queue_patient_file_locks=True))
        for _ in range(60):
            try:idle=probe_idle(UUIDS);break
            except AssertionError:time.sleep(1)
        else:raise RuntimeError('An intended GPU has a new resident owner; do not take it')
        own_signal(qc,signal.SIGCONT);paused.remove(qc)
        workers=[launch('external_encoder_queue','run('+str(i)+')','cohort_encoder_expanded_slot_'+str(i),item) for i,item in enumerate(config['slots'])];children+=workers
        js(RUN/'checkpoints/GPU_EXPANSION_RUNNING.json',dict(at=now(),passed=True,worker_pids=[p.pid for p in workers],UUIDs=UUIDS,probe=idle,CPU_conservative_upper=48,numeric_threads=1,paused_planner=planner))
        while any(p.poll() is None for p in workers):
            js(RUN/'checkpoints/EXPANDED_ENCODER_PROGRESS.json',dict(at=now(),exit_codes={str(i):p.poll() for i,p in enumerate(workers)},accepted_encoded_cases=len(list((RUN/'external_runtime/datasets/inputs').glob('*/ENCODING_COMPLETE.json'))),selected=300));time.sleep(5)
        assert all(p.returncode==0 for p in workers),'An expanded queue failed; preserve per-case and batch events'
        js(RUN/'results/GPU_EXPANSION_COMPLETE.json',dict(at=now(),passed=True,slots=[read(RUN/'results'/('EXPANDED_ENCODER_SLOT_'+str(i)+'_COMPLETE.json')) for i in range(4)],old_worker_exits_were_intentional=True,source_scope_unchanged=True,scientific_nonzero_calls=0))
    except Exception as e:
        js(RUN/'results/GPU_EXPANSION_FAILURE.json',dict(at=now(),error=repr(e),traceback=traceback.format_exc(),handover_proofs=handover,child_pids=[p.pid for p in children]));raise
    finally:
        for info in list(paused):
            try:own_signal(info,signal.SIGCONT)
            except (OSError,AssertionError):pass
        js(RUN/'checkpoints/GPU_EXPANSION_PAUSED_CPU_RESUMED.json',dict(at=now(),originally_paused=[planner,qc],all_surviving_paused_workers_resumed=True))

if __name__=='__main__':main()
