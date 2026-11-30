"""Stop only recorded COAD-owned work after complete delivery and acceptance."""
from .runtime import *
import signal
import time
import psutil


def close_after_acceptance():
    out=Path(CONFIG['output_root'])
    if not (out/'FINAL_ACCEPTANCE.json').exists() or not (out/'DELIVERY_COMPLETE.json').exists():raise ValueError('Completed acceptance and delivery are required before session closure')
    accept=read(out/'FINAL_ACCEPTANCE.json');delivery=read(out/'DELIVERY_COMPLETE.json')
    if not accept.get('passed') or not accept.get('full_experiment_completed') or not reusable(out/'DELIVERY_COMPLETE.json',delivery['input']):raise ValueError('Successful independent acceptance and verified delivery required before session closure')
    summary=read(WORK/'audit/FEATURE_INTEGRITY_SUMMARY.json');support=read(WORK/'audit/SUPPORT_INTEGRITY_SUMMARY.json')
    if summary['remaining_encoding_or_verification_slides'] or summary['invalid_slides'] or summary['audit_errors'] or support['pending_slides'] or support['invalid_or_audit_errors']:raise ValueError('Outstanding feature/support checks prohibit GPU release')
    active=read(WORK/'locks/ACTIVE_GPU_SESSION.json');byid={p['pid']:p for p in active['processes']};targets=[];records=[]
    for worker in active['workers']:
        identity=byid[worker['pid']]
        try:p=psutil.Process(identity['pid'])
        except psutil.NoSuchProcess:records.append(dict(pid=identity['pid'],status='already_exited'));continue
        if abs(p.create_time()-identity['created'])>.001 or p.cwd()!=str(WORK):raise ValueError('Owned GPU process identity changed; no signal sent')
        if not any(str(WORK/'code'/n) in p.cmdline() for n in ('run_four_gpu.py','resume_two_gpu_worker.py','resume_two_gpu_worker_v2.py')):raise ValueError('GPU process command mismatch')
        state=read(WORK/'audit'/f'GPU_WORKER_{worker["slot"]}.json')
        if state.get('stage') not in ('feature_queue_complete','reassigned_queue_complete_model_retained'):raise ValueError('GPU worker is not at completed queue boundary: '+str(state))
        targets.append(p)
    # First end guards/supervisors that could resume paused workers. Commands,
    # working directory and their published PIDs all belong to this run.
    for name in ('SESSION_GUARD.json','SUPPORT_INTEGRITY_SUMMARY.json','FOUR_GPU_RUN.json','GEOMETRY_PRECOMPUTE.json',*[f'GEOMETRY_BACKFILL_{s}.json' for s in range(4)]):
        path=WORK/'audit'/name
        if not path.exists():continue
        pid=read(path).get('pid')
        if not pid or pid==os.getpid():continue
        try:p=psutil.Process(pid)
        except psutil.NoSuchProcess:continue
        if p.cwd()!=str(WORK) or not any(str(WORK/'code'/script) in p.cmdline() for script in ('monitor_integrity.py','audit_support_assets.py','run_four_gpu.py','precompute_geometry.py','geometry_backfill.py')):raise ValueError('COAD auxiliary process identity mismatch')
        p.send_signal(signal.SIGTERM);records.append(dict(pid=pid,status='owned_auxiliary_termination_requested',source=name))
    for p in targets:
        try:
            if p.status()==psutil.STATUS_STOPPED:p.send_signal(signal.SIGCONT)
            p.send_signal(signal.SIGTERM);records.append(dict(pid=p.pid,status='completed_owned_GPU_worker_termination_requested'))
        except psutil.NoSuchProcess:pass
    gone,alive=psutil.wait_procs(targets,timeout=15)
    result=dict(at=now(),passed=not alive,terminated_owned_GPU_pids=[p.pid for p in gone],still_exiting_pids=[p.pid for p in alive],records=records,
                independent_acceptance=artifact(out/'FINAL_ACCEPTANCE.json'),all_required_work_complete=True,unrelated_processes_or_GPUs_touched=False)
    atomic_json(WORK/'audit/SESSION_CLOSE.json',result)
    if alive:raise RuntimeError('Owned completed processes still exiting; no unrelated signal sent')
    return result
