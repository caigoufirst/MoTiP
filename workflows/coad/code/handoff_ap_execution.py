#!/usr/bin/env python3
"""Resume only this run's CPU groups with validated AP engineering adapters."""
from local_method.runtime import *
single_threads()
import psutil,signal,subprocess,time
from prepare_ap_handoff_inventory import stamp

def describe(p):return dict(pid=p.pid,created=p.create_time(),command=p.cmdline(),cwd=p.cwd())
def unchanged(items):
    try:return all(stamp(s['path'])==s for s in items)
    except (FileNotFoundError,OSError):return False

def main():
    os.sched_setaffinity(0,{31})
    pp=WORK/'locks/ENGINEERING_ERRATUM_AP_EXECUTION_V1.json';policy=read(pp)
    gate=read(WORK/'audit/AP_BOOTSTRAP_VALIDATION.json');assert gate['passed'] and gate['policy']==artifact(pp)
    assert artifact(WORK/'locks/ANALYSIS_LOCK.json')==policy['analysis_lock']
    invp=WORK/'audit/AP_HANDOFF_INVENTORY.json';inv=read(invp);assert inv['passed'];snapshot=read(inv['receipt'])
    ctl=psutil.Process(read(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json')['pid']);assert ctl.pid==snapshot['controller_pid']
    command=[str(WORK/'env/numeric/bin/python'),str(WORK/'code/run_cross_cancer.py'),'continue-formal']
    assert ctl.cmdline()==command and ctl.cwd()==str(WORK)
    if (WORK/'models/MODEL_REGISTRY.json').exists():raise ValueError('C3-only handoff: model registry appeared; review before signals')
    folds=[]
    for i in range(5):
        s=read(WORK/'audit'/f'FORMAL_FOLD_{i}.json');assert s['stage']=='C3_training'
        p=psutil.Process(s['pid']);assert p.ppid()==ctl.pid and os.getpgid(p.pid)==p.pid
        assert p.cmdline()==command[:2]+['formal-fold','--fold',str(i)] and p.cwd()==str(WORK)
        folds.append(p)
    gpu_ids=[24092,24093,313590,118615];before=[describe(psutil.Process(p)) for p in gpu_ids]
    saved=snapshot['known_committed_file_identities']
    # Bulk verification happens with existing work still running, not stopped.
    if not unchanged(saved):raise ValueError('Inventory identity changed before handoff')
    out=WORK/'audit/cpu_handoffs'/('ap_'+now().replace(':','-'));out.mkdir(parents=True,exist_ok=False)
    plan=dict(at=now(),policy=artifact(pp),code=artifact(__file__),old_controller=describe(ctl),old_folds=[describe(p) for p in folds],
              GPU_before=before,GPU_processes_signalled=False,precomputed_inventory=artifact(inv['receipt']))
    atomic_json(out/'PLAN.json',plan)
    for path in [WORK/'audit/FORMAL_PIPELINE_LAUNCH.json',WORK/'audit/FORMAL_PIPELINE.json',*[WORK/'audit'/f'FORMAL_FOLD_{i}.json' for i in range(5)]]:
        shutil.copyfile(path,out/path.name)
    ctl.suspend();suspended=[];members=[]
    try:
        for p in folds:os.killpg(p.pid,signal.SIGSTOP);suspended.append(p)
        groups={p.pid for p in folds}
        for p in psutil.process_iter():
            try:
                if os.getpgid(p.pid) not in groups:continue
                if p.pid in gpu_ids or p.cmdline()[0]!=command[0]:raise ValueError('Unexpected CPU process group member')
                members.append(p)
            except (psutil.NoSuchProcess,ProcessLookupError):pass
        ctl.terminate();ctl.resume()
        for p in folds:os.killpg(p.pid,signal.SIGTERM);os.killpg(p.pid,signal.SIGCONT)
        alive=[ctl,*members]
        for attempt in range(24):
            _,alive=psutil.wait_procs(alive,timeout=5)
            alive=[p for p in alive if p.status()!=psutil.STATUS_ZOMBIE]
            if not alive:break
        if alive:raise RuntimeError('Old CPU group still alive; no duplicate launch')
    except BaseException:
        for p in suspended:
            try:os.killpg(p.pid,signal.SIGCONT)
            except ProcessLookupError:pass
        try:ctl.resume()
        except psutil.NoSuchProcess:pass
        raise
    env=os.environ.copy();env.update(policy['launch_environment'])
    with (WORK/'logs/formal_pipeline.log').open('a') as h:
        child=subprocess.Popen(command,cwd=WORK,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT,start_new_session=True)
    launch=dict(at=now(),pid=child.pid,command=command,cwd=str(WORK),environment=policy['launch_environment'],
                CPU_checkpoint_handoff=str(out),execution_erratum=artifact(pp),GPU_processes_not_interrupted=True)
    atomic_json(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json',launch)
    # Verify every inventoried completed identity after launch, alongside work.
    assert unchanged(saved)
    after=[describe(psutil.Process(p)) for p in gpu_ids];assert before==after
    assert artifact(WORK/'locks/ANALYSIS_LOCK.json')==policy['analysis_lock']
    result=dict(plan,passed=True,at=now(),new_controller=launch,GPU_after=after,
                inventoried_model_checkpoint_identities_preserved=len(saved),original_analysis_lock_preserved=True,
                configured_measurement_workers=30,no_asset_deleted_or_rewritten_by_handoff=True,
                inventory_is_not_full_payload_reacceptance=True,full_payload_validation_remains_with_consumers=True,
                measurement_receipt_ledger=artifact(snapshot['known_completed_paths']),
                measurement_receipts_not_re_statted_for_handoff=True)
    atomic_json(out/'COMPLETE.json',result)
    atomic_json(WORK/'audit/AP_EXECUTION_CPU_HANDOFF.json',dict(result,receipt=artifact(out/'COMPLETE.json')))
    log('AP_execution_CPU_handoff_complete',controller=child.pid,preserved=len(saved),GPU_sessions_preserved=True)

if __name__=='__main__':main()
