#!/usr/bin/env python3
"""Controlled CPU-only resume, preserving completed file identities and GPUs.

This handoff does not re-audit all scientific artifacts. Payload validation is
performed by their consumers and independent acceptance. It verifies that the
handoff itself changes no committed receipt inode/size/mtime/ctime.
"""
from local_method.runtime import *
single_threads()
import psutil
import signal
import subprocess
import time
def stamp(path):
    p=Path(path);s=p.stat()
    return dict(path=str(p),device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)


def unchanged(items):
    try:return all(stamp(s['path'])==s for s in items)
    except (FileNotFoundError,OSError):return False



def describe(p):return dict(pid=p.pid,created=p.create_time(),command=p.cmdline(),cwd=p.cwd())


def main():
    os.sched_setaffinity(0,{31})
    pp=WORK/'locks/ENGINEERING_ERRATUM_IO_EXECUTION_V1.json';policy=read(pp)
    gate=read(WORK/'audit/IO_BOOTSTRAP_VALIDATION.json')
    assert gate['passed'] and gate['policy']==artifact(pp)
    assert artifact(WORK/'locks/ANALYSIS_LOCK.json')==policy['analysis_lock']
    assert read(WORK/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json')['passed']
    if (WORK/'models/MODEL_REGISTRY.json').exists():raise ValueError('C3-only handoff; inspect changed stage before any signal')
    ctl=psutil.Process(read(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json')['pid'])
    command=[str(WORK/'env/numeric/bin/python'),str(WORK/'code/run_cross_cancer.py'),'continue-formal']
    assert ctl.cmdline()==command and ctl.cwd()==str(WORK)
    folds=[]
    for i in range(5):
        state=read(WORK/'audit'/f'FORMAL_FOLD_{i}.json');assert state['stage']=='C3_training'
        p=psutil.Process(state['pid'])
        assert p.ppid()==ctl.pid and os.getpgid(p.pid)==p.pid
        assert p.cmdline()==command[:2]+['formal-fold','--fold',str(i)] and p.cwd()==str(WORK)
        folds.append(p)
    gpu_ids=[24092,24093,313590,118615];gpu_before=[describe(psutil.Process(p)) for p in gpu_ids]
    out=WORK/'audit/cpu_handoffs'/('io_v2_'+now().replace(':','-'));out.mkdir(parents=True,exist_ok=False)
    plan=dict(at=now(),policy=artifact(pp),code=artifact(__file__),old_controller=describe(ctl),old_folds=[describe(p) for p in folds],GPU_before=gpu_before,GPU_processes_signalled=False)
    atomic_json(out/'PLAN.json',plan)
    ctl.suspend();suspended=[]
    try:
        for p in folds:os.killpg(p.pid,signal.SIGSTOP);suspended.append(p)
        groups={p.pid for p in folds};members=[]
        for p in psutil.process_iter():
            try:
                if os.getpgid(p.pid) not in groups:continue
                if p.pid in gpu_ids or p.cmdline()[0]!=command[0]:raise ValueError('Unexpected CPU group member')
                members.append(p)
            except (psutil.NoSuchProcess,ProcessLookupError):continue
        previous=read(WORK/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json')
        index_path=Path(previous['receipt']['path']).parent/'CHECKPOINTS_BEFORE.json'
        previous_index=read(index_path)
        known={a['path'] for a in previous_index['artifacts']}
        # Use explicit, already checksum-verified paths. Walking millions of
        # unrelated directory entries is not needed for an atomic CPU resume.
        for p in (WORK/'models/dictionaries').iterdir():
            rp=p/'COMPLETE.json'
            if rp.is_file():known.add(str(rp))
        rows={r['patient_id']:r for r in read(WORK/'locks/ANALYSIS_LOCK.json')['cohort']['selected_slides']}
        full_scopes=set(read(WORK/'locks/ANALYSIS_LOCK.json')['full_measurement_scope_ids'])
        for process in members:
            lp=WORK/'audit/measurement_execution'/(str(process.pid)+'.jsonl')
            if not lp.is_file():continue
            for line in lp.read_text().splitlines():
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                if r.get('status')!='new_measurement':continue
                fid=rows[r['patient_id']]['file_id']
                if r['scope_id'] in full_scopes:
                    rp=WORK/'datasets/representations'/r['dictionary_id']/fid/'measurement'/('COMPLETE.json' if r['full'] else 'COARSE_COMPLETE.json')
                else:rp=WORK/'datasets/compact_backbone_inputs_v2'/r['dictionary_id']/fid/'COMPLETE.json'
                known.add(str(rp))
        saved=[stamp(p) for p in sorted(known)]
        atomic_json(out/'INVENTORY_METHOD.json',dict(at=now(),prior_verified_index=artifact(index_path),known_completed_paths=len(saved),
                    broad_directory_walk_avoided=True,new_successful_physical_measurements_included=True,
                    verification_scope='known complete receipts; no claim to discover every unrelated/uncommitted file; handoff deletes or rewrites no assets'))
        atomic_json(out/'COMMITTED_FILE_IDENTITIES_BEFORE.json',dict(at=now(),file_identities=saved,
                    verification_level='handoff mutation detection; payload checks remain with consumers',previous_complete_checksum_handoff=artifact(WORK/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json')))
        for p in [WORK/'audit/FORMAL_PIPELINE_LAUNCH.json',WORK/'audit/FORMAL_PIPELINE.json',*[WORK/'audit'/f'FORMAL_FOLD_{i}.json' for i in range(5)]]:shutil.copyfile(p,out/p.name)
        ctl.terminate();ctl.resume()
        for p in folds:os.killpg(p.pid,signal.SIGTERM);os.killpg(p.pid,signal.SIGCONT)
        alive=[ctl,*members]
        for attempt in range(24):
            _,alive=psutil.wait_procs(alive,timeout=5)
            alive=[p for p in alive if p.status()!=psutil.STATUS_ZOMBIE]
            if not alive:break
            log('io_handoff_waiting_for_own_CPU_exit',pids=[p.pid for p in alive])
        if alive:raise RuntimeError('Old CPU processes still active; no replacement launched')
        assert unchanged(saved)
    except BaseException:
        for p in suspended:
            try:os.killpg(p.pid,signal.SIGCONT)
            except ProcessLookupError:pass
        try:ctl.resume()
        except psutil.NoSuchProcess:pass
        raise
    env=os.environ.copy();env.update(policy['launch_environment'])
    with (WORK/'logs/formal_pipeline.log').open('a') as log_file:
        child=subprocess.Popen(command,cwd=WORK,env=env,stdin=subprocess.DEVNULL,stdout=log_file,stderr=subprocess.STDOUT,start_new_session=True)
    launch=dict(at=now(),pid=child.pid,command=command,cwd=str(WORK),environment=policy['launch_environment'],CPU_checkpoint_handoff=str(out),execution_erratum=artifact(pp),GPU_processes_not_interrupted=True)
    atomic_json(WORK/'audit/FORMAL_PIPELINE_LAUNCH.json',launch)
    assert unchanged(saved)
    gpu_after=[describe(psutil.Process(p)) for p in gpu_ids];assert gpu_before==gpu_after
    assert artifact(WORK/'locks/ANALYSIS_LOCK.json')==policy['analysis_lock']
    done=dict(plan,passed=True,at=now(),new_controller=launch,GPU_after=gpu_after,preserved_committed_receipt_file_identities=len(saved),
              original_analysis_lock_preserved=True,configured_measurement_workers=30,original_scientific_checks_retained=True)
    atomic_json(out/'COMPLETE.json',done);atomic_json(WORK/'audit/IO_EXECUTION_CPU_HANDOFF.json',dict(done,receipt=artifact(out/'COMPLETE.json')))
    log('io_execution_CPU_handoff_complete',controller=child.pid,committed_files_preserved=len(saved),GPU_sessions_preserved=True)

if __name__=='__main__':main()
