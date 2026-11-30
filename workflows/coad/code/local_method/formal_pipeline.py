"""Local C2-to-C6 continuation; keep the acquired encoder sessions intact."""
from .runtime import *
single_threads()
import fcntl
import pickle
import subprocess
import time
import traceback
import psutil


def progress(stage,**values):
    atomic_json(WORK/'audit/FORMAL_PIPELINE.json',dict(at=now(),pid=os.getpid(),stage=stage,requires_PAAD_release=False,
        GPU_session_retained_until_acceptance=True,full_experiment_complete=False,**values))


def register_model(fold,runner,models):
    path=runner.output/'outer'/object_sha(models['CT']['input'])/'models.pkl';rp=path.parent/'COMPLETE.json';r=read(rp)
    if not reusable(rp,r['input']):raise ValueError('Unverified formal fitted model')
    entry=dict(fold=int(fold),models_pickle=artifact(path),completion=artifact(rp),model_ids={k:m['model_id'] for k,m in models.items()},
               training_patients=models['CT']['training_patient_ids'],dictionary_id=models['CT']['dictionary_id'])
    with (WORK/'locks/model_registry.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX);target=WORK/'models/MODEL_REGISTRY.json';old=read(target) if target.exists() else dict(folds=[])
        entries={int(e['fold']):e for e in old['folds']}
        if fold in entries and entries[fold]!=clean(entry):raise ValueError('Formal model registry conflict')
        entries[int(fold)]=entry
        atomic_json(target,dict(at=now(),analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),folds=[entries[k] for k in sorted(entries)],all_five_folds=len(entries)==5))
    return entry


def fold_worker(number):
    if number not in range(5):raise ValueError('Registered outer fold 0..4 required')
    cpus=sorted(os.sched_getaffinity(0));chosen=cpus[number*5:(number+1)*5]
    if len(chosen)!=5:raise ValueError('Five CPU affinity slots per fold required')
    os.sched_setaffinity(0,set(chosen));os.nice(5)
    lease=(WORK/'locks'/f'formal_fold_{number}.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from .feature_provider import FeatureProvider
    from .complete_model import CompleteModelRunner
    from .fold_design import prepare_fold
    from .patient_experiments import execute_patient
    from .state_archive import archive_patient
    status_path=WORK/'audit'/f'FORMAL_FOLD_{number}.json';provider=None
    def state(stage,**kw):atomic_json(status_path,dict(at=now(),pid=os.getpid(),fold=number,CPU_affinity=chosen,measurement_workers=4,stage=stage,**kw))
    try:
        provider=FeatureProvider(workers=4);fold=provider.lock['scope_blueprint']['outer'][number]
        state('C3_training',completed_patients=0);runner=CompleteModelRunner(provider);models=runner.fit_outer(fold['train'],fold['fit_seed'],number)
        entry=register_model(number,runner,models);state('C4_response_free_design',models=entry)
        design=prepare_fold(provider,models,fold);coverage=read(design/'COVERAGE.json')
        atomic_json(WORK/'audit/fold_coverage'/f'fold_{number}.json',dict(coverage,design_receipt=artifact(design/'COMPLETE.json')))
        completed=[];failures=[]
        for index in fold['test']:
            pid=provider.patient_ids[index];state('C4_patient_perturbations',current_patient=pid,completed_patients=len(completed),failed_patients=len(failures),test_n=len(fold['test']),coverage=coverage,model_ids=entry['model_ids'])
            try:
                room();result=execute_patient(provider,models,fold,design,index)
                if result['passed']:
                    archive_patient(provider,models,fold,index,WORK/'results/patients'/('fold_'+str(number))/pid)
                    completed.append(pid)
                else:failures.append(dict(patient_id=pid,failure_count=result['failure_count']))
            except (ResourceCheckpoint,MemoryError):raise
            except Exception as ex:
                failure=dict(patient_id=pid,error=repr(ex),traceback=traceback.format_exc(),at=now());failures.append(failure)
                atomic_json(WORK/'audit/formal_patient_failures'/pid/(object_sha(failure)+'.json'),failure)
        result=dict(passed=not failures,at=now(),fold=number,completed_patients=completed,failed_patients=failures,expected_patients=len(fold['test']),
            model=entry,design_receipt=artifact(design/'COMPLETE.json'),coverage=coverage,analysis_lock=artifact(provider.lock_path))
        atomic_json(WORK/'audit/fold_completion'/f'fold_{number}.json',result);state('fold_complete' if not failures else 'fold_incomplete',**{k:v for k,v in result.items() if k not in ('at','fold')})
        return result
    except Exception as ex:
        state('resource_checkpoint' if isinstance(ex,(ResourceCheckpoint,MemoryError)) else 'technical_failure',error=repr(ex),traceback=traceback.format_exc());raise
    finally:
        if provider is not None:provider.close()


def run():
    lease=(WORK/'locks/formal_pipeline.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completed=Path(CONFIG['output_root'])/'DELIVERY_COMPLETE.json'
    if completed.exists():
        r=read(completed)
        if not reusable(completed,r['input']):raise ValueError('Completed delivery checksum changed')
        return r
    from .analysis_seal import readiness,seal
    while True:
        lp=WORK/'locks/ANALYSIS_LOCK.json';lock=read(lp)
        if lock.get('frozen') and lock.get('complete_analysis_lock'):break
        check=readiness();progress('C2_encoding_and_local_final_seal',pending=check['pending'],feature_progress=check['feature_progress'],geometry_missing=len(check['geometry_missing']))
        if check['ready']:
            lock=seal()
            if lock:break
        time.sleep(30)
    children={};logs={};failures={};last_resource={}
    while True:
        done=[]
        for f in range(5):
            p=WORK/'audit/fold_completion'/f'fold_{f}.json'
            if p.exists() and read(p).get('passed'):done.append(f)
        if len(done)==5:break
        for f,process in list(children.items()):
            rc=process.poll()
            if rc is None:continue
            logs.pop(f).close();children.pop(f)
            status=read(WORK/'audit'/f'FORMAL_FOLD_{f}.json');failure=rc!=0 or status.get('stage')=='fold_incomplete'
            if failure:
                # Preserve all successful states, expose a specific failed unit.
                # Routine transient capacity waits retry without changing any fit.
                if status.get('stage')=='resource_checkpoint':last_resource[f]=time.monotonic()
                else:failures[f]=status
        for f in range(5):
            if f in done or f in children or f in failures or time.monotonic()-last_resource.get(f,-1000)<30:continue
            if psutil.virtual_memory().available<64*1024**3 or shutil.disk_usage(WORK).free<100*1024**3:break
            output=(WORK/'logs'/f'formal_fold_{f}.log').open('a');logs[f]=output
            children[f]=subprocess.Popen([str(WORK/'env/numeric/bin/python'),str(WORK/'code/run_cross_cancer.py'),'formal-fold','--fold',str(f)],cwd=WORK,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        progress('C3_C4_formal_folds',completed_folds=done,active_folds={f:p.pid for f,p in children.items()},isolated_failures=failures,
                 resource_reserves=dict(free_disk_bytes=shutil.disk_usage(WORK).free,available_ram_bytes=psutil.virtual_memory().available))
        if failures and not children:
            # A diagnosable exception is not scientific completion; keep encoder
            # workers resident and permit independent units to finish first.
            progress('technical_followup_required',completed_folds=done,isolated_failures=failures)
            return dict(passed=False,failures=failures)
        time.sleep(15)
    from .experiment_statistics import run as summarize
    from .independent_acceptance import run as accept
    progress('C5_patient_statistics');summarize()
    progress('C6_independent_acceptance');acceptance=accept()
    from .final_delivery import deliver
    progress('final_delivery',independent_acceptance_passed=acceptance['passed']);delivered=deliver()
    if acceptance['passed'] and delivered['passed']:
        from .session_close import close_after_acceptance
        close_after_acceptance()
        atomic_json(WORK/'audit/FORMAL_PIPELINE.json',dict(at=now(),pid=os.getpid(),stage='complete',full_experiment_complete=True,delivery=delivered,requires_PAAD_release=False))
    return delivered
