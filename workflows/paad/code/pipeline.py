"""Restartable shared orchestration; scientific artifacts are release-scoped."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout,redirect_stderr
import hashlib,json,multiprocessing,time,traceback
import numpy as np
import pandas as pd
from common import read,write,sha,room,receipt_valid,log,now,tsv

def local_worker(args):
    c,record=args;pid=record['patient_id'];root=Path(c['work_root'])
    with (root/'logs'/f'local_{pid}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from dictionary import local
        result=local(c,record['feature_root']);assert result['passed'];return dict(patient_id=pid,receipt_sha256=sha(Path(record['feature_root'])/'local_K50/COMPLETE.json'))

def complete_local(c):
    from runtime import enter_cpu
    from release import verify_release
    enter_cpu(32);verify_release(c);root=Path(c['work_root']);records=read(root/'audit/COHORT_FEATURES.json')['included']
    workers=min(16,c['protocol']['resources']['max_cpu_workers']);results=parallel(c,'local_K50',[(c,r) for r in records],local_worker,workers)
    write(root/'audit/COHORT_LOCAL.json',dict(at=now(),passed=True,patients=results,single_slide_label_free=True))

def analysis_lock(c):
    from release import verify_release
    from splits import registry
    release=verify_release(c);root=Path(c['work_root']);assert read(root/'audit/COHORT_LOCAL.json')['passed'] and read(root/'audit/GEOMETRY_COMPLETE.json')['passed']
    cohort=read(root/'audit/COHORT_FEATURES.json');table=pd.read_csv(root/'audit/PATIENTS_FINAL.tsv',sep='\t');ids=sorted(table.patient_id)
    assert ids==sorted(r['patient_id'] for r in cohort['included'])
    clinical_checks={r['patient_id']:r for r in read(root/'audit/CLINICAL_SOURCE_CHECKS.json')}
    assert all(clinical_checks[p].get('event_agrees') and clinical_checks[p].get('time_agrees') for p in ids),'Unresolved included-patient clinical source verification'
    split=registry(table.patient_id.tolist(),table.event.tolist(),c['protocol']['validation']['split_seed'])
    # Actual feature/layout storage is now known. Estimate remaining nested and
    # perturbation measurements from all three engineering cases, with buffer.
    pilot=read(root/'audit/PILOT_GRAPH.json')['cases'];rate=max(r['baseline_or_edit_measurement_bytes']/r['patches'] for r in pilot)
    sizes={r['patient_id']:read(Path(r['feature_root'])/'QC_COMPLETE.json')['valid'] for r in cohort['included']}
    nested_bytes=rate*sum(sizes[p] for s in split['training_scopes'].values() for p in s['measurement_patient_ids'])*1.5
    perturb_bytes=rate*sum(sizes.values())*77*2*1.5
    resources=room(c);reserve=c['protocol']['resources']['minimum_free_disk_gib']*2**30
    if resources['free_disk']['output_root']<reserve+nested_bytes+perturb_bytes:
        raise RuntimeError('CHECKPOINT: remaining large-asset storage estimate exceeds reserved disk capacity')
    if resources['free_disk']['work_root']<reserve+16*2**30:
        raise RuntimeError('CHECKPOINT: fitted-model and report storage estimate exceeds work-root reserve')
    admission=read(root/'audit/RESOURCE_ADMISSION.json');max_pilot=max(r['patches'] for r in pilot);peak=max(r['peak_rss_bytes'] for r in pilot)
    per_worker=peak*max(1,max(sizes.values())/max_pilot)*2
    admission.update(at=now(),formal_storage_admitted=True,remaining_nested_measurements_estimated_bytes=nested_bytes,
        remaining_physical_measurements_and_ledger_estimated_bytes=perturb_bytes,actual_max_patient_cores=max(sizes.values()),
        max_graph_workers=max(1,min(32,int((resources['available_ram']-32*2**30)//per_worker))),resources=resources)
    write(root/'audit/RESOURCE_ADMISSION.json',admission)
    identities={}
    for r in cohort['included']:
        folder=Path(r['feature_root']);identities[r['patient_id']]={name:sha(folder/name) for name in ['SOURCE.json','QC_COMPLETE.json','ENCODING_COMPLETE.json','local_K50/COMPLETE.json']}
    locked=dict(cohort=c['cohort'],included_patient_ids=ids,source_patient_identities=identities,
        clinical_semantics=read(root/'audit/CLINICAL_SEMANTICS.json'),patient_table_sha256=sha(root/'audit/PATIENTS_FINAL.tsv'),
        clinical_source_files=read(root/'audit/C0_SOURCE_IDENTITIES.json')['files'],protocol_sha256=sha(c['shared_protocol']),
        scientific_config_sha256=sha(root/'config/SCIENCE_CONFIG.json'),shared_implementation_release_sha256=release['release_sha256'],
        shared_implementation_code_sha256=release['code_identity'],actual_environment_sha256=sha(root/'environment/ACTUAL_ENVIRONMENT.json'),
        formal_training_authorized=True,authorization='2026-11-01 explicit user: source-screened primary cohort, target selection and coverage first, model tuning second; prior182 preserved; engineering gates passed',
        main_model='CT_WEAK_LOCAL_ON_plus_training_selected_AP_registered_triangle_families',T_model='M0_REG_ON_T_sensitivity',
        candidate_rule='V2_training_operable_primary_reserved_top20_gross_then_coverage; four_secondary_original_shortlist',
        cohort_decisions_sha256=sha(root/'audit/COHORT_DECISIONS.tsv'),
        endpoint_and_statistical_config=c['protocol']['endpoints']|{'inference':c['protocol']['inference']},**split)
    path=root/'locks/ANALYSIS_LOCK.json'
    if path.exists():
        old=read(path);old.pop('at',None)
        from common import clean
        assert old==clean(locked),'Analysis lock differs; do not overwrite prior formal design'
    else:write(path,dict(at=now(),**locked))
    allocations=[]
    for fold in split['outer_folds']:
        for role,key in [('training','training_ids'),('test','test_ids')]:
            allocations += [dict(patient_id=p,fold=fold['fold'],role=role,scope_id=fold['scope_id']) for p in fold[key]]
    tsv(root/'locks/OUTER_PATIENT_FOLDS.tsv',allocations)
    log('ANALYSIS_LOCKED',patients=len(ids),scopes=split['dictionary_scopes'],measurement_tasks=split['measurement_tasks'])
    return read(path)

def parallel(c,name,tasks,function,workers):
    root=Path(c['work_root']);results=[];failures=[];room(c)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(function,a):i for i,a in enumerate(tasks)}
        for future in as_completed(futures):
            try:results.append(future.result())
            except Exception as e:failures.append(dict(task_index=futures[future],error=repr(e),traceback=''.join(traceback.format_exception(e))))
            write(root/'audit'/(name+'_PROGRESS.json'),dict(at=now(),completed=len(results),total=len(tasks),failures=failures))
            log(name+'_PROGRESS',complete=len(results),total=len(tasks),failures=len(failures))
    if failures:raise RuntimeError(f'{name} has preserved failed tasks; inspect audit/{name}_PROGRESS.json before resuming')
    return results

def dictionary_worker(args):
    c,key=args;root=Path(c['work_root'])
    with (root/'logs'/f'dictionary_{key}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from scopes import Provider
        p=Provider(c);scope=p.lock['training_scopes'][key];folder=p.dictionary(scope['training_ids'])
        return dict(scope_id=key,receipt_sha256=sha(folder/'COMPLETE.json'))

def geometry_worker(args):
    c,record=args;root=Path(c['work_root']);pid=record['patient_id']
    with (root/'logs'/f'geometry_{pid}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from graphs import open_support
        source=open_support(c,record['feature_root']);source.primitives();source.handle.close()
        return dict(patient_id=pid,geometry_receipt_sha256=sha(Path(record['feature_root'])/'geometry/GEOMETRY_COMPLETE.json'),
            support_layout_receipt_sha256=sha(Path(record['feature_root'])/'support_layout/COMPLETE.json'))

def geometry(c):
    from runtime import enter_cpu
    from release import verify_release
    enter_cpu(32);verify_release(c);root=Path(c['work_root']);cohort=read(root/'audit/COHORT_QC.json');assert cohort['passed']
    results=parallel(c,'geometry',[(c,r) for r in cohort['included']],geometry_worker,min(12,c['protocol']['resources']['max_cpu_workers']))
    write(root/'audit/GEOMETRY_COMPLETE.json',dict(at=now(),passed=True,patients=results,label_free=True))

def dictionaries(c):
    from runtime import enter_cpu
    enter_cpu(32);root=Path(c['work_root']);lock=read(root/'locks/ANALYSIS_LOCK.json');workers=min(16,c['protocol']['resources']['max_cpu_workers'])
    results=parallel(c,'dictionaries',[(c,key) for key in lock['training_scopes']],dictionary_worker,workers)
    write(root/'audit/DICTIONARIES_COMPLETE.json',dict(at=now(),passed=True,scopes=results))

def measurement_worker(args):
    c,patient=args;root=Path(c['work_root'])
    with (root/'logs'/f'measurement_{patient}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from scopes import Provider
        p=Provider(c);done=[]
        for key,scope in sorted(p.lock['training_scopes'].items()):
            if patient not in scope['measurement_patient_ids']:continue
            p.measurement(scope['training_ids'],patient);done.append(key)
            write(root/'audit/measurements'/f'{patient}.json',dict(at=now(),patient_id=patient,completed_scopes=done))
        return dict(patient_id=patient,scopes=done)

def measurements(c):
    from runtime import enter_cpu
    enter_cpu(32);root=Path(c['work_root']);assert read(root/'audit/DICTIONARIES_COMPLETE.json')['passed'];lock=read(root/'locks/ANALYSIS_LOCK.json')
    workers=min(read(root/'audit/RESOURCE_ADMISSION.json')['max_graph_workers'],c['protocol']['resources']['max_cpu_workers'])
    results=parallel(c,'measurements',[(c,p) for p in lock['included_patient_ids']],measurement_worker,workers)
    write(root/'audit/MEASUREMENTS_COMPLETE.json',dict(at=now(),passed=True,patients=results,measurement_tasks=sum(len(r['scopes']) for r in results)))

def train_worker(args):
    c,fold=args;root=Path(c['work_root'])
    with (root/'logs'/f'train_fold_{fold["fold"]}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from scopes import Provider
        from training import final,predict
        from perturbations import calibration
        from independent import forward
        p=Provider(c);train=fold['training_ids'];test=fold['test_ids'];records=[];models=[];measurements=p.measurements(train,test)
        for kind in ['CT','T']:
            model=final(p,train,kind);out=predict(p,model,test,measurements)
            for i,patient in enumerate(test):
                oracle=forward(model,measurements[i],p.table([patient]).iloc[0].to_dict())
                assert np.isclose(oracle['eta'],out['eta'][i],atol=1e-10,rtol=1e-10)
                assert np.isclose(oracle['risk730'],out['risk730'][i],atol=1e-10,rtol=1e-10,equal_nan=True)
                records.append(dict(patient_id=patient,fold=fold['fold'],model=kind,eta=float(out['eta'][i]),risk730=float(out['risk730'][i]),risk730_reason=out['risk730_reason']))
            folder=root/'models'/p.code_identity[:16]/fold['scope_id'];path=folder/f'FINAL_{kind}.pkl.gz'
            models.append(dict(fold=fold['fold'],model=kind,path=str(path),sha256=sha(path),scope_id=fold['scope_id'],training_ids=train,test_ids=test,
                backbone_configuration=model['backbone']['configuration'],AP_lambda=model['lambda_value'],AP_selection=model['AP_selection'],
                candidates=model['discovery'],dimensions=len(model['coef']),baseline_unique_times=model['baseline'].unique_times_,baseline_log_cumulative_hazard=model['baseline'].log_cumulative_hazard_))
        cal=calibration(p,fold);write(root/'results'/f'fold_{fold["fold"]}_MODELS.json',dict(models=models,calibration=cal))
        tsv(root/'results'/f'fold_{fold["fold"]}_OOF.tsv',records);return dict(fold=fold['fold'],models=models,predictions=records)

def train(c):
    from runtime import enter_cpu
    enter_cpu(32);root=Path(c['work_root']);assert read(root/'audit/MEASUREMENTS_COMPLETE.json')['passed'];lock=read(root/'locks/ANALYSIS_LOCK.json')
    results=parallel(c,'training',[(c,f) for f in lock['outer_folds']],train_worker,min(5,c['protocol']['resources']['max_cpu_workers']))
    write(root/'locks/MODEL_LOCK.json',dict(at=now(),passed=True,models=[m for r in results for m in r['models']],analysis_lock_sha256=sha(root/'locks/ANALYSIS_LOCK.json')))
    tsv(root/'results/OOF_PREDICTIONS.tsv',[r for f in results for r in f['predictions']]);write(root/'audit/TRAINING_COMPLETE.json',dict(at=now(),passed=True,folds=5,models=10))

def perturb_worker(args):
    c,fold,patient=args;root=Path(c['work_root'])
    with (root/'logs'/f'perturb_{patient}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from scopes import Provider
        from perturbations import patient as run_patient
        return run_patient(Provider(c),fold,patient)

def perturb(c):
    from runtime import enter_cpu
    enter_cpu(32);root=Path(c['work_root']);assert read(root/'audit/TRAINING_COMPLETE.json')['passed'];lock=read(root/'locks/ANALYSIS_LOCK.json')
    workers=min(24,read(root/'audit/RESOURCE_ADMISSION.json')['max_graph_workers'],c['protocol']['resources']['max_cpu_workers'])
    tasks=[(c,fold,p) for fold in lock['outer_folds'] for p in fold['test_ids']]
    results=parallel(c,'perturbations',tasks,perturb_worker,workers)
    write(root/'audit/PERTURBATIONS_COMPLETE.json',dict(at=now(),passed=True,patients=results))
