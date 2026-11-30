"""Resource-gated intake completion and frozen-encoder cohort production."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout,redirect_stderr
import hashlib,multiprocessing,os,time,traceback
import numpy as np
import pandas as pd
from common import read,write,rows,tsv,sha,room,log,now,receipt_valid
from frontend import qc,encode

def admission(c):
    root=Path(c['work_root']);pilot=read(root/'audit/PILOT_FRONTEND.json');graphs=read(root/'audit/PILOT_GRAPH.json')
    assert pilot['passed'] and graphs['passed'] and len(pilot['cases'])<=3
    n=read(root/'audit/C0_METADATA_SUMMARY.json')['provisional_survival_candidates'];resources=room(c)
    feature_estimate=max(r['all_feature_files_bytes'] for r in graphs['cases'])*n*1.2
    support_qc_estimate=max(sum((Path(r['feature_root'])/f).stat().st_size for f in ['support.h5','all_nominal_QC.parquet','feature_mapping.parquet']) for r in pilot['cases'])*n*1.5
    reserve=c['protocol']['resources']['minimum_free_disk_gib']*2**30
    assert resources['free_disk']['output_root']-support_qc_estimate>reserve,'CHECKPOINT: full pixel QC storage estimate exceeds reserve'
    peak=max(r['peak_rss_bytes'] for r in graphs['cases']);maxcpu=min(c['protocol']['resources']['max_cpu_workers'],32)
    graph_workers=max(1,min(maxcpu,int((resources['available_ram']-32*2**30)//(peak*2))))
    result=dict(at=now(),passed=True,full_pixel_QC_admitted=True,formal_training_admitted=False,feature_estimate=feature_estimate,
        pixel_QC_estimate=support_qc_estimate,measurement_bytes_per_state=max(r['baseline_or_edit_measurement_bytes'] for r in graphs['cases']),
        graph_peak_RSS_bytes=peak,max_graph_workers=graph_workers,max_GPU_workers=c['protocol']['resources']['max_gpu_workers'],
        actual_cohort_storage_reestimate_required_after_QC=True,resources=resources)
    write(root/'audit/RESOURCE_ADMISSION.json',result);return result

def qc_patient(args):
    c,patient,slides=args;root=Path(c['work_root']);pid=patient['patient_id'];out=root/'audit/pixel_QC'/f'{pid}.json'
    with (root/'logs'/f'QC_{pid}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        tried=[]
        for slide in slides:
            dest=Path(c['output_root'])/'features'/pid/slide['slide_id']
            try:
                result=qc(c,slide,dest,workers=4);tried.append(dict(slide_id=slide['slide_id'],pixel_QC_eligible=result['pixel_QC_eligible'],QC_sha256=sha(dest/'QC_COMPLETE.json'),valid=result['valid']))
            except Exception as e:
                write(out,dict(patient_id=pid,status='technical_failure',attempts=tried,failed_slide=slide['slide_id'],error=repr(e),traceback=traceback.format_exc()));raise
            if result['pixel_QC_eligible']:
                record=dict(patient_id=pid,status='included',slide_id=slide['slide_id'],feature_root=str(dest),attempts=tried,source_sha256=read(dest/'SOURCE.json')['sha256'])
                write(out,record);return record
        record=dict(patient_id=pid,status='no_slide_passed_pixel_QC',attempts=tried);write(out,record);return record

def complete_qc(c):
    from runtime import enter_cpu
    enter_cpu(32);admission(c);root=Path(c['work_root']);intake=rows(root/'audit/PATIENT_INTAKE_PROVISIONAL.tsv')
    slides={r['slide_id']:r for r in read(root/'audit/SLIDE_INTAKE.json')['slides']}
    patients=[p for p in intake if p['candidate_before_pixel_QC']=='True'];results=[];failures=[]
    args=[(c,p,[slides[s] for s in p['ordered_slide_ids'].split('|')]) for p in patients]
    with ProcessPoolExecutor(max_workers=min(6,c['protocol']['resources']['max_cpu_workers']//4),mp_context=multiprocessing.get_context('spawn')) as pool:
        fs={pool.submit(qc_patient,a):a[1]['patient_id'] for a in args}
        for f in as_completed(fs):
            try:results.append(f.result())
            except Exception as e:failures.append(dict(patient_id=fs[f],error=repr(e)))
            write(root/'audit/COHORT_QC_PROGRESS.json',dict(at=now(),completed=len(results),total=len(patients),failures=failures));log('COHORT_QC',completed=len(results),total=len(patients),failures=len(failures))
    if failures:raise RuntimeError('pixel_QC_has_technical_failures;preserved_for_resume')
    byid={r['patient_id']:r for r in results};final=[];allpatients=[]
    for p in intake:
        r=byid.get(p['patient_id']);out=dict(p)
        if r:
            out.update(pixel_QC=r['status'],selected_slide_id=r.get('slide_id',''),feature_root=r.get('feature_root',''))
            if r['status']=='included':final.append(out)
            else:out['exclusion_reasons']='|'.join(filter(None,[p['exclusion_reasons'],r['status']]))
        allpatients.append(out)
    tsv(root/'audit/PATIENTS_FINAL.tsv',sorted(final,key=lambda r:r['patient_id']));tsv(root/'audit/PATIENTS_ALL_WITH_EXCLUSIONS.tsv',allpatients)
    write(root/'audit/COHORT_QC.json',dict(at=now(),passed=True,included=sorted([r for r in results if r['status']=='included'],key=lambda r:r['patient_id']),
        excluded=[r for r in results if r['status']!='included'],clinical_or_metadata_excluded=[p for p in intake if p['candidate_before_pixel_QC']!='True'],
        selection_rule='first_passing_slide_in_prelocked_SHA256_order',outcomes_used_for_image_selection=False))

def encode_worker(c,records,uuid,ordinal):
    from algorithms import encoder_primitives as e
    from runtime import available_gpus
    root=Path(c['work_root']);path=root/'logs'/f'encode_worker_{ordinal}.log'
    with path.open('a') as f,redirect_stdout(f),redirect_stderr(f):
        # Parent has already excluded active devices; recheck immediately before allocation.
        observed=next(g for g in available_gpus() if g['uuid']==uuid)
        if not observed['free']:raise RuntimeError('CHECKPOINT: selected GPU no longer idle')
        os.environ['CUDA_VISIBLE_DEVICES']=uuid;os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
        device=torch.device('cuda:0');torch.cuda.set_device(device);probe=torch.empty(1,device=device);torch.cuda.synchronize();del probe
        observed=next(g for g in available_gpus() if g['uuid']==uuid)
        if observed['pids'] is None or set(observed['pids'])!={os.getpid()}:raise RuntimeError('CHECKPOINT: GPU acquired by another task')
        checkpoint=Path(c['encoder_checkpoint']);assert sha(checkpoint)==c['protocol']['pretrained_encoder']['sha256'];model=e.build_uni2(checkpoint,device)
        slides={s['slide_id']:s for s in read(root/'audit/SLIDE_INTAKE.json')['slides']};done=[]
        for r in records:
            result=encode(c,slides[r['slide_id']],Path(r['feature_root']),model,device,uuid,workers=4);assert result['passed'];done.append(r['patient_id'])
            write(root/'audit'/f'ENCODER_WORKER_{ordinal}.json',dict(at=now(),uuid=uuid,completed=done,total=len(records)))
        return done

def complete_encoding(c):
    from runtime import enter_cpu,available_gpus
    from release import verify_release
    enter_cpu(32);verify_release(c);root=Path(c['work_root']);cohort=read(root/'audit/COHORT_QC.json');assert cohort['passed']
    records=cohort['included'];pending=[]
    for r in records:
        folder=Path(r['feature_root']);p=folder/'ENCODING_COMPLETE.json'
        if not p.exists() or not receipt_valid(p,read(p)['inputs']):pending.append(r)
    observed=available_gpus();gpus=[g['uuid'] for g in observed if g['free']][:c['protocol']['resources']['max_gpu_workers']]
    if pending and not gpus:raise RuntimeError('CHECKPOINT: no idle GPU for cohort encoding')
    write(root/'audit/COHORT_GPU_ADMISSION.json',dict(at=now(),observed=observed,selected=gpus,pending=len(pending),CPU_decode_workers_per_GPU=4))
    if pending:
        # Largest images first, balanced by valid-core count, fixed before encoding.
        buckets=[[] for _ in gpus];load=np.zeros(len(gpus),np.int64)
        weighted=[(read(Path(r['feature_root'])/'QC_COMPLETE.json')['valid'],r) for r in pending]
        for n,r in sorted(weighted,key=lambda x:(-x[0],x[1]['patient_id'])):
            j=int(load.argmin());buckets[j].append(r);load[j]+=n
        with ProcessPoolExecutor(max_workers=len(gpus),mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(encode_worker,c,bucket,uuid,j) for j,(bucket,uuid) in enumerate(zip(buckets,gpus)) if bucket]
            for future in as_completed(futures):log('ENCODER_WORKER_COMPLETE',patients=len(future.result()))
    for r in records:
        p=Path(r['feature_root'])/'ENCODING_COMPLETE.json';assert receipt_valid(p,read(p)['inputs']);r['encoding_receipt_sha256']=sha(p)
    write(root/'audit/COHORT_FEATURES.json',dict(at=now(),passed=True,included=records,frozen_encoder=True,formal_fitting_started=False))
