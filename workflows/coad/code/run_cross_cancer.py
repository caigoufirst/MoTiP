#!/usr/bin/env python3
"""Local COAD entrypoint. Shared PAAD release is not an execution prerequisite."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from local_method.runtime import WORK, BUNDLE, CONFIG, read, atomic_json, now, single_threads
single_threads()
if __name__=='__mp_main__':
    from local_method.support_guard import install
    install()


def status():
    def result(name):
        p=WORK/name
        return read(p) if p.exists() else None
    integrity=result('audit/wsi_integrity.json');prep=result('PREPARATION_ACCEPTANCE.json');numeric=result('audit/NUMERIC_VALIDATION.json')
    plan=read(WORK/'locks/pilot_plan.json')
    progress=[]
    for r in plan['patients']:
        a=result('datasets/acquisition/'+r['file_id']+'/COMPLETE.json')
        enc=result('datasets/features/'+r['file_id']+'/COMPLETE.json')
        chunks=list((WORK/'datasets/acquisition'/r['file_id']/'chunks').glob('*.json'))
        progress.append(dict(patient_id=r['patient_id'],pixel_QC_complete=bool(a and a['passed']),
            QC_chunks_completed=len(chunks),valid_patches=a['valid_positions'] if a else None,
            encoder_complete=bool(enc and enc['passed'])))
    stages=dict(C0_intake='passed' if prep and prep['passed'] else 'in_progress',
        C1_local_adapter_and_analysis_lock='in_progress',C2_features='engineering_pilot',C3_training='not_started',
        C4_perturbations='not_started',C5_statistics='not_started',C6_independent_acceptance='not_started')
    lock=result('locks/ANALYSIS_LOCK.json')
    if lock and lock.get('frozen') is True:stages['C1_local_adapter_and_analysis_lock']='locked'
    four=result('audit/FOUR_GPU_RUN.json')
    feature_gate=result('locks/FEATURE_EXTRACTION_GATE.json')
    amendment=result('locks/FOUR_GPU_AUTHORIZATION.json')
    two=result('audit/TWO_GPU_RUN.json')
    two_amendment=result('locks/TWO_GPU_AUTHORIZATION.json')
    if lock and lock.get('design_frozen') and not lock.get('frozen'):stages['C1_local_adapter_and_analysis_lock']='design_frozen_scope_seal_pending'
    if feature_gate and feature_gate.get('passed'):stages['C2_features']='full_candidate_slide_processing'
    feature_summary=result('audit/FEATURE_INTEGRITY_SUMMARY.json') or {}
    if feature_summary.get('scan_complete') and feature_summary.get('remaining_encoding_or_verification_slides')==0 and not feature_summary.get('invalid_slides') and not feature_summary.get('audit_errors'):
        stages['C2_features']='all_candidate_features_verified'
    pipeline=result('audit/FORMAL_PIPELINE.json')
    fold_states=[result(f'audit/FORMAL_FOLD_{f}.json') for f in range(5)]
    if any(s and s.get('stage')=='C3_training' for s in fold_states):stages['C3_training']='in_progress'
    if any(s and s.get('stage','').startswith('C4') for s in fold_states):stages['C4_perturbations']='in_progress'
    registry=result('models/MODEL_REGISTRY.json')
    if registry and registry.get('folds'):
        stages['C3_training']='completed' if len(registry['folds'])==5 else 'in_progress'
    complete_patients=list((WORK/'results/patients').glob('fold_*/TCGA-*/PATIENT_COMPLETE.json'))
    if complete_patients:
        expected=len((lock or {}).get('cohort',{}).get('included_patient_ids',[]))
        stages['C4_perturbations']='completed' if expected and len(complete_patients)==expected else 'in_progress'
    stats=result('results/statistics/COMPLETE.json')
    if stats and stats.get('passed'):stages['C5_statistics']='completed'
    acceptance=Path(CONFIG['output_root'])/'FINAL_ACCEPTANCE.json'
    if acceptance.exists() and read(acceptance).get('passed'):stages['C6_independent_acceptance']='passed'
    v=dict(updated_at_utc=now(),cohort='COAD',shared_release_required=False,
        original_plan_unchanged=True,user_amendment='locks/USER_EXECUTION_AMENDMENT.json',
        full_WSI_integrity_passed=bool(integrity and integrity['passed']),
        preparation_acceptance_passed=bool(prep and prep['passed']),
        synthetic_core_checks_passed=bool(numeric and numeric['passed']),
        stages=stages,pilot=progress,scientific_success_claimed=False,
        resources=dict(max_gpu=2 if two_amendment else (4 if amendment else 2),max_cpu=32,pilot_gpu=4 if amendment else 1,pilot_cpu=16 if amendment else 4,blas_threads=1),
        resource_amendment='locks/TWO_GPU_AUTHORIZATION.json' if two_amendment else 'locks/FOUR_GPU_AUTHORIZATION.json' if amendment else None,
        four_GPU_execution=four,feature_extraction_gate=feature_gate,
        current_GPU_execution=two or four,feature_integrity=result('audit/FEATURE_INTEGRITY_SUMMARY.json'),formal_pipeline=pipeline,formal_fold_states=fold_states,
        selection_rule=dict(motif_max_patches_per_original_parent=1,global_complete_plateau=True,global_parent_cap=None))
    atomic_json(WORK/'EXECUTION_STATUS.json',v)
    print(json.dumps(v,ensure_ascii=False,indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['status','verify-preparation','validate-numerics','record-protocol','audit-environment',
        'validate-recovery','pilot-qc','pilot-support','pilot-encode','pilot-local','verify-pilot','continue-formal','formal-fold','final-acceptance','final-delivery'])
    ap.add_argument('--patient')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--gpu-uuid')
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--fold',type=int)
    args=ap.parse_args()
    if args.stage=='status':return status()
    if args.stage in ('continue-formal','formal-fold','final-acceptance'):
        from local_method.support_guard import install
        install()
    if args.stage=='continue-formal':
        from local_method.formal_pipeline import run
        return run()
    if args.stage=='formal-fold':
        from local_method.formal_pipeline import fold_worker
        if args.fold is None:ap.error('--fold is required for formal-fold')
        return fold_worker(args.fold)
    if args.stage=='final-acceptance':
        from local_method.independent_acceptance import run
        return run()
    if args.stage=='final-delivery':
        from local_method.final_delivery import deliver
        return deliver()
    scripts={'verify-preparation':'accept_preparation.py','validate-numerics':'validate_numerics.py',
        'record-protocol':'record_protocol.py','audit-environment':'audit_environment.py'}
    if args.stage in scripts:
        script=scripts[args.stage]
        subprocess.run([sys.executable,str(WORK/'code'/script)],check=True);return status()
    validation=read(WORK/'audit/NUMERIC_VALIDATION.json')
    if not validation['passed']:raise RuntimeError('Numerical core validation failed')
    if args.stage=='validate-recovery':
        subprocess.run([sys.executable,str(WORK/'code/validate_acquisition_recovery.py')],check=True);return status()
    plan=read(WORK/'locks/pilot_plan.json');rows=plan['patients']
    if not 1<=len(rows)<=3:raise ValueError('Pilot patient ceiling')
    if args.patient:rows=[r for r in rows if r['patient_id']==args.patient]
    if not rows:raise ValueError('Patient not in locked engineering pilot')
    if args.stage=='pilot-qc':
        from local_method.acquisition import acquire
        if not 1<=args.workers<=4:raise ValueError('Engineering pilot CPU ceiling is four')
        for row in rows:acquire(row,args.workers)
    elif args.stage=='pilot-encode':
        if len(rows)>1:
            for row in rows:
                argv=[sys.executable,__file__,'pilot-encode','--patient',row['patient_id'],'--batch',str(args.batch)]
                if args.gpu_uuid:argv+=['--gpu-uuid',args.gpu_uuid]
                subprocess.run(argv,check=True)
        else:
            from local_method.encoder import encode,GPUResourceBusy
            try:encode(rows[0],args.gpu_uuid,args.batch)
            except GPUResourceBusy as ex:
                print(json.dumps(dict(event='GPU_resource_wait',reason=str(ex)),ensure_ascii=False),flush=True)
                raise SystemExit(75)
    elif args.stage=='pilot-local':
        from local_method.dictionary import fit_local
        for row in rows:fit_local(row)
    elif args.stage=='pilot-support':
        from local_method.graph_build import prepare
        for row in rows:prepare(row)
    elif args.stage=='verify-pilot':
        from local_method.pilot_acceptance import verify
        result=verify(rows)
        if not result['passed']:
            status();raise SystemExit(2)
    status()


if __name__=='__main__':main()
