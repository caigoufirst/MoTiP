"""Seal a locally validated protocol and final outcome-independent cohort."""
from .runtime import *
single_threads()
import fcntl
import numpy as np
from .cohort_scopes import intake_preview

GATES=['NUMERIC_VALIDATION','DICTIONARY_NUMERIC_VALIDATION','CONTACT_VALIDATION','PIXEL_SUPPORT_VALIDATION',
       'GRAPH_REBUILD_VALIDATION','FULL_MEASUREMENT_VALIDATION','REUSABLE_GEOMETRY_VALIDATION',
       'CANDIDATE_SELECTION_VALIDATION','BACKBONE_FIT_VALIDATION','MODEL_PROCEDURE_VALIDATION','MOTIF_FIT_VALIDATION',
       'SURVIVAL_METRICS_VALIDATION','COMPLETE_TRAINING_VALIDATION','COMPLETE_FORWARD_VALIDATION',
       'INDEPENDENT_FORWARD_VALIDATION','PATIENT_PIPELINE_VALIDATION','IDENTIFICATION_ANALYSIS_VALIDATION',
       'RELATION_OPERATOR_VALIDATION','INPUT_ACCOUNTING_VALIDATION','PATIENT_STATISTICS_VALIDATION',
       'PROVIDER_POOL_VALIDATION','COMPACT_INPUT_VALIDATION','FINAL_AGGREGATION_VALIDATION','STATE_ARCHIVE_VALIDATION','ORCHESTRATION_VALIDATION']


def engineering_gates():
    pending=[];accepted=[]
    for name in GATES:
        path=WORK/'audit'/(name+'.json')
        if not path.exists() or not read(path).get('passed'):pending.append(name);continue
        accepted.append(artifact(path))
    pins=[('COMPLETE_TRAINING_VALIDATION','code','complete_model.py'),('PATIENT_PIPELINE_VALIDATION','code','patient_experiments.py'),
          ('COMPACT_INPUT_VALIDATION','provider','feature_provider.py'),('COMPACT_INPUT_VALIDATION','compact_code','compact_cache.py'),
          ('REUSABLE_GEOMETRY_VALIDATION','code','reusable_geometry.py'),('STATE_ARCHIVE_VALIDATION','code','state_archive.py')]
    for name,key,source in pins:
        p=WORK/'audit'/(name+'.json')
        if p.exists() and read(p).get('passed') and read(p).get(key,{}).get('sha256')!=sha(Path(__file__).with_name(source)):pending.append(name+':current_code_not_validated')
    p=WORK/'audit/FINAL_AGGREGATION_VALIDATION.json'
    if p.exists() and read(p).get('passed'):
        for source,a in read(p)['code'].items():
            if a['sha256']!=sha(Path(__file__).with_name(source)):pending.append('FINAL_AGGREGATION_VALIDATION:'+source)
    return pending,accepted


def readiness():
    reasons=[];gates,accepted=engineering_gates();reasons+=gates
    p=WORK/'locks/EXECUTION_STORAGE_ADDENDUM_V1.json'
    if not p.exists() or not read(p).get('frozen'):reasons.append('execution_storage_addendum_not_frozen')
    summary=read(WORK/'audit/FEATURE_INTEGRITY_SUMMARY.json')
    if not summary['scan_complete'] or summary['remaining_encoding_or_verification_slides']:reasons.append('candidate_feature_encoding_or_verification_in_progress')
    if summary['invalid_slides'] or summary['audit_errors']:reasons.append('feature_integrity_failures')
    cohort,clinical=intake_preview();atomic_json(WORK/'audit/COHORT_PREVIEW.json',cohort)
    if cohort['pending_patients']:reasons.append('final_image_eligibility_pending')
    support=read(WORK/'audit/SUPPORT_INTEGRITY_SUMMARY.json')
    if support['pending_slides'] or support['invalid_or_audit_errors']:reasons.append('independent_support_verification_pending')
    geometry_missing=[]
    for row in cohort['selected_slides']:
        path=WORK/'datasets/patch_geometry_v2'/row['file_id']/'COMPLETE.json'
        if not path.exists():geometry_missing.append(row['file_id'])
    if geometry_missing:reasons.append('selected_patient_geometry_pending')
    return dict(ready=not reasons,pending=sorted(set(reasons)),cohort=cohort,engineering_gates=accepted,
                feature_progress=summary,geometry_missing=geometry_missing,at=now())


def seal():
    lp=WORK/'locks/ANALYSIS_LOCK.json'
    with (WORK/'locks/final_analysis_seal.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        old=read(lp)
        if old.get('frozen') and old.get('complete_analysis_lock'):return old
        state=readiness()
        if not state['ready']:return None
        from audit_feature_assets import inventory,validate_one
        rows=inventory();assets=[]
        for row in rows:
            room();check=validate_one(row)
            if check['status'] not in ('verified_features_and_local_dictionary','QC_ineligible_fewer_than_50_patches'):raise ValueError('Candidate input changed at final seal: '+row['file_id'])
            record=dict(patient_id=row['patient_id'],file_id=row['file_id'],status=check['status'])
            if check['status']=='verified_features_and_local_dictionary':
                record['receipts']=[artifact(WORK/'datasets'/sub/row['file_id']/'COMPLETE.json') for sub in ('features','local_dictionary','support')]
            assets.append(record)
        cohort=state['cohort'];cohort['final']=True;blue=cohort.pop('scope_blueprint');cohort['selected_slides']=sorted(cohort['selected_slides'],key=lambda r:r['patient_id'])
        for row in cohort['selected_slides']:
            path=WORK/'datasets/patch_geometry_v2'/row['file_id']/'COMPLETE.json';r=read(path)
            if not reusable(path,r['input']):raise ValueError('Selected geometry integrity failure')
        sources=[WORK/'audit'/name for name in ['patient_intake.tsv','patient_slide_map.tsv','gdc_annotations.tsv','CLINICAL_DEFINITION_EVIDENCE.json']]
        full_scopes=set()
        for fold in blue['outer']:
            full_scopes.add(object_sha([cohort['included_patient_ids'][i] for i in fold['train']]))
            for pid in fold['motif_inner_procedure_ids']:
                p=next(p for p in blue['procedures'] if p['procedure_id']==pid);full_scopes.add(p['training_scope_id'])
        files=sorted([p for p in (WORK/'code').rglob('*') if p.is_file() and p.suffix in ('.py','.cpp','.cc','.h','.so') and '__pycache__' not in p.parts])
        implementation=[artifact(p) for p in files]
        value=dict(old,version='COAD_V1_LOCAL_FINAL_SEAL',frozen=True,complete_analysis_lock=True,formal_fitting_allowed=True,pending=[],at=now(),
            cohort=cohort,scope_blueprint=blue,training_scopes=blue['training_scopes'],full_measurement_scope_ids=sorted(full_scopes),
            source_tables=[artifact(p) for p in sources],implementation_files=implementation,engineering_gates=state['engineering_gates'],
            candidate_feature_assets=assets,execution_storage_addendum=artifact(WORK/'locks/EXECUTION_STORAGE_ADDENDUM_V1.json'),
            storage_policy=dict(retire_regenerable_deep_graphs=True,compact_format='features.pkl.gz + patch_states.npz + COMPLETE.json',existing_assets_protected=True),
            numerical_environment=artifact(WORK/'audit/NUMERIC_ENVIRONMENT.json'),training_environment=artifact(WORK/'audit/TRAINING_ENVIRONMENT.json'),
            outer_performance_accessed=False,COAD_test_responses_accessed=False,requires_PAAD_release=False)
        archive=WORK/'locks/history'/('ANALYSIS_LOCK_before_final_'+sha(lp)+'.json')
        if not archive.exists():shutil.copyfile(lp,archive)
        atomic_json(lp,value)
        atomic_json(WORK/'audit/FINAL_SCOPE_SEAL.json',dict(passed=True,at=now(),analysis_lock=artifact(lp),patients=len(cohort['included_patient_ids']),
            distinct_dictionary_training_scopes=len(blue['training_scopes']),full_measurement_scopes=len(full_scopes),outer_folds=5,no_outer_response_used=True))
        return value
