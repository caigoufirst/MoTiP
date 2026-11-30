"""Outcome-independent eligibility and the finite nested training scope tree.

Only event stratification uses outcomes. This module never sees predictions,
target prevalence, test operability or perturbation responses.
"""
from .runtime import *
single_threads()
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

BASE_SEED=2026103001


def stage_parent(raw):
    value=str(raw).strip()
    if value.lower() in {'','nan','na','unknow','unknown','not reported','[not available]'}:return 'unknown'
    match=re.fullmatch(r'(?:Stage\s+)?(IV|III|II|I)(?:[ABC])?',value,re.IGNORECASE)
    if not match:raise ValueError('Unregistered categorical stage: '+value)
    return match[1].upper()


def normalized_clinical(frame):
    if frame.patient_id.duplicated().any():raise ValueError('Duplicate clinical patient')
    out=frame.copy().set_index('patient_id').sort_index()
    sex=out.Gender.astype(str).str.upper().str.strip()
    if not sex.isin(['MALE','FEMALE']).all():raise ValueError('Unknown sex has no registered CT imputation')
    out['male']=sex.eq('MALE').astype(float)
    out['age']=pd.to_numeric(out.Age,errors='coerce')
    if ((out.age<0)|(out.age>120)).any():raise ValueError('Age outside legal clinical range; adjudication required')
    out['stage']=[stage_parent(x) for x in out.Stage]
    out['event']=pd.to_numeric(out.fustat,errors='raise').astype(int)
    out['time']=pd.to_numeric(out.futime,errors='coerce')
    if not out.event.isin([0,1]).all():raise ValueError('Illegal event code')
    return out


def split(y,indices,seed,n=3):
    indices=np.asarray(sorted(set(map(int,indices))),int)
    if min(np.bincount(y['event'][indices].astype(int),minlength=2))<n:
        raise ValueError('Event-stratified fold count infeasible; no silent fallback')
    cv=StratifiedKFold(n,shuffle=True,random_state=int(seed))
    return [dict(train=indices[a],validation=indices[b]) for a,b in cv.split(indices,y['event'][indices])]


def child_seed(seed,index):return int(seed)+100003+1009*int(index)


def blueprint(patient_ids,y):
    """Enumerate every dictionary scope used by model selection/crossfitting.

fit_procedure(A): three candidate-tuning folds within A, then the selected full
fit. Each CT fit constructs three clinical/generator folds with seed+7001.
crossfit_procedure(A): fit_procedure(A), and fit_procedure on each tuning train.
The motif model needs crossfit_procedure for each outer and each motif-inner
training population. Recursion stops there; only fixed candidate CT generators
are fitted in their deepest children.
"""
    ids=tuple(patient_ids)
    if ids!=tuple(sorted(set(ids))) or len(ids)!=len(y):raise ValueError('Canonical patient order required')
    scopes={};procedures={};crossfits={}
    def register(tr,reason):
        patients=[ids[int(i)] for i in tr];key=object_sha(sorted(patients))
        if key not in scopes:scopes[key]=dict(scope_id=key,training_patient_ids=sorted(patients),training_rows=list(map(int,tr)),uses=[])
        if reason not in scopes[key]['uses']:scopes[key]['uses'].append(reason)
        return key
    def fixed(tr,seed,reason):
        key=register(tr,reason)
        for i,q in enumerate(split(y,tr,seed+7001)):
            register(q['train'],reason+f'/CT_generator_{i}')
        return key
    def procedure(tr,seed):
        pkey=object_sha(dict(patients=[ids[int(i)] for i in tr],seed=int(seed)))
        if pkey in procedures:return pkey
        inner=split(y,tr,seed)
        p=dict(procedure_id=pkey,training_rows=list(map(int,tr)),training_scope_id=register(tr,'procedure'),fit_seed=int(seed),
               inner=[dict(train=q['train'].tolist(),validation=q['validation'].tolist(),fit_seed=child_seed(seed,i)) for i,q in enumerate(inner)])
        procedures[pkey]=p
        fixed(tr,seed,'procedure/'+pkey+'/full')
        for i,q in enumerate(inner):fixed(q['train'],child_seed(seed,i),'procedure/'+pkey+f'/tuning_{i}')
        return pkey
    def crossfit(tr,seed):
        key=procedure(tr,seed)
        if key in crossfits:return key
        children=[procedure(q['train'],q['fit_seed']) for q in procedures[key]['inner']]
        crossfits[key]=dict(procedure_id=key,crossfit_procedure_ids=children)
        return key
    outer=[]
    for f,q in enumerate(split(y,np.arange(len(ids)),BASE_SEED,5)):
        seed=child_seed(BASE_SEED,f);p=crossfit(q['train'],seed)
        children=[]
        for r in procedures[p]['inner']:children.append(crossfit(r['train'],r['fit_seed']))
        outer.append(dict(fold=f,train=q['train'].tolist(),test=q['validation'].tolist(),fit_seed=seed,procedure_id=p,motif_inner_procedure_ids=children))
    assigned=[i for f in outer for i in f['test']]
    if sorted(assigned)!=list(range(len(ids))) or any(set(f['train'])&set(f['test']) for f in outer):raise AssertionError('Patient leakage/coverage in outer split')
    return dict(version='COAD_SCOPE_TREE_V1',patient_ids=ids,outer=outer,training_scopes=list(scopes.values()),
                procedures=list(procedures.values()),crossfits=list(crossfits.values()),
                split_seed=BASE_SEED,all_splits_patient_disjoint=True,outer_performance_used=False)


def intake_preview():
    intake=pd.read_csv(WORK/'audit/patient_intake.tsv',sep='\t')
    unmatched=intake.exclusion_reasons.astype(str).str.contains('no_supplied_clinical_row',regex=False)
    clinical=normalized_clinical(intake.loc[~unmatched])
    progress=pd.read_csv(WORK/'audit/SLIDE_PROGRESS.tsv',sep='\t').set_index('file_id')
    slides=pd.read_csv(WORK/'audit/patient_slide_map.tsv',sep='\t',dtype=str)
    notes=pd.read_csv(WORK/'audit/gdc_annotations.tsv',sep='\t',dtype=str).fillna('')
    annotations={p:d.to_dict('records') for p,d in notes.groupby('patient_id')}
    selected=[];patients=[dict(patient_id=str(p),status='excluded',exclusion_reasons=['no_supplied_clinical_row'],selected_file_id=None) for p in intake.loc[unmatched,'patient_id']];pending=[]
    for pid,c in clinical.iterrows():
        reasons=[];flags=[];a=annotations.get(pid,[])
        if not np.isfinite(c.time) or c.time<=0:reasons.append('nonpositive_or_unavailable_followup')
        if int(c.image_count)==0:reasons.append('no_matched_image')
        if c.get('gdc_event_status')!='agrees' or c.get('gdc_time_status')!='agrees':
            if not reasons:reasons.append('endpoint_source_agreement_unresolved')
        if any(r['classification'].lower()=='redaction' and r['status'].lower()=='approved' for r in a):reasons.append('approved_GDC_redaction')
        # Explicit contradictory source notifications are quarantined instead
        # of guessing that the sample is primary colon cancer. Non-specific
        # pathology warnings and prior malignancy alone do not cause exclusion.
        if any('recurrence after submission' in r['category'].lower() for r in a):reasons.append('primary_tumor_vs_recurrence_source_conflict')
        if any('bcr was notified that case was rectal' in r['notes'].lower() for r in a):reasons.append('colon_vs_rectum_source_conflict')
        if a:flags.append('source_annotations_retained')
        candidates=slides[slides.patient_id.eq(pid)].copy()
        legal=candidates.primary_diagnostic_slide_eligible.eq('True') & candidates.mpp_reference_range_and_isotropy_pass.eq('True') & candidates.identity_checks_passed.eq('True')
        candidates=candidates[legal].sort_values(['selection_sha256','slide_id'],kind='stable')
        if not len(candidates) and not reasons:reasons.append('no_primary_diagnostic_slide_with_verified_MPP')
        chosen=None;unresolved=False;statuses=[]
        for row in candidates.to_dict('records'):
            status=progress.loc[row['file_id'],'status'] if row['file_id'] in progress.index else 'not_in_active_queue'
            statuses.append(dict(file_id=row['file_id'],status=status))
            if status=='QC_ineligible_fewer_than_50_patches':continue
            if status=='verified_features_and_local_dictionary':
                if chosen is None and not unresolved:chosen=row
            else:unresolved=True
        # Every acquired candidate stays in the GPU accounting, even when its
        # patient is excluded by an independent source-identity rule.
        if not reasons:
            if unresolved:pending.append(pid)
            elif chosen is None:reasons.append('all_candidate_slides_failed_registered_QC')
            else:selected.append(chosen)
        patients.append(dict(patient_id=pid,status='excluded' if reasons else 'pending' if unresolved else 'eligible_verified',
                             exclusion_reasons=reasons,source_flags=flags,source_annotations=a,candidate_statuses=statuses,
                             selected_file_id=chosen['file_id'] if chosen and not reasons and not unresolved else None,
                             clinical_semantics_fully_confirmed=False,endpoint='GDC_field_derived_all_cause_survival_days'))
    included=sorted(r['patient_id'] for r in selected)
    result=dict(at=now(),final=False,complete_feature_QC_for_analysis_candidates=not pending,pending_patients=pending,selected_slides=selected,
                patients=patients,included_patient_ids=included,source_identity_policy='COAD_COHORT_SCOPE_V1',
                clinical_definition_evidence=artifact(WORK/'audit/CLINICAL_DEFINITION_EVIDENCE.json'))
    if not pending:
        c=clinical.loc[included];y=np.array(list(zip(c.event.astype(bool),c.time)),dtype=[('event',bool),('time',float)])
        result['scope_blueprint']=blueprint(included,y)
    return result,clinical
