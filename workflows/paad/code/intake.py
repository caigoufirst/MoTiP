"""Source-backed clinical/slide intake; cohort size remains provisional until pixel QC."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, math
from common import config,read,write,rows,tsv,sha,now,room,log

def run(c):
    from algorithms.encoder_primitives import slide_header
    for key,pattern in [('metadata_json','metadata.cart.*.json'),('sample_sheet','gdc_sample_sheet.*.tsv'),('gdc_clinical_json','clinical.cart.*.json'),('biospecimen_json','biospecimen.cart.*.json')]:
        if c.get(key):continue
        choices=sorted(Path(c['raw_wsi_root']).glob(pattern))
        if len(choices)!=1:raise RuntimeError(f'Configure the actual local {key}; found {len(choices)} candidates for {pattern}')
        c[key]=str(choices[0])
    root=Path(c['work_root']);out=root/'audit';out.mkdir(exist_ok=True)
    pre=read(out/'preflight.json');clinical=rows(c['clinical_table'])
    columns=c['original_table_columns'];canonical={'Id':'patient_id','futime':'time','fustat':'event','Age':'age','Gender':'sex','Stage':'stage'}
    clinical=[dict(r,**{target:r[columns[key]] for target,key in canonical.items()}) for r in clinical]
    byid={r['Id']:r for r in clinical}
    if len(byid)!=len(clinical):raise ValueError('Duplicate clinical patient IDs require resolution')
    sheet={r['File Name']:r for r in rows(c['sample_sheet'])}
    meta={r['file_name']:r for r in read(c['metadata_json'])}
    case_map={m['associated_entities'][0]['case_id']:sheet[f]['Case ID'] for f,m in meta.items() if f in sheet}
    rawclin={case_map[r['case_id']]:r for r in read(c['gdc_clinical_json']) if r['case_id'] in case_map}
    source_files=[c[k] for k in ('clinical_table','sample_sheet','metadata_json','gdc_clinical_json','biospecimen_json')]
    write(out/'C0_SOURCE_IDENTITIES.json',{'at':now(),'files':{str(p):sha(p) for p in source_files}})
    annotations=[];mapped=[]
    def header(s):
        name=Path(s['path']).name;m=meta.get(name);ss=sheet.get(name);reasons=[]
        r=dict(s,slide_id=Path(name).stem)
        if not m or not ss:reasons.append('missing_GDC_metadata')
        else:
            r.update(file_id=m['file_id'],gdc_md5=m['md5sum'],sample_id=ss['Sample ID'],sample_type=ss['Sample Type'],experimental_strategy=m['experimental_strategy'])
            if m['file_size']!=s['bytes']:reasons.append('GDC_size_mismatch')
            if ss['Case ID']!=s['patient_id']:reasons.append('GDC_case_mismatch')
            if ss['Project ID']!='TCGA-'+c['cohort']:reasons.append('GDC_project_mismatch')
            if ss['Sample Type']!='Primary Tumor':reasons.append('not_primary_tumor_sample')
            if m['experimental_strategy']!='Diagnostic Slide':reasons.append('not_diagnostic_slide')
            r['annotations']=m.get('annotations',[])
        try:r['header']=slide_header(Path(s['path']))
        except Exception as e:reasons.append('header_or_MPP_failure:'+repr(e))
        r['mtime_ns']=Path(s['path']).stat().st_mtime_ns
        r['selection_hash']=hashlib.sha256((s['patient_id']+'|'+r['slide_id']).encode()).hexdigest()
        r['metadata_header_eligible']=not reasons;r['reasons']=reasons
        return r
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(header,pre['slides']):
            mapped.append(r)
            for a in r.get('annotations',[]):annotations.append(dict(patient_id=r['patient_id'],slide_id=r['slide_id'],**a))
    bypatient=defaultdict(list)
    for r in mapped:bypatient[r['patient_id']].append(r)
    patients=[];clinical_checks=[]
    for pid,r in sorted(byid.items()):
        reason=[]
        try:valid_time=math.isfinite(float(r['futime'])) and float(r['futime'])>0
        except (TypeError,ValueError):valid_time=False
        if not valid_time:reason.append('nonpositive_or_nonfinite_time')
        if r['fustat'] not in ('0','1'):reason.append('invalid_event_code')
        ss=bypatient.get(pid,[])
        if not ss:reason.append('no_matching_image')
        eligible=sorted([s for s in ss if s['metadata_header_eligible']],key=lambda s:s['selection_hash'])
        if ss and not eligible:reason.append('no_slide_passed_metadata_and_header')
        raw=rawclin.get(pid);check=dict(patient_id=pid,clinical_row=r)
        if raw:
            dm=raw['demographic'];di=raw['diagnoses'];check['raw_vital_status']=dm.get('vital_status')
            expected={'Alive':'0','Dead':'1'}.get(dm.get('vital_status'))
            values=[dm.get('days_to_death')] if r['fustat']=='1' else [d.get('days_to_last_follow_up') for d in di]
            check.update(event_agrees=expected==r['fustat'],raw_time_candidates=values,
                time_agrees=any(v is not None and float(v)==float(r['futime']) for v in values),
                raw_age_at_index=dm.get('age_at_index'),raw_gender=dm.get('gender'),
                raw_stage=[d.get('ajcc_pathologic_stage') for d in di],
                primary_diagnosis=[d.get('primary_diagnosis') for d in di],
                days_to_diagnosis=[d.get('days_to_diagnosis') for d in di])
            if not check['event_agrees'] or not check['time_agrees']:reason.append('raw_GDC_survival_conflict')
        else:check['raw_source_available']=False
        clinical_checks.append(check)
        patients.append(dict(patient_id=pid,event=r['fustat'],time=r['futime'],Age=r['Age'],Gender=r['Gender'],Stage=r['Stage'],
            n_slides=len(ss),candidate_before_pixel_QC=not reason,exclusion_reasons='|'.join(reason),
            ordered_slide_ids='|'.join(s['slide_id'] for s in eligible),
            first_header_eligible_slide=eligible[0]['slide_id'] if eligible else '',pixel_QC='pending'))
    write(out/'SLIDE_INTAKE.json',dict(at=now(),slides=mapped,selection_rule='first_pixel_QC_passing_diagnostic_slide_by_SHA256(patient_id|slide_id)'))
    write(out/'CLINICAL_SOURCE_CHECKS.json',clinical_checks);write(out/'GDC_ANNOTATIONS.json',annotations)
    tsv(out/'PATIENT_INTAKE_PROVISIONAL.tsv',patients)
    tsv(out/'SLIDE_MAPPING.tsv',[{k:v for k,v in r.items() if k not in ('header','annotations')} for r in mapped])
    candidates=[r for r in patients if r['candidate_before_pixel_QC']]
    pilot=sorted(candidates,key=lambda r:hashlib.sha256(('engineering|'+r['patient_id']).encode()).hexdigest())[:c['protocol']['resources']['pilot_patients']]
    write(out/'PILOT_SELECTION.json',dict(at=now(),selection='SHA256(engineering|patient_id), before any image features or response',patients=pilot,maximum_patients=3))
    endpoint=dict(event_mapping={'0':'censored','1':'death'},time_units='days',
        source_fields={'death':'demographic.days_to_death','censoring':'diagnoses.days_to_last_follow_up'},
        per_patient_numeric_agreement=sum(x.get('event_agrees',False) and x.get('time_agrees',False) for x in clinical_checks),
        clinical_time_origin='unconfirmed_by_supplied_table',
        endpoint_description='supplied survival table mapped to GDC vital_status and day fields; not yet fully clinically adjudicated',
        histological_scope='TCGA project cohort with source annotations retained; not asserted to be a pathology-adjudicated ductal-only cohort',
        stain_status='GDC Diagnostic Slide and Primary Tumor metadata confirmed where available; H&E stain not explicitly supplied as a structured field')
    write(out/'CLINICAL_SEMANTICS.json',endpoint)
    summary=dict(at=now(),stage='C0',bundle_passed=read(out/'BUNDLE_VERIFICATION.json')['passed'],
        image_slides=len(mapped),image_patients=len(bypatient),clinical_patients=len(patients),
        provisional_survival_candidates=len(candidates),candidate_events=dict(Counter(r['event'] for r in candidates)),
        metadata_or_header_exclusions=sum(not r['metadata_header_eligible'] for r in mapped),
        header_failures=sum(any(x.startswith('header_or_MPP_failure:') for x in r['reasons']) for r in mapped),
        clinical_conflicts=sum('raw_GDC_survival_conflict' in r['exclusion_reasons'] for r in patients),
        clinical_unverified_image_patients=sum(r['patient_id'] in bypatient and not r.get('raw_source_available',True) for r in clinical_checks),
        annotations=len(annotations),resources=room(c),pixel_QC_pending=True,ready_for_training=False)
    write(out/'C0_METADATA_SUMMARY.json',summary);log('C0_METADATA_COMPLETE',**summary)
    if summary['clinical_conflicts'] or summary['clinical_unverified_image_patients']:
        raise RuntimeError('C0_source_resolution_required: unresolved clinical source conflict or missing per-cohort GDC verification; do not proceed to formal fitting')

if __name__=='__main__':
    import sys
    run(config(sys.argv[1]))
