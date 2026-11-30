#!/usr/bin/env python3
"""COAD preparation only. Does not import historical runners or fit a model."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import tarfile
import time
from verify_wsi import atomic_json, digest

WORK = Path(__file__).resolve().parents[1]
BUNDLE = Path('/ics/yixuandai/dyx/cross_cancer/MOTIF_CROSS_CANCER_V1')
CFG = json.loads((BUNDLE / 'config/COAD.json').read_text())
RAW = Path(CFG['raw_wsi_root'])


def read_tsv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def archive_tsv(archive, member):
    with tarfile.open(archive, 'r:gz') as tf:
        blob = tf.extractfile(member).read()
    return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig')), delimiter='\t')), hashlib.sha256(blob).hexdigest()


def write_tsv(path, rows):
    path = Path(path)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix('.tsv.pending')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def numeric_values(rows, field):
    return sorted({v for r in rows if (v := number(r.get(field))) is not None})


def inspect_header(path):
    import openslide
    begin = time.monotonic()
    with openslide.OpenSlide(str(path)) as slide:
        props = dict(slide.properties)
        mx, my = number(props.get('openslide.mpp-x')), number(props.get('openslide.mpp-y'))
        positive = mx is not None and my is not None and min(mx, my) > 0
        reference_ok = bool(positive and 0.1 <= mx <= 1 and 0.1 <= my <= 1 and abs(mx-my) <= 1e-6)
        w, h = slide.dimensions
        grid = math.floor(w*mx/112)*math.floor(h*my/112) if positive else None
        return dict(header_opened=True, width=w, height=h, mpp_x=mx, mpp_y=my,
                    mpp_source='openslide.properties, no assumed defaults',
                    mpp_reference_range_and_isotropy_pass=reference_ok,
                    vendor=props.get('openslide.vendor'), level_count=slide.level_count,
                    level_dimensions=[list(d) for d in slide.level_dimensions],
                    level_downsamples=list(slide.level_downsamples),
                    full_rectangular_grid_upper_bound=grid, properties=props,
                    pixel_decode_performed=False, image_tissue_QC_complete=False,
                    elapsed_seconds=time.monotonic()-begin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--headers', action='store_true')
    ap.add_argument('--cached-headers', action='store_true')
    args = ap.parse_args()
    audit = WORK / 'audit'
    audit.mkdir(exist_ok=True)
    cached_headers = {}
    if args.cached_headers:
        cached_headers = {r['file_id']: r for r in json.loads((audit/'wsi_headers.json').read_text())['records']}
    supplied = read_tsv(BUNDLE / CFG['clinical_table'])
    clinical, clinical_member_hash = archive_tsv(RAW/'clinical.cart.2023-04-26.tar.gz', 'clinical.tsv')
    samples, sample_member_hash = archive_tsv(RAW/'biospecimen.cart.2023-04-26.tar.gz', 'sample.tsv')
    bioslides, slide_member_hash = archive_tsv(RAW/'biospecimen.cart.2023-04-26.tar.gz', 'slide.tsv')
    metadata = json.loads((RAW/'metadata.cart.2023-04-26.json').read_text())
    manifest = {r['filename']: r for r in read_tsv(RAW/'gdc_manifest_20230426_coad.txt')}
    by_supplied = {r['Id']: r for r in supplied}
    by_gdc = defaultdict(list)
    case_id_to_patient = {}
    for r in clinical:
        by_gdc[r['case_submitter_id']].append(r)
        case_id_to_patient[r['case_id']] = r['case_submitter_id']
    by_slide = {r['slide_id']: r for r in bioslides}
    by_sample = {r['sample_id']: r for r in samples}
    source_files = [BUNDLE/CFG['clinical_table'], BUNDLE/'config/SHARED_PROTOCOL.json',
                    BUNDLE/'config/COAD.json', RAW/'clinical.cart.2023-04-26.tar.gz',
                    RAW/'clinical.cart.2023-04-26.json', RAW/'biospecimen.cart.2023-04-26.tar.gz',
                    RAW/'biospecimen.cart.2023-04-26.json', RAW/'metadata.cart.2023-04-26.json',
                    RAW/'gdc_manifest_20230426_coad.txt', RAW/'gdc_manifest_20230426_070725.txt']
    sources = [dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p)) for p in source_files]
    sources += [dict(path=str(RAW/'clinical.cart.2023-04-26.tar.gz')+'::clinical.tsv', sha256=clinical_member_hash),
                dict(path=str(RAW/'biospecimen.cart.2023-04-26.tar.gz')+'::sample.tsv', sha256=sample_member_hash),
                dict(path=str(RAW/'biospecimen.cart.2023-04-26.tar.gz')+'::slide.tsv', sha256=slide_member_hash)]
    annotations, by_ann = [], defaultdict(list)
    for p in sorted(RAW.rglob('annotations.txt')):
        sources.append(dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p)))
        for a in read_tsv(p):
            a = dict(a, source_path=str(p), file_id=p.parent.name,
                     patient_id=case_id_to_patient.get(a['entity_id'], ''))
            annotations.append(a)
            if a['patient_id']:
                by_ann[a['patient_id']].append(a)
    write_tsv(audit/'gdc_annotations.tsv', annotations)
    by_patient, slides, header_results = defaultdict(list), [], []
    identity_errors = []
    for m in sorted(metadata, key=lambda x: x['file_name']):
        path = RAW/m['file_id']/m['file_name']
        errors = []
        entities = m.get('associated_entities', [])
        if len(entities) != 1 or entities[0].get('entity_type') != 'slide':
            raise ValueError('Ambiguous slide entity: '+m['file_name'])
        entity = entities[0]
        b = by_slide.get(entity['entity_id'], {})
        s = by_sample.get(b.get('sample_id'), {})
        patient = b.get('case_submitter_id', '')
        expected = manifest.get(m['file_name'], {})
        checks = {
            'path_exists': path.is_file(),
            'filename_case_matches_metadata': m['file_name'].startswith(patient+'-') if patient else False,
            'case_uuid_matches': b.get('case_id') == entity.get('case_id'),
            'slide_submitter_matches': b.get('slide_submitter_id') == entity.get('entity_submitter_id'),
            'project_is_COAD': b.get('project_id') == s.get('project_id') == 'TCGA-COAD',
            'diagnostic_slide_metadata': m.get('experimental_strategy') == 'Diagnostic Slide',
            'manifest_file_id_matches': expected.get('id') == m['file_id'],
            'manifest_md5_matches_metadata': expected.get('md5') == m['md5sum'],
            'manifest_size_matches_metadata': number(expected.get('size')) == m['file_size'],
            'actual_size_matches_metadata': path.stat().st_size == m['file_size'] if path.is_file() else False,
        }
        errors = [k for k, v in checks.items() if not v]
        if errors:
            identity_errors.append(dict(file_name=m['file_name'], errors=errors))
        slide_id = b.get('slide_submitter_id', entity.get('entity_submitter_id', ''))
        rank_hash = hashlib.sha256(f'{patient}|{slide_id}'.encode()).hexdigest()
        row = dict(patient_id=patient, slide_id=slide_id, slide_uuid=entity['entity_id'],
                   file_id=m['file_id'], file_name=m['file_name'], path=str(path),
                   bytes=path.stat().st_size if path.is_file() else None,
                   expected_md5=m['md5sum'], case_uuid=entity['case_id'],
                   project_id=b.get('project_id'), sample_type=s.get('sample_type'),
                   sample_type_id=s.get('sample_type_id'), is_ffpe=s.get('is_ffpe'),
                   preservation_method=s.get('preservation_method'),
                   experimental_strategy=m.get('experimental_strategy'),
                   primary_diagnostic_slide_eligible=(s.get('sample_type') == 'Primary Tumor' and s.get('sample_type_id') == '01' and not errors),
                   slide_exclusion_reason='' if s.get('sample_type') == 'Primary Tumor' else 'non_primary_tumor_slide_retained_in_mapping',
                   stain='not_explicitly_recorded_in_local_metadata',
                   identity_checks_passed=not errors, identity_errors=errors,
                   selection_sha256=rank_hash, selection_rank_before_pixel_QC=None,
                   final_main_slide_selected=False, full_pixel_QC_status='pending_local_engineering_validation',
                   annotation_count=len(by_ann[patient]))
        if args.headers or args.cached_headers:
            if args.cached_headers:
                header = cached_headers[m['file_id']]
                assert header['file_name'] == m['file_name'] and header['patient_id'] == patient
            else:
                try:
                    header = inspect_header(path)
                except Exception as ex:
                    header = dict(header_opened=False, error=repr(ex), pixel_decode_performed=False)
            header_results.append({**header, 'file_id': m['file_id'], 'file_name': m['file_name'], 'patient_id': patient})
            for key in ('header_opened','width','height','mpp_x','mpp_y','vendor',
                        'mpp_reference_range_and_isotropy_pass','full_rectangular_grid_upper_bound'):
                row[key] = header.get(key)
        slides.append(row)
        by_patient[patient].append(row)
    actual_paths = {str(p) for p in RAW.rglob('*.svs')}
    metadata_paths = {s['path'] for s in slides}
    if actual_paths != metadata_paths:
        identity_errors.append(dict(unregistered_files=sorted(actual_paths-metadata_paths),
                                    missing_files=sorted(metadata_paths-actual_paths)))
    for patient, patient_slides in by_patient.items():
        eligible_slides = [s for s in patient_slides if s['primary_diagnostic_slide_eligible']]
        for rank, row in enumerate(sorted(eligible_slides, key=lambda s: (s['selection_sha256'], s['file_id'])), 1):
            row['selection_rank_before_pixel_QC'] = rank
    write_tsv(audit/'patient_slide_map.tsv', slides)
    patients, agreements, conflicts = [], [], []
    for patient in sorted(set(by_supplied) | set(by_patient)):
        c = by_supplied.get(patient, {})
        rr = by_gdc.get(patient, [])
        time_value = number(c.get('futime'))
        event = c.get('fustat')
        reasons = []
        if not c: reasons.append('no_supplied_clinical_row')
        if not by_patient.get(patient): reasons.append('no_local_image')
        if c and time_value is None: reasons.append('nonfinite_or_unavailable_followup')
        if c and time_value is not None and time_value <= 0: reasons.append('nonpositive_followup')
        if c and event not in ('0', '1'): reasons.append('invalid_event_code')
        if any(not s['identity_checks_passed'] for s in by_patient.get(patient, [])):
            reasons.append('image_identity_requires_resolution')
        if by_patient.get(patient) and not any(s['primary_diagnostic_slide_eligible'] for s in by_patient[patient]):
            reasons.append('no_primary_diagnostic_slide')
        vital = sorted({x['vital_status'] for x in rr})
        field = 'days_to_death' if event == '1' else 'days_to_last_follow_up'
        raw_times = numeric_values(rr, field)
        event_status = ('not_in_raw_gdc' if not rr else 'no_supplied_clinical_row' if not c else
                        'agrees' if vital == [{'1':'Dead','0':'Alive'}.get(event)] else 'conflict_or_unknown')
        time_status = ('not_in_raw_gdc' if not rr else 'no_supplied_clinical_row' if not c else
                       'agrees' if time_value in raw_times else
                       'both_unavailable' if time_value is None and not raw_times else 'conflict_or_missing')
        if c:
            a = dict(patient_id=patient, supplied_futime=c['futime'], supplied_fustat=event,
                     gdc_vital_status=vital, gdc_time_field=field, gdc_time_values=raw_times,
                     gdc_rows=len(rr), event_status=event_status, time_status=time_status,
                     valid_survival_time=bool(time_value is not None and time_value>0),
                     image_present=bool(by_patient.get(patient)))
            agreements.append(a)
            if event_status == 'conflict_or_unknown' or time_status in ('conflict_or_missing','both_unavailable'):
                conflicts.append(a)
        notes = by_ann[patient]
        pathology_notes = [a['notes'] for a in notes if any(x in a['notes'].lower() for x in
                           ('rectal','pathology results off spec','pathology report is not consistent'))]
        row = dict(patient_id=patient, **{k:v for k,v in c.items() if k != 'Id'},
                   image_count=len(by_patient.get(patient, [])),
                   preliminary_survival_candidate=not reasons, exclusion_reasons=reasons,
                   final_analysis_eligible='NOT_FINAL_QC_AND_SEMANTICS_PENDING',
                   gdc_event_status=event_status, gdc_time_status=time_status,
                   gdc_project_ids=sorted({r['project_id'] for r in rr}),
                   gdc_primary_diagnoses=sorted({r['primary_diagnosis'] for r in rr}),
                   gdc_origin_sites=sorted({r['tissue_or_organ_of_origin'] for r in rr}),
                   gdc_days_to_diagnosis=numeric_values(rr,'days_to_diagnosis'),
                   annotation_count=len(notes), pathology_annotation_notes=pathology_notes,
                   age_agrees_with_GDC_age_at_index=(number(c.get('Age')) in numeric_values(rr,'age_at_index')) if c and rr else None,
                   gender_agrees_with_GDC=(c.get('Gender','').lower() in {r['gender'].lower() for r in rr}) if c and rr else None,
                   stage_agrees_with_GDC=(c.get('Stage') in {r['ajcc_pathologic_stage'] for r in rr}) if c and rr else None)
        patients.append(row)
    candidates = [p for p in patients if p['preliminary_survival_candidate']]
    write_tsv(audit/'patient_intake.tsv', patients)
    write_tsv(audit/'gdc_clinical_agreement.tsv', agreements)
    write_tsv(audit/'clinical_discrepancies.tsv', conflicts)
    write_tsv(audit/'exclusions.tsv', [p for p in patients if p['exclusion_reasons']])
    scale_candidates = [p for p in candidates if any(s['primary_diagnostic_slide_eligible'] and s.get('mpp_reference_range_and_isotropy_pass') for s in by_patient[p['patient_id']])]
    pilot = sorted(scale_candidates, key=lambda p: hashlib.sha256(p['patient_id'].encode()).hexdigest())[:3]
    pilot_plan = [min((s for s in by_patient[p['patient_id']] if s['primary_diagnostic_slide_eligible'] and s.get('mpp_reference_range_and_isotropy_pass')),
                     key=lambda s: s['selection_sha256']) for p in pilot]
    if pilot_plan:
        atomic_json(WORK/'locks/pilot_plan.json', dict(scope='same_three_patients_for_image_IO_and_full_engineering_pilot',
                    selection_rule='lowest_SHA256(patient_id)_among_valid_survival_primary_diagnostic_valid_MPP_candidates_then_slide_rank',
                    selection_blinded_to_risk_response_and_motif=True, patients=pilot_plan))
    write_tsv(audit/'physical_scale_exclusions.tsv', [dict(patient_id=p['patient_id'], reason='no_primary_diagnostic_slide_with_verified_MPP', final_pixel_QC_done=False) for p in candidates if p not in scale_candidates])
    counts = dict(clinical_rows=len(supplied), clinical_unique_ids=len(by_supplied), local_slides=len(slides),
                  image_patients=len(by_patient), clinical_image_overlap=len(set(by_supplied)&set(by_patient)),
                  clinical_only=len(set(by_supplied)-set(by_patient)), image_only=len(set(by_patient)-set(by_supplied)),
                  union_patient_rows=len(patients), preliminary_survival_candidates=len(candidates),
                  slide_sample_type_counts=dict(Counter(s['sample_type'] for s in slides)),
                  primary_diagnostic_slides=sum(s['primary_diagnostic_slide_eligible'] for s in slides),
                  candidate_event_counts=dict(Counter(p['fustat'] for p in candidates)),
                  verified_scale_survival_candidates=len(scale_candidates),
                  verified_scale_event_counts=dict(Counter(p['fustat'] for p in scale_candidates)),
                  exclusion_reason_counts=dict(Counter(r for p in patients for r in p['exclusion_reasons'])),
                  clinical_event_agreement=dict(Counter(a['event_status'] for a in agreements)),
                  clinical_time_agreement=dict(Counter(a['time_status'] for a in agreements)),
                  candidate_event_agreement=dict(Counter(p['gdc_event_status'] for p in candidates)),
                  candidate_time_agreement=dict(Counter(p['gdc_time_status'] for p in candidates)),
                  annotations_files=sum(1 for _ in RAW.rglob('annotations.txt')),
                  annotation_rows=len(annotations), pathology_annotation_patients=sum(bool(p['pathology_annotation_notes']) for p in patients))
    summary = dict(counts=counts, identity_errors=identity_errors,
                   metadata_identity_passed=not identity_errors,
                   selection_rule='SHA256(patient_id|GDC_slide_submitter_id); first passing predefined QC; ranks only, no final selection yet',
                   clinical_semantics=dict(event_one='death', event_zero='censored', time_units='days',
                       evidence='Local GDC archived clinical.tsv patient-level comparison; full original rows retained.',
                       positive_time_candidate_event_and_time_agreement=all(p['gdc_event_status']==p['gdc_time_status']=='agrees' for p in candidates),
                       endpoint_label='survival from supplied table; underlying field matches GDC death/last_follow_up days',
                       formal_endpoint_definition='UNCONFIRMED', time_origin='UNCONFIRMED by local source documentation',
                       conflicts_preserved=True, supplied_table_modified=False),
                   diagnosis_note='GDC project and diagnostic-slide metadata are verified. Primary sample status is per slide; non-primary slides are not ranked for main analysis. Stain is not explicitly present. Pathology/site annotations remain visible for eligibility review before locking.',
                   split_feasibility=dict(outer_folds=5, inner_folds=3, seed=2026103001,
                       positive_events=len([p for p in candidates if p['fustat']=='1']),
                       count_feasible=True, frozen_patient_folds_created=False,
                       reason='Event counts permit stratified 5x3 splitting numerically; final pixel QC and local adapter validation pending'),
                   ready_for_training=False)
    if args.headers:
        atomic_json(audit/'wsi_headers.json', dict(scope='header_metadata_only_all_451_slides',
            openslide_python=importlib.metadata.version('openslide-python'),
            records=header_results, total=len(header_results),
            opened=sum(h['header_opened'] for h in header_results),
            mpp_passed=sum(bool(h.get('mpp_reference_range_and_isotropy_pass')) for h in header_results),
            full_pixel_QC_complete=False))
        summary['header_counts'] = dict(opened=sum(h['header_opened'] for h in header_results),
            mpp_passed=sum(bool(h.get('mpp_reference_range_and_isotropy_pass')) for h in header_results),
            mpp_values=dict(Counter(str(h.get('mpp_x')) for h in header_results)))
    atomic_json(audit/'source_identity.json', dict(files=sources, raw_inputs_read_only=True,
        wsi_full_hashes='wsi_integrity.json', archive_members_read_without_extracting_into_raw=True))
    atomic_json(audit/'cohort_audit.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
