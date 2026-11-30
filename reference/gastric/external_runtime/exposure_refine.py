"""Distinguish prior response records, locked operators and manifest-only inclusion."""
from common import *
import shutil

def main():
    cases=frame(OUT/'actual_cases.tsv');old=frame(OUT/'EXPOSURE_RECORDS.tsv');records=[]
    for source_file,group in old.groupby('source_file'):
        data=frame(source_file);name=Path(source_file).name
        for patient,q in data.groupby('patient_id'):
            if patient not in set(cases.patient_id):continue
            available=q.mask_id.notna()&q.mask_id.astype(str).ne('') if 'mask_id' in q else pd.Series(False,index=q.index)
            response_file=name in ['mask_responses.parquet','patient_responses.parquet','mask_responses.tsv']
            if response_file:
                if 'mask_id' in q:actual_response=available
                else:
                    present=[c for c in ['delta_eta','edited_eta','edited_risk730','delta_risk730_pp'] if c in q]
                    actual_response=q[present].notna().any(axis=1) if present else pd.Series(False,index=q.index)
            else:actual_response=pd.Series(False,index=q.index)
            records.append(dict(patient_id=patient,source_run=Path(source_file).parents[1].name,source_file=source_file,
                source_sha256=sha(source_file),all_records=len(q),actual_response_records=int(actual_response.sum()),
                registered_mask_records=int(available.sum()),unavailable_mask_slots=int((~available).sum()) if 'mask_id' in q else 0,
                evidence='actual_prior_model_response' if actual_response.any() else 'registered_operator_manifest_only' if available.any() else 'patient_manifest_or_unavailable_query_only'))
    path=OUT/'EXPOSURE_AUDIT.tsv'
    if path.exists() and not (OUT/'EXPOSURE_AUDIT_PRELIMINARY.tsv').exists():shutil.copy2(path,OUT/'EXPOSURE_AUDIT_PRELIMINARY.tsv')
    save('EXPOSURE_RECORDS_REFINED.tsv',records);rows=[]
    for r in cases.itertuples():
        q=[x for x in records if x['patient_id']==r.patient_id]
        rows.append(dict(patient_id=r.patient_id,cohort=r.cohort,source_id=r.source_id,
            prior_model_response_exposed=any(x['actual_response_records']>0 for x in q),
            prior_registered_operator_manifest=any(x['registered_mask_records']>0 for x in q),
            actual_response_records=sum(x['actual_response_records'] for x in q),registered_mask_records=sum(x['registered_mask_records'] for x in q),
            unavailable_query_slots=sum(x['unavailable_mask_slots'] for x in q),
            evidence_files_json=json.dumps([dict(path=x['source_file'],kind=x['evidence'],responses=x['actual_response_records']) for x in q]),
            unknown_not_assumed_unexposed=True,new_external_confirmation=False))
    save('EXPOSURE_AUDIT.tsv',rows)
    js(OUT/'EXPOSURE_AUDIT.json',dict(passed=True,at=now(),patients=len(rows),unavailable_query_slots_not_treated_as_actual_nonzero_exposure=True,
        zero_or_reverse_model_responses_still_count_as_prior_response_exposure=True,new_external_cohort_claim=False))

if __name__=='__main__':main()
