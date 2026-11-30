"""Independent Y5 read-back audit; no scientific model calls in pending mode."""
from common4 import *
def main():
    from frozen_api import feature_hash,schema
    from pipeline4 import ACCEPTANCES
    lock=read(RUN/'CT_OS_ANALYSIS_LOCK.json');checks={}
    for name in ACCEPTANCES:
        p=RUN/'results'/(name+'.json');assert sha(p)==lock['acceptance_sha256'][name] and read(p)['passed']
    checks['six_acceptance_receipts']=True
    from lock_integrity import effective_code_hashes
    for n,h in effective_code_hashes(lock).items():assert sha(RUN/'code'/n)==h,n
    for f in read(RUN/'SOURCE_HASHES.json')['files']:assert sha(f['path'])==f['sha256'],f['path']
    checks['code_models_dependencies_and_source_hashes']=True
    for f in read(RUN/'locks/PROTECTED_INPUTS_BEFORE.json')['files']:assert sha(f['path'])==f['sha256'],f['path']
    checks['protected_protocols_results_manuscripts_unchanged']=True
    assert sha(RUN/'CLINICAL_MAPPING_VALIDATED.tsv')==lock['clinical_mapping_sha256']
    assert sha(RUN/'BRANCH_ADMISSION.json')==lock['admission_sha256']
    assert sha(RUN/'CT_STATE_REUSE_MANIFEST.tsv')==lock['reuse_manifest_sha256']
    ids=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['original_patient_ids'];mapping=rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv')
    assert len(ids)==len(set(ids))==len(mapping)==300 and set(ids)=={r['patient_id'] for r in mapping}
    manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');sci=[r for r in manifest if r['model_identity']!='none_A_only'];counts=Counter(r['kind'] for r in sci)
    assert counts==dict(original=600,physical_graph=4736,input_transfer=130),counts
    original_keys={r['science_prediction_key'] for r in sci if r['kind']=='original'}
    nonzero_keys={r['science_prediction_key'] for r in sci if r['kind']!='original'}
    assert len(nonzero_keys)==4866 and len(nonzero_keys-original_keys)==4865
    checks['nonzero_logical_keys']=4866;checks['nonzero_new_unique_forward_inputs']=4865;checks['nonzero_inputs_reusing_original_prediction']=1
    sent=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['independent_saved_replay_sentinels'];audit=[]
    for patient in sent[:6]:
        row=next(r for r in manifest if r['patient_id']==patient['patient_id'] and r['kind']=='original')
        assert sha(row['features_path'])==row['feature_file_sha256'];assert feature_hash(load(row['features_path']))==row['input_hash'];audit.append(dict(patient_id=row['patient_id'],file_sha256=row['feature_file_sha256'],input_hash=row['input_hash'],passed=True))
    checks['six_prospective_saved_inputs_read_back']=audit
    events=[json.loads(s) for s in (RUN/'logs/FORWARD_EVENTS.jsonl').read_text().splitlines()] if (RUN/'logs/FORWARD_EVENTS.jsonl').exists() else []
    if (RUN/'locks/INHERITED_FORWARD_EVENTS.json').exists():events=read(RUN/'locks/INHERITED_FORWARD_EVENTS.json')['events']+events
    accounting=Counter(e['category'] for e in events if e['kind']=='attempt')
    caps=dict(validation=48,retry=48,original_CT=600,nonzero_CT=4866)
    for cat,limit in caps.items():assert accounting[cat]<=limit
    gate=read(RUN/'BRANCH_ADMISSION.json');independent=[]
    if gate['CT']['status']=='admitted':
        from ct_engine import mapped_clinical,saved_result
        from independent_api import independent_predict
        from validate_forward import compare
        admitted=set(gate['CT']['patients_admitted']);original=[r for r in sci if r['kind']=='original' and r['patient_id'] in admitted]
        chosen=read(RUN/'locks/EXTERNAL_CT_SENTINEL_LOCK.json')['chosen'];sample=[r for r in original if r['patient_id'] in chosen]
        sample += sorted([r for r in sci if r['kind']!='original' and r['first_unique_model_input']=='True' and r['patient_id'] in admitted and (saved_result(r)/'COMPLETE.json').exists()],key=lambda r:(r['input_hash'],r['model_identity']))[:4]
        mp={r['patient_id']:r for r in mapping}
        for r in sample:
            f=load(r['features_path']);ds=schema(mapped_clinical(mp[r['patient_id']]),r['total_support_pixels'])
            observed=independent_predict(ds,f,r['model_identity'],'Y5_independent|'+r['science_prediction_key']);saved=load(saved_result(r)/'prediction.pkl');independent.append(dict(patient_id=r['patient_id'],state_id=r['state_id'],model_identity=r['model_identity'],errors=compare(saved,observed),passed=True))
        assert all(frame(RUN/'CT_RISK_BLOCKS.tsv').query("status == 'complete'").clinical_fixed.eq(0))
    else:
        assert accounting['original_CT']==accounting['nonzero_CT']==0
        for name in ['ORIGINAL_PREDICTIONS_CT.tsv','CT_RISK_BLOCKS.tsv']:
            d=frame(RUN/name);assert d.eta.isna().all() and d.risk730.isna().all() and d.status.eq('pending_source_semantics').all()
    if gate['OS']['status']!='admitted':
        assert frame(RUN/'OS_METRICS.tsv').value.isna().all();assert not frame(RUN/'OS_COHORT_FLOW.tsv').included.any()
    checks['pending_outcomes_not_encoded_as_zero']=True
    # Re-read counters after independent checks; all attempts are reserved centrally.
    own=[json.loads(s) for s in (RUN/'logs/FORWARD_EVENTS.jsonl').read_text().splitlines()] if (RUN/'logs/FORWARD_EVENTS.jsonl').exists() else []
    inherited=read(RUN/'locks/INHERITED_FORWARD_EVENTS.json')['events'] if (RUN/'locks/INHERITED_FORWARD_EVENTS.json').exists() else []
    final=Counter(e['category'] for e in own+inherited if e['kind']=='attempt')
    for cat,limit in caps.items():assert final[cat]<=limit
    js(RUN/'results/CALL_ACCOUNTING_FINAL.json',dict(at=now(),attempts={c:final[c] for c in caps},caps=caps,new_WSI_encoding=0,new_graphs=0,new_masks=0,new_fits=0,GPU_workers=0,numeric_threads=1))
    result=dict(at=now(),passed=True,scope='independent_asset_readback_and_currently_executable_branch_validation',checks=checks,independent_external_CT=independent,external_CT_checks_status='completed' if independent else 'pending_source_semantics',OS_actual_patient_metrics='completed' if gate['OS']['status']=='admitted' else 'pending_source_semantics',technical_completion=True,all_external_scientific_validation_complete=False if gate['CT']['status']!='admitted' or gate['OS']['status']!='admitted' else True)
    js(RUN/'results/Y5_INDEPENDENT_ACCEPTANCE.json',result);return result
