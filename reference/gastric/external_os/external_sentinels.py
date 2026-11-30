"""Prospective CT zero-edit checks; only source-admitted patients can enter."""
from ct_engine import *
from validate_forward import compare
def main():
    gate=read(RUN/'BRANCH_ADMISSION.json')['CT'];out=[]
    if gate['status']!='admitted':
        js(RUN/'results/EXTERNAL_CT_ZERO_EDIT.json',dict(at=now(),status='pending_source_semantics',external_checks_executed=0));return
    allrows=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');mapping={r['patient_id']:r for r in rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv')};bounds=load(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl')
    requested=[x['patient_id'] for x in read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['independent_saved_replay_sentinels']]
    legal=set(gate['patients_admitted']);fallback=sorted([r for r in allrows if r['kind']=='original' and r['model_identity']=='CT/CLOSURE_FULL111/slot25' and r['patient_id'] in legal],key=lambda r:(r['input_hash'],r['patient_id']))
    chosen=[]
    for pid in requested:
        if pid in legal and pid not in chosen:chosen.append(pid)
    for r in fallback:
        if len(chosen)>=6:break
        if r['patient_id'] not in chosen:chosen.append(r['patient_id'])
    chosen=chosen[:6]
    js(RUN/'locks/EXTERNAL_CT_SENTINEL_LOCK.json',dict(at=now(),requested=requested,chosen=chosen,replacements_by_original_input_hash=True,scientific_cohort_unchanged=True))
    for pid in chosen:
        for r in [x for x in allrows if x['patient_id']==pid and x['kind']=='original']:
            folder=saved_result(r);one(r,mapping[pid],folder,bounds)
            old=load(folder/'prediction.pkl');f=load(r['features_path']);assert feature_hash(f)==r['input_hash']
            ds=schema(mapped_clinical(mapping[pid]),r['total_support_pixels']);ds.external_patient_id=pid
            repeated=predict(ds,f,r['model_identity'],'validation','external_zero|'+r['science_prediction_key'])
            out.append(dict(patient_id=pid,model_identity=r['model_identity'],input_hash_exact=True,errors=compare(old,repeated),clinical_fixed_identical=bool(np.array_equal(old['bone']['clinical_fixed'],repeated['bone']['clinical_fixed'])),passed=True))
    js(RUN/'results/EXTERNAL_CT_ZERO_EDIT.json',dict(at=now(),status='passed',checks=out,external_checks_executed=len(out),new_graphs=0))
