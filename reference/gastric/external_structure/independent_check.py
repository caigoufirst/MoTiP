"""Z5 finite independent saved-input CT replay and complete scalar auditing."""
from common4 import *
from frozen_api import feature_hash,schema
from ct_engine import saved_result,mapped_clinical
from independent_api import independent_predict
from validate_forward import compare
def main():
    assert not (RUN/'results/INDEPENDENT_FORWARD_ACCEPTANCE.json').exists(),'Use saved acceptance; never spend validation budget twice'
    manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');sent=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['independent_saved_replay_sentinels'];selected=[]
    for i,s in enumerate(sent[:6]):
        model='CT/'+('CLOSURE_FULL111' if i%2==0 else 'EXT16')+'/slot25';selected.append(next(r for r in manifest if r['patient_id']==s['patient_id'] and r['kind']=='original' and r['model_identity']==model))
    for rep,kind,n,operation in [('CLOSURE_FULL111','physical_graph',4,None),('EXT16','physical_graph',2,None),('EXT16','input_transfer',1,'CP02_BC'),('EXT16','input_transfer',1,'CP03_BC')]:
        pool=[r for r in manifest if r['model_identity']=='CT/'+rep+'/slot25' and r['kind']==kind and str(r['first_unique_model_input'])=='True' and (operation is None or r['state_id'].endswith(operation))];selected+=sorted(pool,key=lambda r:(r['input_hash'],r['patient_id']))[:n]
    assert len(selected)==14;table(RUN/'locks/INDEPENDENT_REPLAY_LOCK.tsv',selected)
    mp={r['patient_id']:r for r in rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv')};out=[]
    for r in selected:
        folder=RUN/'datasets/independent_replay'/hashlib.sha256(r['science_prediction_key'].encode()).hexdigest();folder.mkdir(parents=True,exist_ok=True)
        assert sha(r['features_path'])==r['feature_file_sha256'];f=load(r['features_path']);assert feature_hash(f)==r['input_hash'];ds=schema(mapped_clinical(mp[r['patient_id']]),r['total_support_pixels']);saved=load(saved_result(r)/'prediction.pkl')
        if (folder/'prediction.pkl').exists():independent=load(folder/'prediction.pkl')
        else:
            independent=independent_predict(ds,f,r['model_identity'],'Z5_independent|'+r['science_prediction_key']);dump(folder/'prediction.pkl',independent)
        out.append(dict(patient_id=r['patient_id'],state_id=r['state_id'],kind=r['kind'],model_identity=r['model_identity'],input_hash_exact=True,errors=compare(saved,independent),clinical_source_row=mp[r['patient_id']]['source_row'],clinical_evidence_identity='table_mapping',source_semantics_confirmed=False,passed=True))
    originals=frame(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv');risk=frame(RUN/'CT_RISK_BLOCKS.tsv');assert len(originals)==600 and len(risk)==4866 and not originals.duplicated(['patient_id','model_identity']).any()
    blocks=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags','clinical_fixed'];ledger=float(abs(risk[blocks].sum(1)-risk.delta_eta).max());assert ledger<=1e-10 and risk.clinical_fixed.eq(0).all()
    assert risk.source_semantics_confirmed.eq(False).all() and originals.source_semantics_confirmed.eq(False).all()
    allrows=pd.concat([originals,risk],ignore_index=True);assert allrows.risk730.between(0,1).all() and np.isfinite(allrows.eta).all();assert allrows.additive_reconstruction_error.max()<=1e-10
    for r in allrows.itertuples():
        surv=np.asarray(json.loads(r.survival),float).ravel();assert len(surv)==12 and np.isfinite(surv).all() and np.diff(surv).max(initial=-np.inf)<=1e-15;assert abs(surv[-1]-(1-r.risk730))<=1e-15
    for _,g in allrows.groupby(['patient_id','model_identity']):assert g.clinical_offset.max()==g.clinical_offset.min()
    checks=dict(at=now(),passed=True,independent_saved_input_replays=out,new_validation_calls=14,all_5466_logical_rows_audited=True,full_ledger_max_error=ledger,clinical_fixed_delta_exact_zero=True,CT_clinical_offset_constant_per_patient_model=True,risk_S730_complement_verified=True,all_12_point_curves_monotone=True,source_semantics_confirmed=False,source_table_mapping_not_fact_confirmation=True)
    js(RUN/'results/INDEPENDENT_FORWARD_ACCEPTANCE.json',checks)
    events=read(RUN/'locks/INHERITED_FORWARD_EVENTS.json')['events']+[json.loads(s) for s in (RUN/'logs/FORWARD_EVENTS.jsonl').read_text().splitlines()];attempt=[e for e in events if e['kind']=='attempt'];counts=Counter(e['category'] for e in attempt)
    assert counts['validation']==48 and counts['original_CT']==600 and counts['nonzero_CT']==4865 and counts['retry']==0,counts
    science=[e['identity'] for e in attempt if e['category'] in ['original_CT','nonzero_CT']];assert len(set(science))==len(science)==5465
    accounting=dict(at=now(),attempts=dict(counts),caps=dict(validation=48,original_CT=600,nonzero_CT=4866,retry=48),inherited_validation=16,new_validation=32,validation_new_breakdown=dict(clinical_offset_probes=12,zero_edit=6,independent_saved=14),logical_originals=600,logical_nonzero=4866,unique_new_nonzero_inputs=4865,nonzero_reusing_original_input=1,shared_S_B_scientific_inputs=5465,algebraic_CT_tissue_component_exports=5465,algebraic_logical_nonzero_tissue_differences=4866,S_science_queries_separate_from_B=0,new_WSI_encoding=0,new_graphs=0,new_masks=0,new_fits=0,new_patients=0,GPU_workers=0,numeric_threads=1)
    js(RUN/'CALL_ACCOUNTING.json',accounting);return checks
if __name__=='__main__':main()
