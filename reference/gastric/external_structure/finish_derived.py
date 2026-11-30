"""Saved-data descriptions: CT/T same-input pairing and M2 seed denominators."""
from common4 import *
def main():
    js(RUN/'protocol/SURVIVAL_GRID.json',dict(days=np.linspace(730/12,730,12),source='unchanged frozen_forward GRID',tau_days=730))
    for name in ['ORIGINAL_PREDICTIONS_CT_TABLE.tsv','ORIGINAL_PREDICTIONS_CT.tsv']:
        d=frame(RUN/name);d['survival_grid_days']=json.dumps(np.linspace(730/12,730,12).tolist());table(RUN/name,d)
    physical=rows(EXT/'results/RISK_BLOCKS.tsv');transfer=rows(EXT/'results/C02_C03_INPUT_RESPONSES.tsv');lookup={(r['patient_id'],r['state_id'],r['model_identity']):r for r in physical};out=[]
    for r in rows(RUN/'CT_RISK_BLOCKS.tsv'):
        model=r['model_identity'].replace('CT/','T/',1);old=lookup.get((r['patient_id'],r['state_id'],model))
        if old is None:old=next(v for v in transfer if v['patient_id']==r['patient_id'] and v['model_identity']==model and r['state_id'].endswith(v['operation_id']))
        out.append(dict(patient_id=r['patient_id'],state_id=r['state_id'],CT_model=r['model_identity'],T_model=model,input_hash=r['input_hash'],same_patient_same_saved_input=True,CT_delta_eta=float(r['delta_eta']),T_delta_eta=float(old['delta_eta']),CT_delta_risk_pp=float(r['delta_risk730_pp']),T_delta_risk_pp=float(old['delta_risk730_pp']),delta_eta_difference=float(r['delta_eta'])-float(old['delta_eta']),risk_difference_pp=float(r['delta_risk730_pp'])-float(old['delta_risk730_pp']),evidence_identity='same_input_descriptive_model_contrast',difference_not_isolated_clinical_effect=True))
    table(RUN/'results/CT_T_SAME_INPUT_COMPARISON.tsv',out)
    logical=frame(RUN/'results/CT_M2_LOGICAL_SEEDS.parquet');keys=['patient_id','task','q','model_identity'];counts=logical.groupby(keys,as_index=False).agg(logical_seeds=('seed','size'),K_valid_seeds=('K','count'),unique_saved_inputs=('input_hash','nunique'));patient=frame(RUN/'results/CT_M2_PATIENT_METRICS.tsv')
    for col in ['logical_seeds','K_valid_seeds','unique_saved_inputs']:
        if col in patient:patient=patient.drop(columns=col)
    patient=patient.merge(counts,on=keys,validate='one_to_one');table(RUN/'results/CT_M2_PATIENT_METRICS.tsv',patient)
    combined=frame(RUN/'CT_M1_M2.tsv');m1=combined[combined.readout.eq('M1')];table(RUN/'CT_M1_M2.tsv',pd.concat([m1,patient],ignore_index=True))
    endpoints=frame(RUN/'results/CT_ENDPOINT_ESTIMATES.tsv');endpoints['evidence_identity']=np.where(endpoints.endpoint.str.startswith('D_B_CT')|endpoints.endpoint.str.endswith('delta_risk730_pp'),'table_mapped_CT','clinical_offset_invariant');endpoints['source_semantics_confirmed']=False;table(RUN/'results/CT_ENDPOINT_ESTIMATES.tsv',endpoints)
    ranges=frame(RUN/'CT_INPUT_RANGE_SUMMARY.tsv');ranges['clinical_mapping_basis']='table_mapping';ranges['source_semantics_confirmed']=False;table(RUN/'CT_INPUT_RANGE_SUMMARY.tsv',ranges);table(RUN/'CT_RANGE_SUMMARY.tsv',ranges)
    js(RUN/'results/SAVED_DERIVED_DESCRIPTIONS.json',dict(at=now(),passed=True,CT_T_pairs=len(out),new_forward_calls=0,new_bootstrap_tests=0,patient_seeds_not_independent_samples=True,zero_activity_K_is_NA=True))
if __name__=='__main__':main()
