"""Clinical-fixed and whole-input CT ledger checks using existing predictions."""
from ct_engine import *
def main():
    root=SOURCE/'historical_runtime';case=read(root/'locks/OPT1_ENGINEERING_LOCK.json')['cases'][0];m=read(case['manifest']);ds=schema(m['clinical'],m['physical_support']['support_pixels']);ranges=load(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl');checks=[]
    for rep in ['CLOSURE_FULL111','EXT16']:
        identity='CT/'+rep+'/slot25';b=ds.bundles[(25,'CT',rep)];f0=load(root/'datasets/engineering'/case['patient_id']/'restore/features.pkl.gz');p0=load(root/'datasets/engineering'/case['patient_id']/'restore'/('prediction_'+identity.replace('/','_')+'.pkl'));p1=load(root/'datasets/engineering'/case['patient_id']/'old_mask'/('prediction_'+identity.replace('/','_')+'.pkl'))
        raw,z,cl=clinical_state(ds,b);direct=float(z@cl['model'].coef_+logbaseline(cl['baseline'])[-1]);assert abs(direct-float(np.asarray(p0['bone']['clinical_fixed']).ravel()[0]))<=1e-10
        block,coordinates,error=attribution(ds,b,p0,p1,'G_C02_BC_CP' if rep=='EXT16' else 'G_TRI_REGISTERED');assert block['clinical_fixed']==0 and error<=1e-10
        cc,summary=audit(identity,range_prediction(p0,z),range_prediction(p1,z),ranges,'historical_saved_mask',case['patient_id']);assert any(c['component']=='clinical_standardized' for c in ranges[identity])
        assert np.array_equal(z,clinical_state(ds,b)[1]);assert feature_hash(f0)==feature_hash(load(root/'datasets/engineering'/case['patient_id']/'restore/features.pkl.gz'))
        checks.append(dict(model_identity=identity,clinical_fixed_delta=0.,clinical_component_error=abs(direct-float(np.asarray(p0['bone']['clinical_fixed']).ravel()[0])),complete_block_ledger_error=error,range_dimensions=summary['full_input_dimensions'],clinical_coordinates_included=True,zero_edit_input_hash_exact=True,new_forwards=0))
    js(RUN/'results/CT_LEDGER_RANGE_ACCEPTANCE.json',dict(at=now(),passed=True,checks=checks,external_CT_science_executed=False,new_forwards=0))
    print('PASS: full CT block ledger, clinical_fixed and CT-specific input ranges.',flush=True)
if __name__=='__main__':main()
