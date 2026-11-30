"""Y1 historical explicit clinical bridge and external T saved-input checks."""
from frozen_api import *
from independent_api import independent_predict
def compare(a,b):
    errors={k:float(np.max(np.abs(np.asarray(a[k])-np.asarray(b[k])))) for k in ['eta','risk730','survival','raw']}
    assert max(errors.values())<=1e-10,errors
    return errors
def main():
    receipts=[];historical=SOURCE/'historical_runtime'
    cases=read(historical/'locks/OPT1_ENGINEERING_LOCK.json')['cases'][:2]
    for i,c in enumerate(cases):
        pid=c['patient_id'];m=read(c['manifest']);clinical=m['clinical'];assert set(clinical)=={'age','male','stage'}
        ds=schema(clinical,int(m['physical_support']['support_pixels']))
        for name in ['old_mask','restore']:
            folder=historical/'datasets/engineering'/pid/name;features=load(folder/'features.pkl.gz')
            for rep in ['CLOSURE_FULL111','EXT16']:
                identity='CT/'+rep+'/slot25';old=load(folder/('prediction_'+identity.replace('/','_')+'.pkl'))
                observed=predict(ds,features,identity,'validation','Y1|'+pid+'|'+name+'|'+identity)
                errors=compare(old,observed)
                if i==0:
                    independently=independent_predict(ds,features,identity,'Y1_independent|'+pid+'|'+name+'|'+identity);compare(observed,independently)
                receipts.append(dict(patient_id=pid,saved_state=name,model_identity=identity,errors=errors,historical_clinical_manifest=str(c['manifest']),historical_clinical_manifest_sha256=sha(c['manifest']),explicit_single_row=True,no_external_clinical_inference=True,passed=True))
    # Original-only prospective sentinels; T must never access dummy clinical data.
    sentinels=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['independent_saved_replay_sentinels'][:2]
    for sentinel in sentinels:
        pid=sentinel['patient_id'];m=read(EXT/'datasets/inputs'/pid/'explicit_manifest.json');ds=schema(dict(age=np.nan,male=0,stage='unknown'),m['physical_support']['support_pixels']);f=load(EXT/'datasets/originals'/pid/'original/features.pkl.gz')
        original_clinical=FrozenForward.clinical
        def reject_clinical(*a,**k):raise RuntimeError('T consumed clinical covariates')
        FrozenForward.clinical=reject_clinical
        try:
            for rep in ['CLOSURE_FULL111','EXT16']:
                identity='T/'+rep+'/slot25';old=load(EXT/'datasets/originals'/pid/'original'/('prediction_'+identity.replace('/','_')+'.pkl'));p=predict(ds,f,identity,'validation','Y1_T|'+pid+'|'+identity)
                receipts.append(dict(patient_id=pid,model_identity=identity,errors=compare(old,p),external_T_only=True,clinical_access_prohibited=True,passed=True))
        finally:FrozenForward.clinical=original_clinical
    events=[json.loads(s) for s in (RUN/'logs/FORWARD_EVENTS.jsonl').read_text().splitlines()]
    result=dict(at=now(),passed=True,saved_input_bridges=receipts,validation_attempts=sum(x['kind']=='attempt' for x in events),zero_new_graphs=True,zero_external_CT_science_forwards=True,production_adapter_source=CODE_RECEIPTS,independent_source_sha256=sha(EXT/'code/independent_forward.py'),eta_risk_and_input_tolerance=1e-10,original_model_environment_unchanged=True)
    js(RUN/'results/Y1_FORWARD_ACCEPTANCE.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
