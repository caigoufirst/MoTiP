"""Independent readback of B aggregation and finite saved OS bootstrap replays."""
from common4 import *
from os_metrics import independent_library_comparison
def main():
    plans=read(SOURCE/'locks/QUERY_LOCK.json')['cases'];original=frame(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv');risks=frame(RUN/'CT_RISK_BLOCKS.tsv');pm=original.set_index(['patient_id','model_identity']).risk730.to_dict();rm=risks.set_index(['patient_id','state_id','model_identity']).risk730.to_dict();reference=frame(RUN/'PATIENT_B_CT_TABLE.tsv').set_index('patient_id');patient=[]
    for plan in plans:
        if not plan['AB_applicable']:continue
        pid=plan['patient_id'];vals={}
        for method,seeds in [('M19',[20261015,20261016,20261017]),('W',[None])]:
            scores=[]
            for seed in seeds:
                qs=[q for q in plan['tissue_aliases'] if q['method']==method and q['seed']==seed];assert len(qs)==5;attained=[]
                for q in qs:
                    delta=0 if q['state_id']=='original' else rm[(pid,q['state_id'],'CT/CLOSURE_FULL111/slot25')]-pm[(pid,'CT/CLOSURE_FULL111/slot25')]
                    if abs(delta)>=.001:attained.append(float(q['actual_fraction_S02']))
                scores.append(0. if not attained else 1-min(attained)/.025)
            vals[method]=float(np.mean(scores))
        delta=vals['M19']-vals['W'];assert abs(delta-reference.loc[pid,'D_B_CT_table'])<=1e-12;patient.append((pid,delta))
    patient=sorted(patient);a=np.array([r[1] for r in patient]);rng=np.random.default_rng(2026102202);index=rng.integers(0,len(a),(10000,len(a)));draw=a[index].mean(1);ci=np.quantile(draw,[.0125,.9875]);b=read(RUN/'results/B_PRIMARY_ESTIMATE.json');assert b['primary_family_size']==2 and b['n']==len(a)==239;assert max(abs(b['estimate']-a.mean()),abs(b['lower']-ci[0]),abs(b['upper']-ci[1]))<=1e-12
    OS=[];mapping={r['patient_id']:r for r in rows(RUN/'TABLE_BASED_MAPPING.tsv')};scenarios=read(RUN/'PLAN_CONFIG.json')['branches']['O']['scenarios'];pred=rows(EXT/'results/ORIGINAL_MODEL_PREDICTIONS.tsv')+rows(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv');pred={(r['patient_id'],r['model_identity']):r for r in pred};indices={};maxerr=0.
    for scenario,cfg in scenarios.items():
        for model in ['CT/CLOSURE_FULL111/slot25','CT/EXT16/slot25','T/CLOSURE_FULL111/slot25','T/EXT16/slot25']:
            folder=RUN/'datasets/OS'/scenario/model.replace('/','_');value=read(folder/'COMPLETE.json');assert value['status']=='completed' and value['source_semantics_confirmed'] is False
            ids=value['patient_ids'];assert len(ids)==cfg['n'] and sum(int(mapping[pid]['OS_event_recorded']) for pid in ids)==127
            time=np.array([float(mapping[pid][cfg['time_column']]) for pid in ids]);event=np.array([int(mapping[pid]['OS_event_recorded']) for pid in ids]);risk=np.array([float(pred[pid,model]['risk730']) for pid in ids])
            with np.load(folder/'BOOTSTRAP.npz') as z:
                assert list(z['patient_ids'])==ids and z['indices'].shape==(10000,len(ids));indices[(scenario,model)]=ah(z['indices']);examples=[]
                for k in [0,1,2,9999]:
                    ii=z['indices'][k];ref=independent_library_comparison(time[ii],event[ii],risk[ii]);error={}
                    for j,name in enumerate(z['metric_names']):
                        if str(name) not in ref:continue
                        r=ref[str(name)];actual=z['draws'][k,j]
                        if r['status']=='estimated':
                            assert np.isfinite(actual);err=abs(actual-r['value']);assert err<=1e-12;maxerr=max(maxerr,err);error[str(name)]=err
                        else:assert not np.isfinite(actual)
                    examples.append(dict(replicate=k,absolute_errors=error))
            OS.append(dict(scenario=scenario,model_identity=model,n=len(ids),events=127,saved_bootstrap_samples=examples,passed=True))
    for model in ['CT/CLOSURE_FULL111/slot25','CT/EXT16/slot25','T/CLOSURE_FULL111/slot25','T/EXT16/slot25']:assert len({indices[s,model] for s in ['O0','O2','O3']})==1
    for scenario in scenarios:assert len({v for (s,m),v in indices.items() if s==scenario})==1
    source=read(RUN/'SOURCE_HASHES.json')
    for r in source['files']:assert sha(r['path'])==r['sha256'],r['path']
    lock=read(RUN/'ANALYSIS_LOCK.json')
    for n,h in lock['core_code_sha256'].items():assert sha(RUN/'code'/n)==h,n
    result=dict(at=now(),passed=True,B_independent_patients=239,B_independent_CI=dict(estimate=float(a.mean()),lower=float(ci[0]),upper=float(ci[1]),confidence=.975,seed=2026102202,replicates=10000),B_reconstructed_from_original_and_edited_risks=True,OS_16_fixed_groups=OS,OS_saved_reference_checks=16*4*3,OS_max_absolute_error=maxerr,O0_O2_O3_same_patient_indices=True,same_indices_across_models=True,new_model_calls=0,source_semantics_confirmed=False,old_sources_and_core_code_hashes_unchanged=True)
    js(RUN/'results/INDEPENDENT_STATISTICS_ACCEPTANCE.json',result);return result
if __name__=='__main__':main()
