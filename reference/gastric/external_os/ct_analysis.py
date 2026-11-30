"""Fixed M19/W aggregation and registered structural contrasts on saved CT."""
from common4 import *
SEEDS=[20261015,20261016,20261017]
def path_score(queries,delta_risk):
    if any(q['state_id']!='original' and q['state_id'] not in delta_risk for q in queries):return dict(status='NA_technical_missing_query',E=np.nan,hit=None,a_star=np.nan)
    values=[dict(q,delta=0. if q['state_id']=='original' else delta_risk[q['state_id']]) for q in queries]
    hit=[q for q in values if abs(q['delta'])>=.001]
    best=min(hit,key=lambda q:(q['actual_fraction_S02'],q['q'])) if hit else None
    return dict(status='complete',E=1-best['actual_fraction_S02']/.025 if best else 0.,hit=bool(best),a_star=best['actual_fraction_S02'] if best else np.nan,selected_state=best['state_id'] if best else None,no_action_path=all(q['state_id']=='original' for q in queries))
def primary(plan,response):
    paths=[]
    for method,seeds in [('M19',SEEDS),('W',[None])]:
        for seed in seeds:
            qs=sorted([q for q in plan['tissue_aliases'] if q['method']==method and q['seed']==seed],key=lambda q:q['q']);assert len(qs)==5
            paths.append(dict(method=method,seed=seed,**path_score(qs,response)))
    good=all(p['status']=='complete' for p in paths);mm=[p['E'] for p in paths if p['method']=='M19'];w=next(p for p in paths if p['method']=='W')
    return dict(patient_id=plan['patient_id'],status='complete' if good else 'NA_technical_missing_query',E_M_seed_mean=float(np.mean(mm)) if good else np.nan,E_W=w['E'],D_B_CT=float(np.mean(mm)-w['E']) if good else np.nan),paths
def interval(values,ids,name,confidence=.975):
    a=np.asarray(values,float);ids=np.asarray(ids,str);good=np.isfinite(a);a=a[good];ids=ids[good];order=np.argsort(ids);a=a[order];ids=ids[order]
    if not len(a):return dict(endpoint=name,n=0,status='NA_no_complete_pairs',estimate=None,lower=None,upper=None,confidence=confidence)
    rng=np.random.default_rng(2026102202);indices=np.empty((10000,len(a)),np.int32);draws=np.empty(10000)
    for start in range(0,10000,1000):
        ii=rng.integers(0,len(a),(min(1000,10000-start),len(a)));indices[start:start+len(ii)]=ii;draws[start:start+len(ii)]=a[ii].mean(1)
    tail=(1-confidence)/2;lo,hi=np.quantile(draws,[tail,1-tail]);np.savez_compressed(RUN/'datasets'/('CT_BOOTSTRAP_'+name.replace('/','_')+'.npz'),patient_ids=ids,values=a,indices=indices,draws=draws)
    return dict(endpoint=name,n=len(a),status='estimated' if len(a)>=20 else 'descriptive_below_minimum20',estimate=float(a.mean()),lower=float(lo),upper=float(hi),confidence=confidence,replicates=10000,seed=2026102202)
def validate_aggregation():
    plans=read(SOURCE/'locks/QUERY_LOCK.json')['cases'];curves=frame(EXT/'results/AREA_RISK_CURVES.parquet');reference=frame(EXT/'results/PATIENT_B_T_SENSITIVITY.tsv').set_index('patient_id');out=[]
    for p in plans:
        if not p['AB_applicable']:continue
        d=curves[curves.patient_id.eq(p['patient_id'])];response=dict(zip(d.state_id,d.delta_risk730));v,_=primary(p,response);assert v['status']=='complete'
        err=abs(v['D_B_CT']-reference.loc[p['patient_id'],'D_B_T']);assert err<=1e-12;out.append((p['patient_id'],v['D_B_CT'],err))
    b=interval([r[1] for r in out],[r[0] for r in out],'aggregation_validation_T_reference')
    expected=next(r for r in read(EXT/'results/ANALYSIS_COMPLETE.json')['endpoints'] if r['endpoint']=='D_B_T_sensitivity')
    assert max(abs(b[k]-expected[k]) for k in ['estimate','lower','upper'])<=1e-12
    # Empty/no-action and missing queries remain distinct from success.
    absent=[dict(state_id='original',q=q,actual_fraction_S02=0) for q in [.001,.0025,.005,.01,.025]]
    assert path_score(absent,{})['E']==0 and path_score(absent,{})['no_action_path']
    assert path_score([dict(state_id='missing',q=.001,actual_fraction_S02=.0005)],{})['status']=='NA_technical_missing_query'
    assert path_score([dict(state_id='x',q=.005,actual_fraction_S02=.003)],{'x':.001})['E']==1-.003/.025
    js(RUN/'results/CT_AGGREGATION_UNIT_ACCEPTANCE.json',dict(at=now(),passed=True,existing_T_patient_aggregations_matched=len(out),max_patient_error=max(r[2] for r in out),bootstrap_CI_matches_frozen_T_reference=True,primary_threshold_probability=.001,primary_seed=2026102202,replicates=10000,technical_missing_is_NA=True,no_action_score_zero=True,new_model_calls=0,A_results_recomputed=False))
def main():
    plans=read(SOURCE/'locks/QUERY_LOCK.json')['cases'];gate=read(RUN/'BRANCH_ADMISSION.json')['CT'];risk=frame(RUN/'CT_RISK_BLOCKS.tsv');patients=[];paths=[];structures=[];four=[];m2=[]
    if gate['status']=='admitted':
        ranges=rows(RUN/'CT_RANGE_SUMMARY.tsv');range_map={(r['patient_id'],r['mask_id'],r['model_identity']):r for r in ranges}
        for p in plans:
            if not p['AB_applicable']:continue
            if p['patient_id'] not in gate['patients_admitted']:patients.append(dict(patient_id=p['patient_id'],status='pending_or_invalid_CT_mapping',D_B_CT=np.nan));continue
            d=risk[risk.patient_id.eq(p['patient_id'])&risk.model_identity.eq('CT/CLOSURE_FULL111/slot25')];response=dict(zip(d.state_id,d.delta_risk730_pp/100));v,pp=primary(p,response)
            required={q['state_id'] for q in p['tissue_aliases']};v['all_original_and_queries_within']=all(range_map.get((p['patient_id'],sid,'CT/CLOSURE_FULL111/slot25'),{}).get('both_before_after_within_range') in [True,'True'] for sid in required|{'original'})
            patients.append(v);paths += [dict(patient_id=p['patient_id'],**x) for x in pp]
    else:patients=[dict(patient_id=p['patient_id'],status='pending_source_semantics',D_B_CT=np.nan,E_M_seed_mean=np.nan,E_W=np.nan) for p in plans if p['AB_applicable']]
    table(RUN/'PATIENT_B_CT.tsv',patients);table(RUN/'results/CT_EFFICIENCY_PATHS.tsv',paths,columns=None if paths else ['patient_id','method','seed','status','E','a_star'])
    # Structure/M1/M2 routing is independently validated by mechanism_adapter;
    # clinical admission activates it without any extra graph or query.
    from mechanism_adapter import run_registered_structures
    structures,m2=run_registered_structures(plans,gate)
    table(RUN/'CT_STRUCTURE_RESPONSES.tsv',structures,columns=None if structures else ['patient_id','task','model_identity','status','delta_eta','delta_risk730_pp'])
    table(RUN/'CT_M1_M2.tsv',m2,columns=None if m2 else ['patient_id','task','status','K','I_eta'])
    old_physical=rows(EXT/'results/RISK_BLOCKS.tsv');old_input=rows(EXT/'results/C02_C03_INPUT_RESPONSES.tsv')
    lookup={(r['patient_id'],r['state_id'],r['model_identity']):r for r in old_physical}
    comparison=[]
    for r in rows(RUN/'CT_RISK_BLOCKS.tsv'):
        tid=r['model_identity'].replace('CT/','T/',1);old=lookup.get((r['patient_id'],r['state_id'],tid))
        if old is None:old=next((v for v in old_input if v['patient_id']==r['patient_id'] and v['model_identity']==tid and r['state_id'].endswith(v['operation_id'])),None)
        assert old is not None
        complete=r['status']=='complete';ct=float(r['delta_risk730_pp']) if complete else None;tv=float(old['delta_risk730_pp'])
        comparison.append(dict(patient_id=r['patient_id'],state_id=r['state_id'],CT_model=r['model_identity'],T_model=tid,input_hash=r['input_hash'],same_saved_input=True,CT_delta_risk_pp=ct,T_delta_risk_pp=tv,CT_minus_T_risk_pp=ct-tv if complete else None,status='descriptive_same_input' if complete else r['status'],interpretation='full_model_difference_not_isolated_clinical_effect'))
    table(RUN/'results/CT_T_SAME_INPUT_DESCRIPTIVE.tsv',comparison)
    if gate['status']=='admitted':b=interval([v.get('D_B_CT',np.nan) for v in patients],[v['patient_id'] for v in patients],'D_B_CT')
    else:b=dict(endpoint='D_B_CT',status='pending_source_semantics',n=0,estimate=None,lower=None,upper=None,confidence=.975,primary_family_size=2)
    js(RUN/'results/CT_PRIMARY_ESTIMATE.json',b)
    endpoints=[b]
    if gate['status']=='admitted':
        within=[p for p in patients if p.get('all_original_and_queries_within')];endpoints.append(interval([p['D_B_CT'] for p in within],[p['patient_id'] for p in within],'D_B_CT_common_training_marginal_range',.95))
        d=pd.DataFrame(structures);complete=d[d.status.eq('complete')] if len(d) else d
        if len(complete):
            for task,g in complete.groupby('task'):
                measures=['E_CC','E_CP','I_eta','I_risk_pp'] if task=='four_state' else ['delta_eta','delta_risk730_pp']
                for measure in measures:endpoints.append(interval(g[measure],g.patient_id,task+'_'+measure,.95))
            for left,right,label in [('CP02_BC','CP03_BC','C02_minus_C03_common_k'),('G_C02_BC_CP/target','G_C02_BC_CP/matched','C02_target_minus_anchor'),('G_TRI_PCC_OPEN','G_TRI_PCP_OPEN','PCC_minus_PCP_common_holder'),('G_TRI_PCP_OPEN','G_TRI_PPP_OPEN','PCP_minus_PPP_common_holder'),('G_TRI_PCC_OPEN','G_TRI_PPP_OPEN','PCC_minus_PPP_common_holder')]:
                both=complete[complete.task.isin([left,right])]
                for measure in ['delta_eta','delta_risk730_pp']:
                    pp=both.pivot(index='patient_id',columns='task',values=measure)
                    if left in pp and right in pp:
                        pp=pp.dropna(subset=[left,right]);endpoints.append(interval(pp[left]-pp[right],pp.index,label+'_'+measure,.95))
    table(RUN/'results/CT_ENDPOINT_ESTIMATES.tsv',endpoints)
    js(RUN/'results/CT_SCIENTIFIC_SUPPORT.json',dict(at=now(),primary_family_size=2,D_B_CT_supported=bool(b['n']>=20 and b['lower'] is not None and b['lower']>0),CT_executed=gate['status']=='admitted',A_only_read_only_reference=True,tool_comparison_not_pure_location_attribution=True,clinical_causality_claimed=False))
    stage('Y3','registered_CT_analyses_complete' if gate['status']=='admitted' else 'CT_analysis_prepared_pending_source_semantics',primary=b,primary_family_size=2,A_read_only_source=str(EXT/'results/ENDPOINT_ESTIMATES.tsv'),T_not_promoted_to_CT=True,new_queries=0)
if __name__=='__main__':main()
