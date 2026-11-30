"""Locked co-primary analyses. Simulation truth and survival-model evidence stay separate."""
from common import *
from recover_only import recover
from oracle_interface import responses as oracle_responses,score_answers
from engine import verify_code_lock

PRIMARY='CT/CLOSURE_FULL111/slot25'
SEEDS=[20261015,20261016,20261017]
FAMILY=['abundance','low_order','structure','mixed','null']

def bootstrap_weights(patients):
    seed=2026101921;B=10000;n=len(patients);sources=sorted(patients.source_id.unique());m=len(sources)
    rng=np.random.default_rng(seed)
    patient_indices=rng.integers(0,n,size=(B,n));source_indices=rng.integers(0,m,size=(B,m))
    wp=np.zeros((B,n),int)
    for j in range(B):wp[j]=np.bincount(patient_indices[j],minlength=n)
    sc=np.array([np.bincount(row,minlength=m) for row in source_indices])
    col=np.array([sources.index(s) for s in patients.source_id]);wc=sc[:,col]
    np.savez_compressed(RUN/'inputs/bootstrap_draws.npz',patient_indices=patient_indices,source_indices=source_indices,patient_weights=wp,cluster_patient_weights=wc,patient_ids=patients.patient_id.to_numpy(str),sources=np.array(sources))
    return wp,wc

def estimates(values,wp,wc,endpoint):
    v=np.asarray(values,float);point=float(v.mean());records=[]
    for name,w in [('paired_patient',wp),('paired_source_cluster',wc)]:
        draws=(w@v)/w.sum(axis=1);lo,hi=np.quantile(draws,[.0125,.9875])
        records.append(dict(endpoint=endpoint,bootstrap=name,estimate=point,lower=float(lo),upper=float(hi),
            confidence=.975,replicates=10000,seed=2026101921,n_patients=len(v)))
    return records

def identify(patients,factor_table,query_lock):
    teachers=frame(RUN/'protocol/TEACHERS.tsv',keep_default_na=False)
    assert set(teachers.family)==set(FAMILY) and len(teachers)==15
    coeff=teachers[['bA','bL','bT']].to_numpy(float)
    scales=np.array([f['scale'] for f in read(OUT/'FACTOR_SCALE_LOCK.json')['factors']],float)
    assert len(scales)==3 and np.all(scales>0)
    queries={r['patient_id']:r for r in query_lock['cases']};details=[];patient_results=[];solver=[]
    for r in patients.itertuples():
        factors=factor_table[factor_table.patient_id.eq(r.patient_id)].set_index('mask_id')
        baseline=factors.loc['baseline',['A','L','T']].to_numpy(float)
        for method,key in [('M-ID','M_ID'),('W-ID','W_ID')]:
            rows=[];state_ids=[];seen=set();query_aliases=[]
            for query in queries[r.patient_id][key]:
                mid=query.get('mask_id');active=bool(mid and mid not in seen)
                if active:
                    seen.add(mid);value=factors.loc[mid,['A','L','T']].to_numpy(float)
                    delta=(value-baseline)/scales
                    # Exact baseline states carry no information and are not counted as independent rows.
                    if np.any(delta!=0):rows.append(delta);state_ids.append(mid)
                query_aliases.append(dict(mask_id=mid,used_unique_physical_state=mid in state_ids,status=query['status']))
            X=np.asarray(rows,float).reshape(-1,3)
            y=oracle_responses(X,coeff)
            # This call receives only numeric matrices. No teacher IDs, families or coefficients.
            recovered=recover(X,y)
            scores=score_answers(recovered['answers'],coeff,teachers.family.to_numpy(str))
            result=scores['score_all_factors'];fpr=scores['false_structure_claim_rate']
            folder=RUN/'datasets/identification'/r.patient_id;folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/(method+'.npz'),X=X,y=y,beta=recovered['beta'],answers=recovered['answers'],
                singular_values=recovered['singular_values'],coordinate_projection_residuals=recovered['coordinate_projection_residuals'],
                residual_norm=recovered['residual_norm'],state_ids=np.array(state_ids,str))
            for j,t in enumerate(teachers.itertuples()):
                for k,name in enumerate(['A','L','T']):
                    ans=recovered['answers'][k,j];truth=int(np.sign(coeff[j,k]))
                    details.append(dict(patient_id=r.patient_id,source_id=r.source_id,method=method,teacher_id=t.teacher_id,family=t.family,factor=name,
                        known_simulation_truth=truth,answer=None if np.isnan(ans) else int(ans),correct=bool(ans==truth),
                        identifiable=bool(recovered['identifiable'][k]),estimated_coefficient=float(recovered['beta'][k,j]),
                        true_coefficient=.01*coeff[j,k],response_residual_norm=float(recovered['residual_norm'][j]),
                        evidence_kind='prespecified_simulation_on_actual_graph_states_not_biological_truth'))
            solver.append(dict(patient_id=r.patient_id,source_id=r.source_id,method=method,rank=recovered['rank'],
                singular_values_json=json.dumps(recovered['singular_values'].tolist()),condition_number=recovered['condition_number'],
                retained_spectrum_condition_number=recovered['retained_spectrum_condition_number'],
                coordinate_residuals_json=json.dumps(recovered['coordinate_projection_residuals'].tolist()),
                A_identifiable=bool(recovered['identifiable'][0]),L_identifiable=bool(recovered['identifiable'][1]),T_identifiable=bool(recovered['identifiable'][2]),
                actual_unique_nonbaseline_information_states=len(state_ids),logical_query_budget=5,
                nonidentifiable_reason_json=json.dumps(recovered['nonidentifiable_reason']),max_residual=float(recovered['residual_norm'].max(initial=0))))
            row=dict(patient_id=r.patient_id,source_id=r.source_id,method=method,S_A=float(result[2]),false_structure_claim_rate=fpr,
                structure_answer_coverage=float(recovered['identifiable'][2]),
                structure_conditional_accuracy=float(result[2]) if recovered['identifiable'][2] else np.nan,
                A_correctness=float(result[0]),L_correctness=float(result[1]),T_correctness=float(result[2]))
            row.update({'T_accuracy_'+f:float(scores['family_correctness'][f][2]) for f in FAMILY})
            patient_results.append(row)
    save('IDENTIFICATION_RESULTS.parquet',details);save('IDENTIFICATION_SOLVERS.tsv',solver)
    d=save('IDENTIFICATION_PATIENTS.tsv',patient_results)
    assert len(solver)==2*len(patients) and len(solver)<=130
    assert len(solver)*15<=1950
    return d

def efficiency(patients,response):
    records=[];curves=[];direction=[]
    variants=[('risk730_abs_0.05pp','delta_risk730',.0005,'absolute'),('risk730_abs_0.1pp','delta_risk730',.001,'absolute'),
              ('risk730_abs_0.2pp','delta_risk730',.002,'absolute'),('eta_abs_0.005','delta_eta',.005,'absolute'),
              ('risk730_decrease_only_0.1pp','delta_risk730',.001,'decrease_only')]
    for r in patients.itertuples():
        plan=read(RUN/'datasets/design'/(r.patient_id+'.json'))
        for model in response.model_identity.unique():
            resp=response[response.patient_id.eq(r.patient_id)&response.model_identity.eq(model)].set_index('mask_id')
            for arm,seeds in [('M19',SEEDS),('W',[None]),('Mnext',[SEEDS[0]])]:
                for seed in seeds:
                    path=[a for a in plan['aliases'] if a['arm']==arm and a['seed']==seed]
                    assert len(path)==5
                    path=sorted(path,key=lambda a:a['q']);observed=[]
                    for a in path:
                        rr=resp.loc[a['mask_id']];assert rr.kind=='tissue'
                        observed.append((a,rr))
                        curves.append(dict(patient_id=r.patient_id,source_id=r.source_id,model_identity=model,arm=arm,seed=seed,q=a['q'],
                            mask_id=a['mask_id'],status=a['status'],actual_fraction_S02=a['q_actual_S02'],actual_area_mm2=a['changed_pixels']*.25/1e6,
                            delta_risk730=float(rr.delta_risk730),delta_risk730_pp=float(rr.delta_risk730_pp),delta_eta=float(rr.delta_eta),
                            before_any_outside=bool(rr.before_any_outside),after_any_outside=bool(rr.after_any_outside),newly_any_outside=bool(rr.newly_any_outside),
                            primary_hit=abs(rr.delta_risk730)>=.001,risk_direction='increase' if rr.delta_risk730>0 else 'decrease' if rr.delta_risk730<0 else 'zero'))
                    for variant,column,threshold,mode in variants:
                        hit=[(a,z) for a,z in observed if (abs(float(z[column]))>=threshold if mode=='absolute' else float(z[column])<=-threshold)]
                        if hit:
                            a,z=min(hit,key=lambda item:(item[0]['q_actual_S02'],item[0]['q']))
                            star=float(a['q_actual_S02']);S=1-star/.025
                            assert -.000000000001<=S<=1
                            row=dict(a_star=star,a_star_area_mm2=a['changed_pixels']*.25/1e6,score=S,selected_mask_id=a['mask_id'],
                                selected_delta_risk730_pp=float(z.delta_risk730_pp),selected_delta_eta=float(z.delta_eta),
                                selected_state_outside=bool(z.before_any_outside or z.after_any_outside),
                                selected_newly_outside=bool(z.newly_any_outside),selected_newly_outside_absolute_contribution_share=float(z.newly_outside_absolute_contribution_share),
                                direction='increase' if z.delta_risk730>0 else 'decrease' if z.delta_risk730<0 else 'zero')
                        else:row=dict(a_star=np.nan,a_star_area_mm2=np.nan,score=0.,selected_mask_id=None,selected_delta_risk730_pp=np.nan,selected_delta_eta=np.nan,selected_state_outside=None,
                            selected_newly_outside=None,selected_newly_outside_absolute_contribution_share=np.nan,direction='budget_limited_nonattainment')
                        last=observed[-1][1]
                        last_hit=abs(float(last[column]))>=threshold if mode=='absolute' else float(last[column])<=-threshold
                        records.append(dict(patient_id=r.patient_id,source_id=r.source_id,model_identity=model,arm=arm,seed=seed,
                            endpoint=variant,hit_within_qmax=bool(hit),hit_at_max_query=bool(last_hit),query_opportunities=5,
                            no_action_entire_path=all(a['status']=='no_action_within_budget' for a,z in observed),
                            all_five_states_and_original_within_range=all(not(z.before_any_outside or z.after_any_outside) for a,z in observed),**row))
    d=save('EFFICIENCY_RESULTS.parquet',records);save('AREA_RISK_CURVES.parquet',curves)
    return d

def manipulation_audit():
    index=frame(OUT/'STATE_INDEX.tsv');rows=[];cached={}
    def closed(path):
        d=frame(path,columns=['view','c','relation_code','type_numeric']);code=d.relation_code.to_numpy(int)
        use=(d.view.to_numpy()==2)&(d.c.to_numpy()>=0)&(code%3>0)&(code//3%3>0)&(code//9%3>0)
        return Counter(map(int,d.loc[use,'type_numeric']))
    for r in index.itertuples():
        if r.patient_id not in cached:cached[r.patient_id]=closed(RUN/'cache'/r.patient_id/'zero/loci.parquet')
        before=cached[r.patient_id];after=closed(r.loci);keys=set(before)|set(after)
        target=after[2323216]-before[2323216];l1=sum(abs(after[k]-before[k]) for k in keys)
        summary=Path(r.state_folder)/'transition_summary.parquet';turnover={}
        if summary.exists():
            d=frame(summary)
            for kind,q in d.groupby('kind'):
                turnover[kind+'_nonretained_records']=int(q.loc[~q.transition.eq('identity_retained'),'instances'].sum())
        rows.append(dict(mask_id=r.mask_id,patient_id=r.patient_id,kind=r.kind,target_before=before[2323216],target_after=after[2323216],
            signed_delta_N_target=target,all_closed_U_triangle_type_L1=l1,Q=abs(target)/l1 if l1 else 0.,
            audit_only_not_primary=True,net_zero_does_not_exclude_instance_turnover=True,**turnover))
    save('MANIPULATION_AUDIT.tsv',rows)

def main():
    assert read(OUT/'P3_COMPLETE.json')['passed'];verify_code_lock()
    eligible=read(OUT/'DESIGN_LOCK.json')['eligible_patients'];cases=frame(OUT/'actual_cases.tsv')
    patients=cases[cases.patient_id.isin(eligible)].copy().sort_values('row_index').reset_index(drop=True)
    assert len(patients)==len(eligible)
    factors=frame(OUT/'FACTORS.tsv');query=read(OUT/'QUERY_LOCK.json');risk=frame(OUT/'RISK_RESPONSES.parquet')
    manipulation_audit()
    assert not risk.duplicated(['mask_id','model_identity']).any()
    A=identify(patients,factors,query);B=efficiency(patients,risk)
    wp,wc=bootstrap_weights(patients);endpoints=[];paired=[]
    for r in patients.itertuples():
        a=A[A.patient_id.eq(r.patient_id)].set_index('method')
        b=B[B.patient_id.eq(r.patient_id)&B.model_identity.eq(PRIMARY)&B.endpoint.eq('risk730_abs_0.1pp')]
        M=b[b.arm.eq('M19')];W=b[b.arm.eq('W')];assert len(M)==3 and len(W)==1
        paired.append(dict(patient_id=r.patient_id,source_id=r.source_id,S_A_M=float(a.loc['M-ID','S_A']),S_A_W=float(a.loc['W-ID','S_A']),
            D_A=float(a.loc['M-ID','S_A']-a.loc['W-ID','S_A']),
            FPR_M=float(a.loc['M-ID','false_structure_claim_rate']),FPR_W=float(a.loc['W-ID','false_structure_claim_rate']),
            FPR_difference=float(a.loc['M-ID','false_structure_claim_rate']-a.loc['W-ID','false_structure_claim_rate']),
            S_B_M_seed_mean=float(M.score.mean()),S_B_W=float(W.score.iloc[0]),D_B=float(M.score.mean()-W.score.iloc[0]),
            M_hit_rate_seed_mean=float(M.hit_within_qmax.mean()),W_hit=bool(W.hit_within_qmax.iloc[0]),
            M_max_query_hit_rate_seed_mean=float(M.hit_at_max_query.mean()),W_max_query_hit=bool(W.hit_at_max_query.iloc[0]),
            all_primary_queries_within_training_range=bool(M.all_five_states_and_original_within_range.all() and W.all_five_states_and_original_within_range.all())))
    pairs=save('PATIENT_ENDPOINTS.tsv',paired)
    for name in ['D_A','FPR_difference','D_B']:endpoints+=estimates(pairs[name],wp,wc,name)
    estimate=save('PRIMARY_ESTIMATES.tsv',endpoints)
    sensitivity=[];categories=[];bridges=[]
    for (model,endpoint),d in B.groupby(['model_identity','endpoint'],sort=True):
        values=[]
        for r in patients.itertuples():
            q=d[d.patient_id.eq(r.patient_id)];m=q[q.arm.eq('M19')];w=q[q.arm.eq('W')];n=q[q.arm.eq('Mnext')]
            values.append(float(m.score.mean()-w.score.iloc[0]))
            if endpoint=='risk730_abs_0.1pp':
                for seed in SEEDS:
                    mm=m[m.seed.eq(seed)].iloc[0];ww=w.iloc[0]
                    category='both_hit' if mm.hit_within_qmax and ww.hit_within_qmax else 'M_only' if mm.hit_within_qmax else 'W_only' if ww.hit_within_qmax else 'neither_hit'
                    categories.append(dict(patient_id=r.patient_id,source_id=r.source_id,model_identity=model,seed=seed,category=category,
                        M_hit=bool(mm.hit_within_qmax),W_hit=bool(ww.hit_within_qmax),M_a_star=mm.a_star,W_a_star=ww.a_star))
                first=m[m.seed.eq(SEEDS[0])].iloc[0];nn=n.iloc[0]
                bridges.append(dict(patient_id=r.patient_id,source_id=r.source_id,model_identity=model,seed=SEEDS[0],
                    S_M19=first.score,S_Mnext=nn.score,difference=first.score-nn.score,M19_hit=bool(first.hit_within_qmax),Mnext_hit=bool(nn.hit_within_qmax),
                    scope='same_locations_first_seed_recipient_bridge_only'))
        for row in estimates(values,wp,wc,'D_B'):
            sensitivity.append(dict(model_identity=model,sensitivity_endpoint=endpoint,primary=(model==PRIMARY and endpoint=='risk730_abs_0.1pp'),**row))
    save('EFFICIENCY_SENSITIVITY.tsv',sensitivity);category=save('PAIRED_HIT_CATEGORIES.tsv',categories);save('RECIPIENT_BRIDGE.tsv',bridges)
    full_categories=pd.MultiIndex.from_product([sorted(category.model_identity.unique()),SEEDS,['both_hit','M_only','W_only','neither_hit']],names=['model_identity','seed','category'])
    save('PAIRED_HIT_COUNTS.tsv',category.groupby(['model_identity','seed','category']).size().reindex(full_categories,fill_value=0).reset_index(name='patients'))
    source=[];loso=[]
    for name in ['D_A','D_B','FPR_difference']:
        for s,d in pairs.groupby('source_id'):source.append(dict(endpoint=name,source_id=s,n_patients=len(d),mean=float(d[name].mean())))
        for s in sorted(pairs.source_id.unique()):
            d=pairs[~pairs.source_id.eq(s)];loso.append(dict(endpoint=name,omitted_source=s,n_patients=len(d),n_sources=d.source_id.nunique(),mean=float(d[name].mean())))
    save('SOURCE_RESULTS.tsv',source);save('LEAVE_ONE_SOURCE_OUT.tsv',loso)
    common=pairs[pairs.all_primary_queries_within_training_range]
    js(OUT/'RANGE_SENSITIVITY.json',dict(n_common_patients=len(common),status='estimable_descriptive' if len(common) else 'NA_empty_full_input_common_range_subset',
        D_B=float(common.D_B.mean()) if len(common) else None,selection_rule='all_original_and_all_queried_M19_three_seeds_and_W_states_within_frozen_training_marginal_ranges',
        no_clipping=True,no_range_based_mask_reselection=True))
    support=len(pairs)>=20 and pairs.source_id.nunique()>=3
    def bounds(name):return estimate[estimate.endpoint.eq(name)]
    A_support=bool(support and (bounds('D_A').lower>0).all() and (bounds('FPR_difference').upper<=.05).all())
    B_support=bool(support and (bounds('D_B').lower>0).all())
    primary=B[B.model_identity.eq(PRIMARY)&B.endpoint.eq('risk730_abs_0.1pp')&B.arm.isin(['M19','W'])]
    hits=primary[primary.hit_within_qmax]
    outside_share=float(hits.selected_state_outside.astype(bool).mean()) if len(hits) else None
    weighted_score_mass=primary.score.to_numpy(float)*np.where(primary.arm.eq('M19'),1/3,1.)
    outside_mask=primary.selected_state_outside.fillna(False).to_numpy(bool)
    outside_score_share=float(weighted_score_mass[outside_mask].sum()/weighted_score_mass.sum()) if weighted_score_mass.sum()>0 else None
    claims=dict(at=now(),identification_benchmark_complete=True,risk_efficiency_complete=True,
        identification_advantage_supported=A_support,risk_efficiency_advantage_supported=B_support,
        independent_acceptance_pending=True,primary_patients=len(pairs),primary_sources=int(pairs.source_id.nunique()),minimum_support_gate=bool(support),
        independent_external_confirmation=False,new_survival_fits=0,new_representation_fits=0,new_G_R_fits=0,
        identification_scope='prespecified_noiseless_A_L_T_simulation_on_real_graphs_not_biological_mechanism_truth',
        efficiency_scope='observed_discrete_tissue_edit_area_for_absolute_frozen_model_risk_change_not_clinical_benefit',
        fraction_selected_hit_states_outside_training_ranges=outside_share,
        method_weighted_success_score_mass_outside_training_ranges=outside_score_share,
        real_model_scope='extrapolative_computational_response' if len(hits) and hits.selected_state_outside.astype(bool).any() else 'conditional_frozen_model_response',
        robust_tissue_explanation_established=False,
        pure_location_advantage_established=False,recipient_bridge_all_three_seeds=False,
        few_source_cluster_warning=f'{pairs.source_id.nunique()} eligible sources; original candidate cohort has 5 sources',stop_after='P5')
    js(OUT/'CLAIM_MATRIX.json',claims)
    js(OUT/'P4_COMPLETE.json',dict(passed=True,at=now(),primary_patients=len(pairs),SVD_systems=2*len(pairs),known_rule_recoveries=30*len(pairs),
        benchmark_noise=0,model_refits=0,advantages=dict(A=A_support,B=B_support),independent_acceptance_pending=True))
    say('P4_COMPLETE',patients=len(pairs),identification_advantage=A_support,risk_efficiency_advantage=B_support)

if __name__=='__main__':main()
