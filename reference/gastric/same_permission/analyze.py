"""R4 paired patient analysis. Seeds/rules/prefixes never expand patient n."""
from core import *
METRICS=['S_A','structure_answer_coverage','false_structure_claim_rate','A_correctness','L_correctness','T_correctness']

def draws_for(patients,comparison):
    n=len(patients);sources=sorted(patients.source_id.unique());m=len(sources);B=10000
    if n==0:return None
    rng=np.random.default_rng(CFG['statistics']['bootstrap_seed']);ip=rng.integers(0,n,size=(B,n));ic=rng.integers(0,m,size=(B,m))
    wp=np.array([np.bincount(r,minlength=n) for r in ip]);sc=np.array([np.bincount(r,minlength=m) for r in ic]);col=np.array([sources.index(s) for s in patients.source_id]);wc=sc[:,col]
    dest=RUN/'datasets'/('BOOTSTRAP_'+comparison+'.npz');np.savez_compressed(dest,patient_indices=ip,source_indices=ic,patient_weights=wp,
        cluster_patient_weights=wc,patient_ids=patients.patient_id.to_numpy(str),patient_source_indices=col,sources=np.array(sources))
    return wp,wc

def summarize_diff(v,weights,n,sources,comparison,metric):
    if n==0:return [dict(comparison=comparison,metric=metric,bootstrap=k,estimate=np.nan,lower=np.nan,upper=np.nan,n_patients=0,n_sources=0,status='NA_empty_locked_population') for k in ['paired_patient','paired_source_cluster']]
    ans=[]
    for kind,w in zip(['paired_patient','paired_source_cluster'],weights):
        values=w@v/w.sum(axis=1);lo,hi=np.quantile(values,[.0125,.9875]);ans.append(dict(comparison=comparison,metric=metric,bootstrap=kind,
            estimate=float(np.mean(v)),lower=float(lo),upper=float(hi),confidence=.975,replicates=10000,seed=CFG['statistics']['bootstrap_seed'],
            n_patients=n,n_sources=sources,status='computed'))
    return ans

def main():
    check_locks('R4');assert read(OUT/'R3_COMPLETE.json')['passed']
    summary=table(OUT/'PATIENT_SEED_SUMMARY.tsv');support=table(OUT/'L_SUPPORT_LOCK.tsv');lock=read(OUT/'ANALYSIS_LOCK.json');supported=lock['L_supported']
    aggregate=[]
    for (patient,method,prefix),d in summary.groupby(['patient_id','method','prefix'],sort=True):
        valid=d.design_supported.all();row=dict(patient_id=patient,source_id=d.source_id.iloc[0],method=method,prefix=prefix,design_supported=valid,
            seed_count=len(d),L_locked_supported=patient in supported)
        for col in METRICS+[f'T_accuracy_{f}' for f in FAMILIES]:row[col]=float(d[col].mean()) if valid else np.nan
        # Conditional accuracy is an answered-rule diagnostic, conditional on seed coverage.
        denom=d.structure_answer_coverage.sum();row['structure_conditional_accuracy']=float((d.S_A*d.structure_answer_coverage).sum()/denom) if denom>0 and valid else np.nan
        aggregate.append(row)
    patients=save('PATIENT_MEAN_SEED_SUMMARY.tsv',aggregate);final=patients[patients.prefix.eq(5)]
    pairs=[];estimates=[];source_results=[];loco=[];gates=[]
    for control,comparison,pop in [('R-edge','M-R',lock['full_MR']),('L-edge','M-L',supported)]:
        m=final[final.method.eq('M-ID')&final.patient_id.isin(pop)].set_index('patient_id');c=final[final.method.eq(control)&final.patient_id.isin(pop)].set_index('patient_id')
        ids=sorted(pop);m=m.loc[ids];c=c.loc[ids];assert m.design_supported.all() and c.design_supported.all()
        pt=m.reset_index()[['patient_id','source_id']];weights=draws_for(pt,comparison);ns=pt.source_id.nunique()
        for j,patient in enumerate(ids):
            pairs.append(dict(comparison=comparison,patient_id=patient,source_id=m.loc[patient,'source_id'],
                **{f'M_{k}':float(m.loc[patient,k]) for k in METRICS},**{f'control_{k}':float(c.loc[patient,k]) for k in METRICS},
                **{f'difference_{k}':float(m.loc[patient,k]-c.loc[patient,k]) for k in METRICS}))
        for metric in METRICS:
            v=(m[metric]-c[metric]).to_numpy(float);estimates+=summarize_diff(v,weights,len(ids),ns,comparison,metric)
            for source in sorted(pt.source_id.unique()):
                keep=pt.source_id.eq(source).to_numpy();source_results.append(dict(comparison=comparison,source_id=source,metric=metric,n_patients=int(keep.sum()),
                    M_mean=float(m[metric].to_numpy()[keep].mean()),control_mean=float(c[metric].to_numpy()[keep].mean()),difference=float(v[keep].mean())))
                rest=~keep;loco.append(dict(comparison=comparison,left_out_source=source,metric=metric,n_patients=int(rest.sum()),n_sources=max(0,ns-1),
                    estimate=float(v[rest].mean()) if rest.sum() else np.nan))
        gates.append(dict(comparison=comparison,n_patients=len(ids),n_sources=ns,minimum_support_pass=len(ids)>=20 and ns>=3))
    paired=save('PATIENT_PAIRED_ENDPOINTS.tsv',pairs);est=save('PRIMARY_ESTIMATES.tsv',estimates);save('SOURCE_SENSITIVITY.tsv',source_results);save('LEAVE_ONE_SOURCE_OUT.tsv',loco)
    # Matching balance uses only locked full-support cases; complete 30-patient support recorded separately.
    cov=table(OUT/'MATCH_COVARIATES.parquet').set_index('edge_id');scale=read(OUT/'MATCH_SCALE_LOCK.json');sd=np.array(scale['sd']);availability=table(OUT/'MATCH_AVAILABILITY.tsv')
    distance_rows=[];patient_balance=[];distribution=[]
    for patient in supported:
        d=availability[availability.patient_id.eq(patient)&availability.status.eq('available')];deltas=[];targets=[];controls=[]
        for r in d.itertuples():
            a=cov.loc[r.target_edge_id,COVARS].to_numpy(float);b=cov.loc[r.selected_edge_id,COVARS].to_numpy(float)
            delta=np.divide(a-b,sd,out=np.zeros(len(sd)),where=sd>0);assert np.all(a[sd==0]==b[sd==0])
            deltas.append(delta);targets.append(a);controls.append(b)
            distance_rows.append(dict(patient_id=patient,seed=r.seed,slot=r.slot,geometry_max_abs_standardized_difference=float(abs(delta[:len(GEOM)]).max()),
                geometry_msd=float(np.mean(delta[:len(GEOM)]**2)),composition_msd=float(np.mean(delta[len(GEOM):]**2)),distance=r.distance))
        if deltas:
            mean=np.mean(deltas,axis=0);ta=np.mean(targets,axis=0);cb=np.mean(controls,axis=0)
            for j,c in enumerate(COVARS):patient_balance.append(dict(patient_id=patient,covariate=c,paired_standardized_difference=mean[j],M_mean=ta[j],L_mean=cb[j]))
    pb=save('MATCH_PATIENT_BALANCE.tsv',pd.DataFrame(patient_balance,columns=['patient_id','covariate','paired_standardized_difference','M_mean','L_mean']));balance=[]
    if len(pb):
        for covariate,d in pb.groupby('covariate',sort=False):
            den=float(np.sqrt((d.M_mean.var(ddof=0)+d.L_mean.var(ddof=0))/2));pooled=float((d.M_mean.mean()-d.L_mean.mean())/den) if den else (0. if d.M_mean.mean()==d.L_mean.mean() else np.inf)
            balance.append(dict(covariate=covariate,n_patients=len(d),paired_standardized_mean_difference=float(d.paired_standardized_difference.mean()),
                mean_abs_patient_standardized_difference=float(abs(d.paired_standardized_difference).mean()),max_abs_patient_standardized_difference=float(abs(d.paired_standardized_difference).max()),
                marginal_patient_mean_pooled_SMD=pooled,gate_abs_max=.2))
    bal=save('MATCHING_BALANCE.tsv',pd.DataFrame(balance,columns=['covariate','n_patients','paired_standardized_mean_difference','mean_abs_patient_standardized_difference','max_abs_patient_standardized_difference','marginal_patient_mean_pooled_SMD','gate_abs_max']))
    dist=save('MATCH_DISTANCE_DISTRIBUTION.tsv',pd.DataFrame(distance_rows,columns=['patient_id','seed','slot','geometry_max_abs_standardized_difference','geometry_msd','composition_msd','distance']))
    maxsmd=float(abs(bal.paired_standardized_mean_difference).max()) if len(bal) else np.nan;balancepass=bool(np.isfinite(maxsmd) and maxsmd<=.2)
    for gate in gates:
        d=est[est.comparison.eq(gate['comparison'])];score=d[d.metric.eq('S_A')];fpr=d[d.metric.eq('false_structure_claim_rate')]
        gate['both_score_CI_lower_positive']=bool(len(score)==2 and score.lower.notna().all() and (score.lower>0).all())
        gate['both_FPR_CI_upper_le_margin']=bool(len(fpr)==2 and fpr.upper.notna().all() and (fpr.upper<=.05).all())
        gate['matching_balance_required']=gate['comparison']=='M-L';gate['matching_balance_pass']=balancepass if gate['matching_balance_required'] else True
        gate['max_abs_matching_paired_SMD']=maxsmd if gate['matching_balance_required'] else np.nan
        gate['registered_gain_supported']=all(gate[k] for k in ['minimum_support_pass','both_score_CI_lower_positive','both_FPR_CI_upper_le_margin','matching_balance_pass'])
    save('SCIENTIFIC_GAIN_GATES.tsv',gates)
    # Figure source tables retain separate populations and historical W label.
    figmetrics=[]
    for population,ids in [('all30_MR',lock['full_MR']),('locked_L_support',supported)]:
        methods=['M-ID','R-edge','W-ID'] if population=='all30_MR' else ['M-ID','L-edge']
        for method in methods:
            for prefix in [1,2,3,4,5]:
                d=patients[patients.patient_id.isin(ids)&patients.method.eq(method)&patients.prefix.eq(prefix)]
                for metric in METRICS+['structure_conditional_accuracy']:
                    figmetrics.append(dict(population=population,method=method,prefix=prefix,metric=metric,n_patients=len(d),value=float(d[metric].mean()) if len(d) else np.nan))
    save('FIG02_ACCURACY_COVERAGE_FPR_SOURCE.tsv',[r for r in figmetrics if r['prefix']==5]);save('FIG03_PREFIX_SOURCE.tsv',figmetrics)
    solver=table(OUT/'IDENTIFICATION_SOLVERS.tsv');solver['L_locked_supported']=solver.patient_id.isin(supported);save('FIG03_RANK_CONDITION_SOURCE.tsv',solver)
    representative=sorted(lock['full_MR'])[0];qp=next(p for p in read(OUT/'QUERY_LOCK.json')['cases'] if p['patient_id']==representative)
    operation=[]
    for arm in qp['arms']:
        if arm['seed'] not in [0,SEEDS[0]]:continue
        for q in arm['queries']:operation.append(dict(patient_id=representative,method=arm['method'],seed=arm['seed'],slot=q['slot'],mask_id=q.get('mask_id'),
            operation='historical_global_channel_query' if arm['method']=='W-ID' else 'historical_M_tissue_query' if q['slot']<=2 else 'single_physical_P_to_0',
            status=q['status'],a=q.get('a',q.get('edges',[[None,None]])[0][0]),b=q.get('b',q.get('edges',[[None,None]])[0][1])))
    save('FIG01_OPERATION_SOURCE.tsv',operation);save('FIG04_SUPPORT_SOURCE.tsv',support);save('FIG04_BALANCE_SOURCE.tsv',bal);save('FIG04_DISTANCE_SOURCE.tsv',dist)
    # Failure categories distinguish scientific support from numerical/engineering failures.
    failures=[]
    for r in support.itertuples():
        if not r.L_supported_all_five_seeds:failures.append(dict(patient_id=r.patient_id,kind='L_matching_support_failure',detail=r.L_support_failures_json,technical_failure=False))
    for r in solver[solver.design_supported&solver.prefix.eq(5)&~solver.T_identifiable.fillna(False).astype(bool)].itertuples():
        failures.append(dict(patient_id=r.patient_id,kind='T_coordinate_unidentifiable',method=r.method,seed=r.seed,detail='actual locked X rowspace does not contain e_T',technical_failure=False))
    save('FAILURES.tsv',failures if failures else pd.DataFrame(columns=['patient_id','kind','detail','technical_failure']))
    claims=[]
    for g in gates:claims.append(dict(claim=g['comparison']+'_motif_selection_increment',status='supported' if g['registered_gain_supported'] else 'not_established',
        population='original30' if g['comparison']=='M-R' else 'pre_response_locked_L_support',evidence='PRIMARY_ESTIMATES.tsv;SCIENTIFIC_GAIN_GATES.tsv',
        boundary='historical-patient noiseless linear A/L/T attribution; not independent validation or biological causality'))
    claims += [dict(claim='historical_M_W_whole_tool_reference',status='exact_replay_29_vs_21_of_30',population='original30',boundary='historical whole-tool reference, no new superiority test'),
        dict(claim='noise_nonlinearity_new_patients_external_OS',status='not_evaluated',boundary='outside R0-R5; zero new forward/training/predictor fit')]
    save('CLAIM_MATRIX.tsv',claims)
    js(OUT/'R4_COMPLETE.json',dict(at=now(),passed=True,L_supported_n=len(supported),matching_max_abs_paired_SMD=maxsmd,matching_balance_pass=balancepass,
        comparisons=gates,patient_is_unit=True,five_seeds_averaged=True,source_sensitivity_required_and_done=True,stopped_after_R5_required=True))
    record_reads('R4');log('R4_COMPLETE',L_supported=len(supported),gates=gates)

if __name__=='__main__':main()
