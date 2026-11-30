"""S4 frozen patient/source bootstrap, integrated endpoints and MC diagnostics."""
from common import *

def draws(ids,sources,comparison):
    rng=np.random.default_rng(2026101925);B=10000;n=len(ids);levels=sorted(set(sources));k=len(levels)
    pi=rng.integers(0,n,size=(B,n));ci=rng.integers(0,k,size=(B,k))
    wp=np.array([np.bincount(row,minlength=n) for row in pi]);sc=np.array([np.bincount(row,minlength=k) for row in ci])
    cols=np.array([levels.index(s) for s in sources]);wc=sc[:,cols]
    np.savez_compressed(RUN/'datasets'/('BOOTSTRAP_'+comparison+'.npz'),patient_indices=pi,source_indices=ci,
                        patient_weights=wp,cluster_patient_weights=wc,patient_ids=np.array(ids),patient_sources=np.array(sources),sources=np.array(levels))
    return wp,wc
def intervals(v,weights,metadata):
    rows=[]
    for name,w in zip(['paired_patient','paired_source_cluster'],weights):
        a=w@v/w.sum(1);lo,hi=np.quantile(a,[.0125,.9875])
        rows.append(dict(metadata,bootstrap=name,estimate=float(v.mean()),lower=float(lo),upper=float(hi),confidence=.975,
                         bootstrap_replicates=10000,seed=2026101925))
    return rows
def main():
    check_locks();assert read(OUT/'S3_COMPLETE.json')['passed']
    df=table(OUT/'PATIENT_SEED_NOISE_SUMMARY.parquet');patient=[]
    group=['patient_id','source_id','method','prefix','sigma','sigma_index','factor']
    metrics=['accuracy','algebraic_identifiability','determined_coverage','uncertain_fraction','nonidentifiable_fraction',
             'near_zero_fraction','true_zero_identification','sign_confusion','false_structure_claim_rate','coefficient_mse',
             'coefficient_bias','coefficient_CI_coverage']
    for key,d in df.groupby(group,sort=True):
        row=dict(zip(group,key));row.update({n:float(d[n].mean()) for n in metrics})
        row['conditional_accuracy']=row['accuracy']/row['determined_coverage'] if row['determined_coverage'] else np.nan
        row['coefficient_RMSE']=math.sqrt(row['coefficient_mse']) if np.isfinite(row['coefficient_mse']) else np.nan
        row['query_seeds']=len(d);row['estimable_query_seeds']=int(d.algebraic_identifiability.sum())
        row['coefficient_estimation_vectors']=int(d.coefficient_estimation_vectors.sum())
        patient.append(row)
    pt=save('PATIENT_NOISE_SUMMARY.parquet',patient)
    curves=[]
    for key,d in pt.groupby(['method','prefix','sigma','sigma_index','factor'],sort=True):
        row=dict(zip(['method','prefix','sigma','sigma_index','factor'],key));row.update({n:float(d[n].mean()) for n in metrics})
        row['n_patients']=len(d);row['n_sources']=d.source_id.nunique()
        row['conditional_accuracy']=row['accuracy']/row['determined_coverage'] if row['determined_coverage'] else np.nan
        row['RMSE_estimable_patients']=int(d.coefficient_mse.notna().sum())
        row['RMSE_estimable_query_seeds']=int(d.estimable_query_seeds.sum())
        row['RMSE_coefficient_vectors']=int(d.coefficient_estimation_vectors.sum())
        row['coefficient_RMSE']=float(np.sqrt(d.coefficient_mse.mean()))
        curves.append(row)
    curve=save('NOISE_CURVES_ALL_FACTORS.tsv',curves)
    z=np.load(RUN/'datasets/REPLICATE_METRICS.npz');v=z['values'];ids=z['patient_ids'].tolist();pl=read(OUT/'PATIENT_LOCK.json')
    w=trap_weights();primary=[];by_sigma=[];mc=[];source=[];loco=[];pairs=[];gates=[];seed_results=[];repcontrasts=[]
    for control,comparison,pop in [('W-ID','M-W',pl['full30']),('R-edge','M-R',pl['full30']),('L-edge','M-L',pl['L25'])]:
        pop=sorted(pop);ix=[ids.index(p) for p in pop];sources=[pl['patient_sources'][p] for p in pop];ci=METHODS.index(control)
        weights=draws(pop,sources,comparison);integrated={}
        for prefix in range(1,6):
            delta=v[ix,0,prefix-1]-v[ix,ci,prefix-1] # patient x sigma x metric x replicate
            assert np.isfinite(delta).all()
            repcontrasts.append(dict(comparison=comparison,prefix=prefix,contrast=delta.mean(axis=0)))
            for mi,metric in enumerate(['T_accuracy','T_determined_coverage','T_false_structure_claim_rate','T_uncertain','T_nonidentifiable']):
                ir=np.einsum('s,psr->pr',w,delta[:,1:,mi,:]);iv=ir.mean(axis=1)
                meta=dict(comparison=comparison,metric=metric,prefix=prefix,n_patients=len(pop),n_sources=len(set(sources)),
                          endpoint='normalized_log_sigma_integral',role='co_primary' if prefix==5 and mi==0 and comparison!='M-L' else 'descriptive')
                if prefix==5:
                    primary.extend(intervals(iv,weights,meta));integrated[metric]=iv
                else:by_sigma.extend(intervals(iv,weights,meta))
                mc.append(dict(meta,sigma=np.nan,estimate=float(iv.mean()),MC_SE=float(ir.mean(0).std(ddof=1)/np.sqrt(512)),
                               repeats=512,replicates_are_not_patients=True))
                for si,sigma in enumerate(SIGMAS):
                    dr=delta[:,si,mi,:];dv=dr.mean(1)
                    met=dict(meta,endpoint='single_sigma_descriptive',sigma=float(sigma),sigma_index=si,role='descriptive')
                    by_sigma.extend(intervals(dv,weights,met))
                    mc.append(dict(met,estimate=float(dv.mean()),MC_SE=float(dr.mean(0).std(ddof=1)/np.sqrt(512)),repeats=512,
                                   replicates_are_not_patients=True))
                if prefix==5:
                    for p,s,val in zip(pop,sources,iv):pairs.append(dict(patient_id=p,source_id=s,comparison=comparison,metric=metric,integrated_difference=float(val)))
                    for s in sorted(set(sources)):
                        keep=np.array(sources)==s;drop=~keep
                        source.append(dict(comparison=comparison,metric=metric,source_id=s,n_patients=int(keep.sum()),integrated_difference=float(iv[keep].mean())))
                        loco.append(dict(comparison=comparison,metric=metric,omitted_source=s,n_patients=int(drop.sum()),n_sources=len(set(np.array(sources)[drop])),
                                         integrated_difference=float(iv[drop].mean())))
                        for si,sigma in enumerate(SIGMAS):
                            source.append(dict(comparison=comparison,metric=metric,source_id=s,n_patients=int(keep.sum()),sigma=float(sigma),sigma_index=si,
                                               single_sigma_difference=float(delta[keep,si,mi,:].mean())))
            if prefix==5 and control in ['R-edge','L-edge']:
                sd=df[(df.method==control)&(df.prefix==5)&(df.factor=='T')]
                for seed,d in sd.groupby('seed'):
                    matrix=d.pivot(index='patient_id',columns='sigma_index',values='accuracy').loc[pop,list(range(1,8))].to_numpy()
                    cscore=matrix@w
                    mscore=(v[ix,0,4,1:,0,:].mean(-1)@w)
                    seed_results.append(dict(comparison=comparison,query_seed=int(seed),n_patients=len(pop),control_integrated_score=float(cscore.mean()),
                                             M_minus_control_integrated=float((mscore-cscore).mean())))
        if comparison!='M-L':
            pri=[r for r in primary if r['comparison']==comparison and r['metric']=='T_accuracy']
            fpr=[r for r in by_sigma if r['comparison']==comparison and r['metric']=='T_false_structure_claim_rate' and r['prefix']==5 and r.get('sigma',0)>0]
            assert len(pri)==2 and len(fpr)==14
            support=len(pop)>=20 and len(set(sources))>=3
            gain=support and all(r['lower']>0 for r in pri) and all(r['upper']<=.05 for r in fpr)
            gates.append(dict(comparison=comparison,n_patients=len(pop),n_sources=len(set(sources)),minimum_support_pass=support,
                              both_integrated_CI_lower_positive=all(r['lower']>0 for r in pri),
                              all_positive_sigmas_both_FPR_CI_upper_le_005=all(r['upper']<=.05 for r in fpr),
                              registered_gain_supported=gain,technical_acceptance_separate=True))
    save('PRIMARY_ESTIMATES.tsv',primary);save('SIGMA_AND_PREFIX_ESTIMATES.tsv',by_sigma);save('MONTE_CARLO_DIAGNOSTICS.tsv',mc)
    save('SOURCE_DIFFERENCES.tsv',source);save('LEAVE_ONE_SOURCE_OUT.tsv',loco);save('PATIENT_PAIRED_INTEGRATED.tsv',pairs)
    save('QUERY_SEED_DISTRIBUTION.tsv',seed_results);save('SCIENTIFIC_GAIN_GATES.tsv',gates)
    np.savez_compressed(RUN/'datasets/PAIRED_REPLICATE_CONTRASTS.npz',values=np.stack([r['contrast'] for r in repcontrasts]),
                        comparisons=np.array([r['comparison'] for r in repcontrasts]),prefixes=np.array([r['prefix'] for r in repcontrasts]))
    support=table(OUT/'L_ORIGINAL_SUPPORT_AUDIT.tsv');support_summary=[]
    for (gate,src),d in support.groupby(['caliper','source_id']):
        support_summary.append(dict(caliper=gate,source_id=src,n_patients=len(d),feasible_patients=int(d.all_active_slots_feasible.sum()),
                                    feasible_in_original_L25=int((d.all_active_slots_feasible & d.original_L_supported).sum()),original_L25=int(d.original_L_supported.sum())))
    save('L_ORIGINAL_SUPPORT_SOURCE_SUMMARY.tsv',support_summary)
    # Actual signal-to-difference-error SD: |X beta|/(sqrt(2)*sigma), no arm normalization.
    snr=[];sl=read(OUT/'SHARED_STATE_ALIAS_LOCK.json')['states'];ss={s['canonical_physical_state_id']:s for s in sl};t,coef,fam=teachers()
    for d in read(OUT/'OBSERVATION_LOCK.json')['designs']:
        if d['prefix']!=5:continue
        x=np.array(d['X'],float).reshape(-1,3);mu=x@coef.T
        for sig in SIGMAS[1:]:
            vals=abs(mu).ravel()/(np.sqrt(2)*sig)
            snr.append(dict(patient_id=d['patient_id'],method=d['method'],seed=d['seed'],sigma=sig,n_values=len(vals),
                            median_signal_noise_ratio=float(np.median(vals)) if len(vals) else np.nan,
                            maximum_signal_noise_ratio=float(vals.max()) if len(vals) else np.nan))
    save('SIGNAL_NOISE_DIAGNOSTIC.tsv',snr)
    finish('S4',co_primary_comparisons=2,confidence=.975,bootstrap_repeats=10000,seed=2026101925,scientific_gates=gates,
           sigma_zero_excluded_from_primary_integral=True,L_descriptive_only=True)
if __name__=='__main__':main()
