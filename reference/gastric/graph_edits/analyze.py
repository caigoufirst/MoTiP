"""Patient seed averages, exact matched contrasts, and synchronized source intervals."""
from common import *
from repository import Repository

BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
METRICS=['delta_eta','delta_risk730_pp']+['delta_eta_'+s for s in BLOCKS]
GROUP=['patient_id','source_id','slot','operation_id','background','representation','model_identity','experiment','arm','k']
STRATA=['slot','operation_id','background','representation','model_identity','experiment','arm','k']

def average(df,group=GROUP,metrics=METRICS):
    out=df.groupby(group,dropna=False,sort=True)[metrics].mean().reset_index()
    ss=df.groupby(group,dropna=False,sort=True).agg(seeds=('seed','nunique'),masks=('mask_id','nunique'),
        delta_eta_seed_sd=('delta_eta','std'),risk_pp_seed_sd=('delta_risk730_pp','std'),
        both_before_after_within_range=('both_before_after_within_range','all')).reset_index()
    return out.merge(ss,on=group,validate='one_to_one')

def describe(df,extra=None):
    group=STRATA+(extra or []);rows=[]
    for keys,g in df.groupby(group,dropna=False,sort=True):
        row=dict(zip(group,keys));row.update(n_patients=g.patient_id.nunique(),n_sources=g.source_id.nunique(),
            sources=json.dumps(g.groupby('source_id').patient_id.nunique().to_dict(),sort_keys=True))
        for metric in METRICS:
            v=g[metric].to_numpy(float);row.update({metric+'_mean':float(np.mean(v)),metric+'_median':float(np.median(v)),
                metric+'_min':float(v.min()),metric+'_max':float(v.max()),metric+'_negative_fraction':float(np.mean(v < -1e-12)),
                metric+'_positive_fraction':float(np.mean(v>1e-12)),metric+'_near_zero_fraction':float(np.mean(abs(v)<=1e-12))})
        rows.append(row)
    return pd.DataFrame(rows,columns=group+['n_patients','n_sources','sources']+
        [m+s for m in METRICS for s in ['_mean','_median','_min','_max','_negative_fraction','_positive_fraction','_near_zero_fraction']])

def intervals(df,weights,group=STRATA,diagnostic='all_successful'):
    rows=[]
    for keys,g in df.groupby(group,dropna=False,sort=True):
        meta=dict(zip(group,keys));slot=int(meta['slot']);sources,W=weights[slot];src={s:i for i,s in enumerate(sources)}
        n=g.patient_id.nunique();ns=g.source_id.nunique();counts=np.zeros(len(sources));sums=np.zeros((len(sources),len(METRICS)))
        for s,h in g.groupby('source_id'):
            counts[src[s]]=len(h);sums[src[s]]=h[METRICS].sum().to_numpy()
        denom=W@counts;valid=denom>0;nv=int(valid.sum());estimated=n>=10 and ns>=3 and nv>=1900
        boot=(W[valid]@sums)/denom[valid,None] if estimated else None
        reason='exploratory_source_cluster_percentile' if estimated else 'fewer_than_10_patients' if n<10 else 'fewer_than_3_sources' if ns<3 else 'fewer_than_1900_nonempty_replicates'
        for j,m in enumerate(METRICS):
            lo,hi=np.quantile(boot[:,j],[.025,.975]) if estimated else (np.nan,np.nan)
            rows.append(dict(meta,analysis=diagnostic,metric=m,n_patients=n,n_sources=ns,mean=float(g[m].mean()),median=float(g[m].median()),
                ci95_low=lo,ci95_high=hi,valid_replicates=nv,total_replicates=2000,interval_estimable=estimated,status=reason,
                resampling_unit='all_original_sources_within_slot',independent_unit='patient_after_seed_average',exploratory=True))
    return rows

def main():
    assert read(OUT/'H4_EXECUTION_COMPLETE.json')['passed']
    ds=Repository();labels=frame(OUT/'edit_mask_labels.tsv');labels=labels[labels.status=='executable'].copy()
    masks=frame(OUT/'mask_responses.parquet');join=['mask_id','patient_id','slot','source_id','operation_id']
    response=labels.merge(masks,on=join,how='left',validate='many_to_many')
    assert len(response)==4*len(labels) and response.delta_eta.notna().all()
    assert np.array_equal(response.k,response.actual_k) and np.array_equal(response.k,response.unique_edges)
    assert response.own_test_slot.all() and np.isfinite(response[METRICS].to_numpy()).all()
    save('patient_responses.parquet',response)
    agg=average(response);save('patient_seed_aggregates.tsv',agg)
    pairkeys=['patient_id','source_id','slot','operation_id','background','representation','model_identity','experiment','k','seed']
    M=response[(response.experiment.isin(['R1','R0']))&(response.arm=='M')]
    L=response[(response.experiment.isin(['R1','R0']))&(response.arm=='L')]
    p=M.merge(L,on=pairkeys,suffixes=('_M','_L'),validate='one_to_one');paired=p[pairkeys].copy()
    for m in METRICS:paired[m]=p[m+'_M']-p[m+'_L']
    paired['arm']='M_minus_L';paired['mask_id']=p.mask_id_M+'__minus__'+p.mask_id_L
    paired['mask_id_M']=p.mask_id_M;paired['mask_id_L']=p.mask_id_L
    paired['both_before_after_within_range']=p.both_before_after_within_range_M&p.both_before_after_within_range_L
    paired['actual_k_M']=p.actual_k_M;paired['actual_k_L']=p.actual_k_L
    assert (paired.actual_k_M==paired.actual_k_L).all() and (paired.actual_k_M==paired.k).all()
    save('paired_responses.tsv',paired)
    pagg=average(paired);save('paired_patient_seed_aggregates.tsv',pagg)
    allagg=pd.concat([agg,pagg],ignore_index=True);save('descriptive_responses.tsv',describe(allagg))
    ledger=agg[GROUP+['seeds','masks']+METRICS].copy()
    ledger['signed_component_sum']=ledger[['delta_eta_'+s for s in BLOCKS]].sum(1)
    ledger['ledger_error']=abs(ledger.delta_eta-ledger.signed_component_sum)
    ledger['absolute_component_sum']=ledger[['delta_eta_'+s for s in BLOCKS]].abs().sum(1)
    ledger['cancellation_absolute']=ledger.absolute_component_sum-abs(ledger.delta_eta)
    assert ledger.ledger_error.max()<=1e-10
    save('block_response_ledger.tsv',ledger)
    bg=average(response,group=GROUP+['background_class']);save('background_patient_seed_aggregates.tsv',bg)
    save('background_stratified_responses.tsv',describe(bg,['background_class']))
    save('source_stratified_responses.tsv',describe(allagg,['source_id']))
    common=[]
    for exp in ['T','R1']:
        l=labels[labels.experiment==exp];capacity=l.groupby(['patient_id','operation_id']).available_capacity.max()
        allowed=set(capacity[capacity>=4].index)
        q=allagg[(allagg.experiment==exp)&pd.Series([(p,o) in allowed for p,o in zip(allagg.patient_id,allagg.operation_id)],index=allagg.index)].copy()
        q['dose_population']='same_patients_original_capacity_ge4';common.append(q)
    common=pd.concat(common,ignore_index=True);save('common_capacity4_dose_responses.tsv',common)
    save('common_capacity4_dose_summary.tsv',describe(common))
    supported=allagg[allagg.both_before_after_within_range].copy()
    save('both_before_after_within_range_patient_responses.tsv',supported)
    save('input_support_sensitivity.tsv',describe(supported))
    weights={};rng=np.random.default_rng(2026101713)
    for slot in [25,28]:
        sources=sorted(ds.cases[ds.cases.slot==slot].source_id.unique());draw=rng.integers(0,len(sources),size=(2000,len(sources)))
        W=np.array([np.bincount(d,minlength=len(sources)) for d in draw],np.int16);weights[slot]=(sources,W)
        np.savez_compressed(RUN/'inputs'/('source_bootstrap_slot%d.npz'%slot),sources=np.array(sources),weights=W)
    ci=intervals(allagg,weights)+intervals(common,weights,diagnostic='same_capacity_ge4')+intervals(supported,weights,diagnostic='both_arms_before_after_within_marginal_ranges')
    save('response_intervals.tsv',ci)
    save('analysis_nonestimable_items.tsv',pd.DataFrame(ci)[lambda x:~x.interval_estimable])
    totals=[]
    for slot,g in ds.cases.groupby('slot'):
        for source,h in g.groupby('source_id'):totals.append(dict(slot=slot,source_id=source,registered_patients=len(h),any_target_patients=int(h.any_target_holder.sum())))
    save('registered_source_composition.tsv',totals)
    balance=frame(OUT/'matching_balance.tsv')
    if 'slot' not in balance:balance=balance.merge(ds.cases[['patient_id','slot','source_id']],on='patient_id',validate='many_to_one')
    save('matching_balance.tsv',balance);diagnostics=[]
    for level,groups in [('slot',['slot','operation_id','tier']),('source',['slot','source_id','operation_id','tier'])]:
        for keys,g in balance.groupby(groups,sort=True):
            meta=dict(zip(groups,keys));meta.update(population='all_original_maximum_pairs',level=level,n_pairs=len(g),n_patients=g.patient_id.nunique())
            for name in ['standardized_scalar_signed_difference','neighborhood_TV','neighborhood_proportion_difference']:
                vals=np.asarray([json.loads(v) for v in g[name]]).reshape(len(g),-1)
                for j in range(vals.shape[1]):diagnostics.append(dict(meta,quantity=name,coordinate_index=j,mean=float(vals[:,j].mean()),median=float(np.median(vals[:,j])),absolute_p90=float(np.quantile(abs(vals[:,j]),.9)),absolute_max=float(abs(vals[:,j]).max())))
    order=frame(OUT/'mask_sampling_orders.tsv');selected=labels[(labels.experiment.isin(['R1','R0']))&(labels.arm=='M')]
    selected=selected.merge(order,on=['patient_id','operation_id','experiment','seed'],how='inner')
    selected=selected[selected['rank']<selected.k].copy()
    items=np.array([json.loads(v) for v in selected.item],int)
    for j,c in enumerate(['M_a','M_b','L_a','L_b']):selected[c]=items[:,j] if len(items) else pd.Series(dtype=int)
    selected=selected[['patient_id','operation_id','experiment','tier','seed','k','mask_id','M_a','M_b','L_a','L_b']].merge(balance,on=['patient_id','operation_id','tier','M_a','M_b','L_a','L_b'],validate='many_to_one')
    save('matching_balance_executed_pairs.tsv',selected)
    for level,groups in [('slot',['slot','operation_id','tier','k']),('source',['slot','source_id','operation_id','tier','k'])]:
        for keys,g in selected.groupby(groups,sort=True):
            meta=dict(zip(groups,keys));meta.update(population='actually_selected_pair_instances',level=level,n_pairs=len(g),n_patients=g.patient_id.nunique())
            for name in ['standardized_scalar_signed_difference','neighborhood_TV','neighborhood_proportion_difference']:
                vals=np.asarray([json.loads(v) for v in g[name]]).reshape(len(g),-1)
                for j in range(vals.shape[1]):diagnostics.append(dict(meta,quantity=name,coordinate_index=j,mean=float(vals[:,j].mean()),median=float(np.median(vals[:,j])),absolute_p90=float(np.quantile(abs(vals[:,j]),.9)),absolute_max=float(abs(vals[:,j]).max())))
    save('matching_balance_diagnostics.tsv',diagnostics)
    coverage=[]
    for keys,g in frame(OUT/'edit_mask_labels.tsv').groupby(['slot','operation_id','experiment','k'],sort=True):
        h=g[(g.arm.isin(['T','M']))&(g.status=='executable')]
        coverage.append(dict(zip(['slot','operation_id','experiment','k'],keys),n_feasible_patients=h.patient_id.nunique(),n_feasible_sources=h.source_id.nunique(),
            source_patients=json.dumps(h.groupby('source_id').patient_id.nunique().to_dict(),sort_keys=True),actual_k=int(keys[-1]) if len(h) else None,
            status='available' if len(h) else 'NA_no_feasible_patient'))
    save('analysis_coverage.tsv',coverage)
    tc=frame(OUT/'motif_transition_ledger.parquet');tri=tc[(tc.unit=='window_induced_2_3')&tc.before_type.fillna('').str.startswith('U|S02.S02.S19|')]
    trans_summary=tri.groupby(['before_type','after_type','transition'],dropna=False).agg(window_instances=('mask_id','size'),n_patients=('patient_id','nunique'),unique_physical_masks=('mask_id','nunique')).reset_index()
    save('triangle_actual_transformation_summary.tsv',trans_summary)
    dosechanges=[]
    dosekeys=[k for k in GROUP if k!='k']
    for keys,g in common.groupby(dosekeys,sort=True):
        if set(g.k)!={1,2,4}:continue
        h=g.set_index('k')
        for a,b in [(1,2),(2,4),(1,4)]:
            dosechanges.append(dict(zip(dosekeys,keys),k_from=a,k_to=b,**{m:float(h.loc[b,m]-h.loc[a,m]) for m in METRICS}))
    save('within_patient_dose_changes.tsv',dosechanges)
    from empty_diagnostics import complete_empty_subsets
    complete_empty_subsets()
    js(OUT/'H4_COMPLETE.json',dict(passed=True,completed_at=now(),patient_response_rows=len(response),
        unique_graph_masks=response.mask_id.nunique(),unique_graph_model_states=masks[['mask_id','model_identity']].drop_duplicates().shape[0],
        patients=response.patient_id.nunique(),paired_seed_rows=len(paired),patient_seed_average_rows=len(agg),
        all_feasible_locked_labels_executed=True,source_bootstrap_replicates=2000,new_fits=0))
    say('H4_ANALYSIS_COMPLETE',patients=response.patient_id.nunique(),response_rows=len(response),paired_seed_rows=len(paired))

if __name__=='__main__':main()
