"""Patient-first summaries with paired global draws across every model and operation."""
from common import *
from c0 import shape
def resampling(d):
    rng=np.random.default_rng(CFG['seeds']['bootstrap']);p=rng.multinomial(345,np.full(345,1/345),size=2000).astype(float);labels=np.unique(d['patients'].source_id);lookup=np.searchsorted(labels,d['patients'].source_id);s=rng.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=2000)[:,lookup].astype(float)
    np.savez_compressed(RUN/'inputs/bootstrap_multiplicities.npz',patient=p.astype(np.int16),source_cluster=s.astype(np.int16),sources=labels.astype(str),seed=CFG['seeds']['bootstrap'])
    return p,s
def describe(frame,eta,risk,p,s):
    if not len(frame):return dict(patients=0,sources=0,bootstrap_replicates=2000,valid_patient_replicates=0,valid_source_replicates=0)
    v=frame[risk].to_numpy(float);de=frame[eta].to_numpy(float);ix=frame.row_index.to_numpy(int);assert len(np.unique(ix))==len(ix)
    def boot(weights):
        w=weights[:,ix];den=w.sum(1);return np.divide(w@v,den,out=np.full(len(den),np.nan),where=den>0),w,den
    pm,w,den=boot(p);sm,_,_=boot(s);good=np.isfinite(pm);good_s=np.isfinite(sm)
    order=np.argsort(v);cum=np.cumsum(w[:,order],axis=1);lo=np.maximum(0,(den-1)//2);hi=den//2;i0=(cum>lo[:,None]).argmax(1);i1=(cum>hi[:,None]).argmax(1);med=(v[order][i0]+v[order][i1])/2;med[~good]=np.nan
    def eta_mean_ci(weights):
        w=weights[:,ix];den=w.sum(1);value=np.divide(w@de,den,out=np.full(len(den),np.nan),where=den>0)
        return np.nanquantile(value,[.025,.975])
    ep,es=eta_mean_ci(p),eta_mean_ci(s)
    return dict(patients=len(v),sources=frame.source_id.nunique(),mean_delta_eta=float(de.mean()),median_delta_eta=float(np.median(de)),q25_delta_eta=float(np.quantile(de,.25)),q75_delta_eta=float(np.quantile(de,.75)),mean_abs_delta_eta=float(abs(de).mean()),positive_eta=int((de>1e-10).sum()),negative_eta=int((de< -1e-10).sum()),near_zero_eta=int((abs(de)<=1e-10).sum()),patient_eta_mean_CI_low=float(ep[0]),patient_eta_mean_CI_high=float(ep[1]),source_eta_mean_CI_low=float(es[0]),source_eta_mean_CI_high=float(es[1]),mean_delta_risk730_pp=float(v.mean()),median_delta_risk730_pp=float(np.median(v)),q25_delta_risk730_pp=float(np.quantile(v,.25)),q75_delta_risk730_pp=float(np.quantile(v,.75)),mean_abs_delta_risk730_pp=float(abs(v).mean()),positive=int((v>1e-10).sum()),negative=int((v< -1e-10).sum()),near_zero=int((abs(v)<=1e-10).sum()),patient_mean_CI_low=float(np.quantile(pm[good],.025)),patient_mean_CI_high=float(np.quantile(pm[good],.975)),patient_median_CI_low=float(np.nanquantile(med,.025)),patient_median_CI_high=float(np.nanquantile(med,.975)),source_mean_CI_low=float(np.quantile(sm[good_s],.025)),source_mean_CI_high=float(np.quantile(sm[good_s],.975)),bootstrap_replicates=2000,valid_patient_replicates=int(good.sum()),valid_source_replicates=int(good_s.sum()),interval_scope='conditional_on_frozen_fits_global_paired_patient_or_source_resampling')
def patient_aggregate(df,pair=False):
    keys=['bg','representation','evaluation','contrast_id' if pair else 'intervention_id'];cols=['delta_eta_contrast','delta_risk730_pp_contrast','delta_eta_A_contrast','delta_eta_P_num_contrast','lhs_delta_eta','rhs_delta_eta','lhs_delta_risk730_pp','rhs_delta_risk730_pp'] if pair else ['original_risk730','perturbed_risk730','delta_eta','delta_risk730_pp','delta_eta_A','delta_eta_P_num','delta_eta_donor_A','delta_eta_donor_P_num','delta_eta_recipient_A','delta_eta_recipient_P_num']
    values={c:'mean' for c in cols};values.update(slot='size',outside_training_range='any')
    values['representation_status']=lambda v:'independently_represented' if (v=='independently_represented').all() else 'missing_independent_coordinate_in_some_fit'
    if not pair:
        values['newly_outside_training_range']='any'
        values['joint_training_holders']='min';values['joint_training_sources']='min'
    agg=df.groupby(keys,sort=False).agg(values).rename(columns={'slot':'n_fits'}).reset_index()
    metadata=[c for c in df.columns if c not in values and c not in keys+['slot','repeat','original_eta','perturbed_eta','state_id','delta_eta_donor_A','delta_eta_donor_P_num','delta_eta_recipient_A','delta_eta_recipient_P_num']]
    meta=df[keys+metadata].drop_duplicates(keys)
    agg=agg.merge(meta,on=keys,validate='one_to_one')
    assert (agg.n_fits==np.where(agg.evaluation=='development',5,1)).all()
    return agg
def main():
    assert (OUT/'C5_PAIRS_COMPLETE.json').exists();d=data();p,s=resampling(d)
    raw=pd.read_parquet(OUT/'risk_responses.parquet');patients=patient_aggregate(raw);save('patient_responses.parquet',patients)
    pairs=patient_aggregate(pd.read_parquet(OUT/'paired_contrasts.parquet'),pair=True);save('patient_paired_contrasts.parquet',pairs)
    summary=[];source=[];shapes=[];paired_summary=[]
    ordinary=patients[patients.budget_scope.isin(['own_donor','exact_gcd_ratio'])&patients.target_present]
    for (bg,rep,ev,op),group in ordinary.groupby(['bg','representation','evaluation','operation']):
        for q in [.5,1.]:
            endpoint=group[group.nominal_q_aliases.map(lambda x:q in json.loads(x))]
            for subset,z in [('all',endpoint),('within_training_range',endpoint[~endpoint.outside_training_range])]:
                metadata=dict(bg=bg,representation=rep,evaluation=ev,operation=op,q=q,subset=subset,cohort_holders=group.row_index.nunique())
                summary.append(dict(**metadata,**describe(z,'delta_eta','delta_risk730_pp',p,s),range_excluded_patients=len(endpoint)-len(z),missing_independent_coordinate_patients=int((z.representation_status!='independently_represented').sum()),actual_fraction_median=float(z.actual_donor_fraction.median()) if len(z) else None))
            for src in sorted(group.source_id.unique()):
                z=endpoint[endpoint.source_id!=src]
                if len(z):source.append(dict(bg=bg,representation=rep,evaluation=ev,operation=op,q=q,excluded_source=src,patients=len(z),mean_delta_eta=float(z.delta_eta.mean()),mean_delta_risk730_pp=float(z.delta_risk730_pp.mean()),median_delta_risk730_pp=float(z.delta_risk730_pp.median()),positive=int((z.delta_risk730_pp>1e-10).sum()),negative=int((z.delta_risk730_pp< -1e-10).sum())))
        for pi,g in group.groupby('row_index'):
            g=g.sort_values('k').drop_duplicates('k');v=g.delta_eta.to_numpy();kk=g.k.to_numpy();dv=np.diff(v);turn=[int(kk[j]) for j in range(1,len(kk)-1) if dv[j-1]*dv[j]<0 and abs(dv[j-1])>1e-10 and abs(dv[j])>1e-10]
            shapes.append(dict(bg=bg,representation=rep,evaluation=ev,operation=op,row_index=int(pi),patient_id=g.patient_id.iloc[0],source_id=g.source_id.iloc[0],N_donor=int(g.N_donor.iloc[0]),N_recipient=float(g.N_recipient.iloc[0]) if pd.notna(g.N_recipient.iloc[0]) else None,D=float(g.D.iloc[0]),O4=float(g.O4.iloc[0]),shape=shape(v),k_values=json.dumps(kk.tolist()),delta_eta_values=json.dumps(v.tolist()),delta_eta_A_values=json.dumps(g.delta_eta_A.tolist()),delta_eta_P_num_values=json.dumps(g.delta_eta_P_num.tolist()),delta_risk730_pp_values=json.dumps(g.delta_risk730_pp.tolist()),sampled_turn_k=json.dumps(turn),unobserved_integer_intervals_not_inferred=True,evidence_origin='OLD9_existing_replay_or_prespecified_new_budget_points' if rep=='OLD9' else 'new_frozen_'+rep))
        say('B_SUMMARY_OPERATION',bg=bg,representation=rep,evaluation=ev,operation=op)
    for (bg,rep,ev,family,lhs,rhs),group in pairs.groupby(['bg','representation','evaluation','family','lhs_operation','rhs_operation']):
        for q in [.5,1.]:
            endpoint=group[group.nominal_q_aliases.map(lambda x:q in json.loads(x))]
            subsets=[('all',endpoint),('within_training_range',endpoint[~endpoint.outside_training_range]),('all_recipients_originally_zero',endpoint[endpoint.all_recipients_originally_zero])]
            subsets +=[(label,endpoint[mask]) for label,mask in [('donor_budget_1_to_5',endpoint.budget<=5),('donor_budget_6_to_20',(endpoint.budget>5)&(endpoint.budget<=20)),('donor_budget_over20',endpoint.budget>20),('any_recipient_originally_present',~endpoint.all_recipients_originally_zero)]]
            for subset,z in subsets:
                paired_summary.append(dict(bg=bg,representation=rep,evaluation=ev,family=family,lhs_operation=lhs,rhs_operation=rhs,q=q,subset=subset,cohort_eligible=group.row_index.nunique(),**describe(z,'delta_eta_contrast','delta_risk730_pp_contrast',p,s)))
    save('summary.tsv',summary);save('source_sensitivity.tsv',source);diag=save('dose_shape_diagnostics.tsv',shapes);save('dose_shape_counts.tsv',diag.groupby(['bg','representation','evaluation','operation','shape']).size().rename('patients').reset_index());save('paired_contrasts.tsv',paired_summary)
    js(OUT/'C5_STATISTICS_COMPLETE.json',dict(status='passed',completed_at=now(),patient_first=True,paired_global_bootstrap_replicates=2000,patient_rows=len(patients),paired_patient_rows=len(pairs),summary_rows=len(summary),paired_summary_rows=len(paired_summary),dose_shape_rows=len(diag),no_pvalue_selection=True))
    say('C5_STATISTICS_COMPLETE',patient_rows=len(patients),paired_rows=len(pairs))
if __name__=='__main__':main()
