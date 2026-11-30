"""Locked patient-paired four-arm analysis; no model calls."""
from common import *

def score_path(g,endpoint):
    delta=g[endpoint['field']].to_numpy(float);assert np.isfinite(delta).all()
    hits=g.loc[abs(delta)>=endpoint['threshold']].sort_values(['actual_fraction_S02','q','state_id'],kind='stable')
    selected=hits.iloc[0] if len(hits) else None;largest=g.sort_values('q').iloc[-1];hit=selected is not None
    return dict(hit=hit,a_star=float(selected.actual_fraction_S02) if hit else np.nan,E=1-float(selected.actual_fraction_S02)/.025 if hit else 0.,selected_state=selected.state_id if hit else '',selected_q=float(selected.q) if hit else np.nan,selected_delta_eta=float(selected.delta_eta) if hit else np.nan,selected_delta_risk730=float(selected.delta_risk730) if hit else np.nan,response_sign=int(np.sign(selected[endpoint['field']])) if hit else 0,max_q_hit=bool(abs(largest[endpoint['field']])>=endpoint['threshold']),max_q_actual_fraction=float(largest.actual_fraction_S02),positive_attaining=bool((g[endpoint['field']]>=endpoint['threshold']).any()),negative_attaining=bool((g[endpoint['field']]<=-endpoint['threshold']).any()),no_action_path=bool((g.changed_pixels==0).all()))

def main():
    assert read(OUT/'E3_COMPLETE.json')['passed']
    alias=frame(OUT/'ALIAS_LOCK.tsv',dtype={'patient_id':str});response=frame(OUT/'RISK_RESPONSES.parquet')
    assert set(response.model_identity)=={PRIMARY} and set(response.clinical_mapping_sha256)=={PLAN['clinical_mapping_sha256']}
    curves=alias.merge(response,on=['patient_id','state_id','model_identity','clinical_mapping_sha256'],how='left',validate='many_to_one',suffixes=('','_response'));assert len(curves)==9560 and curves.delta_risk730.notna().all();table(OUT/'QUERY_CURVES.parquet',curves)
    paths=[]
    for (pid,arm,seed),g in curves.groupby(['patient_id','arm','seed'],sort=True):
        assert sorted(g.q)==PLAN['q_budgets']
        for ep in PLAN['endpoints']:paths.append(dict(patient_id=pid,arm=arm,seed=int(seed),endpoint=ep['id'],**score_path(g,ep)))
    path=table(OUT/'PATH_ENDPOINTS.tsv',paths);assert len(path)==7648
    patient=path.groupby(['patient_id','arm','endpoint'],sort=True).agg(E=('E','mean'),hit_fraction=('hit','mean'),max_q_hit_fraction=('max_q_hit','mean'),seed_paths=('E','size')).reset_index();assert len(patient)==3824;table(OUT/'PATIENT_ARM_ENDPOINTS.tsv',patient)
    contrast=[];arm=[];interval=[];drawvalues=[];names=[]
    z=arrays(PLAN['bootstrap']['frozen_file']);assert list(z['patient_ids'])==PATIENTS
    for ep in PLAN['endpoints']:
        pidarms=patient[patient.endpoint.eq(ep['id'])].pivot(index='patient_id',columns='arm',values='E').loc[PATIENTS]
        a,b,c,d=[pidarms[x].to_numpy(float) for x in ['M19','Mnext','W19','W']]
        values=dict(D_location_S19=a-c,D_location_next=b-d,D_recipient_M=a-b,D_recipient_W=c-d,I_location_recipient=(a-c)-(b-d),D_strategy=a-d)
        assert np.max(abs(values['I_location_recipient']-(values['D_recipient_M']-values['D_recipient_W'])))<=1e-12
        assert np.max(abs(values['D_strategy']-(values['D_location_S19']+values['D_recipient_W'])))<=1e-12
        assert np.max(abs(values['D_strategy']-(values['D_recipient_M']+values['D_location_next'])))<=1e-12
        for ar in ['M19','Mnext','W19','W']:arm.append(dict(endpoint=ep['id'],arm=ar,E_mean=float(pidarms[ar].mean()),n_patients=239))
        for name,v in values.items():
            contrast.extend(dict(patient_id=pid,endpoint=ep['id'],contrast=name,value=float(x)) for pid,x in zip(PATIENTS,v))
            boot=v[z['indices']].mean(axis=1);lo,hi=np.quantile(boot,[.0125,.9875],method='linear');estimate=float(v.mean());primary=ep['primary'] and name in PLAN['co_primary']['contrasts']
            interval.append(dict(endpoint=ep['id'],contrast=name,estimate=estimate,lower=float(lo),upper=float(hi),confidence=.975,role='co_primary_Bonferroni_two_comparison_family' if primary else 'descriptive',sampling_unit='patient',n_patients=239,bootstrap_replicates=10000));names.append(ep['id']+'|'+name);drawvalues.append(boot)
    assert len(contrast)==5736 and len(interval)==24
    table(OUT/'PATIENT_CONTRASTS.tsv',contrast);table(OUT/'ARM_MEANS.tsv',arm);table(OUT/'CONTRASTS.tsv',[{k:v for k,v in x.items() if k not in ['lower','upper','confidence','sampling_unit','bootstrap_replicates']} for x in interval]);table(OUT/'BOOTSTRAP_INTERVALS.tsv',interval)
    np.savez_compressed(RUN/'datasets/BOOTSTRAP_CONTRAST_DRAWS.npz',names=np.array(names),values=np.array(drawvalues),patient_ids=np.array(PATIENTS),indices_source_sha256=np.array(PLAN['bootstrap']['sha256']))
    summaries=[]
    for (ep,ar),g in path.groupby(['endpoint','arm'],sort=True):
        weight=1/3 if ar.startswith('M') else 1;hits=g[g.hit];area=hits.a_star.to_numpy(float);n=len(hits)*weight
        summaries.append(dict(endpoint=ep,arm=ar,total_patient_weight=239,hit_weight=n,hit_fraction=n/239,max_q_hit_weight=float(g.max_q_hit.sum()*weight),max_q_hit_fraction=float(g.max_q_hit.sum()*weight/239),hit_patients=hits.patient_id.nunique(),conditional_mean_a_star=float(area.mean()) if len(area) else np.nan,conditional_median_a_star=float(np.median(area)) if len(area) else np.nan,conditional_q25_a_star=float(np.quantile(area,.25,method='linear')) if len(area) else np.nan,conditional_q75_a_star=float(np.quantile(area,.75,method='linear')) if len(area) else np.nan,positive_selected_hit_weight=float((hits.response_sign>0).sum()*weight),negative_selected_hit_weight=float((hits.response_sign<0).sum()*weight),mixed_attaining_path_weight=float((g.positive_attaining&g.negative_attaining).sum()*weight),condition='area distribution among hit paths; M paths weight 1/3'))
    table(OUT/'HIT_AND_AREA.tsv',summaries)
    categories=[];pairrows=[];pathmap={(r['patient_id'],r['arm'],r['seed'],r['endpoint']):r for r in paths}
    for ep in PLAN['endpoints']:
        for rule,ma,wa in [('S19','M19','W19'),('next','Mnext','W')]:
            for pid in PATIENTS:
                w=pathmap[pid,wa,-1,ep['id']]
                for seed in PLAN['seeds']:
                    m=pathmap[pid,ma,seed,ep['id']];cat='both_hit' if m['hit'] and w['hit'] else 'M_only' if m['hit'] else 'W_only' if w['hit'] else 'neither_hit'
                    pairrows.append(dict(patient_id=pid,seed=seed,endpoint=ep['id'],rule=rule,category=cat,weight=1/3,M_a_star=m['a_star'],W_a_star=w['a_star'],a_star_difference=m['a_star']-w['a_star'] if cat=='both_hit' else np.nan))
    pairs=table(OUT/'PAIRED_HIT_PATHS.tsv',pairrows)
    for (ep,rule),g in pairs.groupby(['endpoint','rule'],sort=True):
        assert abs(g.weight.sum()-239)<=1e-12
        for cat in ['both_hit','M_only','W_only','neither_hit']:
            x=g[g.category.eq(cat)];a=x.a_star_difference.dropna().to_numpy(float)
            categories.append(dict(endpoint=ep,rule=rule,category=cat,patient_weight=float(x.weight.sum()),patients_involved=x.patient_id.nunique(),fraction=float(x.weight.sum()/239),conditional_mean_M_minus_W_a_star=float(a.mean()) if len(a) else np.nan,conditional_median_M_minus_W_a_star=float(np.median(a)) if len(a) else np.nan,conditional_pair_weight=float(len(a)/3),conditional_patient_count=x.patient_id.nunique() if len(a) else 0,descriptive_only=True))
    table(OUT/'PAIRED_HIT_CATEGORIES.tsv',categories)
    balance=frame(OUT/'AREA_BALANCE.tsv',dtype={'patient_id':str});cm={(r.patient_id,r.arm,int(r.seed),float(r.q)):r for r in curves.itertuples()};exact=[]
    for a in balance[balance.exact_equal_nonzero].itertuples():
        for rule,ma,wa in [('S19','M19','W19'),('next','Mnext','W')]:
            m,w=cm[a.patient_id,ma,int(a.seed),a.q],cm[a.patient_id,wa,-1,a.q]
            exact.append(dict(patient_id=a.patient_id,seed=a.seed,q=a.q,rule=rule,changed_pixels=a.M_changed_pixels,actual_fraction=a.M_actual_fraction,M_state=m.state_id,W_state=w.state_id,delta_eta_M_minus_W=m.delta_eta-w.delta_eta,abs_delta_eta_M_minus_W=abs(m.delta_eta)-abs(w.delta_eta),delta_risk730_M_minus_W=m.delta_risk730-w.delta_risk730,abs_delta_risk730_M_minus_W=abs(m.delta_risk730)-abs(w.delta_risk730),descriptive_only=True))
    table(OUT/'EXACT_AREA_OVERLAP.tsv',exact,columns=list(exact[0]) if exact else ['patient_id','seed','q','rule','changed_pixels','actual_fraction','M_state','W_state','delta_eta_M_minus_W','abs_delta_eta_M_minus_W','delta_risk730_M_minus_W','abs_delta_risk730_M_minus_W','descriptive_only'])
    # Reproduce all original CT readouts, all 956 primary paths, all 239 scores
    # and the entire pre-existing 10,000-value bootstrap distribution.
    historical=path[path.endpoint.eq('risk730_abs_0.1pp')&path.arm.isin(['M19','W'])];oldpaths=frame(EXT5/'results/CT_EFFICIENCY_PATHS.tsv',dtype={'patient_id':str});oldpaths['seed']=oldpaths.seed.fillna(-1).astype(int)
    hp=historical.merge(oldpaths,left_on=['patient_id','arm','seed'],right_on=['patient_id','method','seed'],suffixes=('','_old'),validate='one_to_one');assert len(hp)==956
    eerr=float(abs(hp.E-hp.E_old).max());assert eerr<=1e-12 and np.array_equal(hp.hit,hp.hit_old)
    assert np.allclose(hp.a_star,hp.a_star_old,atol=1e-12,rtol=0,equal_nan=True)
    pc=pd.DataFrame(contrast);v=pc[pc.endpoint.eq('risk730_abs_0.1pp')&pc.contrast.eq('D_strategy')].set_index('patient_id').loc[PATIENTS].value.to_numpy();derr=float(abs(v-z['values']).max());drawerr=float(abs(v[z['indices']].mean(1)-z['draws']).max());assert max(derr,drawerr)<=1e-12
    oldrisk=frame(EXT5/'CT_RISK_BLOCKS.tsv',dtype={'patient_id':str});oldrisk=oldrisk[oldrisk.model_identity.eq(PRIMARY)];orig=frame(EXT5/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv',dtype={'patient_id':str});orig=orig[orig.model_identity.eq(PRIMARY)];rr=response[response.state_id.str.contains('_T_')].merge(oldrisk,on=['patient_id','state_id'],validate='one_to_one',suffixes=('','_old'))
    readerr=max(float(abs(rr.edited_eta-rr.eta).max()),float(abs(rr.edited_risk730-rr.risk730).max()));bb=response[response.state_id.eq('original')].merge(orig,on='patient_id',suffixes=('','_old'),validate='one_to_one');readerr=max(readerr,float(abs(bb.edited_eta-bb.eta).max()),float(abs(bb.edited_risk730-bb.risk730).max()));assert len(bb)==239 and len(rr)==3484 and readerr<=1e-10
    oldprimary=next(x for x in interval if x['endpoint']=='risk730_abs_0.1pp' and x['contrast']=='D_strategy');expected=PLAN['historical_primary'];assert max(abs(oldprimary[k]-expected[k]) for k in ['estimate','lower','upper'])<=1e-12
    js(OUT/'HISTORICAL_REPRODUCTION.json',dict(passed=True,at=now(),original_CT_readouts=239,nonzero_CT_readouts=len(rr),paths=956,patients=239,bootstrap_values=10000,max_CT_error=readerr,max_path_score_error=eerr,max_patient_contrast_error=derr,max_bootstrap_draw_error=drawerr,reproduced=oldprimary,old_other_thresholds='new derivations from old CT readouts; not previously reported external sensitivity results'))
    primary={x['contrast']:x for x in interval if x['endpoint']=='risk730_abs_0.1pp'};s19=primary['D_location_S19']['lower']>0;nxt=primary['D_location_next']['lower']>0
    js(OUT/'CLAIM_MATRIX.json',dict(location_advantage_S19_supported=s19,location_advantage_next_supported=nxt,location_advantage_across_both_rules_supported=s19 and nxt,co_primary_family_size=2,other_intervals_descriptive=True,interaction=primary['I_location_recipient'],strict_equal_area_design=False,exact_area_pairs=int(balance.exact_equal_nonzero.sum()),next_recipient_composition_equal=False,absolute_response_is_model_sensitivity=True,clinical_benefit_claim=False,source_semantics_confirmed=False,hospital_cluster_controlled=False,scientific_support_required_for_acceptance=False))
    js(OUT/'E4_COMPLETE.json',dict(passed=True,at=now(),queries=9560,paths=1912,path_endpoints=7648,patient_arm_endpoints=3824,patient_contrasts=5736,contrast_estimates=24,bootstrap_intervals=24));say('E4_COMPLETE')
if __name__=='__main__':main()
