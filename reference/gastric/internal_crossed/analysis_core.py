"""Frozen four-cell statistics. No model calls, fitting or response-dependent selection."""
from abl_utils import *

ARMS=['M19','Mnext','W','W19']
CONTRAST_NAMES=list(PLAN['contrasts']['definitions'])

def path_endpoints(curves):
    rows=[]
    for (patient,arm,seed),g in curves.groupby(['patient_id','arm','seed'],sort=False):
        assert len(g)==5 and set(g.q)==set(PLAN['q_budgets'])
        g=g.sort_values(['q','state_id']);last=g.iloc[-1]
        for ep in PLAN['endpoints']:
            hit=g[abs(g[ep['field']])>=ep['threshold']].sort_values(['actual_area_fraction_S02','q','state_id'])
            selected=hit.iloc[0] if len(hit) else None
            row=dict(patient_id=patient,source_id=g.source_id.iloc[0],arm=arm,seed=int(seed),endpoint=ep['id'],
              hit=bool(len(hit)),hit_at_max_q=bool(abs(last[ep['field']])>=ep['threshold']),
              a_star=float(selected.actual_area_fraction_S02) if selected is not None else np.nan,
              E=1-float(selected.actual_area_fraction_S02)/.025 if selected is not None else 0.,
              selected_state_id=selected.state_id if selected is not None else '',selected_q=float(selected.q) if selected is not None else np.nan,
              selected_changed_pixels=int(selected.changed_pixels) if selected is not None else np.nan,
              selected_delta_eta=float(selected.delta_eta) if selected is not None else np.nan,
              selected_delta_risk730=float(selected.delta_risk730) if selected is not None else np.nan,
              all_no_action=bool((g.changed_pixels==0).all()),path_weight=1/3 if arm.startswith('M') else 1.,n_queries=5)
            assert -.000000000001<=row['E']<=1
            rows.append(row)
    return pd.DataFrame(rows)

def patient_arms(paths):
    rows=[]
    for (patient,source,arm,ep),g in paths.groupby(['patient_id','source_id','arm','endpoint'],sort=False):
        assert len(g)==(3 if arm.startswith('M') else 1)
        rows.append(dict(patient_id=patient,source_id=source,arm=arm,endpoint=ep,E=float(g.E.mean()),
          any_hit_seed_mean=float(g.hit.mean()),max_q_hit_seed_mean=float(g.hit_at_max_q.mean()),n_seeds=len(g)))
    return pd.DataFrame(rows)

def contrasts(arms):
    rows=[]
    for ep in [x['id'] for x in PLAN['endpoints']]:
        pivot=arms[arms.endpoint.eq(ep)].pivot(index='patient_id',columns='arm',values='E').loc[PATIENTS]
        for p,r in pivot.iterrows():
            m,n,w,v=map(float,[r.M19,r.Mnext,r.W,r.W19])
            values=[m-v,n-w,m-n,v-w,(m-v)-(n-w),m-w]
            assert abs(values[4]-(values[2]-values[3]))<=1e-12
            assert max(abs(values[5]-values[0]-values[3]),abs(values[5]-values[2]-values[1]))<=1e-12
            for name,value in zip(CONTRAST_NAMES,values):rows.append(dict(patient_id=p,source_id=p.split('-')[1],endpoint=ep,contrast=name,value=value))
    return pd.DataFrame(rows)

def intervals(patient_contrasts):
    z=arrays(RUN/'inputs/bootstrap_draws.npz');points=[];interval=[]
    for (ep,name),g in patient_contrasts.groupby(['endpoint','contrast'],sort=False):
        v=g.set_index('patient_id').loc[PATIENTS].value.to_numpy(float);est=float(v.mean())
        points.append(dict(endpoint=ep,contrast=name,estimate=est,n_patients=30))
        for label,w in [('paired_patient',z['patient_weights']),('paired_source_cluster',z['cluster_patient_weights'])]:
            draws=(w@v)/w.sum(axis=1);lo,hi=np.quantile(draws,[.0125,.9875],method='linear')
            interval.append(dict(endpoint=ep,contrast=name,bootstrap=label,estimate=est,lower=float(lo),upper=float(hi),confidence=.975,
              replicates=10000,seed=2026101921,n_patients=30,co_primary=ep=='risk730_abs_0.1pp' and name in PLAN['contrasts']['co_primary']))
    return pd.DataFrame(points),pd.DataFrame(interval)

def hit_area_tables(paths):
    summary=[];pairs=[];conditional=[]
    for (ep,arm),g in paths.groupby(['endpoint','arm'],sort=False):
        hit=g[g.hit];weight=g.path_weight;hw=float(hit.path_weight.sum())
        areas=hit.a_star.to_numpy(float);weights=hit.path_weight.to_numpy(float)
        def weighted_quantile(q):
            if not len(areas):return np.nan
            order=np.argsort(areas,kind='stable');a=areas[order];w=weights[order];return float(a[np.searchsorted(np.cumsum(w),q*w.sum(),side='left')])
        summary.append(dict(endpoint=ep,arm=arm,n_patients=30,total_patient_weight=float(weight.sum()),
          any_point_hit_proportion=float((g.hit*weight).sum()/30),max_q_hit_proportion=float((g.hit_at_max_q*weight).sum()/30),
          hit_weight=hw,hit_patients=hit.patient_id.nunique(),hit_paths=len(hit),
          conditional_mean_a_star=float(np.average(areas,weights=weights)) if len(hit) else np.nan,
          conditional_median_a_star=weighted_quantile(.5),conditional_q25_a_star=weighted_quantile(.25),conditional_q75_a_star=weighted_quantile(.75),
          conditional_min_a_star=float(areas.min()) if len(hit) else np.nan,conditional_max_a_star=float(areas.max()) if len(hit) else np.nan,
          mean_E=float((g.E*weight).sum()/30),hit_risk_increase_weight=float(hit.loc[hit.selected_delta_risk730.gt(0),'path_weight'].sum()),
          hit_risk_decrease_weight=float(hit.loc[hit.selected_delta_risk730.lt(0),'path_weight'].sum()),
          hit_risk_zero_weight=float(hit.loc[hit.selected_delta_risk730.eq(0),'path_weight'].sum())))
    for ep in [x['id'] for x in PLAN['endpoints']]:
        for target,ma,wa in [('S19','M19','W19'),('next','Mnext','W')]:
            for patient in PATIENTS:
                m=paths[paths.endpoint.eq(ep)&paths.patient_id.eq(patient)&paths.arm.eq(ma)]
                w=paths[paths.endpoint.eq(ep)&paths.patient_id.eq(patient)&paths.arm.eq(wa)].iloc[0]
                for r in m.itertuples():
                    category='both_hit' if r.hit and w.hit else 'M_only' if r.hit else 'W_only' if w.hit else 'neither_hit'
                    pairs.append(dict(endpoint=ep,recipient=target,patient_id=patient,source_id=patient.split('-')[1],seed=r.seed,category=category,
                      patient_weight=1/3,M_hit=r.hit,W_hit=bool(w.hit),M_a_star=r.a_star,W_a_star=w.a_star,
                      both_hit_a_star_M_minus_W=r.a_star-w.a_star if category=='both_hit' else np.nan))
    paired=pd.DataFrame(pairs)
    for (ep,target),g in paired.groupby(['endpoint','recipient'],sort=False):
        counts={c:float(g.loc[g.category.eq(c),'patient_weight'].sum()) for c in ['both_hit','M_only','W_only','neither_hit']}
        assert abs(sum(counts.values())-30)<=1e-12
        both=g[g.category.eq('both_hit')]
        conditional.append(dict(endpoint=ep,recipient=target,**counts,total_patient_weight=30,
          both_hit_patients=both.patient_id.nunique(),both_hit_seed_pairs=len(both),
          both_hit_mean_a_star_M_minus_W=float(np.average(both.both_hit_a_star_M_minus_W,weights=both.patient_weight)) if len(both) else np.nan))
    return pd.DataFrame(summary),paired,pd.DataFrame(conditional)

def area_balance(curves):
    rows=[];exact=[]
    for patient in PATIENTS:
        for seed in PLAN['seeds']:
            for q in PLAN['q_budgets']:
                g=curves[curves.patient_id.eq(patient)&curves.q.eq(q)]
                m=g[g.arm.eq('M19')&g.seed.eq(seed)].iloc[0];w=g[g.arm.eq('W')].iloc[0]
                row=dict(patient_id=patient,source_id=patient.split('-')[1],seed=seed,q=q,original_S02_pixels=int(m.original_S02_pixels),
                  M_changed_pixels=int(m.changed_pixels),W_changed_pixels=int(w.changed_pixels),M_actual_fraction=m.actual_area_fraction_S02,
                  W_actual_fraction=w.actual_area_fraction_S02,difference_pixels=int(m.changed_pixels-w.changed_pixels),
                  difference_fraction=m.actual_area_fraction_S02-w.actual_area_fraction_S02,both_nonzero=bool(m.changed_pixels>0 and w.changed_pixels>0),
                  exact_equal_area=bool(m.changed_pixels==w.changed_pixels),valid_exact_overlap=bool(m.changed_pixels==w.changed_pixels and m.changed_pixels>0),patient_weight=1/3)
                rows.append(row)
                if row['valid_exact_overlap']:
                    for target,ma,wa in [('S19','M19','W19'),('next','Mnext','W')]:
                        a=g[g.arm.eq(ma)&g.seed.eq(seed)].iloc[0];b=g[g.arm.eq(wa)].iloc[0]
                        exact.append(dict(**row,recipient=target,M_delta_eta=a.delta_eta,W_delta_eta=b.delta_eta,
                           M_delta_risk730=a.delta_risk730,W_delta_risk730=b.delta_risk730,
                           signed_delta_eta_difference=a.delta_eta-b.delta_eta,signed_delta_risk730_difference=a.delta_risk730-b.delta_risk730,
                           absolute_delta_eta_difference=abs(a.delta_eta)-abs(b.delta_eta),absolute_delta_risk730_difference=abs(a.delta_risk730)-abs(b.delta_risk730)))
    columns=list(rows[0])+['recipient','M_delta_eta','W_delta_eta','M_delta_risk730','W_delta_risk730','signed_delta_eta_difference','signed_delta_risk730_difference','absolute_delta_eta_difference','absolute_delta_risk730_difference']
    return pd.DataFrame(rows),pd.DataFrame(exact,columns=columns)

def run_analysis():
    aliases=frame(OUT/'ALIAS_LOCK.tsv');risks=frame(OUT/'RISK_RESPONSES.parquet')
    responses=['state_id','original_eta','edited_eta','delta_eta','original_risk730','edited_risk730','delta_risk730','delta_risk730_pp']
    curves=aliases.merge(risks[responses],on='state_id',validate='many_to_one');assert len(curves)==1200
    curves['risk_direction']=np.select([curves.delta_risk730>0,curves.delta_risk730<0],['increase','decrease'],default='zero')
    save('QUERY_CURVES.parquet',curves)
    paths=save('PATH_ENDPOINTS.tsv',path_endpoints(curves));assert len(paths)==960
    arms=save('PATIENT_ARM_ENDPOINTS.tsv',patient_arms(paths));assert len(arms)==480
    pc=save('PATIENT_CONTRASTS.tsv',contrasts(arms));point,ci=intervals(pc)
    save('CONTRASTS.tsv',point);save('BOOTSTRAP_INTERVALS.tsv',ci);assert len(point)==24 and len(ci)==48
    h,p,c=hit_area_tables(paths);save('HIT_AND_AREA.tsv',h);save('PAIRED_HIT_PATHS.tsv',p);save('PAIRED_HIT_CATEGORIES.tsv',c)
    balance,exact=area_balance(curves);save('AREA_BALANCE.tsv',balance);save('EXACT_AREA_OVERLAP.tsv',exact)
    js(OUT/'EXACT_AREA_OVERLAP_SUMMARY.json',dict(nonzero_exact_pairs=int(balance.valid_exact_overlap.sum()),target_specific_rows=len(exact),
      tolerance_pixels=0,zero_equal_masks_excluded=True,description_only=True,missing_result='NA' if not len(exact) else None))
    src=[];loo=[]
    for (ep,name),g in pc.groupby(['endpoint','contrast'],sort=False):
        for source in sorted(PLAN['source_counts']):
            local=g[g.source_id.eq(source)];other=g[~g.source_id.eq(source)]
            src.append(dict(endpoint=ep,contrast=name,source_id=source,n_patients=len(local),estimate=float(local.value.mean())))
            loo.append(dict(endpoint=ep,contrast=name,omitted_source=source,n_patients=len(other),estimate=float(other.value.mean())))
    save('SOURCE_RESULTS.tsv',src);save('LEAVE_ONE_SOURCE_OUT.tsv',loo)
    primary=ci[ci.endpoint.eq('risk730_abs_0.1pp')];supported={n:bool((primary[primary.contrast.eq(n)].lower>0).all()) for n in PLAN['contrasts']['co_primary']}
    claim=dict(location_advantage_S19_supported=supported['D_location_S19'],location_advantage_next_supported=supported['D_location_next'],
      location_advantage_across_both_recipients_supported=all(supported.values()),strict_equal_area_design=False,independent_external_confirmation=False,
      primary_endpoint='risk730_abs_0.1pp',two_primary_comparisons_Bonferroni=True,other_intervals_descriptive=True,
      prior_results_seen=True,claim_scope='Frozen CT model, 30 internal evaluation patients, two fixed recipient rules and observed original-budget paths.')
    js(OUT/'CLAIM_MATRIX.json',claim);return curves,paths,arms,pc,ci

if __name__=='__main__':run_analysis()
