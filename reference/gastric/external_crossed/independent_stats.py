"""Independent Python path grouping and multinomial-weight bootstrap audit."""
from common import *

def main():
    curves=frame(OUT/'QUERY_CURVES.parquet');saved=frame(OUT/'PATH_ENDPOINTS.tsv',dtype={'patient_id':str});groups=defaultdict(list)
    for r in curves.to_dict('records'):groups[r['patient_id'],r['arm'],int(r['seed'])].append(r)
    assert len(curves)==9560 and len(groups)==1912
    out={};max_path=0.
    for key,gg in groups.items():
        assert len(gg)==5 and sorted(r['q'] for r in gg)==PLAN['q_budgets']
        for ep in PLAN['endpoints']:
            available=[]
            for r in gg:
                value=float(r[ep['field']]);assert math.isfinite(value)
                if abs(value)>=ep['threshold']:available.append(r)
            chosen=min(available,key=lambda r:(float(r['actual_fraction_S02']),float(r['q']),r['state_id'])) if available else None
            hit=chosen is not None;area=chosen['actual_fraction_S02'] if hit else None;E=1-area/.025 if hit else 0.
            last=max(gg,key=lambda r:r['q']);out[*key,ep['id']]=dict(hit=hit,a_star=area,E=E,selected_state=chosen['state_id'] if hit else '',response_sign=int(np.sign(chosen[ep['field']])) if hit else 0,max_q_hit=abs(last[ep['field']])>=ep['threshold'],positive=any(r[ep['field']]>=ep['threshold'] for r in gg),negative=any(r[ep['field']]<=-ep['threshold'] for r in gg))
    for r in saved.to_dict('records'):
        a=out[r['patient_id'],r['arm'],int(r['seed']),r['endpoint']];assert bool(r['hit'])==a['hit'] and bool(r['max_q_hit'])==a['max_q_hit'] and r['response_sign']==a['response_sign']
        err=abs(r['E']-a['E']);max_path=max(max_path,err);assert err<=1e-12
        if a['hit']:assert abs(r['a_star']-a['a_star'])<=1e-12 and r['selected_state']==a['selected_state']
        else:assert pd.isna(r['a_star']) and pd.isna(r['selected_state'])
    patient={}
    for pid in PATIENTS:
        for ep in PLAN['endpoints']:
            for arm in ['M19','Mnext','W19','W']:
                seeds=PLAN['seeds'] if arm.startswith('M') else [-1];patient[pid,arm,ep['id']]=sum(out[pid,arm,s,ep['id']]['E'] for s in seeds)/len(seeds)
    pa=frame(OUT/'PATIENT_ARM_ENDPOINTS.tsv',dtype={'patient_id':str});assert len(pa)==3824
    max_patient=max(abs(r['E']-patient[r['patient_id'],r['arm'],r['endpoint']]) for r in pa.to_dict('records'));assert max_patient<=1e-12
    values={};pc=frame(OUT/'PATIENT_CONTRASTS.tsv',dtype={'patient_id':str});assert len(pc)==5736
    for pid in PATIENTS:
        for ep in PLAN['endpoints']:
            a,b,c,d=[patient[pid,x,ep['id']] for x in ['M19','Mnext','W19','W']]
            vv=[a-c,b-d,a-b,c-d,a-b-c+d,a-d]
            for name,value in zip(['D_location_S19','D_location_next','D_recipient_M','D_recipient_W','I_location_recipient','D_strategy'],vv):values[pid,ep['id'],name]=value
    max_contrast=max(abs(r['value']-values[r['patient_id'],r['endpoint'],r['contrast']]) for r in pc.to_dict('records'));assert max_contrast<=1e-12
    # Independent implementation converts sampled indices to multiplicities,
    # then uses synchronized weighted sums for all 24 statistics.
    z=arrays(PLAN['bootstrap']['frozen_file']);indices=z['indices'];assert list(z['patient_ids'])==PATIENTS and np.array_equal(indices,np.random.default_rng(2026102202).integers(0,239,(10000,239)))
    frequency=np.zeros((10000,239),np.int32)
    for i,row in enumerate(indices):
        for index in row:frequency[i,int(index)]+=1
    intervals=rows(OUT/'BOOTSTRAP_INTERVALS.tsv');assert len(intervals)==24
    stored=arrays(RUN/'datasets/BOOTSTRAP_CONTRAST_DRAWS.npz');drawmap={n:x for n,x in zip(stored['names'],stored['values'])};max_boot=max_interval=0.
    for r in intervals:
        v=np.array([values[pid,r['endpoint'],r['contrast']] for pid in PATIENTS]);draw=frequency@v/239
        lo,hi=np.percentile(draw,[1.25,98.75],method='linear');error=max(abs(float(v.mean())-r['estimate']),abs(lo-r['lower']),abs(hi-r['upper']));max_interval=max(max_interval,error);assert error<=1e-12
        berr=float(abs(draw-drawmap[r['endpoint']+'|'+r['contrast']]).max());max_boot=max(max_boot,berr);assert berr<=1e-12
        if r['endpoint']=='risk730_abs_0.1pp' and r['contrast']=='D_strategy':assert np.max(abs(draw-z['draws']))<=1e-12
    categories=frame(OUT/'PAIRED_HIT_CATEGORIES.tsv').to_dict('records');assert len(categories)==32
    for ep in PLAN['endpoints']:
        for rule,ma,wa in [('S19','M19','W19'),('next','Mnext','W')]:
            groups={c:[] for c in ['both_hit','M_only','W_only','neither_hit']}
            for pid in PATIENTS:
                for seed in PLAN['seeds']:
                    m,w=out[pid,ma,seed,ep['id']],out[pid,wa,-1,ep['id']];category=('both_hit' if w['hit'] else 'M_only') if m['hit'] else ('W_only' if w['hit'] else 'neither_hit');groups[category].append((pid,m,w))
            assert sum(map(len,groups.values()))==717
            for cat,xx in groups.items():
                r=next(r for r in categories if (r['endpoint'],r['rule'],r['category'])==(ep['id'],rule,cat));assert abs(r['patient_weight']-len(xx)/3)<=1e-12 and r['patients_involved']==len({p for p,_,_ in xx})
                if cat=='both_hit' and xx:
                    difference=[m['a_star']-w['a_star'] for _,m,w in xx];assert abs(r['conditional_mean_M_minus_W_a_star']-np.mean(difference))<=1e-12 and abs(r['conditional_median_M_minus_W_a_star']-np.median(difference))<=1e-12
    for r in rows(OUT/'HIT_AND_AREA.tsv'):
        seedvalues=[(p,s,out[p,r['arm'],s,r['endpoint']]) for p in PATIENTS for s in (PLAN['seeds'] if r['arm'].startswith('M') else [-1])];w=1/3 if r['arm'].startswith('M') else 1
        hits=[(p,x) for p,s,x in seedvalues if x['hit']];assert abs(r['hit_weight']-len(hits)*w)<=1e-12 and r['hit_patients']==len({p for p,x in hits})
        assert abs(r['max_q_hit_weight']-sum(x['max_q_hit'] for p,s,x in seedvalues)*w)<=1e-12
        if hits:
            aa=[x['a_star'] for p,x in hits];assert abs(r['conditional_mean_a_star']-np.mean(aa))<=1e-12 and abs(r['conditional_median_a_star']-np.median(aa))<=1e-12
            assert abs(r['conditional_q25_a_star']-np.quantile(aa,.25,method='linear'))<=1e-12 and abs(r['conditional_q75_a_star']-np.quantile(aa,.75,method='linear'))<=1e-12
        assert abs(r['positive_selected_hit_weight']-sum(x['response_sign']>0 for p,x in hits)*w)<=1e-12
        assert abs(r['negative_selected_hit_weight']-sum(x['response_sign']<0 for p,x in hits)*w)<=1e-12
        assert abs(r['mixed_attaining_path_weight']-sum(x['positive'] and x['negative'] for p,s,x in seedvalues)*w)<=1e-12
    balance=frame(OUT/'AREA_BALANCE.tsv',dtype={'patient_id':str});assert len(balance)==3585;exact=frame(OUT/'EXACT_AREA_OVERLAP.tsv',dtype={'patient_id':str});assert len(exact)==2*int(balance.exact_equal_nonzero.sum())
    query={(r['patient_id'],r['arm'],int(r['seed']),r['q']):r for r in curves.to_dict('records')}
    for r in balance.to_dict('records'):
        m,w=query[r['patient_id'],'M19',int(r['seed']),r['q']],query[r['patient_id'],'W',-1,r['q']]
        assert r['M_changed_pixels']==m['changed_pixels'] and r['W_changed_pixels']==w['changed_pixels']
        assert bool(r['exact_equal_nonzero'])==(m['changed_pixels']==w['changed_pixels'] and m['changed_pixels']>0)
        assert abs(r['M_actual_fraction']-m['actual_fraction_S02'])<=1e-12 and abs(r['W_actual_fraction']-w['actual_fraction_S02'])<=1e-12
    for r in exact.to_dict('records'):
        ma,wa=('M19','W19') if r['rule']=='S19' else ('Mnext','W');m,w=query[r['patient_id'],ma,int(r['seed']),r['q']],query[r['patient_id'],wa,-1,r['q']]
        assert m['changed_pixels']==w['changed_pixels']==r['changed_pixels'] and r['changed_pixels']>0
        for field in ['eta','risk730']:
            assert abs(r['delta_'+field+'_M_minus_W']-(m['delta_'+field]-w['delta_'+field]))<=1e-12
            assert abs(r['abs_delta_'+field+'_M_minus_W']-(abs(m['delta_'+field])-abs(w['delta_'+field])))<=1e-12
    js(OUT/'INDEPENDENT_STATISTICS_ACCEPTANCE.json',dict(passed=True,at=now(),independent_path_algorithm=True,independent_multinomial_weight_bootstrap=True,queries=9560,paths=1912,path_endpoints=7648,patient_arm_rows=3824,patient_contrast_rows=5736,intervals=24,max_path_error=max_path,max_patient_error=max_patient,max_contrast_error=max_contrast,max_bootstrap_error=max_boot,max_interval_error=max_interval,weighted_hit_categories=True,conditional_denominators=True,exact_area_rows=len(exact),no_production_scoring_import=True));say('INDEPENDENT_STATISTICS_PASS')
if __name__=='__main__':main()
