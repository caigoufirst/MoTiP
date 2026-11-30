"""Independent scalar scoring, contrasts and index-based paired bootstraps."""
from abl_utils import *

def main():
    verify_lock();a=frame(OUT/'ALIAS_LOCK.tsv');r=frame(OUT/'RISK_RESPONSES.parquet').set_index('state_id')
    stored=frame(OUT/'PATH_ENDPOINTS.tsv').set_index(['patient_id','arm','seed','endpoint'])
    arms=frame(OUT/'PATIENT_ARM_ENDPOINTS.tsv').set_index(['patient_id','arm','endpoint'])
    patient=frame(OUT/'PATIENT_CONTRASTS.tsv').set_index(['patient_id','endpoint','contrast'])
    ci=frame(OUT/'BOOTSTRAP_INTERVALS.tsv').set_index(['endpoint','contrast','bootstrap']);points=frame(OUT/'CONTRASTS.tsv').set_index(['endpoint','contrast'])
    independent={};records=[];armmeans={};bykey={(x.patient_id,x.arm,int(x.seed),float(x.q)):x for x in a.itertuples()}
    maxerror=0.;rowcount=0
    for p in PATIENTS:
        for arm,seeds in [('M19',PLAN['seeds']),('Mnext',PLAN['seeds']),('W',[-1]),('W19',[-1])]:
            for ep in PLAN['endpoints']:
                scores=[]
                for seed in seeds:
                    candidates=[]
                    for q in PLAN['q_budgets']:
                        alias=bykey[(p,arm,seed,q)];response=r.loc[alias.state_id]
                        # Read the independently recomputed new response before scoring.
                        if alias.is_new_state:
                            ip=read(RUN/'datasets/states'/alias.state_id/'INDEPENDENT_ACCEPTANCE.json')['independent_prediction']
                            for field in ['eta','risk730']:assert abs(ip[field]-response['edited_'+field])<=1e-10
                        delta=float(response[ep['field']]);area=int(alias.changed_pixels)/int(alias.original_S02_pixels)
                        if abs(delta)>=ep['threshold']:candidates.append((area,q,alias.state_id))
                    best=sorted(candidates)[0] if candidates else None;hit=best is not None;star=best[0] if hit else None;score=1-star/0.025 if hit else 0.
                    row=stored.loc[(p,arm,seed,ep['id'])];assert bool(row.hit)==hit
                    assert pd.isna(row.a_star) if not hit else abs(float(row.a_star)-star)<=1e-12
                    assert abs(float(row.E)-score)<=1e-12 and (not hit or row.selected_state_id==best[2])
                    last=bykey[(p,arm,seed,.025)];maxhit=abs(float(r.loc[last.state_id,ep['field']]))>=ep['threshold'];assert bool(row.hit_at_max_q)==maxhit
                    independent[(p,arm,seed,ep['id'])]=dict(E=score,hit=hit,a_star=star,maxhit=maxhit)
                    scores.append(score);rowcount+=1
                    records.append(dict(patient_id=p,arm=arm,seed=seed,endpoint=ep['id'],E=score,hit=hit,a_star=star))
                mean=sum(scores)/len(scores);armmeans[(p,arm,ep['id'])]=mean
                assert abs(arms.loc[(p,arm,ep['id']),'E']-mean)<=1e-12
    assert rowcount==960 and len(armmeans)==480
    save('K5_INDEPENDENT_PATH_ENDPOINTS.tsv',records)
    draws=arrays(RUN/'inputs/bootstrap_draws.npz');rng=np.random.default_rng(2026101921)
    pix=rng.integers(0,30,(10000,30));six=rng.integers(0,4,(10000,4))
    assert np.array_equal(pix,draws['patient_indices']) and np.array_equal(six,draws['source_indices'])
    sourceids=np.array([p.split('-')[1] for p in PATIENTS]);sources=sorted(PLAN['source_counts']);ind_intervals=[];patientrecords=[]
    for ep in [e['id'] for e in PLAN['endpoints']]:
        differences={k:[] for k in PLAN['contrasts']['definitions']}
        for p in PATIENTS:
            m=armmeans[(p,'M19',ep)];n=armmeans[(p,'Mnext',ep)];w=armmeans[(p,'W',ep)];v=armmeans[(p,'W19',ep)]
            values={'D_location_S19':m-v,'D_location_next':n-w,'D_recipient_M':m-n,'D_recipient_W':v-w,
              'I_location_recipient':m-v-n+w,'D_strategy':m-w}
            assert abs(values['I_location_recipient']-(values['D_recipient_M']-values['D_recipient_W']))<=1e-12
            for name,value in values.items():
                assert abs(patient.loc[(p,ep,name),'value']-value)<=1e-12;differences[name].append(value)
                patientrecords.append(dict(patient_id=p,endpoint=ep,contrast=name,value=value))
        for name,values in differences.items():
            v=np.asarray(values);mean=float(sum(values)/30);assert abs(points.loc[(ep,name),'estimate']-mean)<=1e-12
            patientdraw=v[pix].mean(axis=1)
            sourcesums=np.array([v[sourceids==s].sum() for s in sources]);sourcesizes=np.array([(sourceids==s).sum() for s in sources])
            sourcedraw=sourcesums[six].sum(axis=1)/sourcesizes[six].sum(axis=1)
            for label,boot in [('paired_patient',patientdraw),('paired_source_cluster',sourcedraw)]:
                ordered=np.sort(boot);bounds=[]
                for q in [.0125,.9875]:
                    x=q*(len(ordered)-1);j=math.floor(x);fraction=x-j;bounds.append(float(ordered[j]+fraction*(ordered[min(j+1,len(ordered)-1)]-ordered[j])))
                row=ci.loc[(ep,name,label)];error=max(abs(row.lower-bounds[0]),abs(row.upper-bounds[1]),abs(row.estimate-mean));assert error<=1e-12
                maxerror=max(maxerror,error);ind_intervals.append(dict(endpoint=ep,contrast=name,bootstrap=label,estimate=mean,lower=bounds[0],upper=bounds[1]))
    save('K5_INDEPENDENT_CONTRASTS.tsv',patientrecords);save('K5_INDEPENDENT_INTERVALS.tsv',ind_intervals)
    # Independently check conditional denominators, weighted hits and pair categories.
    hit=frame(OUT/'HIT_AND_AREA.tsv').set_index(['endpoint','arm']);categories=frame(OUT/'PAIRED_HIT_CATEGORIES.tsv').set_index(['endpoint','recipient'])
    for ep in [e['id'] for e in PLAN['endpoints']]:
        for arm in ['M19','Mnext','W','W19']:
            keys=[k for k in independent if k[1]==arm and k[3]==ep];weight=1/3 if arm.startswith('M') else 1
            total=sum(weight for k in keys if independent[k]['hit']);maxhits=sum(weight for k in keys if independent[k]['maxhit']);hr=hit.loc[(ep,arm)]
            assert abs(hr.hit_weight-total)<=1e-12 and abs(hr.any_point_hit_proportion-total/30)<=1e-12 and abs(hr.max_q_hit_proportion-maxhits/30)<=1e-12
            patients={k[0] for k in keys if independent[k]['hit']};assert hr.hit_patients==len(patients)
            area=sum(independent[k]['a_star']*weight for k in keys if independent[k]['hit'])/total if total else None
            assert pd.isna(hr.conditional_mean_a_star) if area is None else abs(hr.conditional_mean_a_star-area)<=1e-12
        for target,ma,wa in [('S19','M19','W19'),('next','Mnext','W')]:
            counts=Counter();both=[]
            for p in PATIENTS:
                w=independent[(p,wa,-1,ep)]
                for seed in PLAN['seeds']:
                    m=independent[(p,ma,seed,ep)];c='both_hit' if m['hit'] and w['hit'] else 'M_only' if m['hit'] else 'W_only' if w['hit'] else 'neither_hit'
                    counts[c]+=1/3
                    if c=='both_hit':both.append(m['a_star']-w['a_star'])
            cr=categories.loc[(ep,target)]
            for c in ['both_hit','M_only','W_only','neither_hit']:assert abs(cr[c]-counts[c])<=1e-12
            if both:assert abs(cr.both_hit_mean_a_star_M_minus_W-sum(both)/len(both))<=1e-12
    balance=frame(OUT/'AREA_BALANCE.tsv');assert len(balance)==450;exactcount=0
    for row in balance.itertuples():
        m=bykey[(row.patient_id,'M19',row.seed,row.q)];w=bykey[(row.patient_id,'W',-1,row.q)]
        assert row.M_changed_pixels==m.changed_pixels and row.W_changed_pixels==w.changed_pixels
        assert row.exact_equal_area==(m.changed_pixels==w.changed_pixels) and row.both_nonzero==(min(m.changed_pixels,w.changed_pixels)>0)
        exactcount+=bool(m.changed_pixels==w.changed_pixels and m.changed_pixels>0)
    exact=frame(OUT/'EXACT_AREA_OVERLAP.tsv');assert len(exact)==2*exactcount
    for row in exact.itertuples():
        ma,wa=('M19','W19') if row.recipient=='S19' else ('Mnext','W')
        m=r.loc[bykey[(row.patient_id,ma,row.seed,row.q)].state_id];w=r.loc[bykey[(row.patient_id,wa,-1,row.q)].state_id]
        assert max(abs(row.signed_delta_eta_difference-(m.delta_eta-w.delta_eta)),abs(row.signed_delta_risk730_difference-(m.delta_risk730-w.delta_risk730)),
          abs(row.absolute_delta_eta_difference-(abs(m.delta_eta)-abs(w.delta_eta))),abs(row.absolute_delta_risk730_difference-(abs(m.delta_risk730)-abs(w.delta_risk730))))<=1e-12
    src=frame(OUT/'SOURCE_RESULTS.tsv');loo=frame(OUT/'LEAVE_ONE_SOURCE_OUT.tsv')
    for row in src.itertuples():
        vals=[x['value'] for x in patientrecords if x['endpoint']==row.endpoint and x['contrast']==row.contrast and x['patient_id'].split('-')[1]==row.source_id]
        assert len(vals)==row.n_patients and abs(sum(vals)/len(vals)-row.estimate)<=1e-12
    for row in loo.itertuples():
        vals=[x['value'] for x in patientrecords if x['endpoint']==row.endpoint and x['contrast']==row.contrast and x['patient_id'].split('-')[1]!=row.omitted_source]
        assert len(vals)==row.n_patients and abs(sum(vals)/len(vals)-row.estimate)<=1e-12
    claim=read(OUT/'CLAIM_MATRIX.json');flags={}
    for target,name in [('S19','D_location_S19'),('next','D_location_next')]:
        flags[target]=all(x['lower']>0 for x in ind_intervals if x['endpoint']=='risk730_abs_0.1pp' and x['contrast']==name)
        assert claim['location_advantage_'+target+'_supported']==flags[target]
    assert claim['location_advantage_across_both_recipients_supported']==all(flags.values())
    result=dict(passed=True,at=now(),path_rows=960,patient_arm_rows=480,patient_contrasts=720,contrast_estimates=24,intervals=48,
      max_interval_error=maxerror,independent_minimum_observed_hit_areas=True,independent_index_bootstrap=True,
      source_patient_weighting_exact=True,hit_and_area_denominators_verified=True,all_algebra_verified=True,exact_area_pairs=exactcount)
    js(OUT/'K5_STATISTICS_ACCEPTANCE.json',result);say('INDEPENDENT_STATISTICS_PASS',**result)

if __name__=='__main__':main()
