"""C2-C4 and common-budget states: full frozen prediction of every distinct input."""
from common import *
def main():
    assert (OUT/'C1_COMPLETE.json').exists();freeze=json.loads((RUN/'locks/MODEL_FREEZE.json').read_text())
    for entry in freeze['files']:assert sha(entry['path'])==entry['sha256']
    h.RidgeCox.fit=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('Models frozen for all B interventions'))
    d=data();inter=pd.read_csv(OUT/'interventions.tsv',sep='\t');states=pd.read_parquet(OUT/'input_states.parquet').set_index('state_id');constants=pd.read_csv(track(PRIOR/'results/fit_eta_constants.tsv'),sep='\t')
    prior=pd.read_csv(track(PRIOR/'results/interventions_AP.tsv'),sep='\t');oldstates=set()
    for row in prior.itertuples():
        pairs=sorted((TYPES.index(k),int(v)) for k,v in json.loads(row.count_after_json).items() if int(v)!=d['counts'][row.row_index,TYPES.index(k)])
        oldstates.add(f'p{row.row_index}|'+(','.join(f'{j}:{v}' for j,v in pairs) if pairs else 'original'))
    validation=[];representation=[];joint=[];response_index=[]
    for slot,s in enumerate(d['scopes']):
        tr=np.asarray(s['train']);te=np.asarray(s['test']);ri=s['repeat'] if slot<25 else 5;ev='development' if slot<25 else 'source';tepos={int(pi):k for k,pi in enumerate(te)}
        labels=inter[inter.row_index.isin(te)];responses=[];ledgers=[]
        for bg in BG:
            for rep in REPS:
                b=load(RUN/f'models/final/s{slot:02d}/{bg}_{rep}.pkl');n=len(b['types']);raw=d['raw16'] if n==16 else d['raw'];chosen=labels if rep=='EXT16' else labels[labels.required_representation=='ALL']
                sid=chosen.state_id.drop_duplicates().tolist();st=states.loc[sid];pi=st.row_index.to_numpy(int);positions=np.array([tepos[int(v)] for v in pi]);before=raw[pi].copy();after=before.copy();changed=[];counts_after=d['counts'][pi,:n].copy()
                for k,row in enumerate(st.itertuples()):
                    pairs=json.loads(row.changed_counts_json);permitted=[]
                    for j,count in pairs:
                        assert j<n and count>=0 and count==int(count)
                        op=d['m']['opportunities'][pi[k],d['orders16'][j]];assert count==0 or op>0
                        counts_after[k,j]=count
                        after[k,j]=np.log1p(count/d['m']['areas'][pi[k]]);after[k,j+n]=np.sqrt(count/op) if op>0 else 0;permitted +=[j,j+n]
                    rest=after[k].copy();rest[permitted]=before[k,permitted];assert np.array_equal(rest,before[k])
                    mask=np.ones(2*n,bool);mask[permitted]=False;assert np.array_equal(after[k,mask],before[k,mask])
                    changed.append(permitted)
                recomputed=raw_from_counts(counts_after,d['m']['areas'][pi],d['m']['opportunities'][pi],d['orders16'][:n])
                assert np.max(abs(recomputed-after))<1e-12
                restored_counts=counts_after.copy()
                for k,row in enumerate(st.itertuples()):
                    for j,v in json.loads(row.changed_counts_json):restored_counts[k,j]=d['counts'][pi[k],j]
                assert np.array_equal(restored_counts,d['counts'][pi,:n])
                restored_raw=raw_from_counts(restored_counts,d['m']['areas'][pi],d['m']['opportunities'][pi],d['orders16'][:n]);assert np.array_equal(restored_raw,before)
                x0=transform(before,b['state']);x1=transform(after,b['state']);replayed_inc0=x0@b['beta'];inc0=b['increment'][positions];assert np.max(abs(replayed_inc0-inc0))<1e-10;inc1=b['model'].predict(x1) if 'model' in b else x1@b['beta'];full_de=inc1-inc0
                w=b['raw_coefficients'];parts=(after-before)*w;de=parts.sum(1);etaerr=float(abs(full_de-de).max());assert etaerr<1e-10
                baselines=b['base_survival'][positions];sv0=b['heldout_survival'][positions];assert np.max(abs(anchor(baselines,inc0)-sv0))<1e-10;sv1=anchor(baselines,inc1);svproj=projected_survival(baselines,inc0,de);perr=float(abs(sv1-svproj).max());assert perr<1e-10
                zeros=np.array([not p for p in changed]);zeroerr=float(abs(sv1[zeros]-sv0[zeros]).max(initial=0));assert zeroerr<=1e-12
                sv1[zeros]=sv0[zeros];de[zeros]=0
                r0=1-sv0[:,-1];r1=1-sv1[:,-1];dr=100*(r1-r0);assert np.isfinite(dr).all() and np.all((r1>=0)&(r1<=1))
                lo=raw[tr].min(0);hi=raw[tr].max(0);out=(after<lo-1e-12)|(after>hi+1e-12);outbefore=(before<lo-1e-12)|(before>hi+1e-12);active=abs(after-before)>0;ood=((out|outbefore)&active).any(1);new_ood=(out&~outbefore&active).any(1)
                const=float(constants[(constants.slot==slot)&(constants.model==('CT_PEAK_PLUS_AP_ON' if bg=='CT' else 'T_EXT_AP_ON'))].log_cumulative_hazard_constant.iloc[0]);baseeta=b['base_logH'][positions]-const
                cache=pd.DataFrame(dict(state_id=sid,slot=slot,bg=bg,representation=rep,evaluation=ev,repeat=ri,original_eta=baseeta+inc0,perturbed_eta=baseeta+inc1,original_risk730=r0,perturbed_risk730=r1,delta_eta=de,delta_risk730_pp=dr,delta_eta_A=parts[:,:n].sum(1),delta_eta_P_num=parts[:,n:].sum(1),outside_training_range=ood,baseline_target_outside_training_range=(outbefore&active).any(1),after_target_outside_training_range=(out&active).any(1),baseline_any_AP_outside_training_range=outbefore.any(1),newly_outside_training_range=new_ood,original_survival_saturated=(sv0[:,-1]==0)|(sv0[:,-1]==1),input_origin=['OLD9_existing_state_replay' if x in oldstates else 'OLD9_new_prespecified_budget_point' for x in sid] if rep=='OLD9' else 'new_frozen_'+rep))
                merged=chosen.merge(cache,on='state_id',validate='many_to_one');coorlookup={v:k for k,v in enumerate(sid)}
                keep=set(map(int,b['state']['keep']));donorA=[];donorP=[];recA=[];recP=[];indep=[];support_both=[];sources_both=[]
                for row in merged.itertuples():
                    k=coorlookup[row.state_id];jd=TYPES.index(row.donor) if row.donor in TYPES else None;jr=TYPES.index(row.recipient) if row.recipient in TYPES else None
                    donorA.append(parts[k,jd] if jd is not None else 0.);donorP.append(parts[k,jd+n] if jd is not None else 0.);recA.append(parts[k,jr] if jr is not None else 0.);recP.append(parts[k,jr+n] if jr is not None else 0.)
                    available=(jd is None or jd in keep or jd+n in keep) and (jr is None or jr in keep or jr+n in keep);indep.append('independently_represented' if available else 'missing_independent_type_coordinate')
                    present=(d['counts'][tr,jd]>0)&(d['counts'][tr,jr]>0) if jr is not None else np.zeros(len(tr),bool)
                    support_both.append(int(present.sum()));sources_both.append(d['patients'].source_id.iloc[tr[present]].nunique())
                merged['delta_eta_donor_A']=donorA;merged['delta_eta_donor_P_num']=donorP;merged['delta_eta_recipient_A']=recA;merged['delta_eta_recipient_P_num']=recP;merged['representation_status']=indep;merged['joint_training_holders']=support_both;merged['joint_training_sources']=sources_both;merged['joint_support_status']=np.where((merged.joint_training_holders==0)&merged.recipient.notna(),'no_observed_joint_training_holders','joint_training_counts_recorded')
                # Numeric ledger is normalized by state and reused by labelled operations.
                for k,state_id in enumerate(sid):
                    for j in np.flatnonzero(active[k]):
                        ledgers.append(dict(state_id=state_id,slot=slot,bg=bg,representation=rep,row_index=int(pi[k]),type=b['types'][j%n],coordinate='A' if j<n else 'P_num',raw_before=float(before[k,j]),raw_after=float(after[k,j]),standardized_before=float(x0[k,list(b['state']['keep']).index(j)]) if j in keep else None,standardized_after=float(x1[k,list(b['state']['keep']).index(j)]) if j in keep else None,raw_coefficient=float(w[j]),delta_eta=float(parts[k,j]),training_min=float(lo[j]),training_max=float(hi[j]),before_outside=bool(outbefore[k,j]),after_outside=bool(out[k,j]),independently_retained=j in keep,change_role='target',non_target_raw_exact=True))
                for op,g in merged.groupby('operation'):
                    representation.append(dict(slot=slot,bg=bg,representation=rep,operation=op,patient_states=len(g),independent_states=int((g.representation_status=='independently_represented').sum()),not_independent_states=int((g.representation_status!='independently_represented').sum()),outside_training_states=int(g.outside_training_range.sum()),joint_training_holders_min=int(g.joint_training_holders.min()),joint_training_holders_max=int(g.joint_training_holders.max()),graph_feasibility='not_established_L1'))
                responses.append(merged)
                validation.append(dict(slot=slot,bg=bg,representation=rep,unique_input_states=len(sid),labelled_interventions=len(merged),delta_eta_accounting_max_error=etaerr,full_survival_max_error=perr,zero_dose_max_error=zeroerr,original_saturated_probability_states=int(((sv0[:,-1]==0)|(sv0[:,-1]==1)).sum()),projection_method='log_cumulative_hazard_before_final_probability_rounding',count_identity_exact=True,nonnegative_integer_exact=True,non_target_raw_exact=True,restoration_raw_exact=True,status='passed'))
        rsp=save(f'risk_responses_s{slot:02d}.parquet',pd.concat(responses,ignore_index=True));save(f'feature_change_ledger_s{slot:02d}.parquet',ledgers)
        response_index.append(dict(slot=slot,response_path=str(OUT/f'risk_responses_s{slot:02d}.parquet'),ledger_path=str(OUT/f'feature_change_ledger_s{slot:02d}.parquet'),labelled_rows=len(rsp)))
        say('C2_C3_C4_FROZEN_PREDICTED',slot=slot,rows=len(rsp))
    save('risk_response_index.tsv',response_index);save('B_full_pipeline_validation.tsv',validation);save('representation_audit.tsv',representation)
    import pyarrow.parquet as pq
    for name in ['risk_responses','feature_change_ledger']:
        writer=None
        try:
            for slot in range(30):
                table=pq.read_table(OUT/f'{name}_s{slot:02d}.parquet')
                if writer is None:writer=pq.ParquetWriter(OUT/f'{name}.parquet',table.schema,compression='zstd')
                writer.write_table(table)
        finally:
            if writer is not None:writer.close()
    for entry in freeze['files']:assert sha(entry['path'])==entry['sha256']
    js(OUT/'C2_C4_COMPLETE.json',dict(status='passed',completed_at=now(),all_unique_states_full_pipeline_verified=True,models_immutable=True,new_fits_during_B=0,primary_operations=7,supplementary_operations=4,accounting_max_error=max(x['delta_eta_accounting_max_error'] for x in validation),probability_max_error=max(x['full_survival_max_error'] for x in validation),unique_state_fit_predictions=sum(x['unique_input_states'] for x in validation),labelled_response_rows=sum(x['labelled_interventions'] for x in validation)))
    say('C2_C3_C4_COMPLETE')
if __name__=='__main__':main()
