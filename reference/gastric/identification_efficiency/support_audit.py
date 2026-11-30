"""I0: saved-only support/contribution audit, bounded by one original patient."""
from frozen_forward import *
from parquet_stream import merge_parquet

V113=Path(read(RUN/'protocol/TISSUE_PILOT_CONFIG.json')['sources']['V113'])
CATEGORIES=['unchanged_preexisting_outside','changed_both_inside','changed_newly_outside','changed_outside_to_inside','changed_both_outside']

def frozen_coarse_maps(ff,path,multiplier=1.):
    """Read only persisted parameter matrices; no feature or prediction call."""
    bone=ff.bundle(path);features=bone['features']
    if 'generators' in features:
        assert len(features['generators'])==1
        gen=ff.bundle(Path(bone['context'])/'generators'/(features['generators'][0]+'.pkl'))
        return frozen_coarse_maps(ff,gen['full_model_path'],multiplier*float(bone['model'].coef_[0]/gen['scale']))
    parts=[];offset=0
    for bank,keep in zip(features['banks'],features['keeps']):
        st=ff.bundle(Path(bone['context'])/'transforms'/(bank+'.pkl'))
        assert np.array_equal(st['training_rows'],bone['training_rows'])
        L=np.zeros((len(st['positions']),len(st['factor_groups'])));start=0
        for block in st['blocks']:
            k=block['loadings'].shape[1];L[np.ix_(block['positions'],np.arange(start,start+k))]=block['loadings'];start+=k
        assert start==L.shape[1];L=L[:,keep];beta=bone['model'].coef_[offset:offset+L.shape[1]];offset+=L.shape[1]
        parts.append(dict(bank=bank,ids=st['ids'],raw_positions=st['positions'],standardized_coefficients=L@beta,delta_multiplier=multiplier,mean=st['mean'],scale=st['scale']))
    return parts

def coordinate_map(ds,ff):
    rows=[]
    for key,b in ds.bundles.items():
        identity='%s/%s/slot%d'%(key[1],key[2],key[0]); st=b['state']
        n=len(st.get('raw_columns',[])) or len(b['types'])*2
        coef=ds.rawcoef(b,n)
        for j in range(n):
            name=st['raw_columns'][j] if 'raw_columns' in st else b['types'][j%len(b['types'])]+('_A' if j<len(b['types']) else '_P_num')
            q=np.flatnonzero(st['keep']==j)
            rows.append(dict(model_identity=identity,component='AP_registered_raw',coordinate_index=j,raw_index=j,coordinate=name,
                retained_model_coordinate=bool(len(q)),mean=float(st['mean'][q[0]]) if len(q) else 0.,scale=float(st['scale'][q[0]]) if len(q) else 1.,
                contribution_coefficient=float(coef[j]),raw_coefficient=float(coef[j]),mapping_contract='AP raw_index == range coordinate_index'))
        for part in frozen_coarse_maps(ff,b['bone_path']):
            bank=part['bank'];ids=part['ids'];nf=len(ids)
            for q,j in enumerate(part['raw_positions']):
                j=int(j);name='family_'+str(ids[j]) if bank=='area' else ('coverage_family_'+str(ids[j]) if j<nf else 'concentration_family_'+str(ids[j-nf]) if j<2*nf else 'valid_root_'+str(j-2*nf) if j<2*nf+ds.ng else 'empty_root_'+str(j-2*nf-ds.ng))
                coef=float(part['standardized_coefficients'][q]*part['delta_multiplier'])
                rows.append(dict(model_identity=identity,component=bank+'_standardized',coordinate_index=q,raw_index=j,coordinate=bank+':'+name,
                    retained_model_coordinate=True,mean=float(part['mean'][q]),scale=float(part['scale'][q]),
                    contribution_coefficient=coef,raw_coefficient=coef/part['scale'][q],mapping_contract='inverse frozen raw_positions: raw_index -> standardized retained position'))
    mapping=pd.DataFrame(rows)
    assert not mapping.duplicated(['model_identity','component','coordinate_index']).any()
    assert not mapping.duplicated(['model_identity','component','raw_index']).any()
    save('support_coordinate_mapping.tsv',mapping)
    return mapping

def classify(d):
    c=np.select([~d.changed & d.before_outside,d.changed & ~d.before_outside & ~d.after_outside,
        d.changed & ~d.before_outside & d.after_outside,d.changed & d.before_outside & ~d.after_outside,
        d.changed & d.before_outside & d.after_outside],CATEGORIES,default='unchanged_inside')
    return c

def main():
    ds=Repository();ff=FrozenForward(ds);mapping=coordinate_map(ds,ff)
    response=frame(V113/'results/mask_responses.parquet')
    statecols=['mask_id','patient_id','model_identity'];original=response.copy()
    for col in ['delta_eta','original_eta','edited_eta','original_risk730','edited_risk730']:
        assert response.groupby(statecols)[col].nunique().max()==1
    response=response.drop_duplicates(statecols);assert len(response)==11484
    paths=[];states=[];maxerrors=defaultdict(float);total_rows=0
    mapraw=mapping.rename(columns={'coordinate_index':'mapped_index','coordinate':'mapped_name','raw_coefficient':'mapped_raw_coefficient'})
    for patient,pr in response.groupby('patient_id',sort=True):
        folder=V113/'cache/patient_results'/patient
        ledger=frame(folder/'input_block_ledger_registered.parquet')
        ledger['component']=np.select([ledger.block.eq('coarse_global'),ledger.block.eq('coarse_local_and_flags')],['area_standardized','area_local_standardized'],default='AP_registered_raw')
        key=statecols+['component','raw_index']
        for col in ['raw_before','raw_after','delta_eta','raw_coefficient']:
            assert ledger.groupby(key)[col].nunique(dropna=False).max()==1,(patient,col,'duplicate disagreement')
        ledger=ledger.drop_duplicates(key)
        ledger=ledger.merge(mapraw,on=['model_identity','component','raw_index'],how='left',validate='many_to_one',indicator=True)
        assert ledger._merge.eq('both').all()
        assert ledger.coordinate.eq(ledger.mapped_name).all()
        maxerrors['raw_coefficient']=max(maxerrors['raw_coefficient'],float(abs(ledger.raw_coefficient-ledger.mapped_raw_coefficient).max()))
        assert np.allclose(ledger.raw_coefficient,ledger.mapped_raw_coefficient,rtol=1e-12,atol=1e-12)
        ledger['coordinate_index']=ledger.mapped_index
        ranges=frame(folder/'training_input_range_audit.parquet')
        rk=statecols+['component','coordinate_index']
        ranges=ranges.drop_duplicates(rk)
        mapped=mapping[['model_identity','component','coordinate_index','raw_index','coordinate','contribution_coefficient','mean','scale']]
        d=ranges.merge(mapped,on=['model_identity','component','coordinate_index'],how='left',validate='many_to_one',indicator=True)
        assert d._merge.eq('both').all();d=d.drop(columns='_merge')
        d=d.merge(ledger[rk+['delta_eta','raw_before','raw_after','standardized_before','standardized_after','block']],on=rk,how='left',validate='one_to_one')
        d['saved_delta_eta']=d.delta_eta.fillna(0.)
        ap=d.component.eq('AP_registered_raw')
        d['delta_eta']=(d.after-d.before)*d.contribution_coefficient
        maxerrors['coordinate_contribution']=max(maxerrors['coordinate_contribution'],float(abs(d.delta_eta-d.saved_delta_eta).max()))
        assert abs(d.delta_eta-d.saved_delta_eta).max()<=1e-10
        changed=d.raw_before.notna()
        for side in ['before','after']:
            expected=np.where(ap,d['raw_'+side],d['standardized_'+side])
            err=abs(d.loc[changed,side]-expected[changed]);maxerrors['coordinate_value']=max(maxerrors['coordinate_value'],float(err.max()))
            assert err.max()<=1e-10
            raw_recovered=d.loc[changed & ~ap,side]*d.loc[changed & ~ap,'scale']+d.loc[changed & ~ap,'mean']
            assert np.allclose(raw_recovered,d.loc[changed & ~ap,'raw_'+side],rtol=1e-12,atol=1e-10)
        # Dropped AP coordinates are represented in the saved ranges, but not consumed.
        assert (d.loc[~d.retained_model_coordinate,'delta_eta']==0).all()
        d=d[d.retained_model_coordinate].copy();d['support_category']=classify(d)
        assert not d.support_category.eq('unchanged_inside').any()
        assert (d.loc[d.support_category.eq(CATEGORIES[0]),'delta_eta']==0).all()
        d['absolute_delta_eta']=abs(d.delta_eta)
        d['exceedance_direction']=np.select([d.after_exceedance>d.before_exceedance,d.after_exceedance<d.before_exceedance],['increased','decreased'],default='unchanged')
        total=d.groupby(statecols).absolute_delta_eta.transform('sum');d['absolute_contribution_share']=d.absolute_delta_eta/total.replace(0,np.nan)
        totals=d.groupby(statecols).agg(recomputed_delta_eta=('delta_eta','sum'),absolute_total=('absolute_delta_eta','sum'))
        check=pr.merge(totals,on=statecols,validate='one_to_one');err=abs(check.delta_eta-check.recomputed_delta_eta)
        assert err.max()<=1e-10;maxerrors['state_delta_eta']=max(maxerrors['state_delta_eta'],float(err.max()))
        grouped=d.groupby(statecols+['support_category']).agg(signed_delta_eta=('delta_eta','sum'),absolute_delta_eta=('absolute_delta_eta','sum'),coordinate_count=('delta_eta','size')).reset_index()
        allcats=pd.MultiIndex.from_tuples([tuple(x)+(c,) for x in pr[statecols].itertuples(index=False,name=None) for c in CATEGORIES],names=statecols+['support_category']).to_frame(index=False)
        grouped=allcats.merge(grouped,on=statecols+['support_category'],how='left').fillna({'signed_delta_eta':0.,'absolute_delta_eta':0.,'coordinate_count':0})
        grouped=grouped.merge(totals.reset_index(),on=statecols);grouped['absolute_share']=grouped.absolute_delta_eta/grouped.absolute_total.replace(0,np.nan)
        states.append(grouped)
        out=RUN/'cache'/('support_'+patient+'.parquet');d.drop(columns=['standardized_before','standardized_after']).to_parquet(out,index=False,compression='zstd');paths.append(out);total_rows+=len(d)
        say('I0_PATIENT_PASS',patient=patient,unique_model_states=len(pr),coordinate_records=len(d))
    merge_parquet(paths,OUT/'support_contribution_ledger.parquet')
    state=pd.concat(states,ignore_index=True);save('support_state_category_summary.tsv',state)
    # Operation labels remain a separate view; they never multiply unique-state totals.
    op=original[['mask_id','patient_id','model_identity','operation_id','slot','source_id','background','representation']].drop_duplicates()
    save('support_operation_label_view.tsv',op.merge(state,on=statecols,validate='many_to_many'))
    labels=frame(V113/'results/patient_responses.parquet')
    group=['patient_id','source_id','slot','operation_id','background','representation','model_identity','experiment','arm','k']
    joined=labels.merge(state,on=statecols,how='left',validate='many_to_many');assert joined.signed_delta_eta.notna().all()
    summary=joined.groupby(group+['support_category'],dropna=False).agg(signed_delta_eta=('signed_delta_eta','mean'),absolute_delta_eta=('absolute_delta_eta','mean'),coordinate_count=('coordinate_count','mean'),absolute_total=('absolute_total','mean'),seeds=('seed','nunique')).reset_index()
    summary['absolute_share']=summary.absolute_delta_eta/summary.absolute_total.replace(0,np.nan);summary['summary_level']='patient_after_seed_average';summary['analysis']='original_all_states'
    save('support_contribution_summary.tsv',summary)
    risk=labels.groupby(group,dropna=False).agg(delta_eta=('delta_eta','mean'),delta_risk730_pp=('delta_risk730_pp','mean'),seeds=('seed','nunique'),no_new_outside=('newly_any_outside',lambda x:not x.any())).reset_index()
    risk['required_seeds']=np.where(risk.experiment.eq('R0'),1,3)
    risk['all_required_seeds']=risk.seeds.eq(risk.required_seeds)
    risk['supplemental_eligible']=risk.no_new_outside & risk.all_required_seeds
    pairkey=[x for x in group if x!='arm'];paired=risk[risk.experiment.isin(['R0','R1'])]
    both=paired.groupby(pairkey,dropna=False).agg(both_arms=('arm',lambda x:set(x)=={'M','L'}),both_ok=('supplemental_eligible','all')).reset_index()
    risk=risk.merge(both,on=pairkey,how='left',validate='many_to_one')
    rp=risk.experiment.isin(['R0','R1']);risk.loc[rp,'supplemental_eligible'] &= (risk.loc[rp,'both_arms'].fillna(False)&risk.loc[rp,'both_ok'].fillna(False))
    save('support_no_new_outside_patient_responses.tsv',risk)
    coverage=risk.groupby([x for x in group if x not in ['patient_id','source_id']],dropna=False).agg(original_patients=('patient_id','nunique'),no_new_outside_patients=('supplemental_eligible','sum')).reset_index()
    coverage['subset_label']='no_new_outside_not_all_inside';save('support_subset_coverage.tsv',coverage)
    for p in paths:p.unlink()
    js(OUT/'I0_COMPLETE.json',dict(passed=True,at=now(),unique_masks=response.mask_id.nunique(),unique_graph_model_states=len(response),coordinate_records=total_rows,mapping_rows=len(mapping),max_errors=maxerrors,
        saved_results_only=True,no_new_graph_or_prediction=True,all_original_operations=True,full_input_inside_subset_empty=True,old_NA_preserved=True,absolute_share_is_model_input_diagnostic_not_biological_contribution=True))
    say('I0_COMPLETE',unique_model_states=len(response),errors=maxerrors)

if __name__=='__main__':main()
