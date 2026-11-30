"""Stream the immutable V1.13 coordinate ledger; retain logical seed denominators."""
from common import *
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
KEYS=['mask_id','patient_id','operation_id','model_identity']
def sign(x):return np.where(abs(x)<=.001,'near_zero',np.where(x>0,'positive','negative'))
def metrics(d):
    a=d[BLOCKS].to_numpy(float);total=a.sum(1);activity=abs(a).sum(1);c=activity-abs(total)
    assert np.all(c>=-1e-12);roundoff=c<0
    d=d.copy();d['roundoff_Cabs_corrected']=roundoff;c[roundoff]=0
    d['d_total']=total;d['d_accompanying']=a[:,1:].sum(1);d['positive_total']=np.maximum(a,0).sum(1);d['negative_total']=np.minimum(a,0).sum(1)
    d['sum_abs']=activity;d['C_abs']=c;d['K']=np.divide(c,activity,out=np.full(len(d),np.nan),where=activity>1e-12)
    assert d.K.dropna().between(-1e-12,1+1e-12).all()
    d['small_components']=activity<=.001;d['target_direction']=sign(a[:,0]);d['total_direction']=sign(total)
    d['directed_disagreement']=(abs(a[:,0])>.001)&(abs(total)>.001)&(a[:,0]*total<0)
    d['directed_target_total_near_zero']=(abs(a[:,0])>.001)&(abs(total)<=.001);d['raw_sign_disagreement']=a[:,0]*total<0
    return d
def main():
    assert (OUT/'SM1_COMPLETE.json').exists()
    labels=frame(V113/'results/edit_mask_labels.tsv');cases=frame(V113/'protocol/GRAPH_VALIDATION_HELDOUT_CASES.tsv');assert cases.patient_id.nunique()==132 and cases.any_target_holder.sum()==101
    resp=frame(V113/'results/mask_responses.parquet');resp=resp[(~resp.engineering_sample_only)&resp.own_test_slot&(((resp.operation_id=='G_C02_BC_CP')&(resp.representation=='EXT16'))|((resp.operation_id!='G_C02_BC_CP')&(resp.representation=='CLOSURE_FULL111')))].copy()
    assert not resp.duplicated(KEYS).any();assert set(resp.patient_id)<=set(cases.patient_id)
    ids=set(resp.mask_id);partials=[];writer=None;nrows=0;max_coord_error=0.
    dest=RUN/'ledgers/M2_COORDINATE_LEDGER.parquet'
    pf=pq.ParquetFile(track(V113/'results/input_block_ledger.parquet'))
    for batch in pf.iter_batches(batch_size=65536):
        d=batch.to_pandas();d=d[d.mask_id.isin(ids)&(((d.operation_id=='G_C02_BC_CP')&(d.representation=='EXT16'))|((d.operation_id!='G_C02_BC_CP')&(d.representation=='CLOSURE_FULL111')))]
        if not len(d):continue
        assert set(d.block)<=set(BLOCKS)
        # Verify registered membership independently from existing block labels.
        tar=np.where(d.operation_id.eq('G_C02_BC_CP'),d.coordinate.isin(['C02_A','C02_P_num','EDGE_08_A','EDGE_08_P_num']),d.coordinate.str.startswith('S02_S02_S19_'))
        assert np.array_equal(tar,d.block.eq('target_block'))
        err=abs((d.raw_after-d.raw_before)*d.raw_coefficient-d.delta_eta).max();assert err<=1e-10;max_coord_error=max(max_coord_error,float(err))
        tab=pa.Table.from_pandas(d,preserve_index=False)
        if writer is None:writer=pq.ParquetWriter(dest,tab.schema,compression='zstd')
        writer.write_table(tab);nrows+=len(d);partials.append(d.groupby(KEYS+['block'],as_index=False).agg(delta_eta=('delta_eta','sum'),coordinate_rows=('coordinate','size')))
    if writer:writer.close()
    sums=pd.concat(partials).groupby(KEYS+['block']).delta_eta.sum().unstack('block',fill_value=0).reset_index()
    for b in BLOCKS:
        if b not in sums:sums[b]=0.
    data=resp.merge(sums,on=KEYS,how='left',validate='one_to_one');missing=data[BLOCKS].isna().all(1)
    assert (abs(data.loc[missing,'delta_eta'])<=1e-12).all();data[BLOCKS]=data[BLOCKS].fillna(0.)
    for b in BLOCKS:assert np.allclose(data[b],data['delta_eta_'+b],rtol=0,atol=1e-10)
    data['recomputed_ledger_error']=abs(data.delta_eta-data[BLOCKS].sum(1));assert data.recomputed_ledger_error.max()<=1e-10
    data=metrics(data);save(RUN/'ledgers/M2_MASK_MODEL_METRICS.parquet',data)
    primary=labels[(labels.experiment=='T')&(labels.tier=='all_target')&(labels.arm=='T')&(labels.k==1)].copy()
    assert set(primary.seed)==set(CFG['M2']['seeds']);assert len(primary)==132*4*3
    assert not primary.duplicated(['patient_id','slot','operation_id','seed']).any()
    save(RUN/'ledgers/M2_PRIMARY_LOGICAL_SLOTS.tsv',primary)
    executed=primary[primary.status.eq('executable')].merge(data,on=['mask_id','patient_id','operation_id','slot','source_id'],validate='many_to_many')
    assert not executed.duplicated(['patient_id','slot','operation_id','seed','model_identity']).any()
    expected=primary[primary.status.eq('executable')].groupby(['patient_id','slot','operation_id']).size()
    for _,g in executed.groupby('background'):assert g.groupby(['patient_id','slot','operation_id']).size().equals(expected)
    save(RUN/'ledgers/M2_PRIMARY_SEED_METRICS.parquet',executed)
    ng=['patient_id','source_id','slot','operation_id','model_identity','background','representation']
    values=BLOCKS+['d_total','d_accompanying','positive_total','negative_total','sum_abs','C_abs','K','small_components','directed_disagreement','directed_target_total_near_zero','raw_sign_disagreement','delta_risk730_pp']
    pat=executed.groupby(ng,as_index=False)[values].mean();pat=pat.merge(executed.groupby(ng,as_index=False).agg(logical_seeds=('seed','size'),unique_masks=('mask_id','nunique'),K_valid_seeds=('K','count')),on=ng)
    for b in BLOCKS:pat.rename(columns={b:'mean_'+b},inplace=True)
    pat['mean_block_target_direction']=sign(pat.mean_target_block);pat['mean_block_total_direction']=sign(pat.d_total);pat['mean_block_directed_disagreement']=(abs(pat.mean_target_block)>.001)&(abs(pat.d_total)>.001)&(pat.mean_target_block*pat.d_total<0)
    save(RUN/'tables/T3_CONTRIBUTION_CANCELLATION.tsv',pat)
    den=[]
    for (slot,op),g in primary.groupby(['slot','operation_id']):
        rr=dict(slot=slot,operation_id=op,screening_patients=g.patient_id.nunique(),screening_logical_slots=len(g),three_seeds=True)
        for status in labels.status.unique():rr[status+'_patients']=g[g.status.eq(status)].patient_id.nunique();rr[status+'_logical_slots']=int(g.status.eq(status).sum())
        gg=executed[(executed.slot==slot)&(executed.operation_id==op)];rr.update(actual_analyzed_patients=gg.patient_id.nunique(),unique_physical_masks=gg.mask_id.nunique(),mask_model_rows=gg[['mask_id','model_identity']].drop_duplicates().shape[0]);den.append(rr)
    save('M2_DENOMINATORS.tsv',den);save('M2_SCREENING_132.tsv',cases)
    # Existing supplemental doses and matching arms stay in separate strata.
    supplement=labels[labels.status.eq('executable')].merge(data,on=['mask_id','patient_id','operation_id','slot','source_id'],validate='many_to_many')
    supkeys=ng+['experiment','tier','arm','k'];save('M2_SAVED_SUPPLEMENTARY_PATIENTS.parquet',supplement.groupby(supkeys,as_index=False)[values].mean())
    save('M2_DIRECTION_DISAGREEMENT_DETAILS.parquet',executed[executed.directed_disagreement|executed.directed_target_total_near_zero|executed.raw_sign_disagreement])
    range_cols=['mask_id','patient_id','slot','operation_id','model_identity','before_any_outside','after_any_outside','newly_any_outside','both_before_after_within_range','before_outside_coordinates','after_outside_coordinates','newly_outside_coordinates','full_input_dimensions']
    save('M2_RANGE_REPORT.parquet',executed[range_cols].drop_duplicates())
    # Select examples solely by physical support hashes; preserve all seed records.
    masks=frame(V113/'results/edit_masks.tsv').set_index('mask_id');support_cache={};example_candidates=[]
    for (pid,op,mid),g in primary[primary.status.eq('executable')].groupby(['patient_id','operation_id','mask_id']):
        if pid not in support_cache:
            path=cases.set_index('patient_id').loc[pid,'parent_mapping'];p=frame(path)
            support_cache[pid]={int(k):hashlib.sha256('\n'.join(sorted(v.patch_id)).encode()).hexdigest() for k,v in p.groupby('region_id')}
        edges=json.loads(masks.loc[mid,'edges']);sup=sorted(tuple(sorted(support_cache[pid][int(x)] for x in e)) for e in edges)
        h=hashlib.sha256(('SM1_M2_example_v1|'+pid+'|'+json.dumps(sup)).encode()).hexdigest();example_candidates.append(dict(patient_id=pid,operation_id=op,mask_id=mid,support_hash=h,canonical_support=json.dumps(sup)))
    ec=pd.DataFrame(example_candidates).sort_values('support_hash');chosen=ec.drop_duplicates(['operation_id','patient_id']).groupby('operation_id',sort=False).head(2);save(RUN/'locks/M2_EXAMPLE_LOCK.tsv',chosen);save('M2_EXAMPLE_CANDIDATES.tsv',ec)
    selected=set(chosen.mask_id)
    for name in ['motif_transition_ledger','locus_reorganization_ledger','all_changed_features']:
        out=RUN/'ledgers'/('M2_EXAMPLES_'+name+'.parquet');wr=None
        for batch in pq.ParquetFile(track(V113/'results'/(name+'.parquet'))).iter_batches(batch_size=65536):
            df=batch.to_pandas();df=df[df.mask_id.isin(selected)]
            if not len(df):continue
            tab=pa.Table.from_pandas(df,preserve_index=False)
            if wr is None:wr=pq.ParquetWriter(out,tab.schema,compression='zstd')
            wr.write_table(tab)
        if wr:wr.close()
    js(OUT/'SM2_COMPLETE.json',dict(status='completed',screening_patients=132,any_target_holders=101,primary_logical_slots=len(primary),successful_seed_model_rows=len(executed),primary_patients=executed.patient_id.nunique(),unique_saved_masks=len(data[['mask_id']].drop_duplicates()),coordinate_rows_streamed=nrows,coordinate_algebra_error=max_coord_error,ledger_error=float(data.recomputed_ledger_error.max()),examples=len(chosen),new_forwards=0,new_states=0,aggregation='mean of within-patient seed metrics; separate mean-block direction table'))
    say('SM2_COMPLETE',patients=executed.patient_id.nunique(),rows=nrows,max_error=float(data.recomputed_ledger_error.max()))
if __name__=='__main__':main()
