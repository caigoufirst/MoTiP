"""V1.13 §8.1: OLD9 attributes only its actually existing C02 coordinates.

The V1.12 engine's full measurement, model inference and arithmetic are unchanged.
This corrects a block label in its OLD9 C02 reference view; no coordinate is added.
"""
from frozen_forward import attribution as engine_attribution
from frozen_forward import *

def attribution_registered(ds,b,before,after,operation):
    parts,rows,err=engine_attribution(ds,b,before,after,operation)
    if b['representation']=='OLD9' and operation=='G_C02_BC_CP':
        shifted=0.
        for row in rows:
            if row['coordinate'] in ['C02_A','C02_P_num']:
                assert row['block']=='other_AP_or_composition';row['block']='target_block';shifted+=row['delta_eta']
        parts['target_block']+=shifted;parts['other_AP_or_composition']-=shifted
        err=abs(after['eta']-before['eta']-sum(parts.values()));assert err<=1e-10
    return parts,rows,err

def repair_heldout():
    from parquet_stream import merge_parquet
    predictions=frame(OUT/'mask_responses.parquet')
    original=predictions[['mask_id','operation_id','model_identity','delta_eta','edited_eta','edited_risk730','delta_risk730_pp']].copy()
    keys=['mask_id','patient_id','operation_id','model_identity'];pieces=[];paths=[];nselected=0
    for patient,pp in predictions.groupby('patient_id',sort=False):
        dest=RUN/'cache/patient_results'/patient
        coordinates=frame(dest/'input_block_ledger.parquet')
        selected=(coordinates.representation=='OLD9')&(coordinates.operation_id=='G_C02_BC_CP')&coordinates.coordinate.isin(['C02_A','C02_P_num'])
        nselected+=int(selected.sum());coordinates.loc[selected,'block']='target_block'
        out=dest/'input_block_ledger_registered.parquet';coordinates.to_parquet(out,index=False,compression='zstd');paths.append(out)
        sums=coordinates.groupby(keys+['block']).delta_eta.sum().unstack('block',fill_value=0)
        blocks=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
        for block in blocks:
            if block not in sums:sums[block]=0.
        pp=pp.merge(sums.reset_index(),on=keys,validate='one_to_one',how='left')
        for block in blocks:pp['delta_eta_'+block]=pp[block].fillna(0.)
        pp=pp.drop(columns=blocks)
        pp['ledger_error']=abs(pp.delta_eta-pp[['delta_eta_'+s for s in blocks]].sum(1))
        assert pp.ledger_error.max()<=1e-10
        fixed=(pp.representation=='OLD9')&(pp.operation_id=='G_C02_BC_CP')
        with np.errstate(divide='ignore',invalid='ignore'):
            targetrisk=-np.expm1(np.log1p(-pp.loc[fixed,'original_risk730'])*np.exp(pp.loc[fixed,'delta_eta_target_block']))
        pp.loc[fixed,'target_only_risk730']=targetrisk
        pp.loc[fixed,'target_only_delta_risk730_pp']=100*(targetrisk-pp.loc[fixed,'original_risk730'])
        for i,row in pp.loc[fixed].iterrows():
            value=row.delta_eta_target_block;d=row.delta_eta
            pp.loc[i,'response_pattern']='target_block_near_zero' if abs(value)<=1e-12 else 'reversed_by_accompanying_inputs' if value*d<0 else 'partly_cancelled' if abs(d)<abs(value) else 'same_direction_enhanced_or_retained'
        pieces.append(pp)
    predictions=pd.concat(pieces,ignore_index=True)
    check=predictions[original.columns].merge(original,on=['mask_id','operation_id','model_identity'],suffixes=('_after','_before'),validate='one_to_one')
    for c in ['delta_eta','edited_eta','edited_risk730','delta_risk730_pp']:assert np.array_equal(check[c+'_after'],check[c+'_before'])
    merge_parquet(paths,OUT/'input_block_ledger.parquet');save('mask_responses.parquet',predictions)
    fixed=(predictions.representation=='OLD9')&(predictions.operation_id=='G_C02_BC_CP')
    js(OUT/'OLD9_LEDGER_POLICY_AUDIT.json',dict(passed=True,at=now(),protocol='GRAPH_VALIDATION_PLAN.md §8.1 OLD9 actual existing coordinates',
        corrected_coordinate_records=nselected,corrected_mask_model_rows=int(fixed.sum()),
        policy='C02 A/P existing in OLD9 enter target block; missing EDGE08 and independent triangle columns are not fabricated',
        full_eta_and_risk_predictions_bitwise_unchanged=True,all_locked_masks_and_matching_unchanged=True,
        independent_coordinate_ledger_max_error=float(predictions.ledger_error.max()),new_fits=0))

def audit_training():
    from incremental import DeltaAggregator,fast_forward_install
    from measurement import APKernal
    ds=Repository();ff=fast_forward_install(FrozenForward(ds));sent=read(OUT/'TRAINING_SENTINEL_LOCK.json');rows=[];coords=[]
    for patient in dict.fromkeys(m['patient_id'] for m in sent['masks']):
        g=load(RUN/'cache'/patient/'graph.pkl');g.ds=ds;g.kernel=APKernal();agg=DeltaAggregator(g)
        reference={key:ff.model(b,g.base_features,g.pi) for key,b in ds.bundles.items()}
        for mask in [m for m in sent['masks'] if m['patient_id']==patient]:
            before,after=(1,2) if mask['operator']=='C_to_P' else (2,0)
            edits,_=g.overrides([tuple(e) for e in mask['edges']],before,after);feat=agg.measure(edits)[0]
            for key,b in ds.bundles.items():
                if key[2] not in (['EXT16','OLD9'] if mask['operator']=='C_to_P' else ['CLOSURE_FULL111','OLD9']):continue
                p0=reference[key];p1=ff.model(b,feat,g.pi);parts,terms,err=attribution_registered(ds,b,p0,p1,mask['operation_id'])
                meta=dict(mask_id=mask['mask_id'],patient_id=patient,operation_id=mask['operation_id'],slot=key[0],background=key[1],representation=key[2],model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]))
                rows.append(dict(meta,delta_eta=p1['eta']-p0['eta'],ledger_error=err,**{'delta_eta_'+k:v for k,v in parts.items()}))
                coords += [dict(meta,**term) for term in terms]
    existing=frame(OUT/'training_sentinel_responses.tsv');comp=pd.DataFrame(rows).merge(existing,on=['mask_id','patient_id','operation_id','slot','background','representation'],suffixes=('_new','_gate'),validate='one_to_one')
    assert len(comp)==len(existing) and np.allclose(comp.delta_eta_new,comp.delta_eta_gate,rtol=0,atol=1e-10)
    save('training_sentinel_block_ledger.tsv',rows);save('training_sentinel_coordinate_ledger.parquet',coords)
    say('REGISTERED_LEDGER_POLICY_AUDIT_PASS',training_model_states=len(rows))

if __name__=='__main__':
    assert read(OUT/'H4_EXECUTION_COMPLETE.json')['passed']
    repair_heldout();audit_training()
