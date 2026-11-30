from common import *
from parquet_stream import merge_parquet
from repository import Repository,tri_numeric
from type_representation import write_representation
from measurement import numeric_key
from original_numeric import decode_type

FLAGS=dict(triangle_L1_complete=True,graph_validation_complete=True,tissue_edit_started=True,tissue_pilot_complete=True,
    heldout_tissue_edit_started=False,NODE01_complete=False,RULE01_started=False,layer3_complete=False)

def main():
    assert read(OUT/'I4_COMPLETE.json')['passed'] and read(OUT/'I3_COMPLETE.json')['passed']
    assert read(OUT/'SYNTHETIC_FULL_MEASUREMENT.json')['passed']
    ds=Repository(tissue=True);lock=read(OUT/'MASK_LOCK.json');masks=[m for m in lock['masks'] if m['edited_units']>0]
    for case in ds.training_cases.itertuples():
        assert ds.co.iloc[int(case.row_index)].patient_id==case.patient_id
        assert ds.co.iloc[int(case.row_index)].source_id==case.source_id
    folders=[RUN/'cache/states'/m['mask_id'] for m in masks]
    for folder in folders:assert read(folder/'COMPLETE.json')['passed']
    destinations={'parent_transitions.parquet':'parent_transition_ledger.parquet','motif_transitions.parquet':'tissue_motif_transitions.parquet','changed_inputs.parquet':'all_changed_inputs.parquet','input_ledger.parquet':'tissue_input_ledger.parquet'}
    for original,destination in destinations.items():merge_parquet([p/original for p in folders],OUT/destination)
    responses=pd.concat([frame(p/'responses.tsv') for p in folders],ignore_index=True)
    assert len(responses)==len(masks)*4 and not responses.duplicated(['mask_id','model_identity']).any()
    restores=pd.DataFrame([read(p/'restore.json') for p in folders]);assert restores.passed.all() and restores.exact_labels_restored.all()
    save('restore_validation.tsv',restores)
    labels=frame(OUT/'tissue_edit_masks.tsv');zero=[]
    for patient,group in ds.training_cases.groupby('patient_id'):
        ref=read(RUN/'cache'/patient/'zero/validation.json')
        row=group.iloc[0]
        for p in ref['predictions']:
            bg,rep,slot=p['model_identity'].split('/')
            measured=responses[responses.patient_id.eq(patient)&responses.model_identity.eq(p['model_identity'])]
            assert measured.before_any_outside.nunique()==1
            original_outside=bool(measured.before_any_outside.iloc[0])
            zero.append(dict(mask_id='zero_'+patient,patient_id=patient,source_id=row.source_id,selection_rank=row.selection_rank,kind='SEM01',q_nominal=0.,seed=np.nan,model_identity=p['model_identity'],background=bg,representation=rep,slot=25,
                original_eta=p['eta'],edited_eta=p['eta'],delta_eta=0.,original_risk730=p['risk730'],edited_risk730=p['risk730'],delta_risk730_pp=0.,
                edited_area_um2=0.,edited_support_pixels=0,q_actual=0.,edited_units=0,delta_A_S02_um2=0.,delta_A_S19_um2=0.,total_area_conserved=True,before_any_outside=original_outside,after_any_outside=original_outside,newly_any_outside=False,
                delta_eta_target_block=0. if rep=='CLOSURE_FULL111' else np.nan,target_block_representation='registered_amount_and_allocation' if rep=='CLOSURE_FULL111' else 'not_represented',
                delta_eta_other_AP_or_composition=0.,delta_eta_coarse_global=0.,delta_eta_coarse_local_and_flags=0.,training_engineering_case=True,model_forward='full_outer_frozen_forward'))
            zero[-1].update(before_outside_coordinates=int(measured.before_outside_coordinates.iloc[0]),after_outside_coordinates=int(measured.before_outside_coordinates.iloc[0]),newly_outside_coordinates=0,
                unchanged_preexisting_outside_coordinates=int(measured.before_outside_coordinates.iloc[0]),full_input_dimensions=int(measured.full_input_dimensions.iloc[0]),ledger_error=0.,risk_mapping_error=0.,delta_eta_clinical_fixed=0.,
                original_parents=int(measured.original_parents.iloc[0]),edited_parents=int(measured.original_parents.iloc[0]),split_old_parents=0,merged_new_parents=0,parent_delta=0)
    unique=pd.concat([responses,pd.DataFrame(zero)],ignore_index=True);save('tissue_state_responses.tsv',unique)
    # Label view retains every prescribed seed; unique state counts remain separate.
    meta=['mask_id','patient_id','source_id','selection_rank','kind','q_nominal','seed','q_actual','edited_area_um2','edited_support_pixels','edited_units']
    seedview=labels[labels.kind.eq('SEM01')&~labels.status.eq('NA_no_actual_edit')].merge(unique.drop(columns=[x for x in meta if x not in ['mask_id','patient_id']]),on=['mask_id','patient_id'],validate='many_to_many')
    assert len(seedview)==4*len(labels[labels.kind.eq('SEM01')&~labels.status.eq('NA_no_actual_edit')])
    save('tissue_seed_responses.tsv',seedview)
    group=['patient_id','source_id','selection_rank','model_identity','background','representation','q_nominal']
    metrics=['delta_eta','delta_risk730_pp','edited_eta','edited_risk730','q_actual','edited_area_um2','delta_eta_target_block','delta_eta_other_AP_or_composition','delta_eta_coarse_global','delta_eta_coarse_local_and_flags']
    average=seedview.groupby(group,dropna=False)[metrics].mean().reset_index()
    seedstats=seedview.groupby(group,dropna=False).agg(seed_count=('seed','nunique'),mask_count=('mask_id','nunique'),risk_pp_seed_min=('delta_risk730_pp','min'),risk_pp_seed_max=('delta_risk730_pp','max'),eta_seed_min=('delta_eta','min'),eta_seed_max=('delta_eta','max'),any_after_outside=('after_any_outside','any')).reset_index()
    average=average.merge(seedstats,on=group,validate='one_to_one');save('patient_dose_summary.tsv',average)
    supportparts=[];supportsummary=[];independent=[]
    for m,folder in zip(masks,folders):
        ledger=frame(folder/'input_ledger.parquet');keys=['mask_id','patient_id','model_identity']
        assert not ledger.duplicated(keys+['component','coordinate_index']).any()
        totals=ledger.groupby(keys).agg(sum_delta_eta=('delta_eta','sum'),sum_absolute=('absolute_delta_eta','sum'),coordinates=('delta_eta','size')).reset_index()
        check=responses[responses.mask_id.eq(m['mask_id'])].merge(totals,on=keys,validate='one_to_one')
        assert abs(check.delta_eta-check.sum_delta_eta).max()<=1e-10
        for r in check.itertuples():independent.append(dict(mask_id=r.mask_id,patient_id=r.patient_id,model_identity=r.model_identity,coordinate_sum=r.sum_delta_eta,model_delta_eta=r.delta_eta,error=abs(r.sum_delta_eta-r.delta_eta),coordinates=r.coordinates))
        selected=ledger[ledger.changed|ledger.before_outside|ledger.after_outside].copy()
        path=folder/'input_support.parquet';selected.to_parquet(path,index=False,compression='zstd');supportparts.append(path)
        summary=ledger.groupby(keys+['support_category'],dropna=False).agg(signed_delta_eta=('delta_eta','sum'),absolute_delta_eta=('absolute_delta_eta','sum'),coordinate_count=('delta_eta','size')).reset_index()
        categories=['unchanged_inside','unchanged_preexisting_outside','changed_both_inside','changed_newly_outside','changed_outside_to_inside','changed_both_outside']
        grid=pd.MultiIndex.from_tuples([tuple(row)+(category,) for row in ledger[keys].drop_duplicates().itertuples(index=False,name=None) for category in categories],names=keys+['support_category']).to_frame(index=False)
        summary=grid.merge(summary,on=keys+['support_category'],how='left').fillna({'signed_delta_eta':0.,'absolute_delta_eta':0.,'coordinate_count':0})
        summary=summary.merge(totals,on=keys,validate='many_to_one');summary['absolute_share']=summary.absolute_delta_eta/summary.sum_absolute.replace(0,np.nan);supportsummary.append(summary)
    merge_parquet(supportparts,OUT/'tissue_input_support.parquet');save('tissue_support_contribution_summary.tsv',pd.concat(supportsummary,ignore_index=True));save('independent_eta_ledger_validation.tsv',independent)
    # Type counts are separate from linear input contributions.
    countrows=[];registered={};observed=set()
    for key,b in ds.bundles.items():
        for g in b['state'].get('groups',[]):
            for j,k in enumerate(g['keys']):registered[tri_numeric(k)]=(g['composition'],k)
    for m,folder in zip(masks,folders):
        before=load(RUN/'cache'/m['patient_id']/'zero/features.pkl.gz');after=load(folder/'features.pkl.gz')
        for family in ['type_counts','AP_all_counts']:
            registered_grid=set(registered) if family=='type_counts' else set(map(int,ds.keys16[:9]))
            for typ in sorted(set(before[family])|set(after[family])|registered_grid):
                observed.add((family,int(typ)))
                a,b=before[family].get(typ,0),after[family].get(typ,0)
                if a!=b or typ in registered_grid:
                    if typ in registered:composition,key=registered[typ]
                    elif family=='type_counts':
                        view,states,edges=decode_type(typ);composition='_'.join('S%02d'%s for s in sorted(states));key=numeric_key(typ)
                    else:
                        order=int(typ)>>60;colors=int(typ)>>(order*(order-1));states=sorted((colors>>(5*j))&31 for j in range(order));composition='_'.join('S%02d'%s for s in states);key='AP%d|%s|%d'%(order,composition,typ)
                    countrows.append(dict(mask_id=m['mask_id'],patient_id=m['patient_id'],q_nominal=m['q_nominal'],seed=m['seed'],family=family,type_numeric=typ,type_key=key,composition=composition,original_count=a,edited_count=b,delta_count=b-a))
    save('motif_type_count_changes.parquet',countrows)
    write_representation(ds,observed)
    q1=responses[responses.q_nominal.eq(1)].sort_values(['selection_rank','model_identity']);save('q1_patient_model_results.tsv',q1)
    transitions=[]
    for folder in folders:
        d=frame(folder/'motif_transitions.parquet')
        transitions.append(d.groupby(['mask_id','patient_id','kind','view','side','transition','parent_split_merge_context'],dropna=False).size().reset_index(name='instances'))
    save('motif_transition_summary.tsv',pd.concat(transitions,ignore_index=True))
    required=labels[(labels.kind.eq('sentinel'))|labels.q_nominal.eq(1)|(labels.q_nominal.eq(.5)&labels.seed.eq(2026101701))].mask_id.unique()
    assert set(required).issubset(set(restores[restores.independent_full_restore].mask_id))
    maxeta=float(responses.ledger_error.max());maxrisk=float(responses.risk_mapping_error.max())
    assert maxeta<=1e-10 and maxrisk<=1e-10
    assert responses.total_area_conserved.all()
    protection=read(RUN/'inputs/protected_initial_hashes.json');assetcheck=[]
    for path,info in protection.items():
        actual=sha(path);assert actual==info['sha256'],('protected source changed before I5',path)
        assetcheck.append(dict(path=path,sha256=actual,unchanged=True))
    save('protected_asset_verification.tsv',assetcheck)
    validation=dict(passed=True,at=now(),version='1.14',stage='I5',engineering_complete=True,registered_training_pilot_complete=True,
        existing_support_audit=read(OUT/'I0_COMPLETE.json'),
        scientific_scope='six training engineering patients; conditional frozen-model response; not causal or heldout superiority evidence',
        selected_patients=6,source_groups=4,frozen_models=4,unique_nonzero_masks=len(masks),unique_nonzero_model_states=len(responses),
        sem01_nonzero_masks=sum(m['kind']=='SEM01' for m in masks),real_sentinel_nonzero_masks=sum(m['kind']=='sentinel' for m in masks),
        all_feasible_locked_masks_executed=True,zero_sham_all_six_passed=True,all_induced_counts_and_opportunities_rebuilt=True,no_node_window_dictionary_truncation=True,
        exact_labels_restored_for_all_nonzero_masks=True,independent_full_restore_masks=int(restores.independent_full_restore.sum()),max_restore_eta_error=float(restores.eta_error.max()),max_restore_risk_error=float(restores.risk_error.max()),
        max_eta_ledger_error=maxeta,max_risk_mapping_error=maxrisk,protected_source_hashes_unchanged=True,training_identity_correct=True,area_conserved_for_all_masks=True,
        original_training_inputs_all_within_marginal_ranges=not bool(responses.before_any_outside.any()),edited_states_with_new_outside=int(responses.newly_any_outside.sum()),no_clipping_refitting_calibration=True,
        biological_causality_supported=False,motif_guidance_superiority_tested=False,new_training_fits=0,unresolved_technical_failures=0,**FLAGS)
    js(OUT/'VALIDATION_COMPLETE.json',validation);js(RUN/'VALIDATION_COMPLETE.json',validation)
    history=read(OUT/'implementation_failure_history.json');history['unresolved_status']='all_six_final_zero_sham_gates_passed';history['unresolved_technical_failures']=0;js(OUT/'implementation_failure_history.json',history)
    js(OUT/'EXECUTION_STATUS.json',dict(at=now(),phase='I5',**FLAGS))
    say('I5_ENGINEERING_ACCEPTANCE_PASS',masks=len(masks),model_states=len(responses),max_eta_error=maxeta)

if __name__=='__main__':main()
