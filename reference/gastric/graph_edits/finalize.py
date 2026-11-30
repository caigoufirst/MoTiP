"""Hard acceptance, immutable historical hashes, registered-scope closeout and stop."""
from common import *
from repository import Repository
from h2_gate import engine_identity
from analyze import BLOCKS
from parquet_stream import coordinate_totals
import concurrent.futures

def main():
    assert read(OUT/'H4_COMPLETE.json')['passed'];checks=[]
    def check(name,ok,**details):
        assert bool(ok),(name,details)
        checks.append(dict(name=name,passed=True,**details));say('H5_CHECK_PASS',check=name,**details)
    ds=Repository();held=read(OUT/'HELDOUT_MASK_LOCK.json');freeze=read(OUT/'ENGINE_FREEZE.json');design=read(OUT/'STAGE_DESIGN_LOCK.json')
    check('immutable_engine_and_design',freeze['code_hashes']==engine_identity() and held['engine_freeze_sha256']==sha(OUT/'ENGINE_FREEZE.json') and held['design_lock_sha256']==sha(OUT/'STAGE_DESIGN_LOCK.json') and design['matching_code_sha256']==sha(RUN/'code/matching.py'))
    for n,h in held['files'].items():check('heldout_lock_file_'+n,sha(OUT/n)==h)
    check('mask_lock_before_any_nonzero_heldout_response',held['heldout_nonzero_risk_predictions_so_far']==0 and freeze['heldout_nonzero_predictions_so_far']==0 and held['locked_at']>freeze['frozen_at'])
    check('locked_mask_pickle',held['locked_masks_sha256']==sha(RUN/'inputs/locked_masks.pkl'))
    lock=load(RUN/'inputs/locked_masks.pkl');maskmap={m['mask_id']:m for m in lock['masks']}
    states=frame(OUT/'state_validation.parquet');pred=frame(OUT/'mask_responses.parquet');response=frame(OUT/'patient_responses.parquet')
    check('all_and_only_locked_feasible_masks_executed',set(states.mask_id)==set(maskmap) and states.mask_id.is_unique and states.passed.all(),unique_masks=len(maskmap))
    labels=frame(OUT/'edit_mask_labels.tsv');success=labels[labels.status=='executable'];non=labels[labels.status!='executable']
    check('all_15312_labels_and_all_NA_accounted',len(labels)==132*4*29 and len(success)==held['executable_labels'] and len(non)==held['NA_labels'] and non.mask_id.isna().all() and non.actual_k.isna().all())
    target_k1=success[(success.experiment=='T')&(success.k==1)]
    check('target_dose_not_blocked_by_control_capacity',all(target_k1[(target_k1.slot==r['slot'])&(target_k1.operation_id==r['operation_id'])].patient_id.nunique()==r['raw_count_holders'] for r in CFG['population']['support_by_slot_operation']),patient_operations=target_k1[['patient_id','operation_id']].drop_duplicates().shape[0])
    check('all_feasible_label_model_results',len(response)==4*len(success) and response.delta_eta.notna().all(),response_rows=len(response))
    check('exact_actual_integer_doses',np.array_equal(response.k,response.actual_k) and np.array_equal(response.k,response.unique_edges) and set(response.k)<={1,2,4})
    check('four_own_slot_models_per_mask',pred[['mask_id','model_identity']].drop_duplicates().groupby('mask_id').size().eq(4).all())
    roles=frame(OUT/'patient_model_roles.tsv')
    check('all132_original_scope_identities_and_no_fold_leakage',roles.patient_id.nunique()==132 and all(ds.co.iloc[r.row_index].patient_id==r.patient_id and r.row_index in ds.scopes[r.slot]['test'] and r.row_index not in ds.scopes[r.slot]['train'] for r in ds.cases.itertuples()))
    replay=frame(OUT/'model_reference_replay.tsv');zero=frame(OUT/'heldout_zero_predictions.tsv')
    check('all12_frozen_models_replay',len(replay)==12 and replay.max_survival_error.max()<=1e-10,max_error=float(replay.max_survival_error.max()))
    check('all101_holder_originals_and_predictions_replayed',zero.patient_id.nunique()==101 and len(zero)==606 and zero.max_survival_replay_error.max()<=1e-10,max_error=float(zero.max_survival_replay_error.max()))
    multi=frame(OUT/'full_vs_incremental_validation.tsv')
    check('true_multiedge_both_operators_full_reference',all(((multi.operator==s)&(multi.k>=2)).any() for s in ['C_to_P','P_to_none']) and multi.passed.all() and multi.prediction_max_error.max()<=1e-10 and multi.eta_max_error.max()<=1e-10,sentinel_masks=len(multi),max_prediction_error=float(multi.prediction_max_error.max()))
    check('zero_sham_exact_restore_all_states',states.exact_relation_restore.all() and states.max_restore_survival_error.max()<=1e-10 and frame(OUT/'zero_sham_restore_validation.tsv').passed.all(),max_restore_survival_error=float(states.max_restore_survival_error.max()))
    check('geometry_parent_clinical_none_unselected_unchanged',states.original_identity_retained.all() and states.original_none_unchanged.all() and states.unselected_relations_unchanged.all() and pred.delta_eta_clinical_fixed.eq(0).all())
    independent=frame(OUT/'independent_count_validation.parquet')
    check('independent_counts_AP_opportunities_coarse_root_ledger',set(independent.mask_id)==set(maskmap) and independent.passed.all())
    cols=['mask_id','patient_id','operation_id','model_identity']
    sums=coordinate_totals(OUT/'input_block_ledger.parquet',cols+['delta_eta'],cols)
    ledger=pred.merge(sums,on=cols,how='left');err=abs(ledger.delta_eta-ledger.independent_coordinate_sum.fillna(0))
    check('independent_four_block_and_coordinate_eta_sums',err.max()<=1e-10 and pred.ledger_error.max()<=1e-10,max_error=float(max(err.max(),pred.ledger_error.max())))
    policy=read(OUT/'OLD9_LEDGER_POLICY_AUDIT.json')
    check('OLD9_only_actual_existing_target_coordinates',policy['passed'] and policy['full_eta_and_risk_predictions_bitwise_unchanged'] and policy['all_locked_masks_and_matching_unchanged'])
    with np.errstate(divide='ignore',invalid='ignore'):
        expected=-np.expm1(np.log1p(-pred.original_risk730)*np.exp(pred.delta_eta))
    riskerr=abs(expected-pred.edited_risk730)
    check('independent_frozen_risk730_mapping',riskerr.max()<=1e-10,max_error=float(riskerr.max()))
    caps=frame(OUT/'matching_capacity.tsv')
    check('maximum_matching_cardinality_independent',np.array_equal(caps.maximum_matching_count,caps.independent_unweighted_cardinality) and len(caps)==132*4*3)
    candidates=frame(OUT/'edge_role_catalog.parquet');lookup={(r.patient_id,int(r.a),int(r.b)):r for r in candidates.itertuples()}
    pairs=frame(OUT/'edge_matching.tsv');scales=read(OUT/'matching_scales.json')['SD']
    from matching import SCALAR_FLIP,TIERS,FLAGS
    for r in pairs.itertuples():
        a=lookup[(r.patient_id,r.M_a,r.M_b)];b=lookup[(r.patient_id,r.L_a,r.L_b)];op=r.operation_id
        sd=np.asarray(scales['C_to_P' if op=='G_C02_BC_CP' else 'P_to_none']);flip=bool(r.endpoint_flip)
        ix=SCALAR_FLIP if flip else list(range(8));vi=[2,3,0,1] if flip else list(range(4));ai=[1,0] if flip else [0,1]
        diff=abs(np.array(json.loads(a.scalars))-np.array(json.loads(b.scalars))[ix]);zeroSD=sd<=1e-15
        assert np.all(diff[zeroSD]<=1e-14) and np.all(diff[~zeroSD]<=.5*sd[~zeroSD]+1e-14)
        assert json.loads(a.relation_set)==json.loads(b.relation_set) and a.slide==b.slide
        aa=np.array(json.loads(a.areas));bb=np.array(json.loads(b.areas))[ai];assert np.all(abs(aa-bb)/aa<=.1+1e-14)
        assert np.array_equal(json.loads(a.empty),np.array(json.loads(b.empty))[vi])
        tv=.5*abs(np.array(json.loads(a.vectors))-np.array(json.loads(b.vectors))[vi]).sum(1)
        if TIERS[r.tier] is not None:assert np.all(tv<=TIERS[r.tier]+1e-14)
        assert getattr(a,FLAGS[op]) and (not b.M_C02 if op=='G_C02_BC_CP' else not any([b.M_PCC,b.M_PCP,b.M_PPP]))
    check('all_actual_pairs_original_calipers_endpoint_permutation_exclusions',True,pairs=len(pairs))
    paired=frame(OUT/'paired_responses.tsv')
    check('matched_same_patient_seed_operator_actual_k',paired.actual_k_M.eq(paired.actual_k_L).all() and paired.k.eq(paired.actual_k_M).all())
    for keys,g in success.groupby(['patient_id','operation_id','experiment','arm','seed']):
        previous=set()
        for row in g.sort_values('k').itertuples():
            edges=set(map(tuple,maskmap[row.mask_id]['edges']));assert previous<=edges;previous=edges
    check('all_integer_doses_nested_from_original_graph',True)
    overrides=frame(OUT/'window_relation_overrides.parquet')
    for mid,g in overrides.groupby('mask_id',sort=False):
        mask=maskmap[mid];assert len(g[['a','b']].drop_duplicates())==mask['unique_edges']
        for edge,h in g.groupby(['a','b'],sort=False):
            c=lookup[(mask['patient_id'],*edge)];ws=json.loads(c.coobserved_windows);vals=json.loads(c.window_relations)
            z=h.sort_values('window_ordinal');assert z.window_ordinal.tolist()==ws and z.before.tolist()==vals
            expected=[(2 if v==1 else v) if mask['operator']=='C_to_P' else (0 if v==2 else v) for v in vals]
            assert z.after.tolist()==expected
    check('all_physical_pairs_cover_all_original_windows_with_exact_relations',True,override_rows=len(overrides))
    support=frame(OUT/'input_range_summary.parquet');countfields=['before_outside','after_outside','newly_outside','unchanged_preexisting_outside']
    countkeys=['mask_id','patient_id','model_identity'];totals=defaultdict(lambda:np.zeros(4,np.int64))
    for batch in pq.ParquetFile(OUT/'training_input_range_audit.parquet').iter_batches(batch_size=131072,columns=countkeys+countfields+['retained_model_coordinate']):
        audit=batch.to_pandas();ss=audit[audit.retained_model_coordinate].groupby(countkeys)[countfields].sum()
        for key,row in ss.iterrows():totals[key]+=row.to_numpy(np.int64)
    sparse_counts=pd.DataFrame([dict(zip(countkeys,key),**dict(zip(countfields,vals))) for key,vals in totals.items()])
    fullcheck=support.merge(sparse_counts,on=['mask_id','patient_id','model_identity'],how='left')
    complete=all(np.array_equal(fullcheck[a].fillna(0),fullcheck[b]) for a,b in [('before_outside','before_outside_coordinates'),('after_outside','after_outside_coordinates'),('newly_outside','newly_outside_coordinates'),('unchanged_preexisting_outside','unchanged_preexisting_outside_coordinates')])
    check('complete_before_after_input_support_not_only_changes',len(support)==4*len(maskmap) and support.full_input_dimensions.gt(0).all() and complete,
        states_with_baseline_outside=int(support.before_any_outside.sum()),states_newly_outside=int(support.newly_any_outside.sum()))
    ci=frame(OUT/'response_intervals.tsv');given=ci[ci.interval_estimable]
    check('source_bootstrap_gates_and_nonempty_replicates',given.n_patients.ge(10).all() and given.n_sources.ge(3).all() and given.valid_replicates.ge(1900).all() and ci[~ci.interval_estimable].ci95_low.isna().all())
    restore=states[['mask_id','patient_id','max_restore_raw_error','max_restore_survival_error']].copy()
    restore['test']='heldout_actual_state_exact_restore';restore['raw_max_error']=restore.max_restore_raw_error;restore['prediction_max_error']=restore.max_restore_survival_error;restore['passed']=True
    zz=frame(OUT/'zero_sham_restore_validation.tsv');zz=zz[zz.test!='heldout_actual_state_exact_restore']
    save('zero_sham_restore_validation.tsv',pd.concat([zz,restore],ignore_index=True))
    save('technical_failures.tsv',pd.DataFrame(columns=['phase','patient_id','mask_id','error','status']))
    histories=[]
    for p in sorted((RUN/'logs').glob('*.log')):
        txt=p.read_text(errors='replace')
        if 'Traceback (most recent call last)' in txt:
            histories.append(dict(log=str(p.relative_to(RUN)),status='repaired_before_final_acceptance',last_line=txt.strip().splitlines()[-1]))
    histories.append(dict(audit='results/OLD9_LEDGER_POLICY_AUDIT.json',status='repaired_before_final_acceptance',
        reason='Legacy OLD9 C02 A/P coordinates relabelled from other AP to actual existing target block per registered plan; masks, full eta and risk bitwise unchanged'))
    js(OUT/'implementation_failure_history.json',histories)
    original_protocol=Path(CFG['sources']['master_plan']).parent
    for copied in sorted((RUN/'protocol').iterdir()):
        source=original_protocol/copied.name
        if copied.is_file() and source.exists():assert sha(copied)==sha(track(source)),('Original protocol changed',source)
    check('original_protocol_matches_initial_isolated_copy',True)
    # Persist all historical reads before the final immutable-asset audit.
    persist();manifest=read(RUN/'inputs_manifest.json')['inputs'];assets=list(manifest.items())
    def verify_asset(item):
        p,record=item;return p,sha(p)==record['sha256']
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for j,(p,ok) in enumerate(ex.map(verify_asset,assets)):
            assert ok,('Historical asset changed',p)
            if j%200==0:say('H5_HISTORICAL_HASH_PROGRESS',done=j+1,total=len(assets))
    check('all_historical_read_assets_hash_unchanged',True,files=len(assets))
    check('all_protected_master_models_plan_V112_unchanged',all(sha(a['path'])==a['sha256'] for a in read(RUN/'protocol/GRAPH_VALIDATION_EVIDENCE.json')['protected_artifacts']))
    result=dict(passed=True,all_passed=True,completed_at=now(),checks=checks,
        engineering_acceptance=True,registered_experiments_complete=True,scientific_superiority_validated=False,
        all_feasible_locked_masks_executed=True,unique_graph_masks=len(maskmap),unique_graph_model_states=4*len(maskmap),
        patient_count=response.patient_id.nunique(),new_survival_fits=0,new_representation_fits=0,new_rule_fits=0,
        unresolved_technical_failures=0,repaired_implementation_attempts=len(histories),layer3_complete=False,tissue_edit_started=False)
    js(OUT/'VALIDATION_COMPLETE.json',result)
    from report import build_report
    build_report(result)
    missing=[]
    for name in CFG['required_outputs']:
        if name in ['FINAL_ARTIFACT_VERIFICATION.json','GRAPH_VALIDATION_CLOSEOUT.json']:continue
        if not (OUT/name).exists() and not (RUN/name).exists():missing.append(name)
    assert not missing,missing
    close=dict(version='1.13',completed_at=now(),H0_H5_complete=True,graph_validation_complete=True,
        engineering_acceptance=True,registered_experiments_complete=True,scientific_superiority_validated=False,
        original_heldout_patients=132,any_target_patients=101,executed_patients=response.patient_id.nunique(),
        unique_graph_masks=len(maskmap),unique_graph_model_states=4*len(maskmap),feasible_labels=len(success),NA_labels=len(non),
        all_feasible_locked_masks_executed=True,prior_L1_response_exposure=True,independent_external_validation=False,
        unresolved_technical_failures=0,new_survival_fits=0,new_rule_fits=0,new_representation_fits=0,tissue_label_edits=0,
        triangle_L1_complete=True,layer3_complete=False,tissue_edit_started=False,stop_after='H5',next_stage_automatically_started=False)
    js(OUT/'GRAPH_VALIDATION_CLOSEOUT.json',close)
    js(OUT/'H5_COMPLETE.json',dict(passed=True,completed_at=now(),stopped_after='H5'))
    artifacts={}
    for folder in ['code','protocol','results','inputs','figures','locks']:
        for p in sorted((RUN/folder).rglob('*')):
            if p.is_file() and p.name!='FINAL_ARTIFACT_VERIFICATION.json':artifacts[str(p.relative_to(RUN))]=dict(bytes=p.stat().st_size,sha256=sha(p))
    for n in ['RESULTS.html','NEXT_EXECUTION.md','ARTIFACT_SCHEMA.txt','ENVIRONMENT.json','ORIGIN.json']:
        p=RUN/n;artifacts[n]=dict(bytes=p.stat().st_size,sha256=sha(p))
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',dict(passed=True,verified_at=now(),required_outputs=len(CFG['required_outputs']),
        artifacts=artifacts,historical_inputs_verified=len(assets),all_historical_hashes_unchanged=True,
        caches_are_rebuildable_and_excluded_from_delivery_hashes=True,
        inputs_manifest_payload_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()))
    say('H5_COMPLETE_STOP',**close)

if __name__=='__main__':main()
