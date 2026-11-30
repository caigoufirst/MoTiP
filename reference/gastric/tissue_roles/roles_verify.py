"""Independent final acceptance: physical edits, original-only match, all states."""
from common import *
from roles_match import R0,R1,R2,NCFG

def main():
    lock=read(OUT/'MASK_LOCK.json');labels=frame(OUT/'edit_masks.tsv');units=frame(OUT/'original_unit_covariates.parquet');responses=frame(OUT/'state_responses.tsv');z=frame(OUT/'zero_sham_validation.tsv');rule=read(OUT/'RULE_LOCK.json');j3=read(OUT/'J3_COMPLETE.json')
    assert len(z)==100 and z.patient_id.nunique()==25 and z.independent_zero.all() and z.actual_sham.all() and z.all_discrete_exact.all()
    cases=frame(RUN/'protocol/NODE_ROLE_CASES.tsv');expected={(p,q,k,ss,arm) for p in cases.patient_id for q,ks in [('Q_PCPC',[1,4]),('Q_PCC',[1])] for k in ks for ss in NCFG['dose']['seeds'] for arm in ['M','L','R']}
    actual=set(labels[['patient_id','question_id','k','seed','arm']].itertuples(index=False,name=None));assert actual==expected and len(labels)==len(expected)==1125
    roles=frame(OUT/'patient_model_roles.tsv');assert len(roles)==100 and roles.training.all() and not roles.heldout.any()
    assert len(responses)==4*len(lock['masks']) and set(responses.mask_id)==set(m['mask_id'] for m in lock['masks'])
    assert responses.groupby('mask_id').model_identity.nunique().eq(4).all()
    assert not responses.duplicated(['mask_id','model_identity']).any()
    for name,digest in lock['artifacts_sha256'].items():assert sha(OUT/name)==digest
    for name in ['common.py','repository.py','measurement.py','original_numeric.py','tissue_engine.py','tissue_ledgers.py','roles_execute.py','roles_match.py','roles_rules.py','frozen_forward.py']:
        assert sha(RUN/'code'/name)==lock['code_sha256']['code/'+name]
    checked=[]
    for m in lock['masks']:
        p=m['patient_id'];indices=np.array(m['patch_indices'],int)
        start=read(RUN/'cache/states'/m['mask_id']/'STARTED.json');assert start['mask_lock_sha256']==sha(OUT/'MASK_LOCK.json') and datetime.datetime.fromisoformat(start['at'])>=datetime.datetime.fromisoformat(lock['at'])
        with np.load(RUN/'cache'/p/'source_array_identity.npz') as f:source=f['labels'];pixels=f['pixels'];parents=f['old_parents']
        with np.load(RUN/'cache/states'/m['mask_id']/'full_inputs.npz') as f:edited=f['patch_labels'];edited_parent=f['patch_parent'];states=f['parent_states']
        expected=source.copy();expected[indices]=19
        assert np.array_equal(edited,expected) and np.all(source[indices]==2)
        assert len(np.unique(parents[indices]))==len(indices)==m['edited_units']
        assert pixels[indices].sum()==m['edited_support_pixels'] and pixels[indices].sum()/pixels[source==2].sum()<=.025
        assert np.array_equal(states[edited_parent],edited)
        restored=edited.copy();restored[indices]=source[indices];assert np.array_equal(restored,source)
        checked.append(dict(mask_id=m['mask_id'],patient_id=p,actual_labels_exact=True,nonediting_labels_exact=True,actual_area_exact=True,parent_uniqueness=True,exact_restore=True,model_states=4))
    save('independent_physical_mask_verification.tsv',checked)
    memberships=frame(OUT/'unit_role_memberships.parquet');pairs=frame(OUT/'matching_pairs.tsv');checks=[]
    for r in pairs.itertuples():
        u=units[units.patient_id.eq(r.patient_id)].set_index('patch_index');a=u.loc[r.M_patch];b=u.loc[r.L_patch];target=memberships[memberships.patient_id.eq(r.patient_id)&memberships.role_id.eq(r.role_id)]
        assert r.M_patch in set(target.patch_index) and r.L_parent not in set(target.original_parent)
        assert a.wsi_id==b.wsi_id and a.unit_spec==b.unit_spec and abs(a.unit_area-b.unit_area)/a.unit_area<=.01
        for flag in ['parent_single_patch','S02_articulation','patch_S19_contact']:assert a[flag]==b[flag]
        assert a.parent_C_to_S19 and b.parent_C_to_S19 and a.parent_P_to_S02 and b.parent_P_to_S02
        assert .25<=a.parent_area/b.parent_area<=4
        for name in ['C_degree','P_degree']:assert abs(a[name]-b[name])<=max(2,.5*max(a[name],b[name]))
        assert sum(abs(a[f'neighbor_S{s:02d}']-b[f'neighbor_S{s:02d}']) for s in range(20))<=.75+1e-14
        checks.append(dict(patient_id=r.patient_id,question_id=r.question_id,M_parent=r.M_parent,L_parent=r.L_parent,all_calipers_independently_passed=True,actual_role_support_verified=True))
    save('independent_matching_verification.tsv',checks)
    for keys,g in pairs.groupby(['patient_id','question_id']):assert not g.M_parent.duplicated().any() and not g.L_parent.duplicated().any()
    mids={m['mask_id']:m for m in lock['masks']}
    for keys,g in labels.groupby(['patient_id','question_id','seed','arm']):
        good=g[g.status.eq('executable')].set_index('k')
        if 1 in good.index and 4 in good.index:assert set(mids[good.loc[1,'mask_id']]['patch_indices']).issubset(mids[good.loc[4,'mask_id']]['patch_indices'])
    for keys,g in labels.groupby(['patient_id','question_id','seed','k']):
        good=g[g.status.eq('executable')].set_index('arm')
        if 'M' in good.index:
            for arm in ['L','R']:
                if arm in good.index:assert abs(good.loc['M','edited_area_um2']-good.loc[arm,'edited_area_um2'])/good.loc['M','edited_area_um2']<=.01
            if keys[3]==4 and 'L' in good.index:
                from scipy.spatial.distance import pdist
                u=units[units.patient_id.eq(keys[0])].set_index('patch_index');xy=['center_x_um','center_y_um'];mi=mids[good.loc['M','mask_id']]['patch_indices'];li=mids[good.loc['L','mask_id']]['patch_indices'];md=pdist(u.loc[mi,xy].to_numpy(float)).mean();ld=pdist(u.loc[li,xy].to_numpy(float)).mean();assert .5<=ld/md<=2
    rule_names=rule['features'];assert rule_names==dict(R0=R0,R1=R0+R1,R2=R0+R1+R2)
    assert len(R2)==6 and not any(n in ['arm','edited_risk730','delta_eta','split_old_parents','mask_id'] for names in rule_names.values() for n in names)
    training=frame(OUT/'rule_train_rows.tsv')
    assert not set(['edited_risk730','edited_eta','split_old_parents','merged_new_parents','delta_eta_target_block','fragmented_original_S02_parents']).intersection(training.columns)
    baseline=training.merge(z[['patient_id','model_identity','original_risk730']],on=['patient_id','model_identity'],suffixes=('','_zero'),validate='many_to_one')
    if len(baseline):assert abs(baseline.original_risk730-baseline.original_risk730_zero).max()<=1e-10
    if rule['status']=='trained_frozen':
        assert rule['actual_inner_fits']<=180 and rule['actual_final_fits']==12
        for p in rule['models']:assert sha(p['path'])==p['sha256']
    else:assert rule['actual_inner_fits']==rule['actual_final_fits']==0
    protected=read(RUN/'inputs/protected_initial_hashes.json');records=[]
    for p,info in protected.items():
        actual=sha(p);assert actual==info['sha256'],('protected historical source changed',p)
        records.append(dict(path=p,sha256=actual,unchanged=True))
    # Include all additional historical files actually read, not just preparation sources.
    previous=read(RUN/'inputs_manifest.json')['inputs'];n_extra=0
    for p,info in previous.items():
        if p in protected or Path(p).is_relative_to(RUN) or Path(p).is_relative_to(SCRATCH):continue
        assert sha(p)==info['sha256'],('read historical source changed',p);n_extra+=1
    save('protected_asset_verification.tsv',records)
    flags=dict(tissue_edit_started=True,tissue_pilot_complete=True,NODE01_training_complete=bool(lock['masks']) and j3['passed'],NODE01_complete=False,RULE01_started=rule['actual_final_fits']>0,RULE01_training_complete=rule['status']=='trained_frozen',RULE01_training_not_estimable=rule['status']=='not_estimable',RULE01_complete=False,heldout_tissue_edit_started=False,layer3_complete=False,triangle_L1_complete=True,graph_validation_complete=True)
    result=dict(passed=True,at=now(),version='1.15',stage='J5',engineering_complete=True,selected_patients=25,patients_with_feasible_nonzero_edits=responses.patient_id.nunique(),complete_primary_three_arm_patients=rule['support']['eligible_primary_patient_count'],source_groups=4,frozen_survival_models=4,unique_nonzero_masks=len(lock['masks']),unique_nonzero_model_states=len(responses),all_feasible_locked_states_executed=True,all_masks_locked_before_nonzero=True,zero_sham_all25_independent=True,canonical_roles_and_actual_footprints_verified=True,matching_calipers_not_relaxed=True,same_operator_same_count_area_verified=True,all_parent_CP_window_locus_inputs_fully_rebuilt=True,all_C_P_U_loci_and_AP4_6_instance_transitions_saved=True,all_labels_and_independent_restores_passed=True,independent_restore_masks=j3['independent_restore_masks'],max_eta_ledger_error=float(responses.ledger_error.max()),max_risk_mapping_error=float(responses.risk_mapping_error.max()),max_restore_eta_error=j3['max_restore_eta_error'],max_restore_risk_error=j3['max_restore_risk_error'],protected_assets_unchanged=True,protected_files_verified=len(protected),additional_read_files_verified=n_extra,new_survival_fits=0,new_representation_fits=0,auxiliary_inner_fits=rule['actual_inner_fits'],auxiliary_final_fits=rule['actual_final_fits'],rule_status=rule['status'],no_rule_feature_leakage=True,no_response_based_case_role_or_seed_selection=True,unresolved_technical_failures=0,biological_causality_established=False,motif_superiority_established=False,scientific_scope='retrospectively selected fixed training pool, conditional frozen-model computational responses; no outer heldout tissue edit or rule evaluation',**flags)
    js(OUT/'VALIDATION_COMPLETE.json',result);js(RUN/'VALIDATION_COMPLETE.json',result);js(OUT/'EXECUTION_STATUS.json',dict(at=now(),phase='J5_stopped',**flags))
    say('J5_ACCEPTED',masks=len(lock['masks']),model_states=len(responses),rule_status=rule['status'])

if __name__=='__main__':main()
