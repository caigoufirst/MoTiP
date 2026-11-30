#!/usr/bin/env python3
"""Record user execution requirements and source-resolved constants, without inventing an analysis lock."""
from local_method.runtime import *
import csv


def main():
    source=BUNDLE/'scientific_reference/HISTORICAL_EXTERNAL_PLAN.txt';lines=source.read_text().splitlines()
    line_number=next(i+1 for i,s in enumerate(lines) if '2026102301' in s and '2026102305' in s)
    seeds=list(range(2026102301,2026102306))
    resolution=dict(at=now(),id='same_permission_five_seeds',status='resolved_from_explicit_reference_plan',seeds=seeds,
        source=artifact(source),line=line_number,exact_source_line=lines[line_number-1],
        scope='R-edge/L-edge random and spatially matched relation selection only',
        original_external_CONFIG_json_available=False,original_config_absence_does_not_make_documented_values_unknown=True,
        COAD_test_responses_used=False,formal_analysis_lock_complete=False,
        historical_fixed_state_ids_or_models_adopted=False,other_COAD_protocol_settings_unchanged=True)
    path=WORK/'locks/SAME_PERMISSION_SEEDS_RESOLUTION.json'
    if path.exists():
        existing=read(path)
        if existing['seeds']!=seeds or existing['source']['sha256']!=resolution['source']['sha256']:raise RuntimeError('Existing resolution conflicts')
    else:atomic_json(path,resolution)
    obligations=dict(at=now(),user_supplement_date='2026-11-02',scientific_positive_result_required=False,
        preserve_current_GPU_session=True,max_GPU=4,max_CPU=32,raw_data_read_only=True,
        no_restart_for_routine_audit=True,no_completed_asset_overwrite=True,no_dummy_GPU_memory_or_spin=True,
        only_owned_UUIDs=read(WORK/'locks/ACTIVE_GPU_SESSION.json')['owned_GPU_UUIDs'],
        pause_only_affected_units_for_validity_or_resources=True,do_not_release_until_encoding_downstream_read_and_acceptance_complete=True,
        checkpoint_on_resource_pressure=True,minimum_RAM_GiB=32,minimum_disk_GiB=50,
        main_risk_threshold=.001,sensitivity_risk_thresholds=[.0005,.002],eta_threshold=.005,
        same_masks_and_actual_area_within_location=True,motif_one_patch_per_original_parent=True,global_complete_plateau=True,
        target_selection_training_only=True,patient_disjoint_train_test=True,no_COAD_target_change_from_test_coverage_or_response=True,
        no_cross_cancer_state_ID_equivalence=True,CT_primary_T_prespecified_sensitivity=True,
        patient_level_statistics=True,primary_location_contrasts=2,primary_CI=.975,secondary_CI=.95,bootstrap=10000,
        bootstrap_fold_stratified=True,shared_bootstrap_indices=True,
        preserve_no_target_no_action_nonattainment_and_technical_failure_separately=True,
        eta_additive_ledger=True,risk_probability_blocks_not_additive=True,
        no_manuscript_changes=True,no_shared_release_wait=True)
    dest=WORK/'locks/USER_SUPPLEMENT_20261102.json'
    if not dest.exists():atomic_json(dest,obligations)
    task_rows=[
        ('known_rule_identification','15 teachers, five equally weighted families, five queries','synthetic_decoder_verified_real_patient_task_pending'),
        ('same_budget_global_reference','five full threshold plateaus, same source-area denominator','implementation_numerically_verified_real_task_pending'),
        ('R_L_same_operator_controls','same tissue queries; three relation slots; five seeds; original matching constraints','seeds_resolved_real_matching_and_coverage_pending'),
        ('noise_analysis','seven registered sigma values, 512 draws, shared physical-state noise','synthetic_noise_and_GLS_verified_real_task_pending'),
        ('location_recipient_four_arms','motif/global x fixed training recipient/original runner-up; same masks per location','mask_logic_verified_real_task_pending'),
        ('risk_main_and_sensitivities','abs risk730 .001, .0005, .002; abs eta .005','endpoint_logic_verified_real_task_pending'),
        ('quantity_allocation','registered closed/open family coordinates fixed before fitting','synthetic_closure_verified_real_family_and_fits_pending'),
        ('same_instance_four_states','same original instance, frozen identity, PCC/PCP/0CC/0CP trace','synthetic_state_trace_verified_real_task_pending'),
        ('full_response_accounting','target and companion inputs; additive eta; total risk from complete eta','synthetic_ledger_verified_real_task_pending'),
        ('CT_primary_T_sensitivity','nested training dictionaries, original 16 CT / 2 T candidate pool','model_fitting_not_started'),
        ('prediction_support','discrimination,730-day Brier, calibration,effective patient counts','metrics_synthetic_verified_patient_predictions_absent'),
        ('baseline_identity','each patient linked to outer model,dictionary,transform,source and unedited baseline','model_baselines_not_computed'),
        ('zero_edit_and_true_recovery','image interruption recovery and full model restoration independently checked','image_recovery_passed_full_model_recovery_pending'),
        ('fold_coverage','included patients,train legal candidates,target,heldout operability and causes','not_computable_before_cohort_split_and_selection_lock'),
        ('patient_statistics','within-patient aggregation then 10000 paired fold-stratified resamples','synthetic_statistics_verified_real_endpoints_absent'),
        ('independent_C6','every evaluated patient input,prediction,ledger and independent statistics','not_started_no_success_claim')]
    atomic_json(WORK/'audit/SCIENTIFIC_TASK_MATRIX.json',dict(at=now(),full_experiment_complete=False,
        tasks=[dict(task=t,registered_requirement=r,current_status=s,real_patient_task_passed=False) for t,r,s in task_rows],
        source_protocol=artifact(BUNDLE/'EXPERIMENT_PLAN.txt'),source_extraction=artifact(WORK/'locks/PROTOCOL_EXTRACTION.json'),
        resolved_constants=artifact(path)))
    differences=[
        dict(item='shared_implementation_release_wait',old='required by old handoff',effective='explicitly overridden by user; independent COAD execution',scientific_change=False),
        dict(item='GPU_limit',old=2,effective=4,evidence='FOUR_GPU_AUTHORIZATION.json',scientific_change=False),
        dict(item='post_pilot_slice_processing',old='historical preflight ordering',effective='user authorized direct candidate slide QC/frozen encoding after feature tests; full graph/C6 remain separate',scientific_change=False),
        dict(item='same_permission_five_seeds',old='previously reported missing',effective=seeds,evidence='SAME_PERMISSION_SEEDS_RESOLUTION.json',scientific_change=False),
        dict(item='formal_analysis_lock',expected='complete ANALYSIS_LOCK.json',actual='missing; partial reviewed source rules exist',status='incomplete'),
        dict(item='candidate_selection_generator',expected='frozen train-only ranking,threshold,ties,main source role and recipient',actual='reference consumes historical shortlist; full generator absent',status='unresolved'),
        dict(item='train_operability_selection_audit',expected='inspect candidate pool,role,both recipients,budget executability within each training scope',actual='cannot confirm without complete generator and training fits',status='not_verified'),
        dict(item='C3_C6_execution_adapter',expected='end-to-end executed model/perturbation/statistics/acceptance',actual='numerical helpers present; full real-patient orchestration incomplete',status='implementation_pending')]
    atomic_json(WORK/'audit/PROTOCOL_SUPPLEMENT_COMPARISON.json',dict(at=now(),differences=differences,COAD_test_responses_accessed=False))
    fields=['planned_outer_fold','split_locked','included_patients','training_legal_candidates','main_target','test_operable_patients','unavailable_reason','counts_are_zero_or_missing']
    with (WORK/'audit/FOLD_COVERAGE_STATUS.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t');writer.writeheader()
        for fold in range(1,6):writer.writerow(dict(planned_outer_fold=fold,split_locked=False,included_patients='NA',training_legal_candidates='NA',main_target='NOT_SELECTED',test_operable_patients='NA',unavailable_reason='final_cohort_split_and_complete_training_selection_rule_not_locked',counts_are_zero_or_missing='not_computed_not_zero'))
    pending=[x for x in read(WORK/'locks/PROTOCOL_EXTRACTION.json')['unresolved'] if x['id']!='same_permission_five_seeds']
    atomic_json(WORK/'audit/ANALYSIS_READINESS.json',dict(at=now(),analysis_lock_present=(WORK/'locks/ANALYSIS_LOCK.json').exists(),
        formal_fitting_ready=False,remaining_original_extraction_items=pending,same_permission_seeds_resolved=seeds,
        blocked_by_PAAD_release=False,features_allowed_and_running=True,target_coverage_measured=False))
    log('supplement_and_seed_source_recorded',seeds=seeds)


if __name__=='__main__':main()
