#!/usr/bin/env python3
"""Freeze COAD adaptation details before any outer-test evaluation.

Design rules freeze now. The final patient/scope seal is deliberately incomplete
until image eligibility and full preprocessing verification have finished.
"""
from local_method.runtime import *


def main():
    validation=read(WORK/'audit/CANDIDATE_SELECTION_VALIDATION.json')
    if not validation['passed']:raise RuntimeError('Candidate flow validation failed')
    model_status=Path(CONFIG['output_root'])/'records/MODEL_STATUS.json'
    if model_status.exists() and read(model_status).get('formal_models'):raise RuntimeError('Do not change design after formal fitting')
    original=read(WORK/'locks/PROTOCOL_EXTRACTION.json')
    source=BUNDLE/'reference_code/training_core'
    spec=dict(at=now(),version='COAD_CANDIDATE_ADAPTATION_V1',design_frozen=True,formal_evaluation_started=False,
        authority='User explicitly authorized independent completion of undefined source details before outer-test performance or response access',
        preserved_reference_rules=['patient-level training scopes','within-slide K50; training-only PCA32/G20',
            'training net/component response screening','at most five triangle compositions',
            'same-composition repeated-source role with distinct receiver','CT primary and T sensitivity',
            'three motif seeds; full global plateaus; original area/endpoint/statistical protocol'],
        newly_explicit_adaptation_details={
            'source_gap':'Historical shortlist generator and its exact priorities were not included; these are new registered completion details, not recovered historical facts',
            'scores':'From the fitted training-only coarse CT predictor: per-patient net eta contribution is the sum of the registered composition-associated centered/scaled design-block contributions; component score is their sum of absolute values. These are algebraic training-screening quantities, not physical perturbations.',
            'aggregation':'Equal-patient mean absolute net contribution; then equal-patient mean sum-absolute component contributions; all training patient/composition cells explicit, absent cells never inferred as zero',
            'shortlist_support':'At least max(10,ceil(0.10*n_training)) patients with the coarse family. The numerical threshold is inherited from coarse-feature support but its use for the shortlist is explicitly this adaptation.',
            'main_pool':'Exactly two source-state nodes and one distinct receiver-state node; all required closed/open coordinates registered before model fitting',
            'training_operability':'At q=.025, all three registered motif-seed masks and a complete global threshold plateau have nonzero actual area within the same original source-area budget; both fixed and original-runner-up recipients valid. At least the same support threshold of training patients must satisfy all criteria.',
            'target_role':'PCP source node that has C contact with the distinct receiver node; source-source edge P. Fixed recipient is the distinct state. All IDs are local to the fitted dictionary.',
            'rank_and_tie':'Descending net score, descending component score, descending training support, then lexicographic canonical integer state tuple; exact score ties use that fixed order',
            'shared_state_priority':'Choose the highest-ranked legal main role first; fill up to four further supported compositions, prioritizing those sharing its source state, then the remaining ranked compositions',
            'no_legal_main':'Record no_legal_training_candidate for that scope; never inspect test coverage to choose a replacement or relax support',
            'inner_scope':'Repeat candidate discovery, transform and dictionary fitting inside each inner training scope; validation scores only select model settings',
            'outer_cohort_partition':'Five event-stratified patient folds, shuffle, seed 2026103001, applied to the final fixed cohort in canonical patient-ID order',
            'inner_seed_derivation':'For zero-based outer fold f, inner split seed = 2026103001 + 100003 + 1009*f; recursively derived crossfit scopes use their registered parent fit seed +100003+1009*child index. This COAD seed mapping is an explicitly completed detail.',
            'unchanged_after_freeze':'Do not silently adopt PAAD V2 or tune these rules from COAD test coverage, effects, directions or significance'},
        backbone_model_selection=dict(metric='training-censoring IPCW C at 730 days on each inner validation fold',
            complete_inner_scores_required=3,aggregation='arithmetic mean across three inner folds',tie_tolerance=1e-10,
            tie_rule='first candidate in frozen source catalogue priority',
            T_order=[dict(rank=r,lambda_value=.003) for r in [2,4]],
            CT_order=[dict(rank=4,lambda_value=l,generator_lambda=g,rho=r) for l in [10.,1.,.1,.01] for g in [.1,.01] for r in [16.,4.]],
            AP_selection='source paired one-standard-error rule, largest eligible ridge among 10,1,.1,.01',
            provenance=[artifact(source/'prior_experiment.py'),artifact(source/'area_experiment.py'),artifact(WORK/'code/local_method/selection_core.py')],
            catalogue_priority_note='Historical first-registration override file is absent; the included source catalogue priority is frozen locally'),
        same_permission_seeds=read(WORK/'locks/SAME_PERMISSION_SEEDS_RESOLUTION.json')['seeds'],
        rule_code=artifact(WORK/'code/local_method/candidate_selection.py'),flow_tests=artifact(WORK/'audit/CANDIDATE_SELECTION_VALIDATION.json'),
        original_reviewed_rules=original['reviewed_rules'],
        superseding_execution_rules=dict(shared_release_required=False,max_GPU=2,GPU_indices=[0,1],keep_existing_sessions=True),
        patient_and_scope_seal_status='pending final QC, primary-slide selection, verified feature inputs and model-adapter checks',
        scientific_advantage_required=False)
    design=WORK/'locks/ANALYSIS_DESIGN_LOCK_V1.json'
    if design.exists():raise RuntimeError('Design already frozen; do not overwrite it')
    atomic_json(design,spec)
    lock=WORK/'locks/ANALYSIS_LOCK.json'
    if lock.exists():raise RuntimeError('Existing analysis lock must be reviewed, not overwritten')
    atomic_json(lock,dict(at=now(),version='COAD_V1_DESIGN_FROZEN_SCOPE_PENDING',frozen=False,design_frozen=True,
        design_lock=artifact(design),training_scopes=[],formal_fitting_allowed=False,
        complete_analysis_lock=False,COAD_test_responses_accessed=False,outer_performance_accessed=False,
        pending=['final image eligibility and primary slide IDs','patient-disjoint folds and all nested training scope IDs',
                 'full model measurement adapter and its numerical/end-to-end verification'],
        source_data_lock=artifact(WORK/'locks/ACQUISITION_LOCK.json'),environment_lock=artifact(WORK/'env/local_training/uv.lock'),
        feature_processing_continues=True,requires_PAAD_release=False))
    atomic_json(WORK/'audit/ANALYSIS_READINESS.json',dict(at=now(),analysis_lock_present=True,design_rules_frozen=True,
        formal_fitting_ready=False,selection_generator_resolved_by_explicit_user_authorized_adaptation=True,
        candidate_flow_checks=len(validation['checks']),same_permission_seeds_resolved=True,
        pending=read(lock)['pending'],blocked_by_PAAD_release=False,features_allowed_and_running=True))
    log('COAD_design_frozen',analysis_lock_complete=False,source=str(design))


if __name__=='__main__':main()
