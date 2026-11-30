#!/usr/bin/env python3
"""Append explicit source-gap completions before any formal fit or evaluation."""
from local_method.runtime import *


def main():
    path=WORK/'locks/MODEL_COMPLETION_ADDENDUM_V1.json'
    if path.exists():raise RuntimeError('Completion rules already frozen; do not overwrite')
    lock=read(WORK/'locks/ANALYSIS_LOCK.json')
    if lock.get('frozen') or lock.get('outer_performance_accessed') or lock.get('COAD_test_responses_accessed'):
        raise RuntimeError('Model rules cannot change after full seal/evaluation')
    results={name:read(WORK/'audit'/name) for name in ['FULL_MEASUREMENT_VALIDATION.json','BACKBONE_FIT_VALIDATION.json','MOTIF_FIT_VALIDATION.json']}
    if not all(r['passed'] for r in results.values()):raise RuntimeError('Current source numerical checks required')
    existing=Path(CONFIG['output_root'])/'records/MODEL_STATUS.json'
    if existing.exists() and read(existing).get('formal_models'):raise RuntimeError('Formal models already present')
    value=dict(at=now(),frozen=True,version='COAD_MODEL_COMPLETION_V1',authority='latest user authorization to complete undefined rules locally before test performance/response access',
        parent_design_lock=artifact(WORK/'locks/ANALYSIS_DESIGN_LOCK_V1.json'),
        prior_frozen_triangle_rules_unchanged=True,formal_fits_started=False,outer_test_performance_or_response_used=False,
        source_gap_completions={
            'AP_panel_discovery':dict(gap='Snapshots consume a fixed historical nine-type 4..6-node panel; its transferable discovery generator is absent. Historical tissue-labelled keys cannot be transplanted.',
                version='COAD_AP_DISCOVERY_V1',pool='all connected induced canonical 4..6-node keys observed in this dictionary training population on the disjoint original AP grid',
                support='at least max(10,ceil(0.10*n_training)) training patients with nonzero count',
                features='log1p(count/effective_area_mm2) and sqrt(count/complete_connected_order_opportunities)',
                score='L2 norm of the two absolute standardized univariate Breslow score statistics, conditional on training crossfit coarse CT logH730',
                ranking='descending paired score, descending training patient support, ascending uint64 canonical key',maximum_selected=9,
                heldout_only_keys='never eligible; no score, prevalence or response computed outside allowed training rows',
                backgrounds='same CT-training-discovered panel for CT primary and T sensitivity',
                interpretation='new explicit COAD adaptation, not a verbatim recovered historical selector'),
            'triangle_closure_coordinates':dict(rule='for each preselected composition, pre-register all canonically distinct connected three-node C/P/0 assignments (two or three nonzero edges)',
                source='triangle_probes/representation.py canonical, Helmert, encode_group and fit_state',
                dimensions='variable-size prefix of 2*number_selected_AP, then one amount coordinate per composition, then all K-1 Helmert allocation coordinates',
                zero_training_variance='retain all registered amount/allocation columns; source projection forces zero fitted design for individually constant columns',
                difference='historical literal 18/23/111 column offsets replaced by dimensions determined from the training-selected local panel'),
            'coarse_candidate_score_binding':'Original U-triangle block (block 8); include its centered/scaled area, local-coverage and local-concentration raw-coordinate contributions after exactly expanding PCA and the CT generator coefficient. Root-wide flags and clinical offsets remain companion inputs rather than being arbitrarily attributed to a composition.',
            'recursive_training_dictionary':'Every tissue generator crossfit requests and verifies its own exact dictionary-training population, including subfolds inside CT score construction. Reuse of parent-fitted representations is rejected.',
            'coarse_schema':'Canonical rooted families observed in the allowed training population only; all 180 (view/shape/state) denominator groups are explicit. Heldout-only family area still enters its registered physical denominator, with no fitted new column.',
            'AP_window_guard':dict(old_consumer_maximum_parents=16,physical_geometry_maximum_parents=25,
                rule='same included C++ exact enumerator, uint64 masks and 4..6-node canonicalization; extend Python admission guard to 25, with independent complete-subset tests',
                no_sampling_or_dropped_windows=True),
            'engineering_graph_labels':'K50 integer IDs modulo 20 are used only for <=3 fixed whole-slide engineering tests. These assets are prohibited from training, target selection and scientific results.'},
        preserved_estimation=dict(T_candidates=2,CT_candidates=16,CT_primary=True,T_sensitivity=True,
            coarse_tissue_PCA='source patient-training standardized group PCA, area rank up to 6 with registered rank truncation; area-local rank 2',
            clinical='source train-median age plus age-missing indicator, male and categorical Stage; unpenalized Breslow objective with same-objective numerical fallback',
            CT_tissue_risk='original three-fold crossfit generator logH730, training crossfit mean/scale, clinical crossfit offset, original full-fit Breslow baseline',
            grid_days='linspace(730/12,730,12)',motif_increment='original event-normalized ridge Cox with paired one-SE lambda selection',
            response='backbone survival raised by exp(complete motif increment); full additive eta ledger, never sum risk components'),
        implementations=[artifact(WORK/'code/local_method'/n) for n in ['full_measurement.py','backbone_fit.py','backbone_ledger.py','motif_fit.py']],
        validations=[artifact(WORK/'audit'/n) for n in results],
        scientific_direction_not_a_completion_criterion=True,complete_analysis_lock=False,
        pending=['final cohort/primary slides and patient scope seal','complete orchestration and full real-input/model/perturbation pilot acceptance'])
    atomic_json(path,value)
    # Preserve the previous incomplete lock rather than discard its history.
    history=WORK/'locks/history';history.mkdir(exist_ok=True)
    snapshot=history/('ANALYSIS_LOCK_before_model_completion_'+object_sha(lock)+'.json')
    if not snapshot.exists():atomic_json(snapshot,lock)
    lock['model_completion_addendum']=artifact(path);lock['at']=now()
    lock['pending']=['final image eligibility and primary slide IDs','patient-disjoint folds and all nested training scope IDs',
                     'full orchestration and real-input model/perturbation engineering acceptance']
    atomic_json(WORK/'locks/ANALYSIS_LOCK.json',lock)
    readiness=read(WORK/'audit/ANALYSIS_READINESS.json');readiness.update(at=now(),pending=lock['pending'],
        model_completion_rules_frozen=True,backbone_reference_checks_passed=True,motif_increment_checks_passed=True,
        formal_fitting_ready=False)
    atomic_json(WORK/'audit/ANALYSIS_READINESS.json',readiness)
    log('model_completion_rules_frozen',formal_fit_allowed=False)


if __name__=='__main__':main()
