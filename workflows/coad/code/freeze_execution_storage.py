#!/usr/bin/env python3
"""Local storage/execution completion, frozen before formal test evaluation."""
from local_method.runtime import *
from local_method.analysis_seal import engineering_gates


def main():
    path=WORK/'locks/EXECUTION_STORAGE_ADDENDUM_V1.json'
    if path.exists():
        if not read(path).get('frozen'):raise ValueError('Unexpected non-frozen existing execution addendum')
        log('execution_storage_already_frozen',receipt=artifact(path));return
    if (WORK/'models/MODEL_REGISTRY.json').exists():raise ValueError('Execution addendum must precede formal models')
    pending,gates=engineering_gates()
    if pending:raise ValueError('Engineering gates still pending: '+str(pending))
    names=['feature_provider.py','compact_cache.py','provider_pool.py','state_archive.py','formal_pipeline.py','analysis_seal.py','fold_design.py',
           'experiment_statistics.py','independent_acceptance.py','independent_inputs.py','independent_forward.py','final_delivery.py','session_close.py','model_procedure.py','runtime.py']
    value=dict(version='COAD_EXECUTION_STORAGE_V1',at=now(),frozen=True,formal_models_started=False,outer_test_performance_or_response_used=False,
        authorization='User explicitly requested PAAD-style storage implemented independently on COAD; no import/wait or directory redo',
        shared_base=dict(one_copy_per_slide=['frozen_encoder_features','patch_coordinates_and_mapping','packed_support_masks','unlabelled_geometry'],
            support_geometry='compact arrays/memory mapping',whole_slide_patch_JPEG_collection=False,read_only_reuse=True,existing_assets_unchanged=True),
        scope_assets=dict(training_scopes='separate train-only dictionary, transformations, model and membership',
            deep_backbone_format=['features.pkl.gz','patch_states.npz','REGENERATION_MANIFEST.json','COMPLETE.json'],
            full_model_and_candidate_statistics_preserved=True,first_second_patch_state_and_gap_preserved=True,
            deep_graph_cache='declared transient before creation; complete compact content equality and receipts required before retirement; preexisting non-declared assets never removed',
            full_panel_scopes='20 bounded outer/motif-inner scopes retain complete measurements and inspectable graph cache for candidate/perturbation use',
            graph_reconstruction='same scope dictionary + saved labels/embedding + original support geometry, no GPU encoder call',
            pooled_fitted_dictionary_or_label_reuse=False),
        perturbations=dict(one_compact_measurement_per_actual_physical_state=True,edit_before_after_and_baseline_identity_saved=True,
            same_state_aliases='query/seed/budget references, no duplicate charge',model_reads='CT/T separate, existing verified forwards reused',
            archival_completion='CT/T and full contribution ledgers also stored for already-created R/L control states; no new edits or endpoints, these additional archival readouts do not enter primary statistics',
            original_dense_states='retained as optional reconstructible audit cache until acceptance; physical base assets never copied',
            temporary_CPU_objects='freed after measurement/patient work; acquired GPU sessions remain resident'),
        execution=dict(physical_GPU_indices=[0,1],max_active_CPU=32,BLAS_threads=1,outer_fold_processes=5,measurement_processes_per_fold=4,
            process_isolation='native motif kernel caches are process-local; no concurrent shared native state',
            resource_wait='ResourceCheckpoint/MemoryError cannot become a tuning score or silently change candidate eligibility',
            missing_or_corrupt_assets='isolate failures, retain valid receipts, no success claims',
            completion='all candidate features and downstream reads, C3-C5, all patient archives, independent C6 and delivery before closing owned sessions'),
        descriptive_statistics_completion=dict(conditional_inputs='q=0.5 registered integer/continuous aliases; exact integer-ratio aliases only when available; average within patient/operation/direction/budget and training-selected main/auxiliary/AP role; 95% descriptive intervals',
            known_rules='5 R/L seeds averaged within patient; equal mean of two prespecified integrated nonlinear maps; linear separate',
            primary_threshold_and_intervals_unchanged=True,local_state_numbers_never_cross_fold_anatomical_roles=True,
            predictor_diagnostics='730-day metrics/calibration require available supported baseline; missing/unsupported counts reported; no posthoc calibration'),
        storage_capacity=artifact(WORK/'audit/STORAGE_CAPACITY_V2.json'),code=[artifact(WORK/'code/local_method'/n) for n in names],engineering_gates=gates)
    atomic_json(path,value)
    lp=WORK/'locks/ANALYSIS_LOCK.json';old=read(lp)
    if old.get('frozen'):raise ValueError('Final analysis scope already sealed')
    archive=WORK/'locks/history'/('ANALYSIS_LOCK_before_execution_storage_'+sha(lp)+'.json')
    if not archive.exists():shutil.copyfile(lp,archive)
    atomic_json(lp,dict(old,execution_storage_addendum=artifact(path),at=now(),pending=['final image eligibility and primary slide IDs','patient-disjoint folds and all nested training scope IDs']))
    log('execution_storage_frozen',receipt=artifact(path))


if __name__=='__main__':main()
