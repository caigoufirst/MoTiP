#!/usr/bin/env python3
"""Record reviewed protocol rules and unresolved source gaps without fitting."""
from local_method.runtime import *


def main():
    protocol=read(BUNDLE/'config/SHARED_PROTOCOL.json')
    paths={
        'pixel_QC_UNI_K50':'route_src/contextmotifsurv_v16/v16_1_single_patch/engineering.py',
        'weighted_global_scaler':'route_src/contextmotifsurv_v16/v16_3/global_validation.py',
        'parent_window_geometry':'route_src/contextmotifsurv_v16/tissue_full/inputs.py',
        'Cox_objective':'training_core/methods.py',
        'backbone_candidate_pool':'ecology/backbone.py',
        'triangle_closure':'triangle_probes/representation.py',
        'unresolved_triangle_shortlist_consumer':'triangle_probes/f0_setup.py',
        'AP_penalty_grid':'conditional_probes/common.py',
        'query_masks_and_edges':'identification_efficiency/design.py',
        'known_rule_response_factors':'identification_efficiency/engine.py',
        'known_rule_decoder':'identification_efficiency/recover_only.py',
        'shared_state_noise':'query_noise/noise.py',
        'noise_GLS':'query_noise/decoder.py',
        'same_permission_seed_consumer':'same_permission/core.py',
        'area_endpoint_statistics':'external_crossed/statistics_e4.py'}
    provenance={name:artifact(BUNDLE/'reference_code'/p) for name,p in paths.items()}
    rules=dict(protocol=protocol,
        latest_user_override=dict(independent_COAD_execution=True,shared_release_required=False,
            motif_max_patches_per_original_parent=1,global_parent_cap=None,global_complete_threshold_plateau=True),
        acquisition=dict(physical_core_um=112,target_pixels=224,MPP_from_original_metadata_only=True,resize='PIL_BILINEAR',
            tissue_mask='brightness<242 & (saturation>.045 | brightness<205) & brightness>15',
            QC=dict(min_tissue_fraction=.65,min_laplacian_variance=100,min_p95_p05=30,max_dark_fraction=.05,max_extreme_chroma_fraction=.05)),
        dictionaries=dict(local_K=50,global_K=20,PCA_dimensions=32,random_state=11,Kmeans_n_init=20,Kmeans_max_iter=300,Kmeans_tol=.0001,
            local_fit_cap=20000,local_descriptor='all-member effective-area weighted mean and SD; global fit uses mean half',
            weighted_global_scaler='patient-equal, within-patient area weights',PCA='weighted within-WSI residuals',
            projection='absolute global-standardized projection; no within-WSI recentering at assignment',
            nested_scope='fit a distinct dictionary in every outer and inner training population'),
        backbone=dict(T='M0_REG_ON',T_candidates=2,T_area_rank=[2,4],T_ridge=.003,
            CT='M1_AREA_LOCAL_ON',CT_candidates=16,CT_rank=4,CT_ridge=[10.,1.,.1,.01],CT_generator_ridge=[.1,.01],CT_local_penalty=[4.,16.],
            AP_ridge=[10.,1.,.1,.01],AP_selection='paired one-standard-error rule; choose largest eligible ridge',
            clinical_variables=['age','male','stage_II','stage_III','stage_IV','stage_unknown','age_missing'],
            clinical_imputation='training median age; per-training column scaling and constant filtering',
            coarse_support='at least max(10,ceil(.1*n_training)) patients',
            cox_objective='event-normalized Breslow negative log likelihood plus .5*lambda*weighted L2',
            cox_optimizer=dict(method='L-BFGS-B',maxiter=2000,gtol=1e-7,ftol=1e-12,maxls=50)),
        identification=dict(teachers=15,coefficients='six signed singles A/L/T; eight signed AT/LT pairs; null; coefficient magnitude .01',
            family_aggregation='abundance,low_order,structure,mixed,null equally weighted',query_budget=5,
            factors=dict(A='source-state area / total valid area',L='unique source-source physical P pairs / total area mm2',
                T='(PCP loci-PCC loci)/(1+sum of PCP,PCC,PPP,0CP,0CC,0PP loci)'),
            cutoff_relative=1e-8,coordinate_tolerance=1e-8,sign_threshold=.001,
            tissue_query_budgets=[.005,.025],relation_queries=['PCP source-source P->0','PCC source-source P->0','PPP source-source P->0'],
            sigma=[1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3],noise_replicates=512,noise_master_seed=2026101924,
            physical_state_noise_shared=True,nonbaseline_difference_covariance='sigma^2*(I+ones); duplicate physical observations reused',
            nonlinear_maps=['tanh(A),tanh(L),tanh(T)','A,L,T*(1+.5*tanh(A))']),
        statistics=dict(primary_interval=.975,secondary_interval=.95,all_four_cross_cancer_claim_interval=.9875,
            bootstrap_replicates=10000,seed=2026103002,patient_equal=True,outer_fold_stratified=True,shared_indices=True,
            unmeasured_or_failed_paths='NA, never nonattainment',conditional_area='original both-hit seed paths with motif weight 1/3; patients resampled together'),
        source_provenance=provenance)
    gaps=[dict(id='triangle_candidate_screening',status='missing_reference_rule',
        evidence='triangle_probes/f0_setup.py reads TRI/locks/fitXX.json shortlist; generator and locks absent from snapshot',
        required='ranking of net/component response, shared-state grouping priorities, support threshold, tie rule and main tissue-role selection',
        affected='candidate selection, model closure coordinates and final analysis lock',
        never_substitute='historic S02/S19 or a COAD response-selected candidate'),
        dict(id='same_permission_five_seeds',status='missing_config_values',
            evidence='same_permission/core.py reads CFG[seeds] from external configuration; source preserves five-seed design but not concrete values',
            affected='exact historical random and spatially matched control streams'),
        dict(id='full_adapter',status='implementation_in_progress',affected='full model measurement and C3-C6 orchestration'),
        dict(id='full_engineering_pilot',status='in_progress',affected='scaling beyond three patients')]
    atomic_json(WORK/'locks/PROTOCOL_EXTRACTION.json',dict(at=now(),reviewed_rules=rules,unresolved=gaps,
        frozen_for_formal_fitting=False,ANALYSIS_LOCK_created=False,COAD_test_responses_accessed=False,
        reason='Do not represent partial source extraction as a complete analysis lock'))
    clinical=dict(at=now(),local_field_agreement=dict(candidate_patients=421,events_match=421,times_match=421,
        evidence_file='audit/gdc_clinical_agreement.tsv',source_archive_record='audit/source_identity.json'),
        verified_mapping=dict(event_1='GDC vital_status Dead',event_0='GDC vital_status Alive',
            death_time='days_to_death',censor_time='days_to_last_follow_up',unit='days'),
        dictionary_time_origin='initial pathologic diagnosis',local_days_to_diagnosis_for_positive_candidates=0,
        sources=[dict(url='https://docs.gdc.cancer.gov/Data_Submission_Portal/Users_Guide/Data_Submission_Walkthrough/',
            supports='vital status and follow-up field meaning'),
            dict(url='https://isb-cgc-readthedocs.readthedocs.io/en/latest/sections/progapi/progapi3_tcga/cases_get.html',
            supports='TCGA days_to_death and days_to_last_followup relative to initial pathologic diagnosis')],
        conclusion='GDC-derived all-cause survival fields; supplied table preserved; numeric agreement and dictionary origin documented',
        limitations=['Original table curation protocol and independent clinical adjudication are unavailable',
            'No cause-specific survival claim','Local metadata does not explicitly name H&E stain for every slide',
            'Pathology/site annotation review is retained before final cohort freeze'],
        clinical_semantics_fully_confirmed=False,supplied_table_modified=False,current_API_values_not_substituted=True)
    atomic_json(WORK/'audit/CLINICAL_DEFINITION_EVIDENCE.json',clinical)
    print(json.dumps(dict(protocol_extraction_written=True,formal_analysis_locked=False,gaps=[g['id'] for g in gaps])))


if __name__=='__main__':main()
