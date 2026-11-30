"""Targeted independent recomputation for V16-2I products."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2h import pipeline as hpipe
from contextmotifsurv_v16.v16_2i import common as c


def _weights(frame:pd.DataFrame)->np.ndarray:
    result=np.zeros(len(frame));patients=frame.patient_id.astype(str).to_numpy();unique=frame.patient_id.astype(str).drop_duplicates().tolist()
    for patient in unique:
        selected=patients==patient;area=frame.loc[selected,"effective_area_um2"].to_numpy(float);result[selected]=area/math.fsum(area)/len(unique)
    return result


def _members(task:str,order:pd.DataFrame,members:pd.DataFrame)->set[str]:
    if task==c.FULL_TASK:return set(order.patient_id.astype(str))
    return set(members.loc[members.slot_id.eq(task)&members.membership.eq("retained"),"patient_id"].astype(str))


def _reference_labels(local:pd.DataFrame,reference:pd.DataFrame,column:str)->np.ndarray:
    ref=local.loc[local.role.eq("old_reference"),["patient_id","wsi_id","local_dictionary_version","local_id",column]]
    joined=reference.merge(ref,on=["patient_id","wsi_id","local_dictionary_version","local_id"],how="left",validate="many_to_one",sort=False)
    if joined[column].isna().any():raise RuntimeError("reference expansion failed")
    return joined[column].to_numpy(np.int32)


def verify_products()->dict[str,Any]:
    checks=[]
    def check(name:str,passed:bool,observed:Any=None)->None:checks.append({"name":name,"passed":bool(passed),"observed":c.json_ready(observed)})
    registration=c.load_yaml(c.REGISTRATION);pca_manifest=pd.read_csv(c.MANIFEST/"fixed_43_PCA_tasks.tsv",sep="\t");model_manifest=pd.read_csv(c.MANIFEST/"fixed_47_model_tasks.tsv",sep="\t");members=pd.read_parquet(c.MANIFEST/"reused_H_42_slot_patient_membership.parquet");h_members=pd.read_parquet(c.H_MEMBERSHIP);h_manifest=pd.read_csv(c.H_MANIFEST,sep="\t");copied_h=pd.read_csv(c.MANIFEST/"reused_H_42_slot_manifest.tsv",sep="\t")
    rows=pd.read_parquet(c.SOURCE_F/"inputs/local_cluster_rows.parquet");matrix=np.load(c.SOURCE_F/"inputs/descriptors_18100x3072.float64.npy",mmap_mode="r",allow_pickle=False);order=pd.read_csv(c.PATIENT_ORDER,sep="\t").sort_values("development_order",kind="stable").reset_index(drop=True);training=rows.iloc[:17800]
    check("registration_locked_before_fits",registration.get("status") in {"locked_before_43_PCA_and_47_main_fits","locked_technical_verification_timing_fix_after_models"})
    check("configuration_identity",c.sha256_file(c.CONFIG)==registration.get("configuration_sha256"))
    check("registered_code_identity",c.code_hashes()==registration.get("code_sha256"))
    check("source_dimensions_and_roles",matrix.shape==(18100,3072) and len(rows)==18100 and rows.iloc[:17800].role.eq("training").all() and rows.iloc[17800:].role.eq("old_reference").all())
    check("exact_H_manifest_reuse",copied_h.equals(h_manifest))
    check("exact_H_membership_reuse",members.equals(h_members))
    check("fixed_design_counts",len(pca_manifest)==43 and len(model_manifest)==47 and int(model_manifest.seed.eq(37).sum())==43)
    check("one_WSI_50_local_per_development_patient",bool((training.groupby("patient_id").wsi_id.nunique()==1).all()) and bool((training.groupby("patient_id").size()==50).all()))
    confirmation=pd.read_csv(c.MANIFEST/"confirmation_seal.tsv",sep="\t");check("six_confirmation_patients_fully_sealed",len(confirmation)==6 and set(confirmation.seal_status)=={"fully_sealed"} and int(confirmation.V16_2I_header_reads.sum()+confirmation.V16_2I_pixel_reads.sum())==0)

    pca_fail=[];max_mean=0.;max_std=0.;max_orth=0.;max_residual=0.;max_projected_eigen=0.;max_score=0.;max_identity=0.
    for item in pca_manifest.itertuples(index=False):
        task=str(item.task_id);retained=_members(task,order,members);indices=np.flatnonzero(training.patient_id.astype(str).isin(retained).to_numpy());frame=training.iloc[indices];weights=_weights(frame);x=np.asarray(matrix[indices,:1536]);mean=np.einsum("i,ij->j",weights,x,optimize=False);centered=x-mean;std=np.sqrt(np.einsum("i,ij,ij->j",weights,centered,centered,optimize=False));std[std==0]=1;directory=c.pca_dir(task);stored_mean=np.load(directory/"scaler_mean.float64.npy",allow_pickle=False);stored_std=np.load(directory/"scaler_std.float64.npy",allow_pickle=False);ordinary_mean=np.load(c.ordinary_pca_dir(task)/"scaler_mean.float64.npy",allow_pickle=False);ordinary_std=np.load(c.ordinary_pca_dir(task)/"scaler_std.float64.npy",allow_pickle=False);basis=np.load(directory/"pca_basis_32.float64.npy",allow_pickle=False);singular=np.load(directory/"singular_values_within.float64.npy",allow_pickle=False);scores=np.load(directory/"all_global_centered_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False)
        max_mean=max(max_mean,float(np.max(np.abs(mean-stored_mean))));max_std=max(max_std,float(np.max(np.abs(std-stored_std))));max_identity=max(max_identity,float(np.max(np.abs(stored_mean-ordinary_mean))),float(np.max(np.abs(stored_std-ordinary_std))));max_orth=max(max_orth,float(np.max(np.abs(basis@basis.T-np.eye(32)))))
        patient_values=frame.patient_id.astype(str).to_numpy();within=np.empty_like(x)
        for patient in frame.patient_id.astype(str).drop_duplicates():
            selected=patient_values==patient;q=weights[selected]*len(retained);patient_mean=np.einsum("i,ij->j",q,x[selected],optimize=False);within[selected]=x[selected]-patient_mean;max_residual=max(max_residual,float(np.max(np.abs(np.einsum("i,ij->j",q,within[selected],optimize=False)))))
        projected=(within/stored_std)@basis.T;energy=np.einsum("i,ij,ij->j",weights,projected,projected,optimize=False);max_projected_eigen=max(max_projected_eigen,float(np.max(np.abs(energy-singular[:32]**2))))
        sample=np.unique(np.r_[0,indices[0],indices[len(indices)//2],indices[-1],17799,17800,18099]);expected=((np.asarray(matrix[sample,:1536])-stored_mean)/stored_std)@basis.T;max_score=max(max_score,float(np.max(np.abs(expected-scores[sample]))))
        summary=c.load_json(directory/"shared_summary.json")
        if summary.get("KMeans_and_assignment_input")!="((x-global_training_mean)/global_training_std)@V.T" or summary.get("output_WSI_centering") is not False:pca_fail.append(task+":method")
    check("all_43_corresponding_scalers_recomputed",max_mean<3e-13 and max_std<3e-12,(max_mean,max_std))
    check("all_43_scalers_identical_to_corresponding_ordinary_assets",max_identity==0,max_identity)
    check("all_43_within_WSI_weighted_residual_means_zero",max_residual<3e-13,max_residual)
    check("all_43_bases_orthonormal",max_orth<3e-10,max_orth)
    check("all_43_basis_projected_energies_match_within_singular_values",max_projected_eigen<3e-11,max_projected_eigen)
    check("all_43_sample_assignments_use_global_scores",max_score<3e-10,max_score)
    check("method_metadata_explicit",not pca_fail,pca_fail)

    model_fail=[]
    for item in model_manifest.itertuples(index=False):
        task=str(item.task_id);seed=int(item.seed);scores=np.load(c.pca_dir(task)/"all_global_centered_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False);directory=c.model_dir(task,seed);centers=np.load(directory/"global_centers_PCA32.float64.npy",allow_pickle=False);labels=np.load(directory/"all_labels.int32.npy",allow_pickle=False);computed,_=base.nearest_centers(np.asarray(scores),centers);retained=_members(task,order,members);indices=np.flatnonzero(training.patient_id.astype(str).isin(retained).to_numpy());summary=c.load_json(directory/"run_summary.json")
        if not np.array_equal(computed,labels):model_fail.append(f"{task}:{seed}:nearest")
        if np.count_nonzero(np.bincount(labels[indices],minlength=20))!=20:model_fail.append(f"{task}:{seed}:empty")
        if summary.get("fit_input")!="global_centered_scores_not_within_WSI_centered_scores":model_fail.append(f"{task}:{seed}:method")
    check("all_47_models_nearest_center_and_nonempty",not model_fail,model_fail[:20])

    reference=pd.read_csv(c.REFERENCE_POSITIONS,sep="\t");ari_rows=pd.read_csv(c.RESULT/"evaluation/full_seed_pair_ARI.tsv",sep="\t");ref_assign={}
    for seed in c.SEEDS:
        local=pd.read_parquet(c.model_dir(c.FULL_TASK,seed)/"local_to_global.parquet");ref_assign[seed]=_reference_labels(local,reference,"within_state_id")
    recomputed=[];means={seed:[] for seed in c.SEEDS}
    for index,left in enumerate(c.SEEDS):
        for right in c.SEEDS[index+1:]:
            value=float(adjusted_rand_score(ref_assign[left],ref_assign[right]));recomputed.append(value);means[left].append(value);means[right].append(value)
    residual=float(np.max(np.abs(np.asarray(recomputed)-ari_rows.ordinary_unweighted_ARI.to_numpy(float))));expected_medoid=min(c.SEEDS,key=lambda seed:(-math.fsum(means[seed])/4,seed));full=c.load_json(c.RESULT/"evaluation/full_branch_summary.json")
    check("full_ten_reference_ARIs_recomputed",len(ari_rows)==10 and residual<2e-15,residual)
    check("full_medoid_rule_recomputed",expected_medoid==int(full["full_medoid_seed"]),(expected_medoid,full["full_medoid_seed"]))
    recurrence=pd.read_parquet(c.RESULT/"recurrence/full_medoid_vs_other_detail.parquet");complete=pd.read_csv(c.RESULT/"recurrence/full_medoid_state_complete_denominator.tsv",sep="\t");expected=recurrence.groupby("baseline_state_id").Jaccard_full_denominator_contribution.sum()/4;observed=complete.set_index("medoid_state").full_denominator_Jaccard_mean_unmatched_zero;check("full_recurrence_fixed_four_denominator",len(recurrence)==80 and len(complete)==20 and float((expected-observed).abs().max())<2e-15)
    check("full_recurrence_unmatched_zero",bool((recurrence.loc[~recurrence.alignment_status.eq("matched"),"Jaccard_full_denominator_contribution"]==0).all()))

    variance=pd.read_csv(c.RESULT/"diagnostics/all_43_PCA_same_denominator_variance.tsv",sep="\t");check("all_43_same_denominator_variance_pairs",len(variance)==86 and bool((variance.groupby("task_id").size()==2).all()))
    check("T_equals_B_plus_W_denominators",float(variance.T_minus_B_plus_W_denominator.abs().max())<3e-11,float(variance.T_minus_B_plus_W_denominator.abs().max()))
    check("projected_T_equals_B_plus_W",float(variance.T_minus_B_plus_W_projected.abs().max())<3e-11,float(variance.T_minus_B_plus_W_projected.abs().max()))

    pressure_map=pd.read_parquet(c.RESULT/"matching/within_pressure_all_alignment_mapping.parquet");pressure_eval=pd.read_csv(c.RESULT/"evaluation/within_pressure_all_set_summary.tsv",sep="\t");pressure_state=pd.read_parquet(c.RESULT/"evaluation/within_pressure_all_state_metrics.parquet");pressure_patient=pd.read_parquet(c.RESULT/"evaluation/within_pressure_all_patient_ARI.parquet");pressure_fail=[];anchor=np.load(c.model_dir(c.FULL_TASK,37)/"all_labels.int32.npy",allow_pickle=False)
    for item in h_manifest.itertuples(index=False):
        task=str(item.slot_id);retained=_members(task,order,members);indices=np.flatnonzero(training.patient_id.astype(str).isin(retained).to_numpy());weights=_weights(training.iloc[indices]);labels=np.load(c.model_dir(task,37)/"all_labels.int32.npy",allow_pickle=False);area=np.zeros((20,20));np.add.at(area,(anchor[indices],labels[indices]),weights);expected_mapping,_,_=hpipe.align_area_matrix(area);stored=pressure_map.loc[pressure_map.task_id.eq(task)].sort_values("baseline_state_id");left=expected_mapping.sort_values("baseline_state_id").matched_slot_state_id.fillna(-1).to_numpy(int);right=stored.matched_slot_state_id.fillna(-1).to_numpy(int)
        if not np.array_equal(left,right):pressure_fail.append(task)
    check("all_42_pressure_alignments_recomputed_on_retained_patients",not pressure_fail,pressure_fail)
    check("pressure_complete_dimensions",len(pressure_eval)==42*5 and len(pressure_state)==42*5*20 and len(pressure_map)==42*20 and len(pressure_patient)==42*(356+6+6))
    check("all_pressure_denominators_explicit",set(["Jaccard_sum_div_fixed20_missing_zero","Jaccard_mean_over_baseline_nonempty_unmatched_zero","conditional_Jaccard_mean_matched_evaluable"]).issubset(pressure_eval.columns))
    pairs=pd.read_csv(c.RESULT/"evaluation/within_vs_ordinary_source_random_pairs.tsv",sep="\t");check("twenty_one_single_random_descriptive_pairs",len(pairs)==21 and not any(token in column.lower() for column in pairs.columns for token in ("p_value","confidence_interval")))

    source=pd.read_parquet(c.RESULT/"source_statistics/all_94_model_state_TSS_composition.parquet");concentration=pd.read_parquet(c.RESULT/"source_statistics/all_94_model_state_concentration.parquet");composition=pd.read_parquet(c.RESULT/"composition/all_47_model_WSI_area_composition.parquet")
    check("all_94_model_state_TSS_rows",len(source)==94*20*21 and bool((source.groupby(["representation","task_id","seed","state_id"]).size()==21).all()))
    check("source_area_fractions_sum_one",float((source.groupby(["representation","task_id","seed","state_id"]).TSS_state_area_fraction.sum()-1).abs().max())<2e-12)
    check("all_1880_concentration_states",len(concentration)==94*20)
    check("all_47_model_362_WSI_compositions",len(composition)==47*362*20 and bool((composition.groupby(["task_id","seed","wsi_id"]).size()==20).all()))
    check("composition_fractions_sum_one",float((composition.groupby(["task_id","seed","wsi_id"]).actual_local_area_fraction.sum()-1).abs().max())<2e-12)
    spatial=pd.read_csv(c.MANIFEST/"fixed6_spatial_manifest.tsv",sep="\t");display=pd.read_csv(c.DISPLAY_WSI,sep="\t");check("fixed_six_cached_spatial_only",len(spatial)==6 and set(spatial.wsi_id.astype(str))==set(display.wsi_id.astype(str)) and int(spatial.new_HE_pixel_reads.sum()+spatial.new_WSI_header_reads.sum())==0 and all((c.ROOT/path).is_file() for path in spatial.figure_path))

    run=c.load_json(c.RESULT/"run_summary.json");resource_files=sorted(c.LOG.glob("resource_*_attempt*.json"));resource_records=[c.load_json(path) for path in resource_files];resource=c.load_json(c.RESULT/"resource_summary.json");latest={}
    for item in resource_records:
        key=(item.get("phase"),item.get("subject"));latest[key]=max(latest.get(key,item),item,key=lambda value:int(value.get("attempt",0)))
    expected_subjects={("I0_freeze","P356_H42_fixed_design"),("I1_full_PCA","full_P356"),("I1_full_evaluate","five_seeds"),("I2_pressure_evaluate","all_42_slots"),("I3_diagnostics","all_models"),("I3_finalize","reports_and_summary")}|{("I1_full_fit",f"seed{seed:03d}") for seed in c.SEEDS}|{("I2_pressure_PCA_fit",str(task)) for task in h_manifest.slot_id}
    check("all_expected_resource_subjects_complete",set(latest)>=expected_subjects and all(latest[key].get("status")=="complete" for key in expected_subjects),(len(expected_subjects),len(set(latest)&expected_subjects)))
    check("resource_no_monitor_errors_or_effective_CPU200",resource.get("monitor_errors")==0 and resource.get("CPU200_violations")==0,(resource.get("monitor_errors"),resource.get("CPU200_violations")))
    check("GPU_never_used",all(item.get("gpu_uuid") is None for item in resource_records))
    check("formal_boundaries_preserved",run.get("formal_selected_G") is None and run.get("freeze_a_reached") is False and run.get("freeze_b_reached") is False and run.get("analysis_authorized") is False and run.get("V16_3_authorized") is False)
    check("no_forbidden_runs_or_reads",all(int(run.get(name,0))==0 for name in ("bootstrap_runs","permutation_runs","shift_runs","cell_runs","motif_runs","OS_runs","new_WSI_header_reads","new_WSI_pixel_reads","UNI_extractions","local_K50_fits")))
    check("no_pathology_or_independent_claim",run.get("pathology_accuracy_claimed") is False and run.get("independent_validation_claimed") is False)
    failures=[item for item in checks if not item["passed"]]
    return {"schema_version":"contextmotifsurv.v16.V16_2I.verification.1.0.0","run_id":c.RUN_ID,"mode":"targeted_independent_product_recompute","status":"passed" if not failures else "failed","check_count":len(checks),"failed_count":len(failures),"checks":checks,"failed_checks":failures,"verified_PCA_tasks":len(pca_manifest),"verified_model_tasks":len(model_manifest),"verified_pressure_slots":len(h_manifest),"verified_source_state_TSS_rows":len(source),"verified_WSI_composition_rows":len(composition)}
