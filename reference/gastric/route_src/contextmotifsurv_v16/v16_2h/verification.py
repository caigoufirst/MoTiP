"""Targeted independent recomputation for V16-2H products."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2h import common as c


def _weights(frame:pd.DataFrame)->np.ndarray:
    result=np.zeros(len(frame));patients=frame.patient_id.astype(str).to_numpy();unique=frame.patient_id.astype(str).drop_duplicates().tolist()
    for patient in unique:
        selected=patients==patient;area=frame.loc[selected,"effective_area_um2"].to_numpy(float);result[selected]=area/math.fsum(area)/len(unique)
    return result


def _alignment(area:np.ndarray)->tuple[np.ndarray,np.ndarray,float]:
    row,column=linear_sum_assignment(np.asarray(area,float),maximize=True)
    return row.astype(int),column.astype(int),math.fsum(np.asarray(area)[row,column])


def _physical_weights(reference:pd.DataFrame)->np.ndarray:
    result=np.zeros(len(reference));patients=reference.patient_id.astype(str).to_numpy();unique=reference.patient_id.astype(str).drop_duplicates().tolist()
    for patient in unique:
        selected=patients==patient;area=reference.loc[selected,"effective_valid_tissue_area_um2"].to_numpy(float);result[selected]=area/math.fsum(area)/len(unique)
    return result


def verify_products()->dict[str,Any]:
    checks=[]
    def check(name:str,passed:bool,observed:Any=None)->None:checks.append({"name":name,"passed":bool(passed),"observed":c.json_ready(observed)})
    registration=c.load_yaml(c.REGISTRATION);manifest=c.load_slot_manifest();members=pd.read_parquet(c.MANIFEST/"fixed_42_slot_patient_membership.parquet")
    rows=pd.read_parquet(c.SOURCE_F/"inputs/local_cluster_rows.parquet");matrix=np.load(c.SOURCE_F/"inputs/descriptors_18100x3072.float64.npy",mmap_mode="r",allow_pickle=False)
    order=pd.read_csv(c.PATIENT_ORDER,sep="\t").sort_values("development_order",kind="stable").reset_index(drop=True);patient_ids=order.patient_id.astype(str).to_numpy()
    check("registration_locked_before_42_fits",registration.get("status") in {"locked_before_42_new_scaler_PCA_and_main_fits","locked_technical_monitor_endpoint_fix_before_recovery_fit"})
    check("configuration_identity",c.sha256_file(c.CONFIG)==registration.get("configuration_sha256"))
    check("registered_code_identity",c.code_hashes()==registration.get("code_sha256"))
    if registration.get("technical_recovery") is not None:
        check("technical_recovery_scientific_configuration_unchanged",registration["technical_recovery"].get("scientific_configuration_changed") is False and registration["technical_recovery"].get("random_controls_redrawn") is False)
    check("source_dimensions",matrix.shape==(18100,3072) and len(rows)==18100,list(matrix.shape))
    check("training_reference_roles",rows.iloc[:17800].role.eq("training").all() and rows.iloc[17800:].role.eq("old_reference").all())
    check("patient_order_alignment",rows.iloc[:17800].patient_id.astype(str).drop_duplicates().tolist()==patient_ids.tolist())
    check("one_WSI_50_local_per_development_patient",bool((rows.iloc[:17800].groupby("patient_id").wsi_id.nunique()==1).all()) and bool((rows.iloc[:17800].groupby("patient_id").size()==50).all()))
    check("twenty_one_nonempty_TSS",order.tss.notna().all() and order.tss.nunique()==21)
    check("fixed_42_slots",len(manifest)==42 and int((manifest.removal_kind=="source_removed").sum())==21 and int((manifest.removal_kind=="random_size_matched").sum())==21)
    check("slot_membership_full",len(members)==42*356 and bool((members.groupby("slot_id").size()==356).all()))
    random_failures=[];membership_failures=[]
    for rank,tss in enumerate(sorted(order.tss.astype(str).unique())):
        n=int((order.tss.astype(str)==tss).sum());rng=np.random.RandomState(20260914+rank);chosen=set(int(value) for value in rng.choice(356,size=n,replace=False))
        expected_random={str(patient_ids[index]) for index in chosen};expected_source=set(order.loc[order.tss.astype(str).eq(tss),"patient_id"].astype(str))
        for kind,expected in (("source_removed",expected_source),("random_size_matched",expected_random)):
            slot=str(manifest.loc[(manifest.target_tss.astype(str)==tss)&manifest.removal_kind.eq(kind),"slot_id"].iloc[0]);actual=set(members.loc[members.slot_id.eq(slot)&members.membership.eq("removed"),"patient_id"].astype(str))
            if actual!=expected:membership_failures.append(slot)
        if int(manifest.loc[(manifest.target_tss.astype(str)==tss)&manifest.removal_kind.eq("random_size_matched"),"control_seed"].iloc[0])!=20260914+rank:random_failures.append(tss)
    check("all_random_controls_exactly_recomputed",not random_failures,random_failures)
    check("all_source_and_random_memberships_exact",not membership_failures,membership_failures)
    check("total_removed_memberships_712",int((members.membership=="removed").sum())==712)
    confirmation=pd.read_csv(c.MANIFEST/"confirmation_seal.tsv",sep="\t")
    check("six_confirmation_patients_fully_sealed",len(confirmation)==6 and set(confirmation.seal_status)=={"fully_sealed"} and int(confirmation.V16_2H_header_reads.sum()+confirmation.V16_2H_pixel_reads.sum())==0)

    site=pd.read_parquet(c.RESULT/"source_statistics/site_state_composition_15_models.parquet");patient_state=pd.read_parquet(c.RESULT/"source_statistics/patient_state_area_fraction_15_models.parquet");concentration=pd.read_csv(c.RESULT/"source_statistics/state_concentration_15_models.tsv",sep="\t")
    check("source_statistics_all_6300_state_TSS_rows",len(site)==15*20*21 and bool((site.groupby(["arm","seed","global_state_id"]).size()==21).all()))
    check("source_area_fractions_sum_one",float((site.groupby(["arm","seed","global_state_id"]).state_area_fraction_from_TSS.sum()-1).abs().max())<2e-14)
    check("patient_state_all_106800_rows",len(patient_state)==15*20*356)
    check("each_patient_state_fraction_sums_one",float((patient_state.groupby(["arm","seed","patient_id"]).fraction_within_patient.sum()-1).abs().max())<2e-13)
    check("all_300_concentration_states",len(concentration)==300)
    cg=site.loc[(site.arm=="B_mean_only")&(site.seed==37)&(site.global_state_id==16)&(site.tss=="CG")].iloc[0]
    check("B_seed37_state16_CG_reproduced",int(cg.appearing_patients_in_TSS)==24 and abs(float(cg.state_area_fraction_from_TSS)-1)<1e-15)
    source_recompute_fail=[]
    patient_to_tss=order.set_index("patient_id").tss.astype(str).to_dict()
    for arm in c.ARMS:
        for seed in c.SEEDS:
            original=pd.read_csv(c.source_model_dir(arm,seed)/"training_state_patient_contribution.tsv",sep="\t");original["tss"]=original.patient_id.astype(str).map(patient_to_tss)
            expected=original.groupby(["global_state_id","tss"]).patient_balanced_area_weight.sum()
            observed=site.loc[(site.arm==arm)&(site.seed==seed)].set_index(["global_state_id","tss"]).patient_balanced_state_area_from_TSS
            if float((expected-observed).abs().max())>2e-15:source_recompute_fail.append(f"{arm}:{seed}")
    check("all_source_areas_recomputed_from_original_contributions",not source_recompute_fail,source_recompute_fail)

    recurrence=pd.read_csv(c.RESULT/"recurrence/medoid_state_recurrence_complete_denominator.tsv",sep="\t");comparison=pd.read_parquet(c.RESULT/"recurrence/medoid_vs_other_seed_complete_denominator.parquet")
    check("recurrence_complete_dimensions",len(recurrence)==60 and len(comparison)==240 and bool((comparison.groupby(["arm","baseline_state_id"]).size()==4).all()))
    expected_full=comparison.groupby(["arm","baseline_state_id"]).Jaccard_full_denominator_contribution.sum()/4
    observed_full=recurrence.set_index(["arm","medoid_state"]).full_denominator_Jaccard_mean_unmatched_zero
    check("recurrence_fixed_four_denominator",float((expected_full-observed_full).abs().max())<2e-15)
    check("recurrence_unmatched_zero",bool((comparison.loc[~comparison.alignment_status.eq("matched"),"Jaccard_full_denominator_contribution"]==0).all()))
    check("B_states_0_17_full_denominator_values",abs(float(observed_full.loc[("B_mean_only",0)])-.48496575)<1e-5 and abs(float(observed_full.loc[("B_mean_only",17)])-.64986675)<1e-5)

    run_paths=sorted((c.RESULT/"slots").glob("*/run_summary.json"));basis_paths=sorted((c.RESULT/"slots").glob("*/pca_basis_32.float64.npy"));center_paths=sorted((c.RESULT/"slots").glob("*/global_centers_PCA32.float64.npy"))
    check("exactly_42_slot_products",len(run_paths)==len(basis_paths)==len(center_paths)==42,(len(run_paths),len(basis_paths),len(center_paths)))
    baseline=pd.read_parquet(c.source_model_dir("B_mean_only",37)/"local_to_global.parquet").global_state_id.to_numpy(np.int32)
    reference=pd.read_csv(c.REFERENCE_POSITIONS,sep="\t");slot_failures=[];max_mean_residual=0.0;max_std_residual=0.0;max_score_residual=0.0;max_orthogonal_residual=0.0
    evaluation=pd.read_csv(c.RESULT/"evaluation/all_slot_set_summary.tsv",sep="\t")
    for item in manifest.itertuples(index=False):
        slot=str(item.slot_id);directory=c.slot_dir(slot);summary=c.load_json(directory/"run_summary.json")
        group=members.loc[members.slot_id.eq(slot)].sort_values("development_order",kind="stable");retained=set(group.loc[group.membership.eq("retained"),"patient_id"].astype(str));removed=set(group.loc[group.membership.eq("removed"),"patient_id"].astype(str))
        fit_index=np.flatnonzero(rows.iloc[:17800].patient_id.astype(str).isin(retained).to_numpy());fit_frame=rows.iloc[fit_index];weights=_weights(fit_frame);x=np.asarray(matrix[fit_index,:1536])
        mean=np.einsum("i,ij->j",weights,x,optimize=False);delta=x-mean;std=np.sqrt(np.einsum("i,ij,ij->j",weights,delta,delta,optimize=False));std[std==0]=1
        stored_mean=np.load(directory/"scaler_mean.float64.npy",allow_pickle=False);stored_std=np.load(directory/"scaler_std.float64.npy",allow_pickle=False);basis=np.load(directory/"pca_basis_32.float64.npy",allow_pickle=False);scores=np.load(directory/"all_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False);centers=np.load(directory/"global_centers_PCA32.float64.npy",allow_pickle=False);labels=np.load(directory/"all_labels.int32.npy",allow_pickle=False)
        max_mean_residual=max(max_mean_residual,float(np.max(np.abs(mean-stored_mean))));max_std_residual=max(max_std_residual,float(np.max(np.abs(std-stored_std))));max_orthogonal_residual=max(max_orthogonal_residual,float(np.max(np.abs(basis@basis.T-np.eye(32)))))
        sample=np.unique(np.r_[0,fit_index[0],fit_index[len(fit_index)//2],fit_index[-1],17799,17800,18099]);expected=((np.asarray(matrix[sample,:1536])-stored_mean)/stored_std)@basis.T;max_score_residual=max(max_score_residual,float(np.max(np.abs(expected-scores[sample]))))
        computed,_=base.nearest_centers(np.asarray(scores),centers)
        if not np.array_equal(computed,labels):slot_failures.append(slot+":nearest")
        if np.count_nonzero(np.bincount(labels[fit_index],minlength=20))!=20:slot_failures.append(slot+":empty")
        area=np.zeros((20,20));np.add.at(area,(baseline[fit_index],labels[fit_index]),weights);ridx,cidx,optimum=_alignment(area);stored=np.load(directory/"alignment_overlap.npz")
        if not np.allclose(area,stored["patient_balanced_area_overlap"],rtol=0,atol=2e-15):slot_failures.append(slot+":area")
        mapping=pd.read_csv(directory/"alignment_state_mapping.tsv",sep="\t").sort_values("baseline_state_id")
        expected_match=np.where(area[ridx,cidx]>0,cidx,-1);actual=mapping.matched_slot_state_id.fillna(-1).to_numpy(int)
        if not np.array_equal(expected_match,actual):slot_failures.append(slot+":mapping")
        if summary.get("seed")!=37 or summary.get("removed_patient_fit_weight")!=0 or summary.get("reference_fit_weight")!=0:slot_failures.append(slot+":scope")
        slot_labels_ref=labels[17800:];local=rows.iloc[17800:][["patient_id","wsi_id","local_dictionary_version","local_id"]].copy();local["baseline"]=baseline[17800:];local["slot"]=slot_labels_ref
        expanded=reference.merge(local,on=["patient_id","wsi_id","local_dictionary_version","local_id"],how="left",validate="many_to_one",sort=False)
        ari=float(adjusted_rand_score(expanded.baseline,expanded.slot));stored_ari=float(evaluation.loc[(evaluation.slot_id==slot)&(evaluation.evaluation_set=="old_reference_physical"),"ordinary_unweighted_ARI"].iloc[0])
        if abs(ari-stored_ari)>2e-15:slot_failures.append(slot+":reference_ARI")
    check("all_42_slot_core_products_recomputed",not slot_failures,slot_failures[:20])
    check("all_42_scaler_means_recomputed",max_mean_residual<2e-14,max_mean_residual)
    check("all_42_scaler_stds_recomputed",max_std_residual<2e-13,max_std_residual)
    check("all_42_PCA_bases_orthonormal",max_orthogonal_residual<2e-10,max_orthogonal_residual)
    check("all_42_PCA_sample_projections_recomputed",max_score_residual<2e-10,max_score_residual)

    state=pd.read_parquet(c.RESULT/"evaluation/all_slot_state_metrics.parquet");patient=pd.read_parquet(c.RESULT/"evaluation/all_patient_ARI.parquet");composition=pd.read_parquet(c.RESULT/"composition/all_slot_WSI_area_composition.parquet");mapping=pd.read_parquet(c.RESULT/"matching/all_slot_alignment_state_mapping.parquet");pairs=pd.read_csv(c.RESULT/"evaluation/source_vs_random_size_matched_pairs.tsv",sep="\t")
    check("evaluation_all_210_sets",len(evaluation)==42*5 and bool((evaluation.groupby("slot_id").size()==5).all()))
    check("evaluation_all_4200_state_rows",len(state)==42*5*20 and bool((state.groupby(["slot_id","evaluation_set"]).size()==20).all()))
    check("all_state_denominators_explicit",set(["Jaccard_sum_div_fixed20_missing_zero","Jaccard_mean_over_baseline_nonempty_unmatched_zero","conditional_Jaccard_mean_matched_evaluable"]).issubset(evaluation.columns))
    check("patient_ARI_full",len(patient)==42*(356+6+6))
    check("alignment_all_840_states",len(mapping)==42*20)
    check("composition_all_304080_rows",len(composition)==42*362*20 and bool((composition.groupby(["slot_id","wsi_id"]).size()==20).all()))
    check("composition_fractions_sum_one",float((composition.groupby(["slot_id","wsi_id"]).actual_local_area_fraction.sum()-1).abs().max())<1e-12)
    check("twenty_one_descriptive_pairs",len(pairs)==21)
    check("no_significance_columns",not any(token in column.lower() for column in pairs.columns for token in ("p_value","confidence_interval")))
    check("no_repeated_patch_tables",not any("patch" in path.name.lower() for path in c.RESULT.rglob("*.parquet")))
    run=c.load_json(c.RESULT/"run_summary.json");resource_files=sorted(c.LOG.glob("resource_*_attempt*.json"));resources=[c.load_json(path) for path in resource_files]
    check("resource_records_present",len(resource_files)>=47,len(resource_files))
    check("resource_no_monitor_errors",all(not item.get("resource",{}).get("monitor_errors") for item in resources))
    resource_summary=c.load_json(c.RESULT/"resource_summary.json")
    latest={}
    for item in resources:
        key=(item.get("phase"),item.get("subject"));latest[key]=max(latest.get(key,item),item,key=lambda value:int(value.get("attempt",0)))
    check("all_resource_subjects_recovered",all(item.get("status")=="complete" for item in latest.values()))
    check("resource_no_effective_CPU200_violations",resource_summary.get("CPU200_violations")==0,resource_summary.get("CPU200_violations"))
    check("preserved_endpoint_flag_explicit",resource_summary.get("raw_CPU200_flags")==1 and resource_summary.get("adjudicated_endpoint_quantization_flags")==1)
    check("GPU_never_used",all(item.get("gpu_uuid") is None for item in resources))
    check("boundaries_preserved",run.get("formal_selected_G") is None and run.get("analysis_authorized") is False and run.get("V16_3_authorized") is False)
    check("no_forbidden_runs",all(int(run.get(name,0))==0 for name in ("bootstrap_runs","permutation_runs","shift_runs","cell_runs","motif_runs","OS_runs")))
    check("no_new_pixels_UNI_K50",run.get("new_WSI_header_reads")==0 and run.get("new_WSI_pixel_reads")==0 and run.get("UNI_extractions")==0 and run.get("local_K50_fits")==0)
    check("no_independent_or_pathology_claim",run.get("independent_validation_claimed") is False and run.get("pathology_accuracy_claimed") is False)
    failures=[item for item in checks if not item["passed"]]
    return {"schema_version":"contextmotifsurv.v16.V16_2H.verification.1.0.0","run_id":c.RUN_ID,"mode":"targeted_independent_product_recompute",
        "status":"passed" if not failures else "failed","check_count":len(checks),"failed_count":len(failures),"checks":checks,"failed_checks":failures,
        "verified_slots":len(manifest),"verified_source_state_TSS_rows":len(site),"verified_recurrence_comparisons":len(comparison),
        "verified_state_evaluation_rows":len(state),"verified_WSI_composition_rows":len(composition)}
