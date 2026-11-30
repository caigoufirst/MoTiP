"""V16-2I within-WSI direction PCA fitting and fixed evaluation."""
from __future__ import annotations

import colorsys
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2 import pipeline as historical_pipeline
from contextmotifsurv_v16.v16_2f_full.pipeline import weighted_silhouette_exact
from contextmotifsurv_v16.v16_2h import pipeline as hpipe
from contextmotifsurv_v16.v16_2i import common as c


def _save_npy(path:Path,value:np.ndarray)->None:
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:np.save(handle,value,allow_pickle=False)
    os.replace(temporary,path)


def inputs()->tuple[pd.DataFrame,np.ndarray,pd.DataFrame]:
    rows=pd.read_parquet(c.SOURCE_F/"inputs/local_cluster_rows.parquet");matrix=np.load(c.SOURCE_F/"inputs/descriptors_18100x3072.float64.npy",mmap_mode="r",allow_pickle=False)
    order=pd.read_csv(c.PATIENT_ORDER,sep="\t").sort_values("development_order",kind="stable").reset_index(drop=True)
    if len(rows)!=18100 or matrix.shape!=(18100,3072) or len(order)!=356:raise RuntimeError("frozen input dimensions changed")
    if rows.iloc[:17800].patient_id.astype(str).drop_duplicates().tolist()!=order.patient_id.astype(str).tolist():raise RuntimeError("development patient order mismatch")
    return rows,matrix,order


def _task_membership(task_id:str)->tuple[pd.DataFrame,set[str],set[str]]:
    _,_,order=inputs()
    if task_id==c.FULL_TASK:
        frame=order[["development_order","patient_id","tss"]].copy();frame["membership"]="retained"
    else:
        frame=pd.read_parquet(c.H_MEMBERSHIP);frame=frame.loc[frame.slot_id.eq(task_id)].sort_values("development_order",kind="stable")
        if len(frame)!=356:raise RuntimeError(f"H membership unavailable: {task_id}")
    retained=set(frame.loc[frame.membership.eq("retained"),"patient_id"].astype(str));removed=set(frame.loc[frame.membership.eq("removed"),"patient_id"].astype(str))
    return frame,retained,removed


def freeze_inputs()->dict[str,Any]:
    completion=c.RESULT/"I0_input_summary.json"
    if completion.exists():return c.load_json(completion)
    c.ensure_roots();rows,matrix,order=inputs();h_manifest=pd.read_csv(c.H_MANIFEST,sep="\t");h_members=pd.read_parquet(c.H_MEMBERSHIP)
    if len(h_manifest)!=42 or len(h_members)!=42*356:raise RuntimeError("H fixed pressure design changed")
    reference=pd.read_csv(c.REFERENCE_POSITIONS,sep="\t");display=pd.read_csv(c.DISPLAY_WSI,sep="\t")
    if len(reference)!=52896 or reference.patient_id.nunique()!=6 or len(display)!=6:raise RuntimeError("fixed reference/display denominator changed")
    roles=pd.read_csv(c.ROLE_MANIFEST,sep="\t");confirmation=set(roles.loc[roles.role.eq("confirmation"),"patient_id"].astype(str))
    if len(confirmation)!=6 or confirmation&set(rows.patient_id.astype(str)):raise RuntimeError("confirmation isolation failed")
    if not all(np.isfinite(matrix[start:start+256,:1536]).all() for start in range(0,len(matrix),256)):raise RuntimeError("nonfinite mean-only input")
    tasks=[{"task_id":c.FULL_TASK,"task_kind":"full","target_tss":"ALL","removal_kind":"none","retained_patients":356,"removed_patients":0,"ordinary_scaler_PCA_path":str(c.ordinary_pca_dir(c.FULL_TASK).relative_to(c.ROOT))}]
    for item in h_manifest.sort_values(["tss_rank","removal_kind"],kind="stable").itertuples(index=False):
        tasks.append({"task_id":str(item.slot_id),"task_kind":"pressure","target_tss":str(item.target_tss),"removal_kind":str(item.removal_kind),"retained_patients":int(item.retained_patients),"removed_patients":int(item.removed_patients),"ordinary_scaler_PCA_path":str(c.ordinary_pca_dir(str(item.slot_id)).relative_to(c.ROOT))})
    task_frame=pd.DataFrame(tasks);models=[]
    for task in tasks:
        seeds=c.SEEDS if task["task_id"]==c.FULL_TASK else (37,)
        for seed in seeds:models.append({"task_id":task["task_id"],"task_kind":task["task_kind"],"target_tss":task["target_tss"],"removal_kind":task["removal_kind"],"seed":seed,"task_status":"planned_new_main_fit"})
    if len(task_frame)!=43 or len(models)!=47:raise RuntimeError("fixed I design counts changed")
    c.write_tsv(c.MANIFEST/"fixed_43_PCA_tasks.tsv",task_frame);c.write_tsv(c.MANIFEST/"fixed_47_model_tasks.tsv",pd.DataFrame(models))
    c.write_parquet(c.MANIFEST/"reused_H_42_slot_patient_membership.parquet",h_members)
    c.write_tsv(c.MANIFEST/"reused_H_42_slot_manifest.tsv",h_manifest)
    c.write_tsv(c.MANIFEST/"confirmation_seal.tsv",pd.DataFrame({"patient_id":sorted(confirmation),"V16_2I_header_reads":0,"V16_2I_pixel_reads":0,"seal_status":"fully_sealed"}))
    c.write_tsv(c.MANIFEST/"input_manifest.tsv",pd.DataFrame([
        {"input_id":"descriptors","path":str((c.SOURCE_F/"inputs/descriptors_18100x3072.float64.npy").relative_to(c.ROOT)),"role":"frozen_use_mean_columns_0_1536","shape_or_rows":"18100x3072"},
        {"input_id":"rows","path":str((c.SOURCE_F/"inputs/local_cluster_rows.parquet").relative_to(c.ROOT)),"role":"frozen_keys_roles_area","shape_or_rows":"18100"},
        {"input_id":"H_pressure_design","path":str(c.H_MANIFEST.relative_to(c.ROOT)),"role":"exact_read_only_reuse_no_redraw","shape_or_rows":"42"},
        {"input_id":"ordinary_full","path":str((c.SOURCE_G/"arms/B_mean_only").relative_to(c.ROOT)),"role":"five_read_only_controls","shape_or_rows":"5"},
        {"input_id":"ordinary_pressure","path":str((c.SOURCE_H/"slots").relative_to(c.ROOT)),"role":"42_read_only_controls","shape_or_rows":"42"},
        {"input_id":"reference","path":str(c.REFERENCE_POSITIONS.relative_to(c.ROOT)),"role":"evaluation_only","shape_or_rows":"52896"},
    ]))
    snapshot=c.PROVENANCE/"code_snapshot_v1"
    for source in [*c.code_paths(),c.CONFIG]:
        target=snapshot/source.relative_to(c.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    registration={"schema_version":"contextmotifsurv.v16.V16_2I.registration.1.0.0","registration_id":c.RUN_ID,"created_at":c.now(),"status":"locked_before_43_PCA_and_47_main_fits",
        "configuration":str(c.CONFIG.relative_to(c.ROOT)),"configuration_sha256":c.sha256_file(c.CONFIG),"code_sha256":c.code_hashes(),"code_snapshot":str(snapshot.relative_to(c.ROOT)),
        "PCA_tasks":43,"new_main_fits":47,"full_seeds":list(c.SEEDS),"pressure_seed":37,"H_manifest_sha256":c.sha256_file(c.H_MANIFEST),"H_membership_sha256":c.sha256_file(c.H_MEMBERSHIP),
        "method":"PCA_basis_from_sqrt_patient_weight_times_(x-own_training_WSI_area_mean)/training_global_std","KMeans_assignment":"((x-training_global_mean)/training_global_std)@V.T",
        "output_WSI_centering":False,"TSS_as_feature_or_correction":False,"scaler":"reuse_corresponding_ordinary_training_set_asset","new_WSI_reads":0,"new_UNI":0,"new_K50":0,"GPU_used":False,
        "formal_selected_G":None,"freeze_a_reached":False,"freeze_b_reached":False,"analysis_authorized":False}
    c.write_yaml(c.REGISTRATION,registration)
    result={"status":"complete","PCA_tasks":43,"model_tasks":47,"H_slots_reused":42,"H_membership_rows":len(h_members),"reference_positions":len(reference),"display_WSI":len(display),"confirmation_patients_fully_sealed":6,"new_pixels":0}
    c.write_json(completion,result);return result


def _variance_rows(task_id:str,global_standardized:np.ndarray,within_standardized:np.ndarray,weights:np.ndarray,within_basis:np.ndarray)->pd.DataFrame:
    between=global_standardized-within_standardized;total_den=math.fsum(np.einsum("i,ij,ij->j",weights,global_standardized,global_standardized,optimize=False));within_den=math.fsum(np.einsum("i,ij,ij->j",weights,within_standardized,within_standardized,optimize=False));between_den=math.fsum(np.einsum("i,ij,ij->j",weights,between,between,optimize=False))
    ordinary_basis=np.load(c.ordinary_pca_dir(task_id)/"pca_basis_32.float64.npy",allow_pickle=False);rows=[]
    for kind,basis in (("ordinary_total_variance_PCA",ordinary_basis),("within_WSI_variance_PCA",within_basis)):
        total=float(np.sum(weights[:,None]*(global_standardized@basis.T)**2));wvalue=float(np.sum(weights[:,None]*(within_standardized@basis.T)**2));bvalue=float(np.sum(weights[:,None]*(between@basis.T)**2))
        rows.append({"task_id":task_id,"basis_kind":kind,"trace_T_denominator":total_den,"trace_B_denominator":between_den,"trace_W_denominator":within_den,
            "trace_VTVt":total,"trace_VBVt":bvalue,"trace_VWVt":wvalue,"T_retained_fraction":total/total_den if total_den else None,"B_retained_fraction":bvalue/between_den if between_den else None,"W_retained_fraction":wvalue/within_den if within_den else None,
            "T_minus_B_plus_W_projected":total-bvalue-wvalue,"T_minus_B_plus_W_denominator":total_den-between_den-within_den,"same_standardized_training_data_denominator":True})
    return pd.DataFrame(rows)


def fit_pca(task_id:str)->dict[str,Any]:
    output=c.pca_dir(task_id);completion=output/"shared_summary.json"
    if completion.exists():return c.load_json(completion)
    from threadpoolctl import threadpool_limits
    rows,matrix,_=inputs();_,retained,_=_task_membership(task_id);training=rows.iloc[:17800];fit_index=np.flatnonzero(training.patient_id.astype(str).isin(retained).to_numpy());frame=training.iloc[fit_index]
    weights=hpipe.patient_balanced_weights(frame);ordinary=c.ordinary_pca_dir(task_id);mean=np.load(ordinary/"scaler_mean.float64.npy",allow_pickle=False);std=np.load(ordinary/"scaler_std.float64.npy",allow_pickle=False)
    x=np.asarray(matrix[fit_index,:1536],dtype=np.float64);recomputed_mean=np.einsum("i,ij->j",weights,x,optimize=False);delta=x-recomputed_mean;recomputed_std=np.sqrt(np.einsum("i,ij,ij->j",weights,delta,delta,optimize=False));constant=recomputed_std==0;recomputed_std[constant]=1
    if not np.allclose(mean,recomputed_mean,rtol=1e-12,atol=1e-12) or not np.allclose(std,recomputed_std,rtol=1e-12,atol=1e-12):raise RuntimeError(f"corresponding scaler mismatch: {task_id}")
    patients=frame.patient_id.astype(str).to_numpy();within=np.empty_like(x);max_patient_residual=0.0
    for patient in frame.patient_id.astype(str).drop_duplicates():
        selected=patients==patient;q=weights[selected]*len(retained);patient_mean=np.einsum("i,ij->j",q,x[selected],optimize=False);within[selected]=x[selected]-patient_mean
        max_patient_residual=max(max_patient_residual,float(np.max(np.abs(np.einsum("i,ij->j",q,within[selected],optimize=False)))))
    global_standardized=(x-mean)/std;within_standardized=within/std;weighted=within_standardized*np.sqrt(weights[:,None])
    with threadpool_limits(limits=1):
        started=time.monotonic();u,singular,vt=np.linalg.svd(weighted,full_matrices=False);svd_seconds=time.monotonic()-started;del u,weighted
        vt=historical_pipeline._canonicalize_svd_rows(vt,singular)
    threshold=max(x.shape)*np.finfo(np.float64).eps*float(singular[0]);rank=int(np.count_nonzero(singular>threshold))
    if rank<32:raise RuntimeError(f"within-WSI PCA rank below32: {task_id}")
    basis=np.ascontiguousarray(vt[:32],dtype=np.float64);del vt
    all_scores=np.empty((18100,32),dtype=np.float64)
    with threadpool_limits(limits=1):
        for begin in range(0,18100,256):
            end=min(begin+256,18100);all_scores[begin:end]=((np.asarray(matrix[begin:end,:1536])-mean)/std)@basis.T
    output.mkdir(parents=True,exist_ok=True);_save_npy(output/"scaler_mean.float64.npy",mean);_save_npy(output/"scaler_std.float64.npy",std);_save_npy(output/"singular_values_within.float64.npy",singular);_save_npy(output/"pca_basis_32.float64.npy",basis);_save_npy(output/"all_global_centered_scores_18100x32.float64.npy",all_scores)
    variance=_variance_rows(task_id,global_standardized,within_standardized,weights,basis);c.write_tsv(output/"same_denominator_variance_comparison.tsv",variance)
    result={"schema_version":"contextmotifsurv.v16.V16_2I.within_PCA.1.0.0","status":"complete","task_id":task_id,"retained_patients":len(retained),"fit_rows":len(fit_index),"feature_dimension":1536,"PCA":32,"rank":rank,"rank_threshold":threshold,"constant_features":int(constant.sum()),
        "PCA_fit_input":"sqrt_w_times_(x-own_training_WSI_mean)/global_training_std","KMeans_and_assignment_input":"((x-global_training_mean)/global_training_std)@V.T","output_WSI_centering":False,
        "scaler_source":str(ordinary.relative_to(c.ROOT)),"maximum_patient_weighted_residual_mean_abs":max_patient_residual,"basis_orthonormal_max_abs":float(np.max(np.abs(basis@basis.T-np.eye(32)))),
        "within_variance_retained_32":math.fsum(singular[:32]**2)/math.fsum(singular**2),"SVD_wall_seconds":svd_seconds,
        "hashes":{"mean":c.sha256_file(output/"scaler_mean.float64.npy"),"std":c.sha256_file(output/"scaler_std.float64.npy"),"basis":c.sha256_file(output/"pca_basis_32.float64.npy"),"scores":c.sha256_file(output/"all_global_centered_scores_18100x32.float64.npy")}}
    c.write_json(completion,result);return result


def fit_model(task_id:str,seed:int)->dict[str,Any]:
    if seed not in (c.SEEDS if task_id==c.FULL_TASK else (37,)):raise ValueError((task_id,seed))
    output=c.model_dir(task_id,seed);completion=output/"run_summary.json"
    if completion.exists():return c.load_json(completion)
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    rows,_,_ = inputs();_,retained,_=_task_membership(task_id);training=rows.iloc[:17800];fit_index=np.flatnonzero(training.patient_id.astype(str).isin(retained).to_numpy());frame=training.iloc[fit_index];weights=hpipe.patient_balanced_weights(frame)
    scores=np.load(c.pca_dir(task_id)/"all_global_centered_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False)
    with threadpool_limits(limits=1):
        started=time.monotonic();model=KMeans(n_clusters=20,init="k-means++",n_init=20,algorithm="lloyd",max_iter=300,tol=1e-4,random_state=seed,copy_x=True).fit(np.ascontiguousarray(scores[fit_index]),sample_weight=weights);fit_seconds=time.monotonic()-started
        centers=np.asarray(model.cluster_centers_,dtype=np.float64);all_labels,all_distances=base.nearest_centers(np.asarray(scores),centers)
    if np.count_nonzero(np.bincount(all_labels[fit_index],minlength=20))!=20:raise RuntimeError(f"empty state: {task_id} seed{seed}")
    support=hpipe._training_state_support(frame,all_labels[fit_index],weights).rename(columns={"slot_state_id":"within_state_id"})
    output.mkdir(parents=True,exist_ok=True);_save_npy(output/"global_centers_PCA32.float64.npy",centers);_save_npy(output/"all_labels.int32.npy",all_labels);_save_npy(output/"all_distances.float64.npy",all_distances)
    local=rows[["descriptor_row","patient_id","wsi_id","role","development_order","local_dictionary_version","local_id","local_key","effective_area_um2"]].copy();local["within_state_id"]=all_labels;local["distance_to_within_center"]=all_distances
    c.write_parquet(output/"local_to_global.parquet",local);c.write_tsv(output/"retained_training_state_support.tsv",support)
    result={"schema_version":"contextmotifsurv.v16.V16_2I.model.1.0.0","status":"complete","task_id":task_id,"seed":seed,"retained_patients":len(retained),"fit_rows":len(fit_index),"PCA":32,"G":20,
        "n_init":20,"algorithm":"lloyd","max_iter":300,"tol":1e-4,"inertia":float(model.inertia_),"iterations":int(model.n_iter_),"fit_wall_seconds":fit_seconds,"nonempty_states":20,
        "fit_input":"global_centered_scores_not_within_WSI_centered_scores","TSS_used_in_features":False,"new_WSI_reads":0,"new_UNI":0,"new_K50":0,"GPU_used":False,
        "hashes":{"centers":c.sha256_file(output/"global_centers_PCA32.float64.npy"),"labels":c.sha256_file(output/"all_labels.int32.npy"),"local_map":c.sha256_file(output/"local_to_global.parquet")}}
    c.write_json(completion,result);return result


def fit_pressure_task(task_id:str)->dict[str,Any]:
    fit_pca(task_id);return fit_model(task_id,37)


def _reference_labels(task_id:str,seed:int,reference:pd.DataFrame)->np.ndarray:
    local=pd.read_parquet(c.model_dir(task_id,seed)/"local_to_global.parquet")
    ref=local.loc[local.role.eq("old_reference"),["patient_id","wsi_id","local_dictionary_version","local_id","within_state_id"]]
    joined=reference.merge(ref,on=["patient_id","wsi_id","local_dictionary_version","local_id"],how="left",validate="many_to_one",sort=False)
    if joined.within_state_id.isna().any() or joined.patch_id.astype(str).tolist()!=reference.patch_id.astype(str).tolist():raise RuntimeError("reference label expansion failed")
    return joined.within_state_id.to_numpy(np.int32)


def _alignment_from_labels(left:np.ndarray,right:np.ndarray,weights:np.ndarray,patients:np.ndarray)->tuple[np.ndarray,np.ndarray,pd.DataFrame,float,bool]:
    area=np.zeros((20,20),dtype=np.float64);counts=np.zeros((20,20),dtype=np.int64);np.add.at(area,(left,right),weights);np.add.at(counts,(left,right),1)
    mapping,optimum,ambiguous=hpipe.align_area_matrix(area);left_area=area.sum(axis=1);right_area=area.sum(axis=0);extra=[]
    for row in mapping.itertuples(index=False):
        state=int(row.baseline_state_id);matched=None if pd.isna(row.matched_slot_state_id) else int(row.matched_slot_state_id)
        left_patients=set(patients[left==state]);right_patients=set() if matched is None else set(patients[right==matched]);intersection=left_patients&right_patients;union=left_patients|right_patients
        row_distribution=area[state]/left_area[state] if left_area[state]>0 else np.zeros(20);column_distribution=area[:,matched]/right_area[matched] if matched is not None and right_area[matched]>0 else np.zeros(20)
        extra.append({"baseline_state_id":state,"local_count_intersection":0 if matched is None else int(counts[state,matched]),"baseline_patient_count":len(left_patients),"matched_patient_count":len(right_patients),
            "patient_intersection_count":len(intersection),"patient_union_count":len(union),"patient_Jaccard":len(intersection)/len(union) if union and matched is not None else None,
            "baseline_patient_ids":";".join(sorted(left_patients)),"matched_patient_ids":";".join(sorted(right_patients)),
            "row_nonzero_destination_count":int(np.count_nonzero(area[state])),"column_nonzero_source_count":int(np.count_nonzero(area[:,matched])) if matched is not None else 0,
            "row_conditional_entropy_bits":-math.fsum(float(value)*math.log2(float(value)) for value in row_distribution if value>0),
            "column_conditional_entropy_bits":-math.fsum(float(value)*math.log2(float(value)) for value in column_distribution if value>0)})
    return area,counts,mapping.merge(pd.DataFrame(extra),on="baseline_state_id",validate="one_to_one"),optimum,ambiguous


def evaluate_full_branch()->dict[str,Any]:
    completion=c.RESULT/"evaluation/full_branch_summary.json"
    if completion.exists():return c.load_json(completion)
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    rows,_,_=inputs();training=rows.iloc[:17800];weights=hpipe.patient_balanced_weights(training);reference=pd.read_csv(c.REFERENCE_POSITIONS,sep="\t");ref_weights=hpipe.physical_reference_weights(reference);patient_array=reference.patient_id.astype(str).to_numpy()
    assignments={seed:_reference_labels(c.FULL_TASK,seed,reference) for seed in c.SEEDS};means={seed:[] for seed in c.SEEDS};pair_rows=[];patient_pair_rows=[]
    for index,left in enumerate(c.SEEDS):
        for right in c.SEEDS[index+1:]:
            ari=float(adjusted_rand_score(assignments[left],assignments[right]));means[left].append(ari);means[right].append(ari);pair_rows.append({"seed_left":left,"seed_right":right,"ordinary_unweighted_ARI":ari,"positions":len(reference)})
            for patient in reference.patient_id.astype(str).drop_duplicates():
                selected=patient_array==patient;patient_pair_rows.append({"seed_left":left,"seed_right":right,"patient_id":patient,"positions":int(selected.sum()),"ordinary_unweighted_ARI":float(adjusted_rand_score(assignments[left][selected],assignments[right][selected]))})
    medoid=min(c.SEEDS,key=lambda seed:(-math.fsum(means[seed])/4,seed));pairs=pd.DataFrame(pair_rows);seed_rows=[];all_support=[]
    for seed in c.SEEDS:
        support=pd.read_csv(c.model_dir(c.FULL_TASK,seed)/"retained_training_state_support.tsv",sep="\t")
        support["supported"]=support.local_clusters.ge(10)&support.distinct_patients.ge(72)&support.max_single_patient_contribution.le(.35);support.insert(0,"seed",seed);all_support.append(support)
        labels=np.load(c.model_dir(c.FULL_TASK,seed)/"all_labels.int32.npy",allow_pickle=False)[:17800];supported=support.supported.to_numpy(bool);coverage=math.fsum(weights[supported[labels]])
        seed_rows.append({"seed":seed,"mean_ARI_to_other_four":math.fsum(means[seed])/4,"support_state_fraction":float(supported.mean()),"supported_training_area":coverage,"support_gate_passed":bool(supported.mean()>=.8 and coverage>=.9),"states_below_historical_72":int((support.distinct_patients<72).sum())})
    medoid_support=pd.concat(all_support,ignore_index=True).loc[lambda value:value.seed.eq(medoid)].sort_values("within_state_id");supported=medoid_support.supported.to_numpy(bool)
    c_ref=math.fsum(ref_weights[supported[assignments[medoid]]]);scores=np.load(c.pca_dir(c.FULL_TASK)/"all_global_centered_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False);labels=np.load(c.model_dir(c.FULL_TASK,medoid)/"all_labels.int32.npy",allow_pickle=False)[:17800]
    with threadpool_limits(limits=1):silhouette=weighted_silhouette_exact(scores[:17800],labels,weights)
    mean_ari=float(pairs.ordinary_unweighted_ARI.mean());minimum=float(pairs.ordinary_unweighted_ARI.min());score=.5*mean_ari+.3*(silhouette+1)/2+.2*c_ref;seed_frame=pd.DataFrame(seed_rows)
    all_support_gate=bool(seed_frame.support_gate_passed.all());reasons=[]
    if not all_support_gate:reasons.append("not_all_five_runs_pass_support")
    if mean_ari<.8:reasons.append("mean_pairwise_ARI_below_0p8")
    if minimum<.6:reasons.append("minimum_pairwise_ARI_below_0p6")
    within_row={"representation":"within_WSI_PCA","medoid_seed":medoid,"A_seed_mean_pairwise_ARI":mean_ari,"minimum_pairwise_ARI":minimum,"silhouette":silhouette,"C_ref":c_ref,"Score_pre":score,"all_five_runs_support_gate":all_support_gate,"eligible_historical_numeric":not reasons,"failure_reasons":"|".join(reasons),"mean_support_state_fraction":float(seed_frame.support_state_fraction.mean()),"mean_supported_training_area":float(seed_frame.supported_training_area.mean())}
    ordinary=pd.read_csv(c.SOURCE_G/"evaluation/arm_evaluation.tsv",sep="\t").loc[lambda value:value.arm.eq("B_mean_only")].iloc[0]
    ordinary_row={"representation":"ordinary_total_variance_PCA","medoid_seed":int(ordinary.medoid_seed),"A_seed_mean_pairwise_ARI":float(ordinary.A_seed_mean_pairwise_ARI),"minimum_pairwise_ARI":float(ordinary.minimum_pairwise_ARI),"silhouette":float(ordinary.silhouette),"C_ref":float(ordinary.C_ref),"Score_pre":float(ordinary.Score_pre),"all_five_runs_support_gate":bool(ordinary.all_five_runs_support_gate),"eligible_historical_numeric":bool(ordinary.eligible),"failure_reasons":str(ordinary.failure_reasons),"mean_support_state_fraction":float(ordinary.mean_support_state_fraction),"mean_supported_training_area":float(ordinary.mean_supported_training_area)}
    comparison=pd.DataFrame([ordinary_row,within_row]);c.write_tsv(c.RESULT/"evaluation/full_representation_comparison.tsv",comparison);c.write_tsv(c.RESULT/"evaluation/full_seed_pair_ARI.tsv",pairs);c.write_tsv(c.RESULT/"evaluation/full_seed_pair_ARI_by_patient.tsv",pd.DataFrame(patient_pair_rows));c.write_tsv(c.RESULT/"evaluation/full_seed_summary.tsv",seed_frame);c.write_tsv(c.RESULT/"evaluation/full_all_seed_state_support.tsv",pd.concat(all_support,ignore_index=True))
    label_by_seed={seed:np.load(c.model_dir(c.FULL_TASK,seed)/"all_labels.int32.npy",allow_pickle=False)[:17800] for seed in c.SEEDS};patients=training.patient_id.astype(str).to_numpy();matrix_rows=[];matched_rows=[];pair_diag=[];matrix_root=c.RESULT/"recurrence/full_seed_matrices";matrix_root.mkdir(parents=True,exist_ok=True)
    for index,left_seed in enumerate(c.SEEDS):
        for right_seed in c.SEEDS[index+1:]:
            area,counts,mapping,optimum,ambiguous=_alignment_from_labels(label_by_seed[left_seed],label_by_seed[right_seed],weights,patients);path=matrix_root/f"seed{left_seed:03d}_seed{right_seed:03d}.npz";np.savez_compressed(path,patient_balanced_area_overlap=area,local_count_overlap=counts)
            mapping.insert(0,"seed_right",right_seed);mapping.insert(0,"seed_left",left_seed);matched_rows.append(mapping)
            for a in range(20):
                for b in range(20):matrix_rows.append({"seed_left":left_seed,"seed_right":right_seed,"left_state":a,"right_state":b,"patient_balanced_area_overlap":area[a,b],"local_count_overlap":counts[a,b]})
            pair_diag.append({"seed_left":left_seed,"seed_right":right_seed,"optimal_total_overlap":optimum,"global_optimum_ambiguous":ambiguous,"matched_states":int(mapping.alignment_status.eq("matched").sum()),"unmatched_states":int(mapping.alignment_status.ne("matched").sum()),"matrix_path":str(path.relative_to(c.ROOT))})
    medoid_rows=[]
    for other in c.SEEDS:
        if other==medoid:continue
        area,counts,mapping,optimum,ambiguous=_alignment_from_labels(label_by_seed[medoid],label_by_seed[other],weights,patients);mapping.insert(0,"other_seed",other);mapping.insert(0,"medoid_seed",medoid);matched=mapping.alignment_status.eq("matched");mapping["Jaccard_full_denominator_contribution"]=mapping.area_Jaccard.where(matched,0).fillna(0);mapping["retained_full_denominator_contribution"]=mapping.baseline_retained_fraction.where(matched,0).fillna(0);medoid_rows.append(mapping)
    medoid_detail=pd.concat(medoid_rows,ignore_index=True);recurrence=[]
    for state in range(20):
        values=medoid_detail.loc[medoid_detail.baseline_state_id.eq(state)];success=values.loc[values.alignment_status.eq("matched")]
        recurrence.append({"medoid_seed":medoid,"medoid_state":state,"successful_matches":len(success),"unmatched_or_absent_count":4-len(success),"fixed_denominator":4,"conditional_Jaccard_mean":float(success.area_Jaccard.mean()) if len(success) else None,"full_denominator_Jaccard_mean_unmatched_zero":math.fsum(values.Jaccard_full_denominator_contribution)/4,"conditional_retained_mean":float(success.baseline_retained_fraction.mean()) if len(success) else None,"full_denominator_retained_mean_unmatched_zero":math.fsum(values.retained_full_denominator_contribution)/4})
    c.write_parquet(c.RESULT/"recurrence/full_overlap_matrices_long.parquet",pd.DataFrame(matrix_rows));c.write_parquet(c.RESULT/"recurrence/full_matched_state_metrics_and_patient_sets.parquet",pd.concat(matched_rows,ignore_index=True));c.write_tsv(c.RESULT/"recurrence/full_pair_summary.tsv",pd.DataFrame(pair_diag));c.write_parquet(c.RESULT/"recurrence/full_medoid_vs_other_detail.parquet",medoid_detail);c.write_tsv(c.RESULT/"recurrence/full_medoid_state_complete_denominator.tsv",pd.DataFrame(recurrence))
    result={"schema_version":"contextmotifsurv.v16.V16_2I.full_evaluation.1.0.0","status":"complete","within_WSI_PCA":within_row,"ordinary_control":ordinary_row,"full_medoid_seed":medoid,"seed_pairs":10,"medoid_state_comparisons":80,"historical_numeric_eligibility_only":not reasons,"formal_selected_G":None,"analysis_authorized":False}
    c.write_json(completion,result);return result


def evaluate_pressure_slots()->dict[str,Any]:
    completion=c.RESULT/"evaluation/pressure_evaluation_summary.json"
    if completion.exists():return c.load_json(completion)
    rows,_,_=inputs();training=rows.iloc[:17800];anchor=np.load(c.model_dir(c.FULL_TASK,37)/"all_labels.int32.npy",allow_pickle=False);reference=pd.read_csv(c.REFERENCE_POSITIONS,sep="\t")
    h_manifest=pd.read_csv(c.H_MANIFEST,sep="\t").sort_values(["tss_rank","removal_kind"],kind="stable");all_eval=[];all_states=[];all_patients=[];all_mapping=[];all_composition=[];slot_rows=[]
    for item in h_manifest.itertuples(index=False):
        task=str(item.slot_id);_,retained,removed=_task_membership(task);fit_index=np.flatnonzero(training.patient_id.astype(str).isin(retained).to_numpy());removed_index=np.flatnonzero(training.patient_id.astype(str).isin(removed).to_numpy());weights=hpipe.patient_balanced_weights(training.iloc[fit_index]);labels=np.load(c.model_dir(task,37)/"all_labels.int32.npy",allow_pickle=False)
        area,counts,mapping,optimum,ambiguous=_alignment_from_labels(anchor[fit_index],labels[fit_index],weights,training.iloc[fit_index].patient_id.astype(str).to_numpy())
        directory=c.RESULT/f"pressure/{task}/evaluation";directory.mkdir(parents=True,exist_ok=True);np.savez_compressed(directory/"anchor_alignment_overlap.npz",patient_balanced_area_overlap=area,local_count_overlap=counts);c.write_tsv(directory/"anchor_alignment_mapping.tsv",mapping)
        expanded=hpipe._reference_expansion(rows,anchor,labels);evaluation_specs=[
            ("retained_development_local",fit_index,hpipe.patient_balanced_weights(training.iloc[fit_index])),
            ("removed_development_local",removed_index,hpipe.patient_balanced_weights(training.iloc[removed_index])),
            ("all356_development_local",np.arange(17800),hpipe.patient_balanced_weights(training)),
            ("old_reference_local",np.arange(17800,18100),hpipe.patient_balanced_weights(rows.iloc[17800:])),]
        summaries=[];states=[]
        for set_name,index,set_weights in evaluation_specs:
            summary,state=hpipe._evaluate_label_set(set_name,anchor[index],labels[index],set_weights,mapping);summary["patients"]=int(rows.iloc[index].patient_id.nunique());summaries.append(summary);states.append(state)
        physical_summary,physical_states=hpipe._evaluate_label_set("old_reference_physical",expanded.baseline_state_id.to_numpy(np.int32),expanded.slot_state_id.to_numpy(np.int32),hpipe.physical_reference_weights(expanded),mapping);physical_summary["patients"]=6;summaries.append(physical_summary);states.append(physical_states)
        evaluation=pd.DataFrame(summaries);state_frame=pd.concat(states,ignore_index=True);patient=hpipe._patient_ari_table(rows,anchor,labels,removed,expanded);composition=hpipe._slot_composition(rows,labels)
        for frame in (evaluation,state_frame,patient,composition,mapping):frame.insert(0,"removal_kind",str(item.removal_kind));frame.insert(0,"target_tss",str(item.target_tss));frame.insert(0,"task_id",task)
        c.write_tsv(directory/"evaluation_set_summary.tsv",evaluation);c.write_parquet(directory/"evaluation_state_metrics.parquet",state_frame);c.write_parquet(directory/"patient_ARI.parquet",patient);c.write_parquet(directory/"WSI_area_composition.parquet",composition);c.write_tsv(directory/"anchor_alignment_mapping_with_identity.tsv",mapping)
        all_eval.append(evaluation);all_states.append(state_frame);all_patients.append(patient);all_mapping.append(mapping);all_composition.append(composition)
        slot_rows.append({"task_id":task,"target_tss":str(item.target_tss),"removal_kind":str(item.removal_kind),"retained_patients":len(retained),"removed_patients":len(removed),"alignment_optimal_total_overlap":optimum,"alignment_global_ambiguity":ambiguous,"absent_anchor_states":int(mapping.alignment_status.eq("absent_in_alignment_training").sum()),"unmatched_anchor_states":int(mapping.alignment_status.eq("unmatched").sum()),"old_reference_physical_ARI":float(physical_summary["ordinary_unweighted_ARI"]),"old_reference_mapping_coverage":float(physical_summary["baseline_area_mapping_coverage"])})
    evaluation=pd.concat(all_eval,ignore_index=True);state=pd.concat(all_states,ignore_index=True);patient=pd.concat(all_patients,ignore_index=True);mapping=pd.concat(all_mapping,ignore_index=True);composition=pd.concat(all_composition,ignore_index=True);slots=pd.DataFrame(slot_rows)
    c.write_tsv(c.RESULT/"evaluation/within_pressure_all_set_summary.tsv",evaluation);c.write_parquet(c.RESULT/"evaluation/within_pressure_all_state_metrics.parquet",state);c.write_parquet(c.RESULT/"evaluation/within_pressure_all_patient_ARI.parquet",patient);c.write_parquet(c.RESULT/"matching/within_pressure_all_alignment_mapping.parquet",mapping);c.write_parquet(c.RESULT/"composition/within_pressure_WSI_area_composition.parquet",composition);c.write_tsv(c.RESULT/"evaluation/within_pressure_slot_summary.tsv",slots)
    ordinary=pd.read_csv(c.SOURCE_H/"evaluation/all_slot_set_summary.tsv",sep="\t").rename(columns={"slot_id":"task_id"});ordinary.insert(0,"representation","ordinary_total_variance_PCA");within=evaluation.copy();within.insert(0,"representation","within_WSI_variance_PCA");c.write_tsv(c.RESULT/"evaluation/ordinary_within_pressure_set_comparison.tsv",pd.concat([ordinary,within],ignore_index=True,sort=False))
    metric_names=("ordinary_unweighted_ARI","Jaccard_sum_div_fixed20_missing_zero","Jaccard_mean_over_baseline_nonempty_unmatched_zero","conditional_Jaccard_mean_matched_evaluable","baseline_area_mapping_coverage","slot_area_mapping_coverage");pair_rows=[]
    for tss in sorted(h_manifest.target_tss.astype(str).unique()):
        source_task=str(h_manifest.loc[(h_manifest.target_tss.astype(str)==tss)&h_manifest.removal_kind.eq("source_removed"),"slot_id"].iloc[0]);random_task=str(h_manifest.loc[(h_manifest.target_tss.astype(str)==tss)&h_manifest.removal_kind.eq("random_size_matched"),"slot_id"].iloc[0]);record={"target_tss":tss,"source_task":source_task,"random_task":random_task,"removed_patients":int(h_manifest.loc[h_manifest.slot_id.eq(source_task),"removed_patients"].iloc[0])}
        for set_name in ("retained_development_local","removed_development_local","all356_development_local","old_reference_local","old_reference_physical"):
            for representation,frame in (("within",evaluation),("ordinary",ordinary)):
                source=frame.loc[(frame.task_id.eq(source_task))&frame.evaluation_set.eq(set_name)].iloc[0];random=frame.loc[(frame.task_id.eq(random_task))&frame.evaluation_set.eq(set_name)].iloc[0]
                for metric in metric_names:
                    delta=float(source[metric]-random[metric]) if pd.notna(source[metric]) and pd.notna(random[metric]) else None;record[f"{set_name}__{representation}__source__{metric}"]=source[metric];record[f"{set_name}__{representation}__random__{metric}"]=random[metric];record[f"{set_name}__{representation}__source_minus_random__{metric}"]=delta
            for metric in metric_names:
                w=record[f"{set_name}__within__source_minus_random__{metric}"];o=record[f"{set_name}__ordinary__source_minus_random__{metric}"];record[f"{set_name}__within_minus_ordinary_difference_of_source_random_differences__{metric}"]=float(w-o) if pd.notna(w) and pd.notna(o) else None
        pair_rows.append(record)
    pairs=pd.DataFrame(pair_rows);c.write_tsv(c.RESULT/"evaluation/within_vs_ordinary_source_random_pairs.tsv",pairs)
    result={"schema_version":"contextmotifsurv.v16.V16_2I.pressure_evaluation.1.0.0","status":"complete","pressure_slots":42,"evaluation_rows":len(evaluation),"state_rows":len(state),"patient_rows":len(patient),"mapping_rows":len(mapping),"composition_rows":len(composition),"source_random_pairs":len(pairs),"absent_anchor_states":int(mapping.alignment_status.eq("absent_in_alignment_training").sum()),"unmatched_anchor_states":int(mapping.alignment_status.eq("unmatched").sum()),"evaluation_rematching":False}
    c.write_json(completion,result);return result


def model_statistics_and_figures()->dict[str,Any]:
    completion=c.RESULT/"diagnostics/model_statistics_summary.json"
    if completion.exists():return c.load_json(completion)
    rows,_,order=inputs();training=rows.iloc[:17800];weights=hpipe.patient_balanced_weights(training);patients=training.patient_id.astype(str).to_numpy();patient_tss=order.set_index("patient_id").tss.astype(str).to_dict();tss_per_row=np.asarray([patient_tss[value] for value in patients]);tss_counts=order.tss.astype(str).value_counts().to_dict();all_tss=sorted(tss_counts)
    full_summary=c.load_json(c.RESULT/"evaluation/full_branch_summary.json");within_medoid=int(full_summary["full_medoid_seed"]);models=[]
    for representation in ("ordinary_total_variance_PCA","within_WSI_variance_PCA"):
        for seed in c.SEEDS:models.append((representation,c.FULL_TASK,seed))
        h_manifest=pd.read_csv(c.H_MANIFEST,sep="\t")
        for task in h_manifest.slot_id.astype(str):models.append((representation,task,37))
    detail=[];concentration=[]
    for representation,task,seed in models:
        if representation=="within_WSI_variance_PCA":labels=np.load(c.model_dir(task,seed)/"all_labels.int32.npy",allow_pickle=False)[:17800]
        elif task==c.FULL_TASK:labels=pd.read_parquet(c.ordinary_model_dir(task,seed)/"local_to_global.parquet").global_state_id.to_numpy(np.int32)[:17800]
        else:labels=np.load(c.ordinary_model_dir(task,seed)/"all_labels.int32.npy",allow_pickle=False)[:17800]
        for state in range(20):
            selected=labels==state;state_area=math.fsum(weights[selected]);present_patients=set(patients[selected]);fractions=[]
            for tss in all_tss:
                site=selected&(tss_per_row==tss);area=math.fsum(weights[site]);fraction=area/state_area if state_area else 0;appearing=len({patients[index] for index in np.flatnonzero(site)});baseline=tss_counts[tss]/356;fractions.append(fraction)
                detail.append({"representation":representation,"task_id":task,"seed":seed,"state_id":state,"tss":tss,"appearing_patients":appearing,"TSS_patients":tss_counts[tss],"TSS_appearance_rate":appearing/tss_counts[tss],"state_patients":len(present_patients),"state_patient_fraction_from_TSS":appearing/len(present_patients) if present_patients else None,"state_area":state_area,"TSS_state_area":area,"TSS_state_area_fraction":fraction,"TSS_cohort_fraction":baseline,"area_fraction_to_cohort_enrichment":fraction/baseline})
            positive=[value for value in fractions if value>0];hhi=math.fsum(value*value for value in fractions);entropy=-math.fsum(value*math.log(value) for value in positive)
            concentration.append({"representation":representation,"task_id":task,"seed":seed,"state_id":state,"state_patients":len(present_patients),"positive_TSS":len(positive),"maximum_TSS_area_fraction":max(fractions),"TSS_area_HHI":hhi,"effective_TSS_number":1/hhi if hhi else None,"normalized_TSS_entropy":entropy/math.log(21) if positive else None})
    detail_frame=pd.DataFrame(detail);concentration_frame=pd.DataFrame(concentration);c.write_parquet(c.RESULT/"source_statistics/all_94_model_state_TSS_composition.parquet",detail_frame);c.write_parquet(c.RESULT/"source_statistics/all_94_model_state_concentration.parquet",concentration_frame)
    model_concentration=concentration_frame.groupby(["representation","task_id","seed"],as_index=False).agg(mean_maximum_TSS_area_fraction=("maximum_TSS_area_fraction","mean"),mean_TSS_area_HHI=("TSS_area_HHI","mean"),mean_effective_TSS_number=("effective_TSS_number","mean"));c.write_tsv(c.RESULT/"source_statistics/model_concentration_summary.tsv",model_concentration)
    full_compositions=[]
    for seed in c.SEEDS:
        labels=np.load(c.model_dir(c.FULL_TASK,seed)/"all_labels.int32.npy",allow_pickle=False);frame=hpipe._slot_composition(rows,labels).rename(columns={"slot_state_id":"within_state_id"});frame.insert(0,"seed",seed);frame.insert(0,"task_id",c.FULL_TASK);full_compositions.append(frame)
    full_composition=pd.concat(full_compositions,ignore_index=True);c.write_parquet(c.RESULT/"composition/within_full_WSI_area_composition.parquet",full_composition)
    pressure_composition=pd.read_parquet(c.RESULT/"composition/within_pressure_WSI_area_composition.parquet");all_composition=pd.concat([full_composition,pressure_composition.rename(columns={"slot_state_id":"within_state_id"})],ignore_index=True,sort=False);c.write_parquet(c.RESULT/"composition/all_47_model_WSI_area_composition.parquet",all_composition)
    variance=[]
    for task in [c.FULL_TASK,*pd.read_csv(c.H_MANIFEST,sep="\t").slot_id.astype(str).tolist()]:variance.append(pd.read_csv(c.pca_dir(task)/"same_denominator_variance_comparison.tsv",sep="\t"))
    variance_frame=pd.concat(variance,ignore_index=True);c.write_tsv(c.RESULT/"diagnostics/all_43_PCA_same_denominator_variance.tsv",variance_frame)
    _render_figures(model_concentration,variance_frame,within_medoid)
    result={"schema_version":"contextmotifsurv.v16.V16_2I.model_statistics.1.0.0","status":"complete","models_compared":94,"state_TSS_rows":len(detail_frame),"state_concentration_rows":len(concentration_frame),"new_model_WSI_composition_rows":len(all_composition),"new_models":47,"WSI_per_model":362,"variance_rows":len(variance_frame),"fixed_spatial_WSI":6,"new_HE_reads":0}
    c.write_json(completion,result);return result


def _palette()->np.ndarray:
    values=[]
    for state in range(20):
        red,green,blue=colorsys.hsv_to_rgb((state*.61803398875)%1,.72,.9);values.append((int(red*255),int(green*255),int(blue*255)))
    return np.asarray(values,dtype=np.uint8)


def _bar(values:list[float],labels:list[str],title:str,path:Path,ymax:float|None=None,zero_shift:float|None=None)->None:
    from PIL import Image,ImageDraw
    finite=[float(value) for value in values if pd.notna(value)];limit=float(ymax if ymax is not None else max(finite+[1e-12])*1.08)
    image=Image.new("RGB",(1200,620),"white");draw=ImageDraw.Draw(image);left,right,top,bottom=75,1160,65,525
    draw.text((20,18),title,fill="black");draw.rectangle((left,top,right,bottom),outline="black",width=2);width=(right-left)/max(1,len(values))
    for index,(raw,label) in enumerate(zip(values,labels,strict=True)):
        value=float(raw);x0=int(left+index*width+4);x1=int(left+(index+1)*width-4);y=int(bottom-min(max(value,0)/limit,1)*(bottom-top))
        draw.rectangle((x0,y,x1,bottom),fill=tuple(int(item) for item in _palette()[index%20]));draw.text((x0,bottom+8),str(label),fill="black");draw.text((x0,max(top,y-17)),f"{value:.3f}",fill="black")
    if zero_shift is not None:
        y=int(bottom-min(max(zero_shift,0)/limit,1)*(bottom-top))
        for x in range(left,right,14):draw.line((x,y,min(x+7,right),y),fill=(160,20,20),width=2)
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f".tmp.{os.getpid()}");image.save(temporary,format="PNG");os.replace(temporary,path)


def _render_spatial_pair(patch:pd.DataFrame,ordinary:np.ndarray,within:np.ndarray,new_to_old:dict[int,int],path:Path,wsi_id:str,ordinary_seed:int,within_seed:int)->None:
    from PIL import Image,ImageDraw
    grid_rows=patch.global_grid_row.to_numpy(np.int64);grid_columns=patch.global_grid_column.to_numpy(np.int64);row_span=max(1,int(grid_rows.max()-grid_rows.min()+1));column_span=max(1,int(grid_columns.max()-grid_columns.min()+1));longest=max(row_span,column_span);scale=min(1,620/longest);height=max(90,int(math.ceil(row_span*scale)));width=max(90,int(math.ceil(column_span*scale)))
    yy=np.floor((grid_rows-grid_rows.min())*(height-1)/max(1,row_span-1)).astype(int);xx=np.floor((grid_columns-grid_columns.min())*(width-1)/max(1,column_span-1)).astype(int);order=np.argsort(patch.effective_valid_tissue_area_um2.to_numpy(float),kind="stable");palette=_palette()
    canvas=Image.new("RGB",(2*width+28,height+82),"white");draw=ImageDraw.Draw(canvas);draw.text((8,6),f"{wsi_id} | cached-grid numeric state comparison; no H&E read",fill="black")
    for index,(name,raw,mapping) in enumerate((("ordinary B",ordinary,{state:state for state in range(20)}),("within-WSI PCA",within,new_to_old))):
        raster=np.full((height,width,3),244,dtype=np.uint8);mapped=np.asarray([mapping.get(int(state),-1) for state in raw],dtype=int);colors=np.asarray([(205,205,205) if state<0 else tuple(palette[state]) for state in mapped],dtype=np.uint8);raster[yy[order],xx[order]]=colors[order];canvas.paste(Image.fromarray(raster,mode="RGB"),(index*(width+28),32));seed=ordinary_seed if index==0 else within_seed;draw.text((index*(width+28)+4,height+44),f"{name}, medoid seed {seed}; new colors matched by P356 training-area overlap",fill="black")
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f".tmp.{os.getpid()}");canvas.save(temporary,format="PNG");os.replace(temporary,path)


def _render_figures(model_concentration:pd.DataFrame,variance:pd.DataFrame,within_medoid:int)->None:
    output=c.FIGURE/"diagnostics";output.mkdir(parents=True,exist_ok=True);comparison=pd.read_csv(c.RESULT/"evaluation/full_representation_comparison.tsv",sep="\t")
    for metric,ymax in (("A_seed_mean_pairwise_ARI",1),("minimum_pairwise_ARI",1),("silhouette",1),("C_ref",1),("mean_supported_training_area",1)):
        _bar(comparison[metric].astype(float).tolist(),["ordinary","within"],f"P356 full comparison: {metric}",output/f"full_{metric}.png",ymax=ymax)
    full=model_concentration.loc[model_concentration.task_id.eq(c.FULL_TASK)]
    ordinary_seed=int(comparison.loc[comparison.representation.eq("ordinary_total_variance_PCA"),"medoid_seed"].iloc[0]);selected=full.loc[((full.representation.eq("ordinary_total_variance_PCA"))&(full.seed.eq(ordinary_seed)))|((full.representation.eq("within_WSI_variance_PCA"))&(full.seed.eq(within_medoid)))]
    _bar(selected.mean_TSS_area_HHI.astype(float).tolist(),["ordinary","within"],"P356 medoid: mean state TSS-area HHI",output/"full_medoid_source_HHI.png",ymax=1)
    full_variance=variance.loc[variance.task_id.eq(c.FULL_TASK)]
    _bar(full_variance.W_retained_fraction.astype(float).tolist(),["ordinary","within"],"P356: within-patient variance retention on same W denominator",output/"full_same_denominator_W_retention.png",ymax=max(1,float(full_variance.W_retained_fraction.max())*1.05))
    pairs=pd.read_csv(c.RESULT/"evaluation/within_vs_ordinary_source_random_pairs.tsv",sep="\t");key="old_reference_physical__within_minus_ordinary_difference_of_source_random_differences__ordinary_unweighted_ARI";_bar((pairs[key]+1).astype(float).tolist(),pairs.target_tss.astype(str).tolist(),"Reference ARI: within-minus-ordinary source/random difference (shifted +1)",output/"pressure_reference_difference_of_differences.png",ymax=2,zero_shift=1)

    rows,_,_=inputs();training=rows.iloc[:17800];weights=hpipe.patient_balanced_weights(training);patients=training.patient_id.astype(str).to_numpy();old_local=pd.read_parquet(c.ordinary_model_dir(c.FULL_TASK,ordinary_seed)/"local_to_global.parquet");old_labels=old_local.global_state_id.to_numpy(np.int32);new_labels=np.load(c.model_dir(c.FULL_TASK,within_medoid)/"all_labels.int32.npy",allow_pickle=False)
    _,_,mapping,_,_=_alignment_from_labels(old_labels[:17800],new_labels[:17800],weights,patients);new_to_old={int(item.matched_slot_state_id):int(item.baseline_state_id) for item in mapping.itertuples(index=False) if item.alignment_status=="matched"}
    assets=pd.read_parquet(c.ASSET_MANIFEST);display=pd.read_csv(c.DISPLAY_WSI,sep="\t");spatial=[]
    for item in display.itertuples(index=False):
        asset=assets.loc[assets.wsi_id.astype(str).eq(str(item.wsi_id))].iloc[0];patch=pd.read_parquet(Path(asset.patch_local_mapping_path));old=old_local.loc[old_local.wsi_id.astype(str).eq(str(item.wsi_id))].set_index("local_id").global_state_id.reindex(patch.local_id.astype(int)).to_numpy(np.int32);new=pd.DataFrame({"wsi_id":rows.wsi_id.astype(str),"local_id":rows.local_id,"state":new_labels}).loc[lambda value:value.wsi_id.eq(str(item.wsi_id))].set_index("local_id").state.reindex(patch.local_id.astype(int)).to_numpy(np.int32);path=c.FIGURE/"fixed6_spatial_comparison"/f"{item.wsi_id}.png";_render_spatial_pair(patch,old,new,new_to_old,path,str(item.wsi_id),ordinary_seed,within_medoid);spatial.append({"wsi_id":str(item.wsi_id),"role":str(item.role),"cached_patch_rows":len(patch),"ordinary_medoid_seed":ordinary_seed,"within_medoid_seed":within_medoid,"figure_path":str(path.relative_to(c.ROOT)),"new_WSI_header_reads":0,"new_HE_pixel_reads":0})
    c.write_tsv(c.MANIFEST/"fixed6_spatial_manifest.tsv",pd.DataFrame(spatial));c.write_tsv(c.RESULT/"matching/full_medoid_within_to_ordinary_color_alignment.tsv",mapping)


def resource_summary()->dict[str,Any]:
    records=[c.load_json(path) for path in sorted(c.LOG.glob("resource_*_attempt*.json"))];peaks=[];rss=[];cpu_seconds=0.0;wall=0.0
    for record in records:
        evidence=record.get("resource",{});wall+=float(evidence.get("phase_wall_seconds",0));cpu_seconds+=float(evidence.get("observed_process_tree_cpu_seconds_lower_bound",0))
        if evidence.get("peak_process_tree_rss_bytes") is not None:rss.append(float(evidence["peak_process_tree_rss_bytes"]))
        for item in evidence.get("per_pid_evidence",[]):
            if item.get("cpu_percent_peak") is not None:peaks.append(float(item["cpu_percent_peak"]))
    latest={}
    for record in records:
        key=(record.get("phase"),record.get("subject"));latest[key]=max(latest.get(key,record),record,key=lambda item:int(item.get("attempt",0)))
    raw=[];adjudicated=[];effective=[]
    for record in records:
        for violation in record.get("resource",{}).get("cpu200_violations",[]):
            entry={"phase":record.get("phase"),"subject":record.get("subject"),"attempt":record.get("attempt"),**violation};raw.append(entry);pid_rows=record.get("resource",{}).get("per_pid_evidence",[]);one_cpu=all(all(len(str(value).split(","))==1 for value in row.get("affinity_values",[]) if value) for row in pid_rows);newer=latest.get((record.get("phase"),record.get("subject")),{});recovered=newer.get("status")=="complete" and int(newer.get("attempt",0))>int(record.get("attempt",0))
            (adjudicated if violation.get("reason")=="cpu_percent_over_200" and one_cpu and recovered else effective).append(entry)
    complete=all(item.get("status")=="complete" for item in latest.values())
    return {"schema_version":"contextmotifsurv.v16.V16_2I.resources.1.0.0","run_id":c.RUN_ID,"status":"complete_with_preserved_recovered_failure" if complete and any(item.get("status")=="failed" for item in records) else ("complete" if complete else "incomplete_or_unrecovered_failure"),"attempt_records":len(records),"complete_attempts":sum(item.get("status")=="complete" for item in records),"failed_attempts":sum(item.get("status")=="failed" for item in records),"phase_wall_seconds_sum":wall,"observed_process_tree_CPU_seconds_lower_bound":cpu_seconds,"maximum_recorded_PID_CPU_percent":max(peaks,default=None),"peak_process_tree_rss_bytes":max(rss,default=None),"CPU200_violations":len(effective),"raw_CPU200_flags":len(raw),"adjudicated_endpoint_quantization_flags":len(adjudicated),"raw_CPU200_flag_details":raw,"all_phase_subjects_latest_attempt_complete":complete,"monitor_errors":sum(len(item.get("resource",{}).get("monitor_errors",[])) for item in records),"GPU_used":False,"GPU_count":0,"maximum_parallel_compute_workers":1,"library_threads":1,"affinity_CPUs_per_PID":1,"new_PCA_fits":43,"new_global_main_fits":47,"new_WSI_reads":0,"new_UNI_extractions":0,"new_local_K50_fits":0}


def finalize(independent_status:str="pending")->dict[str,Any]:
    full=c.load_json(c.RESULT/"evaluation/full_branch_summary.json");pressure=c.load_json(c.RESULT/"evaluation/pressure_evaluation_summary.json");diagnostics=c.load_json(c.RESULT/"diagnostics/model_statistics_summary.json");resources=resource_summary();c.write_json(c.RESULT/"resource_summary.json",resources)
    summary={"schema_version":"contextmotifsurv.v16.V16_2I.run_summary.1.0.0","run_id":c.RUN_ID,"status":"complete" if independent_status=="passed" else "automatic_products_complete_verification_pending","I0_complete":(c.RESULT/"I0_input_summary.json").exists(),"I1_full_complete":full["status"]=="complete","I2_pressure_complete":pressure["pressure_slots"]==42,"I3_diagnostics_reports_complete":diagnostics["status"]=="complete","new_PCA_fits":43,"new_global_main_fits":47,"full_main_fits":5,"pressure_main_fits":42,"failed_model_slots":0,"within_full_medoid_seed":full["full_medoid_seed"],"independent_verification_status":independent_status,"all_new_local_assignments":47*18100,"all_new_WSI_compositions":47*362*20,"source_statistics_models":94,"source_statistics_states":1880,"source_statistics_state_TSS_rows":39480,"fixed_spatial_WSI":6,"new_WSI_header_reads":0,"new_WSI_pixel_reads":0,"UNI_extractions":0,"local_K50_fits":0,"manual_review_status":"not_required_by_user","bootstrap_runs":0,"permutation_runs":0,"shift_runs":0,"cell_runs":0,"motif_runs":0,"OS_runs":0,"formal_selected_G":None,"freeze_a_reached":False,"freeze_b_reached":False,"analysis_authorized":False,"V16_3_authorized":False,"confirmation_access_authorized":False,"independent_validation_claimed":False,"pathology_accuracy_claimed":False,"additional_parameter_search":False,"TSS_used_as_feature_or_correction":False,"output_WSI_centering":False,"GPU_used":False,"resource_status":resources["status"],"unresolved_engineering_blockers":[]}
    c.write_json(c.RESULT/"run_summary.json",summary);_write_reports(summary);return summary


def _write_reports(summary:dict[str,Any])->None:
    comparison=pd.read_csv(c.RESULT/"evaluation/full_representation_comparison.tsv",sep="\t").set_index("representation");ordinary=comparison.loc["ordinary_total_variance_PCA"];within=comparison.loc["within_WSI_PCA"];concentration=pd.read_csv(c.RESULT/"source_statistics/model_concentration_summary.tsv",sep="\t");ordinary_c=concentration.loc[(concentration.representation.eq("ordinary_total_variance_PCA"))&(concentration.task_id.eq(c.FULL_TASK))&(concentration.seed.eq(int(ordinary.medoid_seed)))].iloc[0];within_c=concentration.loc[(concentration.representation.eq("within_WSI_variance_PCA"))&(concentration.task_id.eq(c.FULL_TASK))&(concentration.seed.eq(int(within.medoid_seed)))].iloc[0];variance=pd.read_csv(c.RESULT/"diagnostics/all_43_PCA_same_denominator_variance.tsv",sep="\t");full_v=variance.loc[variance.task_id.eq(c.FULL_TASK)].set_index("basis_kind");pairs=pd.read_csv(c.RESULT/"evaluation/within_vs_ordinary_source_random_pairs.tsv",sep="\t");mapping=pd.read_parquet(c.RESULT/"matching/within_pressure_all_alignment_mapping.parquet");resources=c.load_json(c.RESULT/"resource_summary.json")
    ref_w=pairs["old_reference_physical__within__source_minus_random__ordinary_unweighted_ARI"];ref_o=pairs["old_reference_physical__ordinary__source_minus_random__ordinary_unweighted_ARI"];ret_w=pairs["retained_development_local__within__source_minus_random__baseline_area_mapping_coverage"];ret_o=pairs["retained_development_local__ordinary__source_minus_random__baseline_area_mapping_coverage"]
    stable=bool(float(within.A_seed_mean_pairwise_ARI)>=float(ordinary.A_seed_mean_pairwise_ARI) and float(within.minimum_pairwise_ARI)>=float(ordinary.minimum_pairwise_ARI));less_source=bool(float(within_c.mean_TSS_area_HHI)<float(ordinary_c.mean_TSS_area_HHI) and float(within_c.mean_maximum_TSS_area_fraction)<float(ordinary_c.mean_maximum_TSS_area_fraction));pressure_better=bool(ref_w.mean()>=ref_o.mean() and ret_w.mean()>=ret_o.mean());overall=stable and less_source and pressure_better
    absent=int(mapping.alignment_status.eq("absent_in_alignment_training").sum());unmatched=int(mapping.alignment_status.eq("unmatched").sum());report=f"""# V16-2I WSI内PCA方向诊断报告

## 固定方法与执行结果

严格完成43个新within-WSI PCA32和47个G20主fit：P356五seed，以及原样复用H保留/剔除名单的42个seed37压力模型。PCA方向由训练WSI内local mean残差学习；KMeans和全部分配均使用`((x-global training mean)/global training std) @ V.T`，没有逐WSI输出中心化，也没有把TSS作为特征或纠偏。

## P356稳定性与既有同口径指标

| 基 | medoid | seed均值ARI | 最低ARI | silhouette | C_ref | Score_pre | 支持面积 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary PCA | {int(ordinary.medoid_seed)} | {ordinary.A_seed_mean_pairwise_ARI:.6f} | {ordinary.minimum_pairwise_ARI:.6f} | {ordinary.silhouette:.6f} | {ordinary.C_ref:.6f} | {ordinary.Score_pre:.6f} | {ordinary.mean_supported_training_area:.6f} |
| within-WSI PCA | {int(within.medoid_seed)} | {within.A_seed_mean_pairwise_ARI:.6f} | {within.minimum_pairwise_ARI:.6f} | {within.silhouette:.6f} | {within.C_ref:.6f} | {within.Score_pre:.6f} | {within.mean_supported_training_area:.6f} |

新支路medoid由本轮10对固定参考ARI重新确定，并未预先固定37。历史72患者/支持门仅作同口径描述，不阻断压力测试；C_ref是固定参考覆盖而不是病理分配成功率。

## 来源集中与同分母方差

P356 medoid状态平均TSS面积HHI由`{ordinary_c.mean_TSS_area_HHI:.6f}`变为`{within_c.mean_TSS_area_HHI:.6f}`，平均最大TSS面积份额由`{ordinary_c.mean_maximum_TSS_area_fraction:.6f}`变为`{within_c.mean_maximum_TSS_area_fraction:.6f}`。同一标准化训练数据上，普通/within基保留的W比例为`{full_v.loc['ordinary_total_variance_PCA','W_retained_fraction']:.6f}`/`{full_v.loc['within_WSI_variance_PCA','W_retained_fraction']:.6f}`，B比例为`{full_v.loc['ordinary_total_variance_PCA','B_retained_fraction']:.6f}`/`{full_v.loc['within_WSI_variance_PCA','B_retained_fraction']:.6f}`。这些是表示诊断，不是病理质量证据；T、B、W及各自分母均保存在明细表中。

## 42槽来源压力

21个来源各只有一个同人数随机对照。旧参考物理位置ARI的source−random差，within均值`{ref_w.mean():+.6f}`、ordinary均值`{ref_o.mean():+.6f}`、两差之差均值`{(ref_w-ref_o).mean():+.6f}`；保留患者匹配面积覆盖的对应均值为`{ret_w.mean():+.6f}`、`{ret_o.mean():+.6f}`和`{(ret_w-ret_o).mean():+.6f}`。这是描述性比较，无p值、置信区间或因果/独立验证声明。

42槽×20状态全部报告；训练匹配中absent状态`{absent}`行、零重叠unmatched状态`{unmatched}`行。unmatched在完整分母贡献0；评价集真正baseline为空者单列not_evaluable。匹配只在保留患者学习，锁定后才评价剔除患者和旧参考。

## 综合判断与边界

稳定性两项均不低于ordinary：`{stable}`；两个来源集中聚合指标均下降：`{less_source}`；两个预定压力均值方向均不差于ordinary：`{pressure_better}`。因此按三类证据同时满足的保守判断，整体改善=`{overall}`。即使某单项改善，也不据此正式选模或声称组织状态更准确。

未读新WSI/header/H&E，未运行人工评分、UNI、K50、bootstrap、置换、shift、细胞、motif、OS或V16-3/4。6名确认患者全部WSI继续封存。`selected_G=null`、Freeze A/B=false、`analysis_authorized=false`。
"""
    handoff=f"""# V16-2I handoff

V16-2I I0–I3自动任务完成：43/43个新PCA、47/47个主fit、47套18,100 local映射、47×362×20面积组成、94模型全部状态来源统计、完整42槽压力诊断和固定6张缓存网格空间对照均已交付。科学解释见`reports/V16_2I_WITHIN_WSI_PCA_REPORT.md`。

本支路P356 medoid为seed `{int(within.medoid_seed)}`。资源为CPU顺序执行、单CPU affinity、库线程1、GPU 0；最高原始采样PID CPU `{resources['maximum_recorded_PID_CPU_percent']}`%，有效CPU200违规`{resources['CPU200_violations']}`、监控错误`{resources['monitor_errors']}`。新WSI/UNI/K50均为0，6名确认患者继续完全封存。

独立核验：`logs/v16_2i_within_wsi_pca_v1/verification.json`。

只读复核：

```bash
V16_2I_VERIFY_MODE=readonly bash scripts/run_python.sh < scripts/v16_2i_stdin_bootstrap.py
```

`selected_G=null`、Freeze A/B=false、`analysis_authorized=false`；未进入下游阶段。
"""
    for relative,text in (("reports/V16_2I_WITHIN_WSI_PCA_REPORT.md",report),("reports/V16_2I_HANDOFF.md",handoff)):
        path=c.ROOT/relative;temporary=path.with_name(path.name+f".tmp.{os.getpid()}");temporary.write_text(text,encoding="utf-8");os.replace(temporary,path)
