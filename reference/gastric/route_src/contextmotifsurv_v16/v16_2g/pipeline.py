"""V16-2G descriptor-block fitting, evaluation, recurrence, and reporting."""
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
from contextmotifsurv_v16.v16_2g import common as c


def _save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def inputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = pd.read_parquet(c.SOURCE_RESULT / "inputs/local_cluster_rows.parquet")
    matrix = np.load(c.SOURCE_RESULT / "inputs/descriptors_18100x3072.float64.npy", mmap_mode="r", allow_pickle=False)
    shared_rows = pd.read_parquet(c.SOURCE_RESULT / "shared/local_cluster_inputs.parquet")
    weights = shared_rows.fit_weight.to_numpy(dtype=np.float64)[:c.TRAINING_ROWS]
    if len(rows) != c.ALL_ROWS or matrix.shape != (c.ALL_ROWS, 3072) or len(weights) != c.TRAINING_ROWS:
        raise RuntimeError("V16-2F source rows/matrix/weights changed")
    if rows.local_key.astype(str).tolist() != shared_rows.local_key.astype(str).tolist():
        raise RuntimeError("V16-2F source row identities are not aligned")
    return rows, matrix, weights


def freeze_inputs() -> dict[str, Any]:
    completion = c.RESULT / "G0_input_summary.json"
    if completion.exists():
        return c.load_json(completion)
    c.ensure_roots()
    rows, matrix, weights = inputs()
    roles = pd.read_csv(c.ROLE_MANIFEST, sep="\t")
    assets = pd.read_parquet(c.ASSET_MANIFEST)
    confirmation = set(roles.loc[roles.role.eq("confirmation"), "patient_id"].astype(str))
    training = rows.loc[rows.role.eq("training")]
    reference = rows.loc[rows.role.eq("old_reference")]
    if training.patient_id.nunique() != c.P or len(training) != c.TRAINING_ROWS:
        raise RuntimeError("training role denominator differs from P356x50")
    if reference.patient_id.nunique() != 6 or len(reference) != c.REFERENCE_ROWS:
        raise RuntimeError("reference role denominator differs from 6x50")
    if confirmation & set(rows.patient_id.astype(str)) or confirmation & set(assets.patient_id.astype(str)):
        raise RuntimeError("confirmation patient leaked into source inputs/assets")
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=5e-15):
        raise RuntimeError("source P356 weights do not sum to one")
    patient_sums = pd.DataFrame({"patient_id": training.patient_id, "weight": weights}).groupby("patient_id").weight.sum()
    if float(np.max(np.abs(patient_sums.to_numpy() - 1/c.P))) > 5e-15:
        raise RuntimeError("source patient weights are not equal")
    if not all(np.isfinite(matrix[start:start+256]).all() for start in range(0, len(matrix), 256)):
        raise RuntimeError("source descriptor contains nonfinite values")
    reference_positions = pd.read_csv(c.REFERENCE_POSITIONS_PATH, sep="\t")
    display = pd.read_csv(c.DISPLAY_WSI_PATH, sep="\t")
    if len(reference_positions) != c.REFERENCE_POSITIONS or reference_positions.patient_id.nunique() != 6:
        raise RuntimeError("fixed reference denominator changed")
    if len(display) != 6 or display.wsi_id.nunique() != 6:
        raise RuntimeError("fixed spatial display WSI changed")
    for seed in c.SEEDS:
        if not (c.model_dir("A_mean_std", seed) / "run_summary.json").exists():
            raise RuntimeError(f"A baseline seed {seed} is unavailable")
    baseline = c.load_json(c.SOURCE_RESULT / "evaluation/evaluation_summary.json")
    if int(baseline["medoid_seed"]) != 71:
        raise RuntimeError("A baseline representative seed differs from accepted V16-2F")

    input_manifest = pd.DataFrame([
        {"input_id": "descriptors", "path": str((c.SOURCE_RESULT / "inputs/descriptors_18100x3072.float64.npy").relative_to(c.ROOT)), "role": "frozen_mean_plus_population_std", "shape_or_rows": "18100x3072", "source_run": c.SOURCE_RUN},
        {"input_id": "local_rows", "path": str((c.SOURCE_RESULT / "inputs/local_cluster_rows.parquet").relative_to(c.ROOT)), "role": "frozen_patient_WSI_local_keys_and_area", "shape_or_rows": str(len(rows)), "source_run": c.SOURCE_RUN},
        {"input_id": "weights", "path": str((c.SOURCE_RESULT / "shared/local_cluster_inputs.parquet").relative_to(c.ROOT)), "role": "P356_patient_equal_actual_local_area", "shape_or_rows": str(c.ALL_ROWS), "source_run": c.SOURCE_RUN},
        {"input_id": "A_models", "path": str((c.SOURCE_RESULT / "fits").relative_to(c.ROOT)), "role": "five_read_only_baseline_models", "shape_or_rows": "5", "source_run": c.SOURCE_RUN},
        {"input_id": "reference_positions", "path": str(c.REFERENCE_POSITIONS_PATH.relative_to(c.ROOT)), "role": "evaluation_only", "shape_or_rows": str(len(reference_positions)), "source_run": "v16_2_global_tissue_development_v1"},
        {"input_id": "assets", "path": str(c.ASSET_MANIFEST.relative_to(c.ROOT)), "role": "existing_cache_identity_and_patch_mapping", "shape_or_rows": str(len(assets)), "source_run": "v16_2e_expansion_pca_panel_v1"},
    ])
    c.write_tsv(c.MANIFEST / "input_manifest.tsv", input_manifest)
    c.write_tsv(c.MANIFEST / "fixed_display_WSI.tsv", display)
    c.write_tsv(c.MANIFEST / "confirmation_seal.tsv", pd.DataFrame({
        "patient_id": sorted(confirmation), "V16_2G_header_reads": 0,
        "V16_2G_pixel_reads": 0, "seal_status": "fully_sealed",
    }))
    model_manifest = []
    for arm in c.ARMS:
        for seed in c.SEEDS:
            model_manifest.append({
                "arm": arm, "seed": seed,
                "task_status": "reused_read_only_complete" if arm == "A_mean_std" else "planned_new_fit",
                "model_dir": str(c.model_dir(arm, seed).relative_to(c.ROOT)),
            })
    c.write_tsv(c.MANIFEST / "fixed_15_model_tasks.tsv", pd.DataFrame(model_manifest))
    snapshot = c.PROVENANCE / "code_snapshot_v1"
    for source in [*c.code_paths(), c.CONFIG]:
        target = snapshot / source.relative_to(c.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2G.registration.1.0.0",
        "registration_id": c.RUN_ID, "created_at": c.now(),
        "status": "locked_before_new_PCA_or_global_fit", "run_id": c.RUN_ID,
        "configuration": str(c.CONFIG.relative_to(c.ROOT)),
        "configuration_sha256": c.sha256_file(c.CONFIG),
        "source_run": c.SOURCE_RUN, "training_patients": c.P,
        "training_rows": c.TRAINING_ROWS, "reference_rows": c.REFERENCE_ROWS,
        "training_patient_order_hash": c.ordered_hash(training.patient_id.astype(str).drop_duplicates()),
        "local_row_order_hash": c.ordered_hash(rows.local_key.astype(str)),
        "arms": {arm: {"columns_half_open": list(c.ARM_SLICES[arm]), "reused": arm == "A_mean_std"} for arm in c.ARMS},
        "PCA": c.PCA_DIMENSION, "G": c.G, "seeds": list(c.SEEDS),
        "new_PCA_fits": 2, "new_global_main_fits": 10, "reused_A_fits": 5,
        "patient_weighting": "1_over_356_then_actual_local_area",
        "reference_positions": c.REFERENCE_POSITIONS, "patient_support_minimum": c.PATIENT_MINIMUM,
        "new_WSI_reads": 0, "UNI_extractions": 0, "local_K50_fits": 0,
        "manual_review": "not_required_by_user", "GPU_used": False,
        "source_identifiers_reused_without_historical_hash_chain": True,
        "code_sha256": c.code_hashes(), "code_snapshot": str(snapshot.relative_to(c.ROOT)),
        "formal_selected_G": None, "analysis_authorized": False,
    }
    c.write_yaml(c.REGISTRATION, registration)
    summary = {
        "status": "complete", "training_patients": c.P, "training_rows": c.TRAINING_ROWS,
        "reference_patients": 6, "reference_rows": c.REFERENCE_ROWS,
        "confirmation_patients_fully_sealed": 6, "A_models_reused": 5,
        "new_PCA_planned": 2, "new_main_fits_planned": 10,
        "fixed_reference_positions": len(reference_positions), "fixed_display_WSI": len(display),
        "new_WSI_header_reads": 0, "new_WSI_pixel_reads": 0,
    }
    c.write_json(completion, summary)
    return summary


def fit_arm_pca(arm: str) -> dict[str, Any]:
    if arm not in c.NEW_ARMS:
        raise ValueError(arm)
    output = c.shared_dir(arm)
    completion = output / "shared_summary.json"
    if completion.exists():
        return c.load_json(completion)
    from threadpoolctl import threadpool_limits

    rows, matrix, weights = inputs()
    start_col, stop_col = c.ARM_SLICES[arm]
    source_mean = np.load(c.SOURCE_RESULT / "shared/scaler_mean.float64.npy", allow_pickle=False)[start_col:stop_col]
    source_std = np.load(c.SOURCE_RESULT / "shared/scaler_std.float64.npy", allow_pickle=False)[start_col:stop_col]
    training = np.asarray(matrix[:c.TRAINING_ROWS, start_col:stop_col], dtype=np.float64)
    recomputed_mean = np.zeros(stop_col-start_col, dtype=np.float64)
    recomputed_variance = np.zeros(stop_col-start_col, dtype=np.float64)
    for begin in range(0, len(training), 256):
        end = min(begin+256, len(training))
        recomputed_mean += np.einsum("i,ij->j", weights[begin:end], training[begin:end], optimize=False)
    for begin in range(0, len(training), 128):
        end = min(begin+128, len(training)); delta = training[begin:end]-recomputed_mean
        recomputed_variance += np.einsum("i,ij,ij->j", weights[begin:end], delta, delta, optimize=False)
    recomputed_std = np.sqrt(recomputed_variance); recomputed_std[recomputed_std == 0] = 1.0
    mean_difference = float(np.max(np.abs(source_mean-recomputed_mean)))
    std_difference = float(np.max(np.abs(source_std-recomputed_std)))
    if not np.allclose(source_mean, recomputed_mean, rtol=1e-12, atol=1e-12) or not np.allclose(source_std, recomputed_std, rtol=1e-12, atol=1e-12):
        raise RuntimeError(f"{arm} corresponding F scaler columns are not equivalent to block moments")
    weighted = ((training-source_mean)/source_std) * np.sqrt(weights[:,None])
    with threadpool_limits(limits=1):
        started = time.monotonic()
        u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
        svd_seconds = time.monotonic()-started
        del u, weighted
        vt = historical_pipeline._canonicalize_svd_rows(vt, singular)
    threshold = max(training.shape)*np.finfo(np.float64).eps*float(singular[0])
    rank = int(np.count_nonzero(singular > threshold))
    if rank < c.PCA_DIMENSION:
        raise RuntimeError(f"{arm} weighted full-SVD rank {rank} below 32")
    basis = np.ascontiguousarray(vt[:32], dtype=np.float64); del vt
    scores = np.empty((c.ALL_ROWS, 32), dtype=np.float64)
    with threadpool_limits(limits=1):
        for begin in range(0, c.ALL_ROWS, 256):
            end = min(begin+256, c.ALL_ROWS)
            scores[begin:end] = ((np.asarray(matrix[begin:end,start_col:stop_col])-source_mean)/source_std) @ basis.T
    _save_npy(output / "scaler_mean.float64.npy", source_mean)
    _save_npy(output / "scaler_std.float64.npy", source_std)
    _save_npy(output / "singular_values.float64.npy", singular)
    _save_npy(output / "pca_basis_32.float64.npy", basis)
    _save_npy(output / "all_scores_18100x32.float64.npy", scores)
    explained = singular**2; explained /= math.fsum(explained)
    c.write_tsv(output / "explained_variance.tsv", pd.DataFrame({
        "component": np.arange(1,len(singular)+1), "singular_value": singular,
        "explained_variance_ratio": explained, "cumulative_explained_variance_ratio": np.cumsum(explained),
    }))
    summary = {
        "schema_version": "contextmotifsurv.v16.V16_2G.block_PCA.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "arm": arm,
        "columns_half_open": [start_col,stop_col], "feature_dimension": stop_col-start_col,
        "scaler_source": "V16_2F_corresponding_columns",
        "maximum_abs_scaler_mean_recompute_difference": mean_difference,
        "maximum_abs_scaler_std_recompute_difference": std_difference,
        "rank": rank, "rank_threshold": threshold, "weighted_full_SVD": True,
        "PCA_dimension": 32, "whiten": False, "svd_wall_seconds": svd_seconds,
        "explained_variance_32": math.fsum(explained[:32]),
        "basis_orthonormal_max_abs_residual": float(np.max(np.abs(basis@basis.T-np.eye(32)))),
        "hashes": {name: c.sha256_file(output/name) for name in (
            "scaler_mean.float64.npy","scaler_std.float64.npy","singular_values.float64.npy",
            "pca_basis_32.float64.npy","all_scores_18100x32.float64.npy",
        )},
    }
    c.write_json(completion, summary)
    return summary


def support_tables(frame: pd.DataFrame, labels: np.ndarray, weights: np.ndarray) -> tuple[pd.DataFrame,pd.DataFrame]:
    patients = frame.patient_id.astype(str).to_numpy(); unique = frame.patient_id.astype(str).drop_duplicates().tolist()
    support_rows=[]; contribution_rows=[]
    for state in range(c.G):
        state_mask = labels == state; total = math.fsum(weights[state_mask]); amounts=[]; patient_count=0
        for patient in unique:
            selected = state_mask & (patients == patient); amount = math.fsum(weights[selected]); count=int(selected.sum())
            if count: patient_count += 1
            amounts.append(amount)
            contribution_rows.append({"global_state_id":state,"patient_id":patient,"local_clusters":count,
                "patient_balanced_area_weight":amount,"fraction_within_state":amount/total if total else None,
                "fraction_within_patient":amount*c.P})
        local_count=int(state_mask.sum()); maximum=max(amounts)/total if total else 1.0
        failures=[]
        if local_count<10: failures.append("local_clusters_below_10")
        if patient_count<c.PATIENT_MINIMUM: failures.append("patients_below_72")
        if maximum>.35: failures.append("single_patient_contribution_above_0p35")
        support_rows.append({"global_state_id":state,"distinct_local_clusters":local_count,"distinct_patients":patient_count,
            "patient_fraction":patient_count/c.P,"required_distinct_patients":c.PATIENT_MINIMUM,
            "patient_balanced_area_weight":total,"max_single_patient_contribution":maximum,
            "cluster_support_pass":local_count>=10,"patient_support_pass":patient_count>=c.PATIENT_MINIMUM,
            "single_patient_contribution_pass":maximum<=.35,"supported":not failures,"state_support_failure_reasons":"|".join(failures)})
    return pd.DataFrame(support_rows),pd.DataFrame(contribution_rows)


def fit_arm_seed(arm: str, seed: int) -> dict[str, Any]:
    if arm not in c.NEW_ARMS or seed not in c.SEEDS:
        raise ValueError((arm,seed))
    output=c.model_dir(arm,seed); completion=output/"run_summary.json"
    if completion.exists(): return c.load_json(completion)
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    rows,_,weights=inputs()
    scores=np.load(c.shared_dir(arm)/"all_scores_18100x32.float64.npy",mmap_mode="r",allow_pickle=False)
    train=np.ascontiguousarray(scores[:c.TRAINING_ROWS],dtype=np.float64)
    with threadpool_limits(limits=1):
        started=time.monotonic()
        model=KMeans(n_clusters=20,init="k-means++",n_init=20,algorithm="lloyd",max_iter=300,tol=1e-4,
            random_state=seed,copy_x=True).fit(train,sample_weight=weights)
        fit_seconds=time.monotonic()-started
        centers=np.asarray(model.cluster_centers_,dtype=np.float64)
        labels,distances=base.nearest_centers(train,centers)
        all_labels,all_distances=base.nearest_centers(np.asarray(scores),centers)
    if np.count_nonzero(np.bincount(labels,minlength=20)) != 20:
        raise RuntimeError(f"{arm} seed{seed} has an empty state")
    support,contributions=support_tables(rows.iloc[:c.TRAINING_ROWS],labels,weights)
    supported=support.supported.to_numpy(bool); fraction=float(np.mean(supported)); coverage=math.fsum(weights[supported[labels]])
    output.mkdir(parents=True,exist_ok=True)
    _save_npy(output/"global_centers_PCA32.float64.npy",centers)
    _save_npy(output/"training_labels.int32.npy",labels)
    _save_npy(output/"training_distances.float64.npy",distances)
    local=rows[["descriptor_row","patient_id","wsi_id","role","development_order","local_dictionary_version","local_id","local_key","effective_area_um2"]].copy()
    local["global_state_id"]=all_labels; local["distance_to_global_center"]=all_distances
    c.write_parquet(output/"local_to_global.parquet",local)
    c.write_tsv(output/"training_state_support.tsv",support)
    c.write_tsv(output/"training_state_patient_contribution.tsv",contributions)
    summary={"schema_version":"contextmotifsurv.v16.V16_2G.global_fit.1.0.0","run_id":c.RUN_ID,
        "status":"complete","arm":arm,"P":c.P,"PCA":32,"G":20,"seed":seed,
        "n_init":20,"algorithm":"lloyd","max_iter":300,"tol":1e-4,"n_iter_best_initialization":int(model.n_iter_),
        "inertia":float(model.inertia_),"fit_wall_seconds":fit_seconds,"nonempty_states":20,
        "support_qualified_state_fraction":fraction,"supported_patient_balanced_training_area":coverage,
        "support_gate_passed":bool(fraction>=.8 and coverage>=.9),"patient_support_minimum":72,
        "hashes":{"centers":c.sha256_file(output/"global_centers_PCA32.float64.npy"),
            "labels":c.sha256_file(output/"training_labels.int32.npy"),"local_map":c.sha256_file(output/"local_to_global.parquet")}}
    c.write_json(completion,summary); return summary


def arm_scores(arm: str) -> np.ndarray:
    name="all_scores_18100x32.float64.npy"
    return np.load(c.shared_dir(arm)/name,mmap_mode="r",allow_pickle=False)


def model_local(arm: str,seed: int) -> pd.DataFrame:
    return pd.read_parquet(c.model_dir(arm,seed)/"local_to_global.parquet")


def _reference_labels(arm: str,seed: int,reference: pd.DataFrame) -> np.ndarray:
    local=model_local(arm,seed)
    ref=local.loc[local.role.eq("old_reference"),["patient_id","wsi_id","local_dictionary_version","local_id","global_state_id"]]
    joined=reference.merge(ref,on=["patient_id","wsi_id","local_dictionary_version","local_id"],how="left",validate="many_to_one",sort=False)
    if joined.global_state_id.isna().any() or joined.patch_id.astype(str).tolist()!=reference.patch_id.astype(str).tolist():
        raise RuntimeError(f"fixed reference join failed for {arm} seed{seed}")
    return joined.global_state_id.to_numpy(np.int32)


def evaluate_arms() -> dict[str,Any]:
    completion=c.RESULT/"evaluation/evaluation_summary.json"
    if completion.exists(): return c.load_json(completion)
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    rows,_,weights=inputs(); reference=pd.read_csv(c.REFERENCE_POSITIONS_PATH,sep="\t")
    patient_array=reference.patient_id.astype(str).to_numpy(); ref_weights=np.zeros(len(reference),dtype=np.float64)
    for patient in reference.patient_id.astype(str).drop_duplicates():
        selected=patient_array==patient; areas=reference.loc[selected,"effective_valid_tissue_area_um2"].to_numpy(float)
        ref_weights[selected]=(1/6)*areas/math.fsum(areas)
    arm_rows=[];pair_rows=[];patient_pair_rows=[];seed_rows=[];all_state_support=[]
    for arm in c.ARMS:
        assignments={seed:_reference_labels(arm,seed,reference) for seed in c.SEEDS}
        means={seed:[] for seed in c.SEEDS}; aris=[]
        for left_index,left in enumerate(c.SEEDS):
            for right in c.SEEDS[left_index+1:]:
                value=float(adjusted_rand_score(assignments[left],assignments[right])); aris.append(value);means[left].append(value);means[right].append(value)
                pair_rows.append({"arm":arm,"seed_left":left,"seed_right":right,"ordinary_unweighted_ARI":value,"positions":len(reference)})
                for patient in reference.patient_id.astype(str).drop_duplicates():
                    selected=patient_array==patient
                    patient_pair_rows.append({"arm":arm,"seed_left":left,"seed_right":right,"patient_id":patient,"positions":int(selected.sum()),
                        "ordinary_unweighted_ARI":float(adjusted_rand_score(assignments[left][selected],assignments[right][selected]))})
        medoid=min(c.SEEDS,key=lambda seed:(-math.fsum(means[seed])/4,seed))
        summaries=[]
        for seed in c.SEEDS:
            summary=c.load_json(c.model_dir(arm,seed)/"run_summary.json");summaries.append(summary)
            support=pd.read_csv(c.model_dir(arm,seed)/"training_state_support.tsv",sep="\t")
            if "patient_fraction" not in support:
                support["patient_fraction"] = support.distinct_patients / c.P
            if "state_support_failure_reasons" not in support:
                support["state_support_failure_reasons"] = support.apply(
                    lambda row: "|".join([
                        *([] if int(row.distinct_local_clusters) >= 10 else ["local_clusters_below_10"]),
                        *([] if int(row.distinct_patients) >= 72 else ["patients_below_72"]),
                        *([] if float(row.max_single_patient_contribution) <= .35 else ["single_patient_contribution_above_0p35"]),
                    ]), axis=1,
                )
            support.insert(0,"seed",seed);support.insert(0,"arm",arm)
            all_state_support.append(support)
            seed_rows.append({"arm":arm,"seed":seed,"mean_ARI_to_other_four":math.fsum(means[seed])/4,
                "support_state_fraction":summary["support_qualified_state_fraction"],"supported_training_area":summary["supported_patient_balanced_training_area"],
                "support_gate_passed":summary["support_gate_passed"],"states_below_72":int((support.distinct_patients<72).sum())})
        support=pd.read_csv(c.model_dir(arm,medoid)/"training_state_support.tsv",sep="\t");supported=c.boolean_series(support.supported).to_numpy()
        c_ref=math.fsum(ref_weights[supported[assignments[medoid]]])
        if arm=="A_mean_std":
            source=c.load_json(c.SOURCE_RESULT/"evaluation/evaluation_summary.json")
            silhouette=float(source["silhouette"])
        else:
            labels=np.load(c.model_dir(arm,medoid)/"training_labels.int32.npy",allow_pickle=False)
            with threadpool_limits(limits=1): silhouette=weighted_silhouette_exact(arm_scores(arm)[:c.TRAINING_ROWS],labels,weights)
        a_seed=math.fsum(aris)/10;minimum=min(aris);all_support=all(bool(item["support_gate_passed"]) for item in summaries)
        reasons=[]
        if not all_support: reasons.append("not_all_five_runs_pass_support")
        if a_seed<.8: reasons.append("mean_pairwise_ARI_below_0p8")
        if minimum<.6: reasons.append("minimum_pairwise_ARI_below_0p6")
        score=.5*a_seed+.3*(silhouette+1)/2+.2*c_ref
        arm_rows.append({"arm":arm,"status":"evaluated","P":356,"PCA":32,"G":20,"seeds":"11,23,37,53,71",
            "medoid_seed":medoid,"A_seed_mean_pairwise_ARI":a_seed,"minimum_pairwise_ARI":minimum,"silhouette":silhouette,
            "C_ref":c_ref,"Score_pre":score,"all_five_runs_support_gate":all_support,"eligible":not reasons,
            "failure_reasons":"|".join(reasons),"mean_support_state_fraction":np.mean([x["support_qualified_state_fraction"] for x in summaries]),
            "min_support_state_fraction":min(x["support_qualified_state_fraction"] for x in summaries),
            "max_support_state_fraction":max(x["support_qualified_state_fraction"] for x in summaries),
            "mean_supported_training_area":np.mean([x["supported_patient_balanced_training_area"] for x in summaries]),
            "min_supported_training_area":min(x["supported_patient_balanced_training_area"] for x in summaries),
            "max_supported_training_area":max(x["supported_patient_balanced_training_area"] for x in summaries),
            "role_note":"dispersion_diagnostic_not_automatic_Core_replacement" if arm=="C_std_only" else "development_comparison"})
    arms=pd.DataFrame(arm_rows); pairs=pd.DataFrame(pair_rows);patient_pairs=pd.DataFrame(patient_pair_rows);seeds=pd.DataFrame(seed_rows)
    c.write_tsv(c.RESULT/"evaluation/arm_evaluation.tsv",arms)
    c.write_tsv(c.RESULT/"evaluation/seed_evaluation.tsv",seeds)
    c.write_tsv(c.RESULT/"evaluation/all_model_state_support.tsv",pd.concat(all_state_support,ignore_index=True))
    c.write_tsv(c.RESULT/"evaluation/reference_pairwise_ARI.tsv",pairs)
    c.write_tsv(c.RESULT/"evaluation/reference_pairwise_ARI_by_patient.tsv",patient_pairs)
    a=arms.set_index("arm").loc["A_mean_std"]
    metric_deltas=[]
    for arm in c.NEW_ARMS:
        value=arms.set_index("arm").loc[arm]
        for metric in ("A_seed_mean_pairwise_ARI","minimum_pairwise_ARI","silhouette","C_ref","Score_pre","mean_support_state_fraction","mean_supported_training_area"):
            metric_deltas.append({"arm":arm,"metric":metric,"A_value":float(a[metric]),"arm_value":float(value[metric]),"arm_minus_A":float(value[metric]-a[metric])})
    c.write_tsv(c.RESULT/"evaluation/paired_arm_metric_differences.tsv",pd.DataFrame(metric_deltas))
    pair_delta=pairs.merge(pairs.loc[pairs.arm.eq("A_mean_std"),["seed_left","seed_right","ordinary_unweighted_ARI"]].rename(columns={"ordinary_unweighted_ARI":"A_ARI"}),on=["seed_left","seed_right"])
    pair_delta=pair_delta.loc[pair_delta.arm.isin(c.NEW_ARMS)].copy();pair_delta["arm_minus_A_ARI"]=pair_delta.ordinary_unweighted_ARI-pair_delta.A_ARI
    c.write_tsv(c.RESULT/"evaluation/paired_reference_ARI_differences.tsv",pair_delta)
    result={"schema_version":"contextmotifsurv.v16.V16_2G.evaluation.1.0.0","run_id":c.RUN_ID,"status":"complete",
        "arms":{row.arm:{key:c.json_ready(getattr(row,key)) for key in ("medoid_seed","A_seed_mean_pairwise_ARI","minimum_pairwise_ARI","silhouette","C_ref","Score_pre","all_five_runs_support_gate","eligible","failure_reasons","mean_support_state_fraction","mean_supported_training_area")} for row in arms.itertuples(index=False)},
        "reference_seed_pairs":len(pairs),"reference_patient_seed_pairs":len(patient_pairs),"formal_selected_G":None,"analysis_authorized":False}
    c.write_json(completion,result);return result


def overlap_alignment(
    labels_left: np.ndarray, labels_right: np.ndarray, weights: np.ndarray,
    patients: np.ndarray,
) -> tuple[np.ndarray,np.ndarray,pd.DataFrame,float,bool]:
    """One-to-one maximum patient-balanced area overlap, with explicit ambiguity evidence."""
    from scipy.optimize import linear_sum_assignment
    left=np.asarray(labels_left,dtype=np.int32);right=np.asarray(labels_right,dtype=np.int32);w=np.asarray(weights,dtype=np.float64)
    area=np.zeros((20,20),dtype=np.float64);counts=np.zeros((20,20),dtype=np.int64)
    np.add.at(area,(left,right),w);np.add.at(counts,(left,right),1)
    row_index,column_index=linear_sum_assignment(area,maximize=True)
    optimum=math.fsum(area[row_index,column_index]); rows=[]; globally_ambiguous=False
    left_area=area.sum(axis=1);right_area=area.sum(axis=0)
    for left_state,right_state in zip(row_index,column_index,strict=True):
        alternative=area.copy();alternative[left_state,right_state]=-1.0
        alt_row,alt_col=linear_sum_assignment(alternative,maximize=True)
        alternative_total=math.fsum(area[alt_row,alt_col])
        edge_ambiguous=math.isclose(alternative_total,optimum,rel_tol=0,abs_tol=1e-15)
        globally_ambiguous=globally_ambiguous or edge_ambiguous
        intersection=float(area[left_state,right_state]);union=float(left_area[left_state]+right_area[right_state]-intersection)
        left_distribution=np.divide(area[left_state],left_area[left_state],out=np.zeros(20),where=left_area[left_state]>0)
        right_distribution=np.divide(area[:,right_state],right_area[right_state],out=np.zeros(20),where=right_area[right_state]>0)
        row_entropy=-math.fsum(float(value)*math.log2(float(value)) for value in left_distribution if value>0)
        column_entropy=-math.fsum(float(value)*math.log2(float(value)) for value in right_distribution if value>0)
        left_patients=set(patients[left==left_state]);right_patients=set(patients[right==right_state]);intersection_patients=left_patients&right_patients;union_patients=left_patients|right_patients
        has_correspondence=intersection>0
        rows.append({"left_state":int(left_state),"matched_right_state":int(right_state) if has_correspondence else pd.NA,
            "has_nonzero_correspondence":has_correspondence,"patient_balanced_area_intersection":intersection,
            "left_area":float(left_area[left_state]),"right_area":float(right_area[right_state]),
            "area_Jaccard":intersection/union if union>0 and has_correspondence else None,
            "left_area_retained_fraction":intersection/left_area[left_state] if left_area[left_state]>0 and has_correspondence else None,
            "right_area_retained_fraction":intersection/right_area[right_state] if right_area[right_state]>0 and has_correspondence else None,
            "left_patient_count":len(left_patients),"right_patient_count":len(right_patients),
            "patient_set_intersection_count":len(intersection_patients),"patient_set_union_count":len(union_patients),
            "patient_set_Jaccard":len(intersection_patients)/len(union_patients) if union_patients and has_correspondence else None,
            "left_patient_ids":";".join(sorted(left_patients)),"right_patient_ids":";".join(sorted(right_patients)),
            "intersection_patient_ids":";".join(sorted(intersection_patients)),
            "row_conditional_entropy_bits":row_entropy,"column_conditional_entropy_bits":column_entropy,
            "row_nonzero_destination_count":int(np.count_nonzero(area[left_state]>0)),
            "column_nonzero_source_count":int(np.count_nonzero(area[:,right_state]>0)),
            "row_largest_overlap_fraction":float(np.max(left_distribution)),
            "column_largest_overlap_fraction":float(np.max(right_distribution)),
            "matched_edge_tied_in_global_optimum":edge_ambiguous,"alternative_optimum_excluding_edge":alternative_total})
    return area,counts,pd.DataFrame(rows),optimum,globally_ambiguous


def state_recurrence_diagnostics() -> dict[str,Any]:
    completion=c.RESULT/"recurrence/recurrence_summary.json"
    if completion.exists(): return c.load_json(completion)
    rows,_,weights=inputs();patients=rows.iloc[:c.TRAINING_ROWS].patient_id.astype(str).to_numpy()
    pair_summaries=[];matched_tables=[];matrix_rows=[];medoid_tables=[]
    evaluation=pd.read_csv(c.RESULT/"evaluation/arm_evaluation.tsv",sep="\t").set_index("arm")
    labels={arm:{seed:model_local(arm,seed).global_state_id.to_numpy(np.int32)[:c.TRAINING_ROWS] for seed in c.SEEDS} for arm in c.ARMS}
    matrix_root=c.RESULT/"recurrence/matrices";matrix_root.mkdir(parents=True,exist_ok=True)
    for arm in c.ARMS:
        for left_index,left_seed in enumerate(c.SEEDS):
            for right_seed in c.SEEDS[left_index+1:]:
                area,counts,matched,optimum,ambiguous=overlap_alignment(labels[arm][left_seed],labels[arm][right_seed],weights,patients)
                file=matrix_root/f"{arm}_seed{left_seed:03d}_seed{right_seed:03d}.npz"
                np.savez_compressed(file,patient_balanced_area_overlap=area,local_count_overlap=counts)
                matched.insert(0,"seed_right",right_seed);matched.insert(0,"seed_left",left_seed);matched.insert(0,"arm",arm)
                matched_tables.append(matched)
                for left_state in range(20):
                    for right_state in range(20):
                        matrix_rows.append({"arm":arm,"seed_left":left_seed,"seed_right":right_seed,"left_state":left_state,"right_state":right_state,
                            "patient_balanced_area_overlap":area[left_state,right_state],"local_count_overlap":counts[left_state,right_state]})
                pair_summaries.append({"arm":arm,"seed_left":left_seed,"seed_right":right_seed,"optimal_total_overlap":optimum,
                    "global_optimum_ambiguous":ambiguous,"nonzero_cells":int(np.count_nonzero(area)),
                    "mean_matched_area_Jaccard":float(matched.area_Jaccard.mean()),"minimum_matched_area_Jaccard":float(matched.area_Jaccard.min()),
                    "mean_row_largest_overlap_fraction":float(matched.row_largest_overlap_fraction.mean()),
                    "mean_column_largest_overlap_fraction":float(matched.column_largest_overlap_fraction.mean()),
                    "matrix_path":str(file.relative_to(c.ROOT))})
        medoid=int(evaluation.loc[arm,"medoid_seed"])
        medoid_support=pd.read_csv(c.model_dir(arm,medoid)/"training_state_support.tsv",sep="\t").set_index("global_state_id")
        per_state={state:[] for state in range(20)}
        for other in c.SEEDS:
            if other==medoid: continue
            area,counts,matched,optimum,ambiguous=overlap_alignment(labels[arm][medoid],labels[arm][other],weights,patients)
            matched.insert(0,"other_seed",other);matched.insert(0,"medoid_seed",medoid);matched.insert(0,"arm",arm)
            for row in matched.itertuples(index=False): per_state[int(row.left_state)].append(row)
        for state,values in per_state.items():
            jaccards=[float(row.area_Jaccard) for row in values if pd.notna(row.area_Jaccard)]
            matched_coverage=[int(row.right_patient_count) for row in values if bool(row.has_nonzero_correspondence)]
            retained=[float(row.left_area_retained_fraction) for row in values if pd.notna(row.left_area_retained_fraction)]
            medoid_tables.append({"arm":arm,"medoid_seed":medoid,"medoid_state":state,
                "medoid_distinct_patients":int(medoid_support.loc[state,"distinct_patients"]),
                "medoid_patient_fraction":float(medoid_support.loc[state,"distinct_patients"])/c.P,
                "medoid_below_72_patients":bool(int(medoid_support.loc[state,"distinct_patients"])<72),
                "nonzero_correspondences":len(jaccards),"no_correspondence_count":4-len(jaccards),
                "area_Jaccard_min":min(jaccards) if jaccards else None,"area_Jaccard_mean":math.fsum(jaccards)/len(jaccards) if jaccards else None,
                "matched_state_patient_coverage_min":min(matched_coverage) if matched_coverage else None,
                "matched_state_patient_coverage_max":max(matched_coverage) if matched_coverage else None,
                "medoid_area_retained_min":min(retained) if retained else None,
                "medoid_area_retained_mean":math.fsum(retained)/len(retained) if retained else None,
                "any_matching_ambiguity":any(bool(row.matched_edge_tied_in_global_optimum) for row in values),
                "interpretation_guard":"coverage_below_72_is_not_automatically_single_patient_or_invalid"})
    pairs=pd.DataFrame(pair_summaries);matched=pd.concat(matched_tables,ignore_index=True);matrix=pd.DataFrame(matrix_rows);medoids=pd.DataFrame(medoid_tables)
    c.write_tsv(c.RESULT/"recurrence/pair_summary.tsv",pairs)
    c.write_parquet(c.RESULT/"recurrence/all_overlap_matrices_long.parquet",matrix)
    c.write_parquet(c.RESULT/"recurrence/matched_state_metrics_and_patient_sets.parquet",matched)
    c.write_tsv(c.RESULT/"recurrence/medoid_state_recurrence.tsv",medoids)
    summary={"schema_version":"contextmotifsurv.v16.V16_2G.recurrence.1.0.0","run_id":c.RUN_ID,"status":"complete",
        "arms":3,"seed_pairs":len(pairs),"matrix_cells":len(matrix),"matched_state_rows":len(matched),
        "all_states_retained":True,"states_filtered_for_coverage":0,
        "medoid_low_coverage_states":{arm:int(((medoids.arm==arm)&medoids.medoid_below_72_patients).sum()) for arm in c.ARMS},
        "arm_mean_matched_Jaccard":pairs.groupby("arm").mean_matched_area_Jaccard.mean().to_dict(),
        "arm_minimum_matched_Jaccard":pairs.groupby("arm").minimum_matched_area_Jaccard.min().to_dict(),
        "globally_ambiguous_pair_count":int(pairs.global_optimum_ambiguous.sum()),
        "no_new_recurrence_threshold":True}
    c.write_json(completion,summary);return summary


def all_wsi_composition_and_spatial() -> dict[str,Any]:
    completion=c.RESULT/"composition/composition_summary.json"
    if completion.exists(): return c.load_json(completion)
    assets=pd.read_parquet(c.ASSET_MANIFEST); rows,_,_=inputs();evaluation=pd.read_csv(c.RESULT/"evaluation/arm_evaluation.tsv",sep="\t").set_index("arm")
    manifest=[];composition_rows=[]
    for arm in c.ARMS:
        for seed in c.SEEDS:
            path=c.model_dir(arm,seed)/"local_to_global.parquet"
            local=pd.read_parquet(path)
            if len(local)!=c.ALL_ROWS or local.wsi_id.nunique()!=362: raise RuntimeError(f"incomplete local map {arm} seed{seed}")
            manifest.append({"arm":arm,"seed":seed,"source":"reused_V16_2F_read_only" if arm=="A_mean_std" else "new_V16_2G",
                "local_map_path":str(path.relative_to(c.ROOT)),"WSI":local.wsi_id.nunique(),"local_rows":len(local)})
            grouped=local.groupby(["patient_id","wsi_id","role","global_state_id"],as_index=False).agg(
                local_clusters=("local_id","size"),actual_local_area_um2=("effective_area_um2","sum"))
            totals=grouped.groupby("wsi_id").actual_local_area_um2.sum().to_dict()
            keys=pd.MultiIndex.from_product([local.wsi_id.drop_duplicates().astype(str),range(20)],names=["wsi_id","global_state_id"]).to_frame(index=False)
            identity=local[["patient_id","wsi_id","role"]].drop_duplicates("wsi_id")
            grouped=keys.merge(identity,on="wsi_id",how="left",validate="many_to_one").merge(grouped,on=["patient_id","wsi_id","role","global_state_id"],how="left",validate="one_to_one")
            grouped[["local_clusters","actual_local_area_um2"]]=grouped[["local_clusters","actual_local_area_um2"]].fillna(0)
            grouped["actual_local_area_fraction"]=grouped.apply(lambda row:row.actual_local_area_um2/totals[str(row.wsi_id)],axis=1)
            grouped.insert(0,"seed",seed);grouped.insert(0,"arm",arm);composition_rows.append(grouped)
    c.write_tsv(c.MANIFEST/"local_mapping_manifest_15_models.tsv",pd.DataFrame(manifest))
    composition=pd.concat(composition_rows,ignore_index=True)
    c.write_parquet(c.RESULT/"composition/all_WSI_local_area_composition.parquet",composition)
    display=pd.read_csv(c.DISPLAY_WSI_PATH,sep="\t")
    cross_align=[];medoids={arm:int(evaluation.loc[arm,"medoid_seed"]) for arm in c.ARMS};_,_,weights=inputs();patients=rows.iloc[:c.TRAINING_ROWS].patient_id.astype(str).to_numpy()
    a_labels=model_local("A_mean_std",medoids["A_mean_std"]).global_state_id.to_numpy(np.int32)[:c.TRAINING_ROWS]
    color_maps={"A_mean_std":{state:state for state in range(20)}}
    for arm in c.NEW_ARMS:
        arm_labels=model_local(arm,medoids[arm]).global_state_id.to_numpy(np.int32)[:c.TRAINING_ROWS]
        area,counts,matched,optimum,ambiguous=overlap_alignment(arm_labels,a_labels,weights,patients)
        mapping={int(row.left_state):int(row.matched_right_state) for row in matched.itertuples() if bool(row.has_nonzero_correspondence)}
        color_maps[arm]=mapping
        matched.insert(0,"arm_to_A",arm);cross_align.append(matched)
    c.write_tsv(c.RESULT/"composition/medoid_cross_arm_alignment_to_A.tsv",pd.concat(cross_align,ignore_index=True))
    spatial=[]
    for item in display.itertuples(index=False):
        asset=assets.loc[assets.wsi_id.astype(str).eq(str(item.wsi_id))].iloc[0]
        patch=pd.read_parquet(Path(asset.patch_local_mapping_path))
        state_by_arm={}
        for arm in c.ARMS:
            local=model_local(arm,medoids[arm]);local=local.loc[local.wsi_id.astype(str).eq(str(item.wsi_id))].set_index("local_id")
            state_by_arm[arm]=local.global_state_id.reindex(patch.local_id.astype(int)).to_numpy(np.int32)
        path=c.FIGURE/"fixed6_spatial_comparison"/f"{item.wsi_id}.png"
        _render_spatial_comparison(patch,state_by_arm,color_maps,path,str(item.wsi_id),medoids)
        spatial.append({"wsi_id":str(item.wsi_id),"role":str(item.role),"cached_patch_rows":len(patch),"figure_path":str(path.relative_to(c.ROOT)),"new_HE_pixel_reads":0})
    c.write_tsv(c.MANIFEST/"fixed6_spatial_comparison_manifest.tsv",pd.DataFrame(spatial))
    source_total=float(assets.actual_valid_area_um2.sum()); model_totals=composition.groupby(["arm","seed"]).actual_local_area_um2.sum()
    residual=float(np.max(np.abs(model_totals.to_numpy()-source_total)))
    summary={"schema_version":"contextmotifsurv.v16.V16_2G.composition.1.0.0","run_id":c.RUN_ID,"status":"complete",
        "models":len(manifest),"WSI_per_model":362,"local_rows_per_model":18100,"composition_rows":len(composition),
        "fixed_spatial_WSI":len(spatial),"spatial_comparison_figures":len(spatial),"new_HE_pixel_reads":0,
        "repeated_full_patch_tables_per_seed":False,"maximum_abs_area_conservation_residual_um2":residual}
    c.write_json(completion,summary);return summary


def _palette() -> np.ndarray:
    values=[]
    for state in range(20):
        r,g,b=colorsys.hsv_to_rgb((state*.61803398875)%1,.72,.9);values.append((int(r*255),int(g*255),int(b*255)))
    return np.asarray(values,dtype=np.uint8)


def _render_spatial_comparison(patch:pd.DataFrame,state_by_arm:dict[str,np.ndarray],color_maps:dict[str,dict[int,int]],output:Path,wsi_id:str,medoids:dict[str,int]) -> None:
    from PIL import Image,ImageDraw
    rows=patch.global_grid_row.to_numpy(np.int64);columns=patch.global_grid_column.to_numpy(np.int64)
    row_span=max(1,int(rows.max()-rows.min()+1));col_span=max(1,int(columns.max()-columns.min()+1));longest=max(row_span,col_span)
    scale=min(1,540/longest);height=max(80,int(math.ceil(row_span*scale)));width=max(80,int(math.ceil(col_span*scale)))
    yy=np.floor((rows-rows.min())*(height-1)/max(1,row_span-1)).astype(int);xx=np.floor((columns-columns.min())*(width-1)/max(1,col_span-1)).astype(int)
    order=np.argsort(patch.effective_valid_tissue_area_um2.to_numpy(float),kind="stable");palette=_palette()
    canvas=Image.new("RGB",(3*width+40,height+75),"white");draw=ImageDraw.Draw(canvas)
    draw.text((8,6),f"{wsi_id} | cached-grid numeric states; B/C colors aligned one-to-one to A by training-area overlap",fill="black")
    for index,arm in enumerate(c.ARMS):
        raster=np.full((height,width,3),244,dtype=np.uint8);raw=state_by_arm[arm]
        mapped=np.asarray([color_maps[arm].get(int(state),-1) for state in raw],dtype=int)
        colors=np.asarray([(205,205,205) if state<0 else tuple(palette[state]) for state in mapped],dtype=np.uint8)
        raster[yy[order],xx[order]]=colors[order]
        canvas.paste(Image.fromarray(raster,mode="RGB"),(index*width+index*20,32))
        draw.text((index*width+index*20+5,height+40),f"{arm} medoid seed {medoids[arm]} (raw IDs retained in data)",fill="black")
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_name(output.name+f".tmp.{os.getpid()}")
    canvas.save(temporary,format="PNG");os.replace(temporary,output)


def _variance_components(matrix:np.ndarray,frame:pd.DataFrame,weights:np.ndarray)->tuple[np.ndarray,np.ndarray,np.ndarray]:
    mean=np.sum(matrix*weights[:,None],axis=0);total=np.sum(weights[:,None]*(matrix-mean)**2,axis=0);between=np.zeros(matrix.shape[1]);within=np.zeros(matrix.shape[1]);patients=frame.patient_id.astype(str).to_numpy()
    for patient in frame.patient_id.astype(str).drop_duplicates():
        selected=patients==patient;q=math.fsum(weights[selected]);patient_mean=np.sum(matrix[selected]*weights[selected,None],axis=0)/q
        between+=q*(patient_mean-mean)**2;within+=np.sum(weights[selected,None]*(matrix[selected]-patient_mean)**2,axis=0)
    return total,between,within


def variance_and_figures() -> dict[str,Any]:
    completion=c.RESULT/"diagnostics/diagnostics_summary.json"
    if completion.exists(): return c.load_json(completion)
    rows,_,weights=inputs();frame=rows.iloc[:c.TRAINING_ROWS];variance_rows=[]
    f_blocks=pd.read_csv(c.SOURCE_RESULT/"diagnostics/variance_by_block.tsv",sep="\t");f_pca=pd.read_csv(c.SOURCE_RESULT/"diagnostics/pca32_variance_decomposition.tsv",sep="\t")
    block_name={"A_mean_std":"all","B_mean_only":"mean","C_std_only":"population_std"}
    for arm in c.ARMS:
        for representation in ("raw","scaled"):
            item=f_blocks.loc[(f_blocks.representation==representation)&(f_blocks.block==block_name[arm])].iloc[0]
            variance_rows.append({"arm":arm,"space":representation+"_input_block","T":item["T"],"B":item["B"],"W":item["W"],"B_over_T":item["B_over_T"],"T_minus_B_plus_W":item["T_minus_B_plus_W"],
                "variance_denominator_note":"arm_specific_feature_block_not_cross_arm_quality_score"})
        if arm=="A_mean_std":
            T=float(f_pca["T"].sum());B=float(f_pca["B"].sum());W=float(f_pca["W"].sum())
            explained=float(c.load_json(c.SOURCE_RESULT/"shared/shared_summary.json")["explained_variance_32"])
        else:
            scores=np.asarray(arm_scores(arm)[:c.TRAINING_ROWS]);total,between,within=_variance_components(scores,frame,weights)
            T=math.fsum(total);B=math.fsum(between);W=math.fsum(within)
            explained=float(c.load_json(c.shared_dir(arm)/"shared_summary.json")["explained_variance_32"])
        variance_rows.append({"arm":arm,"space":"PCA32","T":T,"B":B,"W":W,"B_over_T":B/T,"T_minus_B_plus_W":T-B-W,
            "variance_denominator_note":"arm_specific_PCA_total_not_cross_arm_quality_score"})
        variance_rows.append({"arm":arm,"space":"PCA32_explained_variance","T":explained,"B":np.nan,"W":np.nan,"B_over_T":np.nan,"T_minus_B_plus_W":np.nan,
            "variance_denominator_note":"fraction_within_arm_specific_scaled_feature_variance"})
    variance=pd.DataFrame(variance_rows);c.write_tsv(c.RESULT/"diagnostics/arm_between_within_variance.tsv",variance)
    _make_figures(variance)
    residual=float(variance.loc[variance.space.ne("PCA32_explained_variance"),"T_minus_B_plus_W"].abs().max())
    result={"schema_version":"contextmotifsurv.v16.V16_2G.diagnostics.1.0.0","run_id":c.RUN_ID,"status":"complete",
        "maximum_abs_T_minus_B_plus_W":residual,"arm_specific_explained_variance_denominators":True,
        "diagnostic_figures":len(list((c.FIGURE/"diagnostics").glob("*.png"))),"pathology_accuracy_claimed":False}
    c.write_json(completion,result);return result


def _make_figures(variance:pd.DataFrame)->None:
    from PIL import Image,ImageDraw
    output=c.FIGURE/"diagnostics";output.mkdir(parents=True,exist_ok=True)
    evaluation=pd.read_csv(c.RESULT/"evaluation/arm_evaluation.tsv",sep="\t");seeds=pd.read_csv(c.RESULT/"evaluation/seed_evaluation.tsv",sep="\t");medoids=pd.read_csv(c.RESULT/"recurrence/medoid_state_recurrence.tsv",sep="\t")
    def bar(values:list[float],labels:list[str],title:str,path:Path,ymax:float=1.0,threshold:float|None=None)->None:
        image=Image.new("RGB",(900,560),"white");draw=ImageDraw.Draw(image);left,right,top,bottom=90,850,60,480
        draw.text((24,20),title,fill="black");draw.rectangle((left,top,right,bottom),outline="black",width=2);width=(right-left)//len(values)
        for index,(value,label) in enumerate(zip(values,labels,strict=True)):
            x0=left+index*width+30;x1=left+(index+1)*width-30;y=bottom-min(value/ymax,1)*(bottom-top)
            draw.rectangle((x0,y,x1,bottom),fill=tuple(_palette()[index%20]));draw.text((x0,bottom+12),label,fill="black");draw.text((x0,y-18),f"{value:.3f}",fill="black")
        if threshold is not None:
            y=bottom-threshold/ymax*(bottom-top)
            for x in range(left,right,14):draw.line((x,y,min(x+7,right),y),fill=(160,20,20),width=2)
        image.save(path,format="PNG")
    for metric,threshold in (("A_seed_mean_pairwise_ARI",.8),("Score_pre",None),("mean_support_state_fraction",.8),("mean_supported_training_area",.9)):
        bar(evaluation[metric].astype(float).tolist(),evaluation.arm.tolist(),f"Three-arm {metric}",output/f"arm_{metric}.png",threshold=threshold)
    pca=variance.loc[variance.space.eq("PCA32")]
    bar(pca.B_over_T.astype(float).tolist(),pca.arm.tolist(),"PCA32 between-patient variance share B/T",output/"arm_PCA32_between_patient_share.png")
    low=medoids.loc[medoids.medoid_below_72_patients]
    values=low.groupby("arm").area_Jaccard_mean.mean().reindex(c.ARMS).fillna(0).tolist()
    bar(values,list(c.ARMS),"Mean recurrence Jaccard among medoid states below 72 patients",output/"low_coverage_state_recurrence.png")


def resource_summary() -> dict[str,Any]:
    records=[c.load_json(path) for path in sorted(c.LOG.glob("resource_*_attempt*.json"))]
    peaks=[];rss=[];cpu_seconds=0.0;phase_wall=0.0
    for record in records:
        evidence=record.get("resource",{});phase_wall+=float(evidence.get("phase_wall_seconds",0));cpu_seconds+=float(evidence.get("observed_process_tree_cpu_seconds_lower_bound",0))
        if evidence.get("peak_process_tree_rss_bytes") is not None:rss.append(float(evidence["peak_process_tree_rss_bytes"]))
        for item in evidence.get("per_pid_evidence",[]):
            if item.get("cpu_percent_peak") is not None:peaks.append(float(item["cpu_percent_peak"]))
    return {"schema_version":"contextmotifsurv.v16.V16_2G.resources.1.0.0","run_id":c.RUN_ID,
        "status":"complete" if all(item.get("status")=="complete" for item in records) else "complete_with_preserved_failures",
        "attempt_records":len(records),"complete_attempts":sum(item.get("status")=="complete" for item in records),
        "failed_attempts":sum(item.get("status")=="failed" for item in records),"phase_wall_seconds_sum":phase_wall,
        "observed_process_tree_CPU_seconds_lower_bound":cpu_seconds,"GPU_used":False,"GPU_count":0,
        "maximum_parallel_compute_workers":1,"library_threads":1,"affinity_CPUs_per_PID":1,
        "maximum_recorded_PID_CPU_percent":max(peaks,default=None),"peak_process_tree_rss_bytes":max(rss,default=None),
        "CPU200_violations":sum(len(item.get("resource",{}).get("cpu200_violations",[])) for item in records),
        "monitor_errors":sum(len(item.get("resource",{}).get("monitor_errors",[])) for item in records),
        "new_PCA_fits":2,"new_global_main_fits":10,"reused_A_global_fits":5,
        "new_WSI_reads":0,"new_UNI_extractions":0,"new_local_K50_fits":0}


def finalize(independent_status:str="pending") -> dict[str,Any]:
    evaluation=c.load_json(c.RESULT/"evaluation/evaluation_summary.json");recurrence=c.load_json(c.RESULT/"recurrence/recurrence_summary.json")
    composition=c.load_json(c.RESULT/"composition/composition_summary.json");diagnostics=c.load_json(c.RESULT/"diagnostics/diagnostics_summary.json")
    resources=resource_summary();c.write_json(c.RESULT/"resource_summary.json",resources)
    result={"schema_version":"contextmotifsurv.v16.V16_2G.run_summary.1.0.0","run_id":c.RUN_ID,
        "status":"complete" if independent_status=="passed" else "automatic_products_complete_verification_pending",
        "G0_input_complete":(c.RESULT/"G0_input_summary.json").exists(),"new_PCA_fits_complete":2,
        "new_global_main_fits_complete":10,"A_models_reused":5,"three_arm_evaluation_complete":evaluation["status"]=="complete",
        "state_recurrence_complete":recurrence["status"]=="complete","all_WSI_local_composition_complete":composition["status"]=="complete",
        "variance_and_figures_complete":diagnostics["status"]=="complete","independent_verification_status":independent_status,
        "arms":evaluation["arms"],"scientific_candidate_by_arm":{arm:bool(evaluation["arms"][arm]["eligible"]) for arm in c.ARMS},
        "formal_selected_G":None,"analysis_authorized":False,"freeze_a_reached":False,"freeze_b_reached":False,
        "V16_3_authorized":False,"confirmation_access_authorized":False,"manual_review_status":"not_required_by_user",
        "std_only_role":"dispersion_diagnostic_not_automatic_Core_replacement","additional_parameter_search":False,
        "WSI_local_mappings_per_model":362,"model_tasks":15,"full_patch_tables_repeated_per_seed":False,
        "fixed_spatial_comparison_WSI":6,"new_WSI_header_reads":0,"new_WSI_pixel_reads":0,"UNI_extractions":0,"local_K50_fits":0,
        "GPU_used":False,"resource_status":resources["status"],"unresolved_engineering_blockers":[]}
    c.write_json(c.RESULT/"run_summary.json",result);_write_reports(result);return result


def _write_reports(summary:dict[str,Any])->None:
    evaluation=pd.read_csv(c.RESULT/"evaluation/arm_evaluation.tsv",sep="\t").set_index("arm")
    deltas=pd.read_csv(c.RESULT/"evaluation/paired_arm_metric_differences.tsv",sep="\t")
    seeds=pd.read_csv(c.RESULT/"evaluation/seed_evaluation.tsv",sep="\t")
    recurrence=pd.read_csv(c.RESULT/"recurrence/pair_summary.tsv",sep="\t")
    medoids=pd.read_csv(c.RESULT/"recurrence/medoid_state_recurrence.tsv",sep="\t")
    variance=pd.read_csv(c.RESULT/"diagnostics/arm_between_within_variance.tsv",sep="\t")
    resources=c.load_json(c.RESULT/"resource_summary.json")
    metric_names=("A_seed_mean_pairwise_ARI","minimum_pairwise_ARI","silhouette","C_ref","Score_pre","mean_support_state_fraction","mean_supported_training_area")
    lines=[]
    for metric in metric_names:
        values=[float(evaluation.loc[arm,metric]) for arm in c.ARMS]
        lines.append(f"| {metric} | {values[0]:.6f} | {values[1]:.6f} | {values[1]-values[0]:+.6f} | {values[2]:.6f} | {values[2]-values[0]:+.6f} |")
    arm_findings=[]
    for arm in c.NEW_ARMS:
        current=deltas.loc[deltas.arm.eq(arm)];improved=int((current.arm_minus_A>0).sum());degraded=int((current.arm_minus_A<0).sum())
        arm_findings.append(f"`{arm}`在7项并列报告指标中{improved}项上升、{degraded}项下降，原资格结果为`{bool(evaluation.loc[arm,'eligible'])}`")
    recurrence_lines=[]
    for arm in c.ARMS:
        pair=recurrence.loc[recurrence.arm.eq(arm)];low=medoids.loc[(medoids.arm.eq(arm))&medoids.medoid_below_72_patients]
        low_mean=float(low.area_Jaccard_mean.mean()) if len(low) else float("nan")
        recurrence_lines.append(f"- `{arm}`：10对seed匹配状态平均Jaccard均值 `{pair.mean_matched_area_Jaccard.mean():.6f}`，全对最小匹配Jaccard `{pair.minimum_matched_area_Jaccard.min():.6f}`；medoid低于72患者状态 `{len(low)}` 个，其跨4 seed平均Jaccard均值 `{low_mean:.6f}`。")
    support_lines=[]
    for arm in c.ARMS:
        group=seeds.loc[seeds.arm.eq(arm)].sort_values("seed")
        support_lines.append(f"- `{arm}`：各seed低于72患者状态 `{'/'.join(map(str,group.states_below_72.astype(int)))}`；支持状态比例 `{'/'.join(f'{x:.2f}' for x in group.support_state_fraction)}`；支持面积 `{'/'.join(f'{x:.3f}' for x in group.supported_training_area)}`。")
    variance_lines=[]
    for arm in c.ARMS:
        value=variance.loc[(variance.arm.eq(arm))&variance.space.eq("PCA32")].iloc[0]
        explained=variance.loc[(variance.arm.eq(arm))&variance.space.eq("PCA32_explained_variance")].iloc[0]["T"]
        variance_lines.append(f"- `{arm}`：PCA32解释本支缩放方差 `{explained:.6f}`，PCA32患者间B/T `{value.B_over_T:.6f}`。")
    comparison=f"""# V16-2G 三支描述块比较报告

## 结论

固定`P356/PCA32/G20/five seeds`的A/B/C三支评价、状态重现与方差诊断已完成。A只读复用V16-2F五模型；B/C各新增一个PCA32和五个G20模型，合计严格新增2个PCA、10个主fit。{'；'.join(arm_findings)}。没有任何支路因单项分数或单个seed被自动提升；C仍只是population_std离散程度诊断对照。

| 指标 | A mean+std | B mean | B−A | C std | C−A |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

A/B/C同口径资格分别为`{bool(evaluation.loc['A_mean_std','eligible'])}/{bool(evaluation.loc['B_mean_only','eligible'])}/{bool(evaluation.loc['C_std_only','eligible'])}`；支持和ARI原门均未放宽。正式`selected_G=null`。

## 覆盖不足

{chr(10).join(support_lines)}

所有300个模型状态均保留，并分别记录local数、患者数、实际面积、最大患者贡献及三项状态支持失败原因。低于72患者仅表示未达到事前跨患者覆盖要求，未被自动称为单患者状态、无效状态或病理类别。

## Seed不稳定与分裂/合并

{chr(10).join(recurrence_lines)}

三支共30对seed均在相同17,800个训练local上保存20×20患者均衡面积和计数重叠矩阵，并以固定SciPy一对一最大总面积匹配。每个匹配保存面积Jaccard、双向保留、患者集合交并、行/列条件熵、最大重叠份额和全局最优匹配歧义。非零目标数只作为完整分裂/合并轨迹，不把任意小交集自动解释成实质性分裂。覆盖不足与ARI/Jaccard不稳定分开列示，未引入新Jaccard硬门。

## 患者间/内方差

{chr(10).join(variance_lines)}

所有支路均核验`T=B+W`。各支解释方差分母不同，仅作为支内压缩描述，不能直接排列病理质量，也不能把mean/std的患者间差异直接叫技术噪声。

## 全队列组成和空间对照

15个模型任务均保存362张WSI的local→global路径与实际local面积组成；没有为每个seed复制4,850,284行patch表。空间对照仅连接原固定6张展示WSI的缓存patch网格，按训练面积将B/C medoid颜色一对一对齐至A并保留原状态ID。新H&E/WSI读取和人工评分均为0，图不支持病理准确率结论。

## 边界

这是已暴露开发患者和旧参考上的诊断消融，不是独立验证。没有新增患者、G、PCA、seed或补救实验；没有启动V16-3/4、确认、bootstrap/shift、细胞、motif或OS分析。
"""
    handoff=f"""# V16-2G handoff

V16-2G G0–G3全部自动任务完成。输入为356训练患者、6旧参考和52,896固定参考位置；6确认患者全部WSI继续封存。A五模型只读复用，B/C的2个PCA和10个主fit完成；三支评价、30对seed重现矩阵、全状态患者集合/分裂合并、362 WSI local面积组成、固定6 WSI空间图和患者间/内方差均已交付。

科学结论见`reports/V16_2G_COMPARISON_REPORT.md`。任何支路的科学不通过均未阻断剩余任务，也未触发参数搜索。人工评分`not_required_by_user`，std-only不自动替代Core表示，`selected_G=null`、Freeze A/B=false、`analysis_authorized=false`。

资源：默认CPU、GPU 0，最大并行计算worker `{resources['maximum_parallel_compute_workers']}`、库线程1、单CPU affinity；最高PID CPU `{resources['maximum_recorded_PID_CPU_percent']}`%，CPU200违规 `{resources['CPU200_violations']}`、监控错误 `{resources['monitor_errors']}`。新WSI/UNI/K50均为0。

独立核验：`logs/{c.RUN_ID}/verification.json`。

只读复核：

```bash
V16_2G_VERIFY_MODE=readonly bash scripts/run_python.sh < scripts/v16_2g_stdin_bootstrap.py
```

本任务完成后不自行进入V16-3/4或任何下游分析。
"""
    for relative,text in (("reports/V16_2G_COMPARISON_REPORT.md",comparison),("reports/V16_2G_HANDOFF.md",handoff)):
        path=c.ROOT/relative;temporary=path.with_name(path.name+f".tmp.{os.getpid()}");temporary.write_text(text,encoding="utf-8");os.replace(temporary,path)
