"""Fixed P356/PCA32/G20 computation, assignment, and descriptive products."""
from __future__ import annotations

import colorsys
import html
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
from contextmotifsurv_v16.v16_2f_full import common as c


def _save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def _asset_table() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assets = pd.read_parquet(c.SOURCE_MANIFEST / "local_asset_manifest.parquet")
    order = pd.read_csv(c.SOURCE_MANIFEST / "development_patient_order.tsv", sep="\t")
    roles = pd.read_csv(c.ROLE_MANIFEST, sep="\t")
    return assets, order, roles


def freeze_inputs_and_registration() -> dict[str, Any]:
    """Freeze cache-backed roles and assemble the 17,800+300 local descriptors."""
    completion = c.RESULT / "input_freeze_summary.json"
    if completion.exists():
        return c.load_json(completion)
    c.ensure_roots()
    assets, order, roles = _asset_table()
    if len(assets) != 362 or assets.wsi_id.nunique() != 362 or assets.patient_id.nunique() != 362:
        raise RuntimeError("accepted asset denominator is not 362 unique patient/WSI rows")
    if len(order) != c.P or order.patient_id.nunique() != c.P or order.wsi_id.nunique() != c.P:
        raise RuntimeError("development order is not 356 unique patients/WSI")
    training = assets.loc[assets.role.astype(str).isin(["training", "development"])].copy()
    reference = assets.loc[assets.role.astype(str).eq("old_reference")].copy()
    if len(training) != c.P or len(reference) != 6:
        raise RuntimeError("asset roles do not yield 356 training plus six reference WSI")
    if set(training.patient_id.astype(str)) != set(order.patient_id.astype(str)):
        raise RuntimeError("development order and accepted training assets differ")
    expected_reference = set(roles.loc[roles.role.eq("old_reference"), "patient_id"].astype(str))
    confirmation = set(roles.loc[roles.role.eq("confirmation"), "patient_id"].astype(str))
    if set(reference.patient_id.astype(str)) != expected_reference or len(confirmation) != 6:
        raise RuntimeError("reference/confirmation role contract changed")
    if confirmation & set(assets.patient_id.astype(str)):
        raise RuntimeError("confirmation patient leaked into accepted asset table")
    if confirmation & set(order.patient_id.astype(str)):
        raise RuntimeError("confirmation patient leaked into full development order")
    screening = pd.read_csv(c.SOURCE_MANIFEST / "cohort_slide_screening.tsv", sep="\t")
    sealed = screening.loc[screening.patient_id.astype(str).isin(confirmation)].copy()
    if sealed.patient_id.nunique() != 6 or bool(c.boolean_series(sealed.header_checked).any()):
        raise RuntimeError("confirmation patients are not fully represented as header-sealed")
    allowed_frontend = {"reused_accepted_read_only", "new_production_complete"}
    if not set(assets.frontend_status.astype(str)).issubset(allowed_frontend):
        raise RuntimeError("asset table includes an unaccepted frontend status")

    training = training.merge(
        order[["patient_id", "wsi_id", "development_order", "tss", "membership"]],
        on=["patient_id", "wsi_id"], how="left", validate="one_to_one",
        suffixes=("", "_ordered"),
    ).sort_values("development_order", kind="stable")
    reference = reference.sort_values(["patient_id", "wsi_id"], kind="stable")
    selected = pd.concat([training, reference], ignore_index=True)
    matrix_path = c.RESULT / "inputs/descriptors_18100x3072.float64.npy"
    temporary = matrix_path.with_name(matrix_path.name + f".tmp.{os.getpid()}")
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float64,
        shape=((c.P + 6) * c.LOCAL_K, c.DESCRIPTOR_DIMENSION),
    )
    local_rows: list[dict[str, Any]] = []
    asset_rows: list[dict[str, Any]] = []
    cursor = 0
    for asset in selected.itertuples(index=False):
        descriptor_path = Path(asset.descriptor_path)
        cluster_path = Path(asset.cluster_summary_path)
        patch_path = Path(asset.patch_local_mapping_path)
        if not descriptor_path.is_file() or not cluster_path.is_file() or not patch_path.is_file():
            raise RuntimeError(f"accepted cache path missing for {asset.wsi_id}")
        descriptor = np.load(descriptor_path, mmap_mode="r", allow_pickle=False)
        cluster = pd.read_csv(cluster_path, sep="\t").sort_values("local_id", kind="stable")
        if descriptor.shape != (c.LOCAL_K, c.DESCRIPTOR_DIMENSION):
            raise RuntimeError(f"descriptor shape changed for {asset.wsi_id}")
        if not np.isfinite(descriptor).all() or cluster.local_id.astype(int).tolist() != list(range(c.LOCAL_K)):
            raise RuntimeError(f"descriptor/local identity invalid for {asset.wsi_id}")
        areas = cluster.effective_area_um2.to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(areas)) or np.any(areas <= 0.0):
            raise RuntimeError(f"invalid local effective areas for {asset.wsi_id}")
        area_residual = abs(math.fsum(areas) - float(asset.actual_valid_area_um2))
        if area_residual > max(1e-6, 1e-12 * float(asset.actual_valid_area_um2)):
            raise RuntimeError(f"local area total differs from accepted asset for {asset.wsi_id}")
        matrix[cursor:cursor + c.LOCAL_K] = descriptor
        role = "training" if str(asset.role) in {"training", "development"} else "old_reference"
        local_version = str(asset.local_dictionary_version)
        for local_id in range(c.LOCAL_K):
            local_rows.append({
                "descriptor_row": cursor + local_id,
                "patient_id": str(asset.patient_id), "wsi_id": str(asset.wsi_id),
                "role": role, "development_order": (
                    int(asset.development_order) if role == "training" else pd.NA
                ),
                "local_dictionary_version": local_version, "local_id": local_id,
                "local_key": f"{asset.patient_id}|{asset.wsi_id}|{local_version}|{local_id}",
                "effective_area_um2": float(areas[local_id]),
            })
        asset_rows.append({
            "patient_id": str(asset.patient_id), "wsi_id": str(asset.wsi_id), "role": role,
            "development_order": int(asset.development_order) if role == "training" else pd.NA,
            "new_shared_fit_exposure": bool(role == "training" and int(asset.development_order) > 100),
            "source_run_id": str(asset.source_run_id), "source_kind": str(asset.source_kind),
            "frontend_status": str(asset.frontend_status),
            "local_dictionary_version": local_version,
            "descriptor_path": str(descriptor_path), "descriptor_source_sha256": str(asset.descriptor_sha256),
            "cluster_summary_path": str(cluster_path), "cluster_summary_source_sha256": str(asset.cluster_summary_sha256),
            "patch_local_mapping_path": str(patch_path), "patch_mapping_source_sha256": str(asset.patch_local_mapping_sha256),
            "valid_positions": int(asset.valid_positions),
            "actual_valid_area_um2": float(asset.actual_valid_area_um2),
        })
        cursor += c.LOCAL_K
    matrix.flush()
    del matrix
    os.replace(temporary, matrix_path)
    local = pd.DataFrame(local_rows)
    if len(local) != 18100 or local.local_key.duplicated().any():
        raise RuntimeError("assembled local descriptor row identities are incomplete or duplicate")
    c.write_parquet(c.RESULT / "inputs/local_cluster_rows.parquet", local)
    c.write_parquet(c.MANIFEST / "asset_input_manifest.parquet", pd.DataFrame(asset_rows))
    c.write_tsv(c.MANIFEST / "development_patient_order_356.tsv", order)
    c.write_tsv(
        c.MANIFEST / "reference_patients_6.tsv",
        roles.loc[roles.role.eq("old_reference"), ["patient_id", "wsi_id", "role", "shared_fit_allowed"]],
    )
    confirmation_frame = roles.loc[roles.role.eq("confirmation"), [
        "patient_id", "wsi_id", "role", "shared_fit_allowed", "new_image_access_authorized"
    ]].copy()
    confirmation_frame["all_metadata_WSI_count"] = confirmation_frame.patient_id.map(
        sealed.groupby("patient_id").size().to_dict()
    )
    confirmation_frame["V16_2F_header_or_pixel_reads"] = 0
    confirmation_frame["seal_status"] = "fully_sealed"
    c.write_tsv(c.MANIFEST / "confirmation_patient_seal.tsv", confirmation_frame)
    exposure = order[["development_order", "patient_id", "wsi_id", "tss"]].copy()
    exposure["prior_shared_fit_scope"] = np.where(exposure.development_order <= 100, "through_P100", "cache_only")
    exposure["V16_2F_shared_fit_scope"] = "P356_training"
    exposure["new_shared_development_exposure"] = exposure.development_order > 100
    c.write_tsv(c.MANIFEST / "development_shared_fit_exposure.tsv", exposure)

    snapshot = c.PROVENANCE / "code_snapshot_v1"
    for source in [*c.code_paths(), c.CONFIG]:
        target = snapshot / source.relative_to(c.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    config = c.load_yaml(c.CONFIG)
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2F.registration.1.0.0",
        "registration_id": c.RUN_ID, "created_at": c.now(),
        "status": "locked_before_full_shared_fit", "run_id": c.RUN_ID,
        "configuration": str(c.CONFIG.relative_to(c.ROOT)),
        "configuration_sha256": c.sha256_file(c.CONFIG),
        "source_asset_manifest": str((c.SOURCE_MANIFEST / "local_asset_manifest.parquet").relative_to(c.ROOT)),
        "source_asset_identity_sha256": c.sha256_file(c.SOURCE_MANIFEST / "local_asset_manifest.parquet"),
        "development_patient_count": c.P, "development_local_rows": c.P * c.LOCAL_K,
        "reference_patient_count": 6, "reference_local_rows": 300,
        "confirmation_patient_count": 6, "confirmation_access_count": 0,
        "descriptor_dimension": c.DESCRIPTOR_DIMENSION, "PCA": c.PCA_DIMENSION,
        "G": c.G, "seeds": list(c.SEEDS),
        "descriptor_matrix": str(matrix_path.relative_to(c.ROOT)),
        "descriptor_matrix_sha256": c.sha256_file(matrix_path),
        "local_row_manifest": str((c.RESULT / "inputs/local_cluster_rows.parquet").relative_to(c.ROOT)),
        "local_row_manifest_sha256": c.sha256_file(c.RESULT / "inputs/local_cluster_rows.parquet"),
        "development_patient_order_hash": c.ordered_identity_hash(order.patient_id.astype(str)),
        "reference_patient_order_hash": c.ordered_identity_hash(reference.patient_id.astype(str)),
        "source_cache_hashes_reused_not_recomputed": True,
        "new_shared_exposure_patients": int((exposure.development_order > 100).sum()),
        "new_WSI_reads": 0, "UNI_extractions": 0, "local_K50_fits": 0,
        "manual_review": "not_required_by_user", "ablation": False,
        "code_sha256": c.code_hashes(), "snapshot_root": str(snapshot.relative_to(c.ROOT)),
        "formal_selected_G": None, "analysis_authorized": False,
        "configuration_values_checked": {
            "P": config.get("P"), "PCA": config.get("PCA"), "G": config.get("G"),
            "seeds": config.get("seeds"),
        },
    }
    c.write_yaml(c.REGISTRATION, registration)
    summary = {
        "status": "complete", "training_patients": c.P, "training_local_rows": c.P * c.LOCAL_K,
        "reference_patients": 6, "reference_local_rows": 300, "asset_WSI": 362,
        "valid_patch_positions": int(assets.valid_positions.sum()),
        "new_shared_exposure_patients": 256,
        "confirmation_patients_fully_sealed": True, "confirmation_WSI_count": len(sealed),
        "new_WSI_header_reads": 0, "new_WSI_pixel_reads": 0,
        "assembled_matrix_shape": [18100, c.DESCRIPTOR_DIMENSION],
        "registration": str(c.REGISTRATION.relative_to(c.ROOT)),
    }
    c.write_json(completion, summary)
    return summary


def _inputs() -> tuple[pd.DataFrame, np.ndarray]:
    registration = c.load_yaml(c.REGISTRATION)
    rows = pd.read_parquet(c.ROOT / registration["local_row_manifest"])
    matrix = np.load(c.ROOT / registration["descriptor_matrix"], mmap_mode="r", allow_pickle=False)
    if rows.shape[0] != matrix.shape[0] or matrix.shape != (18100, c.DESCRIPTOR_DIMENSION):
        raise RuntimeError("registered local rows and descriptor matrix are misaligned")
    return rows, matrix


def _training_weights(rows: pd.DataFrame) -> np.ndarray:
    training = rows.loc[rows.role.eq("training")].reset_index(drop=True)
    if len(training) != c.P * c.LOCAL_K or training.patient_id.nunique() != c.P:
        raise RuntimeError("P356 training row denominator changed")
    weights = np.zeros(len(training), dtype=np.float64)
    patients = training.patient_id.astype(str).to_numpy()
    areas_all = training.effective_area_um2.to_numpy(dtype=np.float64)
    for patient in training.patient_id.astype(str).drop_duplicates():
        selected = patients == patient
        areas = areas_all[selected]
        weights[selected] = (1.0 / c.P) * areas / math.fsum(areas)
    return weights


def fit_shared_pca() -> dict[str, Any]:
    completion = c.RESULT / "shared/shared_summary.json"
    if completion.exists():
        return c.load_json(completion)
    from threadpoolctl import threadpool_limits

    rows, matrix = _inputs()
    training = np.asarray(matrix[: c.P * c.LOCAL_K], dtype=np.float64)
    weights = _training_weights(rows)
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=5e-15):
        raise RuntimeError("training weights do not sum to one")
    patient_sums = pd.DataFrame({"patient_id": rows.iloc[:len(weights)].patient_id, "weight": weights}).groupby(
        "patient_id", sort=False
    ).weight.sum()
    if float(np.max(np.abs(patient_sums.to_numpy() - 1.0 / c.P))) > 5e-15:
        raise RuntimeError("patient weights are not equal at 1/356")
    with threadpool_limits(limits=1):
        mean = np.zeros(c.DESCRIPTOR_DIMENSION, dtype=np.float64)
        for start in range(0, len(training), 256):
            stop = min(start + 256, len(training))
            mean += np.einsum("i,ij->j", weights[start:stop], training[start:stop], optimize=False)
        variance = np.zeros(c.DESCRIPTOR_DIMENSION, dtype=np.float64)
        for start in range(0, len(training), 128):
            stop = min(start + 128, len(training))
            delta = training[start:stop] - mean
            variance += np.einsum("i,ij,ij->j", weights[start:stop], delta, delta, optimize=False)
        std = np.sqrt(variance)
        constant = np.flatnonzero(std == 0.0).astype(np.int64)
        std[constant] = 1.0
        weighted = np.empty_like(training)
        for start in range(0, len(training), 128):
            stop = min(start + 128, len(training))
            weighted[start:stop] = ((training[start:stop] - mean) / std) * np.sqrt(weights[start:stop, None])
        started = time.monotonic()
        u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
        svd_seconds = time.monotonic() - started
        del u, weighted
        vt = historical_pipeline._canonicalize_svd_rows(vt, singular)
    threshold = max(training.shape) * np.finfo(np.float64).eps * float(singular[0])
    rank = int(np.count_nonzero(singular > threshold))
    if rank < c.PCA_DIMENSION:
        raise RuntimeError(f"weighted full SVD rank {rank} below PCA32")
    basis = np.ascontiguousarray(vt[:c.PCA_DIMENSION], dtype=np.float64)
    del vt
    scores = np.empty((len(rows), c.PCA_DIMENSION), dtype=np.float64)
    with threadpool_limits(limits=1):
        for start in range(0, len(rows), 256):
            stop = min(start + 256, len(rows))
            scores[start:stop] = ((np.asarray(matrix[start:stop]) - mean) / std) @ basis.T
    shared = c.RESULT / "shared"
    _save_npy(shared / "scaler_mean.float64.npy", mean)
    _save_npy(shared / "scaler_std.float64.npy", std)
    _save_npy(shared / "singular_values.float64.npy", singular)
    _save_npy(shared / "pca_basis_32x3072.float64.npy", basis)
    _save_npy(shared / "all_scores_18100x32.float64.npy", scores)
    weighted_rows = rows.copy()
    weighted_rows["fit_weight"] = np.concatenate([weights, np.zeros(300, dtype=np.float64)])
    c.write_parquet(shared / "local_cluster_inputs.parquet", weighted_rows)
    explained = singular ** 2
    explained /= math.fsum(explained)
    c.write_tsv(shared / "explained_variance.tsv", pd.DataFrame({
        "component": np.arange(1, len(singular) + 1), "singular_value": singular,
        "explained_variance_ratio": explained,
        "cumulative_explained_variance_ratio": np.cumsum(explained),
    }))
    summary = {
        "schema_version": "contextmotifsurv.v16.V16_2F.shared_PCA.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "P": c.P,
        "training_rows": c.P * c.LOCAL_K, "reference_rows": 300,
        "descriptor_dimension": c.DESCRIPTOR_DIMENSION, "PCA_dimension": c.PCA_DIMENSION,
        "weight_sum": math.fsum(weights), "target_patient_weight": 1.0 / c.P,
        "maximum_abs_patient_weight_residual": float(np.max(np.abs(patient_sums.to_numpy() - 1.0 / c.P))),
        "rank": rank, "rank_threshold": threshold,
        "constant_feature_count": len(constant), "constant_feature_indices": constant.tolist(),
        "weighted_full_SVD": True, "whitening": False, "randomized": False,
        "svd_wall_seconds": svd_seconds,
        "explained_variance_32": math.fsum(explained[:c.PCA_DIMENSION]),
        "basis_orthonormal_max_abs_residual": float(np.max(np.abs(basis @ basis.T - np.eye(c.PCA_DIMENSION)))),
        "hashes": {
            name: c.sha256_file(shared / name) for name in (
                "scaler_mean.float64.npy", "scaler_std.float64.npy", "singular_values.float64.npy",
                "pca_basis_32x3072.float64.npy", "all_scores_18100x32.float64.npy",
            )
        },
    }
    c.write_json(completion, summary)
    return summary


def support_tables(
    frame: pd.DataFrame, labels: np.ndarray, weights: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    patients = frame.patient_id.astype(str).to_numpy()
    unique_patients = frame.patient_id.astype(str).drop_duplicates().tolist()
    support_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    for state in range(c.G):
        state_mask = labels == state
        total = math.fsum(weights[state_mask])
        local_count = int(state_mask.sum())
        patient_count = 0
        amounts: list[float] = []
        for patient in unique_patients:
            selected = state_mask & (patients == patient)
            amount = math.fsum(weights[selected])
            count = int(selected.sum())
            if count:
                patient_count += 1
            amounts.append(amount)
            contribution_rows.append({
                "global_state_id": state, "patient_id": patient,
                "local_clusters": count, "patient_balanced_area_weight": amount,
                "fraction_within_state": amount / total if total > 0 else None,
                "fraction_within_patient": amount * c.P,
            })
        maximum = max(amounts, default=0.0) / total if total > 0 else 1.0
        supported = local_count >= 10 and patient_count >= c.PATIENT_SUPPORT_MINIMUM and maximum <= 0.35
        support_rows.append({
            "global_state_id": state, "distinct_local_clusters": local_count,
            "distinct_patients": patient_count,
            "required_distinct_patients": c.PATIENT_SUPPORT_MINIMUM,
            "patient_balanced_area_weight": total,
            "max_single_patient_contribution": maximum,
            "cluster_support_pass": local_count >= 10,
            "patient_support_pass": patient_count >= c.PATIENT_SUPPORT_MINIMUM,
            "single_patient_contribution_pass": maximum <= 0.35,
            "supported": supported,
        })
    return pd.DataFrame(support_rows), pd.DataFrame(contribution_rows)


def fit_seed(seed: int) -> dict[str, Any]:
    if seed not in c.SEEDS:
        raise ValueError(seed)
    completion = c.RESULT / f"fits/seed{seed:03d}/run_summary.json"
    if completion.exists():
        return c.load_json(completion)
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    frame = pd.read_parquet(c.RESULT / "shared/local_cluster_inputs.parquet")
    scores = np.load(c.RESULT / "shared/all_scores_18100x32.float64.npy", mmap_mode="r", allow_pickle=False)
    train_scores = np.ascontiguousarray(scores[: c.P * c.LOCAL_K], dtype=np.float64)
    weights = frame.fit_weight.to_numpy(dtype=np.float64)[:len(train_scores)]
    with threadpool_limits(limits=1):
        started = time.monotonic()
        model = KMeans(
            n_clusters=c.G, init="k-means++", n_init=20, algorithm="lloyd",
            max_iter=300, tol=1e-4, random_state=seed, copy_x=True,
        ).fit(train_scores, sample_weight=weights)
        fit_seconds = time.monotonic() - started
        centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        labels, distances = base.nearest_centers(train_scores, centers)
        all_labels, all_distances = base.nearest_centers(np.asarray(scores), centers)
    counts = np.bincount(labels, minlength=c.G)
    if np.any(counts == 0):
        raise RuntimeError(f"seed {seed} produced an empty G20 state")
    support, contributions = support_tables(frame.iloc[:len(train_scores)], labels, weights)
    supported = c.boolean_series(support.supported).to_numpy()
    support_fraction = float(np.mean(supported))
    coverage = math.fsum(weights[supported[labels]])
    output = completion.parent
    _save_npy(output / "global_centers_PCA32.float64.npy", centers)
    _save_npy(output / "training_labels.int32.npy", labels)
    _save_npy(output / "training_distances.float64.npy", distances)
    local = frame[[
        "patient_id", "wsi_id", "role", "development_order", "local_dictionary_version",
        "local_id", "local_key", "effective_area_um2", "descriptor_row", "fit_weight",
    ]].copy()
    local["global_state_id"] = all_labels
    local["distance_to_global_center"] = all_distances
    c.write_parquet(output / "local_to_global.parquet", local)
    c.write_tsv(output / "training_state_support.tsv", support)
    c.write_tsv(output / "training_state_patient_contribution.tsv", contributions)
    summary = {
        "schema_version": "contextmotifsurv.v16.V16_2F.global_fit.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "P": c.P,
        "PCA_dimension": c.PCA_DIMENSION, "G": c.G, "seed": seed,
        "n_init": 20, "algorithm": "lloyd", "max_iter": 300, "tol": 1e-4,
        "n_iter_best_initialization": int(model.n_iter_), "inertia": float(model.inertia_),
        "nonempty_states": int(np.count_nonzero(counts)), "fit_wall_seconds": fit_seconds,
        "patient_support_minimum": c.PATIENT_SUPPORT_MINIMUM,
        "support_qualified_state_fraction": support_fraction,
        "supported_patient_balanced_training_area": coverage,
        "support_gate_passed": bool(support_fraction >= 0.8 and coverage >= 0.9),
        "hashes": {
            "global_centers_PCA32.float64.npy": c.sha256_file(output / "global_centers_PCA32.float64.npy"),
            "training_labels.int32.npy": c.sha256_file(output / "training_labels.int32.npy"),
            "local_to_global.parquet": c.sha256_file(output / "local_to_global.parquet"),
        },
    }
    c.write_json(completion, summary)
    return summary


def _reference_assignments(seed: int, reference: pd.DataFrame) -> tuple[np.ndarray, str]:
    output = c.RESULT / f"fits/seed{seed:03d}"
    local = pd.read_parquet(output / "local_to_global.parquet")
    local = local.loc[local.role.eq("old_reference"), [
        "patient_id", "wsi_id", "local_dictionary_version", "local_id", "global_state_id"
    ]]
    joined = reference.merge(
        local, on=["patient_id", "wsi_id", "local_dictionary_version", "local_id"],
        how="left", validate="many_to_one", sort=False,
    )
    if joined.global_state_id.isna().any() or joined.patch_id.astype(str).tolist() != reference.patch_id.astype(str).tolist():
        raise RuntimeError("fixed 52,896 reference positions/order could not be reproduced")
    return joined.global_state_id.to_numpy(dtype=np.int32), c.sha256_file(
        output / "global_centers_PCA32.float64.npy"
    )


def weighted_silhouette_exact(
    scores: np.ndarray, labels: np.ndarray, weights: np.ndarray, block_size: int = 192
) -> float:
    """Exact weighted silhouette using blocked distances and state matrix products."""
    from scipy.spatial.distance import cdist

    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    w = np.asarray(weights, dtype=np.float64)
    membership = np.zeros((len(x), c.G), dtype=np.float64)
    membership[np.arange(len(x)), y] = w
    state_weights = membership.sum(axis=0)
    values = np.zeros(len(x), dtype=np.float64)
    for start in range(0, len(x), block_size):
        stop = min(start + block_size, len(x))
        distances = cdist(x[start:stop], x, metric="euclidean")
        sums = distances @ membership
        means = sums / state_weights[None, :]
        row_indices = np.arange(start, stop)
        own_states = y[start:stop]
        own_denominator = state_weights[own_states] - w[start:stop]
        own = np.divide(
            sums[np.arange(stop - start), own_states], own_denominator,
            out=np.zeros(stop - start, dtype=np.float64), where=own_denominator > 0,
        )
        means[np.arange(stop - start), own_states] = np.inf
        other = np.min(means, axis=1)
        denominator = np.maximum(own, other)
        values[row_indices] = np.divide(
            other - own, denominator, out=np.zeros(stop - start, dtype=np.float64),
            where=np.isfinite(other) & (denominator > 0),
        )
    return math.fsum(weights * values) / math.fsum(weights)


def evaluate_five_seeds() -> dict[str, Any]:
    completion = c.RESULT / "evaluation/evaluation_summary.json"
    if completion.exists():
        return c.load_json(completion)
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits

    reference = pd.read_csv(c.HISTORICAL_MANIFEST / "fixed_reference_positions.tsv", sep="\t")
    if len(reference) != c.REFERENCE_POSITIONS or reference.patient_id.nunique() != 6:
        raise RuntimeError("fixed reference denominator changed")
    assignments: dict[int, np.ndarray] = {}
    model_hashes: dict[int, str] = {}
    support_pass: dict[int, bool] = {}
    pair_rows: list[dict[str, Any]] = []
    patient_pair_rows: list[dict[str, Any]] = []
    for seed in c.SEEDS:
        assignments[seed], model_hashes[seed] = _reference_assignments(seed, reference)
        support_pass[seed] = bool(c.load_json(c.RESULT / f"fits/seed{seed:03d}/run_summary.json")["support_gate_passed"])
    means = {seed: [] for seed in c.SEEDS}
    aris: list[float] = []
    with threadpool_limits(limits=1):
        for left_index, left in enumerate(c.SEEDS):
            for right in c.SEEDS[left_index + 1:]:
                ari = float(adjusted_rand_score(assignments[left], assignments[right]))
                aris.append(ari); means[left].append(ari); means[right].append(ari)
                pair_rows.append({
                    "seed_left": left, "seed_right": right, "fixed_reference_positions": len(reference),
                    "ordinary_unweighted_ARI": ari,
                    "model_sha_left": model_hashes[left], "model_sha_right": model_hashes[right],
                })
                for patient in reference.patient_id.astype(str).drop_duplicates():
                    selected = reference.patient_id.astype(str).to_numpy() == patient
                    patient_pair_rows.append({
                        "seed_left": left, "seed_right": right, "patient_id": patient,
                        "positions": int(selected.sum()),
                        "ordinary_unweighted_ARI": float(adjusted_rand_score(
                            assignments[left][selected], assignments[right][selected]
                        )),
                        "model_sha_left": model_hashes[left], "model_sha_right": model_hashes[right],
                    })
    medoid = min(c.SEEDS, key=lambda seed: (-math.fsum(means[seed]) / 4.0, seed))
    model_dir = c.RESULT / f"fits/seed{medoid:03d}"
    labels = np.load(model_dir / "training_labels.int32.npy", allow_pickle=False)
    support = pd.read_csv(model_dir / "training_state_support.tsv", sep="\t")
    supported = c.boolean_series(support.supported).to_numpy()
    ref_labels = assignments[medoid]
    reference_weights = np.zeros(len(reference), dtype=np.float64)
    ref_patients = reference.patient_id.astype(str).to_numpy()
    for patient in reference.patient_id.astype(str).drop_duplicates():
        selected = ref_patients == patient
        areas = reference.loc[selected, "effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
        reference_weights[selected] = (1.0 / 6.0) * areas / math.fsum(areas)
    c_ref = math.fsum(reference_weights[supported[ref_labels]])
    frame = pd.read_parquet(c.RESULT / "shared/local_cluster_inputs.parquet")
    weights = frame.fit_weight.to_numpy(dtype=np.float64)[: c.P * c.LOCAL_K]
    scores = np.load(c.RESULT / "shared/all_scores_18100x32.float64.npy", mmap_mode="r", allow_pickle=False)
    with threadpool_limits(limits=1):
        silhouette = weighted_silhouette_exact(scores[: c.P * c.LOCAL_K], labels, weights)
    a_seed = math.fsum(aris) / len(aris)
    minimum = min(aris)
    all_support = all(support_pass.values())
    reasons: list[str] = []
    if not all_support: reasons.append("not_all_five_runs_pass_support")
    if a_seed < 0.8: reasons.append("mean_pairwise_ARI_below_0p8")
    if minimum < 0.6: reasons.append("minimum_pairwise_ARI_below_0p6")
    score_pre = 0.5 * a_seed + 0.3 * (silhouette + 1.0) / 2.0 + 0.2 * c_ref
    c.write_tsv(c.RESULT / "evaluation/pairwise_reference_ARI.tsv", pd.DataFrame(pair_rows))
    c.write_tsv(c.RESULT / "evaluation/pairwise_reference_ARI_by_patient.tsv", pd.DataFrame(patient_pair_rows))
    c.write_tsv(c.RESULT / "evaluation/seed_medoid_scores.tsv", pd.DataFrame([
        {"seed": seed, "mean_ARI_to_other_four": math.fsum(means[seed]) / 4.0,
         "support_gate_passed": support_pass[seed], "model_sha": model_hashes[seed]}
        for seed in c.SEEDS
    ]))
    reference_support = []
    for state in range(c.G):
        selected = ref_labels == state
        reference_support.append({
            "global_state_id": state, "medoid_seed": medoid, "model_sha": model_hashes[medoid],
            "fixed_reference_positions": int(selected.sum()),
            "distinct_reference_patients": int(reference.loc[selected, "patient_id"].nunique()),
            "training_development_supported": bool(supported[state]),
        })
    c.write_tsv(c.RESULT / "evaluation/medoid_reference_state_support.tsv", pd.DataFrame(reference_support))
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2F.evaluation.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "P": c.P,
        "PCA_dimension": c.PCA_DIMENSION, "G": c.G, "seeds": list(c.SEEDS),
        "all_five_runs_nonempty": True, "all_five_runs_support_gate": all_support,
        "A_seed_mean_pairwise_ARI": a_seed, "minimum_pairwise_ARI": minimum,
        "medoid_seed": medoid, "medoid_model_sha": model_hashes[medoid],
        "medoid_mean_ARI_to_other_four": math.fsum(means[medoid]) / 4.0,
        "silhouette": silhouette, "C_ref": c_ref, "Score_pre": score_pre,
        "eligible_full_development_candidate": not reasons,
        "failure_reasons": reasons,
        "formal_selected_G": None, "analysis_authorized": False,
        "fixed_reference_positions": len(reference), "reference_patients": 6,
    }
    c.write_json(completion, result)
    return result


def _palette() -> np.ndarray:
    colors = []
    for state in range(c.G):
        red, green, blue = colorsys.hsv_to_rgb((state * 0.61803398875) % 1.0, 0.72, 0.90)
        colors.append((int(255 * red), int(255 * green), int(255 * blue)))
    return np.asarray(colors, dtype=np.uint8)


def _spatial_map(frame: pd.DataFrame, output: Path, title: str) -> None:
    from PIL import Image, ImageDraw

    rows = frame.global_grid_row.to_numpy(dtype=np.int64)
    columns = frame.global_grid_column.to_numpy(dtype=np.int64)
    row_span = max(1, int(rows.max() - rows.min() + 1))
    column_span = max(1, int(columns.max() - columns.min() + 1))
    longest = max(row_span, column_span)
    scale = min(1.0, 640.0 / longest)
    height = max(64, int(math.ceil(row_span * scale)))
    width = max(64, int(math.ceil(column_span * scale)))
    yy = np.floor((rows - rows.min()) * (height - 1) / max(1, row_span - 1)).astype(int)
    xx = np.floor((columns - columns.min()) * (width - 1) / max(1, column_span - 1)).astype(int)
    raster = np.full((height, width, 3), 246, dtype=np.uint8)
    palette = _palette()
    order = np.argsort(frame.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64), kind="stable")
    raster[yy[order], xx[order]] = palette[frame.global_state_id.to_numpy(dtype=np.int32)[order]]
    map_image = Image.fromarray(raster, mode="RGB")
    canvas = Image.new("RGB", (max(width, 700), height + 82), "white")
    canvas.paste(map_image, (0, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")
    for state in range(c.G):
        left = 8 + (state % 10) * 68
        top = height + 40 + (state // 10) * 18
        color = tuple(int(value) for value in palette[state])
        draw.rectangle((left, top, left + 12, top + 12), fill=color)
        draw.text((left + 16, top), f"G{state:02d}", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    canvas.save(temporary, format="PNG")
    os.replace(temporary, output)


def assign_all_patches_and_make_atlas() -> dict[str, Any]:
    completion = c.RESULT / "assignments/assignment_summary.json"
    if completion.exists():
        return c.load_json(completion)
    evaluation = c.load_json(c.RESULT / "evaluation/evaluation_summary.json")
    medoid = int(evaluation["medoid_seed"])
    local = pd.read_parquet(c.RESULT / f"fits/seed{medoid:03d}/local_to_global.parquet")
    asset = pd.read_parquet(c.MANIFEST / "asset_input_manifest.parquet").sort_values(
        ["role", "development_order", "patient_id"], kind="stable", na_position="last"
    )
    local_keys = local.set_index(["patient_id", "wsi_id", "local_dictionary_version", "local_id"])[
        "global_state_id"
    ]
    manifest_rows: list[dict[str, Any]] = []
    composition_rows: list[dict[str, Any]] = []
    total_rows = 0
    total_area = 0.0
    maps = c.FIGURE / "spatial_maps"
    for index, row in enumerate(asset.itertuples(index=False), start=1):
        output = c.RESULT / "assignments/by_wsi" / f"{row.wsi_id}.parquet"
        figure = maps / f"{row.wsi_id}.png"
        if output.exists():
            assignment = pd.read_parquet(output)
        else:
            source = pd.read_parquet(Path(row.patch_local_mapping_path))
            if len(source) != int(row.valid_positions) or source.patch_id.duplicated().any():
                raise RuntimeError(f"accepted patch denominator/identity changed for {row.wsi_id}")
            if set(source.local_id.astype(int)) - set(range(c.LOCAL_K)):
                raise RuntimeError(f"out-of-range local ID for {row.wsi_id}")
            keys = pd.MultiIndex.from_arrays([
                source.patient_id.astype(str), source.wsi_id.astype(str),
                source.local_dictionary_version.astype(str), source.local_id.astype(int),
            ])
            labels = local_keys.reindex(keys)
            if labels.isna().any():
                raise RuntimeError(f"local-to-global assignment missing for {row.wsi_id}")
            assignment = source.copy()
            assignment["global_state_id"] = labels.to_numpy(dtype=np.int32)
            assignment["representative_seed"] = medoid
            c.write_parquet(output, assignment)
        if len(assignment) != int(row.valid_positions):
            raise RuntimeError(f"persisted assignment denominator differs for {row.wsi_id}")
        areas = assignment.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
        area = math.fsum(areas)
        if abs(area - float(row.actual_valid_area_um2)) > max(1e-6, 1e-12 * area):
            raise RuntimeError(f"assignment area differs from accepted cache for {row.wsi_id}")
        if not figure.exists():
            _spatial_map(assignment, figure, f"{row.wsi_id} | cached-grid global states | seed {medoid}")
        counts = np.bincount(assignment.global_state_id.to_numpy(dtype=np.int32), minlength=c.G)
        state_areas = np.bincount(
            assignment.global_state_id.to_numpy(dtype=np.int32), weights=areas, minlength=c.G
        )
        for state in range(c.G):
            composition_rows.append({
                "patient_id": str(row.patient_id), "wsi_id": str(row.wsi_id), "role": str(row.role),
                "development_order": row.development_order, "global_state_id": state,
                "valid_patch_count": int(counts[state]), "valid_patch_fraction": float(counts[state] / len(assignment)),
                "effective_area_um2": float(state_areas[state]), "effective_area_fraction": float(state_areas[state] / area),
            })
        manifest_rows.append({
            "assignment_order": index, "patient_id": str(row.patient_id), "wsi_id": str(row.wsi_id),
            "role": str(row.role), "development_order": row.development_order,
            "status": "complete_from_existing_cache", "valid_patch_rows": len(assignment),
            "effective_area_um2": area, "nonempty_global_states": int(np.count_nonzero(counts)),
            "source_patch_mapping": str(row.patch_local_mapping_path),
            "source_patch_mapping_existing_sha256": str(row.patch_mapping_source_sha256),
            "assignment_path": str(output.relative_to(c.ROOT)),
            "spatial_map_path": str(figure.relative_to(c.ROOT)),
            "new_WSI_reads": 0,
        })
        total_rows += len(assignment); total_area += area
        if index % 25 == 0 or index == len(asset):
            print(f"assignment/atlas {index}/{len(asset)} WSI", flush=True)
    manifest = pd.DataFrame(manifest_rows)
    composition = pd.DataFrame(composition_rows)
    c.write_tsv(c.MANIFEST / "wsi_assignment_manifest.tsv", manifest)
    c.write_tsv(c.RESULT / "composition/patient_state_composition.tsv", composition)

    training = composition.loc[composition.role.eq("training")].copy()
    training["patient_equal_state_weight"] = training.effective_area_fraction / c.P
    state_totals = training.groupby("global_state_id").patient_equal_state_weight.sum().to_dict()
    training["fraction_of_state_patient_equal_area"] = training.apply(
        lambda row: row.patient_equal_state_weight / state_totals[int(row.global_state_id)]
        if state_totals[int(row.global_state_id)] > 0 else np.nan, axis=1,
    )
    c.write_tsv(c.RESULT / "composition/state_patient_contribution.tsv", training)
    medoid_support = pd.read_csv(c.RESULT / f"fits/seed{medoid:03d}/training_state_support.tsv", sep="\t")
    patch_support = training.groupby("global_state_id", as_index=False).agg(
        training_patch_count=("valid_patch_count", "sum"),
        training_effective_area_um2=("effective_area_um2", "sum"),
        training_patient_equal_area_weight=("patient_equal_state_weight", "sum"),
        maximum_patient_equal_contribution=("fraction_of_state_patient_equal_area", "max"),
        patients_with_patch_support=("valid_patch_count", lambda values: int(np.count_nonzero(np.asarray(values) > 0))),
    )
    support_distribution = medoid_support.merge(patch_support, on="global_state_id", validate="one_to_one")
    c.write_tsv(c.RESULT / "composition/support_distribution.tsv", support_distribution)
    _write_browse_index(manifest, composition, medoid)
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2F.full_assignment.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "representative_seed": medoid,
        "WSI_total": len(manifest), "WSI_complete": int((manifest.status == "complete_from_existing_cache").sum()),
        "development_WSI": int((manifest.role == "training").sum()),
        "reference_WSI": int((manifest.role == "old_reference").sum()),
        "valid_patch_assignments": total_rows, "effective_area_um2": total_area,
        "spatial_maps": int(manifest.spatial_map_path.notna().sum()),
        "new_WSI_reads": 0, "manual_review": "not_required_by_user",
        "assignment_storage": "one lossless parquet per WSI plus complete manifest",
    }
    c.write_json(completion, result)
    return result


def _write_browse_index(manifest: pd.DataFrame, composition: pd.DataFrame, medoid: int) -> None:
    output = c.RESULT / "atlas/index.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    table_rows = []
    for row in manifest.itertuples(index=False):
        fractions = composition.loc[composition.wsi_id.eq(row.wsi_id)].sort_values(
            "effective_area_fraction", ascending=False
        ).head(3)
        top = ", ".join(f"G{int(item.global_state_id):02d}={float(item.effective_area_fraction):.3f}" for item in fractions.itertuples())
        map_link = os.path.relpath(c.ROOT / row.spatial_map_path, output.parent)
        assignment_link = os.path.relpath(c.ROOT / row.assignment_path, output.parent)
        table_rows.append(
            "<tr>" + "".join([
                f"<td>{int(row.assignment_order)}</td>", f"<td>{html.escape(str(row.patient_id))}</td>",
                f"<td>{html.escape(str(row.wsi_id))}</td>", f"<td>{html.escape(str(row.role))}</td>",
                f"<td>{int(row.valid_patch_rows)}</td>", f"<td>{html.escape(top)}</td>",
                f'<td><a href="{html.escape(map_link)}">map</a></td>',
                f'<td><a href="{html.escape(assignment_link)}">assignment</a></td>',
            ]) + "</tr>"
        )
    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>V16-2F automatic atlas</title>
<style>body{{font-family:sans-serif;margin:2rem}}table{{border-collapse:collapse}}th,td{{border:1px solid #bbb;padding:.25rem .45rem}}th{{position:sticky;top:0;background:white}}</style></head>
<body><h1>V16-2F cached-grid state atlas</h1><p>Representative seed {medoid}; numeric spatial display only. No H&amp;E pixels were read and no pathology accuracy is claimed.</p>
<table><thead><tr><th>#</th><th>patient</th><th>WSI</th><th>role</th><th>patches</th><th>top area states</th><th>map</th><th>data</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table></body></html>"""
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    temporary.write_text(document, encoding="utf-8")
    os.replace(temporary, output)


def _variance_components(matrix: np.ndarray, frame: pd.DataFrame, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.sum(matrix * weights[:, None], axis=0)
    total = np.sum(weights[:, None] * (matrix - mean) ** 2, axis=0)
    between = np.zeros(matrix.shape[1], dtype=np.float64)
    within = np.zeros(matrix.shape[1], dtype=np.float64)
    patients = frame.patient_id.astype(str).to_numpy()
    for patient in frame.patient_id.astype(str).drop_duplicates():
        selected = patients == patient
        q = math.fsum(weights[selected])
        patient_mean = np.sum(matrix[selected] * weights[selected, None], axis=0) / q
        between += q * (patient_mean - mean) ** 2
        within += np.sum(weights[selected, None] * (matrix[selected] - patient_mean) ** 2, axis=0)
    return total, between, within


def variance_and_figures() -> dict[str, Any]:
    completion = c.RESULT / "diagnostics/diagnostics_summary.json"
    if completion.exists():
        return c.load_json(completion)
    rows, matrix_mmap = _inputs()
    frame = rows.iloc[: c.P * c.LOCAL_K].reset_index(drop=True)
    matrix = np.asarray(matrix_mmap[:len(frame)], dtype=np.float64)
    weights = _training_weights(rows)
    mean = np.load(c.RESULT / "shared/scaler_mean.float64.npy", allow_pickle=False)
    std = np.load(c.RESULT / "shared/scaler_std.float64.npy", allow_pickle=False)
    basis = np.load(c.RESULT / "shared/pca_basis_32x3072.float64.npy", allow_pickle=False)
    block_rows = []
    dimension_rows = []
    for representation, values in (("raw", matrix), ("scaled", (matrix - mean) / std)):
        total, between, within = _variance_components(values, frame, weights)
        for index in range(len(total)):
            dimension_rows.append({
                "representation": representation, "feature_index": index,
                "feature_block": "mean" if index < 1536 else "population_std",
                "T": total[index], "B": between[index], "W": within[index],
                "B_over_T": between[index] / total[index] if total[index] > 0 else None,
                "T_minus_B_plus_W": total[index] - between[index] - within[index],
            })
        for block, selection in (("mean", slice(0,1536)), ("population_std", slice(1536,3072)), ("all", slice(None))):
            T = math.fsum(total[selection]); B = math.fsum(between[selection]); W = math.fsum(within[selection])
            block_rows.append({
                "representation": representation, "block": block, "T": T, "B": B, "W": W,
                "B_over_T": B / T if T > 0 else None, "T_minus_B_plus_W": T - B - W,
            })
    scaled = (matrix - mean) / std
    pca_rows = []
    for pc in range(c.PCA_DIMENSION):
        z_mean = scaled[:, :1536] @ basis[pc, :1536]
        z_std = scaled[:, 1536:] @ basis[pc, 1536:]
        z_full = z_mean + z_std
        components = {}
        for name, values in (("mean", z_mean), ("std", z_std), ("full", z_full)):
            T, B, W = _variance_components(values[:, None], frame, weights)
            components[name] = (float(T[0]), float(B[0]), float(W[0]))
        full = components["full"]; mean_c = components["mean"]; std_c = components["std"]
        pca_rows.append({
            "PC": pc + 1, "T": full[0], "B": full[1], "W": full[2],
            "B_over_T": full[1] / full[0] if full[0] > 0 else None,
            "T_mean": mean_c[0], "T_std": std_c[0], "T_2Cov": full[0] - mean_c[0] - std_c[0],
            "B_mean": mean_c[1], "B_std": std_c[1], "B_2Cov": full[1] - mean_c[1] - std_c[1],
            "W_mean": mean_c[2], "W_std": std_c[2], "W_2Cov": full[2] - mean_c[2] - std_c[2],
            "T_minus_B_plus_W": full[0] - full[1] - full[2],
        })
    dimensions = pd.DataFrame(dimension_rows)
    blocks = pd.DataFrame(block_rows)
    pca = pd.DataFrame(pca_rows)
    c.write_tsv(c.RESULT / "diagnostics/variance_by_dimension.tsv", dimensions)
    c.write_tsv(c.RESULT / "diagnostics/variance_by_block.tsv", blocks)
    c.write_tsv(c.RESULT / "diagnostics/pca32_variance_decomposition.tsv", pca)
    learning = _learning_curve_table()
    c.write_tsv(c.RESULT / "diagnostics/P20_P60_P100_P356_learning_curve.tsv", learning)
    comparison = _p100_comparison(learning)
    c.write_tsv(c.RESULT / "diagnostics/P100_vs_P356.tsv", comparison)
    _diagnostic_figures(learning)
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2F.diagnostics.1.0.0",
        "run_id": c.RUN_ID, "status": "complete",
        "maximum_abs_dimension_T_minus_B_plus_W": float(dimensions.T_minus_B_plus_W.abs().max()),
        "maximum_abs_block_T_minus_B_plus_W": float(blocks.T_minus_B_plus_W.abs().max()),
        "maximum_abs_PCA_T_minus_B_plus_W": float(pca.T_minus_B_plus_W.abs().max()),
        "PCA_projection_2Cov_included": True,
        "learning_curve_P": learning.P.astype(int).tolist(),
        "P100_comparison_metrics": comparison.metric.tolist(),
        "automatic_figure_count_excluding_362_spatial_maps": len(list((c.FIGURE / "diagnostics").glob("*.png"))),
    }
    c.write_json(completion, result)
    return result


def _learning_curve_table() -> pd.DataFrame:
    old_eval = pd.read_csv(c.SOURCE_RESULT / "comparison/evaluation/G_evaluation_all_cells.tsv", sep="\t")
    old_ledger = pd.read_csv(c.SOURCE_RESULT / "comparison/global_fit_ledger_270.tsv", sep="\t")
    rows = []
    for P in (20, 60, 100):
        value = old_eval.loc[(old_eval.P == P) & (old_eval.pca_dimension == 32) & (old_eval.G == 20)].iloc[0]
        fits = old_ledger.loc[
            (old_ledger.P == P) & (old_ledger.pca_dimension == 32) & (old_ledger.G == 20) & (old_ledger.status == "complete")
        ]
        rows.append({
            "P": P, "PCA": 32, "G": 20, "medoid_seed": int(value.medoid_seed),
            "A_seed_mean_pairwise_ARI": float(value.A_seed_mean_pairwise_ARI),
            "minimum_pairwise_ARI": float(value.minimum_pairwise_ARI),
            "silhouette": float(value.silhouette), "C_ref": float(value.C_ref),
            "Score_pre": float(value.Score_pre), "eligible": bool(value.eligible),
            "mean_support_state_fraction": float(fits.support_qualified_state_fraction.mean()),
            "mean_supported_training_area": float(fits.supported_training_area.mean()),
            "all_five_runs_support_gate": bool(c.boolean_series(fits.support_gate_passed).all()),
            "source": c.SOURCE_RUN,
        })
    current = c.load_json(c.RESULT / "evaluation/evaluation_summary.json")
    summaries = [c.load_json(c.RESULT / f"fits/seed{seed:03d}/run_summary.json") for seed in c.SEEDS]
    rows.append({
        "P": c.P, "PCA": c.PCA_DIMENSION, "G": c.G, "medoid_seed": current["medoid_seed"],
        "A_seed_mean_pairwise_ARI": current["A_seed_mean_pairwise_ARI"],
        "minimum_pairwise_ARI": current["minimum_pairwise_ARI"],
        "silhouette": current["silhouette"], "C_ref": current["C_ref"],
        "Score_pre": current["Score_pre"], "eligible": current["eligible_full_development_candidate"],
        "mean_support_state_fraction": math.fsum(item["support_qualified_state_fraction"] for item in summaries) / 5,
        "mean_supported_training_area": math.fsum(item["supported_patient_balanced_training_area"] for item in summaries) / 5,
        "all_five_runs_support_gate": current["all_five_runs_support_gate"], "source": c.RUN_ID,
    })
    return pd.DataFrame(rows)


def _p100_comparison(learning: pd.DataFrame) -> pd.DataFrame:
    old = learning.loc[learning.P.eq(100)].iloc[0]
    new = learning.loc[learning.P.eq(c.P)].iloc[0]
    metrics = (
        "A_seed_mean_pairwise_ARI", "minimum_pairwise_ARI", "silhouette", "C_ref", "Score_pre",
        "mean_support_state_fraction", "mean_supported_training_area",
    )
    return pd.DataFrame([
        {"metric": metric, "P100": float(old[metric]), "P356": float(new[metric]),
         "P356_minus_P100": float(new[metric] - old[metric])}
        for metric in metrics
    ])


def _diagnostic_figures(learning: pd.DataFrame) -> None:
    from PIL import Image, ImageDraw

    output = c.FIGURE / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("A_seed_mean_pairwise_ARI", "Mean reference ARI", 0.8),
        ("minimum_pairwise_ARI", "Minimum reference ARI", 0.6),
        ("Score_pre", "Score_pre", None),
        ("mean_support_state_fraction", "Mean supported-state fraction", 0.8),
        ("mean_supported_training_area", "Mean supported training area", 0.9),
    ]
    for column, title, threshold in metrics:
        image = Image.new("RGB", (900, 560), "white"); draw = ImageDraw.Draw(image)
        left, right, top, bottom = 90, 850, 55, 480
        draw.text((25, 18), f"PCA32/G20: {title} by development P", fill="black")
        draw.rectangle((left, top, right, bottom), outline="black", width=2)
        for tick in np.linspace(0, 1, 6):
            y = bottom - tick * (bottom - top)
            draw.line((left, y, right, y), fill=(225,225,225)); draw.text((45, y-7), f"{tick:.1f}", fill="black")
        points = []
        for row in learning.sort_values("P").itertuples(index=False):
            x = left + (float(row.P) - 20) / (c.P - 20) * (right - left)
            value = float(getattr(row, column)); y = bottom - value * (bottom - top)
            points.append((x,y)); draw.ellipse((x-6,y-6,x+6,y+6), fill=(31,119,180))
            draw.text((x-18,bottom+12), str(int(row.P)), fill="black")
        draw.line(points, fill=(31,119,180), width=4)
        if threshold is not None:
            y = bottom - threshold * (bottom - top)
            for x in range(left, right, 14): draw.line((x,y,min(x+7,right),y), fill=(180,30,30), width=2)
        draw.text((400, 525), "development patients P", fill="black")
        image.save(output / f"learning_curve_{column}.png", format="PNG")
    composition = pd.read_csv(c.RESULT / "composition/patient_state_composition.tsv", sep="\t")
    training = composition.loc[composition.role.eq("training")].pivot(
        index="development_order", columns="global_state_id", values="effective_area_fraction"
    ).sort_index()
    values = np.asarray(training, dtype=np.float64)
    palette = _palette()
    dominant = np.argmax(values, axis=1)
    strength = np.max(values, axis=1)
    raster = np.full((len(training), c.G, 3), 245, dtype=np.uint8)
    for row in range(len(training)):
        for state in range(c.G):
            fraction = min(1.0, values[row,state] * 5.0)
            raster[row,state] = (245 * (1-fraction) + palette[state] * fraction).astype(np.uint8)
    heatmap = Image.fromarray(raster, mode="RGB").resize((800, 712), resample=Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (900, 780), "white"); canvas.paste(heatmap, (70,45))
    draw = ImageDraw.Draw(canvas); draw.text((20,15), "P356 patient state-area composition (rows=patients, columns=G00-G19)", fill="black")
    canvas.save(output / "P356_patient_state_composition_heatmap.png", format="PNG")


def resource_summary() -> dict[str, Any]:
    records = []
    for path in sorted(c.LOG.glob("resource_*_attempt*.json")):
        value = c.load_json(path)
        records.append(value)
    complete = [item for item in records if item.get("status") == "complete"]
    failed = [item for item in records if item.get("status") == "failed"]
    cpu_peaks = []
    rss = []
    for item in records:
        resource = item.get("resource", {})
        rss_value = resource.get("peak_process_tree_rss_bytes")
        if rss_value is not None: rss.append(float(rss_value))
        for pid in resource.get("per_pid_evidence", []):
            if pid.get("cpu_percent_peak") is not None: cpu_peaks.append(float(pid["cpu_percent_peak"]))
    return {
        "schema_version": "contextmotifsurv.v16.V16_2F.resources.1.0.0",
        "run_id": c.RUN_ID, "status": "complete" if not failed else "complete_with_preserved_failed_attempts",
        "attempt_records": len(records), "complete_attempts": len(complete), "failed_attempts": len(failed),
        "failed_attempt_record_paths": [str(item.get("resource_record_path", "")) for item in failed],
        "GPU_used": False, "GPU_count": 0, "maximum_parallel_compute_workers": 1,
        "library_threads": 1, "affinity_CPUs_per_PID": 1,
        "maximum_recorded_PID_CPU_percent": max(cpu_peaks, default=None),
        "CPU200_violations": sum(len(item.get("resource", {}).get("cpu200_violations", [])) for item in records),
        "monitor_errors": sum(len(item.get("resource", {}).get("monitor_errors", [])) for item in records),
        "peak_process_tree_rss_bytes": max(rss, default=None),
        "new_global_main_fits": 5, "new_shared_scaler_PCA_fits": 1,
        "new_WSI_reads": 0, "new_UNI_extractions": 0, "new_local_K50_fits": 0,
    }


def build_run_summary(independent_status: str = "pending") -> dict[str, Any]:
    inputs = c.load_json(c.RESULT / "input_freeze_summary.json")
    shared = c.load_json(c.RESULT / "shared/shared_summary.json")
    evaluation = c.load_json(c.RESULT / "evaluation/evaluation_summary.json")
    assignment = c.load_json(c.RESULT / "assignments/assignment_summary.json")
    diagnostics = c.load_json(c.RESULT / "diagnostics/diagnostics_summary.json")
    resources = resource_summary()
    c.write_json(c.RESULT / "resource_summary.json", resources)
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2F.run_summary.1.0.0",
        "run_id": c.RUN_ID, "status": "complete" if independent_status == "passed" else "automatic_products_complete_verification_pending",
        "input_freeze_complete": inputs["status"] == "complete",
        "shared_scaler_PCA_complete": shared["status"] == "complete",
        "five_seed_global_fits_complete": all(
            (c.RESULT / f"fits/seed{seed:03d}/run_summary.json").exists() for seed in c.SEEDS
        ),
        "new_global_main_fits": 5, "evaluation_complete": evaluation["status"] == "complete",
        "full_assignment_complete": assignment["status"] == "complete",
        "diagnostics_complete": diagnostics["status"] == "complete",
        "independent_verification_status": independent_status,
        "manual_review_status": "not_required_by_user", "ablation_status": "not_run_paused_by_user",
        "training_patients": c.P, "reference_patients": 6, "confirmation_patients_sealed": 6,
        "PCA": c.PCA_DIMENSION, "G": c.G, "seeds": list(c.SEEDS),
        "representative_seed": evaluation["medoid_seed"],
        "eligible_full_development_candidate": evaluation["eligible_full_development_candidate"],
        "scientific_failure_reasons": evaluation["failure_reasons"],
        "scientific_metrics": {key: evaluation[key] for key in (
            "A_seed_mean_pairwise_ARI", "minimum_pairwise_ARI", "silhouette", "C_ref", "Score_pre"
        )},
        "all_five_runs_support_gate": evaluation["all_five_runs_support_gate"],
        "WSI_assignments": assignment["WSI_complete"], "valid_patch_assignments": assignment["valid_patch_assignments"],
        "automatic_spatial_maps": assignment["spatial_maps"],
        "new_shared_development_exposure_patients": inputs["new_shared_exposure_patients"],
        "new_WSI_header_reads": 0, "new_WSI_pixel_reads": 0, "UNI_extractions": 0, "local_K50_fits": 0,
        "GPU_used": False, "resource_status": resources["status"],
        "formal_selected_G": None, "freeze_a_reached": False, "freeze_b_reached": False,
        "analysis_authorized": False, "V16_3_authorized": False, "confirmation_access_authorized": False,
        "unresolved_engineering_blockers": [],
    }
    c.write_json(c.RESULT / "run_summary.json", result)
    _write_report(result)
    return result


def _write_report(summary: dict[str, Any]) -> None:
    evaluation = c.load_json(c.RESULT / "evaluation/evaluation_summary.json")
    learning = pd.read_csv(c.RESULT / "diagnostics/P20_P60_P100_P356_learning_curve.tsv", sep="\t")
    p100 = learning.loc[learning.P.eq(100)].iloc[0]
    p356 = learning.loc[learning.P.eq(c.P)].iloc[0]
    resources = c.load_json(c.RESULT / "resource_summary.json")
    eligible_text = "通过同口径开发候选门" if evaluation["eligible_full_development_candidate"] else "未通过同口径开发候选门"
    report = f"""# V16-2F 全量开发固定方案报告

## 执行结论

固定方案 `P=356 / PCA32 / G20 / seeds=[11,23,37,53,71]` 的全部自动任务完成。仅复用既有缓存，组装了17,800个训练local描述与300个旧参考local描述；新WSI header/pixel读取、UNI提取和K50重拟合均为0。原P100外256名患者在本轮首次进入共享开发拟合，6名参考只评价，6名确认患者全部WSI继续封存。

本轮代表seed为 `{evaluation['medoid_seed']}`（按固定参考五seed平均ARI重新确定，未预指定37）。平均参考ARI为 `{evaluation['A_seed_mean_pairwise_ARI']:.9f}`，最低ARI为 `{evaluation['minimum_pairwise_ARI']:.9f}`，患者加权silhouette为 `{evaluation['silhouette']:.9f}`，`C_ref={evaluation['C_ref']:.9f}`，`Score_pre={evaluation['Score_pre']:.9f}`。结论：**{eligible_text}**；失败项为 `{','.join(evaluation['failure_reasons']) or 'none'}`。支持与ARI阈值未放宽，正式`selected_G`仍为null。

## 与P100/PCA32/G20比较

| 指标 | P100 | P356 | P356-P100 |
|---|---:|---:|---:|
| 平均参考ARI | {p100.A_seed_mean_pairwise_ARI:.6f} | {p356.A_seed_mean_pairwise_ARI:.6f} | {p356.A_seed_mean_pairwise_ARI-p100.A_seed_mean_pairwise_ARI:+.6f} |
| 最低参考ARI | {p100.minimum_pairwise_ARI:.6f} | {p356.minimum_pairwise_ARI:.6f} | {p356.minimum_pairwise_ARI-p100.minimum_pairwise_ARI:+.6f} |
| silhouette | {p100.silhouette:.6f} | {p356.silhouette:.6f} | {p356.silhouette-p100.silhouette:+.6f} |
| C_ref | {p100.C_ref:.6f} | {p356.C_ref:.6f} | {p356.C_ref-p100.C_ref:+.6f} |
| Score_pre | {p100.Score_pre:.6f} | {p356.Score_pre:.6f} | {p356.Score_pre-p100.Score_pre:+.6f} |
| 五seed平均支持状态比例 | {p100.mean_support_state_fraction:.6f} | {p356.mean_support_state_fraction:.6f} | {p356.mean_support_state_fraction-p100.mean_support_state_fraction:+.6f} |
| 五seed平均支持训练面积 | {p100.mean_supported_training_area:.6f} | {p356.mean_supported_training_area:.6f} | {p356.mean_supported_training_area-p100.mean_supported_training_area:+.6f} |

该比较是开发学习曲线，不是独立验证。固定6参考已反复用于评价；训练silhouette、自动空间图或单个seed均不能单独证明泛化或病理准确性。

## 全量分配与诊断

代表模型已为362张WSI的全部 `{summary['valid_patch_assignments']:,}` 个有效patch完成状态分配，输出362份无损parquet、362张缓存网格空间图、患者状态组成、状态患者贡献和支持分布。空间图只显示数值标签与缓存坐标，不读取或显示新H&E，不进行人工评分，也不宣称病理准确率。

患者间/内方差拆解覆盖原始、患者均衡缩放和PCA32，保存`T=B+W`及mean/std投影的`2Cov`项；P20/P60/P100/P356同口径学习曲线与P100差值表均已保存。

## 资源与边界

默认CPU执行，GPU使用为0；新共享scaler/PCA为1次，新G20主fit严格为5次。最大并行计算worker为 `{resources['maximum_parallel_compute_workers']}`，库线程1、每计算PID单CPU affinity；记录的最高PID CPU为 `{resources['maximum_recorded_PID_CPU_percent']}`%，CPU>200%违规 `{resources['CPU200_violations']}`，监控错误 `{resources['monitor_errors']}`。没有恢复5000 patch门或无依据时间、内存、磁盘门。

人工评分状态为`not_required_by_user`，未执行的均值/std消融状态为`not_run_paused_by_user`。未启动V16-3/4、确认访问、bootstrap/shift、细胞、motif或OS分析；Freeze A/B均为false，`analysis_authorized=false`。

## 产物与只读复核

- 运行摘要：`results/{c.RUN_ID}/run_summary.json`
- 五seed评价：`results/{c.RUN_ID}/evaluation/evaluation_summary.json`
- 全量分配清单：`manifests/{c.RUN_ID}/wsi_assignment_manifest.tsv`
- 浏览索引：`results/{c.RUN_ID}/atlas/index.html`
- 独立核验：`logs/{c.RUN_ID}/independent_verification.json`

```bash
V16_2F_VERIFY_MODE=readonly bash scripts/run_python.sh < scripts/v16_2f_full_stdin_bootstrap.py
```
"""
    path = c.ROOT / "reports/V16_2F_FULL_DEVELOPMENT_REPORT.md"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(report, encoding="utf-8")
    os.replace(temporary, path)

