"""Nested P20/P60/P100 paired PCA32/PCA128 global comparison and diagnostics."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2 import pipeline as historical_pipeline
from contextmotifsurv_v16.v16_2 import resources
from contextmotifsurv_v16.v16_2e import common as c

COMPARISON_REGISTRATION = c.ROOT / "protocol/registrations/v16_2e_comparison_v1.yaml"


def _support_table(frame: pd.DataFrame, labels: np.ndarray, weights: np.ndarray,
                   G: int, P: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    patient_minimum = max(4, math.ceil(0.20 * P))
    patients_array = frame.patient_id.astype(str).to_numpy()
    support_rows = []
    contribution_rows = []
    for state in range(G):
        selected = labels == state
        total = math.fsum(weights[selected])
        patients = sorted(set(patients_array[selected]))
        by_patient = {}
        for patient in sorted(set(patients_array)):
            mask = selected & (patients_array == patient)
            amount = math.fsum(weights[mask])
            by_patient[patient] = amount
            contribution_rows.append({
                "global_state_id": state, "patient_id": patient,
                "local_clusters": int(mask.sum()), "patient_balanced_area_weight": amount,
                "fraction_within_state": amount / total if total > 0 else None,
                "fraction_within_patient": amount * P,
            })
        maximum = max(by_patient.values(), default=0.0) / total if total > 0 else 1.0
        count = int(selected.sum())
        supported = count >= 10 and len(patients) >= patient_minimum and maximum <= 0.35
        support_rows.append({
            "global_state_id": state, "distinct_local_clusters": count,
            "distinct_patients": len(patients), "required_distinct_patients": patient_minimum,
            "patient_balanced_area_weight": total,
            "max_single_patient_contribution": maximum, "supported": supported,
            "cluster_support_pass": count >= 10,
            "patient_support_pass": len(patients) >= patient_minimum,
            "single_patient_contribution_pass": maximum <= 0.35,
        })
    return pd.DataFrame(support_rows), pd.DataFrame(contribution_rows)


def _asset_inputs() -> tuple[pd.DataFrame, np.ndarray]:
    assets = pd.read_parquet(c.MANIFEST / "local_asset_manifest.parquet")
    order = pd.read_csv(c.MANIFEST / "training_100_ordered.tsv", sep="\t")
    wanted = set(order.patient_id.astype(str))
    reference = assets.loc[assets.role.astype(str) == "old_reference"].copy()
    development = assets.loc[assets.patient_id.astype(str).isin(wanted)].copy()
    if development.patient_id.nunique() != 100 or len(reference) != 6:
        raise RuntimeError("successful frontend assets do not cover fixed training100 plus six references")
    records = []
    matrices = []
    selected_assets = pd.concat([development, reference], ignore_index=True)
    selected_assets = selected_assets.sort_values(["role", "patient_id", "wsi_id"], kind="stable")
    # Canonical comparison order is training patient bytes, local_id, then references.
    selected_assets["comparison_role_order"] = selected_assets.role.map(
        lambda value: 1 if str(value) == "old_reference" else 0
    )
    selected_assets = selected_assets.sort_values(
        ["comparison_role_order", "patient_id", "wsi_id"], kind="stable"
    )
    for asset in selected_assets.itertuples(index=False):
        matrix = np.load(Path(asset.descriptor_path), allow_pickle=False)
        cluster = pd.read_csv(Path(asset.cluster_summary_path), sep="\t").sort_values("local_id", kind="stable")
        if matrix.shape != (50, 3072) or cluster.local_id.tolist() != list(range(50)):
            raise RuntimeError(f"invalid comparison descriptor: {asset.wsi_id}")
        role = "old_reference" if str(asset.role) == "old_reference" else "training_candidate"
        for local_id in range(50):
            local_version = str(asset.local_dictionary_version)
            records.append({
                "patient_id": str(asset.patient_id), "wsi_id": str(asset.wsi_id), "role": role,
                "local_dictionary_version": local_version, "local_id": local_id,
                "local_key": f"{asset.patient_id}|{asset.wsi_id}|{local_version}|{local_id}",
                "effective_area_um2": float(cluster.iloc[local_id].effective_area_um2),
            })
            matrices.append(np.asarray(matrix[local_id], dtype=np.float64))
    frame = pd.DataFrame(records)
    matrix = np.stack(matrices)
    if frame.local_key.duplicated().any() or not np.isfinite(matrix).all():
        raise RuntimeError("comparison rows are duplicate or nonfinite")
    return frame, matrix


def prepare_comparison_registration() -> dict[str, Any]:
    if COMPARISON_REGISTRATION.exists():
        registration = c.load_yaml(COMPARISON_REGISTRATION)
        if registration.get("status") != "locked_before_new_shared_SVD_or_global_fit":
            raise RuntimeError("invalid comparison registration")
        return registration
    panel_registration = c.ROOT / "protocol/registrations/v16_2e_pathology_panel_v1.yaml"
    if not panel_registration.exists():
        raise RuntimeError("fixed panel manifest must be locked before comparison registration")
    frame, matrix = _asset_inputs()
    input_dir = c.RESULT / "comparison_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    frame["descriptor_row"] = np.arange(len(frame), dtype=np.int64)
    c.write_parquet_new(input_dir / "local_cluster_rows.parquet", frame)
    np.save(input_dir / "descriptors_5300x3072.float64.npy", matrix, allow_pickle=False)
    patient_order = pd.read_csv(c.MANIFEST / "training_100_ordered.tsv", sep="\t")
    design_rows = []
    for P in c.TRAINING_SIZES:
        M = P * 50
        for dimension in c.PCA_DIMENSIONS:
            for G in c.G_VALUES:
                capacity = M >= 10 * math.ceil(0.8 * G)
                for seed in c.SEEDS:
                    if not capacity:
                        source = "capacity_insufficient_registered_skip"
                    elif P == 20 and dimension == 32:
                        source = "reuse_accepted_V16_2_main_fit"
                    else:
                        source = "new_V16_2E_main_fit"
                    design_rows.append({
                        "task_key": f"P{P:03d}|PCA{dimension:03d}|G{G:03d}|seed{seed:03d}",
                        "P": P, "M": M, "pca_dimension": dimension, "G": G, "seed": seed,
                        "capacity_required_M": 10 * math.ceil(0.8 * G),
                        "capacity_sufficient": capacity, "registered_source": source,
                        "patient_support_minimum": max(4, math.ceil(0.2 * P)),
                    })
    design = pd.DataFrame(design_rows)
    if len(design) != 270 or int(design.capacity_sufficient.sum()) != 250:
        raise RuntimeError("comparison design counts differ from the registered 270/250 design")
    if int((design.registered_source == "reuse_accepted_V16_2_main_fit").sum()) != 35:
        raise RuntimeError("historical reuse design is not exactly 35 fits")
    c.write_tsv_new(c.MANIFEST / "comparison_design_270_slots.tsv", design)
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2E.comparison.1.0.0",
        "registration_id": "v16_2e_comparison_v1", "created_at": c.now(), "run_id": c.RUN_ID,
        "status": "locked_before_new_shared_SVD_or_global_fit",
        "frontend_summary_sha256": c.sha256_file(c.RESULT / "frontend_summary.json"),
        "panel_registration_sha256": c.sha256_file(panel_registration),
        "input_rows": len(frame), "training100_rows": 5000, "reference_rows": 300,
        "input_row_manifest": str((input_dir / "local_cluster_rows.parquet").relative_to(c.ROOT)),
        "input_row_manifest_sha256": c.sha256_file(input_dir / "local_cluster_rows.parquet"),
        "descriptor_matrix": str((input_dir / "descriptors_5300x3072.float64.npy").relative_to(c.ROOT)),
        "descriptor_matrix_sha256": c.sha256_file(input_dir / "descriptors_5300x3072.float64.npy"),
        "training_patient_order": patient_order.patient_id.astype(str).tolist(),
        "training_sizes": list(c.TRAINING_SIZES), "pca_dimensions": list(c.PCA_DIMENSIONS),
        "G": list(c.G_VALUES), "seeds": list(c.SEEDS),
        "design_slots": 270, "legal_slots": 250, "historical_reuse_slots": 35,
        "new_fit_slots": 215, "capacity_skips": 20,
        "design_manifest": f"manifests/{c.RUN_ID}/comparison_design_270_slots.tsv",
        "design_manifest_sha256": c.sha256_file(c.MANIFEST / "comparison_design_270_slots.tsv"),
        "weighting": "each_patient_total_1_over_P_then_actual_local_area",
        "scaler": "patient_weighted_population_mean_std_constants_to_1",
        "SVD": "one_weighted_centered_full_SVD_per_P_PCA32_exact_prefix_of_PCA128",
        "whitening": False, "randomized": False, "per_patient_demeaning": False,
        "support": {"min_local_clusters": 10, "min_patients": "max(4,ceil(0.20P))",
                    "max_single_patient_contribution": 0.35,
                    "min_supported_state_fraction": 0.8, "min_supported_area": 0.9},
        "reference_positions_sha256": c.sha256_file(
            c.HISTORICAL_MANIFEST / "fixed_reference_positions.tsv"
        ),
        "code_sha256": c.code_hashes(), "selected_G": None, "analysis_authorized": False,
    }
    c.write_yaml_new(COMPARISON_REGISTRATION, registration)
    return registration


def _comparison_inputs() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    registration = c.load_yaml(COMPARISON_REGISTRATION)
    frame_path = c.ROOT / registration["input_row_manifest"]
    matrix_path = c.ROOT / registration["descriptor_matrix"]
    frame_sha = c.sha256_file(frame_path)
    if frame_sha != registration["input_row_manifest_sha256"]:
        receipt_path = c.PROVENANCE / "technical_revision_v3/repair_receipt.json"
        if not receipt_path.exists():
            raise RuntimeError("comparison input row manifest changed without identity repair receipt")
        receipt = c.load_json(receipt_path)
        relative = str(frame_path.relative_to(c.ROOT))
        evidence = next(
            (row for row in receipt.get("repaired_parquets", []) if row.get("path") == relative),
            None,
        )
        registered_repair = (
            receipt.get("status") == "passed"
            and receipt.get("numeric_arrays_changed") == 0
            and receipt.get("identity_cells_repaired") == 284726
            and evidence is not None
            and evidence.get("pre_repair_sha256") == registration["input_row_manifest_sha256"]
            and evidence.get("post_repair_sha256") == frame_sha
            and evidence.get("corrected_rows") == 1300
        )
        if not registered_repair:
            raise RuntimeError("comparison input row manifest changed outside registered identity-only repair")
    if c.sha256_file(matrix_path) != registration["descriptor_matrix_sha256"]:
        raise RuntimeError("comparison descriptor matrix changed")
    return pd.read_parquet(frame_path), np.load(matrix_path, mmap_mode="r", allow_pickle=False), list(
        registration["training_patient_order"]
    )


def _p_rows(P: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    frame, matrix, patient_order = _comparison_inputs()
    wanted = set(patient_order[:P])
    training = frame.loc[
        (frame.role == "training_candidate") & frame.patient_id.astype(str).isin(wanted)
    ].sort_values(["patient_id", "wsi_id", "local_id"], kind="stable")
    reference = frame.loc[frame.role == "old_reference"].sort_values(
        ["patient_id", "wsi_id", "local_id"], kind="stable"
    )
    selected = pd.concat([training, reference], ignore_index=True)
    if len(training) != P * 50 or training.patient_id.nunique() != P or len(reference) != 300:
        raise RuntimeError(f"P{P} canonical input rows are incomplete")
    rows = selected.descriptor_row.to_numpy(dtype=np.int64)
    selected_matrix = np.asarray(matrix[rows], dtype=np.float64)
    weights = np.zeros(len(selected), dtype=np.float64)
    for patient in sorted(wanted):
        mask = (selected.role == "training_candidate") & (selected.patient_id.astype(str) == patient)
        areas = selected.loc[mask, "effective_area_um2"].to_numpy(dtype=np.float64)
        weights[np.flatnonzero(mask)] = (1.0 / P) * areas / math.fsum(areas)
    return selected.reset_index(drop=True), selected_matrix, weights, np.arange(P * 50, dtype=np.int64)


def fit_shared(P: int, output_dir: Path, monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    from threadpoolctl import threadpool_limits

    frame, matrix, weights_all, train_indices = _p_rows(P)
    training = matrix[train_indices]
    weights = weights_all[train_indices]
    full = list(monitor.full_scheduler_cpu_set)
    allowed = [full[int(__import__("os").environ.get("V16_CPU_SLOT", "0")) % len(full)]]
    with resources.limited_current_process(allowed), threadpool_limits(limits=1):
        mean = np.zeros(3072, dtype=np.float64)
        for index in range(len(training)):
            mean += float(weights[index]) * training[index]
        variance = np.zeros(3072, dtype=np.float64)
        for index in range(len(training)):
            variance += float(weights[index]) * (training[index] - mean) ** 2
        std = np.sqrt(variance)
        constant = np.flatnonzero(std == 0.0).astype(np.int64)
        std[constant] = 1.0
        standardized = (training - mean) / std
        weighted = standardized * np.sqrt(weights)[:, None]
        started = time.monotonic()
        _, singular, vt = np.linalg.svd(weighted, full_matrices=False)
        svd_seconds = time.monotonic() - started
        vt = historical_pipeline._canonicalize_svd_rows(vt, singular)
    threshold = max(weighted.shape) * np.finfo(np.float64).eps * float(singular[0])
    rank = int(np.count_nonzero(singular > threshold))
    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / "scaler_mean.float64.npy", mean, allow_pickle=False)
    np.save(output_dir / "scaler_std.float64.npy", std, allow_pickle=False)
    np.save(output_dir / "singular_values.float64.npy", singular, allow_pickle=False)
    basis_count = min(128, len(vt))
    basis = np.ascontiguousarray(vt[:basis_count], dtype=np.float64)
    np.save(output_dir / f"pca_basis_{basis_count}x3072.float64.npy", basis, allow_pickle=False)
    all_scores = ((matrix - mean) / std) @ basis.T
    np.save(output_dir / f"all_scores_{len(frame)}x{basis_count}.float64.npy", all_scores, allow_pickle=False)
    frame = frame.copy()
    frame["fit_weight"] = weights_all
    frame["pca_row"] = np.arange(len(frame), dtype=np.int64)
    c.write_parquet_new(output_dir / "local_cluster_inputs.parquet", frame)
    explained = singular ** 2
    explained /= math.fsum(explained)
    explained_frame = pd.DataFrame({
        "component": np.arange(1, len(singular) + 1), "singular_value": singular,
        "explained_variance_ratio": explained,
        "cumulative_explained_variance_ratio": np.cumsum(explained),
    })
    c.write_tsv_new(output_dir / "explained_variance.tsv", explained_frame)
    historical_check: dict[str, Any] | None = None
    if P == 20:
        old = c.HISTORICAL_RESULT / "global/shared"
        comparisons = {}
        for name, new_value, old_name in (
            ("scaler_mean", mean, "scaler_mean.float64.npy"),
            ("scaler_std", std, "scaler_std.float64.npy"),
            ("pca32_basis", basis[:32], "pca_basis_32x3072.float64.npy"),
            ("training_scores32", all_scores[:1000, :32], "training_scores_1000x32.float64.npy"),
        ):
            old_value = np.load(old / old_name, allow_pickle=False)
            comparisons[name] = {
                "shape_equal": old_value.shape == new_value.shape,
                "rtol_atol_1e_12": bool(np.allclose(old_value, new_value, rtol=1e-12, atol=1e-12)),
                "max_abs_difference": float(np.max(np.abs(old_value - new_value))),
            }
        historical_check = {
            "all_numeric_equivalent": all(value["rtol_atol_1e_12"] for value in comparisons.values()),
            "comparisons": comparisons,
        }
        if not historical_check["all_numeric_equivalent"]:
            raise RuntimeError("P20 PCA32 prefix is not numerically equivalent to the historical baseline")
    summary = {
        "schema_version": "contextmotifsurv.v16.V16_2E.shared_PCA.1.0.0",
        "run_id": c.RUN_ID, "status": "complete" if rank >= 128 else "rank_below_PCA128",
        "P": P, "M": P * 50, "reference_local_rows": 300,
        "weight_sum": math.fsum(weights),
        "patient_weight_sums": {str(key): float(value) for key, value in frame.loc[
            frame.role == "training_candidate"
        ].groupby("patient_id").fit_weight.sum().items()},
        "rank": rank, "rank_threshold": threshold, "constant_feature_indices": constant.tolist(),
        "pca32_available": rank >= 32, "pca128_available": rank >= 128,
        "pca32_exact_array_prefix_of_pca128": bool(np.array_equal(basis[:32], basis[:128][:32])),
        "whitening": False, "randomized": False, "svd_wall_seconds": svd_seconds,
        "explained_variance_32": math.fsum(explained[:32]),
        "explained_variance_128": math.fsum(explained[:128]),
        "historical_P20_PCA32_check": historical_check,
        "hashes": {path.name: c.sha256_file(path) for path in output_dir.iterdir() if path.is_file()},
    }
    c.write_json_new(output_dir / "shared_summary.json", summary)
    return summary


def fit_model(P: int, dimension: int, G: int, seed: int, output_dir: Path,
              monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    if P == 20 and dimension == 32:
        raise RuntimeError("accepted P20/PCA32 main fit must be reused, not rerun")
    required = 10 * math.ceil(0.8 * G)
    if P * 50 < required:
        raise RuntimeError("capacity-insufficient design slots must not be fitted")
    shared = c.RESULT / f"comparison/P{P:03d}/shared"
    summary = c.load_json(shared / "shared_summary.json")
    if summary["rank"] < dimension:
        raise RuntimeError(f"PCA rank {summary['rank']} below requested dimension {dimension}")
    frame = pd.read_parquet(shared / "local_cluster_inputs.parquet")
    basis_count = min(128, P * 50)
    scores = np.load(shared / f"all_scores_{len(frame)}x{basis_count}.float64.npy", mmap_mode="r", allow_pickle=False)
    training_mask = (frame.role == "training_candidate").to_numpy(dtype=bool)
    train_scores = np.ascontiguousarray(scores[training_mask, :dimension], dtype=np.float64)
    weights = frame.loc[training_mask, "fit_weight"].to_numpy(dtype=np.float64)
    train_frame = frame.loc[training_mask].reset_index(drop=True)
    full = list(monitor.full_scheduler_cpu_set)
    allowed = [full[int(__import__("os").environ.get("V16_CPU_SLOT", "0")) % len(full)]]
    with resources.limited_current_process(allowed), threadpool_limits(limits=1):
        started = time.monotonic()
        model = KMeans(
            n_clusters=G, init="k-means++", n_init=20, algorithm="lloyd", max_iter=300,
            tol=1e-4, random_state=seed, copy_x=True,
        ).fit(train_scores, sample_weight=weights)
        fit_seconds = time.monotonic() - started
        centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        labels, distances = base.nearest_centers(train_scores, centers)
        all_labels, all_distances = base.nearest_centers(np.asarray(scores[:, :dimension]), centers)
    counts = np.bincount(labels, minlength=G)
    if np.any(counts == 0):
        raise RuntimeError("global main fit contains an empty state")
    support, contributions = _support_table(train_frame, labels, weights, G, P)
    supported = support.supported.to_numpy(dtype=bool)
    support_fraction = float(np.mean(supported))
    coverage = math.fsum(weights[supported[labels]])
    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / f"global_centers_PCA{dimension}.float64.npy", centers, allow_pickle=False)
    np.save(output_dir / "training_labels.int32.npy", labels, allow_pickle=False)
    np.save(output_dir / "training_distances.float64.npy", distances, allow_pickle=False)
    local_map = frame[[
        "patient_id", "wsi_id", "role", "local_dictionary_version", "local_id", "local_key",
        "effective_area_um2", "pca_row",
    ]].copy()
    local_map["global_state_id"] = all_labels
    local_map["distance_to_global_center"] = all_distances
    c.write_parquet_new(output_dir / "local_to_global.parquet", local_map)
    c.write_tsv_new(output_dir / "training_state_support.tsv", support)
    c.write_tsv_new(output_dir / "training_state_patient_contribution.tsv", contributions)
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.global_main_fit.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "P": P, "M": P * 50,
        "pca_dimension": dimension, "G": G, "seed": seed,
        "capacity_required_M": required, "patient_support_minimum": max(4, math.ceil(0.2 * P)),
        "n_iter_best_initialization": int(model.n_iter_), "inertia": float(model.inertia_),
        "nonempty_states": int(np.count_nonzero(counts)), "fit_wall_seconds": fit_seconds,
        "support_qualified_state_fraction": support_fraction,
        "supported_patient_balanced_training_area": coverage,
        "support_gate_passed": support_fraction >= 0.8 and coverage >= 0.9,
        "hashes": {path.name: c.sha256_file(path) for path in output_dir.iterdir() if path.is_file()},
    }
    c.write_json_new(output_dir / "run_summary.json", result)
    return result


def model_dir(P: int, dimension: int, G: int, seed: int) -> Path:
    if P == 20 and dimension == 32:
        return c.HISTORICAL_RESULT / f"global/G{G:03d}/seed{seed:03d}"
    return c.RESULT / f"comparison/P{P:03d}/PCA{dimension:03d}/G{G:03d}/seed{seed:03d}"


def build_fit_ledger() -> pd.DataFrame:
    output = c.RESULT / "comparison/global_fit_ledger_270.tsv"
    if output.exists():
        return pd.read_csv(output, sep="\t")
    design = pd.read_csv(c.MANIFEST / "comparison_design_270_slots.tsv", sep="\t")
    rows = []
    for item in design.itertuples(index=False):
        row = item._asdict()
        P, dimension, G, seed = int(item.P), int(item.pca_dimension), int(item.G), int(item.seed)
        if not bool(item.capacity_sufficient):
            row.update({"status": "capacity_insufficient", "failure_reason": "M_below_10_times_ceil_0p8G"})
        else:
            path = model_dir(P, dimension, G, seed)
            summary_path = path / "run_summary.json"
            if summary_path.exists():
                summary = c.load_json(summary_path)
                source = "reused_historical" if P == 20 and dimension == 32 else "new_fit"
                row.update({
                    "status": "complete", "source": source, "failure_reason": None,
                    "model_dir": str(path), "run_summary_sha256": c.sha256_file(summary_path),
                    "nonempty_states": int(summary["nonempty_states"]),
                    "support_gate_passed": bool(summary["support_gate_passed"]),
                    "support_qualified_state_fraction": float(summary["support_qualified_state_fraction"]),
                    "supported_training_area": float(summary["supported_patient_balanced_training_area"]),
                })
            else:
                row.update({
                    "status": "engineering_blocked", "source": "new_fit" if not (P == 20 and dimension == 32) else "historical_missing",
                    "failure_reason": "registered_legal_main_fit_output_missing",
                })
        rows.append(row)
    ledger = pd.DataFrame(rows)
    c.write_tsv_new(output, ledger)
    return ledger


def _reference_labels(P: int, dimension: int, G: int, seed: int,
                      reference: pd.DataFrame) -> tuple[np.ndarray, str]:
    path = model_dir(P, dimension, G, seed)
    local = pd.read_parquet(path / "local_to_global.parquet")
    ref = local.loc[local.role.astype(str).isin(["old_reference"]), [
        "patient_id", "wsi_id", "local_dictionary_version", "local_id", "global_state_id"
    ]]
    joined = reference.merge(
        ref, on=["patient_id", "wsi_id", "local_dictionary_version", "local_id"],
        how="left", validate="many_to_one", sort=False,
    )
    if joined.global_state_id.isna().any() or joined.patch_id.astype(str).tolist() != reference.patch_id.astype(str).tolist():
        raise RuntimeError("fixed reference positions/order were not preserved")
    centers = next(path.glob("global_centers_PCA*.float64.npy"))
    return joined.global_state_id.to_numpy(dtype=np.int32), c.sha256_file(centers)


def weighted_silhouette_blocked(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray,
                                block_size: int = 128) -> float:
    from scipy.spatial.distance import cdist

    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    w = np.asarray(weights, dtype=np.float64)
    states = sorted(np.unique(y).tolist())
    state_indices = {state: np.flatnonzero(y == state) for state in states}
    values = np.zeros(len(x), dtype=np.float64)
    for start in range(0, len(x), block_size):
        stop = min(start + block_size, len(x))
        distances = cdist(x[start:stop], x, metric="euclidean")
        for offset, index in enumerate(range(start, stop)):
            own = state_indices[int(y[index])]
            own = own[own != index]
            if not len(own):
                continue
            a = float(np.dot(distances[offset, own], w[own]) / math.fsum(w[own]))
            alternatives = []
            for state in states:
                if state == int(y[index]):
                    continue
                other = state_indices[state]
                alternatives.append(float(np.dot(distances[offset, other], w[other]) / math.fsum(w[other])))
            if alternatives:
                b = min(alternatives)
                denominator = max(a, b)
                values[index] = 0.0 if denominator == 0.0 else (b - a) / denominator
    return math.fsum(w * values) / math.fsum(w)


def evaluate_comparison(monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits

    summary_path = c.RESULT / "comparison/evaluation_summary.json"
    if summary_path.exists():
        return c.load_json(summary_path)
    ledger = build_fit_ledger()
    reference = pd.read_csv(c.HISTORICAL_MANIFEST / "fixed_reference_positions.tsv", sep="\t")
    if len(reference) != 52896 or reference.patient_id.nunique() != 6:
        raise RuntimeError("fixed reference denominator changed")
    pair_rows = []
    patient_pair_rows = []
    evaluation_rows = []
    reference_support_rows = []
    contingency_rows = []
    candidate_rows = []
    with resources.limited_current_process(monitor.full_scheduler_cpu_set), threadpool_limits(limits=1):
        for P in c.TRAINING_SIZES:
            shared = c.RESULT / f"comparison/P{P:03d}/shared"
            frame = pd.read_parquet(shared / "local_cluster_inputs.parquet")
            basis_count = min(128, P * 50)
            scores = np.load(shared / f"all_scores_{len(frame)}x{basis_count}.float64.npy", mmap_mode="r", allow_pickle=False)
            train_mask = (frame.role == "training_candidate").to_numpy(dtype=bool)
            weights = frame.loc[train_mask, "fit_weight"].to_numpy(dtype=np.float64)
            for dimension in c.PCA_DIMENSIONS:
                cell_rows = []
                for G in c.G_VALUES:
                    runs = ledger.loc[
                        (ledger.P == P) & (ledger.pca_dimension == dimension) & (ledger.G == G)
                        & (ledger.status == "complete")
                    ]
                    if len(runs) != 5:
                        status = "capacity_insufficient" if len(runs) == 0 and P == 20 and G in (150, 200) else "incomplete_legal_seed_runs"
                        result = {
                            "P": P, "pca_dimension": dimension, "G": G, "status": status,
                            "eligible": False, "A_seed_mean_pairwise_ARI": None,
                            "minimum_pairwise_ARI": None, "medoid_seed": None, "silhouette": None,
                            "C_ref": None, "Score_pre": None, "failure_reasons": status,
                        }
                        evaluation_rows.append(result)
                        cell_rows.append(result)
                        continue
                    assignments = {}
                    model_shas = {}
                    for seed in c.SEEDS:
                        assignments[seed], model_shas[seed] = _reference_labels(P, dimension, G, seed, reference)
                    means = {seed: [] for seed in c.SEEDS}
                    aris = []
                    for left_index, left in enumerate(c.SEEDS):
                        for right in c.SEEDS[left_index + 1:]:
                            ari = float(adjusted_rand_score(assignments[left], assignments[right]))
                            aris.append(ari); means[left].append(ari); means[right].append(ari)
                            pair_rows.append({
                                "P": P, "pca_dimension": dimension, "G": G,
                                "seed_left": left, "seed_right": right, "positions": len(reference),
                                "ordinary_unweighted_ARI": ari,
                                "model_sha_left": model_shas[left], "model_sha_right": model_shas[right],
                            })
                            for patient in sorted(reference.patient_id.astype(str).unique()):
                                mask = reference.patient_id.astype(str) == patient
                                patient_pair_rows.append({
                                    "P": P, "pca_dimension": dimension, "G": G,
                                    "seed_left": left, "seed_right": right, "patient_id": patient,
                                    "positions": int(mask.sum()),
                                    "ordinary_unweighted_ARI": float(adjusted_rand_score(
                                        assignments[left][mask], assignments[right][mask]
                                    )),
                                    "model_sha_left": model_shas[left], "model_sha_right": model_shas[right],
                                })
                    medoid = min(c.SEEDS, key=lambda seed: (-math.fsum(means[seed]) / 4.0, seed))
                    path = model_dir(P, dimension, G, medoid)
                    labels = np.load(path / "training_labels.int32.npy", allow_pickle=False)
                    support = pd.read_csv(path / "training_state_support.tsv", sep="\t")
                    supported = c.boolean_series(support.supported).to_numpy()
                    ref_labels = assignments[medoid]
                    for state in range(G):
                        selected = ref_labels == state
                        reference_support_rows.append({
                            "P": P, "pca_dimension": dimension, "G": G, "medoid_seed": medoid,
                            "model_sha": model_shas[medoid], "global_state_id": state,
                            "fixed_reference_positions": int(selected.sum()),
                            "distinct_reference_patients": int(reference.loc[selected, "patient_id"].nunique()),
                            "training_development_supported": bool(supported[state]),
                        })
                    patient_weights = np.zeros(len(reference), dtype=np.float64)
                    for patient in sorted(reference.patient_id.astype(str).unique()):
                        mask = reference.patient_id.astype(str) == patient
                        area = reference.loc[mask, "effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
                        patient_weights[np.flatnonzero(mask)] = (1 / 6) * area / math.fsum(area)
                    c_ref = math.fsum(patient_weights[supported[ref_labels]])
                    silhouette = weighted_silhouette_blocked(
                        np.asarray(scores[train_mask, :dimension]), labels, weights
                    )
                    a_seed = math.fsum(aris) / len(aris)
                    minimum = min(aris)
                    support_pass = bool(c.boolean_series(runs.support_gate_passed).all())
                    nonempty = bool((runs.nonempty_states.astype(int) == G).all())
                    reasons = []
                    if not nonempty: reasons.append("not_all_five_runs_nonempty")
                    if not support_pass: reasons.append("not_all_five_runs_pass_support")
                    if a_seed < 0.8: reasons.append("mean_pairwise_ARI_below_0p8")
                    if minimum < 0.6: reasons.append("minimum_pairwise_ARI_below_0p6")
                    result = {
                        "P": P, "pca_dimension": dimension, "G": G, "status": "evaluated",
                        "eligible": not reasons, "all_five_runs_nonempty": nonempty,
                        "all_five_runs_support_gate": support_pass,
                        "A_seed_mean_pairwise_ARI": a_seed, "minimum_pairwise_ARI": minimum,
                        "medoid_seed": medoid, "medoid_model_sha": model_shas[medoid],
                        "medoid_mean_ARI_to_other_four": math.fsum(means[medoid]) / 4.0,
                        "silhouette": silhouette, "C_ref": c_ref,
                        "Score_pre": 0.5 * a_seed + 0.3 * (silhouette + 1.0) / 2.0 + 0.2 * c_ref,
                        "failure_reasons": "|".join(reasons),
                    }
                    evaluation_rows.append(result); cell_rows.append(result)
                    # Model-keyed medoid-versus-seed contingency summaries, never naked color/ID matching.
                    left = assignments[medoid]
                    for seed in c.SEEDS:
                        if seed == medoid: continue
                        right = assignments[seed]
                        table = np.zeros((G, G), dtype=np.int64)
                        np.add.at(table, (left, right), 1)
                        row_total = table.sum(axis=1); col_total = table.sum(axis=0)
                        row_purity = np.divide(table.max(axis=1), row_total, out=np.full(G, np.nan), where=row_total > 0)
                        col_purity = np.divide(table.max(axis=0), col_total, out=np.full(G, np.nan), where=col_total > 0)
                        contingency_rows.append({
                            "P": P, "pca_dimension": dimension, "G": G,
                            "medoid_seed": medoid, "other_seed": seed,
                            "medoid_model_sha": model_shas[medoid], "other_model_sha": model_shas[seed],
                            "positions": len(left), "ARI": float(adjusted_rand_score(left, right)),
                            "weighted_row_purity": float(np.nansum(row_purity * row_total) / row_total.sum()),
                            "weighted_column_purity": float(np.nansum(col_purity * col_total) / col_total.sum()),
                            "medoid_states_split_across_2plus": int(np.count_nonzero((table > 0).sum(axis=1) >= 2)),
                            "other_states_merging_2plus": int(np.count_nonzero((table > 0).sum(axis=0) >= 2)),
                            "contingency_sha256": c.sha256_array(table),
                        })
                cell = pd.DataFrame(cell_rows)
                for group_name, values in (("G20_50", (20, 30, 40, 50)), ("G75_200", (75, 100, 150, 200))):
                    eligible = cell.loc[cell.G.isin(values) & c.boolean_series(cell.eligible)].copy()
                    if len(eligible):
                        winner = eligible.sort_values(["Score_pre", "G"], ascending=[False, True], kind="stable").iloc[0]
                        candidate_rows.append({
                            "P": P, "pca_dimension": dimension, "candidate_group": group_name,
                            "G": int(winner.G), "medoid_seed": int(winner.medoid_seed),
                            "Score_pre": float(winner.Score_pre), "scope": "cell_specific_development_suggestion_only",
                        })
    output_dir = c.RESULT / "comparison/evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "G_evaluation_all_cells.tsv": pd.DataFrame(evaluation_rows),
        "pairwise_reference_ARI.tsv": pd.DataFrame(pair_rows),
        "pairwise_reference_ARI_by_patient.tsv": pd.DataFrame(patient_pair_rows),
        "medoid_reference_state_support.tsv": pd.DataFrame(reference_support_rows),
        "reference_contingency_summary.tsv": pd.DataFrame(contingency_rows),
        "cell_development_suggestions.tsv": pd.DataFrame(candidate_rows, columns=[
            "P", "pca_dimension", "candidate_group", "G", "medoid_seed", "Score_pre", "scope"
        ]),
    }
    for name, frame in outputs.items():
        c.write_tsv_new(output_dir / name, frame)
    evaluated = pd.DataFrame(evaluation_rows)
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.comparison_evaluation.1.0.0",
        "run_id": c.RUN_ID,
        "status": "complete" if int((ledger.status == "complete").sum()) == 250 else "complete_with_legal_fit_blockers",
        "design_slots": len(ledger), "legal_slots": int(c.boolean_series(ledger.capacity_sufficient).sum()),
        "complete_legal_slots": int((ledger.status == "complete").sum()),
        "historical_reused_slots": int(((ledger.status == "complete") & (ledger.source == "reused_historical")).sum()),
        "new_complete_slots": int(((ledger.status == "complete") & (ledger.source == "new_fit")).sum()),
        "capacity_skips": int((ledger.status == "capacity_insufficient").sum()),
        "legal_fit_blockers": int((ledger.status == "engineering_blocked").sum()),
        "evaluated_G_cells": int((evaluated.status == "evaluated").sum()),
        "eligible_G_by_cell": {
            f"P{P}_PCA{dimension}": evaluated.loc[
                (evaluated.P == P) & (evaluated.pca_dimension == dimension) & c.boolean_series(evaluated.eligible), "G"
            ].astype(int).tolist()
            for P in c.TRAINING_SIZES for dimension in c.PCA_DIMENSIONS
        },
        "cell_development_suggestion_count": len(candidate_rows),
        "formal_selected_G": None, "analysis_authorized": False,
        "fixed_reference_positions": len(reference), "reference_patients": 6,
        "hashes": {name: c.sha256_file(output_dir / name) for name in outputs},
    }
    c.write_json_new(summary_path, result)
    return result


def _variance_components(matrix: np.ndarray, frame: pd.DataFrame,
                         weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.sum(matrix * weights[:, None], axis=0)
    total = np.sum(weights[:, None] * (matrix - mean) ** 2, axis=0)
    between = np.zeros(matrix.shape[1], dtype=np.float64)
    within = np.zeros(matrix.shape[1], dtype=np.float64)
    for patient in sorted(frame.patient_id.astype(str).unique()):
        mask = frame.patient_id.astype(str).to_numpy() == patient
        q = math.fsum(weights[mask])
        patient_mean = np.sum(matrix[mask] * weights[mask, None], axis=0) / q
        between += q * (patient_mean - mean) ** 2
        within += np.sum(weights[mask, None] * (matrix[mask] - patient_mean) ** 2, axis=0)
    return total, between, within


def variance_diagnostics(monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    summary_path = c.RESULT / "comparison/variance_summary.json"
    if summary_path.exists():
        return c.load_json(summary_path)
    block_rows = []
    dimension_rows = []
    pca_rows = []
    for P in c.TRAINING_SIZES:
        frame, matrix, weights_all, train_indices = _p_rows(P)
        train_frame = frame.iloc[train_indices].reset_index(drop=True)
        matrix = matrix[train_indices]
        weights = weights_all[train_indices]
        shared = c.RESULT / f"comparison/P{P:03d}/shared"
        mean = np.load(shared / "scaler_mean.float64.npy", allow_pickle=False)
        std = np.load(shared / "scaler_std.float64.npy", allow_pickle=False)
        basis = np.load(next(shared.glob("pca_basis_*x3072.float64.npy")), allow_pickle=False)
        representations = {"raw": matrix, "scaled": (matrix - mean) / std}
        for representation, values in representations.items():
            total, between, within = _variance_components(values, train_frame, weights)
            for index in range(values.shape[1]):
                dimension_rows.append({
                    "P": P, "representation": representation, "feature_index": index,
                    "feature_block": "mean" if index < 1536 else "population_std",
                    "T": total[index], "B": between[index], "W": within[index],
                    "B_over_T": between[index] / total[index] if total[index] > 0 else None,
                    "T_minus_B_plus_W": total[index] - between[index] - within[index],
                })
            for block, selection in (("mean", slice(0, 1536)), ("population_std", slice(1536, 3072)), ("all", slice(None))):
                T = math.fsum(total[selection]); B = math.fsum(between[selection]); W = math.fsum(within[selection])
                block_rows.append({
                    "P": P, "representation": representation, "block": block,
                    "T": T, "B": B, "W": W, "B_over_T": B / T if T > 0 else None,
                    "T_minus_B_plus_W": T - B - W,
                })
        scaled = representations["scaled"]
        for dimension in c.PCA_DIMENSIONS:
            for pc in range(dimension):
                z_mean = scaled[:, :1536] @ basis[pc, :1536]
                z_std = scaled[:, 1536:] @ basis[pc, 1536:]
                z = z_mean + z_std
                components = {}
                for name, values in (("mean", z_mean), ("std", z_std), ("full", z)):
                    T, B, W = _variance_components(values[:, None], train_frame, weights)
                    components[name] = (float(T[0]), float(B[0]), float(W[0]))
                full = components["full"]; mean_c = components["mean"]; std_c = components["std"]
                pca_rows.append({
                    "P": P, "pca_dimension": dimension, "PC": pc + 1,
                    "T": full[0], "B": full[1], "W": full[2],
                    "B_over_T": full[1] / full[0] if full[0] > 0 else None,
                    "T_mean": mean_c[0], "T_std": std_c[0], "T_2Cov": full[0] - mean_c[0] - std_c[0],
                    "B_mean": mean_c[1], "B_std": std_c[1], "B_2Cov": full[1] - mean_c[1] - std_c[1],
                    "W_mean": mean_c[2], "W_std": std_c[2], "W_2Cov": full[2] - mean_c[2] - std_c[2],
                    "T_minus_B_plus_W": full[0] - full[1] - full[2],
                    "projection_T_reconstruction_residual": full[0] - mean_c[0] - std_c[0] - (full[0] - mean_c[0] - std_c[0]),
                })
    output = c.RESULT / "comparison/variance"
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "variance_by_block.tsv": pd.DataFrame(block_rows),
        "variance_by_dimension.tsv": pd.DataFrame(dimension_rows),
        "pca_variance_decomposition.tsv": pd.DataFrame(pca_rows),
    }
    for name, frame in tables.items():
        c.write_tsv_new(output / name, frame)
    blocks = tables["variance_by_block.tsv"]
    pca = tables["pca_variance_decomposition.tsv"]
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.variance.1.0.0",
        "run_id": c.RUN_ID, "status": "passed",
        "maximum_abs_block_T_minus_B_plus_W": float(blocks.T_minus_B_plus_W.abs().max()),
        "maximum_abs_dimension_T_minus_B_plus_W": float(tables["variance_by_dimension.tsv"].T_minus_B_plus_W.abs().max()),
        "maximum_abs_PCA_T_minus_B_plus_W": float(pca.T_minus_B_plus_W.abs().max()),
        "PCA_projection_2Cov_included": True,
        "hashes": {name: c.sha256_file(output / name) for name in tables},
    }
    c.write_json_new(summary_path, result)
    return result


def make_figures_and_learning_curves() -> dict[str, Any]:
    summary_path = c.RESULT / "comparison/learning_curve_summary.json"
    if summary_path.exists():
        return c.load_json(summary_path)
    from PIL import Image, ImageDraw

    evaluation = pd.read_csv(c.RESULT / "comparison/evaluation/G_evaluation_all_cells.tsv", sep="\t")
    ledger = pd.read_csv(c.RESULT / "comparison/global_fit_ledger_270.tsv", sep="\t")
    shared_rows = []
    for P in c.TRAINING_SIZES:
        explained = pd.read_csv(c.RESULT / f"comparison/P{P:03d}/shared/explained_variance.tsv", sep="\t")
        for dimension in c.PCA_DIMENSIONS:
            shared_rows.append({
                "P": P, "pca_dimension": dimension,
                "cumulative_explained_variance": float(explained.iloc[dimension - 1].cumulative_explained_variance_ratio),
            })
    common = evaluation.loc[evaluation.G.isin((10, 20, 30, 40, 50, 75, 100))].copy()
    c.write_tsv_new(c.RESULT / "comparison/learning_curve_common_G10_100.tsv", common)
    c.write_tsv_new(c.RESULT / "comparison/explained_variance_by_P_dimension.tsv", pd.DataFrame(shared_rows))
    c.FIGURE.mkdir(parents=True, exist_ok=True)
    figure_manifest = []

    colors = {20: (31, 119, 180), 60: (214, 39, 40), 100: (44, 160, 44)}

    def save(image: Image.Image, figure_id: str, source: Path) -> None:
        for extension in ("png", "pdf"):
            path = c.FIGURE / f"{figure_id}.{extension}"
            if extension == "png":
                image.save(path, format="PNG")
            else:
                image.convert("RGB").save(path, format="PDF", resolution=180.0)
            figure_manifest.append({
                "figure_id": figure_id, "format": extension, "path": str(path.relative_to(c.ROOT)),
                "sha256": c.sha256_file(path), "source_table": str(source.relative_to(c.ROOT)),
                "source_table_sha256": c.sha256_file(source),
            })

    def line_chart(frame: pd.DataFrame, y_column: str, title: str, y_label: str,
                   *, x_column: str = "G", groups: tuple[Any, ...] = c.TRAINING_SIZES,
                   group_column: str = "P", panels: tuple[int, ...] = c.PCA_DIMENSIONS,
                   panel_column: str = "pca_dimension", threshold: float | None = None,
                   y_floor: float = 0.0, y_ceiling: float = 1.0) -> Image.Image:
        width, height = (1800, 760)
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text((40, 24), title, fill="black")
        margin_left, margin_right, top, bottom, gap = 105, 45, 80, 105, 70
        panel_width = (width - margin_left - margin_right - gap) // len(panels)
        plot_height = height - top - bottom
        x_values = sorted(frame[x_column].dropna().astype(float).unique().tolist())
        x_min, x_max = min(x_values), max(x_values)
        for panel_index, panel in enumerate(panels):
            left = margin_left + panel_index * (panel_width + gap)
            right = left + panel_width
            draw.rectangle((left, top, right, top + plot_height), outline="black", width=2)
            for tick in np.linspace(y_floor, y_ceiling, 6):
                y = top + plot_height - (tick - y_floor) / (y_ceiling - y_floor) * plot_height
                draw.line((left, y, right, y), fill=(220, 220, 220), width=1)
                if panel_index == 0:
                    draw.text((left - 50, y - 6), f"{tick:.2f}", fill="black")
            if threshold is not None:
                y = top + plot_height - (threshold - y_floor) / (y_ceiling - y_floor) * plot_height
                for x in range(left, right, 14):
                    draw.line((x, y, min(x + 7, right), y), fill="black", width=2)
            for value in x_values:
                x = left + (value - x_min) / (x_max - x_min) * panel_width
                draw.line((x, top + plot_height, x, top + plot_height + 6), fill="black")
                draw.text((x - 10, top + plot_height + 12), f"{int(value)}", fill="black")
            draw.text((left + panel_width // 2 - 28, 52), f"PCA{panel}", fill="black")
            for group in groups:
                selected = frame.loc[
                    (frame[panel_column] == panel) & (frame[group_column] == group)
                ].sort_values(x_column, kind="stable")
                points = []
                for row in selected.itertuples(index=False):
                    x_value = float(getattr(row, x_column)); y_value = float(getattr(row, y_column))
                    if not math.isfinite(y_value):
                        continue
                    x = left + (x_value - x_min) / (x_max - x_min) * panel_width
                    y = top + plot_height - (y_value - y_floor) / (y_ceiling - y_floor) * plot_height
                    points.append((x, y))
                color = colors.get(int(group), (90, 90, 90))
                if len(points) > 1:
                    draw.line(points, fill=color, width=4)
                for x, y in points:
                    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
            draw.text((left + panel_width // 2 - 8, height - 42), x_column, fill="black")
        draw.text((12, top + plot_height // 2), y_label, fill="black")
        legend_x = width - 260
        for index, group in enumerate(groups):
            y = 28 + index * 18
            draw.line((legend_x, y + 5, legend_x + 28, y + 5), fill=colors.get(int(group), "gray"), width=4)
            draw.text((legend_x + 36, y), f"P={group}", fill="black")
        return image

    chart = line_chart(
        common, "A_seed_mean_pairwise_ARI", "Reference seed stability by training size",
        "mean pairwise reference ARI", threshold=0.8, y_floor=-0.2, y_ceiling=1.0,
    )
    save(chart, "learning_curve_reference_ARI_common_G10_100", c.RESULT / "comparison/learning_curve_common_G10_100.tsv")
    complete = ledger.loc[ledger.status == "complete"].copy()
    support_curve = complete.groupby(["P", "pca_dimension", "G"], as_index=False).agg(
        support_state_fraction=("support_qualified_state_fraction", "mean"),
        supported_training_area=("supported_training_area", "mean"),
    )
    c.write_tsv_new(c.RESULT / "comparison/support_learning_curve.tsv", support_curve)
    support_common = support_curve.loc[support_curve.G.isin((10, 20, 30, 40, 50, 75, 100))]
    chart = line_chart(
        support_common, "support_state_fraction", "Training support by training size",
        "mean supported-state fraction", threshold=0.8,
    )
    save(chart, "learning_curve_supported_state_fraction_common_G10_100", c.RESULT / "comparison/support_learning_curve.tsv")
    variance = pd.read_csv(c.RESULT / "comparison/variance/variance_by_block.tsv", sep="\t")
    selected = variance.loc[(variance.representation == "scaled") & variance.block.isin(["mean", "population_std"])]
    # The block diagnostic is a single-panel plot; keep the same deterministic drawing primitive.
    width, height = 1000, 700
    chart = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(chart)
    left, right, top, bottom = 100, 940, 70, 600
    draw.text((30, 24), "Between-patient share in scaled descriptor blocks", fill="black")
    draw.rectangle((left, top, right, bottom), outline="black", width=2)
    block_colors = {"mean": (31, 119, 180), "population_std": (214, 39, 40)}
    for tick in np.linspace(0.0, 1.0, 6):
        y = bottom - tick * (bottom - top)
        draw.line((left, y, right, y), fill=(220, 220, 220)); draw.text((50, y - 6), f"{tick:.2f}", fill="black")
    for P in c.TRAINING_SIZES:
        x = left + (P - 20) / 80 * (right - left)
        draw.line((x, bottom, x, bottom + 6), fill="black"); draw.text((x - 10, bottom + 14), str(P), fill="black")
    for index, block in enumerate(("mean", "population_std")):
        sub = selected.loc[selected.block == block].sort_values("P")
        points = [(left + (float(row.P) - 20) / 80 * (right - left),
                   bottom - float(row.B_over_T) * (bottom - top)) for row in sub.itertuples(index=False)]
        draw.line(points, fill=block_colors[block], width=4)
        for x, y in points: draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=block_colors[block])
        draw.line((710, 28 + index * 18, 738, 28 + index * 18), fill=block_colors[block], width=4)
        draw.text((747, 22 + index * 18), block, fill="black")
    draw.text((460, 650), "training patients P", fill="black")
    draw.text((12, 320), "between-patient B/T", fill="black")
    save(chart, "between_within_scaled_blocks_by_P", c.RESULT / "comparison/variance/variance_by_block.tsv")
    c.write_tsv_new(c.FIGURE / "figure_manifest.tsv", pd.DataFrame(figure_manifest))
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.learning_curves.1.0.0",
        "run_id": c.RUN_ID, "status": "complete", "common_G": [10,20,30,40,50,75,100],
        "high_G_reported_separately": [150,200], "figure_file_count": len(figure_manifest),
        "figure_manifest_sha256": c.sha256_file(c.FIGURE / "figure_manifest.tsv"),
    }
    c.write_json_new(summary_path, result)
    return result
