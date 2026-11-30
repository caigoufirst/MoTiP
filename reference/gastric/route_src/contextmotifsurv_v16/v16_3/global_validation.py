"""V16-3 fixed-candidate patient bootstrap and shared global-fit primitives.

This module never selects a model, reads WSI pixels, or starts a worker pool.
Call it only through the stage's resource-controlled, registered dispatcher.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from contextmotifsurv_v16.contracts import canonical_matching, linear_quantile
from contextmotifsurv_v16.v16_1_single_patch.engineering import nearest_centers
from contextmotifsurv_v16.v16_2.pipeline import _canonicalize_svd_rows
from contextmotifsurv_v16.v16_3 import common as c

P0 = 356
D = 1536
PCA_DIMENSION = 32
G = 20
SLOTS = 100
F_INPUT = c.ROOT / "results/v16_2f_full_development_G20_v1/inputs"
BASELINE = c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/fits/seed011"
PATIENT_ORDER = c.ROOT / "manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv"
REFERENCE = c.ROOT / "manifests/v16_2_global_tissue_development_v1/fixed_reference_positions.tsv"
ROLES = c.ROOT / "manifests/v16_0_asset_contract_audit_v1/patient_roles.tsv"
KEY = ["patient_id", "wsi_id", "local_dictionary_version", "local_id"]


def _save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def _save_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs() -> tuple[pd.DataFrame, np.ndarray, list[str], pd.DataFrame]:
    """Read only the already-migrated F data and the fixed role/reference metadata."""
    rows = pd.read_parquet(F_INPUT / "local_cluster_rows.parquet")
    matrix = np.load(F_INPUT / "descriptors_18100x3072.float64.npy", mmap_mode="r", allow_pickle=False)
    order = pd.read_csv(PATIENT_ORDER, sep="\t")
    patients = sorted(order.patient_id.astype(str).tolist())
    reference = pd.read_csv(REFERENCE, sep="\t")
    roles = pd.read_csv(ROLES, sep="\t")
    confirmation = set(roles.loc[roles.role.eq("confirmation"), "patient_id"].astype(str))
    if len(patients) != P0 or len(set(patients)) != P0:
        raise ValueError("invalid fixed P356 development population")
    if len(rows) != 18100 or matrix.shape != (18100, 3072) or matrix.dtype != np.float64:
        raise ValueError("frozen F input dimensions or dtype changed")
    if rows.descriptor_row.astype(int).tolist() != list(range(len(rows))) or rows.duplicated(KEY).any():
        raise ValueError("frozen canonical local keys/order changed")
    if set(rows.loc[rows.role.eq("training"), "patient_id"].astype(str)) != set(patients):
        raise ValueError("role leakage: shared training population differs from P356")
    if len(confirmation) != 6 or confirmation.intersection(rows.patient_id.astype(str)):
        raise ValueError("role leakage: confirmation isolation failed")
    if len(reference) != 52896 or reference.patient_id.nunique() != 6 or reference.patch_id.duplicated().any():
        raise ValueError("fixed reference physical-position denominator changed")
    expected_reference = set(roles.loc[roles.role.eq("old_reference"), "patient_id"].astype(str))
    if set(reference.patient_id.astype(str)) != expected_reference:
        raise ValueError("role leakage: unexpected reference population")
    return rows, matrix, patients, reference


def training_weights(
    rows: pd.DataFrame, multiplicity: Mapping[str, int], patient_order: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical selected row indices and multiplicity/area weights.

    All WSI/local areas of a patient enter that patient's denominator once;
    multiplicities never duplicate rows or count as independent support.
    """
    patients = list(map(str, patient_order))
    if not patients or patients != sorted(set(patients)):
        raise ValueError("patient population must be unique lexicographic IDs")
    if rows.duplicated(KEY).any():
        raise ValueError("duplicate unique local key")
    if not set(rows.role.astype(str)).issubset({"training", "old_reference"}):
        raise ValueError("role leakage: unsupported role in global input")
    training = rows.role.eq("training").to_numpy()
    ids = rows.patient_id.astype(str).to_numpy()
    if set(ids[training]) != set(patients) or set(ids[~training]).intersection(patients):
        raise ValueError("role leakage: training population or reference overlap")
    if set(multiplicity) != set(patients):
        raise ValueError("multiplicity population differs from fixed patients")
    if any(int(v) != v or v < 0 for v in multiplicity.values()) or sum(multiplicity.values()) != len(patients):
        raise ValueError("invalid patient multiplicities")
    area = rows.effective_area_um2.to_numpy(dtype=np.float64)
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("invalid unique-local actual area")
    totals = {p: math.fsum(area[training & (ids == p)]) for p in patients}
    index = np.flatnonzero(training & np.asarray([multiplicity.get(p, 0) > 0 for p in ids]))
    weights = np.asarray([
        (multiplicity[ids[i]] / len(patients)) * area[i] / totals[ids[i]] for i in index
    ], dtype=np.float64)
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("patient bootstrap weights do not sum to one")
    return index, weights


def scaler_and_within_residual(
    frame: pd.DataFrame, x: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Weighted global scaler and *own WSI area normalized* residuals."""
    x = np.asarray(x, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(frame) != len(x) or weights.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("invalid aligned scaler/residual inputs")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("nonpositive or nonfinite fitted weights")
    mean = np.einsum("i,ij->j", weights, x, optimize=False)
    delta = x - mean
    std = np.sqrt(np.einsum("i,ij,ij->j", weights, delta, delta, optimize=False))
    constant = std == 0
    std[constant] = 1.0
    residual = np.empty_like(x)
    area = frame.effective_area_um2.to_numpy(dtype=np.float64)
    maximum_residual = 0.0
    for group in frame.reset_index(drop=True).groupby(["patient_id", "wsi_id"], sort=False).indices.values():
        indices = np.asarray(group, dtype=np.int64)
        q = area[indices] / math.fsum(area[indices])
        wsi_mean = np.einsum("i,ij->j", q, x[indices], optimize=False)
        residual[indices] = (x[indices] - wsi_mean) / std
        maximum_residual = max(maximum_residual, float(np.max(np.abs(
            np.einsum("i,ij->j", q, residual[indices], optimize=False)
        ))))
    return mean, std, residual, np.flatnonzero(constant), maximum_residual


def project(x: np.ndarray, mean: np.ndarray, std: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Global absolute projection; never infer a WSI mean or apply weights."""
    return ((np.asarray(x, dtype=np.float64) - mean) / std) @ basis.T


def training_support(frame: pd.DataFrame, labels: np.ndarray, weights: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    patients = frame.patient_id.astype(str).to_numpy()
    unique = sorted(set(patients))
    records, contributions = [], []
    for state in range(G):
        selected = labels == state
        amount = math.fsum(weights[selected])
        per_patient = []
        for patient in unique:
            take = selected & (patients == patient)
            value = math.fsum(weights[take])
            per_patient.append(value)
            contributions.append({"state_id": state, "patient_id": patient,
                                  "unique_local": int(take.sum()), "weighted_area": value,
                                  "fraction_within_state": value / amount if amount else 0.0})
        patient_count = sum(value > 0 for value in per_patient)
        maximum = max(per_patient, default=0.0) / amount if amount else None
        supported = bool(selected.sum() >= 10 and patient_count >= 72 and maximum is not None and maximum <= 0.35)
        records.append({"state_id": state, "unique_local": int(selected.sum()),
                        "unique_patients": patient_count, "weighted_training_area": amount,
                        "max_single_patient_contribution": maximum, "minimum_patients_fixed_P356": 72,
                        "supported": supported})
    return pd.DataFrame(records), pd.DataFrame(contributions)


def fit_global(
    rows: pd.DataFrame, x: np.ndarray, multiplicity: Mapping[str, int],
    patient_order: Sequence[str], seed: int, output: Path,
) -> dict[str, Any]:
    """One authorized full-SVD32/G20 fit, also used by the two local diagnostics.

    `rows` and `x` retain original descriptor-row order, with replacement local
    dictionaries inserted at their original WSI positions for the two diagnostics.
    Old reference rows are assigned only, never supplied to a fitting operation.
    """
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    output = Path(output)
    if len(patient_order) != P0 or np.shape(x) != (len(rows), D):
        raise ValueError("global fit requires P356 and mean-only1536 inputs")
    if "descriptor_row" in rows and rows.descriptor_row.astype(int).tolist() != list(range(len(rows))):
        raise ValueError("global input must retain canonical descriptor-row order")
    fit_index, weights = training_weights(rows, multiplicity, patient_order)
    frame = rows.iloc[fit_index].reset_index(drop=True)
    fit_x = np.array(x[fit_index, :], dtype=np.float64, copy=True)
    mean, std, residual, constant, maximum_residual = scaler_and_within_residual(frame, fit_x, weights)
    output.mkdir(parents=True, exist_ok=True)
    selected = frame.copy()
    selected["source_descriptor_row"] = fit_index
    selected["patient_multiplicity"] = selected.patient_id.astype(str).map(multiplicity)
    selected["actual_fit_weight"] = weights
    _save_parquet(output / "fit_unique_local_weights.parquet", selected)
    started = time.monotonic()
    with threadpool_limits(limits=1):
        weighted = residual * np.sqrt(weights[:, None])
        u, singular, vt = np.linalg.svd(weighted, full_matrices=False)
        del u, weighted, residual
        vt = _canonicalize_svd_rows(vt, singular)
    svd_seconds = time.monotonic() - started
    rank_threshold = max(fit_x.shape) * np.finfo(np.float64).eps * float(singular[0])
    rank = int(np.count_nonzero(singular > rank_threshold))
    if rank < PCA_DIMENSION:
        raise RuntimeError(f"rank_below_32: rank={rank}")
    basis = np.ascontiguousarray(vt[:PCA_DIMENSION], dtype=np.float64)
    del vt, fit_x
    _save_npy(output / "scaler_mean.float64.npy", mean)
    _save_npy(output / "scaler_std.float64.npy", std)
    _save_npy(output / "pca_basis_32.float64.npy", basis)
    _save_npy(output / "singular_values_within.float64.npy", singular)
    scores = np.empty((len(rows), PCA_DIMENSION), dtype=np.float64)
    with threadpool_limits(limits=1):
        for begin in range(0, len(rows), 256):
            stop = min(begin + 256, len(rows))
            scores[begin:stop] = project(x[begin:stop], mean, std, basis)
        if not np.isfinite(scores).all():
            raise ValueError("critical numerical error: nonfinite assignment projection")
        started = time.monotonic()
        model = KMeans(n_clusters=G, init="k-means++", n_init=20, algorithm="lloyd",
                       max_iter=300, tol=1e-4, random_state=int(seed), copy_x=True)
        model.fit(np.ascontiguousarray(scores[fit_index]), sample_weight=weights)
        kmeans_seconds = time.monotonic() - started
        centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        labels, distances = nearest_centers(scores, centers)
    if np.count_nonzero(np.bincount(labels[fit_index], minlength=G)) != G:
        raise RuntimeError("empty_fitted_global_state")
    support, contributions = training_support(frame, labels[fit_index], weights)
    _save_npy(output / "all_global_centered_scores.float64.npy", scores)
    _save_npy(output / "global_centers_PCA32.float64.npy", centers)
    _save_npy(output / "all_labels.int32.npy", labels)
    _save_npy(output / "all_distances.float64.npy", distances)
    mapped = rows.copy()
    mapped["state_id"] = labels
    mapped["distance_to_center"] = distances
    _save_parquet(output / "local_to_global.parquet", mapped)
    c.write_tsv(output / "training_state_support.tsv", support)
    _save_parquet(output / "training_patient_contributions.parquet", contributions)
    support_fraction = float(support.supported.sum()) / G
    supported_area = math.fsum(support.loc[support.supported, "weighted_training_area"])
    summary = {
        "status": "complete", "fit_success": True, "seed": int(seed), "original_patients": P0,
        "unique_sampled_patients": int(frame.patient_id.nunique()), "unique_fit_local": len(frame),
        "total_multiplicity": int(sum(multiplicity.values())), "fit_weight_total": math.fsum(weights),
        "reference_fit_rows": 0, "confirmation_access": False, "feature_dimension": D,
        "PCA": PCA_DIMENSION, "G": G, "rank": rank, "rank_threshold": rank_threshold,
        "constant_feature_indices": constant.astype(int).tolist(),
        "WSI_residual_area_mean_max_abs": maximum_residual,
        "basis_orthonormal_max_abs": float(np.max(np.abs(basis @ basis.T - np.eye(PCA_DIMENSION)))),
        "PCA_input": "sqrt(w)*(x-own_training_WSI_actual_area_mean)/slot_global_std",
        "assignment_input": "((x-slot_global_mean)/slot_global_std)@basis.T",
        "output_WSI_centering": False, "whiten": False, "extra_L2": False,
        "svd_wall_seconds": svd_seconds, "kmeans_wall_seconds": kmeans_seconds,
        "kmeans_n_init": 20, "kmeans_iterations": int(model.n_iter_), "kmeans_inertia": float(model.inertia_),
        "support_state_fraction": support_fraction, "supported_training_area": supported_area,
        "dictionary_support_pass": bool(support_fraction >= 0.8 and supported_area >= 0.9),
        "output": str(output.relative_to(c.ROOT)) if output.is_relative_to(c.ROOT) else str(output),
    }
    c.write_json(output / "fit_summary.json", summary)
    return summary


def reference_labels(rows: pd.DataFrame, all_labels: np.ndarray, reference: pd.DataFrame) -> np.ndarray:
    ref = rows.loc[rows.role.eq("old_reference"), KEY].copy()
    ref["state_id"] = np.asarray(all_labels)[rows.role.eq("old_reference").to_numpy()]
    source = reference.assign(_fixed_order=np.arange(len(reference), dtype=np.int64))
    joined = source.merge(ref, on=KEY, how="left", sort=False, validate="many_to_one")
    if len(joined) != len(reference) or joined.state_id.isna().any() or not np.array_equal(joined._fixed_order, np.arange(len(reference))):
        raise ValueError("fixed reference assignment missing or reordered physical positions")
    return joined.state_id.to_numpy(dtype=np.int32)


def reference_weights(reference: pd.DataFrame) -> np.ndarray:
    area = reference.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
    patients = reference.patient_id.astype(str).to_numpy()
    unique = sorted(set(patients))
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("invalid fixed reference actual area")
    totals = {p: math.fsum(area[patients == p]) for p in unique}
    return np.asarray([a / totals[p] / len(unique) for a, p in zip(area, patients, strict=True)])


def state_reference_support(labels: np.ndarray, patients: np.ndarray) -> pd.DataFrame:
    output = []
    for state in range(G):
        selected = labels == state
        count, n_patient = int(selected.sum()), len(set(patients[selected]))
        output.append({"state_id": state, "reference_positions": count, "reference_patients": n_patient,
                       "reference_supported": count >= 100 and n_patient >= 2})
    return pd.DataFrame(output)


def freeze_design() -> dict[str, Any]:
    """Freeze actual draws and E before fitting; historical assets stay read-only."""
    completion = c.RESULT / "bootstrap/design_summary.json"
    if completion.exists():
        return _load_json(completion)
    rows, _, patients, reference = load_inputs()
    baseline = reference_labels(rows, np.load(BASELINE / "all_labels.int32.npy", allow_pickle=False), reference)
    weights = reference_weights(reference)
    supports = state_reference_support(baseline, reference.patient_id.astype(str).to_numpy())
    supports["in_fixed_E"] = supports.reference_supported
    supports["patient_balanced_reference_area"] = [math.fsum(weights[baseline == s]) for s in range(G)]
    draws, counts, tasks = [], [], []
    for b in range(SLOTS):
        choices = np.random.RandomState(160300 + b).choice(P0, size=P0, replace=True)
        multiplicities = np.bincount(choices, minlength=P0)
        tasks.append({"slot": b, "slot_id": f"b{b:03d}", "sampling_seed": 160300+b,
                      "kmeans_seed": 170300+b, "draws": P0,
                      "unique_patients": int(np.count_nonzero(multiplicities))})
        draws.extend({"slot": b, "draw_order": i, "lexicographic_patient_index": int(index),
                      "patient_id": patients[int(index)]} for i, index in enumerate(choices))
        counts.extend({"slot": b, "patient_id": patient, "multiplicity": int(multiplicities[i]),
                       "sampling_seed": 160300+b, "kmeans_seed": 170300+b}
                      for i, patient in enumerate(patients))
    c.write_tsv(c.MANIFEST / "patient_order_lexicographic.tsv", pd.DataFrame({"lexicographic_patient_index": range(P0), "patient_id": patients}))
    c.write_tsv(c.MANIFEST / "bootstrap_draws.tsv", pd.DataFrame(draws))
    c.write_tsv(c.MANIFEST / "bootstrap_multiplicity.tsv", pd.DataFrame(counts))
    c.write_tsv(c.MANIFEST / "bootstrap_100_tasks.tsv", pd.DataFrame(tasks))
    c.write_tsv(c.MANIFEST / "fixed_E.tsv", supports)
    _save_npy(c.RESULT / "bootstrap/fixed_reference_seed11_labels.int32.npy", baseline)
    _save_npy(c.RESULT / "bootstrap/fixed_reference_patient_balanced_area.float64.npy", weights)
    summary = {"status": "frozen_before_fit", "slots": SLOTS, "patient_population": P0,
               "draw_rows": len(draws), "multiplicity_rows": len(counts), "reference_positions": len(reference),
               "reference_patients": 6, "E": supports.loc[supports.in_fixed_E, "state_id"].astype(int).tolist(),
               "E_size": int(supports.in_fixed_E.sum()), "E_state_fraction": float(supports.in_fixed_E.sum()/G),
               "E_reference_area": math.fsum(supports.loc[supports.in_fixed_E, "patient_balanced_reference_area"]),
               "canonical_fit_order": "original descriptor_row, unique local key once",
               "sampling_patient_order": "patient_id lexicographic", "candidate_replacement_allowed": False}
    c.write_json(completion, summary)
    return summary


def evaluate_reference(
    baseline: np.ndarray, labels: np.ndarray, reference: pd.DataFrame, E: Sequence[int]
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    from sklearn.metrics import adjusted_rand_score

    left = np.asarray(baseline, dtype=np.int32)
    right = np.asarray(labels, dtype=np.int32)
    if len(left) != len(reference) or len(right) != len(reference):
        raise ValueError("reference full denominator mismatch")
    if np.any((left < 0) | (left >= G) | (right < 0) | (right >= G)):
        raise ValueError("invalid fixed-reference state label")
    patients = reference.patient_id.astype(str).to_numpy()
    weights = reference_weights(reference)
    a_support = state_reference_support(left, patients).set_index("state_id")
    b_support = state_reference_support(right, patients).set_index("state_id")
    fixed_E = sorted(set(map(int, E)))
    if fixed_E != a_support.index[a_support.reference_supported].astype(int).tolist():
        raise ValueError("fixed E differs from baseline reference support")
    counts = np.zeros((G, G), dtype=np.int64)
    area = np.zeros((G, G), dtype=np.float64)
    np.add.at(counts, (left, right), 1)
    np.add.at(area, (left, right), weights)
    union = counts.sum(axis=1)[:, None] + counts.sum(axis=0)[None, :] - counts
    edges = {(a, b) for a in fixed_E for b in range(G)
             if bool(b_support.loc[b, "reference_supported"]) and 2*int(counts[a, b]) >= int(union[a, b])}
    mapping = canonical_matching(range(G), range(G), edges)
    state_records = []
    for a in range(G):
        b = mapping[a]
        reason = ("matched" if b is not None else "support_insufficient" if a not in fixed_E
                  else "one_to_one_conflict" if any(i == a for i, _ in edges) else "overlap_insufficient")
        if a in fixed_E and b is None:
            # Retain the old three classes and separately expose a missing right support.
            unsupported_overlap = any(not bool(b_support.loc[j, "reference_supported"])
                                      and 2*int(counts[a, j]) >= int(union[a, j]) for j in range(G))
        else:
            unsupported_overlap = False
        if unsupported_overlap and reason == "overlap_insufficient":
            reason = "support_insufficient"
        state_records.append({"baseline_state_id": a, "in_fixed_E": a in fixed_E,
                              "matched_state_id": b, "match_status": reason,
                              "right_support_blocks_overlap": unsupported_overlap,
                              "baseline_reference_positions": int(a_support.loc[a, "reference_positions"]),
                              "baseline_reference_patients": int(a_support.loc[a, "reference_patients"]),
                              "matched_reference_positions": int(b_support.loc[b, "reference_positions"]) if b is not None else None,
                              "matched_reference_patients": int(b_support.loc[b, "reference_patients"]) if b is not None else None,
                              "intersection_positions": int(counts[a, b]) if b is not None else 0,
                              "union_positions": int(union[a, b]) if b is not None else None,
                              "position_Jaccard": float(counts[a, b]/union[a, b]) if b is not None else None,
                              "baseline_area": math.fsum(weights[left == a]),
                              "matched_right_area": math.fsum(weights[right == b]) if b is not None else 0.0,
                              "intersection_area": float(area[a, b]) if b is not None else 0.0,
                              "full_denominator_Jaccard_contribution": float(counts[a, b]/union[a, b]) if b is not None else 0.0})
    states = pd.DataFrame(state_records)
    matched = states.match_status.eq("matched")
    e_area = math.fsum(states.loc[states.in_fixed_E, "baseline_area"])
    matched_area = math.fsum(states.loc[matched, "baseline_area"])
    mapped_agreement = math.fsum(states.intersection_area)
    patient_records = []
    inverse = {b: a for a, b in mapping.items() if b is not None}
    aligned = np.asarray([inverse.get(int(b), -1) for b in right])
    actual_area = reference.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
    for patient in sorted(set(patients)):
        selected = patients == patient
        total = math.fsum(actual_area[selected])
        patient_records.append({"patient_id": patient, "role": "old_reference", "positions": int(selected.sum()),
                                "lost_positions": 0, "reference_coverage": 1.0,
                                "ordinary_unweighted_ARI": float(adjusted_rand_score(left[selected], right[selected])),
                                "matched_area_agreement": math.fsum(actual_area[selected & (aligned == left)])/total})
    summary = {"reference_assignment_success": True, "reference_positions": len(reference), "lost_positions": 0,
               "reference_coverage": 1.0, "reference_patient_count": len(set(patients)),
               "ordinary_unweighted_ARI": float(adjusted_rand_score(left, right)),
               "E_size": len(fixed_E), "matched_E_states": int(matched.sum()),
               "r_b": float(matched.sum()/len(fixed_E)) if fixed_E else None,
               "matching_retention_pass": bool(fixed_E and matched.sum()/len(fixed_E) >= 0.8),
               "matched_baseline_area_coverage_all_reference": matched_area,
               "matched_baseline_area_coverage_within_E": matched_area/e_area if e_area else None,
               "matched_right_area_coverage_all_reference": math.fsum(states.loc[matched, "matched_right_area"]),
               "matched_intersection_area_all_reference": mapped_agreement,
               "mean_position_Jaccard_E_unmatched_zero": math.fsum(states.full_denominator_Jaccard_contribution)/len(fixed_E) if fixed_E else None,
               "conditional_position_Jaccard_matched_only": float(states.loc[matched, "position_Jaccard"].mean()) if matched.any() else None,
               "match_objective": "maximum_legal_cardinality_then_lexicographic_right_vector_unmatched_last"}
    return summary, states, pd.DataFrame(patient_records)


def run_bootstrap_slot(b: int, attempt: int = 1) -> dict[str, Any]:
    if b not in range(SLOTS) or attempt < 1:
        raise ValueError("bootstrap slot/attempt out of registered range")
    design = _load_json(c.RESULT / "bootstrap/design_summary.json")
    output = c.RESULT / f"bootstrap/b{b:03d}/attempt{attempt:02d}"
    completion = output / "slot_summary.json"
    if completion.exists():
        return _load_json(completion)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    summary: dict[str, Any] = {"slot": b, "slot_id": f"b{b:03d}", "attempt": attempt,
                              "sampling_seed": 160300+b, "kmeans_seed": 170300+b,
                              "status": "running", "fit_success": False, "reference_assignment_success": False,
                              "r_b": 0.0 if design["E"] else None, "ordinary_unweighted_ARI": None,
                              "dictionary_support_pass": False, "matching_retention_pass": False}
    phase = "input"
    try:
        rows, matrix, patients, reference = load_inputs()
        counts = pd.read_csv(c.MANIFEST / "bootstrap_multiplicity.tsv", sep="\t")
        counts = counts.loc[counts.slot.eq(b)]
        if counts.patient_id.astype(str).tolist() != patients:
            raise ValueError("registered multiplicity patient order changed")
        multiplicity = dict(zip(counts.patient_id.astype(str), counts.multiplicity.astype(int), strict=True))
        expected = np.bincount(np.random.RandomState(160300+b).choice(P0, size=P0, replace=True), minlength=P0)
        if not np.array_equal(counts.multiplicity.to_numpy(dtype=int), expected):
            raise ValueError("registered bootstrap draw changed")
        phase = "fit"
        summary.update(fit_global(rows, matrix[:, :D], multiplicity, patients, 170300+b, output))
        phase = "reference_assignment"
        baseline = np.load(c.RESULT / "bootstrap/fixed_reference_seed11_labels.int32.npy", allow_pickle=False)
        labels = reference_labels(rows, np.load(output / "all_labels.int32.npy", allow_pickle=False), reference)
        _save_npy(output / "reference_labels.int32.npy", labels)
        metrics, states, patient_metrics = evaluate_reference(baseline, labels, reference, design["E"])
        summary.update(metrics)
        c.write_tsv(output / "reference_matching_all20.tsv", states)
        c.write_tsv(output / "reference_patient_metrics.tsv", patient_metrics)
        summary["status"] = "complete"
        summary["spatial_status"] = "pending_separate_fixed6_reconstruction"
    except Exception as exc:
        summary.update({"status": "failed", "failure_phase": phase, "failure_type": type(exc).__name__,
                        "failure_message": str(exc), "r_b": 0.0 if design["E"] else None,
                        "matching_retention_pass": False,
                        "critical_stop_required": "role leakage" in str(exc) or "critical numerical" in str(exc)})
        (output / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    summary["total_wall_seconds"] = time.monotonic()-started
    summary["slot"] = b
    summary["slot_id"] = f"b{b:03d}"
    summary["attempt"] = attempt
    c.write_json(completion, summary)
    c.write_json(output.parent / "slot_summary.json", summary)
    if summary.get("critical_stop_required"):
        raise RuntimeError(f"critical bootstrap error retained at {completion}: {summary.get('failure_message')}")
    return summary


def summarize_bootstrap() -> dict[str, Any]:
    design = _load_json(c.RESULT / "bootstrap/design_summary.json")
    ledger = []
    for b in range(SLOTS):
        path = c.RESULT / f"bootstrap/b{b:03d}/slot_summary.json"
        if path.exists():
            item = _load_json(path)
        else:
            item = {"slot": b, "slot_id": f"b{b:03d}", "status": "not_completed", "fit_success": False,
                    "reference_assignment_success": False, "ordinary_unweighted_ARI": None,
                    "dictionary_support_pass": False, "matching_retention_pass": False,
                    "r_b": 0.0 if design["E"] else None}
        ledger.append(item)
    frame = pd.DataFrame(ledger)
    c.write_tsv(c.RESULT / "bootstrap/100_slot_fit_ledger.tsv", frame)
    ari = [float(item["ordinary_unweighted_ARI"]) for item in ledger
           if item.get("fit_success") and item.get("reference_assignment_success")
           and item.get("ordinary_unweighted_ARI") is not None and math.isfinite(float(item["ordinary_unweighted_ARI"]))]
    median, p10 = linear_quantile(ari, 0.5), linear_quantile(ari, 0.1)
    fit_successes = sum(bool(item.get("fit_success")) for item in ledger)
    support_passes = sum(bool(item.get("dictionary_support_pass")) for item in ledger)
    match_passes = sum(bool(item.get("matching_retention_pass")) for item in ledger)
    conditions = {"fit_success_at_least_95_of_100": fit_successes >= 95,
                  "ARI_median_at_least_0p70": median is not None and median >= 0.70,
                  "ARI_P10_at_least_0p50": p10 is not None and p10 >= 0.50,
                  "support_at_least_80_of_100": support_passes >= 80,
                  "matching_at_least_80_of_100": bool(design["E"]) and match_passes >= 80}
    state_records = []
    for item in ledger:
        b = int(item["slot"])
        match_path = c.RESULT / f"bootstrap/b{b:03d}/attempt{int(item.get('attempt', 1)):02d}/reference_matching_all20.tsv"
        if item.get("status") == "complete" and match_path.exists():
            states = pd.read_csv(match_path, sep="\t")
            for state in states.to_dict("records"):
                state_records.append({"slot": b, "slot_status": item["status"], **state})
        else:
            for state in range(G):
                state_records.append({"slot": b, "slot_status": item["status"], "baseline_state_id": state,
                                      "in_fixed_E": state in design["E"], "matched_state_id": None,
                                      "match_status": "slot_failed_or_incomplete", "intersection_area": 0.0,
                                      "full_denominator_Jaccard_contribution": 0.0})
    all_states = pd.DataFrame(state_records)
    c.write_tsv(c.RESULT / "bootstrap/100x20_reference_matching.tsv", all_states)
    recurrence = []
    for state in range(G):
        part = all_states.loc[all_states.baseline_state_id.eq(state)]
        recurrence.append({"baseline_state_id": state, "in_fixed_E": state in design["E"],
                           "slots_denominator": SLOTS, "matched_slots": int(part.match_status.eq("matched").sum()),
                           "legal_match_rate_all100": float(part.match_status.eq("matched").sum()/SLOTS),
                           "Jaccard_mean_all100_unmatched_zero": math.fsum(part.full_denominator_Jaccard_contribution)/SLOTS,
                           "matched_intersection_area_mean_all100": math.fsum(part.intersection_area)/SLOTS})
    c.write_tsv(c.RESULT / "bootstrap/reference_state_recurrence_fixed100.tsv", pd.DataFrame(recurrence))
    result = {"slots_denominator": SLOTS, "completed_slots": sum(item.get("status") == "complete" for item in ledger),
              "fit_successes": fit_successes, "reference_assignment_successes": sum(bool(item.get("reference_assignment_success")) for item in ledger),
              "ARI_valid_n": len(ari), "ARI_median": median, "ARI_P10": p10,
              "ARI_quantile": "h=(n-1)q linear interpolation over finite successfully assigned fits",
              "support_passes_denominator100": support_passes, "matching_passes_denominator100": match_passes,
              "R_match_denominator100": math.fsum(float(item.get("r_b") or 0) for item in ledger)/SLOTS if design["E"] else None,
              "fixed_E": design["E"], "E_reference_area": design["E_reference_area"],
              "matched_baseline_reference_area_mean_all100_failure_zero": math.fsum(
                  float(item.get("matched_baseline_area_coverage_all_reference") or 0.0)
                  for item in ledger if item.get("status") == "complete")/SLOTS,
              "matched_intersection_reference_area_mean_all100_failure_zero": math.fsum(
                  float(item.get("matched_intersection_area_all_reference") or 0.0)
                  for item in ledger if item.get("status") == "complete")/SLOTS,
              "slot_support_state_fraction_median_successful_fit": linear_quantile(
                  [float(item["support_state_fraction"]) for item in ledger if item.get("fit_success")], .5),
              "slot_supported_training_area_median_successful_fit": linear_quantile(
                  [float(item["supported_training_area"]) for item in ledger if item.get("fit_success")], .5),
              "registered_technical_conditions": conditions, "all_bootstrap_numeric_conditions_pass": all(conditions.values()),
              "spatial_completion_is_separate": True,
              "failures_and_incomplete": [{"slot": item["slot"], "status": item["status"],
                                           "failure_phase": item.get("failure_phase"), "failure_message": item.get("failure_message")}
                                          for item in ledger if item.get("status") != "complete"]}
    c.write_json(c.RESULT / "bootstrap/bootstrap_summary.json", result)
    return result


def targeted_tests() -> dict[str, Any]:
    """Independent small oracles for the changed math, isolation and denominators."""
    checks: dict[str, bool] = {}
    rows = pd.DataFrame([
        ["a", "a1", "d", 0, "training", 1.0], ["a", "a1", "d", 1, "training", 3.0],
        ["a", "a2", "d", 0, "training", 2.0], ["b", "b1", "d", 0, "training", 4.0],
        ["c", "c1", "d", 0, "training", 5.0], ["r", "r1", "d", 0, "old_reference", 900.0],
    ], columns=KEY + ["role", "effective_area_um2"])
    index, weights = training_weights(rows, {"a": 2, "b": 1, "c": 0}, ["a", "b", "c"])
    expected = np.asarray([1/9, 1/3, 2/9, 1/3], dtype=np.float64)
    checks["multiplicity_patient_total_and_multi_WSI_area_denominator"] = bool(np.allclose(weights, expected, rtol=0, atol=1e-15))
    checks["sampled_unique_local_once_and_reference_zero"] = index.tolist() == [0, 1, 2, 3]
    x = np.asarray([[1., 2.], [5., 10.], [20., 3.], [3., 11.]])
    mean, std, residual, _, _ = scaler_and_within_residual(rows.iloc[index], x, weights)
    expanded_x = np.concatenate([x[:3], x[:3], x[3:]])
    expanded_w = np.asarray([1/18, 1/6, 1/9, 1/18, 1/6, 1/9, 1/3])
    oracle_mean = sum((wi*xi for wi, xi in zip(expanded_w, expanded_x, strict=True)), np.zeros(2))
    oracle_std = np.sqrt(sum((wi*(xi-oracle_mean)**2 for wi, xi in zip(expanded_w, expanded_x, strict=True)), np.zeros(2)))
    checks["unique_weight_scaler_equals_explicit_multiplicity_oracle"] = bool(np.allclose(mean, oracle_mean, rtol=1e-14, atol=1e-14) and np.allclose(std, oracle_std, rtol=1e-14, atol=1e-14))
    own_a1 = (x[0] + 3*x[1])/4
    oracle_residual = np.vstack([(x[0]-own_a1)/std, (x[1]-own_a1)/std, np.zeros(2), np.zeros(2)])
    checks["WSI_residual_not_patient_mean_or_multiplicity_scaled_mean"] = bool(np.allclose(residual, oracle_residual, rtol=1e-14, atol=1e-14))
    identity = np.eye(2)
    projected = project(x, mean, std, identity)
    checks["assignment_global_centered_not_WSI_residual"] = bool(np.allclose(projected, (x-oracle_mean)/oracle_std, rtol=1e-14, atol=1e-14) and not np.allclose(projected, residual))
    checks["evaluation_rows_cannot_influence_projection"] = bool(np.array_equal(project(x[[0]], mean, std, identity), project(np.vstack([x[0], [1e9, -1e9]]), mean, std, identity)[[0]]))
    leakage = rows.copy()
    leakage.loc[5, "role"] = "training"
    try:
        training_weights(leakage, {"a": 2, "b": 1, "c": 0}, ["a", "b", "c"])
        checks["reference_training_leak_rejected"] = False
    except ValueError:
        checks["reference_training_leak_rejected"] = True
    duplicated = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    try:
        training_weights(duplicated, {"a": 2, "b": 1, "c": 0}, ["a", "b", "c"])
        checks["duplicate_local_support_rejected"] = False
    except ValueError:
        checks["duplicate_local_support_rejected"] = True
    # Equal singular-value rotations must reproduce the registered projected-
    # coordinate basis, and loading signs must be canonical without an epsilon.
    rotation = np.asarray([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]])
    canonical = _canonicalize_svd_rows(rotation, np.asarray([2.0, 2.0, 1.0]))
    checks["exact_degenerate_subspace_and_SVD_sign_convention"] = bool(np.allclose(canonical, np.eye(3), rtol=0, atol=1e-14))
    # Exhaustive independent permutation enumeration of small graphs checks ties.
    match_ok = True
    possible_edges = list(itertools.product(range(3), repeat=2))
    for bits in range(512):
        edges = {edge for i, edge in enumerate(possible_edges) if bits & (1 << i)}
        candidates = []
        for vector in itertools.product(range(4), repeat=3):
            assigned = [value for value in vector if value < 3]
            if len(assigned) != len(set(assigned)) or any(value < 3 and (i, value) not in edges for i, value in enumerate(vector)):
                continue
            candidates.append((-len(assigned), vector))
        oracle = min(candidates)[1]
        observed = canonical_matching(range(3), range(3), edges)
        if tuple(3 if observed[i] is None else observed[i] for i in range(3)) != oracle:
            match_ok = False
            break
    checks["canonical_matching_independent_exhaustive_oracle"] = match_ok
    rates = [0.8]*79 + [0.0]*21
    checks["fixed_100_denominator_failure_zero_not_success_only"] = math.isclose(math.fsum(rates)/100, 0.632) and sum(v >= 0.8 for v in rates) == 79
    checks["ARI_linear_quantile_empty_and_interpolation"] = linear_quantile([], .5) is None and linear_quantile([0., 0.5, 1.], .1) == 0.1
    return {"all_passed": all(checks.values()), "checks": checks,
            "scope": "synthetic key math and isolation only; no real fit or WSI reads"}
