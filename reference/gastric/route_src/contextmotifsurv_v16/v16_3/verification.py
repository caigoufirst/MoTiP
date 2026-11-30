"""Independent, read-only V16-3 output checks; never fits PCA or KMeans."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import common as c


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _same(a, b) -> bool:
    return bool(np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=False))


def _check(records: list[dict], name: str, passed: bool, **details):
    records.append({"check": name, "passed": bool(passed), **details})


def _canonical_scipy(legal: np.ndarray) -> list[int | None]:
    """Independent integer assignment solver plus exact lexicographic fixing."""
    from scipy.optimize import linear_sum_assignment

    def size(left, right):
        if not left or not right:
            return 0
        # Zero-valued dummy assignments make unmatched always feasible.
        score = np.zeros((len(left), len(right) + len(left)), dtype=np.int64)
        score[:, :len(right)] = legal[np.ix_(left, right)].astype(np.int64)
        rr, cc = linear_sum_assignment(score, maximize=True)
        return int(score[rr, cc].sum())

    available = list(range(legal.shape[1]))
    need = size(list(range(legal.shape[0])), available)
    result = []
    for a in range(legal.shape[0]):
        for candidate in [b for b in available if legal[a, b]] + [None]:
            rest = [b for b in available if b != candidate]
            gain = int(candidate is not None)
            if gain + size(list(range(a+1, legal.shape[0])), rest) == need:
                result.append(candidate)
                available = rest
                need -= gain
                break
    return result


def _ari_from_counts(table: np.ndarray) -> float:
    """Adjusted Rand index from integer pair counts, independent of sklearn."""
    counts = np.asarray(table, dtype=np.int64)
    choose2 = lambda a: int(np.sum(a * (a - 1) // 2))
    pairs = int(counts.sum()) * (int(counts.sum()) - 1) // 2
    a, b, joint = choose2(counts.sum(axis=1)), choose2(counts.sum(axis=0)), choose2(counts)
    if pairs == 0:
        return 1.0
    expected = a*b/pairs
    denominator = 0.5*(a+b)-expected
    return (joint-expected)/denominator if denominator != 0 else 1.0


def _reference_expansion(rows: pd.DataFrame, local_labels: np.ndarray, reference: pd.DataFrame) -> np.ndarray:
    key = ["patient_id", "wsi_id", "local_dictionary_version", "local_id"]
    lookup = {tuple(row): int(state) for row, state in zip(rows[key].itertuples(index=False, name=None), local_labels, strict=True)}
    return np.asarray([lookup[tuple(row)] for row in reference[key].itertuples(index=False, name=None)], dtype=np.int32)


def verify_selected_assets(b: int, rows: pd.DataFrame, matrix: np.ndarray,
                           patient_order: list[str], multiplicity: pd.DataFrame) -> list[dict[str, Any]]:
    """Fixed b0/b49/b99 weight/scaler/PCA/projection reload, without fitting."""
    records: list[dict] = []
    summary = _read(c.RESULT / f"bootstrap/b{b:03d}/slot_summary.json")
    output = c.RESULT / f"bootstrap/b{b:03d}/attempt{summary['attempt']:02d}"
    prefix = f"b{b:03d}/"
    if not summary.get("fit_success"):
        _check(records, prefix+"asset_check_evaluable", False, reason="registered slot fit failed; no replacement")
        return records
    training = rows.role.eq("training").to_numpy()
    ids = rows.patient_id.astype(str).to_numpy()
    multiplicity = multiplicity.loc[multiplicity.slot.eq(b)].set_index("patient_id").multiplicity.to_dict()
    source_indices = np.flatnonzero(training & np.asarray([multiplicity.get(p, 0) > 0 for p in ids]))
    frame = rows.iloc[source_indices]
    saved_weight_rows = pd.read_parquet(output / "fit_unique_local_weights.parquet")
    total_area = rows.loc[training].groupby("patient_id").effective_area_um2.sum().to_dict()
    expected_weights = np.asarray([multiplicity[p] / 356 * a / total_area[p]
                                   for p, a in zip(frame.patient_id, frame.effective_area_um2, strict=True)])
    _check(records, prefix+"unique_key_canonical_source_order",
           not saved_weight_rows.local_key.duplicated().any()
           and saved_weight_rows.local_key.tolist() == frame.local_key.tolist()
           and saved_weight_rows.source_descriptor_row.astype(int).tolist() == source_indices.tolist())
    _check(records, prefix+"multiplicity_and_patient_all_WSI_area_weights",
           _same(expected_weights, saved_weight_rows.actual_fit_weight.to_numpy())
           and np.array_equal(saved_weight_rows.patient_multiplicity, [multiplicity[p] for p in frame.patient_id]))
    by_patient = pd.DataFrame({"patient": frame.patient_id.to_numpy(), "weight": expected_weights}).groupby("patient").weight.sum()
    _check(records, prefix+"patient_weight_and_excluded_roles",
           _same(by_patient.to_numpy(), [multiplicity[p]/356 for p in by_patient.index])
           and set(frame.role) == {"training"} and set(frame.patient_id) <= set(patient_order))
    x = np.asarray(matrix[source_indices, :1536], dtype=np.float64)
    mu = np.average(x, axis=0, weights=expected_weights)
    sigma = np.sqrt(np.average((x-mu)**2, axis=0, weights=expected_weights))
    constant = sigma == 0
    sigma[constant] = 1
    mean = np.load(output / "scaler_mean.float64.npy", allow_pickle=False)
    std = np.load(output / "scaler_std.float64.npy", allow_pickle=False)
    basis = np.load(output / "pca_basis_32.float64.npy", allow_pickle=False)
    singular = np.load(output / "singular_values_within.float64.npy", allow_pickle=False)
    _check(records, prefix+"independent_weighted_scaler", _same(mu, mean) and _same(sigma, std),
           mean_max_abs=float(np.max(np.abs(mu-mean))), std_max_abs=float(np.max(np.abs(sigma-std))))
    _check(records, prefix+"basis_orthonormal_and_fixed_dimension",
           basis.shape == (32, 1536) and _same(basis@basis.T, np.eye(32)))
    threshold = max(x.shape)*np.finfo(np.float64).eps*singular[0]
    _check(records, prefix+"rank_and_loading_sign_contract",
           int(np.count_nonzero(singular > threshold)) == summary["rank"] >= 32
           and _same(threshold, summary["rank_threshold"])
           and all(row[np.argmax(np.abs(row))] >= 0 for row in basis))
    residual = np.empty_like(x)
    local_area = frame.effective_area_um2.to_numpy(dtype=np.float64)
    for indices in frame.reset_index(drop=True).groupby(["patient_id", "wsi_id"], sort=False).indices.values():
        indices = np.asarray(indices)
        own_mean = np.average(x[indices], axis=0, weights=local_area[indices])
        residual[indices] = (x[indices]-own_mean)/std
    projected_residual = residual@basis.T
    gram = projected_residual.T@(expected_weights[:, None]*projected_residual)
    _check(records, prefix+"within_WSI_PCA_projected_covariance_matches_exported_singulars",
           _same(gram, np.diag(singular[:32]**2)),
           maximum_covariance_residual=float(np.max(np.abs(gram-np.diag(singular[:32]**2)))))
    del x, residual, projected_residual
    saved_scores = np.load(output / "all_global_centered_scores.float64.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(output / "all_labels.int32.npy", allow_pickle=False)
    distances = np.load(output / "all_distances.float64.npy", allow_pickle=False)
    centers = np.load(output / "global_centers_PCA32.float64.npy", allow_pickle=False)
    scores_ok, labels_ok, distance_ok = True, True, True
    score_error, distance_error, differing_labels = 0.0, 0.0, 0
    for first in range(0, len(rows), 512):
        end = min(first+512, len(rows))
        z = ((np.asarray(matrix[first:end, :1536], dtype=np.float64)-mean)/std)@basis.T
        scores_ok &= _same(z, saved_scores[first:end])
        score_error = max(score_error, float(np.max(np.abs(z-saved_scores[first:end]))))
        # Direct differences avoid the production norm/matrix-product identity.
        norms = np.sqrt(np.sum((z[:, None, :]-centers[None, :, :])**2, axis=2))
        assigned = norms.argmin(axis=1)
        closest = norms[np.arange(end-first), assigned]
        labels_ok &= bool(np.array_equal(assigned, labels[first:end]))
        distance_ok &= _same(closest, distances[first:end])
        differing_labels += int(np.count_nonzero(assigned != labels[first:end]))
        distance_error = max(distance_error, float(np.max(np.abs(closest-distances[first:end]))))
    _check(records, prefix+"global_absolute_projection_all_rows", scores_ok, maximum_absolute_error=score_error)
    _check(records, prefix+"direct_nearest_prototype_all_rows", labels_ok and distance_ok,
           differing_labels=differing_labels, maximum_distance_error=distance_error)
    return records


def verify_global_outputs() -> dict[str, Any]:
    """Audit complete 100-slot denominators and fixed representative output assets."""
    records: list[dict] = []
    base = c.ROOT / "results/v16_2f_full_development_G20_v1/inputs"
    rows = pd.read_parquet(base / "local_cluster_rows.parquet")
    matrix = np.load(base / "descriptors_18100x3072.float64.npy", mmap_mode="r", allow_pickle=False)
    patient_order = pd.read_csv(c.MANIFEST / "patient_order_lexicographic.tsv", sep="\t").patient_id.astype(str).tolist()
    multiplicity = pd.read_csv(c.MANIFEST / "bootstrap_multiplicity.tsv", sep="\t")
    draws = pd.read_csv(c.MANIFEST / "bootstrap_draws.tsv", sep="\t")
    reference = pd.read_csv(c.ROOT / "manifests/v16_2_global_tissue_development_v1/fixed_reference_positions.tsv", sep="\t")
    original_labels = np.load(c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/fits/seed011/all_labels.int32.npy", allow_pickle=False)
    baseline = _reference_expansion(rows, original_labels, reference)
    stored_baseline = np.load(c.RESULT / "bootstrap/fixed_reference_seed11_labels.int32.npy", allow_pickle=False)
    ref_patients = reference.patient_id.astype(str).to_numpy()
    reference_area = reference.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
    sums = reference.groupby("patient_id").effective_valid_tissue_area_um2.sum().to_dict()
    reference_weights = np.asarray([a/sums[p]/6 for a, p in zip(reference_area, ref_patients, strict=True)])
    E = [s for s in range(20) if np.count_nonzero(baseline == s) >= 100 and len(set(ref_patients[baseline == s])) >= 2]
    design = _read(c.RESULT / "bootstrap/design_summary.json")
    _check(records, "fixed_reference_and_E_independent_baseline_expansion",
           np.array_equal(baseline, stored_baseline) and E == design["E"] and len(baseline) == 52896
           and _same(sum(reference_weights[np.isin(baseline, E)]), design["E_reference_area"]))
    _check(records, "preregistered_P356_100slots_lexicographic_population",
           len(patient_order) == 356 and patient_order == sorted(set(patient_order))
           and len(draws) == 35600 and len(multiplicity) == 35600
           and set(draws.slot) == set(range(100)) and set(multiplicity.slot) == set(range(100)))
    draw_ok, missing, critical_failures = True, [], []
    metrics = []
    for b in range(100):
        chosen = np.random.RandomState(160300+b).choice(356, size=356, replace=True)
        drawn = draws.loc[draws.slot.eq(b)].sort_values("draw_order")
        counted = multiplicity.loc[multiplicity.slot.eq(b)]
        draw_ok &= (drawn.patient_id.tolist() == [patient_order[i] for i in chosen]
                    and counted.patient_id.tolist() == patient_order
                    and np.array_equal(counted.multiplicity, np.bincount(chosen, minlength=356)))
        path = c.RESULT / f"bootstrap/b{b:03d}/slot_summary.json"
        if not path.exists():
            missing.append(b)
            metrics.append({"slot": b, "fit_success": False, "reference_success": False, "ARI": None,
                            "r": 0 if E else None, "support_pass": False, "match_pass": False})
            continue
        item = _read(path)
        output = path.parent / f"attempt{int(item['attempt']):02d}"
        _check(records, f"b{b:03d}/registered_seed_and_attempt", item["sampling_seed"] == 160300+b
               and item["kmeans_seed"] == 170300+b and item["slot"] == b and item["attempt"] >= 1)
        if item.get("failure_type") == "ValueError" or item.get("critical_stop_required"):
            critical_failures.append({"slot": b, "failure": item.get("failure_message"),
                                      "action": "stop and inspect input/key/numerical issue before same-configuration recovery"})
        support_pass = False
        if item.get("fit_success"):
            fitted = pd.read_parquet(output / "fit_unique_local_weights.parquet")
            all_labels = np.load(output / "all_labels.int32.npy", allow_pickle=False)
            fitted["state"] = all_labels[fitted.source_descriptor_row.astype(int).to_numpy()]
            patient_area = fitted.groupby(["state", "patient_id"]).actual_fit_weight.sum()
            counts_local = fitted.groupby("state").size()
            counts_patient = fitted.groupby("state").patient_id.nunique()
            state_area = fitted.groupby("state").actual_fit_weight.sum()
            supported, supported_area = [], 0.0
            stored_support = pd.read_csv(output / "training_state_support.tsv", sep="\t").set_index("state_id")
            state_match = True
            for s in range(20):
                count_local, count_patient = int(counts_local.get(s, 0)), int(counts_patient.get(s, 0))
                amount = float(state_area.get(s, 0))
                maximum = float(patient_area.loc[s].max()/amount) if amount else None
                yes = count_local >= 10 and count_patient >= 72 and maximum is not None and maximum <= .35
                supported.append(yes)
                supported_area += amount if yes else 0.0
                record = stored_support.loc[s]
                state_match &= (count_local == record.unique_local and count_patient == record.unique_patients
                                and yes == bool(record.supported) and _same(amount, record.weighted_training_area)
                                and (maximum is None or _same(maximum, record.max_single_patient_contribution)))
            support_pass = sum(supported)/20 >= .8 and supported_area >= .9
            _check(records, f"b{b:03d}/unique_support_fixed72_and_area", state_match
                   and support_pass == bool(item["dictionary_support_pass"])
                   and _same(supported_area, item["supported_training_area"]))
        value = {"slot": b, "fit_success": bool(item.get("fit_success")),
                 "reference_success": bool(item.get("reference_assignment_success")),
                 "ARI": None, "r": 0.0 if E else None, "support_pass": support_pass, "match_pass": False}
        if item.get("status") != "complete":
            _check(records, f"b{b:03d}/failed_slot_retains_fixed_E_zero", item.get("r_b") == (0.0 if E else None))
            metrics.append(value)
            continue
        slot_labels = np.load(output / "reference_labels.int32.npy", allow_pickle=False)
        expanded = _reference_expansion(rows, np.load(output / "all_labels.int32.npy", allow_pickle=False), reference)
        _check(records, f"b{b:03d}/reference_exact_positions_and_assignment", np.array_equal(expanded, slot_labels)
               and len(slot_labels) == 52896 and item["lost_positions"] == 0)
        table = np.bincount(baseline.astype(np.int64)*20+slot_labels, minlength=400).reshape(20, 20)
        ari = _ari_from_counts(table)
        union = table.sum(axis=1)[:, None]+table.sum(axis=0)[None, :]-table
        right_supported = np.asarray([np.count_nonzero(slot_labels == s) >= 100
                                      and len(set(ref_patients[slot_labels == s])) >= 2 for s in range(20)])
        legal = (2*table >= union) & np.isin(np.arange(20), E)[:, None] & right_supported[None, :]
        mapping = _canonical_scipy(legal)
        stored = pd.read_csv(output / "reference_matching_all20.tsv", sep="\t").sort_values("baseline_state_id")
        observed = [None if pd.isna(v) else int(v) for v in stored.matched_state_id]
        matched_count = sum(v is not None for v in mapping)
        rate = matched_count/len(E) if E else None
        coverage = sum(reference_weights[np.isin(baseline, [a for a, v in enumerate(mapping) if v is not None])])
        _check(records, f"b{b:03d}/independent_ARI_and_integer_canonical_matching",
               _same(ari, item["ordinary_unweighted_ARI"]) and mapping == observed
               and _same(rate, item["r_b"]) and _same(coverage, item["matched_baseline_area_coverage_all_reference"]))
        value.update({"ARI": ari, "r": rate, "match_pass": rate is not None and rate >= .8})
        metrics.append(value)
    _check(records, "all100_actual_draws_and_multiplicity_recreated", draw_ok)
    _check(records, "all100_slot_receipts_present", not missing, missing_slots=missing)
    _check(records, "no_unresolved_ValueError_or_critical_failure", not critical_failures, failures=critical_failures)
    for b in (0, 49, 99):
        if b not in missing:
            records.extend(verify_selected_assets(b, rows, matrix, patient_order, multiplicity))
    completed_summary = c.RESULT / "bootstrap/bootstrap_summary.json"
    if completed_summary.exists():
        summary = _read(completed_summary)
        valid_ari = sorted(item["ARI"] for item in metrics if item["fit_success"] and item["reference_success"] and item["ARI"] is not None)
        median = float(np.quantile(valid_ari, .5, method="linear")) if valid_ari else None
        p10 = float(np.quantile(valid_ari, .1, method="linear")) if valid_ari else None
        R = sum(item["r"] or 0 for item in metrics)/100 if E else None
        _check(records, "summary_fixed100_and_successful_ARI_denominators",
               summary["slots_denominator"] == 100 and summary["ARI_valid_n"] == len(valid_ari)
               and _same(summary["ARI_median"], median) and _same(summary["ARI_P10"], p10)
               and _same(summary["R_match_denominator100"], R)
               and summary["support_passes_denominator100"] == sum(item["support_pass"] for item in metrics)
               and summary["matching_passes_denominator100"] == sum(item["match_pass"] for item in metrics))
        full_matching = pd.read_csv(c.RESULT / "bootstrap/100x20_reference_matching.tsv", sep="\t")
        _check(records, "matching_all20_by_fixed100_complete_ledger",
               len(full_matching) == 2000 and not full_matching.duplicated(["slot", "baseline_state_id"]).any()
               and set(full_matching.slot) == set(range(100)) and set(full_matching.baseline_state_id) == set(range(20)))
    else:
        _check(records, "bootstrap_summary_present", False, reason="run summarize_bootstrap before final verification")
    result = {"status": "complete" if not missing else "incomplete", "all_passed": all(record["passed"] for record in records),
              "fixed_asset_slots": [0, 49, 99], "fit_or_SVD_repeats": 0, "new_WSI_reads": 0,
              "checks": records, "critical_failures": critical_failures,
              "scope": "all100 draw/support/reference/matching/denominator audit; fixed3 reload numerical check; spatial audited separately"}
    c.write_json(c.RESULT / "verification/global_output_independent.json", result)
    c.write_tsv(c.RESULT / "verification/global_output_checks.tsv", pd.DataFrame(records))
    c.write_tsv(c.RESULT / "verification/global_metrics_independent.tsv", pd.DataFrame(metrics))
    return result
