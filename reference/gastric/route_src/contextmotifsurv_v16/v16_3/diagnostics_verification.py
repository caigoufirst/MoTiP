"""Independent forward verification of the two fixed local-seed global refits.

Only F descriptors, the fixed six cached patch dictionaries and the produced
models are read. No WSI headers/pixels, UNI extraction, SVD or fitting occurs.
"""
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


def _same(left, right) -> bool:
    return bool(np.allclose(left, right, rtol=1e-12, atol=1e-12))


def _check(checks, name, passed, **details):
    checks.append({"check": name, "passed": bool(passed), **details})


def _latest(task: str) -> Path:
    root = c.RESULT / "frontend" / task
    for receipt in sorted(root.glob("attempt*/attempt.json"), reverse=True):
        if _read(receipt).get("status") == "complete":
            return receipt.parent
    raise FileNotFoundError(f"no completed registered diagnostic: {task}")


def exact_integer_area_assignment(area: np.ndarray) -> list[int]:
    """Exact integer Hungarian oracle; the lexical tie is an integer objective.

    IEEE float entries are exact dyadic rationals. Multiplication by their
    common denominator yields integer area, and radix digits make the secondary
    objective strictly smaller than a one-unit change in primary area.
    """
    area = np.asarray(area, dtype=np.float64)
    if area.ndim != 2 or area.shape[0] != area.shape[1] or not np.isfinite(area).all():
        raise ValueError("finite square assignment area required")
    n = len(area)
    ratios = [[float(value).as_integer_ratio() for value in row] for row in area]
    denominator = max(d for row in ratios for _, d in row)
    integer_area = [[a*(denominator//d) for a, d in row] for row in ratios]
    largest = max(value for row in integer_area for value in row)
    radix = n+1
    primary_scale = radix**n
    cost = [[(largest-integer_area[i][j])*primary_scale + j*radix**(n-i-1)
             for j in range(n)] for i in range(n)]
    # Successive shortest augmenting paths with integral primal/dual potentials.
    u, v, column_to_row, predecessor = [[0]*(n+1) for _ in range(4)]
    infinity = (max(value for row in cost for value in row)+1)*(n+1)
    for i in range(1, n+1):
        column_to_row[0] = i
        column = 0
        reduced_min = [infinity]*(n+1)
        used = [False]*(n+1)
        while True:
            used[column] = True
            row = column_to_row[column]
            delta, next_column = infinity, 0
            for j in range(1, n+1):
                if used[j]:
                    continue
                reduced = cost[row-1][j-1]-u[row]-v[j]
                if reduced < reduced_min[j]:
                    reduced_min[j] = reduced
                    predecessor[j] = column
                if reduced_min[j] < delta:
                    delta, next_column = reduced_min[j], j
            for j in range(n+1):
                if used[j]:
                    u[column_to_row[j]] += delta
                    v[j] -= delta
                else:
                    reduced_min[j] -= delta
            column = next_column
            if column_to_row[column] == 0:
                break
        while True:
            prior = predecessor[column]
            column_to_row[column] = column_to_row[prior]
            column = prior
            if column == 0:
                break
    result = [0]*n
    for j in range(1, n+1):
        result[column_to_row[j]-1] = j-1
    return result


def _ari(left: np.ndarray, right: np.ndarray) -> float:
    counts = np.bincount(np.asarray(left, dtype=np.int64)*20+right, minlength=400).reshape(20, 20)
    choose = lambda values: int(np.sum(values*(values-1)//2))
    a, b, intersection = choose(counts.sum(1)), choose(counts.sum(0)), choose(counts)
    pairs = int(counts.sum())*(int(counts.sum())-1)//2
    expected = a*b/pairs if pairs else 0
    denominator = (a+b)/2-expected
    return float((intersection-expected)/denominator) if denominator else 1.0


def verify_diagnostics() -> dict[str, Any]:
    checks, seed_results = [], []
    frozen = c.ROOT / "results/v16_2f_full_development_G20_v1/inputs"
    original = pd.read_parquet(frozen / "local_cluster_rows.parquet")
    descriptor = np.load(frozen / "descriptors_18100x3072.float64.npy", mmap_mode="r", allow_pickle=False)
    baseline = np.load(c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/fits/seed011/all_labels.int32.npy", allow_pickle=False)
    fixed = pd.read_csv(c.MANIFEST / "frontend_fixed_six_mapped_inputs.tsv", sep="\t")
    reference = pd.read_csv(c.ROOT / "manifests/v16_2_global_tissue_development_v1/fixed_reference_positions.tsv", sep="\t")
    train = original.role.eq("training").to_numpy()
    changed_training = set(fixed.loc[fixed.role.eq("training"), "wsi_id"])
    changed_reference = set(fixed.loc[fixed.role.eq("old_reference"), "wsi_id"])
    fixed_wsi = changed_training | changed_reference
    original_totals = original.loc[train].groupby("patient_id").effective_area_um2.sum().to_dict()
    wsi_indices = {str(wsi): np.asarray(indices, dtype=int)
                   for wsi, indices in original.groupby("wsi_id", sort=False).indices.items()}
    _check(checks, "fixed_six_roles_and_P356_population", len(changed_training) == 3 and len(changed_reference) == 3
           and original.loc[train].patient_id.nunique() == 356 and original.loc[train].wsi_id.nunique() == 356)
    # Independent assignment oracle validation on exact tie and non-greedy cases.
    _check(checks, "integer_assignment_oracle_ties_and_global_optimum",
           exact_integer_area_assignment(np.zeros((3, 3))) == [0, 1, 2]
           and exact_integer_area_assignment(np.asarray([[5., 4., 0.], [4., 0., 0.], [0., 0., 3.]])) == [1, 0, 2])
    for seed in (23, 37):
        prefix = f"seed{seed:03d}/"
        output = _latest(f"global_diagnostic/seed{seed:03d}")
        result = _read(output / "diagnostic_summary.json")
        replacement = pd.read_csv(output / "replacement_manifest.tsv", sep="\t")
        saved_rows = pd.read_parquet(output / "fit/local_to_global.parquet")
        fitted = pd.read_parquet(output / "fit/fit_unique_local_weights.parquet")
        _check(checks, prefix+"replacement_manifest_scope_and_roles",
               len(replacement) == 6 and set(replacement.wsi_id) == fixed_wsi
               and set(replacement.loc[replacement.fit_input_replaced, "wsi_id"]) == changed_training
               and set(replacement.loc[replacement.reference_evaluation_dictionary_replaced, "wsi_id"]) == changed_reference
               and set(replacement.local_seed) == {seed})
        expected = original.copy()
        x = np.array(descriptor[:, :1536], dtype=np.float64, copy=True)
        new_patches = {}
        area_conservation = True
        for entry in replacement.itertuples(index=False):
            directory = c.resolve_path(entry.directory)
            local = pd.read_csv(directory / "local_cluster_summary.tsv", sep="\t").sort_values("local_id")
            local_x = np.load(directory / "local_descriptors_3072.float64.npy", allow_pickle=False)
            indices = np.flatnonzero(expected.wsi_id.eq(entry.wsi_id))
            _check(checks, prefix+"local_dictionary50/"+entry.wsi_id,
                   local.local_id.tolist() == list(range(50)) and len(indices) == 50 and local_x.shape == (50, 3072))
            x[indices] = local_x[:, :1536]
            for column in ("local_dictionary_version", "local_key", "effective_area_um2"):
                expected.loc[indices, column] = local[column].to_numpy()
            patches = pd.read_parquet(directory / "all_valid_patch_local_mapping.parquet")
            new_patches[entry.wsi_id] = patches
            area_conservation &= _same(math.fsum(local.effective_area_um2), math.fsum(original.iloc[indices].effective_area_um2))
        untouched_training = train & ~original.wsi_id.isin(changed_training).to_numpy()
        untouched_reference = (~train) & ~original.wsi_id.isin(changed_reference).to_numpy()
        columns = ["descriptor_row", "patient_id", "wsi_id", "role", "local_dictionary_version", "local_id", "local_key", "effective_area_um2"]
        _check(checks, prefix+"353_training_and3_reference_keys_area_unchanged",
               original.loc[untouched_training, "wsi_id"].nunique() == 353
               and saved_rows.loc[untouched_training, columns].equals(original.loc[untouched_training, columns])
               and saved_rows.loc[untouched_reference, columns].equals(original.loc[untouched_reference, columns])
               and np.array_equal(x[untouched_training], descriptor[untouched_training, :1536]))
        string_columns = [column for column in columns if column != "effective_area_um2"]
        _check(checks, prefix+"all_replacement_keys_area_and_training_isolation",
               saved_rows[string_columns].equals(expected[string_columns])
               and _same(saved_rows.effective_area_um2, expected.effective_area_um2)
               and area_conservation and len(fitted) == 17800 and set(fitted.role) == {"training"}
               and fitted.local_key.tolist() == expected.loc[train, "local_key"].tolist()
               and set(fitted.patient_multiplicity) == {1})
        patient_totals = expected.loc[train].groupby("patient_id").effective_area_um2.sum().to_dict()
        weights = np.asarray([a/patient_totals[p]/356 for p, a in
                              zip(expected.loc[train, "patient_id"], expected.loc[train, "effective_area_um2"], strict=True)])
        mean = np.average(x[train], axis=0, weights=weights)
        std = np.sqrt(np.average((x[train]-mean)**2, axis=0, weights=weights))
        std[std == 0] = 1
        saved_mean = np.load(output / "fit/scaler_mean.float64.npy", allow_pickle=False)
        saved_std = np.load(output / "fit/scaler_std.float64.npy", allow_pickle=False)
        basis = np.load(output / "fit/pca_basis_32.float64.npy", allow_pickle=False)
        centers = np.load(output / "fit/global_centers_PCA32.float64.npy", allow_pickle=False)
        labels = np.load(output / "fit/all_labels.int32.npy", allow_pickle=False)
        scores = np.load(output / "fit/all_global_centered_scores.float64.npy", mmap_mode="r", allow_pickle=False)
        _check(checks, prefix+"independent_replaced_mean_only_scaler_weights",
               _same(weights, fitted.actual_fit_weight) and _same(mean, saved_mean) and _same(std, saved_std),
               mean_max_abs=float(np.max(np.abs(mean-saved_mean))), std_max_abs=float(np.max(np.abs(std-saved_std))))
        score_ok, label_ok, maximum_score_error = True, True, 0.0
        for start in range(0, len(x), 512):
            stop = min(start+512, len(x))
            z = ((x[start:stop]-saved_mean)/saved_std)@basis.T
            direct_distances = np.sum((z[:, None, :]-centers[None, :, :])**2, axis=2)
            score_ok &= _same(z, scores[start:stop])
            label_ok &= np.array_equal(direct_distances.argmin(axis=1), labels[start:stop])
            maximum_score_error = max(maximum_score_error, float(np.max(np.abs(z-scores[start:stop]))))
        _check(checks, prefix+"all18100_replaced_forward_projection_and_nearest_labels",
               score_ok and label_ok and basis.shape == (32, 1536) and centers.shape == (20, 32),
               maximum_score_error=maximum_score_error)
        del x
        # Independent groupby compression for the 353 unchanged dictionaries;
        # changed local IDs are joined through each real patch primary key.
        compressed = original.loc[untouched_training, ["patient_id", "effective_area_um2"]].copy()
        compressed["left"] = baseline[untouched_training]
        compressed["right"] = labels[untouched_training]
        compressed["weight"] = [a/original_totals[p]/356 for p, a in
                                zip(compressed.patient_id, compressed.effective_area_um2, strict=True)]
        pairs = [compressed[["left", "right", "weight"]]]
        common_patches_ok = True
        for wsi in sorted(changed_training):
            old_path = c.resolve_path(fixed.loc[fixed.wsi_id.eq(wsi), "patch_local_mapping_path"].iloc[0])
            old = pd.read_parquet(old_path).set_index("patch_id")
            new = new_patches[wsi].set_index("patch_id")
            common_patches_ok &= not old.index.duplicated().any() and not new.index.duplicated().any() and set(old.index) == set(new.index)
            new = new.loc[old.index]
            common_patches_ok &= _same(old.effective_valid_tissue_area_um2, new.effective_valid_tissue_area_um2)
            indices = np.flatnonzero(original.wsi_id.eq(wsi))
            pid = original.iloc[indices[0]].patient_id
            pairs.append(pd.DataFrame({"left": baseline[indices][old.local_id.to_numpy(int)],
                                       "right": labels[indices][new.local_id.to_numpy(int)],
                                       "weight": old.effective_valid_tissue_area_um2.to_numpy(float)/original_totals[pid]/356}))
        pairs = pd.concat(pairs, ignore_index=True)
        reconstructed = np.zeros((20, 20), dtype=np.float64)
        for (a, b), group in pairs.groupby(["left", "right"], sort=True):
            reconstructed[int(a), int(b)] = math.fsum(group.weight)
        saved_area = np.load(output / "training_physical_patch_overlap_area.float64.npy", allow_pickle=False)
        _check(checks, prefix+"independent_training_physical_patch_overlap_area",
               common_patches_ok and _same(reconstructed, saved_area) and _same(reconstructed.sum(), 1),
               maximum_absolute_error=float(np.max(np.abs(reconstructed-saved_area))))
        mapping = exact_integer_area_assignment(saved_area)
        saved_map = pd.read_csv(output / "training_locked_alignment.tsv", sep="\t").sort_values("baseline_state")
        observed_map = [None if pd.isna(v) else int(v) for v in saved_map.new_state]
        oracle_map = [b if saved_area[a, b] > 0 else None for a, b in enumerate(mapping)]
        inverse = {b: a for a, b in enumerate(oracle_map) if b is not None}
        lock = _read(output / "alignment_lock.json")
        objective = math.fsum(saved_area[a, b] for a, b in enumerate(mapping))
        _check(checks, prefix+"exact_integer_optimal_canonical_training_mapping",
               observed_map == oracle_map and len(saved_map) == 20
               and {int(b): int(a) for b, a in lock["mapping"].items()} == inverse
               and lock["reference_used"] is False and _same(objective, result["training_overlap_objective"]),
               independent_exact_objective=objective, unmatched_states=sum(v is None for v in oracle_map))
        expected_reference, baseline_reference = [], []
        for entry in reference.itertuples(index=False):
            indices = wsi_indices[entry.wsi_id]
            baseline_reference.append(baseline[indices][int(entry.local_id)])
        # The changed reference dictionaries use physical patch keys; no local
        # ID correspondence or reference-dependent alignment is introduced.
        reference_lookup = {}
        for wsi in reference.wsi_id.unique():
            indices = wsi_indices[wsi]
            if wsi in new_patches:
                reference_lookup[wsi] = {str(k): int(labels[indices][int(v)])
                                         for k, v in zip(new_patches[wsi].patch_id, new_patches[wsi].local_id, strict=True)}
            else:
                reference_lookup[wsi] = {str(entry.patch_id): int(labels[indices][int(entry.local_id)])
                                         for entry in reference.loc[reference.wsi_id.eq(wsi)].itertuples(index=False)}
        expected_reference = np.asarray([reference_lookup[entry.wsi_id][entry.patch_id]
                                         for entry in reference.itertuples(index=False)], dtype=np.int32)
        baseline_reference = np.asarray(baseline_reference, dtype=np.int32)
        aligned = np.asarray([inverse.get(int(value), -1) for value in expected_reference], dtype=np.int32)
        _check(checks, prefix+"fixed52896_reference_forward_training_lock_no_rematch",
               np.array_equal(expected_reference, np.load(output / "reference_labels.int32.npy", allow_pickle=False))
               and np.array_equal(aligned, np.load(output / "reference_training_aligned_labels.int32.npy", allow_pickle=False))
               and reference.patient_id.nunique() == 6 and len(reference) == 52896
               and result["training_only_matching"] is True)
        patient_agreement = []
        saved_patient = pd.read_csv(output / "reference_patient_metrics.tsv", sep="\t").set_index("patient_id")
        patient_metrics_ok = True
        for patient, group in reference.groupby("patient_id", sort=True):
            index = group.index.to_numpy(int)
            agreement = float(np.average(aligned[index] == baseline_reference[index], weights=group.effective_valid_tissue_area_um2))
            patient_agreement.append(agreement)
            patient_metrics_ok &= _same(agreement, saved_patient.loc[patient, "training_aligned_area_agreement"])
            patient_metrics_ok &= _same(_ari(baseline_reference[index], expected_reference[index]), saved_patient.loc[patient, "ARI"])
        ari = _ari(baseline_reference, expected_reference)
        agreement = math.fsum(patient_agreement)/6
        _check(checks, prefix+"reference_ARIs_and_equal_patient_area_agreement",
               patient_metrics_ok and _same(ari, result["ordinary_unweighted_reference_ARI"])
               and _same(agreement, result["training_aligned_reference_area_agreement"]))
        raw_retained = True
        for wsi in sorted(fixed_wsi):
            patch = pd.read_parquet(output / "patch_labels" / f"{wsi}.parquet")
            indices = np.flatnonzero(original.wsi_id.eq(wsi))
            raw = labels[indices][patch.local_id.to_numpy(int)]
            raw_retained &= np.array_equal(raw, patch.refit_raw_state)
            raw_retained &= np.array_equal([inverse.get(int(value), -1) for value in raw], patch.final_global_state)
            raw_retained &= bool(((patch.refit_raw_state >= 0) & (patch.refit_raw_state < 20)).all())
        support = pd.read_csv(output / "fit/training_state_support.tsv", sep="\t")
        _check(checks, prefix+"all20_states_retained_and_raw_patch_states_preserved",
               raw_retained and set(labels[train]) == set(range(20)) and support.state_id.tolist() == list(range(20)))
        seed_results.append({"seed_local": seed, "seed_global": 11, "reference_positions": len(reference),
                             "independent_reference_ARI": ari, "independent_training_aligned_reference_area_agreement": agreement,
                             "independent_training_overlap_objective": objective, "mapping_matched_states": len(inverse),
                             "all_seed_checks_passed": all(item["passed"] for item in checks if item["check"].startswith(prefix)),
                             "output_dir": str(output)})
    result = {"status": "complete", "all_passed": all(item["passed"] for item in checks),
              "seeds": seed_results, "checks": checks, "new_fits": 0, "new_SVD": 0,
              "new_WSI_header_or_pixel_reads": 0,
              "verification_scope": "two completed local-seed global diagnostics; fixed F means and fixed6 cached patches; exact training-only assignment oracle; independent forward reference replay",
              "spatial_region_construction_audited_elsewhere": True}
    c.write_json(c.RESULT / "verification/global_diagnostics_independent.json", result)
    c.write_tsv(c.RESULT / "verification/global_diagnostics_checks.tsv", pd.DataFrame(checks))
    c.write_tsv(c.RESULT / "verification/global_diagnostics_independent_metrics.tsv", pd.DataFrame(seed_results))
    return result
