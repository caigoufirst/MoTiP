"""Independent, read-only checks of the fixed V16-3 front-end outputs.

No WSI, UNI invocation, KMeans fit, SVD, seed search or historical hashing occurs.
The 12 + 18 task denominators are enumerated explicitly, not discovered by glob.
"""
from __future__ import annotations

import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from . import common as c

OFFSETS = ((56, 0), (0, 56), (56, 56))
FRONTEND = c.RESULT / "frontend"
VERIFY = c.RESULT / "frontend_verification"
BITCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.int64)


def _complete(task: str):
    """Attempts are sequentially allocated; test explicit filenames, no glob."""
    completed, attempts, index = None, [], 1
    while True:
        path = FRONTEND / task / f"attempt{index:03d}" / "attempt.json"
        if not path.is_file():
            break
        value = c.load_json(path)
        attempts.append(value)
        if value["status"] == "complete":
            completed = path.parent
        index += 1
    return completed, attempts


def _nearest(matrix, centers, block=256):
    """SciPy direct coordinate squared differences, independent of norm/dot code."""
    labels = np.empty(len(matrix), dtype=np.int32)
    distances = np.empty(len(matrix), dtype=np.float64)
    for start in range(0, len(matrix), block):
        stop = min(start + block, len(matrix))
        d2 = cdist(np.asarray(matrix[start:stop], dtype=np.float64), centers, metric="sqeuclidean")
        selected = np.argmin(d2, axis=1)
        labels[start:stop] = selected
        distances[start:stop] = np.sqrt(d2[np.arange(stop - start), selected])
    return labels, distances


def _frozen(descriptors):
    shared = c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/shared"
    fit = c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/fits/seed011"
    mean = np.load(shared / "scaler_mean.float64.npy")
    std = np.load(shared / "scaler_std.float64.npy")
    basis = np.load(shared / "pca_basis_32.float64.npy")
    centers = np.load(fit / "global_centers_PCA32.float64.npy")
    scores = np.dot((descriptors[:, :1536] - mean) / std, basis.T)
    return _nearest(scores, centers)[0]


def _fit_checks(path, feature_dir, sample_path):
    mapping = pd.read_parquet(feature_dir / "feature_mapping.parquet").sort_values("feature_row", kind="stable").reset_index(drop=True)
    sample = pd.read_csv(sample_path, sep="\t").sort_values("sample_order", kind="stable")
    matrix = np.load(feature_dir / "x112_l2.float64.npy", mmap_mode="r")
    centers = np.load(path / "local_centers_1536.float64.npy")
    labels = np.load(path / "all_valid_labels.int32.npy")
    distances = np.load(path / "all_valid_distances.float64.npy")
    descriptors = np.load(path / "local_descriptors_3072.float64.npy")
    saved_mean = np.load(path / "local_mean_1536.float64.npy")
    global_local = np.load(path / "local_to_frozen_global.int32.npy")
    global_patch = np.load(path / "all_valid_global_labels.int32.npy")
    patch = pd.read_parquet(path / "all_valid_patch_local_mapping.parquet")
    cluster = pd.read_csv(path / "local_cluster_summary.tsv", sep="\t").sort_values("local_id")
    fit_rows = sample.feature_row.to_numpy(dtype=np.int64)
    expected_fit = np.arange(len(mapping), dtype=np.int64)
    if len(mapping) > 20000:
        expected_fit = np.sort(np.random.RandomState(11).choice(len(mapping), 20000, replace=False))
    checks = {"shape_dtype": matrix.shape == (len(mapping), 1536) and matrix.dtype == np.float64
              and centers.shape == (50, 1536) and descriptors.shape == (50, 3072),
              "canonical_feature_rows": mapping.feature_row.tolist() == list(range(len(mapping))),
              "sample_keys_exact": np.array_equal(mapping.iloc[fit_rows].patch_id, sample.patch_id),
              "original_sample_rule": np.array_equal(fit_rows, expected_fit),
              "patch_keys_exact": np.array_equal(mapping.patch_id, patch.patch_id),
              "patch_labels_exact": np.array_equal(labels, patch.local_id),
              "all_50_clusters": np.array_equal(np.unique(labels), np.arange(50)),
              "cluster_canonical_ids": np.array_equal(cluster.local_id, np.arange(50))}
    reproduced_labels, reproduced_distances = _nearest(matrix, centers)
    checks["all_nearest_labels_exact"] = np.array_equal(reproduced_labels, labels)
    checks["nearest_distances_1e_12"] = np.allclose(reproduced_distances, distances, rtol=1e-12, atol=1e-12)
    areas = mapping.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
    means, deviations, local_areas, counts = [], [], [], []
    for index in range(50):
        select = labels == index
        x, a = np.asarray(matrix[select]), areas[select]
        mu = np.average(x, axis=0, weights=a)
        means.append(mu)
        deviations.append(np.sqrt(np.average((x - mu) ** 2, axis=0, weights=a)))
        local_areas.append(math.fsum(a))
        counts.append(int(select.sum()))
    means, deviations = np.asarray(means), np.asarray(deviations)
    checks.update(all_member_mean_1e_12=np.allclose(descriptors[:, :1536], means, rtol=1e-12, atol=1e-12),
                  all_member_population_std_1e_12=np.allclose(descriptors[:, 1536:], deviations, rtol=1e-12, atol=1e-12),
                  mean_cache_exact=np.array_equal(saved_mean, descriptors[:, :1536]),
                  member_counts_exact=np.array_equal(counts, cluster.member_count),
                  cluster_areas_exact=np.array_equal(local_areas, cluster.effective_area_um2),
                  all_area_conserved=math.fsum(local_areas) == math.fsum(areas),
                  patch_areas_exact=np.array_equal(areas, patch.effective_valid_tissue_area_um2))
    global_reproduced = _frozen(descriptors)
    checks.update(frozen_global_local_labels_exact=np.array_equal(global_reproduced, global_local),
                  frozen_global_patch_labels_exact=np.array_equal(global_local[labels], global_patch),
                  patch_saved_global_labels_exact=np.array_equal(global_patch, patch.final_global_state))
    return {"checks": {k: bool(v) for k, v in checks.items()}, "positions": len(mapping),
            "sample_positions": len(sample), "effective_area_um2": math.fsum(areas),
            "mean_max_abs_error": float(np.max(np.abs(descriptors[:, :1536] - means))),
            "std_max_abs_error": float(np.max(np.abs(descriptors[:, 1536:] - deviations))),
            "distance_max_abs_error": float(np.max(np.abs(reproduced_distances - distances)))}, mapping, global_patch


def _shift_checks(acquisition, feature_dir, offset, full_rgb):
    raster = c.load_json(acquisition / "support_raster.json")
    full = pd.read_parquet(acquisition / "full_grid_core_only_patch_manifest.parquet")
    valid = pd.read_parquet(acquisition / "valid_patch_manifest.parquet")
    feature = pd.read_parquet(feature_dir / "feature_mapping.parquet")
    packed = np.load(acquisition / "effective_core_support_global_0p5um.packbits.npy", mmap_mode="r")
    raw_packed = np.load(acquisition / "raw_core_support_global_0p5um.packbits.npy", mmap_mode="r")
    raw = np.load(feature_dir / "z112.float32.npy", mmap_mode="r")
    normalized = np.load(feature_dir / "x112_l2.float64.npy", mmap_mode="r")
    nrows, ncols = np.array(raster["unpacked_shape"]) // 224
    checks = {"origin_exact": raster["origin_um"] == list(offset),
              "pixel_size_half_um": raster["pixel_size_um"] == [.5, .5],
              "packed_shape": list(packed.shape) == raster["packed_shape"],
              "complete_nominal_grid": len(full) == nrows * ncols and not full.patch_id.duplicated().any(),
              "valid_keys_from_complete_QC": np.array_equal(full.loc[full.qc_pass].patch_id, valid.patch_id),
              "feature_keys_from_RGB_rows": np.array_equal(feature.patch_id, valid.patch_id)
              and np.array_equal(feature.feature_row, np.arange(len(valid))),
              "RGB_bytes_complete": (acquisition / "valid_rgb.uint8.bin").stat().st_size == len(valid) * 224 * 224 * 3,
              "raw_feature_shape_dtype": raw.shape == (len(valid), 1536) and raw.dtype == np.float32,
              "normal_feature_shape_dtype": normalized.shape == (len(valid), 1536) and normalized.dtype == np.float64,
              "half_open_bounds": raster["half_open_bounds_um"] == [offset[0], offset[1], offset[0] + int(ncols) * 112, offset[1] + int(nrows) * 112]}
    area_bad, raw_area_bad = 0, 0
    for item in full.itertuples(index=False):
        i, j = int(item.global_grid_row), int(item.global_grid_column)
        block = packed[i * 224:(i + 1) * 224, j * 28:(j + 1) * 28]
        raw_block = raw_packed[i * 224:(i + 1) * 224, j * 28:(j + 1) * 28]
        area_bad += int(BITCOUNT[block].sum() * .25 != item.effective_valid_tissue_area_um2)
        raw_area_bad += int(BITCOUNT[raw_block].sum() * .25 != item.actual_valid_tissue_area_um2)
    checks["all_effective_support_areas_exact"] = area_bad == 0
    checks["all_raw_support_areas_exact"] = raw_area_bad == 0
    normal_max_error, norm_max_error = 0., 0.
    finite = True
    for start in range(0, len(raw), 512):
        source = np.array(raw[start:start + 512], dtype=np.float64)
        norms = np.sqrt(np.sum(source * source, axis=1))
        expected = source / norms[:, None]
        saved = normalized[start:start + 512]
        normal_max_error = max(normal_max_error, float(np.max(np.abs(expected - saved))))
        norm_max_error = max(norm_max_error, float(np.max(np.abs(np.linalg.norm(saved, axis=1) - 1))))
        finite = finite and bool(np.isfinite(source).all() and np.isfinite(saved).all() and (norms > 0).all())
    checks["all_raw_to_L2_1e_12"] = finite and normal_max_error <= 1e-12
    checks["all_unit_norms_1e_12"] = norm_max_error <= 1e-12
    # Full RGB verification is deliberately independent of the production mask function.
    rgb = np.memmap(acquisition / "valid_rgb.uint8.bin", mode="r", dtype=np.uint8, shape=(len(valid), 224, 224, 3))
    selected = np.arange(len(valid)) if full_rgb else np.unique([0, len(valid) // 2, len(valid) - 1])
    mismatches = 0
    for row_index in selected:
        values = rgb[row_index].astype(np.float32)
        hi, lo = values.max(axis=2), values.min(axis=2)
        brightness = values.mean(axis=2)
        mask = (brightness < 242) & (((hi - lo) / np.maximum(hi, 1) > .045) | (brightness < 205)) & (brightness > 15)
        item = valid.iloc[int(row_index)]
        i, j = int(item.global_grid_row), int(item.global_grid_column)
        saved = packed[i * 224:(i + 1) * 224, j * 28:(j + 1) * 28]
        mismatches += int(not np.array_equal(np.packbits(mask, axis=1, bitorder="little"), saved))
    checks["RGB_rows_independent_support_exact"] = mismatches == 0
    return {"checks": {k: bool(v) for k, v in checks.items()}, "nominal_positions": len(full),
            "valid_positions": len(valid), "RGB_rows_verified": len(selected), "RGB_all_rows": bool(full_rgb),
            "normalization_max_abs_error": normal_max_error, "norm_max_abs_error": norm_max_error,
            "effective_area_mismatches": area_bad, "raw_area_mismatches": raw_area_bad}


def verify_frontend_outputs(include_local: bool = True, include_shifts: bool = True,
                            full_rgb: bool = True):
    """Enumerate all registered tasks, saving missing/failed entries explicitly."""
    c.assert_authorized()
    VERIFY.mkdir(parents=True, exist_ok=True)
    call = VERIFY / f"verification_{time.time_ns()}_{os.getpid()}"
    call.mkdir()
    fixed = pd.read_csv(c.MANIFEST / "frontend_fixed_six_mapped_inputs.tsv", sep="\t")
    tasks, details, local_results = [], [], []
    if include_local:
        tasks.extend(("local", row, seed, None) for row in fixed.to_dict("records") for seed in (23, 37))
    if include_shifts:
        tasks.extend(("shift", row, 11, offset) for row in fixed.to_dict("records") for offset in OFFSETS)
    for kind, row, seed, offset in tasks:
        key = f"seed{seed:03d}" if kind == "local" else f"dx{offset[0]:03d}_dy{offset[1]:03d}"
        task = f"{'local_seed' if kind == 'local' else 'local_shift'}/{row['wsi_id']}/{key}"
        path, attempts = _complete(task)
        record = {"kind": kind, "wsi_id": row["wsi_id"], "patient_id": row["patient_id"],
                  "role": row["role"], "local_seed": seed, "offset_um": offset, "task": task,
                  "status": "missing", "attempts_seen": len(attempts), "complete_attempt": str(path) if path else None}
        if path is not None:
            try:
                if kind == "local":
                    feature_dir, sample_path = Path(row["feature_dir"]), Path(row["fit_sample_path"])
                else:
                    production = c.load_json(path / "local_fit_summary.json")
                    acquisition = Path(production["acquisition_dir"])
                    feature_dir = Path(production["feature_dir"])
                    sample_path = acquisition / "fit_sample.tsv"
                fit, mapping, global_patch = _fit_checks(path, feature_dir, sample_path)
                record["fit"] = fit
                ok = all(fit["checks"].values())
                if kind == "shift":
                    shift = _shift_checks(acquisition, feature_dir, offset, full_rgb)
                    record["shift"] = shift
                    ok = ok and all(shift["checks"].values())
                else:
                    baseline = Path(row["baseline_local_dir"])
                    old_labels = np.load(baseline / "all_valid_labels.int32.npy")
                    old_desc = np.load(baseline / "local_descriptors_3072.float64.npy")
                    old_global = _frozen(old_desc)[old_labels]
                    new_local = np.load(path / "all_valid_labels.int32.npy")
                    area = mapping.effective_valid_tissue_area_um2.to_numpy()
                    same = old_global == global_patch
                    local_results.append({"wsi_id": row["wsi_id"], "patient_id": row["patient_id"], "role": row["role"],
                        "local_seed": seed, "positions": len(mapping), "effective_area_um2": math.fsum(area),
                        "same_S_area_um2": math.fsum(area[same]), "same_S_effective_area_agreement": math.fsum(area[same]) / math.fsum(area),
                        "same_S_unweighted_agreement": float(same.mean()), "global_ARI": float(adjusted_rand_score(old_global, global_patch)),
                        "local_ARI_diagnostic": float(adjusted_rand_score(old_labels, new_local)), "verification_passed": ok})
                record["status"] = "passed" if ok else "failed"
            except BaseException as exc:
                record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        details.append(record)
        c.write_json(call / f"{kind}_{row['wsi_id']}_{key}.json", record)
        c.write_json(call / "progress.json", {"UTC": c.now(), "done": len(details), "total": len(tasks), "last": task, "status": record["status"]})
    summary = {"UTC": c.now(), "explicit_denominator": len(tasks), "local_expected": 12 if include_local else 0,
               "shift_expected": 18 if include_shifts else 0, "passed": sum(r["status"] == "passed" for r in details),
               "failed": sum(r["status"] == "failed" for r in details), "missing": sum(r["status"] == "missing" for r in details),
               "all_passed": all(r["status"] == "passed" for r in details), "output_dir": str(call),
               "full_RGB_verification_requested": full_rgb, "no_UNI_or_model_fit": True}
    if local_results:
        frame = pd.DataFrame(local_results)
        c.write_tsv(call / "local_seed_results.tsv", frame)
        if len(local_results) == 12:
            c.write_tsv(c.RESULT / "local_seed_fixed_global_results.tsv", frame)
        groups = []
        for seed in (23, 37):
            seeded = frame.loc[frame.local_seed == seed]
            for role in ("all_fixed_six", "training", "old_reference"):
                selected = seeded if role == "all_fixed_six" else seeded.loc[seeded.role == role]
                if selected.empty:
                    continue
                patient = selected.groupby("patient_id").agg(effective_area_um2=("effective_area_um2", "sum"), same_S_area_um2=("same_S_area_um2", "sum"))
                patient["agreement"] = patient.same_S_area_um2 / patient.effective_area_um2
                groups.append({"local_seed": seed, "evaluation_role": role, "patients": len(patient), "WSI": len(selected),
                               "patient_equal_same_S_area_agreement": float(patient.agreement.mean()),
                               "minimum_patient_same_S_area_agreement": float(patient.agreement.min()),
                               "mean_WSI_global_ARI_diagnostic": float(selected.global_ARI.mean()),
                               "mean_WSI_local_ARI_diagnostic": float(selected.local_ARI_diagnostic.mean())})
        c.write_tsv(call / "local_seed_patient_equal_summary.tsv", groups)
        if len(local_results) == 12:
            c.write_tsv(c.RESULT / "local_seed_patient_equal_summary.tsv", groups)
        summary["local_patient_equal_summary"] = groups
    c.write_json(call / "summary.json", summary)
    c.write_json(VERIFY / "latest_summary.json", summary)
    return summary
