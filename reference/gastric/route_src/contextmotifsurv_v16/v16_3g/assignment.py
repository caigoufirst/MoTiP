"""Streaming, frozen float64 patch assignment and fixed-denominator support.

Only the assignment broadcast constraint changes. The expanded-square distance
expression and exact argmin tie rule match the existing nearest_centers helper.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .inputs import (ROOT, NAMESPACE, ASSIGNMENT_ID, DICTIONARY_ID, aligned_metadata)


def _json(path, value):
    def ready(x):
        if isinstance(x, dict): return {str(k): ready(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)): return [ready(v) for v in x]
        if isinstance(x, np.ndarray): return ready(x.tolist())
        if isinstance(x, np.generic): return ready(x.item())
        if isinstance(x, float) and not math.isfinite(x): return None
        if isinstance(x, Path): return str(x)
        return x
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(ready(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def _tsv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    frame.to_csv(temp, sep="\t", index=False); temp.replace(path)


def _gamma(operations):
    value = operations * np.finfo(np.float64).eps
    return value / (1.0 - value)


class FrozenAssigner:
    def __init__(self, binding, chunk_rows=256):
        if chunk_rows != 256:
            raise ValueError("registered initial chunk is 256; adjustment must be recorded before use")
        self.binding = binding
        self.chunk_rows = int(chunk_rows)
        self.assets = {}
        self.asset_receipt = []
        for key, item in binding["assets"].items():
            path = Path(item["path"])
            # Only the four small frozen assets are hashed, once per adapter.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != item["sha256"]:
                raise RuntimeError(f"frozen asset checksum mismatch: {key}")
            array = np.load(path, allow_pickle=False)
            if list(array.shape) != item["shape"] or array.dtype != np.float64 or not np.isfinite(array).all():
                raise RuntimeError(f"frozen asset shape/dtype/finite mismatch: {key}")
            array.flags.writeable = False
            self.assets[key] = array
            self.asset_receipt.append({"asset": key, "path": str(path), "sha256": digest, "shape": array.shape, "dtype": str(array.dtype)})
        self.mean, self.std, self.basis, self.centers = [self.assets[k] for k in ("mean", "std", "basis", "centers")]
        if np.any(self.std <= 0):
            raise RuntimeError("frozen scale must be positive")
        self.center_norm = np.einsum("ij,ij->i", self.centers, self.centers)
        self.local_to_global = pd.read_parquet(binding["local_to_global"])
        self.descriptors = np.load(binding["descriptor_matrix"], mmap_mode="r", allow_pickle=False)
        if self.descriptors.shape != (18100, 3072) or self.descriptors.dtype != np.float64:
            raise RuntimeError("frozen local descriptor shape/dtype mismatch")
        self.numeric_verified = False

    def project(self, x):
        return ((x - self.mean) / self.std) @ self.basis.T

    def distances(self, z):
        d2 = np.einsum("ij,ij->i", z, z)[:, None] + self.center_norm[None, :] - 2.0 * z @ self.centers.T
        np.maximum(d2, 0.0, out=d2)
        # Stable ordering means exact equal distances retain smaller index.
        ranked = np.argsort(d2, axis=1, kind="stable")
        first, second = ranked[:, 0], ranked[:, 1]
        rows = np.arange(len(z))
        return d2, first.astype(np.int32), second.astype(np.int32), np.sqrt(d2[rows, first]), np.sqrt(d2[rows, second])

    def distance_error_bound(self, z):
        scale = np.einsum("ij,ij->i", z, z)[:, None] + self.center_norm[None, :] + 2.0 * np.abs(z) @ np.abs(self.centers).T
        # Conservative standard gamma_n forward bound, covering two 32-term
        # dot products/norms and additions. It is diagnostic, never a tie rule.
        return _gamma(2 * 32 + 8) * scale

    def _open(self, task):
        meta = aligned_metadata(task, self.local_to_global)
        x = np.load(task["feature_path"], mmap_mode="r", allow_pickle=False)
        if x.shape != (len(meta), 1536) or x.dtype != np.float64:
            raise RuntimeError(f"feature shape/dtype mismatch: {task['task_id']}")
        return meta, x

    def numeric_verify(self, task, output_dir):
        """Prebatch: first/middle/last actual 256-row blocks, independently.

        Same-formula replay uses the inherited rtol=atol=1e-12. A second
        projection summation path and direct coordinate-square distance path
        receive separate floating point error accounting, not wider tolerances.
        """
        from ..v16_1_single_patch.engineering import nearest_centers
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        meta, x = self._open(task)
        blocks = sorted({0, (len(x) // 2 // self.chunk_rows) * self.chunk_rows,
                         ((len(x) - 1) // self.chunk_rows) * self.chunk_rows})
        receipts, per_patch = [], []
        for begin in blocks:
            end = min(begin + self.chunk_rows, len(x))
            block = np.asarray(x[begin:end])
            if not np.isfinite(block).all():
                raise RuntimeError("nonfinite numerical verification input")
            z = self.project(block)
            replay = self.project(block.copy())
            d2, first, second, d1, dsecond = self.distances(z)
            legacy_labels, legacy_dist = nearest_centers(replay, self.centers, chunk_rows=self.chunk_rows)
            same = bool(np.allclose(z, replay, rtol=1e-12, atol=1e-12) and np.array_equal(first, legacy_labels) and np.allclose(d1, legacy_dist, rtol=1e-12, atol=1e-12))
            standardized = (block - self.mean) / self.std
            alternative_z = np.einsum("ij,kj->ik", standardized, self.basis, optimize=False)
            projection_bound = 2 * _gamma(1536) * (np.abs(standardized) @ np.abs(self.basis).T)
            projection_error = np.abs(alternative_z - z)
            projection_bound_ok = bool(np.all(projection_error <= projection_bound))
            # Independent direct subtraction, multiplication, and coordinate
            # accumulation in extended precision; no expanded norm identity.
            direct = np.zeros_like(d2, dtype=np.longdouble)
            for coordinate in range(32):
                delta = z[:, coordinate, None].astype(np.longdouble) - self.centers[None, :, coordinate].astype(np.longdouble)
                direct += delta * delta
            direct64 = np.asarray(direct, dtype=np.float64)
            error = np.abs(d2 - direct64)
            bound = self.distance_error_bound(z)
            # Include rounding the extended-precision reference back to float64.
            bound += np.finfo(np.float64).eps * np.abs(direct64)
            direct_ok = bool(np.all(error <= bound))
            reference_first = np.argmin(direct, axis=1)
            rows = np.arange(len(z)); gap = d2[rows, second] - d2[rows, first]
            uncertainty = bound[rows, first] + bound[rows, second]
            near = gap <= uncertainty
            differing = reference_first != first
            if np.any(differing & ~near):
                raise RuntimeError("independent nearest state differs outside roundoff uncertainty")
            record = {"task_id": task["task_id"], "begin": begin, "end": end,
                      "same_formula_rtol": 1e-12, "same_formula_atol": 1e-12,
                      "same_formula_replay_passed": same,
                      "same_formula_projection_max_abs": float(np.max(np.abs(z - replay))),
                      "existing_nearest_distance_max_abs": float(np.max(np.abs(d1 - legacy_dist))),
                      "different_projection_path_max_abs": float(projection_error.max()),
                      "different_projection_path_within_gamma_bound": projection_bound_ok,
                      "direct_square_distance_max_abs": float(error.max()),
                      "direct_square_distance_max_bound": float(bound.max()),
                      "direct_square_distance_within_gamma_bound": direct_ok,
                      "nearest_index_disagreement": int(differing.sum()),
                      "exact_tie_rows": int((gap == 0).sum()), "near_tie_rows": int(near.sum()),
                      "minimum_squared_gap": float(gap.min()), "minimum_distance_gap": float((dsecond - d1).min())}
            receipts.append(record)
            for i in range(len(z)):
                per_patch.append({"feature_row": begin + i, "patch_id": meta.patch_id.iloc[begin + i],
                                  "nearest_state": int(first[i]), "runner_up_state": int(second[i]),
                                  "nearest_squared_distance": float(d2[i, first[i]]),
                                  "runner_up_squared_distance": float(d2[i, second[i]]),
                                  "squared_gap": float(gap[i]), "roundoff_gap_bound": float(uncertainty[i]),
                                  "near_tie": bool(near[i]), "independent_nearest_state": int(reference_first[i])})
            if not (same and projection_bound_ok and direct_ok):
                _json(out / "numeric_verification.json", {"status": "failed", "blocks": receipts})
                raise RuntimeError("frozen assignment independent numerical verification failed")
        # Synthetic exact ties independently check the smaller-index convention.
        tie_z = np.zeros((1, 32)); tie_centers = np.zeros((20, 32))
        tie_labels, _ = nearest_centers(tie_z, tie_centers)
        if int(tie_labels[0]) != 0:
            raise RuntimeError("existing exact-tie rule changed")
        result = {"status": "passed", "task_id": task["task_id"], "chunks": receipts,
                  "assets_loaded_once": self.asset_receipt, "chunk_rows": self.chunk_rows,
                  "same_formula_contract": "rtol=atol=1e-12; inherited, unchanged",
                  "different_summation_path": "separately checked using gamma_n float64 forward bounds",
                  "distance_bound": "gamma_(2*32+8)*(||z||²+||c||²+2*sum(abs(z*c))) plus reference rounding",
                  "projection_difference_bound": "2*gamma_1536*sum(abs(standardized_x*basis))",
                  "near_tie_rule": "diagnostic only; production exact argmin unchanged; no center merging",
                  "exact_tie_smaller_center_index_passed": True}
        pd.DataFrame(per_patch).to_parquet(out / "numeric_verification_patches.parquet", index=False)
        _json(out / "numeric_verification.json", result)
        self.numeric_verified = True
        return result

    def assign(self, task, output_dir):
        if not self.numeric_verified:
            raise RuntimeError("prebatch numerical verification has not passed")
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        meta, x = self._open(task)
        n = len(meta)
        labels = np.empty(n, np.int32); second_labels = np.empty(n, np.int32)
        nearest = np.empty(n, np.float64); runner = np.empty(n, np.float64)
        old_dist = np.empty(n, np.float64); squared_gap = np.empty(n, np.float64)
        near_tie = np.empty(n, bool)
        local_ids = meta.local_id.to_numpy(np.int32)
        if set(local_ids) != set(range(50)):
            raise RuntimeError("local IDs must cover the existing 50 nonempty groups")
        area = meta.effective_valid_tissue_area_um2.to_numpy(np.float64)
        old = meta.old_state.to_numpy(np.int32)
        local_area = np.bincount(local_ids, weights=area, minlength=50)
        if task["kind"] == "baseline":
            descriptor_rows = meta.groupby("local_id", sort=True).descriptor_row.first().to_numpy(np.int64)
            means = np.asarray(self.descriptors[descriptor_rows, :1536])
        else:
            means = np.load(task["local_mean_path"], allow_pickle=False)
        if means.shape != (50, 1536) or means.dtype != np.float64 or not np.isfinite(means).all():
            raise RuntimeError("existing local mean invalid")
        local_z = self.project(means)
        _, local_first, local_second, local_distance, local_runner = self.distances(local_z)
        expected_local = meta.groupby("local_id", sort=True).old_state.first().to_numpy(np.int32)
        if np.any(meta.groupby("local_id").old_state.nunique().to_numpy() != 1) or not np.array_equal(local_first, expected_local):
            raise RuntimeError("frozen local-mean assignment does not replay existing old state")
        local_sums = np.zeros((50, 32), np.float64)
        local_disperse = np.zeros(50, np.float64)
        local_nearest = np.zeros(50, np.float64); local_gap = np.zeros(50, np.float64)
        local_old_sse = np.zeros(50, np.float64); local_probe_sse = np.zeros(50, np.float64)
        norm_error_max = 0.0
        for begin in range(0, n, self.chunk_rows):
            end = min(begin + self.chunk_rows, n)
            block = np.asarray(x[begin:end])
            if not np.isfinite(block).all():
                raise RuntimeError(f"nonfinite feature block {begin}:{end}")
            norm_error = np.abs(np.einsum("ij,ij->i", block, block) - 1.0)
            norm_error_max = max(norm_error_max, float(norm_error.max()))
            if not np.allclose(np.einsum("ij,ij->i", block, block), 1.0, rtol=1e-12, atol=1e-12):
                raise RuntimeError("frozen per-patch L2 normalization mismatch")
            z = self.project(block)
            if not np.isfinite(z).all():
                raise RuntimeError("nonfinite frozen projection")
            d2, first, second, d1, dsecond = self.distances(z)
            rows = np.arange(end - begin)
            labels[begin:end], second_labels[begin:end] = first, second
            nearest[begin:end], runner[begin:end] = d1, dsecond
            old_squared = d2[rows, old[begin:end]]
            old_dist[begin:end] = np.sqrt(old_squared)
            squared_gap[begin:end] = d2[rows, second] - d2[rows, first]
            bound = self.distance_error_bound(z)
            near_tie[begin:end] = squared_gap[begin:end] <= bound[rows, first] + bound[rows, second]
            ids = local_ids[begin:end]; weights = area[begin:end]
            np.add.at(local_sums, ids, weights[:, None] * z)
            scatter = np.einsum("ij,ij->i", z - local_z[ids], z - local_z[ids])
            for accumulator, value in ((local_disperse, scatter), (local_nearest, d1),
                                       (local_gap, dsecond - d1), (local_old_sse, old_squared),
                                       (local_probe_sse, d2[rows, first])):
                np.add.at(accumulator, ids, weights * value)
            if np.any(d2[rows, first] > old_squared):
                raise RuntimeError("relaxing broadcast increased per-patch SSE")
        local_mean_replay_error = np.max(np.abs(local_sums / local_area[:, None] - local_z), axis=1)
        # Affine weighted-mean identity is engineering evidence only. Ordinary
        # summation over many patches differs from the frozen descriptor path.
        frame = meta.copy()
        frame["dictionary_id"] = DICTIONARY_ID
        frame["assignment_contract_id"] = ASSIGNMENT_ID
        frame["probe_state"] = labels
        frame["probe_state_key"] = [f"probe:S{j}" for j in labels]
        frame["runner_up_state"] = second_labels
        frame["nearest_distance"] = nearest
        frame["runner_up_distance"] = runner
        frame["nearest_runner_up_gap"] = runner - nearest
        frame["nearest_runner_up_squared_gap"] = squared_gap
        frame["old_prototype_distance"] = old_dist
        frame["roundoff_near_tie"] = near_tie
        frame.to_parquet(out / "patch_assignments.parquet", index=False)
        migration = np.bincount(20 * old + labels, weights=area, minlength=400).reshape(20, 20)
        migration_patches = np.bincount(20 * old + labels, minlength=400).reshape(20, 20)
        _tsv(out / "state_migration.tsv", [{"old_state": a, "probe_state": b,
              "area_um2": float(migration[a, b]), "patches": int(migration_patches[a, b])}
              for a in range(20) for b in range(20)])
        old_areas, probe_areas = migration.sum(axis=1), migration.sum(axis=0)
        state_rows = []
        for state in range(20):
            sel = labels == state
            weights = area[sel]
            state_rows.append({"state_id": state, "probe_state_key": f"probe:S{state}",
                "old_area_um2": float(old_areas[state]), "probe_area_um2": float(probe_areas[state]),
                "old_present": bool(old_areas[state] > 0), "probe_present": bool(probe_areas[state] > 0),
                "newly_present": bool(old_areas[state] == 0 and probe_areas[state] > 0),
                "lost_presence": bool(old_areas[state] > 0 and probe_areas[state] == 0),
                "inflow_area_um2": float(probe_areas[state] - migration[state, state]),
                "outflow_area_um2": float(old_areas[state] - migration[state, state]),
                "probe_patch_count": int(sel.sum()),
                "nearest_distance_area_mean": float(np.average(nearest[sel], weights=weights)) if sel.any() else None,
                "distance_gap_area_mean": float(np.average((runner - nearest)[sel], weights=weights)) if sel.any() else None,
                "nearest_distance_patch_median": float(np.median(nearest[sel])) if sel.any() else None,
                "distance_gap_patch_median": float(np.median((runner - nearest)[sel])) if sel.any() else None,
                "near_tie_patches": int(near_tie[sel].sum())})
        _tsv(out / "state_areas.tsv", state_rows)
        local_rows = []
        for local in range(50):
            sel = local_ids == local
            counts = np.bincount(labels[sel], weights=area[sel], minlength=20) / local_area[local]
            local_rows.append({"local_id": local,
                "local_dictionary_version": str(meta.local_dictionary_version.iloc[np.flatnonzero(sel)[0]]),
                "old_state": int(expected_local[local]), "patch_count": int(sel.sum()),
                "area_um2": float(local_area[local]), "probe_states_present": int((counts > 0).sum()),
                "probe_state_area_entropy_bits": float(-np.sum(counts[counts > 0] * np.log2(counts[counts > 0]))),
                "local_mean_nearest_state": int(local_first[local]), "local_mean_runner_up_state": int(local_second[local]),
                "local_mean_nearest_distance": float(local_distance[local]),
                "local_mean_distance_gap": float(local_runner[local] - local_distance[local]),
                "member_projection_scatter_area_mean_squared": float(local_disperse[local] / local_area[local]),
                "member_nearest_distance_area_mean": float(local_nearest[local] / local_area[local]),
                "member_distance_gap_area_mean": float(local_gap[local] / local_area[local]),
                "old_assigned_squared_distance_area_mean": float(local_old_sse[local] / local_area[local]),
                "probe_squared_distance_area_mean": float(local_probe_sse[local] / local_area[local]),
                "affine_weighted_mean_replay_max_abs": float(local_mean_replay_error[local])})
        _tsv(out / "local_projection_dispersion.tsv", local_rows)
        summary = {"status": "complete", "task_id": task["task_id"], "patient_id": task["patient_id"],
                   "wsi_id": task["wsi_id"], "kind": task["kind"], "variant": task["variant"],
                   "dictionary_id": DICTIONARY_ID, "assignment_contract_id": ASSIGNMENT_ID,
                   "n_patches": n, "effective_area_um2": float(area.sum()),
                   "old_states_present": int((old_areas > 0).sum()), "probe_states_present": int((probe_areas > 0).sum()),
                   "state_agreement_area_fraction": float(area[old == labels].sum() / area.sum()),
                   "old_squared_distance_area_mean": float(local_old_sse.sum() / area.sum()),
                   "probe_squared_distance_area_mean": float(local_probe_sse.sum() / area.sum()),
                   "SSE_nonincrease_engineering_only": bool(np.all(local_probe_sse <= local_old_sse)),
                   "frozen_local_mean_assignment_replay": True,
                   "affine_weighted_mean_replay_max_abs": float(local_mean_replay_error.max()),
                   "per_patch_L2_squared_norm_max_abs_error": norm_error_max,
                   "near_tie_patches": int(near_tie.sum()), "exact_tie_patches": int((squared_gap == 0).sum()),
                   "minimum_squared_gap": float(squared_gap.min()),
                   "finite_input_rows_checked": n, "chunk_rows": self.chunk_rows,
                   "feature_order_and_exact_area_verified": True,
                   "output_dir": str(out), "wall_seconds": time.monotonic() - started}
        _json(out / "assignment_summary.json", summary)
        return summary


def summarize_support(manifest, result_root=None, output_dir=None):
    """All 20, 190, 210 and 21,945 pair tests; no missing patient is dropped."""
    result_root = Path(result_root or ROOT / "results" / NAMESPACE)
    out = Path(output_dir or result_root / "support_summary")
    out.mkdir(parents=True, exist_ok=True)
    baseline = manifest.loc[manifest.kind.eq("baseline")].sort_values("development_order", kind="stable")
    if len(baseline) != 356 or baseline.patient_id.nunique() != 356:
        raise RuntimeError("support screen requires original 356 patients")
    records, failures, migration_rows, local_rows, summaries = [], [], [], [], []
    for task in baseline.to_dict("records"):
        directory = Path(task.get("assignment_dir") or result_root / "tasks" / task["task_id"] / "assignment" / "attempt001")
        summary_path = directory / "assignment_summary.json"
        if not summary_path.exists():
            failures.append({"task_id": task["task_id"], "patient_id": task["patient_id"], "reason": "assignment_summary_missing"})
            for state in range(20):
                records.append({"patient_id": task["patient_id"], "wsi_id": task["wsi_id"], "tss": task["tss"],
                                "state_id": state, "input_status": "missing", "old_present": None, "probe_present": None})
            continue
        summary = json.loads(summary_path.read_text())
        if summary.get("status") != "complete" or summary["task_id"] != task["task_id"]:
            raise RuntimeError("assignment summary identity/status mismatch")
        summaries.append({**summary, "development_order": task["development_order"], "tss": task["tss"]})
        state = pd.read_csv(directory / "state_areas.tsv", sep="\t")
        if state.state_id.tolist() != list(range(20)):
            raise RuntimeError("state dictionary incomplete")
        for row in state.to_dict("records"):
            records.append({"patient_id": task["patient_id"], "wsi_id": task["wsi_id"], "tss": task["tss"], "input_status": "complete", **row})
        for row in pd.read_csv(directory / "state_migration.tsv", sep="\t").to_dict("records"):
            migration_rows.append({"patient_id": task["patient_id"], "wsi_id": task["wsi_id"], **row})
        for row in pd.read_csv(directory / "local_projection_dispersion.tsv", sep="\t").to_dict("records"):
            local_rows.append({"patient_id": task["patient_id"], "wsi_id": task["wsi_id"], "tss": task["tss"], **row})
    state_frame = pd.DataFrame(records)
    _tsv(out / "patient_state_20.tsv", state_frame)
    _tsv(out / "patient_assignment_summary.tsv", summaries)
    _tsv(out / "patient_state_migration_400.tsv", migration_rows)
    _tsv(out / "patient_local_projection_dispersion.tsv", local_rows)
    _tsv(out / "assignment_input_failures.tsv", pd.DataFrame(failures, columns=["task_id", "patient_id", "reason"]))
    patient_order = baseline.patient_id.tolist()
    complete = len(failures) == 0
    summary_rows, pair_presence_rows, core_rows, pair_rows, screen_results = [], [], [], [], {}
    for arm in ("old", "probe"):
        pivot = state_frame.pivot(index="patient_id", columns="state_id", values=arm + "_present").reindex(patient_order)
        known = pivot.notna().to_numpy()
        present = pivot.fillna(False).to_numpy(dtype=bool)
        core_presence = [present[:, a] for a in range(20)]
        core_known = [known[:, a] for a in range(20)]
        types = [f"interior:S{a}" for a in range(20)]
        for a in range(20):
            support_ids = [patient_order[i] for i in np.flatnonzero(present[:, a])]
            summary_rows.append({"arm": arm, "state_id": a, "patients_present": len(support_ids),
                "fixed_denominator": 356, "complete_patients": int(known[:, a].sum()),
                "patient_ids": "|".join(support_ids), "single_285_possible": len(support_ids) >= 285 if complete else None})
        for a in range(20):
            for b in range(a + 1, 20):
                together = present[:, a] & present[:, b]
                both_known = known[:, a] & known[:, b]
                core_presence.append(together); core_known.append(both_known)
                types.append(f"interface:S{a}:S{b}")
                ids = [patient_order[i] for i in np.flatnonzero(together)]
                pair_presence_rows.append({"arm": arm, "state_a": a, "state_b": b, "patients_copresent": len(ids),
                    "fixed_denominator": 356, "complete_patients": int(both_known.sum()), "patient_ids": "|".join(ids)})
        matrix = np.stack(core_presence, axis=1)
        matrix_known = np.stack(core_known, axis=1)
        counts = matrix.sum(axis=0)
        for index, type_id in enumerate(types):
            core_rows.append({"arm": arm, "type_index": index, "type_id": type_id, "necessary_presence_patients": int(counts[index]),
                "complete_patients": int(matrix_known[:, index].sum()), "fixed_denominator": 356,
                "single_285_possible": bool(counts[index] >= 285) if complete else None,
                "patient_ids": "|".join(patient_order[i] for i in np.flatnonzero(matrix[:, index]))})
        joint = matrix.astype(np.int64).T @ matrix.astype(np.int64)
        possible = 0
        for a in range(210):
            for b in range(a + 1, 210):
                passes = counts[a] >= 285 and counts[b] >= 285 and joint[a, b] >= 250
                possible += int(passes)
                pair_rows.append({"arm": arm, "type_a": types[a], "type_b": types[b], "patient_count_a": int(counts[a]),
                                  "patient_count_b": int(counts[b]), "joint_patient_count": int(joint[a, b]),
                                  "fixed_denominator": 356, "individual_required": 285, "joint_required": 250,
                                  "possible_under_necessary_screen": bool(passes) if complete else None,
                                  "screen_status": "determinate" if complete else "indeterminate_missing_input"})
        screen_results[arm] = {"types": 210, "different_type_pairs": 21945,
                               "possible_pairs": possible if complete else None,
                               "max_distinct_type_joint_patients": int(np.max(joint[np.triu_indices(210, 1)])),
                               "individually_possible_types": int((counts >= 285).sum()) if complete else None}
    _tsv(out / "state_support_20.tsv", summary_rows)
    _tsv(out / "state_pair_copresence_190.tsv", pair_presence_rows)
    _tsv(out / "core_necessary_support_210.tsv", core_rows)
    _tsv(out / "all_different_core_pairs_21945.tsv", pair_rows)
    concentration = []
    for state in range(20):
        selected = state_frame.loc[state_frame.state_id.eq(state) & state_frame.input_status.eq("complete")]
        for arm in ("old", "probe"):
            area = selected[arm + "_area_um2"].to_numpy(float)
            total = float(area.sum())
            fraction = area / total if total else np.zeros_like(area)
            sources = selected.groupby("tss")[arm + "_area_um2"].sum()
            source_fraction = sources / total if total else sources * 0
            concentration.append({"state_id": state, "arm": arm, "area_um2": total,
                "patients_with_positive_area": int((area > 0).sum()), "patient_area_HHI": float(np.sum(fraction ** 2)) if total else None,
                "largest_patient_area_fraction": float(fraction.max()) if total else None,
                "TSS_area_HHI": float(np.sum(source_fraction.to_numpy() ** 2)) if total else None,
                "largest_TSS_area_fraction": float(source_fraction.max()) if total else None,
                "largest_TSS": str(source_fraction.idxmax()) if total else None,
                "newly_present_patients": int(selected.newly_present.sum()) if arm == "probe" else None,
                "lost_presence_patients": int(selected.lost_presence.sum()) if arm == "probe" else None,
                "newly_present_area_um2": float(selected.loc[selected.newly_present.eq(True), "probe_area_um2"].sum()) if arm == "probe" else None,
                "inflow_area_um2": float(selected.inflow_area_um2.sum()) if arm == "probe" else None,
                "outflow_area_um2": float(selected.outflow_area_um2.sum()) if arm == "probe" else None})
    _tsv(out / "all_state_patient_source_concentration.tsv", concentration)
    result = {"status": "complete" if complete else "indeterminate_missing_input", "fixed_denominator": 356,
              "completed_baselines": 356 - len(failures), "failed_or_missing_baselines": len(failures),
              "individual_patient_requirement": 285, "joint_patient_requirement": 250,
              "old": screen_results["old"], "probe": screen_results["probe"],
              "B_any_possible_pair": bool(screen_results["probe"]["possible_pairs"] > 0) if complete else None,
              "Q100_tested": False, "positive_area_is_necessary_only": True,
              "adjacency_assumed": False, "formal_adoption": False}
    _json(out / "support_screen.json", result)
    return result
