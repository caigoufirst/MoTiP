"""Independent checks of persisted assignment products, without feature rereads."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c


def _table(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def _assert(value, message):
    if not value:
        raise RuntimeError(message)


def verify(manifest=None, support_dir=None, output_dir=None):
    """Verify all completed 365 payloads and independently recompute support sets.

    The caller invokes this after support_summary has completed under the common
    resource wrapper. No feature, WSI, acquisition, geometry, or model is read.
    """
    manifest = manifest if manifest is not None else _table(c.MANIFEST / "tasks_365.tsv")
    support_dir = Path(support_dir or c.RESULT / "support_summary")
    output_dir = Path(output_dir or c.RESULT / "verification" / "assignment_products")
    output_dir.mkdir(parents=True, exist_ok=True)
    _assert(len(manifest) == 365 and manifest.task_id.nunique() == 365, "365 task scope changed")
    baseline = manifest.loc[manifest.kind.eq("baseline")]
    _assert(len(baseline) == 356 and baseline.patient_id.nunique() == 356 and baseline.wsi_id.nunique() == 356,
            "fixed 356 denominator changed")
    original = _table(c.ROOT / "manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv")
    _assert(set(zip(baseline.patient_id, baseline.wsi_id)) == set(zip(original.patient_id, original.wsi_id)),
            "baseline patient/WSI set differs from original")
    shift = manifest.loc[manifest.kind.eq("shift")]
    _assert(len(shift) == 9 and set(shift.patient_id) == set(c.PANEL), "shift patient scope changed")
    _assert(all(set(g.variant) == {"dx000_dy056", "dx056_dy000", "dx056_dy056"} for _, g in shift.groupby("patient_id")),
            "shift variant scope changed")
    patient_sets = {arm: {state: set() for state in range(20)} for arm in ("old", "probe")}
    task_checks, missing = [], []
    total_patches = 0
    total_area = 0.0
    total_ties = 0
    total_near_ties = 0
    local_replay_max = 0.0
    for task in manifest.to_dict("records"):
        directory = Path(task["assignment_dir"])
        summary_path = directory / "assignment_summary.json"
        if not summary_path.exists():
            missing.append({"task_id": task["task_id"], "reason": "assignment_summary_missing"})
            continue
        summary = json.loads(summary_path.read_text())
        _assert(summary.get("status") == "complete" and summary["task_id"] == task["task_id"], "summary status/identity")
        _assert(summary["finite_input_rows_checked"] == int(task["n_patches"]) and summary["feature_order_and_exact_area_verified"] is True,
                "input payload marker incomplete")
        frame = pd.read_parquet(directory / "patch_assignments.parquet")
        _assert(len(frame) == int(task["n_patches"]) and not frame.patch_id.duplicated().any(), "patch primary key/row count")
        _assert(frame.patient_id.eq(task["patient_id"]).all() and frame.wsi_id.eq(task["wsi_id"]).all(), "patch patient/WSI identity")
        _assert(frame.feature_row.tolist() == list(range(len(frame))), "feature row order")
        _assert(frame.dictionary_id.eq("v16_2i_full_P356_seed011").all() and frame.assignment_contract_id.eq(c.ASSIGNMENT_ID).all(), "assignment version")
        _assert(frame.probe_state_key.tolist() == [f"probe:S{state}" for state in frame.probe_state], "probe state keys")
        _assert(frame.old_state.between(0, 19).all() and frame.probe_state.between(0, 19).all() and frame.runner_up_state.between(0, 19).all(), "state range")
        _assert((frame.probe_state != frame.runner_up_state).all(), "nearest and runner-up must differ")
        pixels = frame.effective_support_pixels.to_numpy(np.int64)
        area = frame.effective_valid_tissue_area_um2.to_numpy(np.float64)
        _assert(np.array_equal(area, pixels * .25) and np.all(pixels > 0), "per-patch area exactness")
        _assert(math.fsum(area) == float(task["effective_area_um2"]) == float(summary["effective_area_um2"]), "task area conservation")
        numeric = frame[["nearest_distance", "runner_up_distance", "nearest_runner_up_gap", "nearest_runner_up_squared_gap", "old_prototype_distance"]].to_numpy(float)
        _assert(np.isfinite(numeric).all() and np.all(numeric >= 0), "distance finiteness/range")
        _assert(np.array_equal(frame.runner_up_distance.to_numpy() - frame.nearest_distance.to_numpy(), frame.nearest_runner_up_gap.to_numpy()), "distance gap exact replay")
        _assert(np.all(frame.nearest_distance <= frame.old_prototype_distance), "patch SSE relaxation property")
        tied = frame.nearest_runner_up_squared_gap.eq(0)
        _assert((frame.loc[tied, "probe_state"] < frame.loc[tied, "runner_up_state"]).all(), "exact tie smaller-index rule")
        _assert(int(tied.sum()) == summary["exact_tie_patches"] and int(frame.roundoff_near_tie.sum()) == summary["near_tie_patches"], "tie count receipt")
        migration = defaultdict(lambda: [0, 0])
        old_area = defaultdict(int); probe_area = defaultdict(int)
        for old, probe, px in zip(frame.old_state, frame.probe_state, pixels):
            migration[(int(old), int(probe))][0] += int(px)
            migration[(int(old), int(probe))][1] += 1
            old_area[int(old)] += int(px); probe_area[int(probe)] += int(px)
        persisted = _table(directory / "state_migration.tsv")
        _assert(len(persisted) == 400 and not persisted[["old_state", "probe_state"]].duplicated().any(), "400-cell migration schema")
        for row in persisted.itertuples(index=False):
            pair = migration[(int(row.old_state), int(row.probe_state))]
            _assert(pair[0] * .25 == row.area_um2 and pair[1] == row.patches, "integer-pixel migration differs")
        states = _table(directory / "state_areas.tsv")
        _assert(states.state_id.tolist() == list(range(20)), "all 20 states retained")
        for row in states.itertuples(index=False):
            state = int(row.state_id)
            _assert(row.old_area_um2 == old_area[state] * .25 and row.probe_area_um2 == probe_area[state] * .25, "state area marginal")
            _assert(bool(row.old_present) == (old_area[state] > 0) and bool(row.probe_present) == (probe_area[state] > 0), "state presence")
            _assert(bool(row.newly_present) == (old_area[state] == 0 and probe_area[state] > 0) and bool(row.lost_presence) == (old_area[state] > 0 and probe_area[state] == 0), "new/lost state classification")
            _assert(row.inflow_area_um2 == (probe_area[state] - migration[(state, state)][0]) * .25 and row.outflow_area_um2 == (old_area[state] - migration[(state, state)][0]) * .25, "inflow/outflow")
            if task["kind"] == "baseline":
                if old_area[state] > 0: patient_sets["old"][state].add(task["patient_id"])
                if probe_area[state] > 0: patient_sets["probe"][state].add(task["patient_id"])
        local = _table(directory / "local_projection_dispersion.tsv")
        _assert(local.local_id.tolist() == list(range(50)), "all original 50 local groups retained")
        _assert(math.fsum(local.area_um2) == float(task["effective_area_um2"]), "local area conservation")
        _assert((local.probe_squared_distance_area_mean <= local.old_assigned_squared_distance_area_mean).all(), "local SSE nonincrease")
        _assert((local.local_mean_nearest_state == local.old_state).all(), "frozen local mean nearest replay")
        for group_id, group in frame.groupby("local_id"):
            row = local.iloc[int(group_id)]
            _assert(group.old_state.nunique() == 1 and int(group.old_state.iloc[0]) == row.old_state, "local old broadcast consistency")
            _assert(len(group) == row.patch_count and math.fsum(group.effective_valid_tissue_area_um2) == row.area_um2, "local grouping identity")
            _assert(group.probe_state.nunique() == row.probe_states_present, "local probe state count")
        local_replay_max = max(local_replay_max, float(local.affine_weighted_mean_replay_max_abs.max()))
        total_patches += len(frame); total_area += float(task["effective_area_um2"])
        total_ties += int(tied.sum()); total_near_ties += int(frame.roundoff_near_tie.sum())
        task_checks.append({"task_id": task["task_id"], "n_patches": len(frame), "effective_area_um2": float(task["effective_area_um2"]),
                            "integer_pixel_migration_verified": True, "state_marginals_verified": True,
                            "local_groups_verified": 50, "version_and_keys_verified": True,
                            "exact_ties": int(tied.sum()), "near_ties": int(frame.roundoff_near_tie.sum())})
    c.write_tsv(output_dir / "task_product_checks.tsv", task_checks)
    if missing:
        result = {"status": "incomplete", "tasks_checked": len(task_checks), "missing_tasks": missing,
                  "fixed_denominator": 356, "missing_patients_dropped": False, "full_support_screen_verified": False}
        c.write_json(output_dir / "assignment_product_verification.json", result)
        return result
    # Completely independent Python-set intersections (production uses matrix
    # multiplication), including same-state overlapping type constraints.
    support = _table(support_dir / "state_support_20.tsv")
    copresence = _table(support_dir / "state_pair_copresence_190.tsv")
    core = _table(support_dir / "core_necessary_support_210.tsv")
    all_pairs = _table(support_dir / "all_different_core_pairs_21945.tsv")
    _assert(len(support) == 40 and len(copresence) == 380 and len(core) == 420 and len(all_pairs) == 43890,
            "support table cardinalities changed")
    independently_possible = {}
    checks = 0
    for arm in ("old", "probe"):
        sets = patient_sets[arm]
        type_sets = {f"interior:S{state}": sets[state] for state in range(20)}
        for row in support.loc[support.arm.eq(arm)].itertuples(index=False):
            observed = set(str(row.patient_ids).split("|")) if pd.notna(row.patient_ids) else set()
            _assert(observed == sets[int(row.state_id)] and row.patients_present == len(observed), "state patient set mismatch")
            _assert(row.fixed_denominator == 356 and row.complete_patients == 356, "state denominator mismatch")
        for row in copresence.loc[copresence.arm.eq(arm)].itertuples(index=False):
            expected = sets[int(row.state_a)] & sets[int(row.state_b)]
            observed = set(str(row.patient_ids).split("|")) if pd.notna(row.patient_ids) else set()
            _assert(observed == expected and row.patients_copresent == len(expected), "state copresence set mismatch")
            type_sets[f"interface:S{int(row.state_a)}:S{int(row.state_b)}"] = expected
        _assert(len(type_sets) == 210, "Core necessary types missing")
        for row in core.loc[core.arm.eq(arm)].itertuples(index=False):
            expected = type_sets[row.type_id]
            observed = set(str(row.patient_ids).split("|")) if pd.notna(row.patient_ids) else set()
            _assert(expected == observed and row.necessary_presence_patients == len(expected), "Core patient set mismatch")
            _assert(bool(row.single_285_possible) == (len(expected) >= 285), "Core single screen mismatch")
        pair_table = all_pairs.loc[all_pairs.arm.eq(arm)]
        _assert(not pair_table[["type_a", "type_b"]].duplicated().any(), "duplicate Core pair")
        expected_pairs = {frozenset(pair) for pair in combinations(type_sets, 2)}
        observed_pairs = {frozenset((row.type_a, row.type_b)) for row in pair_table.itertuples(index=False)}
        _assert(expected_pairs == observed_pairs, "not all distinct Core pairs were tested")
        passes = 0
        for row in pair_table.itertuples(index=False):
            left, right = type_sets[row.type_a], type_sets[row.type_b]
            nleft, nright, njoint = len(left), len(right), len(left & right)
            possible = nleft >= 285 and nright >= 285 and njoint >= 250
            _assert(row.patient_count_a == nleft and row.patient_count_b == nright and row.joint_patient_count == njoint,
                    "independent Core pair intersection mismatch")
            _assert(bool(row.possible_under_necessary_screen) == possible and row.fixed_denominator == 356,
                    "Core pair threshold or denominator mismatch")
            passes += int(possible); checks += 1
        independently_possible[arm] = passes
    screen = json.loads((support_dir / "support_screen.json").read_text())
    _assert(screen["status"] == "complete" and screen["completed_baselines"] == 356, "screen completeness")
    _assert(all(screen[arm]["possible_pairs"] == value for arm, value in independently_possible.items()), "screen result differs from independent sets")
    _assert(screen["B_any_possible_pair"] == (independently_possible["probe"] > 0), "B verdict differs")
    result = {"status": "passed", "tasks_checked": len(task_checks), "patches_checked": total_patches,
              "effective_area_um2_checked": total_area, "fixed_denominator": 356,
              "all_payload_rows_and_area_verified": True, "all_state_types_retained": 20,
              "state_pairs_retained": 190, "Core_types_retained": 210,
              "distinct_Core_pairs_per_arm": 21945, "independent_Python_set_pair_checks": checks,
              "independent_possible_pairs": independently_possible,
              "exact_tie_rows": total_ties, "roundoff_near_tie_rows": total_near_ties,
              "local_affine_mean_residual_max_abs": local_replay_max,
              "feature_arrays_reread": False, "WSI_accessed": False,
              "SSE_is_engineering_property_only": True, "Q100_or_semantics_tested": False}
    c.write_json(output_dir / "assignment_product_verification.json", result)
    return result
