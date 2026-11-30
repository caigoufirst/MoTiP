"""Exact full-anchor stability with immutable baseline Core denominators.

Semantic tokens identify a fixed S (interior) or unordered S pair (interface),
not a region instance across acquisitions.  Invalid and excluded destinations
are retained in every denominator, including the added baseline set A.
"""
from __future__ import annotations

import contextlib
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c
from ..v16_3 import spatial as s

ROLE_NAMES = ("invalid", "outer_other", "multi", "interior", "interface")
SET_NAMES = ("old_core", "v3_core", "added_core", "added_interior", "added_interface",
             "old_core_under_v3")


def tasks():
    return pd.read_csv(c.MANIFEST / "tasks_392.tsv", sep="\t", keep_default_na=False)


def latest(task_id, subtree="tasks"):
    for meta in reversed(sorted((c.RESULT / subtree / task_id).glob("attempt*/attempt.json"))):
        if c.load_json(meta)["status"] == "complete":
            return meta.parent
    return None


@contextlib.contextmanager
def attempt(task_id):
    parent = c.RESULT / "stability" / task_id
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while (parent / f"attempt{number:03d}").exists():
        number += 1
    out = parent / f"attempt{number:03d}"
    out.mkdir()
    started = time.monotonic()
    meta = {"task_id": task_id, "attempt": number, "started_UTC": c.now(),
            "status": "running", "pid": os.getpid(), "scientific_configuration_unchanged": True}
    c.write_json(out / "attempt.json", meta)
    try:
        yield out
        meta["status"] = "complete"
    except BaseException as error:
        meta.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        meta.update(finished_UTC=c.now(), wall_seconds=time.monotonic() - started)
        c.write_json(out / "attempt.json", meta)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _accumulate_set(counter, mask, first, second):
    """Counter layout: baseline, supported, Core, same role, same semantics."""
    selected_first = first[mask]
    selected_second = second[mask]
    counter[0] += len(selected_first)
    counter[1] += np.count_nonzero(selected_second > 0)
    counter[2] += np.count_nonzero(selected_second >= 10)
    counter[3] += np.count_nonzero(s._roles(selected_first) == s._roles(selected_second))
    # Every selected baseline token is a Core token. Equality therefore cannot
    # count unsupported or excluded locations as a semantic success.
    counter[4] += np.count_nonzero(selected_first == selected_second)


def compare_full_anchors(original, original_labels, perturbed, perturbed_labels,
                         old_baseline, old_perturbed, v3_baseline, v3_perturbed,
                         progress=None):
    """Stream all original support pixels; no resampling and no S rematching."""
    base = np.asarray(original_labels, dtype=np.int32)
    other = np.asarray(perturbed_labels, dtype=np.int32)
    if base.shape != (len(original.frame),) or other.shape != (len(perturbed.frame),):
        raise ValueError("one frozen label per prepared patch is required")
    delta = (np.asarray(original.support.origin) - np.asarray(perturbed.support.origin)) / s.UM
    if not np.equal(delta, delta.astype(np.int64)).all():
        raise ValueError("physical shift must align to original 0.5 um lattice")
    dx, dy = map(int, delta)
    absent = -1000
    other_grid = np.full(perturbed.lookup.shape, absent, dtype=np.int32)
    present = perturbed.lookup >= 0
    other_grid[present] = other[perturbed.lookup[present]]
    counts = {name: np.zeros(5, dtype=np.int64) for name in SET_NAMES}
    # Set confusion includes all baseline role rows and all five destinations.
    confusions = {name: np.zeros((5, 5), dtype=np.int64)
                  for name in ("old", "v3", "added_core", "added_interior", "added_interface")}
    total = common = same_state = 0
    role_equal = {"old": 0, "v3": 0}
    semantic_equal = {"old": 0, "v3": 0}
    original_core_changed = 0
    forbidden_baseline_changes = 0
    for index, row in enumerate(original.frame.itertuples(index=False)):
        rr, cc = int(row.global_grid_row), int(row.global_grid_column)
        mask = original.support.patch(rr, cc)
        ya, xa = rr * s.PX + dy, cc * s.PX + dx
        valid = mask & perturbed.support.read(ya, ya + s.PX, xa, xa + s.PX)
        ys, xs = np.arange(ya, ya + s.PX) // s.PX, np.arange(xa, xa + s.PX) // s.PX
        inside_y, inside_x = (ys >= 0) & (ys < other_grid.shape[0]), (xs >= 0) & (xs < other_grid.shape[1])
        states = np.full((s.PX, s.PX), absent, dtype=np.int32)
        states[np.ix_(inside_y, inside_x)] = other_grid[np.ix_(ys[inside_y], xs[inside_x])]
        if np.any(valid & (states == absent)):
            raise AssertionError("perturbed support has no frozen state")
        total += int(mask.sum())
        common += int(valid.sum())
        same_state += int(np.count_nonzero(valid & (states == base[index])))
        old_a, new_a = old_baseline.patch(index), v3_baseline.patch(index)
        old_b = old_perturbed.read(ya, ya + s.PX, xa, xa + s.PX)
        new_b = v3_perturbed.read(ya, ya + s.PX, xa, xa + s.PX)
        if (np.any((old_a > 0) != mask) or np.any((new_a > 0) != mask)
                or np.any(mask & ((old_b > 0) != valid))
                or np.any(mask & ((new_b > 0) != valid))):
            raise AssertionError("old/v3 geometry changed the true observed domain")
        original_core_changed += int(np.count_nonzero((old_a >= 10) & (old_a != new_a)))
        allowed = ((old_a == new_a) | ((old_a == 2) & (new_a >= 100))
                   | ((old_a == 1) & (new_a >= 10) & (new_a < 100)))
        forbidden_baseline_changes += int(np.count_nonzero(~allowed))
        added = mask & (new_a >= 10) & (old_a < 10)
        set_data = {
            "old_core": (mask & (old_a >= 10), old_a, old_b),
            "v3_core": (mask & (new_a >= 10), new_a, new_b),
            "added_core": (added, new_a, new_b),
            "added_interior": (added & (new_a < 100), new_a, new_b),
            "added_interface": (added & (new_a >= 100), new_a, new_b),
            "old_core_under_v3": (mask & (old_a >= 10), old_a, new_b),
        }
        for name, (selection, first, second) in set_data.items():
            _accumulate_set(counts[name], selection, first, second)
        for name, first, second, selection in [
                ("old", old_a, old_b, mask), ("v3", new_a, new_b, mask),
                *[(name, a, b, selection) for name, (selection, a, b) in set_data.items()
                  if name in ("added_core", "added_interior", "added_interface")]]:
            ar, br = s._roles(first), s._roles(second)
            confusions[name] += np.bincount((ar[selection] * 5 + br[selection]).astype(int),
                                           minlength=25).reshape(5, 5)
            if name in ("old", "v3"):
                role_equal[name] += int(np.count_nonzero(valid & (ar == br)))
                semantic_equal[name] += int(np.count_nonzero(valid & (first == second)))
        if progress is not None and (index % 512 == 0 or index + 1 == len(original.frame)):
            progress({"patches_complete": index + 1, "patches_total": len(original.frame),
                      "original_anchor_pixels": total})
    if original_core_changed or forbidden_baseline_changes:
        raise AssertionError("v3 changed original Core semantics or an unauthorized baseline role")
    sets = {}
    for name, value in counts.items():
        baseline, supported, core, same_role, semantic = map(int, value)
        sets[name] = {"baseline_pixels": baseline, "baseline_area_mm2": baseline / 4e6,
                      "supported_pixels": supported, "retained_core_pixels": core,
                      "same_role_pixels": same_role, "same_semantic_pixels": semantic,
                      "support_retention": _ratio(supported, baseline),
                      "core_retention": _ratio(core, baseline),
                      "same_role_retention": _ratio(same_role, baseline),
                      "same_semantic_retention": _ratio(semantic, baseline),
                      "common_core_conditional_semantic_agreement": _ratio(semantic, core),
                      "zero_denominator": baseline == 0}
    assert sets["old_core"]["baseline_pixels"] + sets["added_core"]["baseline_pixels"] == sets["v3_core"]["baseline_pixels"]
    assert sets["added_interior"]["baseline_pixels"] + sets["added_interface"]["baseline_pixels"] == sets["added_core"]["baseline_pixels"]
    for name in ("old", "v3"):
        assert int(confusions[name].sum()) == total
    result = {"schema_version": "contextmotifsurv.v16.v16_3c.stability.1",
              "original_anchor_pixels": total, "common_anchor_pixels": common,
              "same_state_anchor_pixels": same_state, "coverage": _ratio(common, total),
              "agreement": _ratio(same_state, common), "offset_x_um": -dx * s.UM,
              "offset_y_um": -dy * s.UM, "anchor_subsampling": False, "state_rematching": False,
              "pixel_area_um2": s.AREA, "sets": sets,
              "role_confusion_counts_including_invalid": {k: v.tolist() for k, v in confusions.items()},
              "original_core_semantic_changes": original_core_changed,
              "unauthorized_baseline_role_changes": forbidden_baseline_changes,
              "added_core_definition": "baseline Core_v3 minus baseline Core_old",
              "added_denominator_reselected_after_perturbation": False,
              "semantic_host": "same fixed S for interior; same unordered fixed S pair for interface"}
    for name in ("old", "v3"):
        result[name] = {"same_role_pixels": role_equal[name], "same_semantic_host_pixels": semantic_equal[name],
                        "role_agreement": _ratio(role_equal[name], common),
                        "semantic_host_agreement": _ratio(semantic_equal[name], common)}
    return result


def compare_original_receipt(result, receipt):
    """Necessary numerical replay check; original confusion omitted invalid."""
    checks = {}
    for key in ("original_anchor_pixels", "common_anchor_pixels", "same_state_anchor_pixels"):
        checks[key] = int(result[key]) == int(receipt[key])
    for key in ("same_role_pixels", "same_semantic_host_pixels"):
        checks[key] = int(result["old"][key]) == int(receipt[key])
    checks["common_core_pixels"] = result["sets"]["old_core"]["retained_core_pixels"] == receipt["common_core_pixels"]
    checks["same_core_host_pixels"] = result["sets"]["old_core"]["same_semantic_pixels"] == receipt["same_core_host_pixels"]
    conf = np.array(result["role_confusion_counts_including_invalid"]["old"], dtype=np.int64)
    conf[:, 0] = 0
    checks["common_support_role_confusion"] = np.array_equal(conf, np.array(receipt["role_confusion_counts"], dtype=np.int64))
    return {"passed": all(checks.values()), "checks": checks,
            "scope": "all original physical anchors, exact counts and original role confusion"}


def run_task(task_id):
    c.assert_authorized()
    previous = latest(task_id, "stability")
    if previous is not None:
        return {"task_id": task_id, "reused_complete": str(previous)}
    manifest = tasks()
    task = manifest.set_index("task_id").loc[task_id].to_dict()
    task["task_id"] = task_id
    if task["kind"] == "baseline":
        raise ValueError("stability task must be one of the original 30 perturbations")
    baseline = manifest[manifest.kind.eq("baseline") & manifest.wsi_id.eq(task["wsi_id"])].iloc[0].to_dict()
    base_output, other_output = latest(baseline["task_id"]), latest(task_id)
    if base_output is None or other_output is None:
        raise FileNotFoundError("complete v3 baseline and perturbed geometry are required")
    base_region, other_region = Path(baseline["existing_region_dir"]), Path(task["existing_region_dir"])
    base_geo, other_geo = base_region / "geometry", other_region / "geometry"
    base_prepared = s.load_prepared(c.load_json(base_geo / "geometry_summary.json")["prepared_support_dir"])
    other_prepared = s.load_prepared(c.load_json(other_geo / "geometry_summary.json")["prepared_support_dir"])
    base_mapping = pd.read_parquet(base_region / "patch_region_mapping.parquet")
    other_mapping = pd.read_parquet(other_region / "patch_region_mapping.parquet")
    if (not np.array_equal(base_mapping.patch_id, base_prepared.frame.patch_id)
            or not np.array_equal(other_mapping.patch_id, other_prepared.frame.patch_id)):
        raise AssertionError("frozen label order differs from physical anchor order")
    with attempt(task_id) as out:
        c.write_json(out / "inputs.json", {"task": task, "baseline_task": baseline,
                     "old_baseline_geometry": str(base_geo), "old_perturbed_geometry": str(other_geo),
                     "v3_baseline_geometry": str(base_output / "geometry"),
                     "v3_perturbed_geometry": str(other_output / "geometry")})
        result = compare_full_anchors(
            base_prepared, base_mapping.final_global_state.to_numpy(np.int32),
            other_prepared, other_mapping.final_global_state.to_numpy(np.int32),
            s.GeometryStore(base_geo, base_prepared), s.GeometryStore(other_geo, other_prepared),
            s.GeometryStore(base_output / "geometry", base_prepared),
            s.GeometryStore(other_output / "geometry", other_prepared),
            progress=lambda value: c.write_json(out / "progress.json", {"UTC": c.now(), **value}))
        replay = compare_original_receipt(result, c.load_json(other_region / "anchor_comparison.json"))
        c.write_json(out / "old_anchor_replay_verification.json", replay)
        if not replay["passed"]:
            raise AssertionError("original support/labels/roles changed during anchor replay")
        result.update(task=task, baseline_task_id=baseline["task_id"], completed_UTC=c.now(),
                      old_anchor_replay_passed=True)
        c.write_json(out / "anchor_comparison.json", result)
    return {"task_id": task_id, "output": str(out)}


def run_pool(workers=6):
    from . import runtime
    selected = tasks()
    jobs = []
    for task_id in selected.loc[~selected.kind.eq("baseline"), "task_id"]:
        if latest(task_id, "stability") is not None:
            continue
        source = ("import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'src'))\n"
                  "from contextmotifsurv_v16.v16_3c import runtime,stability\n"
                  f"runtime.execute('stability/'+{task_id!r},lambda:stability.run_task({task_id!r}))")
        jobs.append(("stability/" + task_id, source))
    return runtime.pool(jobs, workers=workers)
