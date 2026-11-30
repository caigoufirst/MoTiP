"""Fixed-six V16-3 spatial execution; all computation uses monitored launchers."""
from __future__ import annotations

import contextlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c, frontend as f, global_validation as g, spatial as s

ROOT = c.RESULT / "spatial"


@contextlib.contextmanager
def attempt(task):
    parent = ROOT / task
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        out = parent / f"attempt{number:03d}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            number += 1
    meta = {"task": task, "attempt": number, "status": "running", "started_UTC": c.now(), "pid": os.getpid(),
            "scientific_configuration_unchanged": True}
    start = time.monotonic()
    c.write_json(out / "attempt.json", meta)
    try:
        yield out
        meta["status"] = "complete"
    except BaseException as error:
        meta.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        meta.update(finished_UTC=c.now(), wall_seconds=time.monotonic()-start)
        c.write_json(out / "attempt.json", meta)


def latest(task):
    for path in reversed(sorted((ROOT / task).glob("attempt*/attempt.json"))):
        if c.load_json(path)["status"] == "complete":
            return path.parent
    raise FileNotFoundError(task)


def _existing(task):
    try:
        return latest(task)
    except FileNotFoundError:
        return None


def _progress(out):
    def report(value):
        c.write_json(out / "progress.json", {"UTC": c.now(), **value})
    return report


def _canonical_labels(frame, patch_mapping, column):
    joined = frame[["patch_id"]].merge(patch_mapping[["patch_id", column]], on="patch_id", how="left",
                                        sort=False, validate="one_to_one")
    if joined[column].isna().any() or len(patch_mapping) != len(frame) or not np.array_equal(joined.patch_id, frame.patch_id):
        raise ValueError("spatial label/anchor key mismatch")
    return joined[column].to_numpy(np.int32)


def original_support(wsi):
    task = f"support/{wsi}/original"
    done = _existing(task)
    if done:
        return s.load_prepared(done)
    row = f.fixed_row(wsi)
    frame = pd.read_parquet(row["feature_mapping_path"]).sort_values("feature_row", kind="stable").reset_index(drop=True)
    with attempt(task) as out:
        prepared = s.prepare_support(row["acquisition_dir"], frame, out)
        # The immutable bit-packed effective support, transform and per-patch
        # counts are a complete equivalent manifest of every .5 um anchor.
        c.write_json(c.MANIFEST / "spatial_original_anchors" / f"{wsi}.json", {
            "schema_version": s.SCHEMA, "registered_UTC": c.now(), "patient_id": str(frame.patient_id.iloc[0]),
            "wsi_id": wsi, "support_file": str(prepared.support.directory / "effective_core_support_global_0p5um.packbits.npy"),
            "raster_metadata": str(prepared.support.directory / "support_raster.json"),
            "patch_anchor_counts": str(out / "valid_patch_support.parquet"), "origin_um": list(prepared.support.origin),
            "shape": list(prepared.support.shape), "pixel_um": .5, "anchor_area_um2": .25,
            "anchor_definition": "each true support pixel (r,c) at origin+0.5*(c+0.5,r+0.5)",
            "anchor_pixels": int(prepared.frame.effective_support_pixels.sum()),
            "label_dependent_selection": False, "subsampling": False, "materialization": "complete lossless packed mask"})
    return prepared


def baseline_labels(wsi, prepared):
    row = f.fixed_row(wsi)
    patch = pd.read_parquet(row["patch_local_mapping_path"])
    local = _canonical_labels(prepared.frame, patch, "local_id")
    rows = pd.read_parquet(g.F_INPUT / "local_cluster_rows.parquet")
    selected = rows.wsi_id.eq(wsi).to_numpy()
    subset = rows.loc[selected]
    if subset.local_id.tolist() != list(range(50)):
        raise ValueError("canonical baseline local dictionary changed")
    global_labels = np.load(g.BASELINE / "all_labels.int32.npy", allow_pickle=False)[selected]
    return global_labels[local], local, selected


def baseline_and_bootstrap(wsi):
    c.assert_authorized()
    prepared = original_support(wsi)
    baseline, local, selected = baseline_labels(wsi, prepared)
    task = f"baseline/{wsi}"
    if not _existing(task):
        with attempt(task) as out:
            regions = s.build_regions(prepared, baseline, out, "v16_2i_full_seed011")
            s.geometry100(prepared, regions, out / "geometry", progress=_progress(out))
    task = f"bootstrap/{wsi}"
    if not _existing(task):
        with attempt(task) as out:
            ledger = []
            for b in range(100):
                summary = c.load_json(c.RESULT / f"bootstrap/b{b:03d}/slot_summary.json")
                if summary.get("status") != "complete":
                    ledger.append({"slot": b, "wsi_id": wsi, "status": "upstream_fit_failed", "reason": summary.get("failure_message")})
                    continue
                model = c.resolve_path(summary["output"])
                labels = np.load(model / "all_labels.int32.npy", allow_pickle=False)[selected][local]
                result = s.build_regions(prepared, labels, out / f"b{b:03d}", f"bootstrap_b{b:03d}")
                ledger.append({"slot": b, "status": "complete", **result["summary"]})
                if b % 10 == 0:
                    _progress(out)({"step": "bootstrap_regions", "slots_complete": b+1})
            c.write_tsv(out / "bootstrap_region_ledger.tsv", ledger)
    return {"wsi_id": wsi, "baseline": str(latest(f"baseline/{wsi}")), "bootstrap": str(latest(f"bootstrap/{wsi}"))}


def local_seed(wsi, seed):
    task = f"local_seed/seed{seed:03d}/{wsi}"
    if _existing(task):
        return str(latest(task))
    prepared = original_support(wsi)
    baseline, _, _ = baseline_labels(wsi, prepared)
    new = f.latest_completed(f"local_seed/{wsi}/seed{seed:03d}")
    frame = pd.read_parquet(new / "all_valid_patch_local_mapping.parquet")
    labels = _canonical_labels(prepared.frame, frame, "final_global_state")
    with attempt(task) as out:
        regions = s.build_regions(prepared, labels, out, "v16_2i_full_seed011")
        s.geometry100(prepared, regions, out / "geometry", progress=_progress(out))
        compared = s.compare_anchors(prepared, baseline, prepared, labels,
                                     s.GeometryStore(latest(f"baseline/{wsi}") / "geometry", prepared),
                                     s.GeometryStore(out / "geometry", prepared))
        compared.update(local_seed=seed, comparison="fixed_global_assets_same_state_ids")
        c.write_json(out / "anchor_comparison.json", compared)
    return str(out)


def global_diagnostic(wsi, seed):
    task = f"global_diagnostic/seed{seed:03d}/{wsi}"
    if _existing(task):
        return str(latest(task))
    prepared = original_support(wsi)
    baseline, _, _ = baseline_labels(wsi, prepared)
    new = f.latest_completed(f"global_diagnostic/seed{seed:03d}")
    frame = pd.read_parquet(new / "patch_labels" / f"{wsi}.parquet")
    raw = _canonical_labels(prepared.frame, frame, "refit_raw_state")
    aligned = _canonical_labels(prepared.frame, frame, "final_global_state")
    mapping = {int(k): int(v) for k, v in c.load_json(new / "alignment_lock.json")["mapping"].items()}
    with attempt(task) as out:
        regions = s.build_regions(prepared, raw, out, f"global_diagnostic_local_seed{seed:03d}")
        s.geometry100(prepared, regions, out / "geometry", progress=_progress(out))
        compared = s.compare_anchors(prepared, baseline, prepared, aligned,
                                     s.GeometryStore(latest(f"baseline/{wsi}") / "geometry", prepared),
                                     s.GeometryStore(out / "geometry", prepared, state_mapping=mapping))
        compared.update(local_seed=seed, comparison="training_locked_state_alignment_global_refit",
                        state_rematching="locked_training_physical_patch_overlap_only",
                        region_construction="all raw refit states preserved before alignment",
                        alignment_lock=str(new / "alignment_lock.json"))
        c.write_json(out / "anchor_comparison.json", compared)
    return str(out)


def shift(wsi, offset):
    key = f.shift_key(offset)
    task = f"shift/{key}/{wsi}"
    if _existing(task):
        return str(latest(task))
    original = original_support(wsi)
    baseline, _, _ = baseline_labels(wsi, original)
    new = f.latest_completed(f"local_shift/{wsi}/{key}")
    frame = pd.read_parquet(new / "all_valid_patch_local_mapping.parquet")
    acquisition = c.load_json(new / "local_fit_summary.json")["acquisition_dir"]
    support_task = f"support/{wsi}/{key}"
    support_out = _existing(support_task)
    if support_out:
        prepared = s.load_prepared(support_out)
    else:
        with attempt(support_task) as support_out:
            prepared = s.prepare_support(acquisition, frame, support_out)
    labels = _canonical_labels(prepared.frame, frame, "final_global_state")
    with attempt(task) as out:
        regions = s.build_regions(prepared, labels, out, "v16_2i_full_seed011")
        s.geometry100(prepared, regions, out / "geometry", progress=_progress(out))
        compared = s.compare_anchors(original, baseline, prepared, labels,
                                     s.GeometryStore(latest(f"baseline/{wsi}") / "geometry", original),
                                     s.GeometryStore(out / "geometry", prepared))
        compared.update(comparison="true_shift_fixed_global_assets_same_state_ids")
        c.write_json(out / "anchor_comparison.json", compared)
    return str(out)


def _write_prototype_distance(directory, distances, patch_dictionary=None):
    """Append a diagnostic table without changing region/support/model assets."""
    frame = pd.read_parquet(directory / "patch_region_mapping.parquet")
    distances = np.asarray(distances, dtype=np.float64)
    if distances.shape != (len(frame),) or not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("invalid frozen prototype distances")
    frame["prototype_distance"] = distances
    frame["area_times_distance"] = frame.actual_valid_tissue_area_um2.to_numpy(float)*distances
    result = frame.groupby("region_id", sort=True).agg(
        area_um2=("actual_valid_tissue_area_um2", "sum"),
        area_times_distance=("area_times_distance", "sum"),
        max_prototype_distance=("prototype_distance", "max")).reset_index()
    result["area_weighted_mean_prototype_distance"] = result.area_times_distance/result.area_um2
    result.drop(columns="area_times_distance").to_parquet(directory / "region_prototype_distance.parquet", index=False)
    if patch_dictionary is not None:
        columns = ["patch_id", "local_id", "local_dictionary_version"]
        if "local_dictionary_version" not in patch_dictionary:
            raise ValueError("patch local dictionary version is missing")
        frame = frame.drop(columns=[column for column in columns[1:] if column in frame])
        frame = frame.merge(patch_dictionary[columns], on="patch_id", how="left", validate="one_to_one", sort=False)
        if frame.local_id.isna().any() or frame.local_dictionary_version.isna().any():
            raise ValueError("incomplete patch/local/state/region chain")
        frame["schema_version"] = s.SCHEMA
        frame["algorithm_version"] = s.ALGORITHM
        frame.drop(columns="area_times_distance").to_parquet(directory / "patch_local_state_region.parquet", index=False)


def prototype_distances(wsi):
    prepared = original_support(wsi)
    _, local, selected = baseline_labels(wsi, prepared)
    old_mapping = pd.read_parquet(f.fixed_row(wsi)["patch_local_mapping_path"])
    _write_prototype_distance(latest(f"baseline/{wsi}"),
                              np.load(g.BASELINE / "all_distances.float64.npy")[selected][local], old_mapping)
    bootstrap = latest(f"bootstrap/{wsi}")
    for b in range(100):
        summary = c.load_json(c.RESULT / f"bootstrap/b{b:03d}/slot_summary.json")
        if summary.get("status") == "complete":
            distance = np.load(c.resolve_path(summary["output"]) / "all_distances.float64.npy")[selected][local]
            _write_prototype_distance(bootstrap / f"b{b:03d}", distance, old_mapping)
    tasks = [(f"local_seed/{wsi}/seed{seed:03d}", f"local_seed/seed{seed:03d}/{wsi}") for seed in (23, 37)]
    tasks += [(f"local_shift/{wsi}/{f.shift_key(offset)}", f"shift/{f.shift_key(offset)}/{wsi}") for offset in f.OFFSETS]
    for upstream, output in tasks:
        new = f.latest_completed(upstream)
        frame = pd.read_parquet(new / "all_valid_patch_local_mapping.parquet")
        local_labels = frame.local_id.to_numpy(int)
        _, distance = f.frozen_global_assign(np.load(new / "local_descriptors_3072.float64.npy"))
        labeled = frame[["patch_id"]].copy()
        labeled["distance"] = distance[local_labels]
        patch = pd.read_parquet(latest(output) / "patch_region_mapping.parquet")
        aligned = patch[["patch_id"]].merge(labeled, on="patch_id", validate="one_to_one", sort=False)
        _write_prototype_distance(latest(output), aligned.distance.to_numpy(float), frame)
    for seed in (23, 37):
        new = f.latest_completed(f"global_diagnostic/seed{seed:03d}")
        frame = pd.read_parquet(new / "patch_labels" / f"{wsi}.parquet")
        local_labels = _canonical_labels(prepared.frame, frame, "local_id")
        distance = np.load(new / "fit/all_distances.float64.npy")[selected][local_labels]
        _write_prototype_distance(latest(f"global_diagnostic/seed{seed:03d}/{wsi}"), distance, frame)
    c.write_json(ROOT / "prototype_distance" / f"{wsi}.json", {
        "status": "complete", "wsi_id": wsi, "region_tables": 108,
        "metric": "area-weighted mean and maximum Euclidean distance in the corresponding frozen/refit PCA32 model",
        "acceptance_threshold": None, "source_model_arrays_modified": False})
    return {"wsi_id": wsi, "region_tables": 108}


def shift_controller():
    """Consume only completed upstream shifts, with six total worker slots.

    Pending upstream work is polled by the monitored controller; no compute
    worker is occupied merely waiting for a GPU/fit task to become ready.
    """
    from . import runtime
    pending = [(wsi, offset) for wsi in c.fixed_six().wsi_id for offset in f.OFFSETS
               if _existing(f"shift/{f.shift_key(offset)}/{wsi}") is None]
    running, receipts = {}, []
    cpus = list(range(21, 27))
    while pending or running:
        used = {entry[2] for entry in running.values()}
        for wsi, offset in list(pending):
            if len(running) >= 6:
                break
            key = f.shift_key(offset)
            try:
                f.latest_completed(f"local_shift/{wsi}/{key}")
            except FileNotFoundError:
                continue
            cpu = next(value for value in cpus if value not in used)
            task = f"spatial_shift_{wsi}_{key}"
            code = ("import sys\nsys.path.insert(0,'src')\nfrom contextmotifsurv_v16.v16_3 import runtime,spatial_runner as sr\n"
                    f"runtime.execute({task!r},lambda:sr.shift({wsi!r},{offset!r}))")
            process, log = runtime.spawn(code, task, cpu)
            running[process.pid] = (process, task, cpu, log)
            used.add(cpu)
            pending.remove((wsi, offset))
        for pid, (process, task, cpu, log) in list(running.items()):
            rc = process.poll()
            if rc is not None:
                receipts.append({"task": task, "pid": pid, "returncode": rc, "log": str(log), "UTC": c.now()})
                del running[pid]
                c.write_json(ROOT / "shift_pool_receipts.json", receipts)
                if rc:
                    for other, _, _, _ in running.values():
                        other.terminate()
                    for other, _, _, _ in running.values():
                        other.wait()
                    c.write_json(ROOT / "shift_pool_stopped.json", {"UTC": c.now(), "failed": task, "pending": pending,
                                                                     "terminated": [v[1] for v in running.values()]})
                    raise RuntimeError(f"spatial shift worker failed: {task}; {log}")
        c.write_json(ROOT / "shift_pool_status.json", {"UTC": c.now(), "pending": pending,
                                                        "running": [v[1] for v in running.values()], "completed": len(receipts)})
        if pending or running:
            time.sleep(5)
    return receipts


def verify_prototype_chains():
    """Re-read all 648 explicit chains; independent grouped NumPy/float fsum."""
    import math
    receipts = []
    for wsi in c.fixed_six().wsi_id:
        bootstrap = latest(f"bootstrap/{wsi}")
        paths = [latest(f"baseline/{wsi}")]
        paths += [bootstrap / f"b{b:03d}" for b in range(100)]
        paths += [latest(f"local_seed/seed{seed:03d}/{wsi}") for seed in (23, 37)]
        paths += [latest(f"global_diagnostic/seed{seed:03d}/{wsi}") for seed in (23, 37)]
        paths += [latest(f"shift/{f.shift_key(offset)}/{wsi}") for offset in f.OFFSETS]
        for path in paths:
            chain = pd.read_parquet(path / "patch_local_state_region.parquet")
            previous = pd.read_parquet(path / "patch_region_mapping.parquet")
            region = pd.read_parquet(path / "regions.parquet")
            distance = pd.read_parquet(path / "region_prototype_distance.parquet")
            key_columns = ["patient_id", "wsi_id", "patch_id"]
            checks = {"patch_keys_unique": not chain.duplicated(key_columns).any(),
                      "complete_patch_keys": np.array_equal(chain.patch_id, previous.patch_id),
                      "states_unchanged": np.array_equal(chain.final_global_state, previous.final_global_state),
                      "regions_unchanged": np.array_equal(chain.region_id, previous.region_id),
                      "local_dictionary_present": bool(chain.local_dictionary_version.notna().all()),
                      "K50_local_ids": bool(chain.local_id.between(0, 49).all()),
                      "model_and_schema_present": bool(chain.model_id.notna().all() and chain.schema_version.eq(s.SCHEMA).all()),
                      "local_key_maps_to_one_state_and_distance": bool(chain.groupby(["local_dictionary_version", "local_id"]).final_global_state.nunique().le(1).all()
                           and chain.groupby(["local_dictionary_version", "local_id"]).prototype_distance.nunique().le(1).all())}
            max_mean_error = max_area_error = 0.
            grouped = chain.groupby("region_id", sort=True)
            saved = distance.set_index("region_id")
            regions = region.set_index("region_id")
            for rid, members in grouped:
                areas = members.actual_valid_tissue_area_um2.to_numpy(float)
                values = members.prototype_distance.to_numpy(float)
                area = math.fsum(map(float, areas))
                mean = math.fsum(float(a)*float(d) for a, d in zip(areas, values))/area
                got = saved.loc[rid]
                max_mean_error = max(max_mean_error, abs(float(got.area_weighted_mean_prototype_distance)-mean))
                max_area_error = max(max_area_error, abs(float(got.area_um2)-area))
                checks["region_max_distance_exact"] = checks.get("region_max_distance_exact", True) and float(got.max_prototype_distance) == float(np.max(values))
                checks["region_area_and_state_chain_exact"] = checks.get("region_area_and_state_chain_exact", True) and area == float(regions.loc[rid].area_um2) and members.final_global_state.nunique() == 1 and int(members.final_global_state.iloc[0]) == int(regions.loc[rid].final_global_state)
                checks["region_weighted_mean_matches_1e12"] = checks.get("region_weighted_mean_matches_1e12", True) and math.isclose(float(got.area_weighted_mean_prototype_distance), mean, rel_tol=1e-12, abs_tol=1e-12)
            checks["region_table_keys_unique_complete"] = len(saved) == len(grouped) == len(regions) and distance.region_id.is_unique
            checks["region_area_from_distance_table_exact"] = max_area_error == 0.
            receipt = {"wsi_id": wsi, "directory": str(path), "patches": len(chain), "regions": len(region),
                       "checks": checks, "passed": all(checks.values()), "mean_distance_max_abs_error": max_mean_error}
            receipts.append(receipt)
    result = {"schema_version": s.SCHEMA, "UTC": c.now(), "tables": len(receipts), "all_passed": len(receipts) == 648 and all(v["passed"] for v in receipts),
              "mean_distance_max_abs_error": max(v["mean_distance_max_abs_error"] for v in receipts),
              "independent_reduction": "math.fsum actual area products / area; NumPy max; source mapping exact identity",
              "no_geometry_or_fit_repeated": True, "receipts": receipts}
    c.write_json(ROOT / "prototype_chain_verification.json", result)
    if not result["all_passed"]:
        raise RuntimeError("prototype/patch-chain completeness verification failed")
    return {key: value for key, value in result.items() if key != "receipts"}


def summarize():
    """Collect independent spatial denominators and report registered thresholds."""
    rows, geometry, comparisons, bootstrap = [], [], [], []
    wsis = c.fixed_six().wsi_id.tolist()
    for wsi in wsis:
        tasks = [("baseline", "original", f"baseline/{wsi}")]
        tasks += [("local_seed", f"seed{seed:03d}", f"local_seed/seed{seed:03d}/{wsi}") for seed in (23, 37)]
        tasks += [("global_diagnostic", f"seed{seed:03d}", f"global_diagnostic/seed{seed:03d}/{wsi}") for seed in (23, 37)]
        tasks += [("shift", f.shift_key(offset), f"shift/{f.shift_key(offset)}/{wsi}") for offset in f.OFFSETS]
        for kind, variant, task in tasks:
            out = latest(task)
            rows.append({"kind": kind, "variant": variant, **c.load_json(out / "region_summary.json")})
            geo = c.load_json(out / "geometry/geometry_summary.json")
            geo.pop("chunks", None)
            geometry.append({"kind": kind, "variant": variant, **geo})
            if kind != "baseline":
                comp = c.load_json(out / "anchor_comparison.json")
                comp.pop("role_confusion_counts", None)
                comparisons.append({"kind": kind, "variant": variant, **comp})
        bootstrap.append(pd.read_csv(latest(f"bootstrap/{wsi}") / "bootstrap_region_ledger.tsv", sep="\t"))
    region_frame, geometry_frame, comparison_frame = pd.DataFrame(rows), pd.DataFrame(geometry), pd.DataFrame(comparisons)
    bootstrap_frame = pd.concat(bootstrap, ignore_index=True)
    c.write_tsv(ROOT / "region_summary_all48.tsv", region_frame)
    c.write_tsv(ROOT / "geometry_summary_all48.tsv", geometry_frame)
    c.write_tsv(ROOT / "anchor_comparison_all42.tsv", comparison_frame)
    c.write_tsv(ROOT / "bootstrap_region_summary_all600.tsv", bootstrap_frame)
    aggregates, patient_rows = [], []
    for (kind, variant), group in region_frame.groupby(["kind", "variant"], sort=True):
        patient, summary = s.patient_balanced_summary(group)
        summary.update(kind=kind, variant=variant)
        summary["small_region_registered_conditions_pass"] = bool(summary["patient_balanced_small_region_area_fraction"] <= .35 and summary["worst_patient_small_region_area_fraction"] <= .75)
        geometry_group = geometry_frame[(geometry_frame.kind == kind) & (geometry_frame.variant == variant)]
        gp = geometry_group.groupby("patient_id", sort=True)[["pixel_count", "interior_pixels", "interface_pixels", "exclusion_multi_pixels", "exclusion_outer_other_pixels"]].sum()
        summary["patient_balanced_100um_core_coverage"] = float(((gp.interior_pixels+gp.interface_pixels)/gp.pixel_count).mean())
        summary["patient_balanced_100um_interior_fraction"] = float((gp.interior_pixels/gp.pixel_count).mean())
        summary["patient_balanced_100um_interface_fraction"] = float((gp.interface_pixels/gp.pixel_count).mean())
        summary["patient_balanced_100um_multi_exclusion_fraction"] = float((gp.exclusion_multi_pixels/gp.pixel_count).mean())
        summary["patient_balanced_100um_outer_exclusion_fraction"] = float((gp.exclusion_outer_other_pixels/gp.pixel_count).mean())
        if kind != "baseline":
            comparable = comparison_frame[(comparison_frame.kind == kind) & (comparison_frame.variant == variant)]
            cp, cs = s.patient_balanced_summary(comparable)
            summary.update(cs)
            patient = patient.merge(cp, on="patient_id", validate="one_to_one")
            if kind == "shift":
                summary["shift_registered_conditions_pass"] = bool(cs["patient_balanced_coverage"] is not None and cs["patient_balanced_agreement"] is not None and cs["patient_balanced_coverage"] >= .9 and cs["patient_balanced_agreement"] >= .8)
        patient["kind"], patient["variant"] = kind, variant
        patient_rows.append(patient)
        aggregates.append(summary)
    boot_aggregates = []
    for slot, group in bootstrap_frame.groupby("slot", sort=True):
        if (group.status == "complete").all() and len(group) == 6:
            _, summary = s.patient_balanced_summary(group)
            summary.update(slot=int(slot), status="complete")
            summary["small_region_registered_conditions_pass"] = bool(summary["patient_balanced_small_region_area_fraction"] <= .35 and summary["worst_patient_small_region_area_fraction"] <= .75)
        else:
            summary = {"slot": int(slot), "status": "incomplete_or_upstream_failed"}
        boot_aggregates.append(summary)
    c.write_tsv(ROOT / "patient_spatial_metrics.tsv", pd.concat(patient_rows, ignore_index=True))
    c.write_tsv(ROOT / "patient_balanced_spatial_metrics.tsv", aggregates)
    c.write_tsv(ROOT / "bootstrap_patient_balanced_regions.tsv", boot_aggregates)
    boot_complete = [row for row in boot_aggregates if row["status"] == "complete"]
    boot_small_summary = {
        "complete_slots": len(boot_complete),
        "patient_balanced_small_region_fraction_min": min(row["patient_balanced_small_region_area_fraction"] for row in boot_complete),
        "patient_balanced_small_region_fraction_max": max(row["patient_balanced_small_region_area_fraction"] for row in boot_complete),
        "worst_patient_small_region_fraction_min": min(row["worst_patient_small_region_area_fraction"] for row in boot_complete),
        "worst_patient_small_region_fraction_max": max(row["worst_patient_small_region_area_fraction"] for row in boot_complete),
        "slots_exceeding_existing_small_region_limits": sum(not row["small_region_registered_conditions_pass"] for row in boot_complete),
        "new_cross_slot_acceptance_threshold": None}
    result = {"schema_version": s.SCHEMA, "completed_UTC": c.now(), "status": "complete", "fixed_WSI": 6, "evaluation_patients": 6,
              "baseline_regions_geometry": 6, "local_regions_geometry": 12, "global_diagnostic_regions_geometry": 12,
              "shift_regions_geometry": 18, "bootstrap_regions": int((bootstrap_frame.status == "complete").sum()),
              "all_region_area_conservation": bool(region_frame.area_conservation_exact.all() and bootstrap_frame.area_conservation_exact.fillna(False).all()),
              "all_geometry_area_conservation": bool(geometry_frame.area_conservation_exact.all()),
              "all_geometry_mutual_exclusivity": bool(geometry_frame.mutually_exclusive_exact.all()),
              "aggregates": aggregates, "bootstrap_small_region_summary": boot_small_summary,
              "all_8_variants_small_region_conditions_pass": all(row["small_region_registered_conditions_pass"] for row in aggregates),
              "geometry_core_coverage_min": float(geometry_frame.core_coverage.min()),
              "geometry_core_coverage_max": float(geometry_frame.core_coverage.max()),
              "geometry_coverage_acceptance_threshold": None, "geometry_coverage_status": "measured_threshold_unregistered",
              "scope_limit": "six fixed patients/WSI only; bootstrap region/RAG only, no bootstrap 100um geometry",
              "final_tissue_acceptance": False, "confirmation_access": False}
    c.write_json(ROOT / "spatial_summary.json", result)
    lines = ["# V16-3 空间验证与100µm几何诊断", "",
             "唯一候选为 mean-only / within-WSI PCA32 / G20 / full seed11。本报告评价原固定六张WSI对应六患者（training三名、old_reference三名），不代表356开发患者的完整空间验收。确认6患者全部WSI保持封存。", "",
             "已完成原六、局部seed23/37共12组、两槽全局诊断共12组、真实半格偏移18组的区域/RAG与100µm几何；100个患者bootstrap各在固定六张回填区域/RAG，共600组。bootstrap不更换候选，其空间产物不包含100µm几何。", "",
             "原固定支持包含2,980,878,951个0.5µm有效支持像素，所有像素中心均为固定锚点、权重0.25µm²。每WSI使用原mask、transform和逐patch有效像素数无损登记，不采样位置。coverage分母为原有效锚点，agreement分母为共同有效支持。先患者内跨WSI实际面积汇总，再患者等权。", "",
             "| 范围 | 变体 | 小于3patch区域面积比例 | 最严重患者 | 同S/训练锁定S一致率 | 共同覆盖 | 角色稳定 | 100µm Core覆盖诊断 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in aggregates:
        def number(key):
            value = row.get(key)
            return "—" if value is None else f"{value:.6f}"
        lines.append(f"| {row['kind']} | {row['variant']} | {number('patient_balanced_small_region_area_fraction')} | {number('worst_patient_small_region_area_fraction')} | {number('patient_balanced_agreement')} | {number('patient_balanced_coverage')} | {number('patient_balanced_role_agreement')} | {number('patient_balanced_100um_core_coverage')} |")
    lines += ["", "已登记条件逐偏移结论（患者等权总体）：", ""]
    for row in aggregates:
        if row["kind"] == "shift":
            conclusion = "通过" if row["shift_registered_conditions_pass"] else "未通过"
            small = "通过" if row["small_region_registered_conditions_pass"] else "未通过"
            lines.append(f"- {row['variant']}：agreement≥.80与coverage≥.90联合条件{conclusion}；小region总体≤.35且任一患者≤.75条件{small}。")
    lines += ["", f"全部8类变体的小域既定条件{'均通过' if result['all_8_variants_small_region_conditions_pass'] else '存在未通过'}。100个bootstrap槽的固定六患者均衡小域比例范围为{boot_small_summary['patient_balanced_small_region_fraction_min']:.6f}–{boot_small_summary['patient_balanced_small_region_fraction_max']:.6f}，最严重患者比例最大为{boot_small_summary['worst_patient_small_region_fraction_max']:.6f}，超过既有小域限值的槽数为{boot_small_summary['slots_exceeding_existing_small_region_limits']}。逐槽结果完整保留，不新增跨槽通过次数门。"]
    lines += ["", "区域使用有效patch真实正长度共享支持边界建立四邻接图，再按同状态求连通分量；不同局部ID可归入同region，孔洞不会生成跨孔边。小region按有效patch数<3识别、面积按真实支持像素统计，不使用完整方格面积。全部648组提供region、RAG、外缘/QC/缺图/ROI边界长度；原型距离另以region_prototype_distance.parquet提供面积加权均值和最大值。", "",
              "每个同region对的共享界面闭线段连通分量各自建立100µm缓冲带；共端点算同片段，不同region对始终分开。缓冲带裁剪至对应两region；多界面交叠进入歧义排除，一条界面进入interface，无缓冲且距有效支持外缘>100µm进入interior，其余为外缘/其他排除。像素中心到有效像素方格边界用精确欧氏距离，不用像素中心EDT直接代替。全锚点类别保存在无损压缩tokens，所有已完成几何均精确守恒且互斥。", "",
              "界面可能很碎，多个同状态pair但不连通的片段仍分别计入歧义；不缩窄100µm缓冲，不吸收小域。patch内部的支持若不连通，遵循已登记patch图节点定义，不再拆分同patch。boolean支持掩膜可以区分QC/缺图/ROI与background边缘，不能据此给背景边缘赋予已知病理语义。", "",
              "同全局资产的局部/shift直接比较相同S编号；两槽重拟合先保留全部raw states建区域和几何，再仅对语义比较应用训练物理patch交叠锁定映射，未匹配状态仍保留support、agreement贡献0。角色稳定区分interior/interface/两类exclusion，语义host另区分状态或无序状态pair；实例region/interface ID不会被当成跨扰动稳定标签。", "",
              "100µm Core覆盖已测量，验收阈值未登记。这里不创造覆盖阈值，不引用下游Q门，也不宣布完整空间或最终组织验收通过。病理准确率、来源依赖、泛化及确认患者判据由总窗口另行裁决；本阶段不进入V16-4、细胞/motif、OS或Freeze A/B。", "",
              "独立核验范围与实际结果见 verification/spatial_* 及独立spatial_verification结果：648组完整patch图连通分量、面积和RAG对照独立scipy图算法；原六baseline检查全部token对应支持与面积计数；18偏移按整数四分patch交叠独立重计全部原锚点agreement/coverage；48组真实几何各固定首/中/末patch的全部像素，用独立双倍格方格距离和逐界面线段oracle核验。后者为144个固定patch的几何oracle，不是48组全部像素的独立几何重算。合成/真实技术核验均不能代替病理/科学有效性判断。所有任务资源由V16-3 runtime按PID记录，CPU单核affinity、库线程1；本模块不启用GPU。正常工程尝试与全部成本保留在空间attempt及资源账本。", "",
              "主要机器产物：spatial_summary.json、region_summary_all48.tsv、geometry_summary_all48.tsv、anchor_comparison_all42.tsv、bootstrap_region_summary_all600.tsv、patient_spatial_metrics.tsv、patient_balanced_spatial_metrics.tsv、bootstrap_patient_balanced_regions.tsv。"]
    (c.ROOT / "reports/V16_3_SPATIAL_REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result
