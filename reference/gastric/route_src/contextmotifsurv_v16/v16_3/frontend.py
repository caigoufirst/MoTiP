"""Fixed-six V16-3 front end; no old production entry point is invoked.

All callable tasks are dispatched by the controller's parameter-free Python
launcher.  Each call owns a new attempt directory, including failed attempts.
Scientific primitives come from the accepted single-patch implementation.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from . import common as c

OFFSETS = ((56, 0), (0, 56), (56, 56))
CHECKPOINT = c.ROOT.parents[1] / "datasets/contextmotifsurv_v1_3/models/uni2_h/pytorch_model.bin"
FROZEN_SHARED = c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/shared"
FROZEN_MODEL = c.ROOT / "results/v16_2i_within_wsi_pca_v1/full/fits/seed011"
FRONTEND = c.RESULT / "frontend"


def fixed_assets() -> pd.DataFrame:
    """Read metadata only, subset before resolving any dependency."""
    fixed = c.fixed_six()
    old = pd.read_parquet(c.ROOT / "manifests/v16_2_global_tissue_development_v1/local_asset_manifest.parquet")
    wsis = pd.read_csv(c.ROOT / "manifests/v16_2e_expansion_pca_panel_v1/frozen_frontend_inputs.tsv", sep="\t")
    rows = []
    for item in fixed.itertuples(index=False):
        a = old.loc[old.wsi_id == item.wsi_id]
        w = wsis.loc[wsis.wsi_id == item.wsi_id]
        if len(a) != 1 or len(w) != 1:
            raise RuntimeError("fixed-six metadata is not one row per WSI")
        row = {**a.iloc[0].to_dict(), **w.iloc[0].to_dict(), "role": item.role}
        for key in ("wsi_path", "acquisition_manifest_path", "feature_mapping_path",
                    "descriptor_path", "cluster_summary_path", "patch_local_mapping_path"):
            row[key] = str(c.resolve_path(row[key]))
        sample = c.ROOT / "manifests/v16_2_global_tissue_development_v1/fit_samples" / f"{item.wsi_id}.tsv"
        if row["source_run_id"] == "v16_1_single_patch_trial_v3":
            sample = c.ROOT / "manifests/v16_1_single_patch_trial_v3" / f"fit_sample_{item.wsi_id}.tsv"
        row["fit_sample_path"] = str(sample)
        row["feature_dir"] = str(Path(row["feature_mapping_path"]).parent)
        row["acquisition_dir"] = str(Path(row["acquisition_manifest_path"]).parent)
        row["baseline_local_dir"] = str(Path(row["descriptor_path"]).parent)
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(result) != 6 or result.patient_id.nunique() != 6:
        raise RuntimeError("fixed-six scope mismatch")
    return result


def fixed_row(wsi_id: str) -> dict[str, Any]:
    if wsi_id not in set(c.fixed_six().wsi_id):
        raise ValueError(f"WSI outside authorized fixed six: {wsi_id}")
    return fixed_assets().set_index("wsi_id").loc[wsi_id].to_dict() | {"wsi_id": wsi_id}


def prepare_frontend_inputs() -> dict[str, Any]:
    """Persist mapped fixed-six dependencies and validate original sample keys.

    This reads only already migrated metadata/mappings, without pixel access,
    recomputing old features, or rebuilding historical hashes.
    """
    assets = fixed_assets()
    results = []
    for row in assets.to_dict("records"):
        mapping = pd.read_parquet(row["feature_mapping_path"]).sort_values("feature_row", kind="stable").reset_index(drop=True)
        sample = pd.read_csv(row["fit_sample_path"], sep="\t").sort_values("sample_order", kind="stable")
        fit_rows = sample.feature_row.to_numpy(dtype=np.int64)
        matrix = np.load(Path(row["feature_dir"]) / "x112_l2.float64.npy", mmap_mode="r")
        checks = {"canonical_features": mapping.feature_row.tolist() == list(range(len(mapping))),
                  "feature_shape_dtype": matrix.shape == (len(mapping), 1536) and matrix.dtype == np.float64,
                  "fixed_sample_unique": len(np.unique(fit_rows)) == len(fit_rows),
                  "sample_patch_keys_exact": np.array_equal(mapping.iloc[fit_rows].patch_id, sample.patch_id),
                  "fixed_sample_rule_preserved": np.array_equal(fit_rows, base.canonical_sample_indices(len(mapping))),
                  "mapping_scope": set(mapping.wsi_id) == {row["wsi_id"]}}
        if not all(checks.values()):
            raise RuntimeError(f"fixed-six original input mismatch: {row['wsi_id']} {checks}")
        results.append({"wsi_id": row["wsi_id"], "positions": len(mapping), "sample_positions": len(sample),
                        "checks": checks})
    c.write_tsv(c.MANIFEST / "frontend_fixed_six_mapped_inputs.tsv", assets)
    report = {"UTC": c.now(), "status": "passed", "checks": results,
              "original_feature_values_recomputed": False, "WSI_header_or_pixel_reads": 0,
              "historical_hashes_rebuilt": False}
    c.write_json(c.RESULT / "frontend_input_verification.json", report)
    return report


def shift_key(offset: tuple[int, int]) -> str:
    offset = tuple(int(v) for v in offset)
    if offset not in OFFSETS:
        raise ValueError("offset outside the three registered true half-grid shifts")
    return f"dx{offset[0]:03d}_dy{offset[1]:03d}"


@contextlib.contextmanager
def attempt(task: str):
    c.assert_authorized()
    root = FRONTEND / task
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        output = root / f"attempt{number:03d}"
        try:
            output.mkdir()
            break
        except FileExistsError:
            number += 1
    started, cpu_started = time.monotonic(), time.process_time()
    meta = {"task": task, "attempt": number, "run_id": c.RUN_ID,
            "started_UTC": c.now(), "pid": os.getpid(), "status": "running",
            "scientific_configuration_unchanged": True, "output_dir": str(output)}
    c.write_json(output / "attempt.json", meta)
    try:
        yield output, meta
        meta["status"] = "complete"
    except BaseException as error:
        meta.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        meta.update(finished_UTC=c.now(), wall_seconds=time.monotonic() - started,
                    cpu_seconds=time.process_time() - cpu_started,
                    output_bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file()))
        c.write_json(output / "attempt.json", meta)


def latest_completed(task: str) -> Path:
    paths = sorted((FRONTEND / task).glob("attempt*/attempt.json"))
    for path in reversed(paths):
        if c.load_json(path)["status"] == "complete":
            return path.parent
    raise FileNotFoundError(f"no complete attempt: {task}")


def _existing_summary(task: str, filename: str):
    try:
        path = latest_completed(task) / filename
    except FileNotFoundError:
        return None
    return c.load_json(path)


def _check_slide_stat(row):
    path = Path(row["wsi_path"])
    if path.stat().st_size != int(row["size_bytes"]):
        raise RuntimeError("fixed-six migrated WSI size differs from frozen metadata")
    return path


def _identity(gpu_uuid: str | None = None):
    import psutil
    process = psutil.Process()
    if process.name() != "python" or process.cmdline() != ["python"]:
        raise RuntimeError("raw comm and command must both be exactly python")
    if len(os.sched_getaffinity(0)) > 2:
        raise RuntimeError("front-end PID affinity exceeds two logical CPUs")
    if gpu_uuid and os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid:
        raise RuntimeError("GPU UUID differs from controller assignment")
    return {"pid": process.pid, "comm": process.name(), "cmdline": process.cmdline(),
            "affinity": sorted(os.sched_getaffinity(0))}


def bounded_frontend_test(gpu_uuid: str, batch_size: int = 8) -> dict[str, Any]:
    """Eight pre-existing first-WSI positions, real RGB/QC and frozen UNI replay.

    The test performs no K50 fit and never expands to another WSI.  Historical
    UNI differences are reported (devices/batches can differ); same-batch replay
    is evaluated at the accepted 1e-12 tolerance.
    """
    import openslide
    import torch
    if batch_size != 8:
        raise ValueError("bounded front-end test is fixed at eight positions")
    wsi_id = str(c.fixed_six().iloc[0].wsi_id)
    row = fixed_row(wsi_id)
    with attempt("bounded_compatibility") as (out, receipt):
        _identity(gpu_uuid)
        mapping = pd.read_parquet(row["feature_mapping_path"]).sort_values("feature_row", kind="stable").iloc[:8]
        images, qc = [], []
        with openslide.OpenSlide(str(_check_slide_stat(row))) as slide:
            header_mpp = [float(slide.properties[f"openslide.mpp-{axis}"]) for axis in ("x", "y")]
            if not np.allclose(header_mpp, [float(row["mpp_x"]), float(row["mpp_y"])], rtol=0, atol=1e-12):
                raise RuntimeError("WSI header MPP differs from frozen metadata")
            for item in mapping.itertuples(index=False):
                image = base._read_box_rgb(slide, base._core_box_from_manifest_row(item))
                metrics, mask = base.measure_image_qc(image)
                reasons = base.core_qc_reasons(metrics)
                area = float(mask.sum()) * 0.25
                qc.append({"patch_id": item.patch_id, **metrics.__dict__, "reasons": list(reasons),
                           "area_um2": area, "area_exact_cached": area == item.effective_valid_tissue_area_um2})
                images.append(image)
        c.write_tsv(out / "positions.tsv", mapping)
        c.write_json(out / "pixel_qc.json", qc)
        receipt.update(positions=8, new_pixel_reads=8, GPU_UUID=gpu_uuid,
                       inference_calls=0, pixel_QC_complete=True)
        if not all(not q["reasons"] and q["area_exact_cached"] for q in qc):
            raise RuntimeError("real pixel QC/support replay differs from accepted cache")
        device, identity = base.configure_torch(gpu_uuid)
        loaded = time.monotonic()
        model = base.build_uni2(CHECKPOINT, device)
        load_seconds = time.monotonic() - loaded
        inferred = time.monotonic()
        first = base.infer_rgb_batch(model, images, device)
        receipt["inference_calls"] = 1
        second = base.infer_rgb_batch(model, images, device)
        receipt["inference_calls"] = 2
        torch.cuda.synchronize(device)
        infer_seconds = time.monotonic() - inferred
        normalized = base.normalize_core(first)
        historical = np.load(Path(row["feature_dir"]) / "z112.float32.npy", mmap_mode="r")[:8]
        checks = {"same_batch_replay_1e_12": bool(np.allclose(first, second, atol=1e-12, rtol=1e-12)),
                  "same_batch_replay_exact": bool(np.array_equal(first, second)),
                  "finite_1536D": bool(first.shape == (8, 1536) and np.isfinite(first).all()),
                  "L2_norm_1e_12": bool(np.allclose(np.linalg.norm(normalized, axis=1), 1, atol=1e-12, rtol=1e-12)),
                  "pixel_QC_effective_area_replay_exact": True}
        result = {"wsi_id": wsi_id, "positions": 8, "inference_calls": 2, "new_pixel_reads": 8,
                  "model_load_seconds": load_seconds, "infer_seconds": infer_seconds,
                  "process_identity": identity, "GPU_UUID": gpu_uuid,
                  "peak_allocated_GPU_bytes": int(torch.cuda.max_memory_allocated(device)),
                  "historical_raw_max_abs_difference_diagnostic": float(np.max(np.abs(first - historical))),
                  "checks": checks, "output_dir": str(out)}
        c.write_json(out / "bounded_frontend_summary.json", result)
        receipt.update(positions=8, new_pixel_reads=8, inference_calls=2, GPU_UUID=gpu_uuid)
        if not all(value for name, value in checks.items() if name != "same_batch_replay_exact"):
            raise RuntimeError("bounded front-end numerical replay failed")
        del model
        torch.cuda.empty_cache()
    return result


def frozen_global_assign(descriptors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(descriptors[:, :1536], dtype=np.float64)
    mean = np.load(FROZEN_SHARED / "scaler_mean.float64.npy")
    scale = np.load(FROZEN_SHARED / "scaler_std.float64.npy")
    basis = np.load(FROZEN_SHARED / "pca_basis_32.float64.npy")
    centers = np.load(FROZEN_MODEL / "global_centers_PCA32.float64.npy")
    projected = ((x - mean) / scale) @ basis.T
    return base.nearest_centers(projected, centers)


def acquire_shift(wsi_id: str, offset: tuple[int, int]) -> dict[str, Any]:
    """Read every new grid cell, preserving its QC and exact support pixels.

    Passing RGB images are saved in canonical order as uint8, without further
    transforms. This lets UNI consume exactly the RGB measured by QC and avoids
    a second WSI decode. No subprocess or unbounded pool is created.
    """
    import openslide
    offset = tuple(int(v) for v in offset)
    key = shift_key(offset)
    row = fixed_row(wsi_id)
    _identity()
    existing = _existing_summary(f"acquisition/{wsi_id}/{key}", "acquisition_summary.json")
    if existing is not None:
        return existing
    with attempt(f"acquisition/{wsi_id}/{key}") as (out, receipt):
        path = _check_slide_stat(row)
        header = base.slide_header(path)
        mpp_x, mpp_y = float(header["mpp_x"]), float(header["mpp_y"])
        if not np.allclose([mpp_x, mpp_y], [row["mpp_x"], row["mpp_y"]], rtol=0, atol=1e-12):
            raise RuntimeError("actual header MPP differs from frozen fixed-six metadata")
        width, height = header["dimensions_level0"]
        ncols = int(math.floor((width * mpp_x - offset[0]) / 112))
        nrows = int(math.floor((height * mpp_y - offset[1]) / 112))
        if min(ncols, nrows) < 1:
            raise RuntimeError("shifted physical grid is empty")
        shape = (nrows * 224, ncols * 28)
        raw = np.lib.format.open_memmap(out / "raw_core_support_global_0p5um.packbits.npy",
                                       mode="w+", dtype=np.uint8, shape=shape)
        effective = np.lib.format.open_memmap(out / "effective_core_support_global_0p5um.packbits.npy",
                                             mode="w+", dtype=np.uint8, shape=shape)
        raw[:] = 0
        effective[:] = 0
        grid_version = f"v16_origin_{offset[0]}_{offset[1]}um_half_open_core112_target0p5_v1"
        records, reason_counts = [], {}
        valid_count, new_reads = 0, 0
        with openslide.OpenSlide(str(path)) as slide, (out / "valid_rgb.uint8.bin").open("xb") as rgb_file:
            for index in range(nrows * ncols):
                ir, ic = divmod(index, ncols)
                cx, cy = offset[0] + (ic + .5) * 112, offset[1] + (ir + .5) * 112
                box = base.physical_read_box(center_x_um=cx, center_y_um=cy, edge_um=112,
                                            mpp_x=mpp_x, mpp_y=mpp_y, dimensions=(width, height))
                metrics, read_error = None, None
                packed = np.zeros((224, 28), dtype=np.uint8)
                image = None
                if box.in_bounds:
                    new_reads += 1
                    receipt["new_pixel_reads"] = new_reads
                    try:
                        image = base._read_box_rgb(slide, box)
                        metrics, mask = base.measure_image_qc(image)
                        packed = base.pack_support(mask)
                    except Exception as error:
                        read_error = f"{type(error).__name__}:{error}"
                reasons = base.core_qc_reasons(metrics, in_bounds=box.in_bounds, read_error=read_error)
                pixels = int(np.unpackbits(packed, bitorder="little").sum())
                raw[ir * 224:(ir + 1) * 224, ic * 28:(ic + 1) * 28] = packed
                passed = not reasons
                if passed:
                    effective[ir * 224:(ir + 1) * 224, ic * 28:(ic + 1) * 28] = packed
                    rgb_file.write(image.tobytes(order="C"))
                for reason in reasons:
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                rec = {"route_namespace": base.ROUTE_ID, "patient_id": row["patient_id"],
                       "wsi_id": wsi_id, "grid_version": grid_version,
                       "global_grid_row": ir, "global_grid_column": ic,
                       "patch_id": f"{wsi_id}|v16grid_{key}|r{ir:05d}|c{ic:05d}",
                       "center_x_um": cx, "center_y_um": cy,
                       "center_x_level0_px": box.center_x_level0_px,
                       "center_y_level0_px": box.center_y_level0_px,
                       "core_read_x0_level0_px": box.x0, "core_read_y0_level0_px": box.y0,
                       "core_read_width_level0_px": box.width, "core_read_height_level0_px": box.height,
                       "core_realized_center_error_x_um": box.realized_center_x_um - cx,
                       "core_realized_center_error_y_um": box.realized_center_y_um - cy,
                       "native_mpp_x": mpp_x, "native_mpp_y": mpp_y,
                       "mpp_source": "openslide.properties", "qc_pass": passed,
                       "qc_status": "passed" if passed else "excluded",
                       "qc_exclusion_reasons": "|".join(reasons), "core_read_error": read_error,
                       "boundary_type": "none" if passed else ("missing_image" if read_error or not box.in_bounds else "qc_hole"),
                       "raw_support_pixels_0p5um": pixels,
                       "actual_valid_tissue_area_um2": pixels * .25,
                       "effective_valid_tissue_area_um2": pixels * .25 if passed else 0.,
                       "feature_row": valid_count if passed else -1,
                       "representation_version": base.REPRESENTATION_VERSION,
                       "qc_version": base.QC_VERSION}
                for name in base.QC_METRIC_NAMES:
                    rec[f"core_{name}"] = None if metrics is None else float(getattr(metrics, name))
                records.append(rec)
                valid_count += int(passed)
                if (index + 1) % 1024 == 0:
                    c.write_json(out / "progress.json", {"UTC": c.now(), "nominal_done": index + 1,
                                                         "nominal_total": nrows * ncols, "valid": valid_count})
        raw.flush()
        effective.flush()
        del raw, effective
        frame = pd.DataFrame(records)
        if frame.patch_id.duplicated().any() or len(frame) != nrows * ncols:
            raise RuntimeError("shift nominal-grid primary key mismatch")
        frame.to_parquet(out / "full_grid_core_only_patch_manifest.parquet", index=False)
        valid = frame.loc[frame.qc_pass].reset_index(drop=True)
        valid.to_parquet(out / "valid_patch_manifest.parquet", index=False)
        expected_bytes = valid_count * 224 * 224 * 3
        if (out / "valid_rgb.uint8.bin").stat().st_size != expected_bytes:
            raise RuntimeError("RGB byte count disagrees with the fixed canonical valid set")
        selected = base.canonical_sample_indices(valid_count, cap=20_000, seed=11)
        sample = valid.iloc[selected][["patient_id", "wsi_id", "grid_version", "global_grid_row",
                                      "global_grid_column", "patch_id", "feature_row"]].copy()
        sample["sample_order"] = np.arange(len(sample), dtype=np.int64)
        c.write_tsv(out / "fit_sample.tsv", sample)
        # Sampling is frozen before feature extraction or the local fit.
        c.write_json(out / "fit_sample_registration.json", {"UTC": c.now(), "status": "locked_before_UNI_and_K50",
                      "population_rows": valid_count, "sample_rows": len(sample), "sampling_seed": 11,
                      "cap": 20000, "canonical_order": "grid_row,grid_column", "local_fit_seed": 11})
        raster = {"schema_version": "contextmotifsurv.v16.single_patch_support_raster.1.0.0",
                  "run_id": c.RUN_ID, "wsi_id": wsi_id, "grid_version": grid_version,
                  "qc_version": base.QC_VERSION, "origin_um": list(offset),
                  "pixel_size_um": [.5, .5], "unpacked_shape": [nrows * 224, ncols * 224],
                  "packed_shape": list(shape), "bitorder": "little",
                  "half_open_bounds_um": [offset[0], offset[1], offset[0] + ncols * 112, offset[1] + nrows * 112],
                  "effective_false_meanings": ["background", "qc_hole", "missing_image"],
                  "context_support_or_boundary_used": False}
        c.write_json(out / "support_raster.json", raster)
        summary = {"status": "measured_complete_core_only_new_pixel_reads", "wsi_id": wsi_id,
                   "patient_id": row["patient_id"], "role": row["role"], "offset_um": list(offset),
                   "header": header, "nominal_positions": len(frame), "valid_positions": valid_count,
                   "new_pixel_reads": new_reads, "actual_valid_area_um2": float(valid.effective_valid_tissue_area_um2.sum()),
                   "reason_counts_nonexclusive": reason_counts, "RGB_cache_bytes": expected_bytes,
                   "independent_worker_processes": 1, "output_dir": str(out)}
        c.write_json(out / "acquisition_summary.json", summary)
        receipt.update(new_pixel_reads=new_reads, nominal_positions=len(frame), valid_positions=valid_count,
                       RGB_cache_bytes=expected_bytes)
    return summary


def encode_shift(wsi_id: str, offset: tuple[int, int], gpu_uuid: str, batch_size: int = 32) -> dict[str, Any]:
    """Frozen UNI inference on the real shifted RGB cache; no new WSI reads."""
    import torch
    key = shift_key(offset)
    fixed_row(wsi_id)
    existing = _existing_summary(f"features/{wsi_id}/{key}", "encoder_summary.json")
    if existing is not None:
        return existing
    acquisition = latest_completed(f"acquisition/{wsi_id}/{key}")
    _identity(gpu_uuid)
    if batch_size < 1:
        raise ValueError("positive batch size required")
    with attempt(f"features/{wsi_id}/{key}") as (out, receipt):
        valid = pd.read_parquet(acquisition / "valid_patch_manifest.parquet")
        if not len(valid) or valid.feature_row.tolist() != list(range(len(valid))):
            raise RuntimeError("shift valid feature order is empty or noncanonical")
        images = np.memmap(acquisition / "valid_rgb.uint8.bin", mode="r", dtype=np.uint8,
                           shape=(len(valid), 224, 224, 3))
        device, identity = base.configure_torch(gpu_uuid)
        loaded = time.monotonic()
        model = base.build_uni2(CHECKPOINT, device)
        model_load_seconds = time.monotonic() - loaded
        raw = np.lib.format.open_memmap(out / "z112.float32.npy", mode="w+", dtype=np.float32,
                                       shape=(len(valid), 1536))
        receipt.update(positions=len(valid), encoded_positions=0, GPU_UUID=gpu_uuid, batch_size=batch_size)
        inferred = time.monotonic()
        for start in range(0, len(valid), batch_size):
            end = min(len(valid), start + batch_size)
            raw[start:end] = base.infer_rgb_batch(model, [np.array(x, copy=True) for x in images[start:end]], device)
            receipt["encoded_positions"] = end
            c.write_json(out / "progress.json", {"UTC": c.now(), "encoded": end, "total": len(valid)})
        torch.cuda.synchronize(device)
        infer_seconds = time.monotonic() - inferred
        raw.flush()
        count = min(batch_size, len(valid))
        repeated = base.infer_rgb_batch(model, [np.array(x, copy=True) for x in images[:count]], device)
        torch.cuda.synchronize(device)
        replay = {"positions": count, "same_batch_size": batch_size,
                  "bitwise_equal": bool(np.array_equal(raw[:count], repeated)),
                  "rtol_atol_1e_12": bool(np.allclose(raw[:count], repeated, rtol=1e-12, atol=1e-12))}
        if not replay["rtol_atol_1e_12"]:
            raise RuntimeError("shift UNI same-batch replay failed")
        normalized = base.normalize_core(raw)
        np.save(out / "x112_l2.float64.npy", normalized, allow_pickle=False)
        valid["production_gpu_uuid"] = gpu_uuid
        valid["production_batch_id"] = [f"{wsi_id}|{key}|batch{i // batch_size:06d}" for i in range(len(valid))]
        valid.to_parquet(out / "feature_mapping.parquet", index=False)
        summary = {"status": "complete_replay_passed", "wsi_id": wsi_id, "offset_um": list(offset),
                   "positions": len(valid), "GPU_UUID": gpu_uuid, "batch_size": batch_size,
                   "model_load_seconds": model_load_seconds, "main_encoder_seconds": infer_seconds,
                   "peak_allocated_GPU_bytes": int(torch.cuda.max_memory_allocated(device)),
                   "process_identity": identity, "replay": replay, "new_WSI_reads": 0,
                   "acquisition_dir": str(acquisition), "output_dir": str(out),
                   "normalization": "float64 per-patch L2, no context, no extra local-mean normalization",
                   "checkpoint": str(CHECKPOINT), "checkpoint_existing_registered_sha256": base.CHECKPOINT_SHA256,
                   "tf32": False, "autocast": False, "deterministic_algorithms": True}
        c.write_json(out / "encoder_summary.json", summary)
        receipt.update(positions=len(valid), replay_positions=count, GPU_UUID=gpu_uuid, batch_size=batch_size)
        del model, raw, images, normalized
        torch.cuda.empty_cache()
    return summary


def _fit_local(wsi_id: str, feature_dir: Path, sample_path: Path, out: Path,
               seed: int, dictionary_suffix: str, baseline_local: Path | None,
               receipt: dict[str, Any]) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    row = fixed_row(wsi_id)
    mapping = pd.read_parquet(feature_dir / "feature_mapping.parquet").sort_values("feature_row", kind="stable").reset_index(drop=True)
    sample = pd.read_csv(sample_path, sep="\t")
    matrix = np.load(feature_dir / "x112_l2.float64.npy", mmap_mode="r")
    if matrix.shape != (len(mapping), 1536) or matrix.dtype != np.float64:
        raise RuntimeError("local L2 feature shape or dtype mismatch")
    if mapping.feature_row.tolist() != list(range(len(mapping))) or mapping.patch_id.duplicated().any():
        raise RuntimeError("local feature primary key/order mismatch")
    fit_rows = sample.sort_values("sample_order", kind="stable").feature_row.to_numpy(dtype=np.int64)
    if (len(np.unique(fit_rows)) != len(fit_rows) or np.any(fit_rows < 0) or np.any(fit_rows >= len(mapping))
            or not np.array_equal(mapping.iloc[fit_rows].patch_id.to_numpy(), sample.sort_values("sample_order").patch_id.to_numpy())):
        raise RuntimeError("registered fit sample does not align to unchanged feature cache")
    fit_matrix = np.ascontiguousarray(matrix[fit_rows], dtype=np.float64)
    if base.exact_distinct_rows(fit_matrix) < 50:
        raise RuntimeError("K50 fit sample has fewer than 50 exact distinct vectors")
    started = time.monotonic()
    with threadpool_limits(limits=1):
        receipt.update(local_K50_main_fits=1, seed=seed, positions=len(matrix), fit_started_UTC=c.now())
        model = KMeans(n_clusters=50, init="k-means++", n_init=20, max_iter=300, tol=1e-4,
                       random_state=seed, copy_x=True, algorithm="lloyd").fit(fit_matrix)
        fit_seconds = time.monotonic() - started
        centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        labels, distances = base.nearest_centers(matrix, centers)
        areas = mapping.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
        descriptors, summaries = base.all_member_descriptors(matrix, labels, areas, k=50)
        global_labels, global_distances = frozen_global_assign(descriptors)
        independent_means = np.vstack([np.average(matrix[labels == index], axis=0, weights=areas[labels == index])
                                       for index in range(50)])
        mean_error = float(np.max(np.abs(descriptors[:, :1536] - independent_means)))
        if not np.allclose(descriptors[:, :1536], independent_means, atol=1e-12, rtol=1e-12):
            raise RuntimeError("all-member area-weighted local mean independent verification failed")
    dictionary = f"{c.RUN_ID}|{wsi_id}|{dictionary_suffix}|K50|seed{seed}"
    for rec in summaries:
        rec.update(patient_id=row["patient_id"], wsi_id=wsi_id, role=row["role"],
                   local_dictionary_version=dictionary,
                   local_key=f"{dictionary}|local{rec['local_id']:03d}",
                   final_global_state=int(global_labels[int(rec["local_id"])]))
    mapping["local_dictionary_version"] = dictionary
    mapping["local_id"] = labels
    mapping["distance_to_local_center"] = distances
    mapping["final_global_state"] = global_labels[labels]
    mapping["actual_valid_tissue_area_um2"] = areas
    mapping.to_parquet(out / "all_valid_patch_local_mapping.parquet", index=False)
    c.write_tsv(out / "local_cluster_summary.tsv", summaries)
    for filename, value in (("local_centers_1536.float64.npy", centers), ("all_valid_labels.int32.npy", labels),
                            ("all_valid_distances.float64.npy", distances), ("local_descriptors_3072.float64.npy", descriptors),
                            ("local_mean_1536.float64.npy", descriptors[:, :1536]),
                            ("local_to_frozen_global.int32.npy", global_labels),
                            ("all_valid_global_labels.int32.npy", global_labels[labels])):
        np.save(out / filename, value, allow_pickle=False)
    summary = {"wsi_id": wsi_id, "patient_id": row["patient_id"], "role": row["role"], "status": "passed",
               "population_rows": len(matrix), "fit_sample_rows": len(fit_rows), "local_seed": seed,
               "fit_sample_path": str(sample_path), "feature_dir": str(feature_dir), "output_dir": str(out),
               "fit_parameters": {"K": 50, "init": "k-means++", "n_init": 20, "max_iter": 300,
                                  "tol": 1e-4, "random_state": seed, "algorithm": "lloyd", "sample_weight": None},
               "n_iter_best_initialization": int(model.n_iter_), "fit_seconds": fit_seconds,
               "all_member_assignment_descriptor_seconds": time.monotonic() - started - fit_seconds,
               "effective_area_um2": math.fsum(areas),
               "cluster_effective_area_um2": math.fsum(r["effective_area_um2"] for r in summaries),
               "independent_weighted_mean_max_abs_error": mean_error,
               "mean_definition": "all valid members L2 features weighted by actual effective tissue area; no extra L2",
               "global_assignment": "frozen I full seed11; identical S numbering; no rematching"}
    if baseline_local is not None:
        old_labels = np.load(baseline_local / "all_valid_labels.int32.npy")
        old_desc = np.load(baseline_local / "local_descriptors_3072.float64.npy")
        old_global, _ = frozen_global_assign(old_desc)
        same = old_global[old_labels] == global_labels[labels]
        summary.update(local_ARI_diagnostic=float(adjusted_rand_score(old_labels, labels)),
                       final_global_ARI=float(adjusted_rand_score(old_global[old_labels], global_labels[labels])),
                       final_global_unweighted_agreement=float(same.mean()),
                       final_global_effective_area_agreement=float(areas[same].sum() / areas.sum()))
    c.write_json(out / "local_fit_summary.json", summary)
    c.write_json(out / "local_model.json", {"run_id": c.RUN_ID, "wsi_id": wsi_id,
                 "local_dictionary_version": dictionary, "parameters": summary["fit_parameters"]})
    return summary


def local_seed(wsi_id: str, seed: int) -> dict[str, Any]:
    """One of exactly 6 x {23,37} main fits; unchanged original sample/cache."""
    if seed not in (23, 37):
        raise ValueError("local perturbation seed must be 23 or 37")
    row = fixed_row(wsi_id)
    _identity()
    existing = _existing_summary(f"local_seed/{wsi_id}/seed{seed:03d}", "local_fit_summary.json")
    if existing is not None:
        return existing
    with attempt(f"local_seed/{wsi_id}/seed{seed:03d}") as (out, receipt):
        result = _fit_local(wsi_id, Path(row["feature_dir"]), Path(row["fit_sample_path"]), out,
                            seed, "original_grid", Path(row["baseline_local_dir"]), receipt)
        receipt.update(local_K50_main_fits=1, seed=seed, positions=result["population_rows"])
    return result


def local_shift(wsi_id: str, offset: tuple[int, int]) -> dict[str, Any]:
    """One of exactly 6 x 3 true shifted-grid K50 main fits at local seed11."""
    key = shift_key(offset)
    fixed_row(wsi_id)
    _identity()
    existing = _existing_summary(f"local_shift/{wsi_id}/{key}", "local_fit_summary.json")
    if existing is not None:
        return existing
    feature_dir = latest_completed(f"features/{wsi_id}/{key}")
    acquisition_dir = Path(c.load_json(feature_dir / "encoder_summary.json")["acquisition_dir"])
    with attempt(f"local_shift/{wsi_id}/{key}") as (out, receipt):
        result = _fit_local(wsi_id, feature_dir, acquisition_dir / "fit_sample.tsv", out, 11, key, None, receipt)
        result.update(acquisition_dir=str(acquisition_dir), offset_um=list(offset))
        c.write_json(out / "local_fit_summary.json", result)
        receipt.update(local_K50_main_fits=1, seed=11, positions=result["population_rows"])
    return result


def collect_frontend_ledger() -> pd.DataFrame:
    rows = [c.load_json(p) for p in sorted(FRONTEND.glob("**/attempt.json"))]
    frame = pd.DataFrame(rows)
    c.write_tsv(c.MANIFEST / "frontend_attempt_ledger.tsv", frame)
    return frame
