"""V16-2 production and global tissue-state implementation.

The implementation is independent of the historical v1.3 runners.  It reuses
only audited V16-1 pure numeric/image primitives and the two accepted immutable
V16-1 cache assets.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2 import resources


RUN_ID = "v16_2_global_tissue_development_v1"
ROUTE_ID = base.ROUTE_ID
GRID_VERSION = base.GRID_VERSION
QC_VERSION = base.QC_VERSION
REPRESENTATION_VERSION = base.REPRESENTATION_VERSION
ALGORITHM_VERSION = "v16_2_global_tissue_execution_v1"
LOCAL_DICTIONARY_VERSION = "K50_seed11_single_patch_v16_2"
DIMENSION = 1536
DESCRIPTOR_DIMENSION = 3072
PCA_COMPONENTS = 32
TARGET_PX = 224
TARGET_MPP = 0.5
CORE_UM = 112.0
G_CANDIDATES = (10, 20, 30, 40, 50, 75, 100, 150, 200)
GLOBAL_SEEDS = (11, 23, 37, 53, 71)
REUSED_WSI = (
    "TCGA-3M-AB47-01Z-00-DX1",
    "TCGA-BR-7703-01Z-00-DX1",
)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json_new(path: Path, value: Any) -> None:
    resources.write_json_exclusive(path, value)


def write_parquet_new(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    value.to_parquet(path, index=False)


def write_tsv_new(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    value.to_csv(path, sep="\t", index=False, lineterminator="\n")


def canonical_patch_id(wsi_id: str, row: int, column: int) -> str:
    return f"{wsi_id}|v16grid0|r{row:05d}|c{column:05d}"


def local_dictionary_id(wsi_id: str, source_run_id: str = RUN_ID) -> str:
    return f"{source_run_id}|{wsi_id}|K50|seed11"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def validate_fixed_input(frame: pd.DataFrame) -> None:
    required = {"patient_id", "wsi_id", "role", "relative_path", "wsi_path",
                "exists", "size_bytes", "mpp_x", "mpp_y"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"fixed WSI manifest is missing {sorted(missing)}")
    counts = frame.groupby("role").size().to_dict()
    if counts != {"old_reference": 6, "training": 20}:
        raise ValueError(f"fixed role counts changed: {counts}")
    if frame["patient_id"].duplicated().any() or frame["wsi_id"].duplicated().any():
        raise ValueError("V16-2 fixed input is not one unique WSI per patient")
    if not frame["exists"].astype(bool).all():
        raise ValueError("a fixed WSI is absent")
    if set(REUSED_WSI).difference(frame.loc[frame.role == "training", "wsi_id"]):
        raise ValueError("accepted V16-1 cache patients are not both in training")


_WORKER_SLIDE: Any = None
_WORKER_SLIDE_PATH: str | None = None


def _slide_worker_init(slide_path: str, allowed_cpus: Sequence[int], role: str) -> None:
    global _WORKER_SLIDE, _WORKER_SLIDE_PATH
    resources.initialize_compute_worker(allowed_cpus, role)
    import openslide

    _WORKER_SLIDE_PATH = slide_path
    _WORKER_SLIDE = openslide.OpenSlide(slide_path)


def _acquisition_task(task: tuple[int, int, int, float, float, tuple[int, int]]) -> dict[str, Any]:
    index, row, column, mpp_x, mpp_y, dimensions = task
    center_x_um = (column + 0.5) * CORE_UM
    center_y_um = (row + 0.5) * CORE_UM
    box = base.physical_read_box(
        center_x_um=center_x_um, center_y_um=center_y_um, edge_um=CORE_UM,
        mpp_x=mpp_x, mpp_y=mpp_y, dimensions=dimensions,
    )
    metrics = None
    packed = np.zeros((TARGET_PX, TARGET_PX // 8), dtype=np.uint8)
    read_error = None
    if box.in_bounds:
        try:
            rgb = base._read_box_rgb(_WORKER_SLIDE, box)
            metrics, mask = base.measure_image_qc(rgb)
            packed = base.pack_support(mask)
        except Exception as error:
            read_error = f"{type(error).__name__}:{error}"
    reasons = base.core_qc_reasons(metrics, in_bounds=box.in_bounds, read_error=read_error)
    support_pixels = int(np.unpackbits(packed, bitorder="little").sum())
    return {
        "index": index, "row": row, "column": column,
        "center_x_um": center_x_um, "center_y_um": center_y_um,
        "box": box.__dict__, "metrics": None if metrics is None else metrics.__dict__,
        "reasons": reasons, "read_error": read_error,
        "support_pixels": support_pixels, "packed": packed.tobytes(),
    }


def acquire_wsi(*, patient_id: str, wsi_id: str, slide_path: Path,
                expected_sha256: str, output_dir: Path, registration_sha256: str,
                workers: int, monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    """Read every nominal core using an independent, affinity-limited process pool."""
    output_dir.mkdir(parents=True, exist_ok=False)
    header = base.slide_header(slide_path)
    if sha256_file(slide_path) != expected_sha256:
        raise RuntimeError("WSI content changed after registration")
    rows, columns = int(header["grid_rows"]), int(header["grid_columns"])
    allowed = list(monitor.full_scheduler_cpu_set)
    if workers > min(32, len(allowed)):
        raise ValueError("acquisition worker budget exceeds 32 or scheduler affinity")
    raw_path = output_dir / "raw_core_support_global_0p5um.packbits.npy"
    raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.uint8,
                                    shape=(rows * TARGET_PX, columns * (TARGET_PX // 8)))
    raw[:] = 0
    records: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    tasks = ((index, row, column, float(header["mpp_x"]), float(header["mpp_y"]),
              tuple(header["dimensions_level0"]))
             for index, (row, column) in enumerate(
                 (divmod(index, columns) for index in range(rows * columns))))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=_slide_worker_init,
                             initargs=(str(slide_path), allowed, "acquisition_worker")) as pool:
        with resources.limited_current_process(allowed):
            for result in pool.map(_acquisition_task, tasks, chunksize=8):
                index = int(result["index"])
                row, column = int(result["row"]), int(result["column"])
                if index != row * columns + column:
                    raise RuntimeError("process-pool output did not return in canonical order")
                packed = np.frombuffer(result.pop("packed"), dtype=np.uint8).reshape(
                    TARGET_PX, TARGET_PX // 8)
                raw[row * TARGET_PX:(row + 1) * TARGET_PX,
                    column * (TARGET_PX // 8):(column + 1) * (TARGET_PX // 8)] = packed
                reasons = tuple(result["reasons"])
                for reason in reasons:
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                passed = not reasons
                box = result["box"]
                metrics = result["metrics"]
                support_pixels = int(result["support_pixels"])
                record = {
                    "route_namespace": ROUTE_ID, "patient_id": patient_id,
                    "wsi_id": wsi_id, "grid_version": GRID_VERSION,
                    "global_grid_row": row, "global_grid_column": column,
                    "patch_id": canonical_patch_id(wsi_id, row, column),
                    "center_x_um": result["center_x_um"], "center_y_um": result["center_y_um"],
                    "center_x_level0_px": box["center_x_level0_px"],
                    "center_y_level0_px": box["center_y_level0_px"],
                    "core_read_x0_level0_px": box["x0"], "core_read_y0_level0_px": box["y0"],
                    "core_read_width_level0_px": box["width"],
                    "core_read_height_level0_px": box["height"],
                    "core_realized_center_error_x_um": box["realized_center_x_um"] - result["center_x_um"],
                    "core_realized_center_error_y_um": box["realized_center_y_um"] - result["center_y_um"],
                    "native_mpp_x": float(header["mpp_x"]), "native_mpp_y": float(header["mpp_y"]),
                    "mpp_source": "openslide.properties", "qc_pass": passed,
                    "qc_status": "passed" if passed else "excluded",
                    "qc_exclusion_reasons": "|".join(reasons),
                    "boundary_type": "none" if passed else (
                        "missing_image" if any(reason in {"core_out_of_bounds", "core_read_error", "core_metrics_missing"}
                                               for reason in reasons) else "qc_hole"),
                    "core_read_error": result["read_error"],
                    "raw_support_pixels_0p5um": support_pixels,
                    "actual_valid_tissue_area_um2": support_pixels * TARGET_MPP ** 2,
                    "effective_valid_tissue_area_um2": support_pixels * TARGET_MPP ** 2 if passed else 0.0,
                    "representation_version": REPRESENTATION_VERSION, "qc_version": QC_VERSION,
                    "feature_dimension": None, "production_gpu_uuid": None,
                    "production_batch_id": None,
                }
                for name in base.QC_METRIC_NAMES:
                    record[f"core_{name}"] = None if metrics is None else float(metrics[name])
                records.append(record)
    raw.flush()
    del raw
    frame = pd.DataFrame.from_records(records)
    if len(frame) != rows * columns or frame.patch_id.duplicated().any():
        raise RuntimeError("nominal-grid acquisition is incomplete")
    manifest_path = output_dir / "full_grid_core_only_patch_manifest.parquet"
    write_parquet_new(manifest_path, frame)
    effective_path = output_dir / "effective_core_support_global_0p5um.packbits.npy"
    shutil.copyfile(raw_path, effective_path)
    effective = np.load(effective_path, mmap_mode="r+", allow_pickle=False)
    invalid = frame.loc[~frame.qc_pass.astype(bool), ["global_grid_row", "global_grid_column"]]
    for item in invalid.itertuples(index=False):
        effective[int(item.global_grid_row) * TARGET_PX:(int(item.global_grid_row) + 1) * TARGET_PX,
                  int(item.global_grid_column) * (TARGET_PX // 8):(int(item.global_grid_column) + 1) * (TARGET_PX // 8)] = 0
    effective.flush()
    del effective
    raster = {
        "schema_version": "contextmotifsurv.v16.single_patch_support_raster.1.0.0",
        "run_id": RUN_ID, "wsi_id": wsi_id, "grid_version": GRID_VERSION,
        "qc_version": QC_VERSION, "origin_um": [0.0, 0.0],
        "pixel_size_um": [TARGET_MPP, TARGET_MPP],
        "unpacked_shape": [rows * TARGET_PX, columns * TARGET_PX],
        "packed_shape": [rows * TARGET_PX, columns * (TARGET_PX // 8)], "bitorder": "little",
        "raw_core_support_sha256": sha256_file(raw_path),
        "effective_core_support_sha256": sha256_file(effective_path),
        "effective_false_meanings": ["background", "qc_hole", "missing_image"],
        "context_support_or_boundary_used": False,
    }
    write_json_new(output_dir / "support_raster.json", raster)
    valid = frame.qc_pass.to_numpy(dtype=bool)
    summary = {
        "schema_version": "contextmotifsurv.v16.v16_2_acquisition.1.0.0",
        "algorithm_version": ALGORITHM_VERSION,
        "status": "measured_complete_core_only_new_pixel_reads",
        "run_id": RUN_ID, "registration_sha256": registration_sha256,
        "patient_id": patient_id, "wsi_id": wsi_id, "header": header,
        "wsi_content_sha256": expected_sha256, "nominal_positions": int(len(frame)),
        "valid_positions": int(valid.sum()), "excluded_positions": int((~valid).sum()),
        "encoder_eligible_nonempty_core_valid_set": bool(valid.any()),
        "arbitrary_minimum_patch_count": None,
        "actual_valid_area_um2": math.fsum(frame.loc[valid, "effective_valid_tissue_area_um2"]),
        "reason_counts_nonexclusive": dict(sorted(reason_counts.items())),
        "new_core_pixel_reads": int(len(frame)), "context_reads": 0,
        "independent_cpu_worker_processes": workers,
        "hashes": {"full_grid_core_only_patch_manifest": sha256_file(manifest_path),
                   "raw_core_support": raster["raw_core_support_sha256"],
                   "effective_core_support": raster["effective_core_support_sha256"],
                   "support_raster": sha256_file(output_dir / "support_raster.json")},
        "checks": {"complete_unique_canonical_nominal_grid": True,
                   "all_rules_core_only": True, "actual_area_from_support_pixels": True,
                   "context_not_read": True},
    }
    write_json_new(output_dir / "acquisition_summary.json", summary)
    return summary


class ProcessCoreImageLoader:
    def __init__(self, slide_path: Path, workers: int, allowed_cpus: Sequence[int]) -> None:
        if not 1 <= workers <= 32:
            raise ValueError("invalid process loader worker count")
        self.pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_slide_worker_init,
            initargs=(str(slide_path), list(allowed_cpus), "encoder_decode_worker"),
        )

    def read_rows(self, rows: list[Any]) -> list[np.ndarray]:
        tasks = [(
            int(row.core_read_x0_level0_px), int(row.core_read_y0_level0_px),
            int(row.core_read_width_level0_px), int(row.core_read_height_level0_px),
            float(row.center_x_level0_px), float(row.center_y_level0_px),
            float(row.center_x_um), float(row.center_y_um),
        ) for row in rows]
        return list(self.pool.map(_decode_task, tasks, chunksize=1))

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=False)

    def __enter__(self) -> "ProcessCoreImageLoader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def _decode_task(task: tuple[int, int, int, int, float, float, float, float]) -> np.ndarray:
    box = base.ReadBox(task[0], task[1], task[2], task[3], task[4], task[5], task[6], task[7], True)
    return base._read_box_rgb(_WORKER_SLIDE, box)


def _infer_rows(model: Any, device: Any, loader: ProcessCoreImageLoader,
                frame: pd.DataFrame, batch_size: int, output: np.ndarray | None = None) -> np.ndarray:
    result = output if output is not None else np.empty((len(frame), DIMENSION), dtype=np.float32)
    for start in range(0, len(frame), batch_size):
        stop = min(start + batch_size, len(frame))
        images = loader.read_rows(list(frame.iloc[start:stop].itertuples(index=False)))
        result[start:stop] = base.infer_rgb_batch(model, images, device)
    return result


def encode_wsi(*, wsi_id: str, slide_path: Path, acquisition_dir: Path,
               output_dir: Path, expected_sha256: str, registration_sha256: str,
               checkpoint: Path, gpu_uuid: str, batch_size: int, workers: int,
               execution_policy_sha256: str,
               monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be the registered physical UUID")
    output_dir.mkdir(parents=True, exist_ok=False)
    acquisition = load_json(acquisition_dir / "acquisition_summary.json")
    if not acquisition["encoder_eligible_nonempty_core_valid_set"]:
        raise RuntimeError("empty core-valid set")
    if sha256_file(slide_path) != expected_sha256 or sha256_file(checkpoint) != base.CHECKPOINT_SHA256:
        raise RuntimeError("registered WSI or checkpoint hash changed")
    full = pd.read_parquet(acquisition_dir / "full_grid_core_only_patch_manifest.parquet")
    valid = full.loc[full.qc_pass.astype(bool)].sort_values(
        ["global_grid_row", "global_grid_column"], kind="stable").reset_index(drop=True)
    valid["feature_row"] = np.arange(len(valid), dtype=np.int64)
    allowed = list(monitor.full_scheduler_cpu_set)
    with resources.limited_current_process(allowed):
        device, process_identity = base.configure_torch(gpu_uuid, "cuda:0")
        command_tokens = [token.decode("utf-8", "replace") for token in
                          Path("/proc/self/cmdline").read_bytes().split(b"\0") if token]
        if command_tokens != ["python"]:
            raise RuntimeError(f"GPU command privacy contract failed: {command_tokens!r}")
        process_identity.update({"ppid": os.getppid(), "run_id": RUN_ID,
                                 "script_path": str(Path(__file__).resolve()),
                                 "affinity": sorted(os.sched_getaffinity(0)),
                                 "os_cmdline_nonempty_tokens": command_tokens,
                                 "nvitop_command_exact": "python"})
        load_started = time.monotonic()
        model = base.build_uni2(checkpoint, device)
        model_load_seconds = time.monotonic() - load_started
        raw_path = output_dir / "z112.float32.npy"
        raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32,
                                        shape=(len(valid), DIMENSION))
        with ProcessCoreImageLoader(slide_path, workers, allowed) as loader:
            started = time.monotonic()
            _infer_rows(model, device, loader, valid, batch_size, raw)
            torch.cuda.synchronize(device)
            main_seconds = time.monotonic() - started
            raw.flush()
            replay_count = min(256, len(valid))
            replay_count -= replay_count % batch_size
            if replay_count < batch_size:
                replay_count = min(len(valid), batch_size)
            replay_started = time.monotonic()
            repeated = _infer_rows(model, device, loader, valid.iloc[:replay_count], batch_size)
            torch.cuda.synchronize(device)
            replay_seconds = time.monotonic() - replay_started
    original = np.asarray(raw[:replay_count])
    replay = {"positions": replay_count, "batch_size": batch_size,
              "patch_ids_exact": True, "bitwise_equal": bool(np.array_equal(original, repeated)),
              "rtol_atol_1e_12": bool(np.allclose(original, repeated, rtol=1e-12, atol=1e-12)),
              "original_sha256": sha256_array(original), "reextract_sha256": sha256_array(repeated),
              "wall_seconds": replay_seconds}
    if not replay["rtol_atol_1e_12"]:
        raise RuntimeError("encoder replay failed")
    normalized = base.normalize_core(raw)
    distinct = base.exact_distinct_rows(normalized)
    normalized_path = output_dir / "x112_l2.float64.npy"
    np.save(normalized_path, normalized, allow_pickle=False)
    valid["production_gpu_uuid"] = gpu_uuid
    valid["production_batch_id"] = [f"{wsi_id}|{gpu_uuid}|batch{i // batch_size:06d}"
                                            for i in range(len(valid))]
    mapping_columns = ["route_namespace", "patient_id", "wsi_id", "grid_version",
                       "global_grid_row", "global_grid_column", "patch_id", "center_x_um",
                       "center_y_um", "center_x_level0_px", "center_y_level0_px",
                       "core_read_x0_level0_px", "core_read_y0_level0_px",
                       "core_read_width_level0_px", "core_read_height_level0_px",
                       "native_mpp_x", "native_mpp_y", "raw_support_pixels_0p5um",
                       "effective_valid_tissue_area_um2", "representation_version",
                       "production_gpu_uuid", "production_batch_id", "feature_row"]
    mapping_path = output_dir / "feature_mapping.parquet"
    write_parquet_new(mapping_path, valid[mapping_columns])
    norms = np.linalg.norm(normalized, axis=1)
    summary = {
        "schema_version": "contextmotifsurv.v16.v16_2_encoder.1.0.0",
        "algorithm_version": ALGORITHM_VERSION,
        "status": "complete_replay_passed" if distinct >= 50 else "complete_distinct_gate_failed",
        "run_id": RUN_ID, "registration_sha256": registration_sha256, "wsi_id": wsi_id,
        "positions": int(len(valid)), "raw_shape": [len(valid), DIMENSION],
        "normalized_shape": [len(valid), DIMENSION], "normalized_exact_distinct_rows": distinct,
        "minimum_50_distinct_gate": distinct >= 50, "normalized_row_norm_min": float(norms.min()),
        "normalized_row_norm_max": float(norms.max()), "tf32": False, "autocast": False,
        "deterministic_algorithms": True, "storage_dtype": "float32", "normalized_dtype": "float64",
        "batch_size": batch_size, "independent_cpu_decode_worker_processes": workers,
        "production_gpu_uuid": gpu_uuid, "process_identity": process_identity,
        "model_load_seconds": model_load_seconds, "main_core_encoder_wall_seconds": main_seconds,
        "main_encoder_channels": 1, "main_context_encoder_calls": 0, "replay": replay,
        "cache_metadata": {"run_id": RUN_ID, "representation_version": REPRESENTATION_VERSION,
                           "feature_dimension": DIMENSION, "input_scales_um": [CORE_UM],
                           "qc_scope": "core112_only", "support_version": QC_VERSION,
                           "execution_policy_sha256": execution_policy_sha256,
                           "production_gpu_uuid": gpu_uuid, "production_batch_size": batch_size,
                           "production_cpu_workers": workers,
                           "production_batch_manifest_sha256": sha256_file(mapping_path),
                           "context_features": False, "scale_fusion": False},
        "hashes": {"z112": sha256_file(raw_path), "x112_l2": sha256_file(normalized_path),
                   "feature_mapping": sha256_file(mapping_path), "checkpoint": sha256_file(checkpoint)},
    }
    del repeated, original, normalized, raw, model
    torch.cuda.empty_cache()
    write_json_new(output_dir / "encoder_summary.json", summary)
    return summary


def make_fit_sample(feature_dir: Path, output_path: Path) -> dict[str, Any]:
    mapping = pd.read_parquet(feature_dir / "feature_mapping.parquet").sort_values(
        "feature_row", kind="stable").reset_index(drop=True)
    if mapping.feature_row.tolist() != list(range(len(mapping))):
        raise RuntimeError("feature rows are not canonical")
    indices = base.canonical_sample_indices(len(mapping), cap=20_000, seed=11)
    sample = mapping.iloc[indices][["patient_id", "wsi_id", "grid_version",
                                    "global_grid_row", "global_grid_column", "patch_id",
                                    "feature_row"]].copy()
    sample["sample_order"] = np.arange(len(sample), dtype=np.int64)
    write_tsv_new(output_path, sample)
    return {"population_rows": len(mapping), "sample_rows": len(sample), "seed": 11,
            "sampled_without_replacement": len(mapping) > 20_000,
            "sha256": sha256_file(output_path)}


def fit_local_wsi(*, patient_id: str, wsi_id: str, feature_dir: Path,
                  sample_path: Path, output_dir: Path, registration_sha256: str,
                  monitor: resources.PidResourceMonitor,
                  main_output_dir: Path | None = None) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    output_dir.mkdir(parents=True, exist_ok=False)
    mapping = pd.read_parquet(feature_dir / "feature_mapping.parquet").sort_values(
        "feature_row", kind="stable").reset_index(drop=True)
    sample = pd.read_csv(sample_path, sep="\t")
    matrix = np.load(feature_dir / "x112_l2.float64.npy", mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(mapping), DIMENSION) or matrix.dtype != np.float64:
        raise RuntimeError("local feature cache shape/dtype mismatch")
    if base.exact_distinct_rows(matrix) < 50:
        raise RuntimeError("K50 capacity below 50 exact distinct vectors")
    fit_rows = sample.feature_row.to_numpy(dtype=np.int64)
    allowed = list(monitor.full_scheduler_cpu_set)
    with resources.limited_current_process(allowed), threadpool_limits(limits=1):
        started = time.monotonic()
        model = KMeans(n_clusters=50, init="k-means++", n_init=20, max_iter=300,
                       tol=1e-4, random_state=11, copy_x=True, algorithm="lloyd").fit(
                           np.ascontiguousarray(matrix[fit_rows], dtype=np.float64))
        fit_seconds = time.monotonic() - started
        centers = np.asarray(model.cluster_centers_, dtype=np.float64)
        assigned = time.monotonic()
        labels, distances = base.nearest_centers(matrix, centers)
        areas = mapping.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
        descriptors, cluster_rows = base.all_member_descriptors(matrix, labels, areas, k=50)
        assignment_seconds = time.monotonic() - assigned
    counts = np.bincount(labels, minlength=50)
    if np.any(counts == 0) or centers.shape != (50, DIMENSION):
        raise RuntimeError("local K50 is not complete/nonempty")
    for row in cluster_rows:
        selected = labels == int(row["local_id"])
        row["mean_distance_to_center"] = float(np.mean(distances[selected]))
        row["max_distance_to_center"] = float(np.max(distances[selected]))
        row["patient_id"] = patient_id
        row["wsi_id"] = wsi_id
        row["local_dictionary_version"] = local_dictionary_id(wsi_id)
    outputs = {
        "centers": output_dir / "local_centers_1536.float64.npy",
        "labels": output_dir / "all_valid_labels.int32.npy",
        "distances": output_dir / "all_valid_distances.float64.npy",
        "descriptors": output_dir / "local_descriptors_3072.float64.npy",
    }
    for name, value in (("centers", centers), ("labels", labels),
                        ("distances", distances), ("descriptors", descriptors)):
        np.save(outputs[name], value, allow_pickle=False)
    local_mapping = mapping[["patient_id", "wsi_id", "grid_version", "global_grid_row",
                             "global_grid_column", "patch_id", "feature_row",
                             "effective_valid_tissue_area_um2"]].copy()
    local_mapping["local_dictionary_version"] = local_dictionary_id(wsi_id)
    local_mapping["local_id"] = labels
    local_mapping["distance_to_local_center"] = distances
    mapping_path = output_dir / "all_valid_patch_local_mapping.parquet"
    write_parquet_new(mapping_path, local_mapping)
    cluster_path = output_dir / "local_cluster_summary.tsv"
    write_tsv_new(cluster_path, pd.DataFrame(cluster_rows))
    write_json_new(output_dir / "local_model.json", {
        "schema_version": "contextmotifsurv.v16.v16_2_local_model.1.0.0",
        "run_id": RUN_ID, "wsi_id": wsi_id,
        "local_dictionary_version": local_dictionary_id(wsi_id),
        "parameters": {"K": 50, "init": "k-means++", "n_init": 20,
                       "algorithm": "lloyd", "max_iter": 300, "tol": 1e-4, "seed": 11},
    })
    reloaded = np.load(outputs["centers"], allow_pickle=False)
    reload_labels, reload_distances = base.nearest_centers(matrix, reloaded)
    reload_descriptors, _ = base.all_member_descriptors(matrix, reload_labels, areas, k=50)
    reload_checks = {"centers_exact": bool(np.array_equal(reloaded, centers)),
                     "labels_exact": bool(np.array_equal(reload_labels, labels)),
                     "distances_rtol_atol_1e_12": bool(np.allclose(reload_distances, distances, rtol=1e-12, atol=1e-12)),
                     "descriptors_rtol_atol_1e_12": bool(np.allclose(reload_descriptors, descriptors, rtol=1e-12, atol=1e-12))}
    if not all(reload_checks.values()):
        raise RuntimeError("local export/reload failed")
    replay = None
    if main_output_dir is not None:
        comparisons = {
            "labels_exact": bool(np.array_equal(np.load(main_output_dir / outputs["labels"].name), labels)),
            "centers_rtol_atol_1e_12": bool(np.allclose(np.load(main_output_dir / outputs["centers"].name), centers, rtol=1e-12, atol=1e-12)),
            "distances_rtol_atol_1e_12": bool(np.allclose(np.load(main_output_dir / outputs["distances"].name), distances, rtol=1e-12, atol=1e-12)),
            "descriptors_rtol_atol_1e_12": bool(np.allclose(np.load(main_output_dir / outputs["descriptors"].name), descriptors, rtol=1e-12, atol=1e-12)),
        }
        replay = {"status": "passed" if all(comparisons.values()) else "failed",
                  "checks": comparisons,
                  "bitwise_hash_differences": {key: sha256_file(path) != sha256_file(main_output_dir / path.name)
                                                for key, path in outputs.items()}}
        if replay["status"] != "passed":
            raise RuntimeError("same-input local seed11 replay failed")
    total_area = math.fsum(float(value) for value in areas)
    cluster_area = math.fsum(float(row["effective_area_um2"]) for row in cluster_rows)
    summary = {
        "schema_version": "contextmotifsurv.v16.v16_2_local_fit.1.0.0",
        "algorithm_version": ALGORITHM_VERSION, "status": "passed", "run_id": RUN_ID,
        "registration_sha256": registration_sha256,
        "run_kind": "replay" if main_output_dir is not None else "main",
        "patient_id": patient_id, "wsi_id": wsi_id,
        "population_rows": len(matrix), "fit_sample_rows": len(fit_rows),
        "fit_parameters": {"K": 50, "init": "k-means++", "n_init": 20,
                           "algorithm": "lloyd", "max_iter": 300, "tol": 1e-4, "seed": 11},
        "n_iter_best_initialization": int(model.n_iter_), "nonempty_clusters": int(np.count_nonzero(counts)),
        "minimum_cluster_members": int(counts.min()), "maximum_cluster_members": int(counts.max()),
        "all_valid_positions_assigned_exact": len(labels) == len(mapping),
        "total_effective_area_um2": total_area, "cluster_effective_area_sum_um2": cluster_area,
        "area_conserved_rtol_atol_1e_12": math.isclose(total_area, cluster_area, rel_tol=1e-12, abs_tol=1e-12),
        "center_shape": list(centers.shape), "descriptor_shape": list(descriptors.shape),
        "fit_wall_seconds": fit_seconds, "assignment_descriptor_wall_seconds": assignment_seconds,
        "export_reload": reload_checks, "replay": replay,
        "hashes": {"sample_manifest": sha256_file(sample_path),
                   "feature_mapping": sha256_file(feature_dir / "feature_mapping.parquet"),
                   **{key: sha256_file(path) for key, path in outputs.items()},
                   "all_valid_mapping": sha256_file(mapping_path),
                   "cluster_summary": sha256_file(cluster_path)},
    }
    write_json_new(output_dir / "local_fit_summary.json", summary)
    return summary


def freeze_reference_positions(asset_manifest: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """Freeze label-blind physical positions before any global G fit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "fixed_reference_positions.tsv"
    if output.exists():
        raise FileExistsError(output)
    rows: list[pd.DataFrame] = []
    for asset in asset_manifest.loc[asset_manifest.role == "old_reference"].sort_values(
            ["patient_id", "wsi_id"], kind="stable").itertuples(index=False):
        mapping = pd.read_parquet(asset.patch_local_mapping_path).sort_values(
            ["global_grid_row", "global_grid_column", "patch_id"], kind="stable").reset_index(drop=True)
        if set(mapping.patient_id.astype(str)) != {asset.patient_id}:
            raise RuntimeError("reference asset patient identity mismatch")
        count = min(10_000, len(mapping))
        indices = np.arange(len(mapping), dtype=np.int64) if len(mapping) <= count else np.sort(
            np.random.RandomState(11).choice(len(mapping), size=count, replace=False).astype(np.int64))
        selected = mapping.iloc[indices][["patient_id", "wsi_id", "grid_version",
                                           "global_grid_row", "global_grid_column", "patch_id",
                                           "local_dictionary_version", "local_id",
                                           "effective_valid_tissue_area_um2"]].copy()
        selected["center_x_um"] = (selected.global_grid_column.to_numpy() + 0.5) * CORE_UM
        selected["center_y_um"] = (selected.global_grid_row.to_numpy() + 0.5) * CORE_UM
        selected["reference_sample_seed"] = 11
        selected["reference_population_positions"] = len(mapping)
        selected["reference_sample_order_within_patient"] = np.arange(len(selected), dtype=np.int64)
        rows.append(selected)
    frozen = pd.concat(rows, ignore_index=True)
    if frozen.patient_id.nunique() != 6 or frozen.patch_id.duplicated().any():
        raise RuntimeError("reference freeze did not preserve six unique patient position sets")
    forbidden = {"global_state", "G", "seed", "outcome", "stage"}.intersection(frozen.columns)
    if forbidden:
        raise RuntimeError(f"label/outcome-dependent reference columns forbidden: {forbidden}")
    write_tsv_new(output, frozen)
    training = sorted(asset_manifest.loc[asset_manifest.role == "training", "wsi_id"].astype(str))[:3]
    reference = sorted(asset_manifest.loc[asset_manifest.role == "old_reference", "wsi_id"].astype(str))[:3]
    spatial = pd.DataFrame({"role": ["training"] * 3 + ["old_reference"] * 3,
                            "wsi_id": training + reference,
                            "selection_rule": ["first_three_canonical_per_role"] * 6})
    spatial_path = output_dir / "fixed_spatial_check_wsi.tsv"
    write_tsv_new(spatial_path, spatial)
    summary = {
        "schema_version": "contextmotifsurv.v16.v16_2_reference_freeze.1.0.0",
        "run_id": RUN_ID, "status": "frozen_before_any_G_fit", "sampling_seed": 11,
        "max_positions_per_patient": 10_000, "patients": 6, "positions": len(frozen),
        "positions_per_patient": {str(key): int(value) for key, value in frozen.groupby("patient_id").size().items()},
        "sampling_uses_G_labels_outcome": False,
        "reference_manifest_sha256": sha256_file(output),
        "fixed_spatial_check_wsi_sha256": sha256_file(spatial_path),
    }
    write_json_new(output_dir / "reference_freeze_summary.json", summary)
    return summary


def _canonicalize_svd_rows(vt: np.ndarray, singular_values: np.ndarray) -> np.ndarray:
    """Canonical signs, plus an exact-degeneracy basis independent of LAPACK rotation."""
    basis = np.asarray(vt, dtype=np.float64).copy()
    singular = np.asarray(singular_values, dtype=np.float64)
    start = 0
    while start < len(singular):
        stop = start + 1
        while stop < len(singular) and singular[stop] == singular[start]:
            stop += 1
        if stop - start > 1:
            old = basis[start:stop]
            projector = old.T @ old
            built: list[np.ndarray] = []
            for coordinate in range(projector.shape[1]):
                candidate = projector[:, coordinate].copy()
                for _ in range(2):
                    for prior in built:
                        candidate -= np.dot(candidate, prior) * prior
                norm = float(np.linalg.norm(candidate))
                if norm > np.finfo(np.float64).eps * projector.shape[0] * 8:
                    candidate /= norm
                    built.append(candidate)
                    if len(built) == stop - start:
                        break
            if len(built) != stop - start:
                raise RuntimeError("failed to canonicalize an exactly degenerate SVD subspace")
            basis[start:stop] = np.stack(built)
        for index in range(start, stop):
            absolute = np.abs(basis[index])
            pivot = int(np.flatnonzero(absolute == absolute.max())[0])
            if basis[index, pivot] < 0:
                basis[index] *= -1.0
        start = stop
    return basis


def assemble_global_inputs(asset_manifest: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    records: list[dict[str, Any]] = []
    descriptors: list[np.ndarray] = []
    for asset in asset_manifest.sort_values(["role", "patient_id", "wsi_id"], kind="stable").itertuples(index=False):
        matrix = np.load(asset.descriptor_path, allow_pickle=False)
        summary = pd.read_csv(asset.cluster_summary_path, sep="\t").sort_values("local_id", kind="stable")
        if matrix.shape != (50, DESCRIPTOR_DIMENSION) or summary.local_id.tolist() != list(range(50)):
            raise RuntimeError(f"invalid local descriptor asset: {asset.wsi_id}")
        for local_id in range(50):
            records.append({"patient_id": asset.patient_id, "wsi_id": asset.wsi_id,
                            "role": asset.role, "source_run_id": asset.source_run_id,
                            "local_dictionary_version": asset.local_dictionary_version,
                            "local_id": local_id,
                            "local_key": f"{asset.patient_id}|{asset.wsi_id}|{asset.local_dictionary_version}|{local_id}",
                            "effective_area_um2": float(summary.iloc[local_id].effective_area_um2)})
            descriptors.append(np.asarray(matrix[local_id], dtype=np.float64))
    frame = pd.DataFrame(records)
    matrix = np.stack(descriptors)
    if frame.local_key.duplicated().any() or not np.isfinite(matrix).all():
        raise RuntimeError("global local-cluster inputs are duplicate or nonfinite")
    weights = np.zeros(len(frame), dtype=np.float64)
    training = frame.role == "training"
    patients = sorted(frame.loc[training, "patient_id"].unique())
    if len(patients) != 20 or int(training.sum()) != 1000:
        raise RuntimeError("shared global fit must contain exactly 20*50 training rows")
    for patient in patients:
        selected = training & (frame.patient_id == patient)
        areas = frame.loc[selected, "effective_area_um2"].to_numpy(dtype=np.float64)
        weights[np.flatnonzero(selected)] = (1.0 / len(patients)) * areas / math.fsum(areas)
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=1e-14, abs_tol=1e-14):
        raise RuntimeError("patient-balanced weights do not sum to one")
    return frame, matrix, weights


def fit_global_models(*, asset_manifest: pd.DataFrame, output_dir: Path,
                      registration_sha256: str,
                      monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    """Fit the one frozen training-only scaler/PCA and all capacity-legal G/seeds."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    output_dir.mkdir(parents=True, exist_ok=False)
    input_frame, all_descriptors, all_weights = assemble_global_inputs(asset_manifest)
    training = input_frame.role == "training"
    frame = input_frame.loc[training].reset_index(drop=True)
    matrix = np.ascontiguousarray(all_descriptors[training], dtype=np.float64)
    weights = all_weights[training]
    if set(frame.role) != {"training"} or np.any(weights <= 0):
        raise RuntimeError("reference entered shared-fit input or training weight is nonpositive")
    allowed = list(monitor.full_scheduler_cpu_set)
    with resources.limited_current_process(allowed), threadpool_limits(limits=1):
        mean = np.zeros(DESCRIPTOR_DIMENSION, dtype=np.float64)
        for index in range(len(matrix)):
            mean += float(weights[index]) * matrix[index]
        variance = np.zeros(DESCRIPTOR_DIMENSION, dtype=np.float64)
        for index in range(len(matrix)):
            variance += float(weights[index]) * (matrix[index] - mean) ** 2
        std = np.sqrt(variance)
        constant = np.flatnonzero(std == 0.0).astype(np.int64)
        std[constant] = 1.0
        standardized = (matrix - mean) / std
        weighted = standardized * np.sqrt(weights)[:, None]
        svd_started = time.monotonic()
        _, singular, vt = np.linalg.svd(weighted, full_matrices=False)
        svd_seconds = time.monotonic() - svd_started
        rank_threshold = max(weighted.shape) * np.finfo(np.float64).eps * float(singular[0])
        rank = int(np.count_nonzero(singular > rank_threshold))
        if rank < PCA_COMPONENTS:
            raise RuntimeError(f"weighted PCA rank {rank} is below 32")
        vt = _canonicalize_svd_rows(vt, singular)
        basis = np.ascontiguousarray(vt[:PCA_COMPONENTS])
        scores = standardized @ basis.T
        all_scores = ((all_descriptors - mean) / std) @ basis.T
        if not np.isfinite(scores).all() or not np.isfinite(all_scores).all():
            raise RuntimeError("nonfinite PCA scores")
        shared = output_dir / "shared"
        shared.mkdir()
        for name, value in (("scaler_mean.float64.npy", mean), ("scaler_std.float64.npy", std),
                            ("pca_basis_32x3072.float64.npy", basis),
                            ("singular_values.float64.npy", singular),
                            ("training_scores_1000x32.float64.npy", scores)):
            np.save(shared / name, value, allow_pickle=False)
        input_frame = input_frame.copy()
        input_frame["fit_weight"] = all_weights
        input_frame["pca_row"] = np.arange(len(input_frame), dtype=np.int64)
        inputs_path = shared / "all_local_cluster_inputs.parquet"
        write_parquet_new(inputs_path, input_frame)
        all_scores_path = shared / "all_local_cluster_scores.float64.npy"
        np.save(all_scores_path, all_scores, allow_pickle=False)
        shared_summary = {
            "schema_version": "contextmotifsurv.v16.v16_2_global_shared.1.0.0",
            "run_id": RUN_ID, "registration_sha256": registration_sha256,
            "fit_roles": ["training"], "reference_fit_weight_sum": 0.0,
            "training_patients": 20, "training_local_clusters_M": len(frame),
            "patient_weight_sums": {str(key): float(value) for key, value in input_frame.loc[training].groupby("patient_id").fit_weight.sum().items()},
            "weight_sum": math.fsum(weights), "descriptor_dimension": DESCRIPTOR_DIMENSION,
            "pca_components": PCA_COMPONENTS, "pca_method": "weighted_centered_full_SVD",
            "whitening": False, "randomized": False, "rank": rank,
            "rank_threshold": rank_threshold, "constant_feature_indices": constant.tolist(),
            "svd_wall_seconds": svd_seconds,
            "hashes": {path.name: sha256_file(path) for path in shared.iterdir() if path.is_file()},
        }
        write_json_new(shared / "shared_summary.json", shared_summary)
        ledger: list[dict[str, Any]] = []
        for G in G_CANDIDATES:
            required = 10 * math.ceil(0.8 * G)
            capacity = len(frame) >= required
            for seed in GLOBAL_SEEDS:
                entry = {"G": G, "seed": seed, "M": len(frame),
                         "capacity_required_M": required, "capacity_sufficient": capacity}
                if not capacity:
                    entry.update({"status": "capacity_insufficient", "failure_reason": "M_below_10_times_ceil_0p8G"})
                    ledger.append(entry)
                    continue
                run_dir = output_dir / f"G{G:03d}" / f"seed{seed:03d}"
                run_dir.mkdir(parents=True)
                started = time.monotonic()
                model = KMeans(n_clusters=G, init="k-means++", n_init=20,
                               algorithm="lloyd", max_iter=300, tol=1e-4,
                               random_state=seed, copy_x=True).fit(scores, sample_weight=weights)
                fit_seconds = time.monotonic() - started
                centers = np.asarray(model.cluster_centers_, dtype=np.float64)
                labels, distances = base.nearest_centers(scores, centers)
                all_labels, all_distances = base.nearest_centers(all_scores, centers)
                counts = np.bincount(labels, minlength=G)
                if np.any(counts == 0):
                    raise RuntimeError(f"G{G} seed{seed} contains an empty training state")
                np.save(run_dir / "global_centers_PCA32.float64.npy", centers, allow_pickle=False)
                np.save(run_dir / "training_labels.int32.npy", labels, allow_pickle=False)
                np.save(run_dir / "training_distances.float64.npy", distances, allow_pickle=False)
                local_map = input_frame[["patient_id", "wsi_id", "role", "local_dictionary_version",
                                         "local_id", "local_key", "effective_area_um2", "pca_row"]].copy()
                local_map["global_state_id"] = all_labels
                local_map["distance_to_global_center"] = all_distances
                local_map_path = run_dir / "local_to_global.parquet"
                write_parquet_new(local_map_path, local_map)
                support_rows = state_support_table(frame, labels, weights, G)
                support_path = run_dir / "training_state_support.tsv"
                write_tsv_new(support_path, support_rows)
                supported = support_rows.supported.to_numpy(dtype=bool)
                supported_fraction = float(np.mean(supported))
                coverage = math.fsum(weights[supported[labels]])
                support_pass = supported_fraction >= 0.8 and coverage >= 0.9
                run_summary = {
                    "schema_version": "contextmotifsurv.v16.v16_2_global_run.1.0.0",
                    "run_id": RUN_ID, "status": "complete", "G": G, "seed": seed,
                    "M": len(frame), "capacity_required_M": required,
                    "n_iter_best_initialization": int(model.n_iter_), "inertia": float(model.inertia_),
                    "nonempty_states": int(np.count_nonzero(counts)), "fit_wall_seconds": fit_seconds,
                    "support_qualified_state_fraction": supported_fraction,
                    "supported_patient_balanced_training_area": coverage,
                    "support_gate_passed": support_pass,
                    "hashes": {"centers": sha256_file(run_dir / "global_centers_PCA32.float64.npy"),
                               "training_labels": sha256_file(run_dir / "training_labels.int32.npy"),
                               "training_distances": sha256_file(run_dir / "training_distances.float64.npy"),
                               "local_to_global": sha256_file(local_map_path),
                               "training_state_support": sha256_file(support_path)},
                }
                write_json_new(run_dir / "run_summary.json", run_summary)
                entry.update({"status": "complete", "failure_reason": None,
                              "nonempty_states": int(np.count_nonzero(counts)),
                              "support_gate_passed": support_pass,
                              "support_qualified_state_fraction": supported_fraction,
                              "supported_training_area": coverage,
                              "run_summary_sha256": sha256_file(run_dir / "run_summary.json")})
                ledger.append(entry)
    ledger_frame = pd.DataFrame(ledger)
    ledger_path = output_dir / "global_fit_ledger.tsv"
    write_tsv_new(ledger_path, ledger_frame)
    summary = {
        "schema_version": "contextmotifsurv.v16.v16_2_global_fit.1.0.0",
        "run_id": RUN_ID, "status": "complete", "registration_sha256": registration_sha256,
        "M": len(frame), "completed_main_fits": int((ledger_frame.status == "complete").sum()),
        "capacity_skips": int((ledger_frame.status == "capacity_insufficient").sum()),
        "capacity_insufficient_G": sorted(ledger_frame.loc[ledger_frame.status == "capacity_insufficient", "G"].unique().tolist()),
        "expected_G": list(G_CANDIDATES), "expected_seeds": list(GLOBAL_SEEDS),
        "reference_rows_used_in_shared_fit": 0,
        "global_fit_ledger_sha256": sha256_file(ledger_path),
        "shared_summary_sha256": sha256_file(output_dir / "shared" / "shared_summary.json"),
    }
    write_json_new(output_dir / "global_fit_summary.json", summary)
    return summary


def state_support_table(frame: pd.DataFrame, labels: np.ndarray,
                        weights: np.ndarray, G: int) -> pd.DataFrame:
    rows = []
    for state in range(G):
        selected = labels == state
        count = int(selected.sum())
        patients = frame.loc[selected, "patient_id"].astype(str).nunique()
        total = math.fsum(weights[selected])
        by_patient = {}
        for patient in frame.loc[selected, "patient_id"].astype(str).unique():
            mask = selected & (frame.patient_id.to_numpy(dtype=str) == patient)
            by_patient[patient] = math.fsum(weights[mask])
        maximum = max(by_patient.values(), default=0.0) / total if total > 0 else 1.0
        supported = count >= 10 and patients >= 4 and maximum <= 0.35
        rows.append({"global_state_id": state, "distinct_local_clusters": count,
                     "distinct_patients": int(patients), "patient_balanced_area_weight": total,
                     "max_single_patient_contribution": maximum, "supported": supported,
                     "cluster_support_pass": count >= 10, "patient_support_pass": patients >= 4,
                     "single_patient_contribution_pass": maximum <= 0.35})
    return pd.DataFrame(rows)


def weighted_silhouette(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    from scipy.spatial.distance import cdist

    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y) or len(w) != len(y) or np.any(w <= 0):
        raise ValueError("invalid weighted silhouette inputs")
    distance = cdist(x, x, metric="euclidean")
    values = np.zeros(len(x), dtype=np.float64)
    states = np.unique(y)
    for index in range(len(x)):
        own = np.flatnonzero(y == y[index])
        own = own[own != index]
        if len(own) == 0:
            continue
        a = float(np.dot(distance[index, own], w[own]) / math.fsum(w[own]))
        b_values = []
        for state in states:
            if state == y[index]:
                continue
            other = np.flatnonzero(y == state)
            b_values.append(float(np.dot(distance[index, other], w[other]) / math.fsum(w[other])))
        if not b_values:
            continue
        b = min(b_values)
        denominator = max(a, b)
        values[index] = 0.0 if denominator == 0.0 else (b - a) / denominator
    return math.fsum(w * values) / math.fsum(w)


def evaluate_global_models(*, asset_manifest: pd.DataFrame, global_dir: Path,
                           reference_manifest_path: Path, output_dir: Path,
                           registration_sha256: str,
                           monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score

    output_dir.mkdir(parents=True, exist_ok=False)
    inputs = pd.read_parquet(global_dir / "shared" / "all_local_cluster_inputs.parquet")
    scores = np.load(global_dir / "shared" / "all_local_cluster_scores.float64.npy", allow_pickle=False)
    training = inputs.role == "training"
    train_scores = scores[training]
    train_weights = inputs.loc[training, "fit_weight"].to_numpy(dtype=np.float64)
    reference = pd.read_csv(reference_manifest_path, sep="\t")
    if any(column in reference.columns for column in ("G", "seed", "global_state_id")):
        raise RuntimeError("reference freeze was contaminated by model outputs")
    ledger = pd.read_csv(global_dir / "global_fit_ledger.tsv", sep="\t")
    pair_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    reference_support_rows: list[dict[str, Any]] = []
    assignments_by_g: dict[int, dict[int, np.ndarray]] = {}
    for G in G_CANDIDATES:
        runs = ledger.loc[(ledger.G == G) & (ledger.status == "complete")]
        if len(runs) != 5:
            reason = "capacity_insufficient" if len(runs) == 0 else "incomplete_preregistered_seed_runs"
            result_rows.append({"G": G, "status": reason, "eligible": False,
                                "A_seed_mean_pairwise_ARI": None, "minimum_pairwise_ARI": None,
                                "medoid_seed": None, "silhouette": None, "C_ref": None,
                                "Score_pre": None, "failure_reasons": reason})
            continue
        assignments: dict[int, np.ndarray] = {}
        local_maps: dict[int, pd.DataFrame] = {}
        for seed in GLOBAL_SEEDS:
            run_dir = global_dir / f"G{G:03d}" / f"seed{seed:03d}"
            local_map = pd.read_parquet(run_dir / "local_to_global.parquet")
            ref_map = local_map.loc[local_map.role == "old_reference", ["patient_id", "wsi_id",
                                                                         "local_dictionary_version", "local_id",
                                                                         "global_state_id"]]
            joined = reference.merge(ref_map, on=["patient_id", "wsi_id", "local_dictionary_version", "local_id"],
                                     how="left", validate="many_to_one", sort=False)
            if joined.global_state_id.isna().any() or joined.patch_id.tolist() != reference.patch_id.tolist():
                raise RuntimeError("fixed reference assignment lost positions or order")
            assignments[seed] = joined.global_state_id.to_numpy(dtype=np.int32)
            local_maps[seed] = local_map
        assignments_by_g[G] = assignments
        means: dict[int, list[float]] = {seed: [] for seed in GLOBAL_SEEDS}
        aris = []
        for left_index, left in enumerate(GLOBAL_SEEDS):
            for right in GLOBAL_SEEDS[left_index + 1:]:
                ari = float(adjusted_rand_score(assignments[left], assignments[right]))
                aris.append(ari)
                means[left].append(ari)
                means[right].append(ari)
                pair_rows.append({"G": G, "seed_left": left, "seed_right": right,
                                  "positions": len(reference), "ordinary_unweighted_ARI": ari})
        medoid = min(GLOBAL_SEEDS, key=lambda seed: (-math.fsum(means[seed]) / 4.0, seed))
        medoid_dir = global_dir / f"G{G:03d}" / f"seed{medoid:03d}"
        labels = np.load(medoid_dir / "training_labels.int32.npy", allow_pickle=False)
        support = pd.read_csv(medoid_dir / "training_state_support.tsv", sep="\t")
        supported = support.supported.to_numpy(dtype=bool)
        ref_labels = assignments[medoid]
        for state in range(G):
            selected = ref_labels == state
            reference_support_rows.append({
                "G": G, "medoid_seed": medoid, "global_state_id": state,
                "fixed_reference_positions": int(selected.sum()),
                "distinct_reference_patients": int(reference.loc[selected, "patient_id"].nunique()),
                "training_development_supported": bool(supported[state]),
            })
        patient_weights = np.zeros(len(reference), dtype=np.float64)
        for patient in sorted(reference.patient_id.unique()):
            selected = reference.patient_id == patient
            area = reference.loc[selected, "effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
            patient_weights[np.flatnonzero(selected)] = (1 / 6) * area / math.fsum(area)
        c_ref = math.fsum(patient_weights[supported[ref_labels]])
        silhouette = weighted_silhouette(train_scores, labels, train_weights)
        a_seed = math.fsum(aris) / len(aris)
        minimum = min(aris)
        support_pass_all = bool(runs.support_gate_passed.astype(bool).all())
        nonempty_all = bool((runs.nonempty_states.astype(int) == G).all())
        reasons = []
        if not nonempty_all:
            reasons.append("not_all_five_runs_nonempty")
        if not support_pass_all:
            reasons.append("not_all_five_runs_pass_support")
        if a_seed < 0.8:
            reasons.append("mean_pairwise_ARI_below_0p8")
        if minimum < 0.6:
            reasons.append("minimum_pairwise_ARI_below_0p6")
        eligible = not reasons
        score = 0.5 * a_seed + 0.3 * (silhouette + 1.0) / 2.0 + 0.2 * c_ref
        result_rows.append({"G": G, "status": "evaluated", "eligible": eligible,
                            "all_five_runs_nonempty": nonempty_all,
                            "all_five_runs_support_gate": support_pass_all,
                            "A_seed_mean_pairwise_ARI": a_seed,
                            "minimum_pairwise_ARI": minimum, "medoid_seed": medoid,
                            "medoid_mean_ARI_to_other_four": math.fsum(means[medoid]) / 4.0,
                            "silhouette": silhouette, "C_ref": c_ref, "Score_pre": score,
                            "failure_reasons": "|".join(reasons)})
    result = pd.DataFrame(result_rows)
    selected: list[dict[str, Any]] = []
    for group_name, group in (("G20_50", (20, 30, 40, 50)),
                              ("G75_200", (75, 100, 150, 200))):
        eligible = result.loc[result.G.isin(group) & result.eligible.astype(bool)].copy()
        if len(eligible):
            winner = eligible.sort_values(["Score_pre", "G"], ascending=[False, True], kind="stable").iloc[0]
            selected.append({"candidate_group": group_name, "G": int(winner.G),
                             "medoid_seed": int(winner.medoid_seed),
                             "Score_pre": float(winner.Score_pre)})
    results_path = output_dir / "G_evaluation.tsv"
    pairs_path = output_dir / "pairwise_reference_ARI.tsv"
    support_path = output_dir / "medoid_reference_state_support.tsv"
    selected_path = output_dir / "selected_candidates.tsv"
    write_tsv_new(results_path, result)
    write_tsv_new(pairs_path, pd.DataFrame(pair_rows))
    write_tsv_new(support_path, pd.DataFrame(reference_support_rows))
    write_tsv_new(selected_path, pd.DataFrame(selected, columns=["candidate_group", "G", "medoid_seed", "Score_pre"]))
    display = make_fixed_displays(asset_manifest, global_dir, selected, output_dir / "fixed_displays")
    mapping_contract = {
        "schema_version": "contextmotifsurv.v16.v16_2_lossless_layered_mapping.1.0.0",
        "run_id": RUN_ID,
        "patch_layer": "each asset patch_local_mapping_path maps every valid patch to its WSI-scoped local key",
        "global_layer": "each completed G/seed local_to_global.parquet maps every local key to one global state",
        "reconstruction": "join patient_id,wsi_id,local_dictionary_version,local_id many-to-one",
        "completed_global_layers": int((ledger.status == "complete").sum()),
        "asset_manifest_rows": len(asset_manifest),
        "all_valid_patch_rows": int(asset_manifest.valid_positions.sum()),
    }
    write_json_new(output_dir / "full_patch_mapping_contract.json", mapping_contract)
    summary = {
        "schema_version": "contextmotifsurv.v16.v16_2_evaluation.1.0.0",
        "run_id": RUN_ID, "status": "complete", "registration_sha256": registration_sha256,
        "evaluated_G": result.loc[result.status == "evaluated", "G"].astype(int).tolist(),
        "capacity_insufficient_G": result.loc[result.status == "capacity_insufficient", "G"].astype(int).tolist(),
        "eligible_G": result.loc[result.eligible.astype(bool), "G"].astype(int).tolist(),
        "selected_candidates": selected, "selected_candidate_count": len(selected),
        "no_eligible_candidate": len(selected) == 0,
        "coarse_G10_auto_promoted": False, "additional_seeds_or_G_used": False,
        "hashes": {"G_evaluation": sha256_file(results_path), "pairwise_reference_ARI": sha256_file(pairs_path),
                   "reference_support": sha256_file(support_path), "selected_candidates": sha256_file(selected_path),
                   "mapping_contract": sha256_file(output_dir / "full_patch_mapping_contract.json")},
        "fixed_display": display,
    }
    write_json_new(output_dir / "evaluation_summary.json", summary)
    return summary


def make_fixed_displays(asset_manifest: pd.DataFrame, global_dir: Path,
                        selected: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    fixed = pd.concat([
        asset_manifest.loc[asset_manifest.role == role].sort_values("wsi_id", kind="stable").head(3)
        for role in ("training", "old_reference")
    ], ignore_index=True)
    rows = []
    for candidate in selected:
        G, seed = int(candidate["G"]), int(candidate["medoid_seed"])
        local_global = pd.read_parquet(global_dir / f"G{G:03d}" / f"seed{seed:03d}" / "local_to_global.parquet")
        for asset in fixed.itertuples(index=False):
            patch = pd.read_parquet(asset.patch_local_mapping_path)
            lookup = local_global.loc[(local_global.patient_id == asset.patient_id) &
                                      (local_global.wsi_id == asset.wsi_id),
                                      ["local_dictionary_version", "local_id", "global_state_id"]]
            joined = patch.merge(lookup, on=["local_dictionary_version", "local_id"],
                                 how="left", validate="many_to_one")
            if joined.global_state_id.isna().any() or len(joined) != int(asset.valid_positions):
                raise RuntimeError("display join lost valid patches")
            height = int(joined.global_grid_row.max()) + 1
            width = int(joined.global_grid_column.max()) + 1
            rgb = np.full((height, width, 3), 235, dtype=np.uint8)
            for item in joined.itertuples(index=False):
                state = int(item.global_state_id)
                rgb[int(item.global_grid_row), int(item.global_grid_column)] = (
                    (37 * state + 53) % 256, (97 * state + 29) % 256, (193 * state + 11) % 256)
            path = output_dir / f"G{G:03d}_seed{seed:03d}_{asset.wsi_id}.png"
            Image.fromarray(rgb, mode="RGB").resize((max(width * 3, 1), max(height * 3, 1)),
                                                     Image.Resampling.NEAREST).save(path)
            rows.append({"candidate_G": G, "medoid_seed": seed, "role": asset.role,
                         "patient_id": asset.patient_id, "wsi_id": asset.wsi_id,
                         "valid_patch_rows": len(joined), "image_path": str(path),
                         "image_sha256": sha256_file(path),
                         "selection_rule": "first_three_canonical_WSI_per_role"})
    manifest = output_dir / "fixed_display_manifest.tsv"
    write_tsv_new(manifest, pd.DataFrame(rows, columns=["candidate_G", "medoid_seed", "role",
                                                       "patient_id", "wsi_id", "valid_patch_rows",
                                                       "image_path", "image_sha256", "selection_rule"]))
    return {"panels": len(rows), "manifest": str(manifest), "manifest_sha256": sha256_file(manifest)}
