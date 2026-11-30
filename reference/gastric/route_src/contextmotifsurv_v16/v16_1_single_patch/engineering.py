"""Core-only whole-WSI QC, UNI2-h extraction, local K50, and replay tools.

This module is a new implementation for ``v16_1_single_patch_trial_v3``.  It
does not import the superseded dual-scale runner or any older route package.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import psutil

from contextmotifsurv_v16 import execution_resources


RUN_ID = "v16_1_single_patch_trial_v3"
ROUTE_ID = "contextmotifsurv_v1_6_local50_global_states"
GRID_VERSION = "v16_global_origin_0um_half_open_core112_target0p5_v1"
QC_VERSION = "v16_optical_support_core_only_qc_v2"
REPRESENTATION_VERSION = "uni2h_core112_l2_single_patch_v1"
ALGORITHM_VERSION = "v16_1_single_patch_parallel_engineering_v2"
DIMENSION = 1536
DESCRIPTOR_DIMENSION = 3072
TARGET_PX = 224
CORE_UM = 112.0
TARGET_MPP = 0.5
FIXED_WSI = (
    "TCGA-3M-AB47-01Z-00-DX1",
    "TCGA-BR-7703-01Z-00-DX1",
)
CHECKPOINT_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json_new(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_parquet_new(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    frame.to_parquet(path, index=False)


def apparent_bytes(paths: Sequence[Path]) -> int:
    total = 0
    for root in paths:
        root = Path(root)
        if root.is_file():
            total += root.stat().st_size
            continue
        if not root.exists():
            continue
        for item in root.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except FileNotFoundError:
                pass
    return total


@dataclass(frozen=True)
class ReadBox:
    x0: int
    y0: int
    width: int
    height: int
    center_x_level0_px: float
    center_y_level0_px: float
    realized_center_x_um: float
    realized_center_y_um: float
    in_bounds: bool


def physical_read_box(
    *,
    center_x_um: float,
    center_y_um: float,
    edge_um: float,
    mpp_x: float,
    mpp_y: float,
    dimensions: tuple[int, int],
) -> ReadBox:
    values = (center_x_um, center_y_um, edge_um, mpp_x, mpp_y)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("physical coordinates, edge, and MPP must be finite and positive")
    width = max(1, int(round(edge_um / mpp_x)))
    height = max(1, int(round(edge_um / mpp_y)))
    center_x_px = center_x_um / mpp_x
    center_y_px = center_y_um / mpp_y
    x0 = int(round(center_x_px - width / 2.0))
    y0 = int(round(center_y_px - height / 2.0))
    in_bounds = (
        x0 >= 0
        and y0 >= 0
        and x0 + width <= int(dimensions[0])
        and y0 + height <= int(dimensions[1])
    )
    return ReadBox(
        x0=x0,
        y0=y0,
        width=width,
        height=height,
        center_x_level0_px=center_x_px,
        center_y_level0_px=center_y_px,
        realized_center_x_um=(x0 + width / 2.0) * mpp_x,
        realized_center_y_um=(y0 + height / 2.0) * mpp_y,
        in_bounds=in_bounds,
    )


def grid_shape(
    dimensions: tuple[int, int], mpp_x: float, mpp_y: float, step_um: float = CORE_UM
) -> tuple[int, int]:
    if min(dimensions) <= 0 or min(mpp_x, mpp_y, step_um) <= 0:
        raise ValueError("invalid slide geometry")
    columns = int(math.floor(dimensions[0] * mpp_x / step_um))
    rows = int(math.floor(dimensions[1] * mpp_y / step_um))
    if rows < 1 or columns < 1:
        raise ValueError("slide is smaller than one grid cell")
    return rows, columns


def patch_identifier(wsi_id: str, row: int, column: int) -> str:
    if wsi_id not in FIXED_WSI and not wsi_id.startswith("synthetic-"):
        raise ValueError("WSI is outside the fixed V16-1 scope")
    return f"{wsi_id}|v16grid0|r{row:05d}|c{column:05d}"


def namespace_path(root: Path, kind: str, *parts: str) -> Path:
    if kind not in {"manifests", "artifacts", "results", "logs", "work"}:
        raise ValueError("unsupported output root")
    if any(Path(part).is_absolute() or ".." in Path(part).parts for part in parts):
        raise ValueError("output path escapes the run namespace")
    return Path(root) / kind / RUN_ID / Path(*parts)


@dataclass(frozen=True)
class QcMetrics:
    tissue_fraction: float
    focus_laplacian_variance: float
    brightness_dynamic_range_p95_p05: float
    dark_fraction: float
    extreme_chroma_fraction: float


QC_METRIC_NAMES = (
    "tissue_fraction",
    "focus_laplacian_variance",
    "brightness_dynamic_range_p95_p05",
    "dark_fraction",
    "extreme_chroma_fraction",
)


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb)
    if array.shape != (TARGET_PX, TARGET_PX, 3) or array.dtype != np.uint8:
        raise ValueError("224x224 RGB uint8 image required")
    values = array.astype(np.float32, copy=False)
    maximum = values.max(axis=2)
    minimum = values.min(axis=2)
    brightness = values.mean(axis=2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1.0)
    return np.asarray(
        (brightness < 242.0)
        & ((saturation > 0.045) | (brightness < 205.0))
        & (brightness > 15.0),
        dtype=np.bool_,
    )


def _laplacian(gray: np.ndarray) -> np.ndarray:
    output = np.zeros_like(gray, dtype=np.float32)
    output[1:-1, 1:-1] = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return output


def measure_image_qc(rgb: np.ndarray) -> tuple[QcMetrics, np.ndarray]:
    array = np.asarray(rgb)
    mask = tissue_mask(array)
    values = array.astype(np.float32)
    brightness = values.mean(axis=2)
    maximum = values.max(axis=2)
    minimum = values.min(axis=2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1.0)
    gray = (
        0.2989 * values[:, :, 0]
        + 0.5870 * values[:, :, 1]
        + 0.1140 * values[:, :, 2]
    ).astype(np.float32)
    laplacian = _laplacian(gray)
    if not mask.any():
        return QcMetrics(0.0, 0.0, 0.0, 1.0, 0.0), mask
    tissue_brightness = brightness[mask]
    tissue_saturation = saturation[mask]
    tissue_spread = (maximum - minimum)[mask]
    extreme = (tissue_saturation >= 0.85) & (tissue_spread >= 120.0)
    return (
        QcMetrics(
            tissue_fraction=float(mask.mean()),
            focus_laplacian_variance=float(laplacian[mask].var()),
            brightness_dynamic_range_p95_p05=float(
                np.percentile(tissue_brightness, 95) - np.percentile(tissue_brightness, 5)
            ),
            dark_fraction=float(np.mean(tissue_brightness < 35.0)),
            extreme_chroma_fraction=float(np.mean(extreme)),
        ),
        mask,
    )


def core_qc_reasons(
    metrics: QcMetrics | None, *, in_bounds: bool = True, read_error: str | None = None
) -> tuple[str, ...]:
    """Evaluate every core rule without any dependence on a surrounding view."""
    reasons: list[str] = []
    if not in_bounds:
        reasons.append("core_out_of_bounds")
    if read_error:
        reasons.append("core_read_error")
    if metrics is None:
        reasons.append("core_metrics_missing")
        return tuple(reasons)
    values = {name: float(getattr(metrics, name)) for name in QC_METRIC_NAMES}
    for name, value in values.items():
        if not math.isfinite(value):
            reasons.append(f"core_nonfinite_{name}")
    if any(reason.startswith("core_nonfinite_") for reason in reasons):
        return tuple(reasons)
    checks = (
        (values["tissue_fraction"] < 0.65, "core_low_tissue"),
        (values["focus_laplacian_variance"] < 100.0, "core_low_focus"),
        (values["brightness_dynamic_range_p95_p05"] < 30.0, "core_low_dynamic_range"),
        (values["dark_fraction"] > 0.05, "core_excess_dark"),
        (values["extreme_chroma_fraction"] > 0.05, "core_excess_extreme_chroma"),
    )
    reasons.extend(reason for failed, reason in checks if failed)
    return tuple(reasons)


def pack_support(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask, dtype=np.bool_)
    if array.shape != (TARGET_PX, TARGET_PX):
        raise ValueError("support mask must be 224x224")
    return np.packbits(array, axis=1, bitorder="little")


def unpack_support(packed: np.ndarray) -> np.ndarray:
    array = np.asarray(packed, dtype=np.uint8)
    if array.shape != (TARGET_PX, TARGET_PX // 8):
        raise ValueError("packed support must be 224x28")
    return np.unpackbits(array, axis=1, count=TARGET_PX, bitorder="little").astype(bool)


def normalize_core(z112: np.ndarray) -> np.ndarray:
    matrix = np.asarray(z112, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != DIMENSION:
        raise ValueError("raw core feature matrix must have shape (N,1536)")
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite raw core features")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0.0):
        raise ValueError("nonfinite or zero-norm raw core features")
    result = matrix / norms[:, None]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite normalized core features")
    return result


def exact_distinct_rows(matrix: np.ndarray) -> int:
    value = np.ascontiguousarray(np.asarray(matrix, dtype=np.float64))
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("finite matrix required")
    if value.shape[1] == 0:
        return 0
    packed = value.view(np.dtype((np.void, value.dtype.itemsize * value.shape[1])))
    return int(len(np.unique(packed)))


def canonical_sample_indices(n_rows: int, cap: int = 20_000, seed: int = 11) -> np.ndarray:
    if n_rows < 1 or cap < 1 or seed != 11:
        raise ValueError("positive row counts and the registered seed 11 are required")
    if n_rows <= cap:
        return np.arange(n_rows, dtype=np.int64)
    selected = np.random.RandomState(seed).choice(n_rows, size=cap, replace=False)
    return np.sort(selected.astype(np.int64))


def nearest_centers(
    matrix: np.ndarray, centers: np.ndarray, chunk_rows: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(matrix, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    if (
        x.ndim != 2
        or c.ndim != 2
        or x.shape[1] != c.shape[1]
        or not len(c)
        or not np.isfinite(x).all()
        or not np.isfinite(c).all()
    ):
        raise ValueError("finite aligned matrix and centers required")
    labels = np.empty(len(x), dtype=np.int32)
    distances = np.empty(len(x), dtype=np.float64)
    center_norm = np.einsum("ij,ij->i", c, c)
    for start in range(0, len(x), chunk_rows):
        stop = min(len(x), start + chunk_rows)
        block = x[start:stop]
        squared = (
            np.einsum("ij,ij->i", block, block)[:, None]
            + center_norm[None, :]
            - 2.0 * block @ c.T
        )
        np.maximum(squared, 0.0, out=squared)
        block_labels = np.argmin(squared, axis=1)
        labels[start:stop] = block_labels.astype(np.int32)
        distances[start:stop] = np.sqrt(squared[np.arange(stop - start), block_labels])
    return labels, distances


def all_member_descriptors(
    matrix: np.ndarray, labels: np.ndarray, areas: np.ndarray, k: int = 50
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    x = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    a = np.asarray(areas, dtype=np.float64)
    if x.shape != (len(y), DIMENSION) or len(a) != len(y):
        raise ValueError("descriptor inputs do not align with 1536D single-patch features")
    if not np.isfinite(x).all() or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("descriptor inputs must be finite with positive area")
    output = np.empty((k, DESCRIPTOR_DIMENSION), dtype=np.float64)
    summaries: list[dict[str, Any]] = []
    for cluster in range(k):
        index = np.flatnonzero(y == cluster)
        if not len(index):
            raise ValueError(f"empty cluster {cluster}")
        total_area = math.fsum(float(value) for value in a[index])
        mean = np.zeros(DIMENSION, dtype=np.float64)
        for row_index in index:
            mean += (float(a[row_index]) / total_area) * x[row_index]
        variance = np.zeros(DIMENSION, dtype=np.float64)
        for row_index in index:
            variance += (float(a[row_index]) / total_area) * (x[row_index] - mean) ** 2
        output[cluster] = np.concatenate((mean, np.sqrt(variance)))
        summaries.append(
            {
                "local_id": cluster,
                "member_count": int(len(index)),
                "effective_area_um2": total_area,
                "mean_distance_to_center": None,
            }
        )
    if not np.isfinite(output).all():
        raise ValueError("nonfinite descriptor")
    return output, summaries


def permutation_equivalence(
    matrix: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    descriptors: np.ndarray,
    distances: np.ndarray,
) -> dict[str, Any]:
    k = len(centers)
    old_to_new = np.roll(np.arange(k, dtype=np.int32), 1)
    new_to_old = np.empty(k, dtype=np.int32)
    permuted_centers = np.empty_like(centers)
    permuted_descriptors = np.empty_like(descriptors)
    for old, new in enumerate(old_to_new):
        new_to_old[new] = old
        permuted_centers[new] = centers[old]
        permuted_descriptors[new] = descriptors[old]
    permuted_labels, permuted_distances = nearest_centers(matrix, permuted_centers)
    expected = old_to_new[np.asarray(labels, dtype=np.int64)]
    checks = {
        "permuted_assignment_exact": bool(np.array_equal(permuted_labels, expected)),
        "inverse_aligned_labels_exact": bool(
            np.array_equal(new_to_old[permuted_labels], labels)
        ),
        "distance_rtol_atol_1e_12": bool(
            np.allclose(permuted_distances, distances, rtol=1e-12, atol=1e-12)
        ),
        "center_permutation_exact": bool(
            np.array_equal(permuted_centers[old_to_new], centers)
        ),
        "descriptor_permutation_exact": bool(
            np.array_equal(permuted_descriptors[old_to_new], descriptors)
        ),
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "old_to_new": old_to_new.tolist(),
        "checks": checks,
    }


def validate_cache_metadata(metadata: dict[str, Any]) -> None:
    required = {
        "run_id": RUN_ID,
        "representation_version": REPRESENTATION_VERSION,
        "feature_dimension": DIMENSION,
        "input_scales_um": [CORE_UM],
        "qc_scope": "core112_only",
        "support_version": QC_VERSION,
        "context_features": False,
        "scale_fusion": False,
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise ValueError(f"cache contract mismatch: {key}")
    if not str(metadata.get("execution_policy_sha256", "")):
        raise ValueError("cache contract mismatch: execution_policy_sha256")
    if not str(metadata.get("production_gpu_uuid", "")).startswith("GPU-"):
        raise ValueError("cache contract mismatch: production_gpu_uuid")
    if not isinstance(metadata.get("production_batch_size"), int):
        raise ValueError("cache contract mismatch: production_batch_size")
    if not isinstance(metadata.get("production_cpu_workers"), int):
        raise ValueError("cache contract mismatch: production_cpu_workers")
    if not str(metadata.get("production_batch_manifest_sha256", "")):
        raise ValueError("cache contract mismatch: production_batch_manifest_sha256")


class BudgetStop(RuntimeError):
    pass


class ResourceMonitor:
    """One-second actual-use monitor with no invented resource stop thresholds."""

    def __init__(
        self,
        *,
        output_paths: Sequence[Path],
        gpu_uuid: str | None,
        prior_wall_seconds: float,
        period_seconds: float = 1.0,
    ) -> None:
        self.output_paths = tuple(Path(path) for path in output_paths)
        self.gpu_uuid = gpu_uuid
        self.prior_wall_seconds = float(prior_wall_seconds)
        self.period_seconds = float(period_seconds)
        self.started = time.monotonic()
        self.samples: list[dict[str, Any]] = []
        self.stop_reason: str | None = None
        self.query_errors: list[str] = []
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "ResourceMonitor":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._done.set()
        self._thread.join(timeout=max(2.0, self.period_seconds * 2.0))
        self._sample()

    def _process_metrics(self) -> tuple[int, int, list[int]]:
        root = psutil.Process(os.getpid())
        processes = [root] + root.children(recursive=True)
        rss_values: list[int] = []
        pids: list[int] = []
        for process in processes:
            try:
                rss_values.append(int(process.memory_info().rss))
                pids.append(int(process.pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return sum(rss_values), max(rss_values, default=0), pids

    def _gpu_metrics(self, pids: Iterable[int]) -> tuple[int | None, int | None]:
        if self.gpu_uuid is None:
            return 0, None
        try:
            query = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if query.returncode != 0:
                raise RuntimeError(query.stderr.strip() or f"compute query rc={query.returncode}")
            wanted = {int(value) for value in pids}
            own_mib = 0
            for line in query.stdout.splitlines():
                fields = [value.strip() for value in line.split(",")]
                if (
                    len(fields) == 3
                    and fields[0] == self.gpu_uuid
                    and fields[1].isdigit()
                    and int(fields[1]) in wanted
                ):
                    own_mib += int(fields[2])
            device = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_uuid}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if device.returncode != 0:
                raise RuntimeError(device.stderr.strip() or f"device query rc={device.returncode}")
            return own_mib * 1024**2, int(device.stdout.strip().splitlines()[0]) * 1024**2
        except Exception as error:
            message = f"{type(error).__name__}:{error}"
            if message not in self.query_errors:
                self.query_errors.append(message)
            return None, None

    def _torch_metrics(self) -> tuple[int | None, int | None]:
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
        except Exception:
            pass
        return None, None

    def _sample(self) -> None:
        try:
            tree_rss, single_rss, pids = self._process_metrics()
            gpu_own, gpu_device = self._gpu_metrics(pids)
            torch_allocated, torch_reserved = self._torch_metrics()
            own_candidates = [value for value in (gpu_own, torch_reserved) if value is not None]
            own_gpu = max(own_candidates) if own_candidates else None
            elapsed = time.monotonic() - self.started
            cumulative_wall = self.prior_wall_seconds + elapsed
            namespace_bytes = apparent_bytes(self.output_paths)
            sample = {
                "phase_elapsed_seconds": elapsed,
                "cumulative_wall_seconds": cumulative_wall,
                "process_tree_rss_bytes": tree_rss,
                "single_process_max_rss_bytes": single_rss,
                "getrusage_main_ru_maxrss_kib": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                ),
                "torch_peak_allocated_bytes": torch_allocated,
                "torch_peak_reserved_bytes": torch_reserved,
                "sampled_own_gpu_bytes": gpu_own,
                "sampled_device_used_bytes": gpu_device,
                "effective_own_gpu_bytes": own_gpu,
                "namespace_apparent_bytes": namespace_bytes,
            }
            self.samples.append(sample)
        except Exception as error:
            message = f"monitor:{type(error).__name__}:{error}"
            if message not in self.query_errors:
                self.query_errors.append(message)

    def _loop(self) -> None:
        while not self._done.wait(self.period_seconds):
            self._sample()

    def check(self) -> None:
        """Raise only for an externally supplied actual-resource stop condition."""
        if self.stop_reason is not None:
            raise BudgetStop(self.stop_reason)

    def request_stop(self, reason: str) -> None:
        if not reason:
            raise ValueError("a concrete actual-resource stop reason is required")
        if self.stop_reason is None:
            self.stop_reason = reason

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            self._sample()

        def maximum(key: str) -> int | float | None:
            values = [sample[key] for sample in self.samples if sample.get(key) is not None]
            return max(values) if values else None

        return {
            "monitor_period_seconds": self.period_seconds,
            "sample_count": len(self.samples),
            "phase_wall_seconds": maximum("phase_elapsed_seconds"),
            "cumulative_wall_seconds_including_completed_phases": maximum(
                "cumulative_wall_seconds"
            ),
            "peak_sampled_process_tree_rss_bytes": maximum("process_tree_rss_bytes"),
            "peak_sampled_single_process_rss_bytes": maximum("single_process_max_rss_bytes"),
            "main_process_getrusage_high_water_kib": maximum("getrusage_main_ru_maxrss_kib"),
            "peak_torch_allocated_bytes": maximum("torch_peak_allocated_bytes"),
            "peak_torch_reserved_bytes": maximum("torch_peak_reserved_bytes"),
            "peak_sampled_own_gpu_bytes": maximum("sampled_own_gpu_bytes"),
            "peak_effective_own_gpu_bytes": maximum("effective_own_gpu_bytes"),
            "peak_sampled_total_device_used_bytes": maximum("sampled_device_used_bytes"),
            "peak_namespace_apparent_bytes": maximum("namespace_apparent_bytes"),
            "stop_reason": self.stop_reason,
            "gpu_query_errors": self.query_errors,
            "scope_note": (
                "process-tree RSS and GPU-process use are one-second samples; ru_maxrss is the "
                "main-process high-water mark; torch counters cover this CUDA process; total-device "
                "use includes other processes; namespace disk is the sum of all V16-1 v3 roots; "
                "no arbitrary fixed cap or percentage stop is applied"
            ),
        }


def slide_header(path: Path) -> dict[str, Any]:
    import openslide

    path = Path(path)
    with openslide.OpenSlide(str(path)) as slide:
        properties = dict(slide.properties)
        required = ("openslide.vendor", "openslide.mpp-x", "openslide.mpp-y")
        missing = [key for key in required if key not in properties]
        if missing:
            raise ValueError(f"missing trusted WSI properties: {missing}")
        mpp_x = float(properties["openslide.mpp-x"])
        mpp_y = float(properties["openslide.mpp-y"])
        if not (0.1 <= mpp_x <= 1.0 and 0.1 <= mpp_y <= 1.0):
            raise ValueError("MPP outside registered plausibility interval [0.1,1.0]")
        if abs(mpp_x - mpp_y) > 1e-6:
            raise ValueError("anisotropic MPP is not accepted by this registered trial")
        rows, columns = grid_shape(slide.dimensions, mpp_x, mpp_y)
        return {
            "path": str(path.resolve()),
            "file_size_bytes": path.stat().st_size,
            "vendor": properties["openslide.vendor"],
            "mpp_x": mpp_x,
            "mpp_y": mpp_y,
            "mpp_source": "openslide.properties",
            "mpp_plausibility_status": "passed_registered_numeric_interval_and_isotropy",
            "dimensions_level0": [int(value) for value in slide.dimensions],
            "level_count": int(slide.level_count),
            "level_dimensions": [[int(x), int(y)] for x, y in slide.level_dimensions],
            "level_downsamples": [float(value) for value in slide.level_downsamples],
            "openslide_bounds": {
                key: properties.get(key)
                for key in (
                    "openslide.bounds-x",
                    "openslide.bounds-y",
                    "openslide.bounds-width",
                    "openslide.bounds-height",
                )
            },
            "grid_rows": rows,
            "grid_columns": columns,
            "nominal_positions": rows * columns,
            "grid_physical_bounds_um": [0.0, 0.0, columns * CORE_UM, rows * CORE_UM],
        }


def _metrics_from_row(row: Any) -> QcMetrics | None:
    values = [getattr(row, f"core_{name}") for name in QC_METRIC_NAMES]
    if all(pd.isna(value) for value in values):
        return None
    return QcMetrics(*(float(value) for value in values))


def migrate_legacy_core_measurements(
    *,
    patient_id: str,
    wsi_id: str,
    slide_path: Path,
    source_dir: Path,
    output_dir: Path,
    expected_wsi_sha256: str,
    registration_sha256: str,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """Audit every legacy core row/support block and rebuild core-only outputs."""
    if wsi_id not in FIXED_WSI:
        raise ValueError("WSI is outside the fixed V16-1 scope")
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    monitor.check()
    header = slide_header(slide_path)
    observed_wsi_sha256 = sha256_file(slide_path)
    if observed_wsi_sha256 != expected_wsi_sha256:
        raise RuntimeError("WSI content hash changed")
    source_manifest = source_dir / "full_grid_patch_manifest.parquet"
    source_raw = source_dir / "raw_support_global_0p5um.packbits.npy"
    source_summary_path = source_dir / "acquisition_summary.json"
    source_raster_path = source_dir / "support_raster.json"
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    source_raster = json.loads(source_raster_path.read_text(encoding="utf-8"))
    source_hashes = {
        "full_grid_patch_manifest": sha256_file(source_manifest),
        "raw_support": sha256_file(source_raw),
        "acquisition_summary": sha256_file(source_summary_path),
        "support_raster": sha256_file(source_raster_path),
    }
    if source_hashes["full_grid_patch_manifest"] != source_summary["manifest_sha256"]:
        raise RuntimeError("legacy manifest hash does not match its summary")
    if source_hashes["raw_support"] != source_summary["raw_support_sha256"]:
        raise RuntimeError("legacy raw-support hash does not match its summary")
    if source_hashes["raw_support"] != source_raster["raw_support_sha256"]:
        raise RuntimeError("legacy raw-support hash does not match its raster metadata")
    frame = pd.read_parquet(source_manifest).sort_values(
        ["global_grid_row", "global_grid_column"], kind="stable"
    ).reset_index(drop=True)
    required_columns = {
        "patient_id",
        "wsi_id",
        "grid_version",
        "global_grid_row",
        "global_grid_column",
        "patch_id",
        "center_x_um",
        "center_y_um",
        "center_x_level0_px",
        "center_y_level0_px",
        "core_read_x0_level0_px",
        "core_read_y0_level0_px",
        "core_read_width_level0_px",
        "core_read_height_level0_px",
        "core_read_error",
        "raw_support_pixels_0p5um",
        "actual_valid_tissue_area_um2",
        "qc_pass",
        *(f"core_{name}" for name in QC_METRIC_NAMES),
    }
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        raise RuntimeError(f"legacy core measurements are incomplete: {missing}")
    rows, columns = int(header["grid_rows"]), int(header["grid_columns"])
    if len(frame) != rows * columns or frame["patch_id"].duplicated().any():
        raise RuntimeError("legacy manifest does not cover the complete unique nominal grid")
    expected_pairs = [(row, column) for row in range(rows) for column in range(columns)]
    observed_pairs = list(
        zip(
            frame["global_grid_row"].astype(int),
            frame["global_grid_column"].astype(int),
        )
    )
    if observed_pairs != expected_pairs:
        raise RuntimeError("legacy nominal rows are not in complete canonical order")
    if set(frame["patient_id"].astype(str)) != {patient_id} or set(
        frame["wsi_id"].astype(str)
    ) != {wsi_id}:
        raise RuntimeError("legacy manifest identity mismatch")
    if set(frame["grid_version"].astype(str)) != {GRID_VERSION}:
        raise RuntimeError("legacy grid version mismatch")
    raw = np.load(source_raw, mmap_mode="r", allow_pickle=False)
    expected_shape = (rows * TARGET_PX, columns * (TARGET_PX // 8))
    if raw.shape != expected_shape or raw.dtype != np.uint8:
        raise RuntimeError("legacy raw-support raster shape or dtype mismatch")
    records: list[dict[str, Any]] = []
    pass_flags = np.zeros(len(frame), dtype=bool)
    reason_counts: dict[str, int] = {}
    context_only_recovered = 0
    for index, row in enumerate(frame.itertuples(index=False)):
        if index % 256 == 0:
            monitor.check()
        grid_row = int(row.global_grid_row)
        grid_column = int(row.global_grid_column)
        expected_id = patch_identifier(wsi_id, grid_row, grid_column)
        if str(row.patch_id) != expected_id:
            raise RuntimeError(f"patch ID mismatch at nominal row {index}")
        center_x_um = (grid_column + 0.5) * CORE_UM
        center_y_um = (grid_row + 0.5) * CORE_UM
        box = physical_read_box(
            center_x_um=center_x_um,
            center_y_um=center_y_um,
            edge_um=CORE_UM,
            mpp_x=float(header["mpp_x"]),
            mpp_y=float(header["mpp_y"]),
            dimensions=tuple(header["dimensions_level0"]),
        )
        exact_box = (
            int(row.core_read_x0_level0_px) == box.x0
            and int(row.core_read_y0_level0_px) == box.y0
            and int(row.core_read_width_level0_px) == box.width
            and int(row.core_read_height_level0_px) == box.height
            and float(row.center_x_um) == center_x_um
            and float(row.center_y_um) == center_y_um
            and float(row.center_x_level0_px) == box.center_x_level0_px
            and float(row.center_y_level0_px) == box.center_y_level0_px
        )
        if not exact_box:
            raise RuntimeError(f"core read-box mismatch at {expected_id}")
        read_error = None if pd.isna(row.core_read_error) else str(row.core_read_error)
        metrics = _metrics_from_row(row)
        reasons = core_qc_reasons(metrics, in_bounds=box.in_bounds, read_error=read_error)
        passed = not reasons
        packed = raw[
            grid_row * TARGET_PX : (grid_row + 1) * TARGET_PX,
            grid_column * (TARGET_PX // 8) : (grid_column + 1) * (TARGET_PX // 8),
        ]
        support_pixels = int(np.unpackbits(packed, bitorder="little").sum())
        if support_pixels != int(row.raw_support_pixels_0p5um):
            raise RuntimeError(f"raw-support row mismatch at {expected_id}")
        area = float(support_pixels) * TARGET_MPP**2
        if area != float(row.actual_valid_tissue_area_um2):
            raise RuntimeError(f"raw-support area mismatch at {expected_id}")
        pass_flags[index] = passed
        if passed and not bool(row.qc_pass):
            context_only_recovered += 1
        for reason in reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        boundary_type = "none" if passed else (
            "missing_image" if any(reason in {"core_out_of_bounds", "core_read_error", "core_metrics_missing"} for reason in reasons)
            else "qc_hole"
        )
        record = {
            "route_namespace": ROUTE_ID,
            "patient_id": patient_id,
            "wsi_id": wsi_id,
            "grid_version": GRID_VERSION,
            "global_grid_row": grid_row,
            "global_grid_column": grid_column,
            "patch_id": expected_id,
            "center_x_um": center_x_um,
            "center_y_um": center_y_um,
            "center_x_level0_px": box.center_x_level0_px,
            "center_y_level0_px": box.center_y_level0_px,
            "core_read_x0_level0_px": box.x0,
            "core_read_y0_level0_px": box.y0,
            "core_read_width_level0_px": box.width,
            "core_read_height_level0_px": box.height,
            "core_realized_center_error_x_um": box.realized_center_x_um - center_x_um,
            "core_realized_center_error_y_um": box.realized_center_y_um - center_y_um,
            "native_mpp_x": float(header["mpp_x"]),
            "native_mpp_y": float(header["mpp_y"]),
            "mpp_source": "openslide.properties",
            "qc_pass": passed,
            "qc_status": "passed" if passed else "excluded",
            "qc_exclusion_reasons": "|".join(reasons),
            "boundary_type": boundary_type,
            "core_read_error": read_error,
            "raw_support_pixels_0p5um": support_pixels,
            "actual_valid_tissue_area_um2": area,
            "effective_valid_tissue_area_um2": area if passed else 0.0,
            "representation_version": REPRESENTATION_VERSION,
            "qc_version": QC_VERSION,
            "feature_dimension": None,
            "production_gpu_uuid": None,
            "production_batch_id": None,
            "migration_source_patch_manifest_sha256": source_hashes[
                "full_grid_patch_manifest"
            ],
        }
        for name in QC_METRIC_NAMES:
            record[f"core_{name}"] = None if metrics is None else float(getattr(metrics, name))
        records.append(record)
    del raw
    output_frame = pd.DataFrame.from_records(records)
    if output_frame["patch_id"].duplicated().any() or len(output_frame) != rows * columns:
        raise RuntimeError("rebuilt nominal manifest is incomplete")
    output_raw = output_dir / "raw_core_support_global_0p5um.packbits.npy"
    output_effective = output_dir / "effective_core_support_global_0p5um.packbits.npy"
    shutil.copyfile(source_raw, output_raw)
    shutil.copyfile(source_raw, output_effective)
    effective = np.load(output_effective, mmap_mode="r+", allow_pickle=False)
    for index in np.flatnonzero(~pass_flags):
        grid_row = int(output_frame.iloc[index]["global_grid_row"])
        grid_column = int(output_frame.iloc[index]["global_grid_column"])
        effective[
            grid_row * TARGET_PX : (grid_row + 1) * TARGET_PX,
            grid_column * (TARGET_PX // 8) : (grid_column + 1) * (TARGET_PX // 8),
        ] = 0
    effective.flush()
    del effective
    monitor.check()
    output_manifest = output_dir / "full_grid_core_only_patch_manifest.parquet"
    write_parquet_new(output_manifest, output_frame)
    valid = output_frame["qc_pass"].to_numpy(dtype=bool)
    total_effective_area = math.fsum(
        float(value)
        for value in output_frame.loc[valid, "effective_valid_tissue_area_um2"]
    )
    raster_record = {
        "schema_version": "contextmotifsurv.v16.single_patch_support_raster.1.0.0",
        "run_id": RUN_ID,
        "acquisition_registration_sha256": registration_sha256,
        "wsi_id": wsi_id,
        "grid_version": GRID_VERSION,
        "qc_version": QC_VERSION,
        "origin_um": [0.0, 0.0],
        "pixel_size_um": [TARGET_MPP, TARGET_MPP],
        "half_open_bounds_um": [0.0, 0.0, columns * CORE_UM, rows * CORE_UM],
        "unpacked_shape": [rows * TARGET_PX, columns * TARGET_PX],
        "packed_shape": list(expected_shape),
        "bitorder": "little",
        "raw_core_support_sha256": sha256_file(output_raw),
        "effective_core_support_sha256": sha256_file(output_effective),
        "raw_source_sha256_equal": sha256_file(output_raw) == source_hashes["raw_support"],
        "effective_false_meanings": ["background", "qc_hole", "missing_image"],
        "context_support_or_boundary_used": False,
    }
    write_json_new(output_dir / "support_raster.json", raster_record)
    summary = {
        "schema_version": "contextmotifsurv.v16.single_patch_acquisition_summary.1.0.0",
        "algorithm_version": ALGORITHM_VERSION,
        "status": "measured_complete_core_only_migration_audited",
        "run_id": RUN_ID,
        "patient_id": patient_id,
        "wsi_id": wsi_id,
        "header": header,
        "wsi_content_sha256": observed_wsi_sha256,
        "nominal_positions": int(len(output_frame)),
        "valid_positions": int(valid.sum()),
        "excluded_positions": int((~valid).sum()),
        "encoder_eligible_nonempty_core_valid_set": bool(int(valid.sum()) > 0),
        "arbitrary_minimum_patch_count": None,
        "actual_valid_area_um2": total_effective_area,
        "reason_counts_nonexclusive": dict(sorted(reason_counts.items())),
        "legacy_dual_qc_valid_positions": int(frame["qc_pass"].astype(bool).sum()),
        "context_only_exclusions_recovered_after_full_core_recheck": context_only_recovered,
        "core_rows_rechecked": int(len(frame)),
        "missing_or_nonfinite_core_metric_rows": int(
            output_frame["qc_exclusion_reasons"].str.contains(
                "core_metrics_missing|core_nonfinite_", regex=True
            ).sum()
        ),
        "migration": "audited_reuse_of_complete_core_metrics_read_boxes_and_raw_support",
        "pixel_reads_in_this_migration": 0,
        "context_reads_in_this_migration": 0,
        "context_fields_used_for_admission": 0,
        "source_hashes": source_hashes,
        "hashes": {
            "full_grid_core_only_patch_manifest": sha256_file(output_manifest),
            "raw_core_support": raster_record["raw_core_support_sha256"],
            "effective_core_support": raster_record["effective_core_support_sha256"],
            "support_raster": sha256_file(output_dir / "support_raster.json"),
        },
        "checks": {
            "complete_unique_canonical_nominal_grid": True,
            "core_read_boxes_recomputed_exact": True,
            "every_core_metric_row_re_evaluated": True,
            "raw_support_every_row_matches_manifest": True,
            "raw_to_effective_area_conserved": True,
            "context_not_used": True,
        },
    }
    write_json_new(output_dir / "acquisition_summary.json", summary)
    return summary


def _read_box_rgb(slide: Any, box: ReadBox) -> np.ndarray:
    from PIL import Image

    if not box.in_bounds:
        raise ValueError("core read box is out of bounds")
    image = slide.read_region((box.x0, box.y0), 0, (box.width, box.height)).convert("RGB")
    image = image.resize((TARGET_PX, TARGET_PX), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.uint8)
    if array.shape != (TARGET_PX, TARGET_PX, 3):
        raise ValueError(f"invalid resized RGB shape {array.shape}")
    return array


def build_uni2(checkpoint: Path, device: Any) -> Any:
    import timm
    import torch

    model = timm.create_model(
        "vit_giant_patch14_224",
        pretrained=False,
        img_size=224,
        patch_size=14,
        depth=24,
        num_heads=24,
        init_values=1e-5,
        embed_dim=DIMENSION,
        mlp_ratio=2.66667 * 2,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        reg_tokens=8,
        dynamic_img_size=True,
    )
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    message = model.load_state_dict(state, strict=True)
    if message.missing_keys or message.unexpected_keys:
        raise RuntimeError(f"strict UNI2-h load failed: {message}")
    return model.eval().to(device=device, dtype=torch.float32)


def _validate_owned_gpu_process(expected_gpu_uuid: str) -> dict[str, Any]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    current_pid = os.getpid()
    names: dict[int, str] = {}
    observed_uuid: str | None = None
    for line in result.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) == 3 and fields[1].isdigit() and int(fields[1]) == current_pid:
            observed_uuid = fields[0]
            names[current_pid] = fields[2]
    execution_resources.validate_gpu_process_names({current_pid}, names)
    if observed_uuid != expected_gpu_uuid:
        raise RuntimeError(
            f"owned GPU UUID mismatch: expected {expected_gpu_uuid}, observed {observed_uuid}"
        )
    return {
        "pid": current_pid,
        "gpu_uuid": observed_uuid,
        "raw_process_name": names[current_pid],
    }


def configure_torch(expected_gpu_uuid: str, device_name: str = "cuda:0") -> tuple[Any, dict[str, Any]]:
    import torch

    identity = execution_resources.python_identity()
    if device_name != "cuda:0" or not torch.cuda.is_available():
        raise RuntimeError("registered cuda:0 is unavailable")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    probe = torch.empty(1, device=device, dtype=torch.float32)
    torch.cuda.synchronize(device)
    del probe
    gpu_identity = _validate_owned_gpu_process(expected_gpu_uuid)
    torch.cuda.reset_peak_memory_stats(device)
    return device, {**identity, **gpu_identity}


def _image_transform() -> Any:
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def infer_rgb_batch(model: Any, rgb_images: list[np.ndarray], device: Any) -> np.ndarray:
    import torch

    transform = _image_transform()
    tensor = torch.stack([transform(image) for image in rgb_images]).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        result = model(tensor)
    matrix = result.detach().to(device="cpu", dtype=torch.float32).numpy()
    if matrix.shape != (len(rgb_images), DIMENSION) or not np.isfinite(matrix).all():
        raise RuntimeError(f"invalid encoder result {matrix.shape}")
    return matrix


def _core_box_from_manifest_row(row: Any) -> ReadBox:
    return ReadBox(
        x0=int(row.core_read_x0_level0_px),
        y0=int(row.core_read_y0_level0_px),
        width=int(row.core_read_width_level0_px),
        height=int(row.core_read_height_level0_px),
        center_x_level0_px=float(row.center_x_level0_px),
        center_y_level0_px=float(row.center_y_level0_px),
        realized_center_x_um=float(row.center_x_um),
        realized_center_y_um=float(row.center_y_um),
        in_bounds=True,
    )


class CoreImageLoader:
    """Threaded core-only decoder with one read-only OpenSlide handle per worker."""

    def __init__(self, slide_path: Path, workers: int) -> None:
        execution_resources.validate_worker_pools([workers])
        if workers < 1:
            raise ValueError("at least one decoding worker is required")
        self.slide_path = Path(slide_path)
        self.workers = workers
        self._local = threading.local()
        self._handles: list[Any] = []
        self._handle_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="core_decode")

    def _read(self, row: Any) -> np.ndarray:
        import openslide

        handle = getattr(self._local, "slide", None)
        if handle is None:
            handle = openslide.OpenSlide(str(self.slide_path))
            self._local.slide = handle
            with self._handle_lock:
                self._handles.append(handle)
        return _read_box_rgb(handle, _core_box_from_manifest_row(row))

    def read_rows(self, rows: list[Any]) -> list[np.ndarray]:
        return list(self._executor.map(self._read, rows))

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
        for handle in self._handles:
            handle.close()

    def __enter__(self) -> "CoreImageLoader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def _infer_core_rows(
    *,
    model: Any,
    device: Any,
    loader: CoreImageLoader,
    frame: pd.DataFrame,
    batch_size: int,
    monitor: ResourceMonitor,
    output: np.ndarray | None = None,
) -> np.ndarray:
    if batch_size < 1 or batch_size > 256:
        raise ValueError("production batch size must be between 1 and 256")
    result = output
    if result is None:
        result = np.empty((len(frame), DIMENSION), dtype=np.float32)
    if result.shape != (len(frame), DIMENSION) or result.dtype != np.float32:
        raise ValueError("encoder output buffer is not float32 (N,1536)")
    for start in range(0, len(frame), batch_size):
        monitor.check()
        stop = min(len(frame), start + batch_size)
        rows = list(frame.iloc[start:stop].itertuples(index=False))
        images = loader.read_rows(rows)
        result[start:stop] = infer_rgb_batch(model, images, device)
    return result


def encode_single_patch_wsi(
    *,
    wsi_id: str,
    slide_path: Path,
    acquisition_dir: Path,
    replay_manifest_path: Path,
    checkpoint: Path,
    output_dir: Path,
    expected_wsi_sha256: str,
    registration_sha256: str,
    gpu_uuid: str,
    batch_size: int,
    cpu_workers: int,
    execution_policy_sha256: str,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    import torch

    if wsi_id not in FIXED_WSI:
        raise ValueError("WSI is outside the fixed V16-1 scope")
    if not 1 <= batch_size <= 256:
        raise ValueError("registered batch size must be in [1,256]")
    execution_resources.validate_worker_pools([cpu_workers])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must equal the registered GPU UUID")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    acquisition = json.loads(
        (Path(acquisition_dir) / "acquisition_summary.json").read_text(encoding="utf-8")
    )
    if (
        acquisition["status"] != "measured_complete_core_only_migration_audited"
        or not acquisition["encoder_eligible_nonempty_core_valid_set"]
    ):
        raise RuntimeError("WSI does not have a measured nonempty core-only valid set")
    monitor.check()
    if sha256_file(slide_path) != expected_wsi_sha256:
        raise RuntimeError("WSI content hash changed after registration")
    checkpoint_sha256 = sha256_file(checkpoint)
    if checkpoint_sha256 != CHECKPOINT_SHA256:
        raise RuntimeError("checkpoint hash mismatch")
    full = pd.read_parquet(
        Path(acquisition_dir) / "full_grid_core_only_patch_manifest.parquet"
    )
    valid = full.loc[full["qc_pass"].astype(bool)].sort_values(
        ["global_grid_row", "global_grid_column"], kind="stable"
    ).reset_index(drop=True)
    if len(valid) != int(acquisition["valid_positions"]):
        raise RuntimeError("valid core-only manifest count changed")
    if len(valid) < 1:
        raise RuntimeError("input_not_qualified_empty_core_valid_set")
    valid["feature_row"] = np.arange(len(valid), dtype=np.int64)
    replay = pd.read_csv(replay_manifest_path, sep="\t")
    if len(replay) < 1 or len(replay) > 256 or len(replay) % batch_size:
        raise RuntimeError("replay manifest must contain bounded complete production batches")
    if replay["patch_id"].tolist() != valid.iloc[: len(replay)]["patch_id"].tolist():
        raise RuntimeError("replay manifest is not the canonical production prefix")
    expected_batch_ids = [
        f"{wsi_id}|{gpu_uuid}|batch{index // batch_size:06d}" for index in range(len(replay))
    ]
    if (
        set(replay["production_gpu_uuid"].astype(str)) != {gpu_uuid}
        or replay["production_batch_id"].astype(str).tolist() != expected_batch_ids
    ):
        raise RuntimeError("replay manifest device or production-batch mapping changed")
    device, process_identity = configure_torch(gpu_uuid, "cuda:0")
    process_identity.update(
        {
            "ppid": os.getppid(),
            "script_path": str(Path(__file__).resolve()),
            "run_id": RUN_ID,
        }
    )
    load_started = time.monotonic()
    model = build_uni2(checkpoint, device)
    model_load_seconds = time.monotonic() - load_started
    torch.cuda.synchronize(device)
    raw_path = output_dir / "z112.float32.npy"
    raw = np.lib.format.open_memmap(
        raw_path, mode="w+", dtype=np.float32, shape=(len(valid), DIMENSION)
    )
    with CoreImageLoader(slide_path, cpu_workers) as loader:
        started = time.monotonic()
        _infer_core_rows(
            model=model,
            device=device,
            loader=loader,
            frame=valid,
            batch_size=batch_size,
            monitor=monitor,
            output=raw,
        )
        torch.cuda.synchronize(device)
        main_seconds = time.monotonic() - started
        raw.flush()
        if not np.isfinite(raw).all():
            raise RuntimeError("nonfinite raw core feature")
        replay_started = time.monotonic()
        repeated = _infer_core_rows(
            model=model,
            device=device,
            loader=loader,
            frame=valid.iloc[: len(replay)],
            batch_size=batch_size,
            monitor=monitor,
        )
        torch.cuda.synchronize(device)
        replay_seconds = time.monotonic() - replay_started
    original_prefix = np.asarray(raw[: len(replay)])
    replay_checks = {
        "positions": len(replay),
        "full_batches": len(replay) // batch_size,
        "batch_size": batch_size,
        "patch_ids_exact": True,
        "shape_exact": list(repeated.shape) == [len(replay), DIMENSION],
        "bitwise_equal": bool(np.array_equal(original_prefix, repeated)),
        "rtol_atol_1e_12": bool(
            np.allclose(original_prefix, repeated, rtol=1e-12, atol=1e-12)
        ),
        "wall_seconds": replay_seconds,
        "original_prefix_sha256": sha256_bytes(
            np.ascontiguousarray(original_prefix).tobytes()
        ),
        "reextract_sha256": sha256_bytes(np.ascontiguousarray(repeated).tobytes()),
    }
    if not all(
        replay_checks[key]
        for key in ("patch_ids_exact", "shape_exact", "rtol_atol_1e_12")
    ):
        raise RuntimeError("encoder replay failed")
    normalized = normalize_core(raw)
    distinct = exact_distinct_rows(normalized)
    normalized_path = output_dir / "x112_l2.float64.npy"
    np.save(normalized_path, normalized, allow_pickle=False)
    mapping_columns = [
        "route_namespace",
        "patient_id",
        "wsi_id",
        "grid_version",
        "global_grid_row",
        "global_grid_column",
        "patch_id",
        "center_x_um",
        "center_y_um",
        "center_x_level0_px",
        "center_y_level0_px",
        "core_read_x0_level0_px",
        "core_read_y0_level0_px",
        "core_read_width_level0_px",
        "core_read_height_level0_px",
        "native_mpp_x",
        "native_mpp_y",
        "raw_support_pixels_0p5um",
        "effective_valid_tissue_area_um2",
        "representation_version",
        "production_gpu_uuid",
        "production_batch_id",
    ]
    valid["feature_row"] = np.arange(len(valid), dtype=np.int64)
    valid["production_gpu_uuid"] = gpu_uuid
    valid["production_batch_id"] = [
        f"{wsi_id}|{gpu_uuid}|batch{index // batch_size:06d}" for index in range(len(valid))
    ]
    mapping_path = output_dir / "feature_mapping.parquet"
    write_parquet_new(mapping_path, valid[mapping_columns + ["feature_row"]])
    raw_reloaded = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    normalized_reloaded = np.load(normalized_path, mmap_mode="r", allow_pickle=False)
    norms = np.linalg.norm(normalized, axis=1)
    cache_metadata = {
        "run_id": RUN_ID,
        "encoder_registration_sha256": registration_sha256,
        "representation_version": REPRESENTATION_VERSION,
        "feature_dimension": DIMENSION,
        "input_scales_um": [CORE_UM],
        "qc_scope": "core112_only",
        "support_version": QC_VERSION,
        "execution_policy_sha256": execution_policy_sha256,
        "production_gpu_uuid": gpu_uuid,
        "production_batch_size": batch_size,
        "production_cpu_workers": cpu_workers,
        # The canonical feature mapping contains every production patch, GPU UUID,
        # and batch ID, so its digest binds the complete production composition.
        "production_batch_manifest_sha256": sha256_file(mapping_path),
        "context_features": False,
        "scale_fusion": False,
    }
    validate_cache_metadata(cache_metadata)
    summary = {
        "schema_version": "contextmotifsurv.v16.single_patch_encoder_summary.1.0.0",
        "algorithm_version": ALGORITHM_VERSION,
        "status": "complete_replay_passed"
        if distinct >= 50
        else "complete_distinct_gate_failed",
        "run_id": RUN_ID,
        "wsi_id": wsi_id,
        "positions": int(len(valid)),
        "raw_shape": [int(len(valid)), DIMENSION],
        "normalized_shape": [int(len(valid)), DIMENSION],
        "center_input_dimension": DIMENSION,
        "storage_dtype": "float32",
        "inference_dtype": "float32",
        "normalized_dtype": "float64",
        "formula": "z112/L2(z112)",
        "normalized_exact_distinct_rows": distinct,
        "minimum_50_distinct_gate": bool(distinct >= 50),
        "normalized_row_norm_min": float(norms.min()),
        "normalized_row_norm_max": float(norms.max()),
        "tf32": False,
        "autocast": False,
        "deterministic_algorithms": True,
        "batch_size": batch_size,
        "cpu_decode_workers": cpu_workers,
        "production_gpu_uuid": gpu_uuid,
        "process_identity": process_identity,
        "model_load_seconds": model_load_seconds,
        "main_core_encoder_wall_seconds": main_seconds,
        "main_encoder_channels": 1,
        "main_context_encoder_calls": 0,
        "replay_additional_positions": len(replay),
        "replay": replay_checks,
        "export_reload": {
            "raw_shape_dtype_exact": raw_reloaded.shape == raw.shape
            and raw_reloaded.dtype == np.float32,
            "normalized_exact": bool(np.array_equal(normalized_reloaded, normalized)),
            "mapping_rows_exact": len(pd.read_parquet(mapping_path)) == len(valid),
        },
        "cache_metadata": cache_metadata,
        "hashes": {
            "z112": sha256_file(raw_path),
            "x112_l2": sha256_file(normalized_path),
            "feature_mapping": sha256_file(mapping_path),
            "replay_manifest": sha256_file(replay_manifest_path),
            "checkpoint": checkpoint_sha256,
        },
    }
    del normalized, normalized_reloaded, raw_reloaded, raw, repeated, model
    torch.cuda.empty_cache()
    write_json_new(output_dir / "encoder_summary.json", summary)
    return summary


def make_encoder_replay_manifest(
    *,
    acquisition_dir: Path,
    output_path: Path,
    gpu_uuid: str,
    batch_size: int,
    maximum_positions: int = 256,
) -> dict[str, Any]:
    frame = pd.read_parquet(
        Path(acquisition_dir) / "full_grid_core_only_patch_manifest.parquet"
    )
    valid = frame.loc[frame["qc_pass"].astype(bool)].sort_values(
        ["global_grid_row", "global_grid_column"], kind="stable"
    ).reset_index(drop=True)
    if not 1 <= batch_size <= 256 or maximum_positions != 256:
        raise ValueError("invalid registered replay batch policy")
    complete_batches = min(len(valid) // batch_size, maximum_positions // batch_size)
    count = batch_size * complete_batches
    if count < 1:
        raise ValueError("no complete production batch is available for replay")
    replay = valid.iloc[:count][
        [
            "patient_id",
            "wsi_id",
            "grid_version",
            "global_grid_row",
            "global_grid_column",
            "patch_id",
        ]
    ].copy()
    replay["production_batch_index"] = np.repeat(np.arange(complete_batches), batch_size)
    replay["position_within_batch"] = np.tile(np.arange(batch_size), complete_batches)
    replay["production_gpu_uuid"] = gpu_uuid
    replay["production_batch_id"] = [
        f"{replay.iloc[index]['wsi_id']}|{gpu_uuid}|batch{index // batch_size:06d}"
        for index in range(len(replay))
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    replay.to_csv(output_path, sep="\t", index=False, lineterminator="\n")
    return {
        "positions": count,
        "batch_size": batch_size,
        "complete_batches": complete_batches,
        "gpu_uuid": gpu_uuid,
        "first_patch_id": replay.iloc[0]["patch_id"],
        "last_patch_id": replay.iloc[-1]["patch_id"],
        "sha256": sha256_file(output_path),
    }


def make_fit_sample_manifest(
    *, feature_mapping_path: Path, output_path: Path, cap: int = 20_000
) -> dict[str, Any]:
    frame = pd.read_parquet(feature_mapping_path).sort_values("feature_row", kind="stable")
    if frame["feature_row"].tolist() != list(range(len(frame))):
        raise ValueError("feature rows are not canonical and contiguous")
    indices = canonical_sample_indices(len(frame), cap=cap, seed=11)
    selected = frame.iloc[indices][
        [
            "patient_id",
            "wsi_id",
            "grid_version",
            "global_grid_row",
            "global_grid_column",
            "patch_id",
            "feature_row",
        ]
    ].copy()
    selected["sample_order"] = np.arange(len(selected), dtype=np.int64)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    selected.to_csv(output_path, sep="\t", index=False, lineterminator="\n")
    return {
        "population_rows": int(len(frame)),
        "sample_rows": int(len(selected)),
        "sampled_without_replacement": bool(len(frame) > cap),
        "seed": 11,
        "sha256": sha256_file(output_path),
    }


def _write_fixed_label_diagnostics(
    *,
    output_dir: Path,
    full_manifest: pd.DataFrame,
    local_mapping: pd.DataFrame,
    cluster_rows: list[dict[str, Any]],
) -> dict[str, str]:
    from PIL import Image

    output_dir = Path(output_dir)
    rows = int(full_manifest["global_grid_row"].max()) + 1
    columns = int(full_manifest["global_grid_column"].max()) + 1
    rgb = np.full((rows, columns, 3), 235, dtype=np.uint8)
    for row in local_mapping.itertuples(index=False):
        local_id = int(row.local_id)
        color = (
            (37 * local_id + 53) % 256,
            (97 * local_id + 29) % 256,
            (193 * local_id + 11) % 256,
        )
        rgb[int(row.global_grid_row), int(row.global_grid_column)] = color
    label_map = output_dir / "fixed_local_label_map.png"
    Image.fromarray(rgb, mode="RGB").resize(
        (max(columns * 3, 1), max(rows * 3, 1)), Image.Resampling.NEAREST
    ).save(label_map)
    diagnostics: list[dict[str, Any]] = []
    for cluster in range(50):
        subset = local_mapping.loc[local_mapping["local_id"] == cluster].sort_values(
            ["distance_to_local_center", "patch_id"], kind="stable"
        )
        nearest = subset.iloc[0]
        farthest = subset.sort_values(
            ["distance_to_local_center", "patch_id"], ascending=[False, True], kind="stable"
        ).iloc[0]
        diagnostics.append(
            {
                "local_id": cluster,
                "nearest_patch_id": nearest["patch_id"],
                "nearest_distance": float(nearest["distance_to_local_center"]),
                "farthest_patch_id": farthest["patch_id"],
                "farthest_distance": float(farthest["distance_to_local_center"]),
                "member_count": int(cluster_rows[cluster]["member_count"]),
            }
        )
    diagnostic_manifest = output_dir / "fixed_local_label_diagnostics.tsv"
    pd.DataFrame(diagnostics).to_csv(
        diagnostic_manifest, sep="\t", index=False, lineterminator="\n"
    )
    return {
        "label_map": str(label_map),
        "label_map_sha256": sha256_file(label_map),
        "diagnostic_manifest": str(diagnostic_manifest),
        "diagnostic_manifest_sha256": sha256_file(diagnostic_manifest),
    }


def fit_local_k50(
    *,
    wsi_id: str,
    feature_dir: Path,
    acquisition_dir: Path,
    sample_manifest_path: Path,
    output_dir: Path,
    registration_sha256: str,
    monitor: ResourceMonitor,
    main_output_dir: Path | None = None,
) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    if wsi_id not in FIXED_WSI:
        raise ValueError("WSI is outside the fixed V16-1 scope")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    feature_dir = Path(feature_dir)
    mapping = pd.read_parquet(feature_dir / "feature_mapping.parquet").sort_values(
        "feature_row", kind="stable"
    ).reset_index(drop=True)
    sample = pd.read_csv(sample_manifest_path, sep="\t")
    if sample["patch_id"].duplicated().any():
        raise RuntimeError("fit sample contains duplicate patches")
    if not np.array_equal(sample["sample_order"].to_numpy(), np.arange(len(sample))):
        raise RuntimeError("fit sample order is invalid")
    feature_rows = sample["feature_row"].to_numpy(dtype=np.int64)
    matrix = np.load(feature_dir / "x112_l2.float64.npy", mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(mapping), DIMENSION) or matrix.dtype != np.float64:
        raise RuntimeError("normalized feature cache shape or dtype mismatch")
    if not np.isfinite(matrix).all() or exact_distinct_rows(matrix) < 50:
        raise RuntimeError("fewer than 50 finite exact distinct normalized feature rows")
    fit_matrix = np.ascontiguousarray(matrix[feature_rows], dtype=np.float64)
    monitor.check()
    fit_started = time.monotonic()
    model = KMeans(
        n_clusters=50,
        init="k-means++",
        n_init=20,
        max_iter=300,
        tol=1e-4,
        verbose=0,
        random_state=11,
        copy_x=True,
        algorithm="lloyd",
    )
    with threadpool_limits(limits=1):
        model.fit(fit_matrix)
    fit_seconds = time.monotonic() - fit_started
    monitor.check()
    if int(model.n_iter_) >= 300:
        raise RuntimeError("local KMeans reached max_iter without registered convergence evidence")
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    if centers.shape != (50, DIMENSION) or not np.isfinite(centers).all():
        raise RuntimeError("local centers have invalid shape or values")
    assignment_started = time.monotonic()
    labels, distances = nearest_centers(matrix, centers)
    areas = mapping["effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
    descriptors, cluster_rows = all_member_descriptors(matrix, labels, areas, k=50)
    for row in cluster_rows:
        index = labels == int(row["local_id"])
        row["mean_distance_to_center"] = float(np.mean(distances[index]))
        row["max_distance_to_center"] = float(np.max(distances[index]))
    assignment_seconds = time.monotonic() - assignment_started
    counts = np.bincount(labels, minlength=50)
    if len(counts) != 50 or np.any(counts == 0):
        raise RuntimeError("local K50 contains an empty cluster")
    total_area = math.fsum(float(value) for value in areas)
    cluster_area = math.fsum(float(row["effective_area_um2"]) for row in cluster_rows)
    if not math.isclose(total_area, cluster_area, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("effective area is not conserved")
    outputs = {
        "centers": output_dir / "local_centers_1536.float64.npy",
        "labels": output_dir / "all_valid_labels.int32.npy",
        "distances": output_dir / "all_valid_distances.float64.npy",
        "descriptors": output_dir / "local_descriptors_3072.float64.npy",
    }
    for name, value in (
        ("centers", centers),
        ("labels", labels),
        ("distances", distances),
        ("descriptors", descriptors),
    ):
        np.save(outputs[name], value, allow_pickle=False)
    model_export = output_dir / "local_model.json"
    write_json_new(
        model_export,
        {
            "schema_version": "contextmotifsurv.v16.single_patch_local_model.1.0.0",
            "run_id": RUN_ID,
            "wsi_id": wsi_id,
            "local_dictionary_version": f"{RUN_ID}|{wsi_id}|K50|seed11",
            "center_file": outputs["centers"].name,
            "center_dimension": DIMENSION,
            "parameters": {
                "K": 50,
                "init": "k-means++",
                "n_init": 20,
                "algorithm": "lloyd",
                "max_iter": 300,
                "tol": 1e-4,
                "seed": 11,
            },
        },
    )
    local_mapping = mapping[
        [
            "patient_id",
            "wsi_id",
            "grid_version",
            "global_grid_row",
            "global_grid_column",
            "patch_id",
            "feature_row",
            "effective_valid_tissue_area_um2",
        ]
    ].copy()
    local_mapping["local_dictionary_version"] = f"{RUN_ID}|{wsi_id}|K50|seed11"
    local_mapping["local_id"] = labels
    local_mapping["distance_to_local_center"] = distances
    mapping_path = output_dir / "all_valid_patch_local_mapping.parquet"
    write_parquet_new(mapping_path, local_mapping)
    cluster_path = output_dir / "local_cluster_summary.tsv"
    pd.DataFrame(cluster_rows).to_csv(cluster_path, sep="\t", index=False, lineterminator="\n")
    permutation = permutation_equivalence(matrix, labels, centers, descriptors, distances)
    write_json_new(output_dir / "local_label_permutation_check.json", permutation)
    reloaded_centers = np.load(outputs["centers"], allow_pickle=False)
    reloaded_labels, reloaded_distances = nearest_centers(matrix, reloaded_centers)
    reloaded_descriptors, _ = all_member_descriptors(matrix, reloaded_labels, areas, k=50)
    export_reload = {
        "model_metadata_wsi_exact": json.loads(model_export.read_text(encoding="utf-8"))[
            "wsi_id"
        ]
        == wsi_id,
        "centers_exact": bool(np.array_equal(reloaded_centers, centers)),
        "center_reassignment_labels_exact": bool(np.array_equal(reloaded_labels, labels)),
        "center_reassignment_distances_rtol_atol_1e_12": bool(
            np.allclose(reloaded_distances, distances, rtol=1e-12, atol=1e-12)
        ),
        "descriptor_recompute_rtol_atol_1e_12": bool(
            np.allclose(reloaded_descriptors, descriptors, rtol=1e-12, atol=1e-12)
        ),
        "mapping_patch_ids_exact": pd.read_parquet(mapping_path)["patch_id"].tolist()
        == mapping["patch_id"].tolist(),
    }
    if not all(export_reload.values()) or permutation["status"] != "passed":
        raise RuntimeError("model export/reload or label-permutation verification failed")
    full_manifest = pd.read_parquet(
        Path(acquisition_dir) / "full_grid_core_only_patch_manifest.parquet"
    )
    diagnostics = _write_fixed_label_diagnostics(
        output_dir=output_dir,
        full_manifest=full_manifest,
        local_mapping=local_mapping,
        cluster_rows=cluster_rows,
    )
    replay: dict[str, Any] | None = None
    if main_output_dir is not None:
        main_output_dir = Path(main_output_dir)
        main_mapping = pd.read_parquet(
            main_output_dir / "all_valid_patch_local_mapping.parquet"
        )
        replay_checks = {
            "sample_manifest_sha256_same": True,
            "patch_ids_exact": main_mapping["patch_id"].tolist()
            == local_mapping["patch_id"].tolist(),
            "labels_exact": bool(
                np.array_equal(
                    np.load(main_output_dir / outputs["labels"].name, allow_pickle=False),
                    labels,
                )
            ),
            "centers_rtol_atol_1e_12": bool(
                np.allclose(
                    np.load(main_output_dir / outputs["centers"].name, allow_pickle=False),
                    centers,
                    rtol=1e-12,
                    atol=1e-12,
                )
            ),
            "distances_rtol_atol_1e_12": bool(
                np.allclose(
                    np.load(main_output_dir / outputs["distances"].name, allow_pickle=False),
                    distances,
                    rtol=1e-12,
                    atol=1e-12,
                )
            ),
            "descriptors_rtol_atol_1e_12": bool(
                np.allclose(
                    np.load(main_output_dir / outputs["descriptors"].name, allow_pickle=False),
                    descriptors,
                    rtol=1e-12,
                    atol=1e-12,
                )
            ),
        }
        replay = {
            "status": "passed" if all(replay_checks.values()) else "failed",
            "checks": replay_checks,
            "bitwise_hash_differences": {
                key: sha256_file(outputs[key])
                != sha256_file(main_output_dir / outputs[key].name)
                for key in ("centers", "labels", "distances", "descriptors")
            },
        }
        if replay["status"] != "passed":
            raise RuntimeError("same-input seed11 replay failed")
    summary = {
        "schema_version": "contextmotifsurv.v16.single_patch_local_fit_summary.1.0.0",
        "algorithm_version": ALGORITHM_VERSION,
        "status": "passed",
        "run_id": RUN_ID,
        "fit_registration_sha256": registration_sha256,
        "run_kind": "replay" if main_output_dir is not None else "main",
        "wsi_id": wsi_id,
        "population_rows": int(len(matrix)),
        "fit_sample_rows": int(len(fit_matrix)),
        "fit_parameters": {
            "K": 50,
            "init": "k-means++",
            "n_init": 20,
            "algorithm": "lloyd",
            "max_iter": 300,
            "tol": 1e-4,
            "seed": 11,
        },
        "n_iter_best_initialization": int(model.n_iter_),
        "converged_before_max_iter": int(model.n_iter_) < 300,
        "inertia": float(model.inertia_),
        "nonempty_clusters": int(np.count_nonzero(counts)),
        "minimum_cluster_members": int(counts.min()),
        "maximum_cluster_members": int(counts.max()),
        "assigned_positions": int(len(labels)),
        "all_valid_positions_assigned_exact": int(len(labels)) == int(len(mapping)),
        "total_effective_area_um2": total_area,
        "cluster_effective_area_sum_um2": cluster_area,
        "area_conserved_rtol_atol_1e_12": True,
        "center_shape": list(centers.shape),
        "descriptor_shape": list(descriptors.shape),
        "finite_centers_distances_descriptors": bool(
            np.isfinite(centers).all()
            and np.isfinite(distances).all()
            and np.isfinite(descriptors).all()
        ),
        "fit_wall_seconds": fit_seconds,
        "assignment_descriptor_wall_seconds": assignment_seconds,
        "export_reload": export_reload,
        "label_permutation": permutation,
        "fixed_diagnostics": diagnostics,
        "replay": replay,
        "hashes": {
            "sample_manifest": sha256_file(sample_manifest_path),
            "feature_mapping": sha256_file(feature_dir / "feature_mapping.parquet"),
            "model_export": sha256_file(model_export),
            **{name: sha256_file(path) for name, path in outputs.items()},
            "all_valid_mapping": sha256_file(mapping_path),
            "cluster_summary": sha256_file(cluster_path),
        },
    }
    write_json_new(output_dir / "local_fit_summary.json", summary)
    return summary
