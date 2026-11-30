"""V16-1 whole-WSI grid, support, encoder, local K50, and replay tools.

This module is independent of all legacy route packages.  It accepts only the
two outcome-blind WSI identities fixed by the V16-1 stage configuration.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import psutil


DIMENSION_PER_SCALE = 1536
COMBINED_DIMENSION = 3072
DESCRIPTOR_DIMENSION = 6144
TARGET_PX = 224


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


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


def directory_apparent_bytes(path: Path) -> int:
    if not Path(path).exists():
        return 0
    total = 0
    for item in Path(path).rglob("*"):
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
    dimensions: tuple[int, int], mpp_x: float, mpp_y: float, step_um: float = 112.0
) -> tuple[int, int]:
    if min(dimensions) <= 0 or min(mpp_x, mpp_y, step_um) <= 0:
        raise ValueError("invalid slide geometry")
    columns = int(math.floor(dimensions[0] * mpp_x / step_um))
    rows = int(math.floor(dimensions[1] * mpp_y / step_um))
    if rows < 1 or columns < 1:
        raise ValueError("slide is smaller than one grid cell")
    return rows, columns


def patch_identifier(wsi_id: str, row: int, column: int) -> str:
    return f"{wsi_id}|v16grid0|r{row:05d}|c{column:05d}"


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("RGB uint8 image required")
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


@dataclass(frozen=True)
class QcMetrics:
    tissue_fraction: float
    focus_laplacian_variance: float
    brightness_dynamic_range_p95_p05: float
    dark_fraction: float
    extreme_chroma_fraction: float


def measure_image_qc(rgb: np.ndarray) -> tuple[QcMetrics, np.ndarray]:
    array = np.asarray(rgb, dtype=np.uint8)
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
                np.percentile(tissue_brightness, 95)
                - np.percentile(tissue_brightness, 5)
            ),
            dark_fraction=float(np.mean(tissue_brightness < 35.0)),
            extreme_chroma_fraction=float(np.mean(extreme)),
        ),
        mask,
    )


def qc_reasons(core: QcMetrics, context: QcMetrics) -> tuple[str, ...]:
    checks = (
        (core.tissue_fraction < 0.65, "core_low_tissue"),
        (context.tissue_fraction < 0.50, "context_low_tissue"),
        (core.focus_laplacian_variance < 100.0, "core_low_focus"),
        (context.focus_laplacian_variance < 80.0, "context_low_focus"),
        (core.brightness_dynamic_range_p95_p05 < 30.0, "core_low_dynamic_range"),
        (context.brightness_dynamic_range_p95_p05 < 30.0, "context_low_dynamic_range"),
        (core.dark_fraction > 0.05, "core_excess_dark"),
        (context.dark_fraction > 0.05, "context_excess_dark"),
        (core.extreme_chroma_fraction > 0.05, "core_excess_extreme_chroma"),
        (context.extreme_chroma_fraction > 0.05, "context_excess_extreme_chroma"),
    )
    return tuple(reason for failed, reason in checks if failed)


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


def normalize_scales(z112: np.ndarray, z224: np.ndarray) -> np.ndarray:
    a = np.asarray(z112, dtype=np.float64)
    b = np.asarray(z224, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != DIMENSION_PER_SCALE:
        raise ValueError("invalid feature dimensions")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite features")
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    if np.any(na == 0.0) or np.any(nb == 0.0):
        raise ValueError("zero-norm features")
    return np.concatenate((a / na[:, None], b / nb[:, None]), axis=1) / math.sqrt(2.0)


def exact_distinct_rows(matrix: np.ndarray) -> int:
    value = np.ascontiguousarray(np.asarray(matrix, dtype=np.float64))
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("finite matrix required")
    return int(len(np.unique(value.view(np.dtype((np.void, value.dtype.itemsize * value.shape[1]))))))


def canonical_sample_indices(n_rows: int, cap: int = 20_000, seed: int = 11) -> np.ndarray:
    if n_rows < 1 or cap < 1:
        raise ValueError("positive row counts required")
    if n_rows <= cap:
        return np.arange(n_rows, dtype=np.int64)
    selected = np.random.RandomState(seed).choice(n_rows, size=cap, replace=False)
    return np.sort(selected.astype(np.int64))


def nearest_centers(matrix: np.ndarray, centers: np.ndarray, chunk_rows: int = 256) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(matrix, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    if x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1] or not len(c):
        raise ValueError("unaligned matrix and centers")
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
    if x.shape != (len(y), COMBINED_DIMENSION) or len(a) != len(y):
        raise ValueError("descriptor inputs do not align")
    if not np.isfinite(x).all() or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("descriptor inputs must be finite with positive area")
    output = np.empty((k, DESCRIPTOR_DIMENSION), dtype=np.float64)
    summaries: list[dict[str, Any]] = []
    for cluster in range(k):
        index = np.flatnonzero(y == cluster)
        if not len(index):
            raise ValueError(f"empty cluster {cluster}")
        weights = a[index] / math.fsum(float(v) for v in a[index])
        mean = np.zeros(COMBINED_DIMENSION, dtype=np.float64)
        for row, weight in zip(x[index], weights):
            mean += float(weight) * row
        variance = np.zeros(COMBINED_DIMENSION, dtype=np.float64)
        for row, weight in zip(x[index], weights):
            variance += float(weight) * (row - mean) ** 2
        output[cluster] = np.concatenate((mean, np.sqrt(variance)))
        summaries.append(
            {
                "local_id": cluster,
                "member_count": int(len(index)),
                "effective_area_um2": math.fsum(float(v) for v in a[index]),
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
    old_to_new = np.arange(k - 1, -1, -1, dtype=np.int32)
    permuted_centers = np.empty_like(centers)
    permuted_descriptors = np.empty_like(descriptors)
    for old, new in enumerate(old_to_new):
        permuted_centers[new] = centers[old]
        permuted_descriptors[new] = descriptors[old]
    permuted_labels, permuted_distances = nearest_centers(matrix, permuted_centers)
    expected = old_to_new[np.asarray(labels, dtype=np.int64)]
    inverse_aligned = old_to_new[permuted_labels]
    checks = {
        "permuted_assignment_exact": bool(np.array_equal(permuted_labels, expected)),
        "physical_patch_alignment_exact": bool(np.array_equal(inverse_aligned, labels)),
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
        "permutation": old_to_new.tolist(),
        "checks": checks,
    }


class BudgetStop(RuntimeError):
    pass


class ResourceMonitor:
    """One-second sampled process-tree, GPU, disk, and monotonic-wall monitor."""

    def __init__(
        self,
        *,
        output_root: Path,
        physical_gpu: int,
        wall_limit_seconds: float,
        ram_limit_bytes: int,
        gpu_limit_bytes: int,
        disk_limit_bytes: int,
        stop_fraction: float = 0.90,
        period_seconds: float = 1.0,
    ) -> None:
        self.output_root = Path(output_root)
        self.physical_gpu = int(physical_gpu)
        self.wall_limit_seconds = float(wall_limit_seconds)
        self.ram_limit_bytes = int(ram_limit_bytes)
        self.gpu_limit_bytes = int(gpu_limit_bytes)
        self.disk_limit_bytes = int(disk_limit_bytes)
        self.stop_fraction = float(stop_fraction)
        self.period_seconds = float(period_seconds)
        self.started = time.monotonic()
        self.start_disk_bytes = directory_apparent_bytes(self.output_root)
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
        rss_values = []
        pids = []
        for process in processes:
            try:
                rss_values.append(int(process.memory_info().rss))
                pids.append(int(process.pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return sum(rss_values), max(rss_values, default=0), pids

    def _gpu_metrics(self, pids: Iterable[int]) -> tuple[int | None, int | None]:
        own_mib = 0
        device_mib: int | None = None
        try:
            query = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if query.returncode != 0:
                raise RuntimeError(f"compute query rc={query.returncode}: {query.stderr.strip()}")
            wanted = set(int(value) for value in pids)
            for line in query.stdout.splitlines():
                fields = [value.strip() for value in line.split(",")]
                if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) in wanted:
                    own_mib += int(fields[1])
            device = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.physical_gpu}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if device.returncode != 0:
                raise RuntimeError(f"device query rc={device.returncode}: {device.stderr.strip()}")
            device_mib = int(device.stdout.strip().splitlines()[0])
            return own_mib * 1024**2, device_mib * 1024**2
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
            own_candidates = [v for v in (gpu_own, torch_reserved) if v is not None]
            own_gpu = max(own_candidates) if own_candidates else None
            disk_delta = max(0, directory_apparent_bytes(self.output_root) - self.start_disk_bytes)
            elapsed = time.monotonic() - self.started
            sample = {
                "monotonic_elapsed_seconds": elapsed,
                "process_tree_rss_bytes": tree_rss,
                "single_process_max_rss_bytes": single_rss,
                "getrusage_main_ru_maxrss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "torch_peak_allocated_bytes": torch_allocated,
                "torch_peak_reserved_bytes": torch_reserved,
                "sampled_own_gpu_bytes": gpu_own,
                "sampled_device_used_bytes": gpu_device,
                "effective_own_gpu_bytes": own_gpu,
                "output_apparent_bytes_delta": disk_delta,
            }
            self.samples.append(sample)
            thresholds = (
                (elapsed, self.wall_limit_seconds, "wall_time_90_percent"),
                (tree_rss, self.ram_limit_bytes, "process_tree_ram_90_percent"),
                (disk_delta, self.disk_limit_bytes, "new_disk_90_percent"),
            )
            for observed, limit, reason in thresholds:
                if observed >= self.stop_fraction * limit and self.stop_reason is None:
                    self.stop_reason = reason
            if own_gpu is not None and own_gpu >= self.stop_fraction * self.gpu_limit_bytes:
                if self.stop_reason is None:
                    self.stop_reason = "own_gpu_90_percent"
        except Exception as error:
            message = f"monitor:{type(error).__name__}:{error}"
            if message not in self.query_errors:
                self.query_errors.append(message)

    def _loop(self) -> None:
        while not self._done.wait(self.period_seconds):
            self._sample()

    def check(self) -> None:
        if self.stop_reason is not None:
            raise BudgetStop(self.stop_reason)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            self._sample()

        def maximum(key: str) -> int | float | None:
            values = [sample[key] for sample in self.samples if sample.get(key) is not None]
            return max(values) if values else None

        return {
            "monitor_period_seconds": self.period_seconds,
            "sample_count": len(self.samples),
            "wall_seconds": maximum("monotonic_elapsed_seconds"),
            "peak_sampled_process_tree_rss_bytes": maximum("process_tree_rss_bytes"),
            "peak_sampled_single_process_rss_bytes": maximum("single_process_max_rss_bytes"),
            "main_process_getrusage_high_water_kib": maximum("getrusage_main_ru_maxrss_kib"),
            "peak_torch_allocated_bytes": maximum("torch_peak_allocated_bytes"),
            "peak_torch_reserved_bytes": maximum("torch_peak_reserved_bytes"),
            "peak_sampled_own_gpu_bytes": maximum("sampled_own_gpu_bytes"),
            "peak_effective_own_gpu_bytes": maximum("effective_own_gpu_bytes"),
            "peak_sampled_total_device_used_bytes": maximum("sampled_device_used_bytes"),
            "peak_output_apparent_bytes_delta": maximum("output_apparent_bytes_delta"),
            "stop_reason": self.stop_reason,
            "gpu_query_errors": self.query_errors,
            "scope_note": (
                "process-tree RSS and GPU process use are one-second samples; ru_maxrss is only "
                "the main-process high-water mark; torch counters cover this CUDA process; short-lived "
                "children may escape sampling and total-device use includes other processes"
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
            "dimensions_level0": [int(v) for v in slide.dimensions],
            "level_count": int(slide.level_count),
            "level_dimensions": [[int(x), int(y)] for x, y in slide.level_dimensions],
            "level_downsamples": [float(v) for v in slide.level_downsamples],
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
            "grid_physical_bounds_um": [0.0, 0.0, columns * 112.0, rows * 112.0],
        }


def _read_box_rgb(slide: Any, box: ReadBox) -> np.ndarray:
    from PIL import Image

    if not box.in_bounds:
        raise ValueError("read box is out of bounds")
    image = slide.read_region((box.x0, box.y0), 0, (box.width, box.height)).convert("RGB")
    image = image.resize((TARGET_PX, TARGET_PX), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.uint8)
    if array.shape != (TARGET_PX, TARGET_PX, 3):
        raise ValueError(f"invalid resized RGB shape {array.shape}")
    return array


def _metric_columns(prefix: str, metrics: QcMetrics | None) -> dict[str, float | None]:
    names = (
        "tissue_fraction",
        "focus_laplacian_variance",
        "brightness_dynamic_range_p95_p05",
        "dark_fraction",
        "extreme_chroma_fraction",
    )
    return {
        f"{prefix}_{name}": None if metrics is None else float(getattr(metrics, name))
        for name in names
    }


def acquire_wsi(
    *,
    patient_id: str,
    wsi_id: str,
    slide_path: Path,
    output_dir: Path,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    """Measure every original-grid position and write aligned raw/effective support."""
    import openslide

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    header = slide_header(slide_path)
    dimensions = tuple(header["dimensions_level0"])
    mpp_x, mpp_y = float(header["mpp_x"]), float(header["mpp_y"])
    rows, columns = int(header["grid_rows"]), int(header["grid_columns"])
    packed_columns = columns * (TARGET_PX // 8)
    raster_rows = rows * TARGET_PX
    raw_path = output_dir / "raw_support_global_0p5um.packbits.npy"
    effective_path = output_dir / "effective_support_global_0p5um.packbits.npy"
    raw = np.lib.format.open_memmap(
        raw_path, mode="w+", dtype=np.uint8, shape=(raster_rows, packed_columns)
    )
    effective = np.lib.format.open_memmap(
        effective_path, mode="w+", dtype=np.uint8, shape=(raster_rows, packed_columns)
    )
    raw[:] = 0
    effective[:] = 0
    records: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    opened_at = time.monotonic()
    with openslide.OpenSlide(str(slide_path)) as slide:
        if tuple(slide.dimensions) != dimensions:
            raise RuntimeError("header changed between registration and acquisition")
        for row in range(rows):
            for column in range(columns):
                monitor.check()
                center_x_um = (column + 0.5) * 112.0
                center_y_um = (row + 0.5) * 112.0
                core_box = physical_read_box(
                    center_x_um=center_x_um,
                    center_y_um=center_y_um,
                    edge_um=112.0,
                    mpp_x=mpp_x,
                    mpp_y=mpp_y,
                    dimensions=dimensions,
                )
                context_box = physical_read_box(
                    center_x_um=center_x_um,
                    center_y_um=center_y_um,
                    edge_um=224.0,
                    mpp_x=mpp_x,
                    mpp_y=mpp_y,
                    dimensions=dimensions,
                )
                reasons: list[str] = []
                core_metrics: QcMetrics | None = None
                context_metrics: QcMetrics | None = None
                support = np.zeros((TARGET_PX, TARGET_PX), dtype=bool)
                if not core_box.in_bounds:
                    reasons.append("core_out_of_bounds")
                else:
                    try:
                        core_rgb = _read_box_rgb(slide, core_box)
                        core_metrics, support = measure_image_qc(core_rgb)
                    except Exception as error:
                        reasons.append("core_read_error")
                        core_error = f"{type(error).__name__}:{error}"
                    else:
                        core_error = None
                if not context_box.in_bounds:
                    reasons.append("context_out_of_bounds")
                    context_error = None
                else:
                    try:
                        context_rgb = _read_box_rgb(slide, context_box)
                        context_metrics, _ = measure_image_qc(context_rgb)
                    except Exception as error:
                        reasons.append("context_read_error")
                        context_error = f"{type(error).__name__}:{error}"
                    else:
                        context_error = None
                if core_metrics is not None and context_metrics is not None:
                    reasons.extend(qc_reasons(core_metrics, context_metrics))
                passed = not reasons
                packed = pack_support(support)
                y0 = row * TARGET_PX
                y1 = y0 + TARGET_PX
                x0 = column * (TARGET_PX // 8)
                x1 = x0 + (TARGET_PX // 8)
                raw[y0:y1, x0:x1] = packed
                if passed:
                    effective[y0:y1, x0:x1] = packed
                for reason in reasons:
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                actual_area = float(int(support.sum()) * 0.25)
                record: dict[str, Any] = {
                    "route_namespace": "contextmotifsurv_v1_6_local50_global_states",
                    "patient_id": patient_id,
                    "wsi_id": wsi_id,
                    "grid_version": "v16_global_origin_0um_half_open_core112_target0p5_v1",
                    "global_grid_row": row,
                    "global_grid_column": column,
                    "patch_id": patch_identifier(wsi_id, row, column),
                    "center_x_um": center_x_um,
                    "center_y_um": center_y_um,
                    "center_x_level0_px": core_box.center_x_level0_px,
                    "center_y_level0_px": core_box.center_y_level0_px,
                    "core_read_x0_level0_px": core_box.x0,
                    "core_read_y0_level0_px": core_box.y0,
                    "core_read_width_level0_px": core_box.width,
                    "core_read_height_level0_px": core_box.height,
                    "context_read_x0_level0_px": context_box.x0,
                    "context_read_y0_level0_px": context_box.y0,
                    "context_read_width_level0_px": context_box.width,
                    "context_read_height_level0_px": context_box.height,
                    "core_realized_center_error_x_um": core_box.realized_center_x_um - center_x_um,
                    "core_realized_center_error_y_um": core_box.realized_center_y_um - center_y_um,
                    "context_realized_center_error_x_um": context_box.realized_center_x_um - center_x_um,
                    "context_realized_center_error_y_um": context_box.realized_center_y_um - center_y_um,
                    "native_mpp_x": mpp_x,
                    "native_mpp_y": mpp_y,
                    "qc_pass": bool(passed),
                    "qc_exclusion_reasons": "|".join(reasons),
                    "boundary_type": "missing_image" if any("out_of_bounds" in v for v in reasons) else "none",
                    "core_read_error": core_error,
                    "context_read_error": context_error,
                    "raw_support_pixels_0p5um": int(support.sum()),
                    "actual_valid_tissue_area_um2": actual_area,
                    "effective_valid_tissue_area_um2": actual_area if passed else 0.0,
                }
                record.update(_metric_columns("core", core_metrics))
                record.update(_metric_columns("context", context_metrics))
                records.append(record)
    raw.flush()
    effective.flush()
    del raw, effective
    frame = pd.DataFrame.from_records(records).sort_values(
        ["global_grid_row", "global_grid_column"], kind="stable"
    )
    if len(frame) != rows * columns or frame["patch_id"].duplicated().any():
        raise AssertionError("full nominal grid is incomplete or duplicated")
    valid = frame["qc_pass"].astype(bool)
    manifest_path = output_dir / "full_grid_patch_manifest.parquet"
    write_parquet_new(manifest_path, frame)
    raster = {
        "schema_version": "contextmotifsurv.v16.support_raster.1.0.0",
        "wsi_id": wsi_id,
        "origin_um": [0.0, 0.0],
        "pixel_size_um": [0.5, 0.5],
        "half_open_bounds_um": [0.0, 0.0, columns * 112.0, rows * 112.0],
        "unpacked_shape": [raster_rows, columns * TARGET_PX],
        "packed_shape": [raster_rows, packed_columns],
        "bitorder": "little",
        "raw_support_sha256": sha256_file(raw_path),
        "effective_support_sha256": sha256_file(effective_path),
        "raw_support_false_meanings": ["background", "optically_unsupported"],
        "effective_additional_false_meanings": ["qc_hole", "missing_image"],
        "slide_remainder_outside_grid": "retained_in_bounds_metadata_not_a_nominal_patch",
    }
    write_json_new(output_dir / "support_raster.json", raster)
    summary = {
        "schema_version": "contextmotifsurv.v16.acquisition_summary.1.0.0",
        "status": "measured_complete",
        "patient_id": patient_id,
        "wsi_id": wsi_id,
        "header": header,
        "nominal_positions": int(len(frame)),
        "valid_positions": int(valid.sum()),
        "excluded_positions": int((~valid).sum()),
        "qualification_minimum_5000": bool(int(valid.sum()) >= 5000),
        "actual_valid_area_um2": math.fsum(
            float(value) for value in frame.loc[valid, "effective_valid_tissue_area_um2"]
        ),
        "reason_counts_nonexclusive": dict(sorted(reason_counts.items())),
        "manifest_sha256": sha256_file(manifest_path),
        "raw_support_sha256": raster["raw_support_sha256"],
        "effective_support_sha256": raster["effective_support_sha256"],
        "pixel_read_wall_seconds": time.monotonic() - opened_at,
        "biological_material_policy": (
            "no semantic or appearance category is excluded; fixed optical tissue and technical "
            "QC rules apply equally, with no post-count threshold adjustment"
        ),
    }
    write_json_new(output_dir / "acquisition_summary.json", summary)
    return summary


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
        embed_dim=1536,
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


def configure_torch(device_name: str) -> Any:
    import torch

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
    torch.cuda.reset_peak_memory_stats(device)
    return device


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
    if matrix.shape != (len(rgb_images), DIMENSION_PER_SCALE) or not np.isfinite(matrix).all():
        raise RuntimeError(f"invalid encoder result {matrix.shape}")
    return matrix


def _boxes_from_manifest_row(row: Any, scale_um: int) -> ReadBox:
    prefix = "core" if scale_um == 112 else "context"
    width = int(getattr(row, f"{prefix}_read_width_level0_px"))
    height = int(getattr(row, f"{prefix}_read_height_level0_px"))
    x0 = int(getattr(row, f"{prefix}_read_x0_level0_px"))
    y0 = int(getattr(row, f"{prefix}_read_y0_level0_px"))
    return ReadBox(
        x0=x0,
        y0=y0,
        width=width,
        height=height,
        center_x_level0_px=float(row.center_x_level0_px),
        center_y_level0_px=float(row.center_y_level0_px),
        realized_center_x_um=float(row.center_x_um),
        realized_center_y_um=float(row.center_y_um),
        in_bounds=True,
    )


def _infer_manifest_rows(
    *, model: Any, device: Any, slide: Any, frame: pd.DataFrame, scale_um: int, batch_size: int,
    monitor: ResourceMonitor,
) -> np.ndarray:
    result = np.empty((len(frame), DIMENSION_PER_SCALE), dtype=np.float32)
    for start in range(0, len(frame), batch_size):
        monitor.check()
        stop = min(len(frame), start + batch_size)
        rows = list(frame.iloc[start:stop].itertuples(index=False))
        images = [_read_box_rgb(slide, _boxes_from_manifest_row(row, scale_um)) for row in rows]
        result[start:stop] = infer_rgb_batch(model, images, device)
    return result


def encode_wsi(
    *,
    wsi_id: str,
    slide_path: Path,
    acquisition_dir: Path,
    replay_manifest_path: Path,
    checkpoint: Path,
    output_dir: Path,
    batch_size: int,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    import openslide
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    acquisition = json.loads((Path(acquisition_dir) / "acquisition_summary.json").read_text())
    if acquisition["status"] != "measured_complete" or not acquisition["qualification_minimum_5000"]:
        raise RuntimeError("WSI does not meet the measured >=5000 gate")
    full = pd.read_parquet(Path(acquisition_dir) / "full_grid_patch_manifest.parquet")
    valid = full.loc[full["qc_pass"].astype(bool)].sort_values(
        ["global_grid_row", "global_grid_column"], kind="stable"
    ).reset_index(drop=True)
    valid["feature_row"] = np.arange(len(valid), dtype=np.int64)
    replay = pd.read_csv(replay_manifest_path, sep="\t")
    if len(replay) % batch_size or len(replay) > 256:
        raise RuntimeError("replay manifest is not bounded complete batches")
    if not replay["patch_id"].tolist() == valid.iloc[: len(replay)]["patch_id"].tolist():
        raise RuntimeError("replay manifest is not the canonical production prefix")
    if sha256_file(checkpoint) != "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e":
        raise RuntimeError("checkpoint hash mismatch")
    device = configure_torch("cuda:0")
    load_started = time.monotonic()
    model = build_uni2(checkpoint, device)
    model_load_seconds = time.monotonic() - load_started
    torch.cuda.synchronize(device)
    scale_seconds: dict[str, float] = {}
    feature_paths = {112: output_dir / "z112.float32.npy", 224: output_dir / "z224.float32.npy"}
    replay_checks: dict[str, Any] = {}
    with openslide.OpenSlide(str(slide_path)) as slide:
        for scale in (112, 224):
            started = time.monotonic()
            matrix = _infer_manifest_rows(
                model=model,
                device=device,
                slide=slide,
                frame=valid,
                scale_um=scale,
                batch_size=batch_size,
                monitor=monitor,
            )
            torch.cuda.synchronize(device)
            scale_seconds[str(scale)] = time.monotonic() - started
            if feature_paths[scale].exists():
                raise FileExistsError(feature_paths[scale])
            np.save(feature_paths[scale], matrix, allow_pickle=False)
            del matrix
        for scale in (112, 224):
            started = time.monotonic()
            repeated = _infer_manifest_rows(
                model=model,
                device=device,
                slide=slide,
                frame=valid.iloc[: len(replay)],
                scale_um=scale,
                batch_size=batch_size,
                monitor=monitor,
            )
            torch.cuda.synchronize(device)
            original = np.load(feature_paths[scale], mmap_mode="r", allow_pickle=False)[: len(replay)]
            exact = bool(np.array_equal(original, repeated))
            close = bool(np.allclose(original, repeated, rtol=1e-12, atol=1e-12))
            replay_checks[str(scale)] = {
                "positions": len(replay),
                "full_batches": len(replay) // batch_size,
                "batch_size": batch_size,
                "patch_ids_exact": True,
                "shape_exact": list(repeated.shape) == [len(replay), DIMENSION_PER_SCALE],
                "bitwise_equal": exact,
                "rtol_atol_1e_12": close,
                "wall_seconds": time.monotonic() - started,
                "original_prefix_sha256": sha256_bytes(np.ascontiguousarray(original).tobytes()),
                "reextract_sha256": sha256_bytes(np.ascontiguousarray(repeated).tobytes()),
            }
            if not close:
                raise RuntimeError(f"encoder replay failed for scale {scale}")
    mapping_columns = [
        "route_namespace", "patient_id", "wsi_id", "grid_version", "global_grid_row",
        "global_grid_column", "patch_id", "center_x_um", "center_y_um",
        "center_x_level0_px", "center_y_level0_px", "core_read_x0_level0_px",
        "core_read_y0_level0_px", "core_read_width_level0_px", "core_read_height_level0_px",
        "context_read_x0_level0_px", "context_read_y0_level0_px",
        "context_read_width_level0_px", "context_read_height_level0_px",
        "native_mpp_x", "native_mpp_y", "raw_support_pixels_0p5um",
        "effective_valid_tissue_area_um2", "feature_row",
    ]
    mapping_path = output_dir / "feature_mapping.parquet"
    write_parquet_new(mapping_path, valid[mapping_columns])
    z112 = np.load(feature_paths[112], mmap_mode="r", allow_pickle=False)
    z224 = np.load(feature_paths[224], mmap_mode="r", allow_pickle=False)
    normalized = normalize_scales(z112, z224)
    distinct = exact_distinct_rows(normalized)
    norms = np.linalg.norm(normalized, axis=1)
    summary = {
        "schema_version": "contextmotifsurv.v16.encoder_summary.1.0.0",
        "status": "complete_replay_passed" if distinct >= 50 else "complete_distinct_gate_failed",
        "wsi_id": wsi_id,
        "positions": int(len(valid)),
        "shape_each_scale": [int(len(valid)), DIMENSION_PER_SCALE],
        "storage_dtype": "float32",
        "inference_dtype": "float32",
        "normalized_dtype": "float64",
        "normalized_exact_distinct_rows": distinct,
        "minimum_50_distinct_gate": bool(distinct >= 50),
        "normalized_row_norm_min": float(norms.min()),
        "normalized_row_norm_max": float(norms.max()),
        "tf32": False,
        "autocast": False,
        "deterministic_algorithms": True,
        "batch_size": batch_size,
        "model_load_seconds": model_load_seconds,
        "main_scale_wall_seconds": scale_seconds,
        "replay": replay_checks,
        "hashes": {
            "z112": sha256_file(feature_paths[112]),
            "z224": sha256_file(feature_paths[224]),
            "feature_mapping": sha256_file(mapping_path),
            "replay_manifest": sha256_file(replay_manifest_path),
            "checkpoint": sha256_file(checkpoint),
        },
    }
    del normalized, z112, z224, model
    torch.cuda.empty_cache()
    write_json_new(output_dir / "encoder_summary.json", summary)
    return summary


def make_fit_sample_manifest(
    *, feature_mapping_path: Path, output_path: Path, cap: int = 20_000
) -> dict[str, Any]:
    frame = pd.read_parquet(feature_mapping_path).sort_values("feature_row", kind="stable")
    if not frame["feature_row"].tolist() == list(range(len(frame))):
        raise ValueError("feature rows are not canonical and contiguous")
    indices = canonical_sample_indices(len(frame), cap=cap, seed=11)
    selected = frame.iloc[indices][
        ["patient_id", "wsi_id", "grid_version", "global_grid_row", "global_grid_column", "patch_id", "feature_row"]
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


def fit_local_k50(
    *,
    wsi_id: str,
    feature_dir: Path,
    sample_manifest_path: Path,
    output_dir: Path,
    monitor: ResourceMonitor,
    main_output_dir: Path | None = None,
) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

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
    z112 = np.load(feature_dir / "z112.float32.npy", mmap_mode="r", allow_pickle=False)
    z224 = np.load(feature_dir / "z224.float32.npy", mmap_mode="r", allow_pickle=False)
    matrix = normalize_scales(z112, z224)
    if exact_distinct_rows(matrix) < 50:
        raise RuntimeError("fewer than 50 exact distinct normalized feature rows")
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
    total_area = math.fsum(float(v) for v in areas)
    cluster_area = math.fsum(float(row["effective_area_um2"]) for row in cluster_rows)
    if not math.isclose(total_area, cluster_area, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("effective area is not conserved")
    outputs = {
        "centers": output_dir / "local_centers.float64.npy",
        "labels": output_dir / "all_valid_labels.int32.npy",
        "distances": output_dir / "all_valid_distances.float64.npy",
        "descriptors": output_dir / "local_descriptors_6144.float64.npy",
    }
    for name, value in (
        ("centers", centers), ("labels", labels), ("distances", distances), ("descriptors", descriptors)
    ):
        np.save(outputs[name], value, allow_pickle=False)
    local_mapping = mapping[
        ["patient_id", "wsi_id", "grid_version", "global_grid_row", "global_grid_column", "patch_id", "feature_row", "effective_valid_tissue_area_um2"]
    ].copy()
    local_mapping["local_dictionary_version"] = "v16_1_K50_seed11"
    local_mapping["local_id"] = labels
    local_mapping["distance_to_local_center"] = distances
    mapping_path = output_dir / "all_valid_patch_local_mapping.parquet"
    write_parquet_new(mapping_path, local_mapping)
    cluster_path = output_dir / "local_cluster_summary.tsv"
    pd.DataFrame(cluster_rows).to_csv(cluster_path, sep="\t", index=False, lineterminator="\n")
    permutation = permutation_equivalence(matrix, labels, centers, descriptors, distances)
    write_json_new(output_dir / "local_label_permutation_check.json", permutation)
    export_reload = {
        "centers_exact": bool(np.array_equal(np.load(outputs["centers"], allow_pickle=False), centers)),
        "labels_exact": bool(np.array_equal(np.load(outputs["labels"], allow_pickle=False), labels)),
        "distances_exact": bool(np.array_equal(np.load(outputs["distances"], allow_pickle=False), distances)),
        "descriptors_exact": bool(np.array_equal(np.load(outputs["descriptors"], allow_pickle=False), descriptors)),
        "mapping_rows_exact": len(pd.read_parquet(mapping_path)) == len(mapping),
    }
    replay: dict[str, Any] | None = None
    if main_output_dir is not None:
        main_output_dir = Path(main_output_dir)
        replay_checks = {
            "sample_manifest_sha256_same": True,
            "labels_exact": bool(np.array_equal(np.load(main_output_dir / "all_valid_labels.int32.npy", allow_pickle=False), labels)),
            "centers_rtol_atol_1e_12": bool(np.allclose(np.load(main_output_dir / "local_centers.float64.npy", allow_pickle=False), centers, rtol=1e-12, atol=1e-12)),
            "distances_rtol_atol_1e_12": bool(np.allclose(np.load(main_output_dir / "all_valid_distances.float64.npy", allow_pickle=False), distances, rtol=1e-12, atol=1e-12)),
            "descriptors_rtol_atol_1e_12": bool(np.allclose(np.load(main_output_dir / "local_descriptors_6144.float64.npy", allow_pickle=False), descriptors, rtol=1e-12, atol=1e-12)),
            "mapping_patch_ids_exact": pd.read_parquet(main_output_dir / "all_valid_patch_local_mapping.parquet")["patch_id"].tolist() == local_mapping["patch_id"].tolist(),
        }
        replay = {
            "status": "passed" if all(replay_checks.values()) else "failed",
            "checks": replay_checks,
            "bitwise_hash_differences": {
                key: sha256_file(outputs[key]) != sha256_file(main_output_dir / outputs[key].name)
                for key in ("centers", "labels", "distances", "descriptors")
            },
        }
        if replay["status"] != "passed":
            raise RuntimeError("same-input seed11 replay failed")
    summary = {
        "schema_version": "contextmotifsurv.v16.local_fit_summary.1.0.0",
        "status": "passed",
        "run_kind": "replay" if main_output_dir is not None else "main",
        "wsi_id": wsi_id,
        "population_rows": int(len(matrix)),
        "fit_sample_rows": int(len(fit_matrix)),
        "fit_parameters": {
            "K": 50, "init": "k-means++", "n_init": 20, "algorithm": "lloyd",
            "max_iter": 300, "tol": 1e-4, "seed": 11,
        },
        "n_iter_best_initialization": int(model.n_iter_),
        "inertia": float(model.inertia_),
        "nonempty_clusters": int(np.count_nonzero(counts)),
        "minimum_cluster_members": int(counts.min()),
        "maximum_cluster_members": int(counts.max()),
        "assigned_positions": int(len(labels)),
        "all_valid_positions_assigned_exact": int(len(labels)) == int(len(mapping)),
        "total_effective_area_um2": total_area,
        "cluster_effective_area_sum_um2": cluster_area,
        "area_conserved_rtol_atol_1e_12": True,
        "descriptor_shape": list(descriptors.shape),
        "finite_centers_distances_descriptors": bool(
            np.isfinite(centers).all() and np.isfinite(distances).all() and np.isfinite(descriptors).all()
        ),
        "fit_wall_seconds": fit_seconds,
        "assignment_descriptor_wall_seconds": assignment_seconds,
        "export_reload": export_reload,
        "label_permutation": permutation,
        "replay": replay,
        "hashes": {
            "sample_manifest": sha256_file(sample_manifest_path),
            "feature_mapping": sha256_file(feature_dir / "feature_mapping.parquet"),
            **{name: sha256_file(path) for name, path in outputs.items()},
            "all_valid_mapping": sha256_file(mapping_path),
            "cluster_summary": sha256_file(cluster_path),
        },
    }
    write_json_new(output_dir / "local_fit_summary.json", summary)
    return summary
