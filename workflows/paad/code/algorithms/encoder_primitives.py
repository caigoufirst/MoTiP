from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
DIMENSION=1536
DESCRIPTOR_DIMENSION=3072
TARGET_PX=224
CORE_UM=112.0
TARGET_MPP=0.5
QC_METRIC_NAMES=("tissue_fraction","focus_laplacian_variance","brightness_dynamic_range_p95_p05","dark_fraction","extreme_chroma_fraction")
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


@dataclass(frozen=True)
class QcMetrics:
    tissue_fraction: float
    focus_laplacian_variance: float
    brightness_dynamic_range_p95_p05: float
    dark_fraction: float
    extreme_chroma_fraction: float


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
