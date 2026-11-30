"""Numerical diagnostics over immutable V16-2 arrays and label assignments."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import adjusted_rand_score

from . import G_VALUES, MEDOID_SEEDS, SEEDS, UPSTREAM_RUN_ID
from .common import sha256_file, strict_close, weighted_decomposition, write_json_new, write_tsv_new


KEY_COLUMNS = ["patient_id", "wsi_id", "local_dictionary_version", "local_id"]
SUPPORT_FAILURES = (
    "local_clusters_lt_10",
    "patients_lt_4",
    "max_patient_contribution_gt_0p35",
)


def _failure_combination(flags: tuple[bool, bool, bool]) -> str:
    """Map three failure booleans to the registered exclusive label."""
    return (
        "none"
        if not any(flags)
        else "|".join(name for name, flag in zip(SUPPORT_FAILURES, flags) if flag)
    )


@dataclass
class FrozenData:
    root: Path
    upstream: Path
    manifest_root: Path
    inputs: pd.DataFrame
    assets: pd.DataFrame
    roles: pd.DataFrame
    reference: pd.DataFrame
    descriptors: np.ndarray
    training_mask: np.ndarray
    train: pd.DataFrame
    x_train: np.ndarray
    weights: np.ndarray
    patients: np.ndarray
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    basis: np.ndarray
    singular_values: np.ndarray
    saved_scores: np.ndarray
    model_sha: dict[tuple[int, int], str]
    labels: dict[tuple[int, int], np.ndarray]
    reference_labels: dict[tuple[int, int], np.ndarray]
    reference_weights: np.ndarray


def _load_all_descriptors(inputs: pd.DataFrame, assets: pd.DataFrame) -> np.ndarray:
    asset_by_wsi = assets.set_index("wsi_id")
    matrices: dict[str, np.ndarray] = {}
    rows: list[np.ndarray] = []
    for item in inputs.itertuples(index=False):
        wsi = str(item.wsi_id)
        if wsi not in matrices:
            matrix = np.load(asset_by_wsi.loc[wsi, "descriptor_path"], allow_pickle=False)
            if matrix.shape != (50, 3072) or matrix.dtype != np.float64 or not np.isfinite(matrix).all():
                raise RuntimeError(f"invalid frozen descriptor matrix: {wsi}")
            matrices[wsi] = matrix
        rows.append(matrices[wsi][int(item.local_id)])
    return np.asarray(rows, dtype=np.float64)


def _reference_equal_patient_weights(reference: pd.DataFrame) -> np.ndarray:
    result = np.zeros(len(reference), dtype=np.float64)
    patients = sorted(reference.patient_id.astype(str).unique())
    if len(patients) != 6:
        raise RuntimeError(f"expected six reference patients, observed {len(patients)}")
    for patient in patients:
        selected = reference.patient_id.astype(str).eq(patient).to_numpy()
        areas = reference.loc[selected, "effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
        result[selected] = areas / math.fsum(areas) / len(patients)
    if not strict_close(math.fsum(result), 1.0):
        raise RuntimeError("reference patient-balanced weights do not sum to one")
    return result


def _map_reference_labels(reference: pd.DataFrame, local_map: pd.DataFrame) -> np.ndarray:
    if local_map.local_key.duplicated().any():
        raise RuntimeError("duplicate local keys in frozen global mapping")
    lookup = local_map.set_index(KEY_COLUMNS).global_state_id
    index = pd.MultiIndex.from_frame(reference[KEY_COLUMNS])
    labels = lookup.reindex(index).to_numpy()
    if pd.isna(labels).any():
        raise RuntimeError("fixed reference positions lack frozen state assignments")
    return labels.astype(np.int32)


def load_frozen_data(root: Path) -> FrozenData:
    upstream = root / "results" / UPSTREAM_RUN_ID
    manifest_root = root / "manifests" / UPSTREAM_RUN_ID
    inputs = pd.read_parquet(upstream / "global/shared/all_local_cluster_inputs.parquet")
    assets = pd.read_parquet(manifest_root / "local_asset_manifest.parquet")
    roles = pd.read_csv(manifest_root / "fixed_20_training_6_reference_wsi.tsv", sep="\t")
    reference = pd.read_csv(manifest_root / "fixed_reference_positions.tsv", sep="\t")
    if len(inputs) != 1300 or inputs.local_key.nunique() != 1300:
        raise RuntimeError("frozen global inputs are not the registered 1300 unique local keys")
    if len(assets) != 26 or len(roles) != 26:
        raise RuntimeError("frozen asset/role manifest is not the registered 26 WSI")
    if len(reference) != 52896:
        raise RuntimeError("fixed reference position count changed")
    descriptors = _load_all_descriptors(inputs, assets)
    training_mask = inputs.role.eq("training").to_numpy()
    train = inputs.loc[training_mask].reset_index(drop=True)
    x_train = descriptors[training_mask]
    weights = train.fit_weight.to_numpy(dtype=np.float64)
    patients = train.patient_id.astype(str).to_numpy()
    if len(train) != 1000 or len(set(patients)) != 20:
        raise RuntimeError("training input is not 20 patients x 50 local clusters")
    if np.any(weights <= 0) or not strict_close(math.fsum(weights), 1.0):
        raise RuntimeError("frozen fit weights are invalid")
    for patient in sorted(set(patients)):
        if not strict_close(math.fsum(weights[patients == patient]), 0.05):
            raise RuntimeError(f"patient weight is not 1/20: {patient}")
    scaler_mean = np.load(upstream / "global/shared/scaler_mean.float64.npy", allow_pickle=False)
    scaler_std = np.load(upstream / "global/shared/scaler_std.float64.npy", allow_pickle=False)
    basis = np.load(upstream / "global/shared/pca_basis_32x3072.float64.npy", allow_pickle=False)
    singular_values = np.load(upstream / "global/shared/singular_values.float64.npy", allow_pickle=False)
    saved_scores = np.load(upstream / "global/shared/training_scores_1000x32.float64.npy", allow_pickle=False)
    if scaler_mean.shape != (3072,) or scaler_std.shape != (3072,) or basis.shape != (32, 3072):
        raise RuntimeError("frozen scaler/PCA shapes changed")
    if saved_scores.shape != (1000, 32) or not np.isfinite(saved_scores).all():
        raise RuntimeError("frozen PCA score shape or finiteness changed")
    model_sha: dict[tuple[int, int], str] = {}
    labels: dict[tuple[int, int], np.ndarray] = {}
    reference_labels: dict[tuple[int, int], np.ndarray] = {}
    for G, seed in itertools.product(G_VALUES, SEEDS):
        directory = upstream / f"global/G{G:03d}/seed{seed:03d}"
        center_path = directory / "global_centers_PCA32.float64.npy"
        model_sha[(G, seed)] = sha256_file(center_path)
        y = np.load(directory / "training_labels.int32.npy", allow_pickle=False)
        if y.shape != (1000,) or set(np.unique(y)) != set(range(G)):
            raise RuntimeError(f"invalid complete state labels for G={G}, seed={seed}")
        labels[(G, seed)] = y.astype(np.int32, copy=False)
        local_map = pd.read_parquet(directory / "local_to_global.parquet")
        reference_labels[(G, seed)] = _map_reference_labels(reference, local_map)
    reference_weights = _reference_equal_patient_weights(reference)
    return FrozenData(
        root=root,
        upstream=upstream,
        manifest_root=manifest_root,
        inputs=inputs,
        assets=assets,
        roles=roles,
        reference=reference,
        descriptors=descriptors,
        training_mask=training_mask,
        train=train,
        x_train=x_train,
        weights=weights,
        patients=patients,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        basis=basis,
        singular_values=singular_values,
        saved_scores=saved_scores,
        model_sha=model_sha,
        labels=labels,
        reference_labels=reference_labels,
        reference_weights=reference_weights,
    )


def _state_support_rows(data: FrozenData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    state_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    combination_rows: list[dict[str, Any]] = []
    patient_order = sorted(set(data.patients))
    for G, seed in itertools.product(G_VALUES, SEEDS):
        labels = data.labels[(G, seed)]
        model_sha = data.model_sha[(G, seed)]
        per_run: list[dict[str, Any]] = []
        for state in range(G):
            selected = labels == state
            state_weight = math.fsum(data.weights[selected])
            local_count = int(selected.sum())
            present_patients = sorted(set(data.patients[selected]))
            by_patient: dict[str, tuple[int, float, float]] = {}
            for patient in patient_order:
                patient_selected = selected & (data.patients == patient)
                count = int(patient_selected.sum())
                weight = math.fsum(data.weights[patient_selected])
                share = weight / state_weight if state_weight > 0 else math.nan
                by_patient[patient] = (count, weight, share)
            max_patient = min(
                (patient for patient in patient_order if by_patient[patient][2] == max(value[2] for value in by_patient.values())),
                default="",
            )
            max_share = max(value[2] for value in by_patient.values())
            failures = []
            if local_count < 10:
                failures.append("local_clusters_lt_10")
            if len(present_patients) < 4:
                failures.append("patients_lt_4")
            if max_share > 0.35:
                failures.append("max_patient_contribution_gt_0p35")
            combination = "|".join(failures) if failures else "none"
            row = {
                "G": G,
                "seed": seed,
                "is_medoid": seed == MEDOID_SEEDS[G],
                "global_model_asset_sha256": model_sha,
                "global_state_id": state,
                "global_state_key": f"{model_sha}:{state}",
                "distinct_local_clusters": local_count,
                "distinct_patients": len(present_patients),
                "patient_balanced_training_area_weight": state_weight,
                "max_contributing_patient": max_patient,
                "max_single_patient_contribution": max_share,
                "fails_local_cluster_count": local_count < 10,
                "fails_patient_count": len(present_patients) < 4,
                "fails_patient_dominance": max_share > 0.35,
                "failure_combination": combination,
                "supported": not failures,
            }
            state_rows.append(row)
            per_run.append(row)
            for patient in patient_order:
                count, weight, share = by_patient[patient]
                contribution_rows.append(
                    {
                        "G": G,
                        "seed": seed,
                        "is_medoid": seed == MEDOID_SEEDS[G],
                        "global_model_asset_sha256": model_sha,
                        "global_state_id": state,
                        "global_state_key": f"{model_sha}:{state}",
                        "patient_id": patient,
                        "local_cluster_count": count,
                        "patient_balanced_training_area_weight": weight,
                        "within_state_patient_contribution": share,
                    }
                )
        frame = pd.DataFrame(per_run)
        supported = frame.supported.to_numpy(dtype=bool)
        supported_states = set(frame.loc[supported, "global_state_id"].astype(int))
        supported_area = math.fsum(
            data.weights[np.isin(labels, np.fromiter(supported_states, dtype=np.int32))]
        ) if supported_states else 0.0
        single_patient_states = frame.distinct_patients.eq(1)
        run_rows.append(
            {
                "G": G,
                "seed": seed,
                "is_medoid": seed == MEDOID_SEEDS[G],
                "states": G,
                "supported_states": int(supported.sum()),
                "supported_state_fraction": float(supported.mean()),
                "supported_patient_balanced_training_area": supported_area,
                "support_gate_passed": bool(supported.mean() >= 0.8 and supported_area >= 0.9),
                "marginal_fail_local_cluster_count": int(frame.fails_local_cluster_count.sum()),
                "marginal_fail_patient_count": int(frame.fails_patient_count.sum()),
                "marginal_fail_patient_dominance": int(frame.fails_patient_dominance.sum()),
                "single_patient_states": int(single_patient_states.sum()),
                "single_patient_state_fraction": float(single_patient_states.mean()),
                "single_patient_states_training_area_weight": math.fsum(
                    frame.loc[single_patient_states, "patient_balanced_training_area_weight"]
                ),
            }
        )
        all_combinations = [
            _failure_combination(flags)
            for flags in itertools.product((False, True), repeat=3)
        ]
        counts = frame.failure_combination.value_counts().to_dict()
        for combination in all_combinations:
            combination_rows.append(
                {
                    "G": G,
                    "seed": seed,
                    "is_medoid": seed == MEDOID_SEEDS[G],
                    "failure_combination": combination,
                    "state_count": int(counts.get(combination, 0)),
                    "state_fraction": float(counts.get(combination, 0) / G),
                    "denominator_states": G,
                }
            )
    return (
        pd.DataFrame(state_rows),
        pd.DataFrame(contribution_rows),
        pd.DataFrame(run_rows),
        pd.DataFrame(combination_rows),
    )


def _reference_contribution_rows(data: FrozenData) -> tuple[pd.DataFrame, pd.DataFrame]:
    patients = sorted(data.reference.patient_id.astype(str).unique())
    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for G in G_VALUES:
        seed = MEDOID_SEEDS[G]
        labels = data.reference_labels[(G, seed)]
        model_sha = data.model_sha[(G, seed)]
        for state in range(G):
            selected = labels == state
            state_weight = math.fsum(data.reference_weights[selected])
            raw_area = math.fsum(
                data.reference.loc[selected, "effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
            )
            present = 0
            max_share = math.nan
            if state_weight > 0:
                patient_weights = [
                    math.fsum(data.reference_weights[selected & data.reference.patient_id.astype(str).eq(patient).to_numpy()])
                    for patient in patients
                ]
                present = sum(weight > 0 for weight in patient_weights)
                max_share = max(patient_weights) / state_weight
            summary.append(
                {
                    "G": G,
                    "medoid_seed": seed,
                    "global_model_asset_sha256": model_sha,
                    "global_state_id": state,
                    "global_state_key": f"{model_sha}:{state}",
                    "fixed_reference_positions": int(selected.sum()),
                    "distinct_reference_patients": present,
                    "raw_sampled_reference_area_um2": raw_area,
                    "patient_balanced_reference_area_weight": state_weight,
                    "max_reference_patient_contribution": max_share,
                }
            )
            for patient in patients:
                patient_selected = selected & data.reference.patient_id.astype(str).eq(patient).to_numpy()
                patient_weight = math.fsum(data.reference_weights[patient_selected])
                detail.append(
                    {
                        "G": G,
                        "medoid_seed": seed,
                        "global_model_asset_sha256": model_sha,
                        "global_state_id": state,
                        "global_state_key": f"{model_sha}:{state}",
                        "patient_id": patient,
                        "fixed_reference_positions": int(patient_selected.sum()),
                        "raw_sampled_reference_area_um2": math.fsum(
                            data.reference.loc[patient_selected, "effective_valid_tissue_area_um2"].to_numpy(dtype=np.float64)
                        ),
                        "patient_balanced_reference_area_weight": patient_weight,
                        "within_state_patient_contribution": patient_weight / state_weight if state_weight > 0 else math.nan,
                    }
                )
    return pd.DataFrame(detail), pd.DataFrame(summary)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size=size)
    except OSError:
        return ImageFont.load_default()


def _color(value: float, palette: str = "viridis") -> tuple[int, int, int]:
    if not math.isfinite(value):
        return (217, 217, 217)
    clipped = min(1.0, max(0.0, float(value)))
    stops = {
        "viridis": [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)],
        "magma": [(0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191)],
    }[palette]
    position = clipped * (len(stops) - 1)
    left = min(int(position), len(stops) - 2)
    fraction = position - left
    return tuple(
        int(round(stops[left][channel] * (1 - fraction) + stops[left + 1][channel] * fraction))
        for channel in range(3)
    )


def _draw_heatmap(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    matrix: np.ndarray,
    *,
    palette: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> None:
    left, top, right, bottom = box
    rows, columns = matrix.shape
    for row in range(rows):
        y0 = top + round(row * (bottom - top) / rows)
        y1 = top + round((row + 1) * (bottom - top) / rows)
        for column in range(columns):
            x0 = left + round(column * (right - left) / columns)
            x1 = left + round((column + 1) * (right - left) / columns)
            value = matrix[row, column]
            normalized = (value - vmin) / (vmax - vmin) if math.isfinite(value) and vmax != vmin else math.nan
            draw.rectangle((x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)), fill=_color(normalized, palette))
    draw.rectangle(box, outline=(20, 20, 20), width=2)


def _draw_colorbar(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    palette: str,
    minimum: float,
    maximum: float,
    label: str,
) -> None:
    left, top, right, bottom = box
    steps = max(1, bottom - top)
    for offset in range(steps):
        value = 1.0 - offset / max(1, steps - 1)
        draw.line((left, top + offset, right, top + offset), fill=_color(value, palette))
    draw.rectangle(box, outline=(20, 20, 20), width=1)
    draw.text((right + 8, top - 8), f"{maximum:g}", fill="black", font=_font(18))
    draw.text((right + 8, bottom - 18), f"{minimum:g}", fill="black", font=_font(18))
    draw.text((left - 5, bottom + 8), label, fill="black", font=_font(17))


def _draw_rotated_label(image: Image.Image, xy: tuple[int, int], value: str, size: int = 15) -> None:
    font = _font(size)
    bounds = font.getbbox(value)
    layer = Image.new("RGBA", (bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 8), (255, 255, 255, 0))
    ImageDraw.Draw(layer).text((4 - bounds[0], 4 - bounds[1]), value, fill=(0, 0, 0, 255), font=font)
    rotated = layer.rotate(90, expand=True)
    image.paste(rotated, xy, rotated)


def _save_figure(image: Image.Image, base: Path) -> tuple[Path, Path]:
    png = base.with_suffix(".png")
    pdf = base.with_suffix(".pdf")
    if png.exists() or pdf.exists():
        raise FileExistsError(base)
    image.convert("RGB").save(png, format="PNG", dpi=(200, 200), optimize=False)
    image.convert("RGB").save(pdf, format="PDF", resolution=200)
    return png, pdf


def _plot_patient_contributions(
    *, figure_dir: Path, training: pd.DataFrame, reference: pd.DataFrame
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for G in G_VALUES:
        seed = MEDOID_SEEDS[G]
        train = training.loc[training.G.eq(G) & training.seed.eq(seed)].copy()
        ref = reference.loc[reference.G.eq(G)].copy()
        train_patients = sorted(train.patient_id.unique())
        ref_patients = sorted(ref.patient_id.unique())
        train_matrix = train.pivot(index="global_state_id", columns="patient_id", values="within_state_patient_contribution").reindex(index=range(G), columns=train_patients).to_numpy(dtype=float)
        ref_matrix = ref.pivot(index="global_state_id", columns="patient_id", values="within_state_patient_contribution").reindex(index=range(G), columns=ref_patients).to_numpy(dtype=float)
        body_height = max(420, G * 10)
        canvas = Image.new("RGB", (2200, body_height + 310), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (70, 28),
            f"G={G}, frozen medoid seed={seed}; state IDs are model-scoped",
            fill="black",
            font=_font(30, bold=True),
        )
        train_box = (90, 125, 1450, 125 + body_height)
        ref_box = (1540, 125, 1990, 125 + body_height)
        _draw_heatmap(draw, train_box, train_matrix)
        _draw_heatmap(draw, ref_box, ref_matrix)
        draw.text((90, 82), "Training: within-state patient-balanced area share", fill="black", font=_font(22, bold=True))
        draw.text((1540, 82), "Old reference: within-state balanced sampled-area share", fill="black", font=_font(18, bold=True))
        for box, names in ((train_box, train_patients), (ref_box, ref_patients)):
            left, _, right, bottom = box
            for column, patient in enumerate(names):
                center = left + round((column + 0.5) * (right - left) / len(names))
                _draw_rotated_label(canvas, (center - 8, bottom + 12), str(patient).replace("TCGA-", ""), 14)
        tick_step = max(1, G // 20)
        for state in range(0, G, tick_step):
            y = train_box[1] + round((state + 0.5) * body_height / G)
            draw.text((42, y - 8), str(state), fill="black", font=_font(15))
            draw.line((82, y, 90, y), fill="black", width=1)
        draw.text((20, 92), "State", fill="black", font=_font(18))
        draw.text((820, body_height + 270), "Patient (one WSI per patient)", fill="black", font=_font(18))
        _draw_colorbar(
            draw,
            (2040, 125, 2070, 125 + min(body_height, 420)),
            palette="viridis",
            minimum=0,
            maximum=1,
            label="within-state share",
        )
        png, pdf = _save_figure(canvas, figure_dir / f"G{G:03d}_medoid_state_patient_contribution")
        manifest.append(
            {
                "figure_id": f"G{G:03d}_medoid_state_patient_contribution",
                "png": str(png),
                "pdf": str(pdf),
                "G": G,
                "seed": seed,
                "data_tables": "support_patient_contributions_all35.tsv|medoid_reference_patient_contributions.tsv",
                "denominator": "within_each_state_patient_balanced_area_separately_for_training_and_reference",
            }
        )
    return manifest


def _plot_support_failures(figure_dir: Path, run_summary: pd.DataFrame, combinations: pd.DataFrame) -> dict[str, Any]:
    medoid = run_summary.loc[run_summary.is_medoid].sort_values("G")
    combo = combinations.loc[combinations.is_medoid].copy()
    combo_names = [name for name in combo.failure_combination.unique() if name != "none"] + ["none"]
    canvas = Image.new("RGB", (2200, 900), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (70, 28),
        "Frozen support failures: marginal conditions and non-overlapping combinations",
        fill="black",
        font=_font(30, bold=True),
    )
    panels = [(110, 150, 980, 730), (1160, 150, 2030, 730)]
    for left, top, right, bottom in panels:
        draw.line((left, top, left, bottom), fill="black", width=2)
        draw.line((left, bottom, right, bottom), fill="black", width=2)
        for fraction in np.linspace(0, 1, 6):
            y = bottom - round(fraction * (bottom - top))
            draw.line((left, y, right, y), fill=(225, 225, 225), width=1)
            draw.text((left - 58, y - 10), f"{fraction:.1f}", fill="black", font=_font(16))
    Gs = medoid.G.astype(int).tolist()
    left, top, right, bottom = panels[0]
    x_points = [left + round((index + 0.5) * (right - left) / len(Gs)) for index in range(len(Gs))]
    series = [
        ("<10 local clusters", medoid.marginal_fail_local_cluster_count / medoid.G, (31, 119, 180)),
        ("<4 patients", medoid.marginal_fail_patient_count / medoid.G, (255, 127, 14)),
        (">35% one-patient contribution", medoid.marginal_fail_patient_dominance / medoid.G, (44, 160, 44)),
    ]
    for label, values, color in series:
        points = [(x, bottom - round(float(value) * (bottom - top))) for x, value in zip(x_points, values)]
        draw.line(points, fill=color, width=5, joint="curve")
        for x, y in points:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline="white", width=1)
    for x, G in zip(x_points, Gs):
        draw.text((x - 16, bottom + 12), str(G), fill="black", font=_font(18))
    draw.text((360, 770), "G (original medoid)", fill="black", font=_font(20))
    draw.text((110, 105), "Marginal failure fractions (overlap allowed)", fill="black", font=_font(22, bold=True))
    for index, (label, _, color) in enumerate(series):
        y = 805 + index * 27
        draw.line((110, y + 8, 150, y + 8), fill=color, width=5)
        draw.text((160, y), label, fill="black", font=_font(17))

    left, top, right, bottom = panels[1]
    bar_width = max(24, round((right - left) / len(Gs) * 0.58))
    combination_colors = [
        (68, 1, 84), (58, 82, 139), (32, 144, 140), (94, 201, 98),
        (253, 231, 37), (214, 96, 77), (145, 77, 166), (127, 127, 127),
    ]
    for index, G in enumerate(Gs):
        center = left + round((index + 0.5) * (right - left) / len(Gs))
        cumulative = 0.0
        for color, name in zip(combination_colors, combo_names):
            row = combo.loc[combo.G.eq(G) & combo.failure_combination.eq(name)]
            value = float(row.state_fraction.iloc[0]) if len(row) else 0.0
            y0 = bottom - round((cumulative + value) * (bottom - top))
            y1 = bottom - round(cumulative * (bottom - top))
            if y1 > y0:
                draw.rectangle((center - bar_width // 2, y0, center + bar_width // 2, y1), fill=color)
            cumulative += value
        draw.text((center - 16, bottom + 12), str(G), fill="black", font=_font(18))
    draw.text((1410, 770), "G (original medoid)", fill="black", font=_font(20))
    draw.text((1160, 105), "Mutually exclusive failure combinations", fill="black", font=_font(22, bold=True))
    legend_x, legend_y = 1510, 795
    for index, (color, name) in enumerate(zip(combination_colors, combo_names)):
        column = index // 4
        row_index = index % 4
        x = legend_x + column * 330
        y = legend_y + row_index * 25
        draw.rectangle((x, y + 2, x + 18, y + 18), fill=color)
        draw.text((x + 25, y), name.replace("|", "+"), fill="black", font=_font(13))
    png, pdf = _save_figure(canvas, figure_dir / "medoid_support_failure_combinations")
    return {
        "figure_id": "medoid_support_failure_combinations",
        "png": str(png),
        "pdf": str(pdf),
        "data_tables": "support_failure_summary_all35.tsv|support_failure_combinations_all35.tsv",
        "denominator": "states_within_each_G_seed; plotted_medoid_only",
    }


def run_support_diagnostics(data: FrozenData, result_dir: Path, figure_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    states, contributions, runs, combinations = _state_support_rows(data)
    reference_contributions, reference_states = _reference_contribution_rows(data)
    paths = {
        "states": result_dir / "support_state_detail_all35.tsv",
        "contributions": result_dir / "support_patient_contributions_all35.tsv",
        "runs": result_dir / "support_failure_summary_all35.tsv",
        "combinations": result_dir / "support_failure_combinations_all35.tsv",
        "reference_contributions": result_dir / "medoid_reference_patient_contributions.tsv",
        "reference_states": result_dir / "medoid_reference_state_summary.tsv",
    }
    write_tsv_new(paths["states"], states)
    write_tsv_new(paths["contributions"], contributions)
    write_tsv_new(paths["runs"], runs)
    write_tsv_new(paths["combinations"], combinations)
    write_tsv_new(paths["reference_contributions"], reference_contributions)
    write_tsv_new(paths["reference_states"], reference_states)
    figures = _plot_patient_contributions(
        figure_dir=figure_dir,
        training=contributions.loc[contributions.is_medoid],
        reference=reference_contributions,
    )
    figures.append(_plot_support_failures(figure_dir, runs, combinations))
    medoid = runs.loc[runs.is_medoid].sort_values("G")
    summary = {
        "completed_G_seed_runs": len(runs),
        "state_rows": len(states),
        "marginal_failure_counts_all35": {
            "local_clusters_lt_10": int(states.fails_local_cluster_count.sum()),
            "patients_lt_4": int(states.fails_patient_count.sum()),
            "max_patient_contribution_gt_0p35": int(states.fails_patient_dominance.sum()),
        },
        "mutually_exclusive_failure_combination_counts_all35": states.failure_combination.value_counts().astype(int).to_dict(),
        "medoid_by_G": medoid.to_dict(orient="records"),
        "percent_denominators": {
            "supported_state_fraction": "states within that G/seed",
            "max_single_patient_contribution": "patient-balanced area within that state",
            "single_patient_states_training_area_weight": "all patient-balanced training area (total=1)",
            "reference_contribution": "patient-balanced sampled reference area within that state",
        },
    }
    write_json_new(result_dir / "support_diagnostics_summary.json", summary)
    return summary, figures


def _ratio(numerator: np.ndarray | float, denominator: np.ndarray | float) -> np.ndarray | float:
    left = np.asarray(numerator, dtype=np.float64)
    right = np.asarray(denominator, dtype=np.float64)
    result = np.full(np.broadcast_shapes(left.shape, right.shape), np.nan, dtype=np.float64)
    np.divide(left, right, out=result, where=right != 0)
    return float(result) if result.ndim == 0 else result


def _dimension_frame(representation: str, decomposition: dict[str, Any]) -> pd.DataFrame:
    total = decomposition["T"]
    rows = []
    for index in range(len(total)):
        rows.append(
            {
                "representation": representation,
                "block": "mean" if index < 1536 else "population_std",
                "global_dimension_index": index,
                "block_dimension_index": index if index < 1536 else index - 1536,
                "T": total[index],
                "B": decomposition["B"][index],
                "W": decomposition["W"][index],
                "T_minus_B_minus_W": decomposition["residual"][index],
                "B_over_T": _ratio(decomposition["B"][index], total[index]),
                "W_over_T": _ratio(decomposition["W"][index], total[index]),
                "ratio_evaluable": bool(total[index] != 0),
            }
        )
    return pd.DataFrame(rows)


def _block_frame(representation: str, decomposition: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for block, selected in (
        ("mean", slice(0, 1536)),
        ("population_std", slice(1536, 3072)),
        ("all_3072", slice(0, 3072)),
    ):
        total = math.fsum(decomposition["T"][selected])
        between = math.fsum(decomposition["B"][selected])
        within = math.fsum(decomposition["W"][selected])
        rows.append(
            {
                "representation": representation,
                "block": block,
                "dimensions": selected.stop - selected.start,
                "T": total,
                "B": between,
                "W": within,
                "T_minus_B_minus_W": total - between - within,
                "B_over_T": between / total if total != 0 else math.nan,
                "W_over_T": within / total if total != 0 else math.nan,
                "ratio_evaluable": total != 0,
            }
        )
    return rows


def _metadata_tables(data: FrozenData, score_decomposition: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    training_assets = data.assets.loc[data.assets.role.eq("training")].copy()
    role_mpp = data.roles[["patient_id", "wsi_id", "mpp_x", "mpp_y"]]
    metadata = training_assets.merge(role_mpp, on=["patient_id", "wsi_id"], validate="one_to_one")
    metadata["qc_valid_fraction"] = metadata.valid_positions / metadata.nominal_positions
    metadata["mpp_mean"] = (metadata.mpp_x + metadata.mpp_y) / 2.0
    keep = [
        "patient_id",
        "wsi_id",
        "nominal_positions",
        "valid_positions",
        "qc_valid_fraction",
        "actual_valid_area_um2",
        "mpp_x",
        "mpp_y",
        "mpp_mean",
    ]
    metadata = metadata[keep].sort_values("patient_id").reset_index(drop=True)
    mean_rows = []
    for patient in sorted(score_decomposition["patient_means"]):
        q = score_decomposition["patient_weights"][patient]
        for pc, value in enumerate(score_decomposition["patient_means"][patient], start=1):
            mean_rows.append({"patient_id": patient, "PC": pc, "patient_weight_q": q, "patient_mean_score": value})
    patient_means = pd.DataFrame(mean_rows)
    associations = []
    fields = ["nominal_positions", "valid_positions", "qc_valid_fraction", "actual_valid_area_um2", "mpp_x", "mpp_y", "mpp_mean"]
    wide = patient_means.pivot(index="patient_id", columns="PC", values="patient_mean_score")
    meta = metadata.set_index("patient_id")
    for pc in range(1, 33):
        scores = wide[pc].reindex(meta.index).to_numpy(dtype=np.float64)
        for field in fields:
            values = meta[field].to_numpy(dtype=np.float64)
            correlation = float(np.corrcoef(scores, values)[0, 1]) if np.std(values) > 0 and np.std(scores) > 0 else math.nan
            associations.append(
                {
                    "PC": pc,
                    "metadata_field": field,
                    "pearson_correlation_across_20_patients": correlation,
                    "patients": 20,
                    "inferential_test_performed": False,
                    "causal_or_batch_attribution": False,
                }
            )
    return metadata, patient_means, pd.DataFrame(associations)


def _plot_variance(
    figure_dir: Path, blocks: pd.DataFrame, pcs: pd.DataFrame
) -> list[dict[str, Any]]:
    selected = blocks.loc[blocks.block.isin(["mean", "population_std"])]
    representations = ["raw_descriptor", "frozen_scaler_transformed"]
    pc = pcs.sort_values("PC")
    canvas = Image.new("RGB", (2200, 850), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (70, 28),
        "Frozen representation: between/within variance and mean-std projection coupling",
        fill="black",
        font=_font(30, bold=True),
    )
    left_box = (120, 145, 940, 690)
    right_box = (1130, 145, 2070, 690)
    for left, top, right, bottom in (left_box, right_box):
        draw.line((left, top, left, bottom), fill="black", width=2)
        draw.line((left, bottom, right, bottom), fill="black", width=2)
    left, top, right, bottom = left_box
    for fraction in np.linspace(0, 1, 6):
        y = bottom - round(fraction * (bottom - top))
        draw.line((left, y, right, y), fill=(225, 225, 225), width=1)
        draw.text((left - 60, y - 10), f"{fraction:.1f}", fill="black", font=_font(16))
    group_centers = [left + round((index + 0.5) * (right - left) / 2) for index in range(2)]
    colors = [(31, 119, 180), (255, 127, 14)]
    for representation_index, (representation, color) in enumerate(zip(representations, colors)):
        values = (
            selected.loc[selected.representation.eq(representation)]
            .set_index("block")
            .reindex(["mean", "population_std"])
            .B_over_T
        )
        for group_index, value in enumerate(values):
            x0 = group_centers[group_index] + (representation_index * 82 - 82)
            y0 = bottom - round(float(value) * (bottom - top))
            draw.rectangle((x0, y0, x0 + 72, bottom), fill=color, outline="black")
            draw.text((x0 + 5, y0 - 25), f"{float(value):.3f}", fill="black", font=_font(15))
    for center, label in zip(group_centers, ("mean block", "population-std block")):
        draw.text((center - 100, bottom + 15), label, fill="black", font=_font(18))
    draw.text((120, 102), "Between-patient fraction B/T", fill="black", font=_font(22, bold=True))
    for index, (representation, color) in enumerate(zip(representations, colors)):
        y = 750 + index * 30
        draw.rectangle((120, y, 145, y + 18), fill=color)
        draw.text((155, y - 3), representation, fill="black", font=_font(17))

    plotted = [
        ("PC B/T", pc.B_over_T.to_numpy(dtype=float), (31, 119, 180)),
        ("mean-block loading squared share", pc.mean_block_loading_squared_sum.to_numpy(dtype=float), (44, 160, 44)),
        ("2Cov(mean,std)/PC T", pc.T_two_cov_over_T.to_numpy(dtype=float), (214, 39, 40)),
    ]
    all_values = np.concatenate([values for _, values, _ in plotted])
    y_min = min(-0.1, float(np.nanmin(all_values)) - 0.05)
    y_max = max(1.0, float(np.nanmax(all_values)) + 0.05)
    left, top, right, bottom = right_box
    for fraction in np.linspace(0, 1, 6):
        value = y_min + fraction * (y_max - y_min)
        y = bottom - round(fraction * (bottom - top))
        draw.line((left, y, right, y), fill=(225, 225, 225), width=1)
        draw.text((left - 76, y - 10), f"{value:.2f}", fill="black", font=_font(15))
    zero_y = bottom - round((0 - y_min) / (y_max - y_min) * (bottom - top))
    draw.line((left, zero_y, right, zero_y), fill=(30, 30, 30), width=2)
    x_points = [left + round(index * (right - left) / 31) for index in range(32)]
    for label, values, color in plotted:
        points = [
            (x, bottom - round((float(value) - y_min) / (y_max - y_min) * (bottom - top)))
            for x, value in zip(x_points, values)
        ]
        draw.line(points, fill=color, width=4, joint="curve")
        for index in (0, 7, 15, 23, 31):
            x, y = points[index]
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    for pc_tick in (1, 8, 16, 24, 32):
        x = left + round((pc_tick - 1) * (right - left) / 31)
        draw.text((x - 10, bottom + 13), str(pc_tick), fill="black", font=_font(17))
    draw.text((1560, bottom + 50), "Frozen PC", fill="black", font=_font(20))
    draw.text((1130, 102), "Per-PC fractions; covariance term retained", fill="black", font=_font(22, bold=True))
    for index, (label, _, color) in enumerate(plotted):
        x = 1430 + (index // 2) * 390
        y = 750 + (index % 2) * 30
        draw.line((x, y + 8, x + 35, y + 8), fill=color, width=4)
        draw.text((x + 45, y - 3), label, fill="black", font=_font(16))
    png, pdf = _save_figure(canvas, figure_dir / "representation_between_within_variance")
    return [
        {
            "figure_id": "representation_between_within_variance",
            "png": str(png),
            "pdf": str(pdf),
            "data_tables": "variance_by_block.tsv|frozen_pca32_variance.tsv",
            "denominator": "weighted total variance T within each reported block or PC",
        }
    ]


def run_representation_diagnostics(data: FrozenData, result_dir: Path, figure_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = data.x_train
    scaled = (raw - data.scaler_mean) / data.scaler_std
    projected = scaled @ data.basis.T
    if not strict_close(projected, data.saved_scores):
        raise RuntimeError("frozen scaler/PCA projection no longer replays")
    decompositions = {
        "raw_descriptor": weighted_decomposition(raw, data.weights, data.patients),
        "frozen_scaler_transformed": weighted_decomposition(scaled, data.weights, data.patients),
    }
    dimension_frame = pd.concat(
        [_dimension_frame(name, decomposition) for name, decomposition in decompositions.items()],
        ignore_index=True,
    )
    block_frame = pd.DataFrame(
        [row for name, decomposition in decompositions.items() for row in _block_frame(name, decomposition)]
    )
    score_dec = weighted_decomposition(projected, data.weights, data.patients)
    mean_scores = scaled[:, :1536] @ data.basis[:, :1536].T
    std_scores = scaled[:, 1536:] @ data.basis[:, 1536:].T
    if not strict_close(mean_scores + std_scores, projected):
        raise RuntimeError("mean/std projected scores do not sum to frozen PC scores")
    mean_dec = weighted_decomposition(mean_scores, data.weights, data.patients)
    std_dec = weighted_decomposition(std_scores, data.weights, data.patients)
    singular_square = data.singular_values * data.singular_values
    explained_ratio = singular_square / math.fsum(singular_square)
    pc_rows = []
    for index in range(32):
        total = score_dec["T"][index]
        between = score_dec["B"][index]
        within = score_dec["W"][index]
        t_cross = total - mean_dec["T"][index] - std_dec["T"][index]
        b_cross = between - mean_dec["B"][index] - std_dec["B"][index]
        w_cross = within - mean_dec["W"][index] - std_dec["W"][index]
        mean_loading = math.fsum(data.basis[index, :1536] ** 2)
        std_loading = math.fsum(data.basis[index, 1536:] ** 2)
        pc_rows.append(
            {
                "PC": index + 1,
                "saved_singular_value": data.singular_values[index],
                "saved_singular_value_squared_weighted_variance": singular_square[index],
                "derived_explained_variance_ratio_all_saved_singular_values": explained_ratio[index],
                "derived_cumulative_explained_variance_ratio": math.fsum(explained_ratio[: index + 1]),
                "T": total,
                "B": between,
                "W": within,
                "T_minus_B_minus_W": score_dec["residual"][index],
                "B_over_T": between / total if total != 0 else math.nan,
                "W_over_T": within / total if total != 0 else math.nan,
                "mean_block_loading_squared_sum": mean_loading,
                "std_block_loading_squared_sum": std_loading,
                "loading_squared_sum": mean_loading + std_loading,
                "T_mean_block_score": mean_dec["T"][index],
                "T_std_block_score": std_dec["T"][index],
                "T_two_covariance_cross_term": t_cross,
                "T_two_cov_over_T": t_cross / total if total != 0 else math.nan,
                "T_reconstruction_residual": total - mean_dec["T"][index] - std_dec["T"][index] - t_cross,
                "B_mean_block_score": mean_dec["B"][index],
                "B_std_block_score": std_dec["B"][index],
                "B_two_covariance_cross_term": b_cross,
                "B_reconstruction_residual": between - mean_dec["B"][index] - std_dec["B"][index] - b_cross,
                "W_mean_block_score": mean_dec["W"][index],
                "W_std_block_score": std_dec["W"][index],
                "W_two_covariance_cross_term": w_cross,
                "W_reconstruction_residual": within - mean_dec["W"][index] - std_dec["W"][index] - w_cross,
            }
        )
    pc_frame = pd.DataFrame(pc_rows)
    metadata, patient_means, associations = _metadata_tables(data, score_dec)
    write_tsv_new(result_dir / "variance_by_dimension.tsv", dimension_frame)
    write_tsv_new(result_dir / "variance_by_block.tsv", block_frame)
    write_tsv_new(result_dir / "frozen_pca32_variance.tsv", pc_frame)
    write_tsv_new(result_dir / "training_patient_metadata_whitelist.tsv", metadata)
    write_tsv_new(result_dir / "frozen_pca32_patient_means.tsv", patient_means)
    write_tsv_new(result_dir / "frozen_pca32_metadata_associations.tsv", associations)
    figures = _plot_variance(figure_dir, block_frame, pc_frame)
    top_between = pc_frame.sort_values(["B_over_T", "PC"], ascending=[False, True]).head(10)
    top_explained = pc_frame.sort_values(["saved_singular_value_squared_weighted_variance", "PC"], ascending=[False, True]).head(10)
    summary = {
        "training_rows": len(raw),
        "training_patients": len(set(data.patients)),
        "weights": "original patient-balanced fit_weight",
        "descriptor_blocks": {"mean": [0, 1536], "population_std": [1536, 3072]},
        "frozen_projection_replay": True,
        "dimension_T_equals_B_plus_W": bool(np.allclose(dimension_frame["T"], dimension_frame.B + dimension_frame.W, rtol=1e-12, atol=1e-12)),
        "block_T_equals_B_plus_W": bool(np.allclose(block_frame["T"], block_frame.B + block_frame.W, rtol=1e-12, atol=1e-12)),
        "pca_T_equals_B_plus_W": bool(np.allclose(pc_frame["T"], pc_frame.B + pc_frame.W, rtol=1e-12, atol=1e-12)),
        "pca_score_block_sum_identity": True,
        "pca_projection_covariance_terms_retained": True,
        "top_PCs_by_between_patient_fraction": top_between[["PC", "B_over_T", "mean_block_loading_squared_sum", "std_block_loading_squared_sum", "T_two_cov_over_T"]].to_dict(orient="records"),
        "top_PCs_by_saved_explained_variance": top_explained[["PC", "saved_singular_value_squared_weighted_variance", "derived_explained_variance_ratio_all_saved_singular_values", "B_over_T"]].to_dict(orient="records"),
        "metadata_whitelist": ["nominal_positions", "valid_positions", "qc_valid_fraction", "actual_valid_area_um2", "mpp_x", "mpp_y", "mpp_mean"],
        "metadata_associations_are_descriptive_not_batch_or_causal_attribution": True,
    }
    write_json_new(result_dir / "representation_diagnostics_summary.json", summary)
    return summary, figures


def _reference_ari_tables(data: FrozenData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    original = pd.read_csv(data.upstream / "evaluation/pairwise_reference_ARI.tsv", sep="\t")
    overall_rows: list[dict[str, Any]] = []
    patient_rows: list[dict[str, Any]] = []
    patient_ids = sorted(data.reference.patient_id.astype(str).unique())
    for G in G_VALUES:
        for left, right in itertools.combinations(SEEDS, 2):
            y_left = data.reference_labels[(G, left)]
            y_right = data.reference_labels[(G, right)]
            value = float(adjusted_rand_score(y_left, y_right))
            saved = original.loc[original.G.eq(G) & original.seed_left.eq(left) & original.seed_right.eq(right)].iloc[0]
            overall_rows.append(
                {
                    "G": G,
                    "seed_left": left,
                    "seed_right": right,
                    "positions": len(y_left),
                    "recomputed_ordinary_unweighted_ARI": value,
                    "original_ordinary_unweighted_ARI": saved.ordinary_unweighted_ARI,
                    "absolute_difference": abs(value - saved.ordinary_unweighted_ARI),
                    "matches_original_rtol_atol_1e_12": strict_close(value, saved.ordinary_unweighted_ARI),
                }
            )
            for patient in patient_ids:
                selected = data.reference.patient_id.astype(str).eq(patient).to_numpy()
                patient_rows.append(
                    {
                        "G": G,
                        "seed_left": left,
                        "seed_right": right,
                        "patient_id": patient,
                        "positions": int(selected.sum()),
                        "ordinary_unweighted_ARI_within_patient": float(adjusted_rand_score(y_left[selected], y_right[selected])),
                    }
                )
    patient_frame = pd.DataFrame(patient_rows)
    patient_summary = patient_frame.groupby(
        ["G", "patient_id", "positions"], as_index=False
    ).agg(
        mean_pairwise_ARI=("ordinary_unweighted_ARI_within_patient", "mean"),
        minimum_pairwise_ARI=("ordinary_unweighted_ARI_within_patient", "min"),
        maximum_pairwise_ARI=("ordinary_unweighted_ARI_within_patient", "max"),
        median_pairwise_ARI=("ordinary_unweighted_ARI_within_patient", "median"),
    )
    return pd.DataFrame(overall_rows), patient_frame, patient_summary


def _contingency_tables(data: FrozenData, patient_pair_ari: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cell_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    ref_areas = data.reference.effective_valid_tissue_area_um2.to_numpy(dtype=np.float64)
    for G in G_VALUES:
        medoid = MEDOID_SEEDS[G]
        medoid_labels = data.reference_labels[(G, medoid)]
        for other in SEEDS:
            if other == medoid:
                continue
            other_labels = data.reference_labels[(G, other)]
            counts = np.bincount(medoid_labels * G + other_labels, minlength=G * G).reshape(G, G)
            area = np.bincount(medoid_labels * G + other_labels, weights=ref_areas, minlength=G * G).reshape(G, G)
            balanced = np.bincount(medoid_labels * G + other_labels, weights=data.reference_weights, minlength=G * G).reshape(G, G)
            row_count = counts.sum(axis=1)
            col_count = counts.sum(axis=0)
            row_area = area.sum(axis=1)
            col_area = area.sum(axis=0)
            row_weight = balanced.sum(axis=1)
            col_weight = balanced.sum(axis=0)
            for left in range(G):
                for right in np.flatnonzero(counts[left] > 0):
                    cell_rows.append(
                        {
                            "G": G,
                            "medoid_seed": medoid,
                            "other_seed": other,
                            "medoid_model_sha256": data.model_sha[(G, medoid)],
                            "other_model_sha256": data.model_sha[(G, other)],
                            "medoid_state_id": left,
                            "other_state_id": int(right),
                            "medoid_state_key": f"{data.model_sha[(G, medoid)]}:{left}",
                            "other_state_key": f"{data.model_sha[(G, other)]}:{int(right)}",
                            "intersection_positions": int(counts[left, right]),
                            "intersection_raw_reference_area_um2": area[left, right],
                            "intersection_patient_balanced_reference_weight": balanced[left, right],
                            "medoid_row_positions": int(row_count[left]),
                            "other_column_positions": int(col_count[right]),
                            "medoid_row_raw_area_um2": row_area[left],
                            "other_column_raw_area_um2": col_area[right],
                            "medoid_row_patient_balanced_weight": row_weight[left],
                            "other_column_patient_balanced_weight": col_weight[right],
                            "fraction_of_medoid_row_positions": counts[left, right] / row_count[left],
                            "fraction_of_other_column_positions": counts[left, right] / col_count[right],
                            "fraction_of_medoid_row_patient_balanced_weight": balanced[left, right] / row_weight[left],
                            "fraction_of_other_column_patient_balanced_weight": balanced[left, right] / col_weight[right],
                        }
                    )
            row_degree = (counts > 0).sum(axis=1)
            col_degree = (counts > 0).sum(axis=0)
            row_purity = np.divide(
                counts.max(axis=1),
                row_count,
                out=np.full(G, np.nan, dtype=np.float64),
                where=row_count > 0,
            )
            col_purity = np.divide(
                counts.max(axis=0),
                col_count,
                out=np.full(G, np.nan, dtype=np.float64),
                where=col_count > 0,
            )
            for state in range(G):
                state_rows.append(
                    {
                        "G": G,
                        "medoid_seed": medoid,
                        "other_seed": other,
                        "direction": "medoid_row_split",
                        "model_sha256": data.model_sha[(G, medoid)],
                        "state_id": state,
                        "state_key": f"{data.model_sha[(G, medoid)]}:{state}",
                        "positions": int(row_count[state]),
                        "patient_balanced_reference_weight": row_weight[state],
                        "overlapping_states_in_other_model": int(row_degree[state]),
                        "largest_overlap_position_fraction": row_purity[state],
                        "fragmented_across_multiple_positive_cells": bool(row_degree[state] > 1),
                    }
                )
                state_rows.append(
                    {
                        "G": G,
                        "medoid_seed": medoid,
                        "other_seed": other,
                        "direction": "other_column_merge",
                        "model_sha256": data.model_sha[(G, other)],
                        "state_id": state,
                        "state_key": f"{data.model_sha[(G, other)]}:{state}",
                        "positions": int(col_count[state]),
                        "patient_balanced_reference_weight": col_weight[state],
                        "overlapping_states_in_other_model": int(col_degree[state]),
                        "largest_overlap_position_fraction": col_purity[state],
                        "fragmented_across_multiple_positive_cells": bool(col_degree[state] > 1),
                    }
                )
            pair_patient = patient_pair_ari.loc[
                patient_pair_ari.G.eq(G)
                & (
                    (patient_pair_ari.seed_left.eq(min(medoid, other)) & patient_pair_ari.seed_right.eq(max(medoid, other)))
                )
            ]
            pair_rows.append(
                {
                    "G": G,
                    "medoid_seed": medoid,
                    "other_seed": other,
                    "positions": len(medoid_labels),
                    "ordinary_unweighted_ARI": float(adjusted_rand_score(medoid_labels, other_labels)),
                    "mean_patient_ARI": math.fsum(pair_patient.ordinary_unweighted_ARI_within_patient) / len(pair_patient),
                    "minimum_patient_ARI": float(pair_patient.ordinary_unweighted_ARI_within_patient.min()),
                    "position_weighted_row_purity": math.fsum(counts.max(axis=1)) / len(medoid_labels),
                    "position_weighted_column_purity": math.fsum(counts.max(axis=0)) / len(medoid_labels),
                    "patient_balanced_row_purity": math.fsum(balanced.max(axis=1)),
                    "patient_balanced_column_purity": math.fsum(balanced.max(axis=0)),
                    "medoid_states_split_across_multiple_positive_cells": int((row_degree > 1).sum()),
                    "other_states_merging_multiple_medoid_positive_cells": int((col_degree > 1).sum()),
                    "contingency_coverage_positions": int(counts.sum()),
                    "contingency_coverage_patient_balanced_weight": math.fsum(balanced.ravel()),
                }
            )
    return pd.DataFrame(cell_rows), pd.DataFrame(state_rows), pd.DataFrame(pair_rows)


def _plot_reference_patient_ari(figure_dir: Path, summary: pd.DataFrame) -> dict[str, Any]:
    patients = sorted(summary.patient_id.unique())
    matrix = summary.pivot(index="G", columns="patient_id", values="mean_pairwise_ARI").reindex(index=G_VALUES, columns=patients).to_numpy(dtype=float)
    canvas = Image.new("RGB", (1500, 950), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (65, 30),
        "Reference seed instability localized by patient; fixed positions",
        fill="black",
        font=_font(30, bold=True),
    )
    box = (170, 175, 1250, 750)
    _draw_heatmap(draw, box, matrix, palette="magma")
    rows, columns = matrix.shape
    for row in range(rows):
        y = box[1] + round((row + 0.5) * (box[3] - box[1]) / rows)
        draw.text((105, y - 12), str(G_VALUES[row]), fill="black", font=_font(20))
        for column in range(columns):
            x = box[0] + round((column + 0.5) * (box[2] - box[0]) / columns)
            color = "white" if matrix[row, column] < 0.55 else "black"
            draw.text((x - 24, y - 12), f"{matrix[row, column]:.2f}", fill=color, font=_font(20, bold=True))
    for column, patient in enumerate(patients):
        x = box[0] + round((column + 0.5) * (box[2] - box[0]) / columns)
        draw.text((x - 55, box[3] + 15), patient.replace("TCGA-", ""), fill="black", font=_font(17))
    draw.text((70, 150), "G", fill="black", font=_font(21, bold=True))
    draw.text((480, 815), "Old-reference patient (fixed physical positions)", fill="black", font=_font(21))
    _draw_colorbar(
        draw,
        (1310, 175, 1340, 575),
        palette="magma",
        minimum=0,
        maximum=1,
        label="mean of 10 seed-pair ARIs",
    )
    png, pdf = _save_figure(canvas, figure_dir / "reference_patient_pairwise_ari")
    return {
        "figure_id": "reference_patient_pairwise_ari",
        "png": str(png),
        "pdf": str(pdf),
        "data_tables": "reference_patient_ari_summary.tsv",
        "denominator": "ten unordered seed pairs within each G and patient",
    }


def _plot_worst_contingencies(
    figure_dir: Path, data: FrozenData, pair_summary: pd.DataFrame
) -> dict[str, Any]:
    canvas = Image.new("RGB", (2200, 1250), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (65, 25),
        "Worst medoid comparison per G: row-normalized contingencies; IDs are not aligned",
        fill="black",
        font=_font(29, bold=True),
    )
    panel_width, panel_height = 485, 470
    panel_lefts = [80, 610, 1140, 1670]
    panel_tops = [120, 680]
    for index, G in enumerate(G_VALUES):
        row = pair_summary.loc[pair_summary.G.eq(G)].sort_values(["ordinary_unweighted_ARI", "other_seed"]).iloc[0]
        medoid = int(row.medoid_seed)
        other = int(row.other_seed)
        left = data.reference_labels[(G, medoid)]
        right = data.reference_labels[(G, other)]
        counts = np.bincount(left * G + right, minlength=G * G).reshape(G, G)
        row_order = np.argsort(-counts.sum(axis=1), kind="stable")
        col_order = np.argsort(-counts.sum(axis=0), kind="stable")
        ordered = counts[row_order][:, col_order]
        row_totals = ordered.sum(axis=1, keepdims=True)
        normalized = np.divide(
            ordered,
            row_totals,
            out=np.full(ordered.shape, np.nan, dtype=np.float64),
            where=row_totals > 0,
        )
        panel_left = panel_lefts[index % 4]
        panel_top = panel_tops[index // 4]
        heatmap_box = (panel_left, panel_top + 78, panel_left + panel_width, panel_top + panel_height)
        _draw_heatmap(draw, heatmap_box, normalized, palette="viridis")
        draw.text(
            (panel_left, panel_top),
            f"G={G}: medoid {medoid} vs seed {other}",
            fill="black",
            font=_font(20, bold=True),
        )
        draw.text(
            (panel_left, panel_top + 31),
            f"ARI={float(row.ordinary_unweighted_ARI):.3f}",
            fill="black",
            font=_font(19),
        )
        draw.text((panel_left + 75, panel_top + panel_height + 10), "other-model states (marginal order)", fill="black", font=_font(14))
        draw.text((panel_left, panel_top + 58), "medoid rows", fill="black", font=_font(14))
    draw.text(
        (1670, 740),
        "Cell color = fraction\nof positions within\neach medoid-state row.\n\nRows and columns are\nordered independently\nby their marginals.",
        fill="black",
        font=_font(21),
        spacing=8,
    )
    _draw_colorbar(
        draw,
        (2020, 950, 2050, 1120),
        palette="viridis",
        minimum=0,
        maximum=1,
        label="row fraction",
    )
    png, pdf = _save_figure(canvas, figure_dir / "worst_medoid_seed_contingencies")
    return {
        "figure_id": "worst_medoid_seed_contingencies",
        "png": str(png),
        "pdf": str(pdf),
        "data_tables": "medoid_seed_contingency_cells.tsv|medoid_seed_contingency_pair_summary.tsv",
        "denominator": "positions within each medoid-state row; rows and columns separately marginal-ordered",
    }


def run_seed_diagnostics(data: FrozenData, result_dir: Path, figure_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    overall, patient_pairs, patient_summary = _reference_ari_tables(data)
    cells, states, pairs = _contingency_tables(data, patient_pairs)
    write_tsv_new(result_dir / "reference_pairwise_ari_recomputed.tsv", overall)
    write_tsv_new(result_dir / "reference_pairwise_ari_by_patient.tsv", patient_pairs)
    write_tsv_new(result_dir / "reference_patient_ari_summary.tsv", patient_summary)
    write_tsv_new(result_dir / "medoid_seed_contingency_cells.tsv", cells)
    write_tsv_new(result_dir / "medoid_seed_contingency_state_diagnostics.tsv", states)
    write_tsv_new(result_dir / "medoid_seed_contingency_pair_summary.tsv", pairs)
    figures = [
        _plot_reference_patient_ari(figure_dir, patient_summary),
        _plot_worst_contingencies(figure_dir, data, pairs),
    ]
    patient_overall = (
        patient_pairs.groupby("patient_id", as_index=False)
        .agg(
            mean=("ordinary_unweighted_ARI_within_patient", "mean"),
            min=("ordinary_unweighted_ARI_within_patient", "min"),
            median=("ordinary_unweighted_ARI_within_patient", "median"),
        )
        .sort_values(["mean", "patient_id"])
    )
    worst_pairs = pairs.sort_values(["G", "ordinary_unweighted_ARI", "other_seed"]).groupby("G", as_index=False).first()
    summary = {
        "overall_pairwise_comparisons": len(overall),
        "all_original_ARIs_reproduced_rtol_atol_1e_12": bool(overall.matches_original_rtol_atol_1e_12.all()),
        "fixed_reference_positions": len(data.reference),
        "positions_per_patient": data.reference.groupby("patient_id").size().astype(int).to_dict(),
        "patient_localization_across_all_70_pairs": patient_overall.to_dict(orient="records"),
        "medoid_other_seed_contingencies": len(pairs),
        "worst_medoid_comparison_by_G": worst_pairs.to_dict(orient="records"),
        "bare_state_numbers_compared_directly": False,
        "state_identity": "model_sha256_plus_numeric_state_id",
        "all_patch_pairwise_matrix_constructed": False,
    }
    write_json_new(result_dir / "seed_diagnostics_summary.json", summary)
    return summary, figures


def run_all_numerical_diagnostics(
    *, root: Path, result_dir: Path, figure_dir: Path
) -> dict[str, Any]:
    data = load_frozen_data(root)
    support, support_figures = run_support_diagnostics(data, result_dir, figure_dir)
    representation, representation_figures = run_representation_diagnostics(data, result_dir, figure_dir)
    seed, seed_figures = run_seed_diagnostics(data, result_dir, figure_dir)
    figure_rows = support_figures + representation_figures + seed_figures
    for row in figure_rows:
        for kind in ("png", "pdf"):
            path = Path(row[kind])
            row[f"{kind}_sha256"] = sha256_file(path)
            row[kind] = str(path.relative_to(root))
        data_paths = [result_dir / value for value in str(row["data_tables"]).split("|")]
        row["data_sha256"] = "|".join(sha256_file(path) for path in data_paths)
    figure_manifest = pd.DataFrame(figure_rows)
    write_tsv_new(figure_dir / "figure_manifest.tsv", figure_manifest)
    summary = {
        "support": support,
        "representation": representation,
        "seed": seed,
        "figure_count": len(figure_rows),
        "figure_png_count": len(figure_rows),
        "figure_pdf_count": len(figure_rows),
        "new_WSI_pixels": 0,
        "new_extractions": 0,
        "new_model_fits": 0,
        "new_scaler_or_PCA_fits": 0,
        "bootstrap_runs": 0,
        "permutation_tests": 0,
        "actual_shifts": 0,
        "confirmation_access": 0,
        "cell_motif_OS_stage_runs": 0,
    }
    write_json_new(result_dir / "numerical_diagnostics_summary.json", summary)
    return summary
