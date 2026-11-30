"""Fixed six-WSI, 72-slot real H&E blinded evidence panel."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2e import common as c
from contextmotifsurv_v16.v16_2e.cohort import COHORT_REGISTRATION

PANEL_REGISTRATION = c.ROOT / "protocol/registrations/v16_2e_pathology_panel_v1.yaml"
STRATA = (
    "old_supported_state",
    "old_single_training_patient_state",
    "other_old_unsupported_state",
    "unused_valid_patch_hash_control",
)


def _hash_text(seed: str, value: str) -> str:
    return c.sha256_bytes(f"{seed}|{value}".encode("utf-8"))


def _truth(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def freeze_panel_selection() -> dict[str, Any]:
    """Use only frozen historical G40/seed11 assets; do not read panel pixels."""
    if PANEL_REGISTRATION.exists():
        registration = c.load_yaml(PANEL_REGISTRATION)
        if registration.get("status") != "locked_before_panel_pixels_and_new_comparison_results":
            raise RuntimeError("invalid panel registration")
        return registration
    if not COHORT_REGISTRATION.exists():
        raise RuntimeError("cohort must be frozen before panel selection")
    fixed = pd.read_csv(c.HISTORICAL_MANIFEST / "fixed_spatial_check_wsi.tsv", sep="\t")
    expected = [
        "TCGA-3M-AB47-01Z-00-DX1", "TCGA-BR-7703-01Z-00-DX1",
        "TCGA-CD-8524-01Z-00-DX1", "TCGA-BR-A4PE-01Z-00-DX1",
        "TCGA-CD-A4MG-01Z-00-DX1", "TCGA-FP-8210-01Z-00-DX1",
    ]
    if fixed.wsi_id.astype(str).tolist() != expected:
        raise RuntimeError("fixed spatial-check WSI identities changed")
    assets = pd.read_parquet(c.HISTORICAL_MANIFEST / "local_asset_manifest.parquet").set_index("wsi_id")
    baseline_dir = c.HISTORICAL_RESULT / "global/G040/seed011"
    global_map = pd.read_parquet(baseline_dir / "local_to_global.parquet")
    support = pd.read_csv(baseline_dir / "training_state_support.tsv", sep="\t")
    supported = {int(row.global_state_id): _truth(row.supported) for row in support.itertuples(index=False)}
    patient_count = {int(row.global_state_id): int(row.distinct_patients) for row in support.itertuples(index=False)}
    rows = []
    for fixed_row in fixed.itertuples(index=False):
        wsi_id = str(fixed_row.wsi_id)
        asset = assets.loc[wsi_id]
        patch = pd.read_parquet(Path(asset.patch_local_mapping_path))
        feature = pd.read_parquet(Path(asset.feature_mapping_path))
        local = global_map.loc[global_map.wsi_id.astype(str) == wsi_id, [
            "patient_id", "wsi_id", "local_dictionary_version", "local_id", "local_key",
            "global_state_id", "distance_to_global_center",
        ]]
        joined = patch.merge(
            local, on=["patient_id", "wsi_id", "local_dictionary_version", "local_id"],
            how="left", validate="many_to_one", sort=False,
        ).merge(
            feature[[
                "patch_id", "center_x_um", "center_y_um", "center_x_level0_px",
                "center_y_level0_px", "core_read_x0_level0_px",
                "core_read_y0_level0_px", "core_read_width_level0_px",
                "core_read_height_level0_px", "native_mpp_x", "native_mpp_y",
            ]], on="patch_id", how="left", validate="one_to_one", sort=False,
        )
        if len(joined) != int(asset.valid_positions) or joined.global_state_id.isna().any():
            raise RuntimeError(f"panel mapping lost accepted patches: {wsi_id}")
        joined["panel_stratum"] = joined.global_state_id.map(lambda state: (
            "old_supported_state" if supported[int(state)] else (
                "old_single_training_patient_state" if patient_count[int(state)] == 1
                else "other_old_unsupported_state"
            )
        ))
        used: set[str] = set()
        for stratum in STRATA[:3]:
            candidate = joined.loc[joined.panel_stratum == stratum].copy()
            locals_frame = candidate[["local_key", "local_id"]].drop_duplicates()
            locals_frame["selection_hash"] = locals_frame.local_key.astype(str).map(
                lambda value: _hash_text(c.PANEL_SEED, value)
            )
            locals_frame = locals_frame.sort_values(["selection_hash", "local_key"], kind="stable")
            for ordinal in range(1, 4):
                slot_key = f"{wsi_id}|{stratum}|{ordinal}"
                if ordinal > len(locals_frame):
                    rows.append({
                        "slot_key": slot_key, "wsi_id": wsi_id, "patient_id": str(asset.patient_id),
                        "role": str(fixed_row.role), "stratum": stratum, "stratum_ordinal": ordinal,
                        "image_available": False, "empty_reason": "fewer_than_three_distinct_local_keys",
                    })
                    continue
                local_key = str(locals_frame.iloc[ordinal - 1].local_key)
                options = candidate.loc[candidate.local_key.astype(str) == local_key].sort_values(
                    ["distance_to_local_center", "patch_id"], kind="stable"
                )
                selected = options.iloc[0].to_dict()
                used.add(str(selected["patch_id"]))
                rows.append({
                    "slot_key": slot_key, "wsi_id": wsi_id, "patient_id": str(asset.patient_id),
                    "role": str(fixed_row.role), "stratum": stratum, "stratum_ordinal": ordinal,
                    "image_available": True, "empty_reason": None, **selected,
                })
        control = joined.loc[~joined.patch_id.astype(str).isin(used)].copy()
        control["selection_hash"] = control.patch_id.astype(str).map(
            lambda value: _hash_text(c.PANEL_SEED, value)
        )
        control = control.sort_values(["selection_hash", "patch_id"], kind="stable")
        for ordinal in range(1, 4):
            stratum = STRATA[3]
            slot_key = f"{wsi_id}|{stratum}|{ordinal}"
            if ordinal > len(control):
                rows.append({
                    "slot_key": slot_key, "wsi_id": wsi_id, "patient_id": str(asset.patient_id),
                    "role": str(fixed_row.role), "stratum": stratum, "stratum_ordinal": ordinal,
                    "image_available": False, "empty_reason": "fewer_than_three_unused_valid_patches",
                })
                continue
            selected = control.iloc[ordinal - 1].to_dict()
            rows.append({
                "slot_key": slot_key, "wsi_id": wsi_id, "patient_id": str(asset.patient_id),
                "role": str(fixed_row.role), "stratum": stratum, "stratum_ordinal": ordinal,
                "image_available": True, "empty_reason": None, **selected,
            })
    selection = pd.DataFrame(rows)
    if len(selection) != 72 or selection.slot_key.duplicated().any():
        raise RuntimeError("panel selection is not exactly 72 fixed unique slots")
    selection["blind_order_hash"] = selection.slot_key.map(lambda value: _hash_text(c.BLIND_ORDER_SEED, value))
    order = selection.sort_values(["blind_order_hash", "slot_key"], kind="stable").index.tolist()
    panel_ids = {index: f"panel_{position:03d}" for position, index in enumerate(order, start=1)}
    selection["panel_id"] = [panel_ids[index] for index in selection.index]
    selection["selection_sha256"] = selection.apply(
        lambda row: c.sha256_bytes(json.dumps({
            "slot_key": row.slot_key, "patch_id": None if pd.isna(row.get("patch_id")) else row.get("patch_id"),
            "local_key": None if pd.isna(row.get("local_key")) else row.get("local_key"),
            "global_state_id": None if pd.isna(row.get("global_state_id")) else int(row.get("global_state_id")),
            "readbox": [row.get("core_read_x0_level0_px"), row.get("core_read_y0_level0_px"),
                        row.get("core_read_width_level0_px"), row.get("core_read_height_level0_px")],
        }, sort_keys=True, default=str).encode("utf-8")), axis=1,
    )
    selection_path = c.MANIFEST / "panel_selection_manifest.tsv"
    c.write_tsv_new(selection_path, selection.sort_values("panel_id", kind="stable"))
    locked_inputs = {
        str(path.relative_to(c.ROOT)): c.sha256_file(path) for path in (
            c.HISTORICAL_MANIFEST / "fixed_spatial_check_wsi.tsv",
            c.HISTORICAL_MANIFEST / "local_asset_manifest.parquet",
            baseline_dir / "global_centers_PCA32.float64.npy",
            baseline_dir / "local_to_global.parquet",
            baseline_dir / "training_state_support.tsv",
        )
    }
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2E.pathology_panel.1.0.0",
        "registration_id": "v16_2e_pathology_panel_v1", "created_at": c.now(), "run_id": c.RUN_ID,
        "status": "locked_before_panel_pixels_and_new_comparison_results",
        "cohort_registration_sha256": c.sha256_file(COHORT_REGISTRATION),
        "selection_baseline": {"P": 20, "pca_dimension": 32, "G": 40, "seed": 11},
        "fixed_wsi_ids": expected, "slots_per_WSI": 12, "slot_count": 72,
        "real_image_slots": int(selection.image_available.astype(bool).sum()),
        "empty_slots": int((~selection.image_available.astype(bool)).sum()),
        "strata": list(STRATA), "slots_per_stratum": 3,
        "selection_seed": c.PANEL_SEED, "blind_order_seed": c.BLIND_ORDER_SEED,
        "panel_selection_manifest": str(selection_path.relative_to(c.ROOT)),
        "panel_selection_manifest_sha256": c.sha256_file(selection_path),
        "locked_baseline_inputs_sha256": locked_inputs,
        "comparison_outputs_existing_at_lock": list(c.RESULT.glob("comparison/**/*")),
        "panel_pixels_read_before_lock": 0, "appearance_used_for_selection": False,
        "code_sha256": c.code_hashes(),
    }
    if registration["comparison_outputs_existing_at_lock"]:
        raise RuntimeError("new comparison output existed before panel lock")
    registration["comparison_outputs_existing_at_lock"] = []
    c.write_yaml_new(PANEL_REGISTRATION, registration)
    return registration


def _read_core(slide: Any, row: Any) -> np.ndarray:
    box = base.ReadBox(
        int(row.core_read_x0_level0_px), int(row.core_read_y0_level0_px),
        int(row.core_read_width_level0_px), int(row.core_read_height_level0_px),
        float(row.center_x_level0_px), float(row.center_y_level0_px),
        float(row.center_x_um), float(row.center_y_um), True,
    )
    return base._read_box_rgb(slide, box)


def render_panel() -> dict[str, Any]:
    """Read the frozen real 112-um cores and build the blinded review package."""
    summary_path = c.RESULT / "pathology_panel/panel_summary.json"
    if summary_path.exists():
        return c.load_json(summary_path)
    registration = c.load_yaml(PANEL_REGISTRATION)
    selection_path = c.ROOT / registration["panel_selection_manifest"]
    if c.sha256_file(selection_path) != registration["panel_selection_manifest_sha256"]:
        raise RuntimeError("panel selection changed after lock")
    selection = pd.read_csv(selection_path, sep="\t").sort_values("panel_id", kind="stable")
    fixed_inputs = pd.read_csv(c.MANIFEST / "frozen_frontend_inputs.tsv", sep="\t").set_index("wsi_id")
    image_root = c.ARTIFACT / "pathology_blind_review_package/images"
    image_root.mkdir(parents=True, exist_ok=True)
    render_rows = []
    import openslide

    for wsi_id, group in selection.groupby("wsi_id", sort=False):
        path = Path(fixed_inputs.loc[wsi_id].wsi_path)
        with openslide.OpenSlide(str(path)) as slide:
            for row in group.itertuples(index=False):
                output = image_root / f"{row.panel_id}.png"
                if _truth(row.image_available):
                    rgb = _read_core(slide, row)
                    original = Image.fromarray(rgb, mode="RGB")
                    annotated = original.copy()
                    draw = ImageDraw.Draw(annotated)
                    draw.rectangle((0, 0, 106, 18), fill=(255, 255, 255))
                    draw.text((3, 3), str(row.panel_id), fill=(0, 0, 0))
                    # 20 um at 0.5 um/px = 40 pixels; keep label neutral to source/model.
                    draw.rectangle((174, 204, 216, 216), fill=(255, 255, 255))
                    draw.line((176, 210, 216, 210), fill=(0, 0, 0), width=3)
                    draw.text((174, 192), "20 um", fill=(0, 0, 0))
                    annotated.save(output)
                    original_path = c.RESULT / "pathology_panel/source_cores" / f"{row.panel_id}.png"
                    original_path.parent.mkdir(parents=True, exist_ok=True)
                    original.save(original_path)
                    available = True
                    source_sha = c.sha256_file(original_path)
                else:
                    placeholder = Image.new("RGB", (224, 224), (238, 238, 238))
                    draw = ImageDraw.Draw(placeholder)
                    draw.text((8, 8), str(row.panel_id), fill=(0, 0, 0))
                    draw.text((42, 108), "image unavailable", fill=(80, 80, 80))
                    placeholder.save(output)
                    available = False
                    source_sha = None
                render_rows.append({
                    "panel_id": str(row.panel_id), "image_available": available,
                    "blind_image_path": str(output.relative_to(c.ROOT)),
                    "blind_image_sha256": c.sha256_file(output), "source_core_sha256": source_sha,
                })
    render = pd.DataFrame(render_rows).sort_values("panel_id", kind="stable")
    panel_dir = c.RESULT / "pathology_panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    c.write_tsv_new(panel_dir / "panel_render_manifest.tsv", render)
    key_columns = [
        "panel_id", "slot_key", "wsi_id", "patient_id", "role", "stratum", "stratum_ordinal",
        "image_available", "empty_reason", "patch_id", "center_x_um", "center_y_um",
        "center_x_level0_px", "center_y_level0_px",
        "native_mpp_x", "native_mpp_y", "core_read_x0_level0_px", "core_read_y0_level0_px",
        "core_read_width_level0_px", "core_read_height_level0_px", "local_key", "local_id",
        "global_state_id", "distance_to_local_center", "distance_to_global_center", "selection_sha256",
    ]
    key = selection[[column for column in key_columns if column in selection.columns]].merge(
        render, on=["panel_id", "image_available"], how="left", validate="one_to_one"
    )
    c.write_tsv_new(panel_dir / "panel_unblinding_key.tsv", key)
    blind = render[["panel_id", "image_available", "blind_image_path", "blind_image_sha256"]].copy()
    c.write_tsv_new(c.ARTIFACT / "pathology_blind_review_package/blind_manifest.tsv", blind)
    score_columns = [
        "panel_id", "reviewer_id", "review_date", "tissue_category_identifiable",
        "tissue_category", "tissue_description", "stain_darkness", "color_cast",
        "blur", "fold", "background", "scan_artifact", "necrosis", "mucin",
        "interpretability", "uncertainty_notes",
    ]
    scores = pd.DataFrame({column: [""] * len(blind) for column in score_columns})
    scores["panel_id"] = blind.panel_id.tolist()
    c.write_tsv_new(c.ARTIFACT / "pathology_blind_review_package/blank_scoring_table.tsv", scores)
    instructions = """# V16-2E blinded H&E descriptive review\n\nReview each neutral panel ID without access to the unblinding key. Record a reviewer ID and date, whether a tissue category is identifiable, a concise tissue description, stain darkness/color cast, blur/fold/background/scan artifact, necrosis, mucin, interpretability, and uncertainty. Necrosis and mucin are biological observations and are not automatically technical artifacts. Do not rename, remove, or replace images. Blank gray panels are frozen unavailable slots and should remain unscored.\n"""
    instruction_path = c.ARTIFACT / "pathology_blind_review_package/README.md"
    with instruction_path.open("x", encoding="utf-8") as handle:
        handle.write(instructions)
    cards = []
    for row in blind.itertuples(index=False):
        cards.append(
            f'<figure><a href="images/{html.escape(Path(row.blind_image_path).name)}" target="_blank">'
            f'<img src="images/{html.escape(Path(row.blind_image_path).name)}" width="224" height="224"></a>'
            f'<figcaption>{html.escape(row.panel_id)}</figcaption></figure>'
        )
    page = """<!doctype html><html><head><meta charset="utf-8"><title>V16-2E blinded H&amp;E panel</title>
<style>body{font-family:sans-serif}main{display:grid;grid-template-columns:repeat(6,224px);gap:18px}figure{margin:0}figcaption{text-align:center}</style>
</head><body><h1>Blinded H&amp;E descriptive review</h1><main>""" + "".join(cards) + "</main></body></html>\n"
    html_path = c.ARTIFACT / "pathology_blind_review_package/index.html"
    with html_path.open("x", encoding="utf-8") as handle:
        handle.write(page)
    thumbnails = [Image.open(c.ROOT / row.blind_image_path).convert("RGB") for row in blind.itertuples(index=False)]
    mosaic = Image.new("RGB", (6 * 224, 12 * 224), (255, 255, 255))
    for index, image in enumerate(thumbnails):
        mosaic.paste(image, ((index % 6) * 224, (index // 6) * 224))
    mosaic_path = c.ARTIFACT / "pathology_blind_review_package/blinded_mosaic.png"
    mosaic.save(mosaic_path)
    summary = {
        "schema_version": "contextmotifsurv.v16.V16_2E.pathology_panel_result.1.0.0",
        "run_id": c.RUN_ID, "status": "panel_preparation_complete",
        "fixed_slot_count": 72, "real_HE_image_count": int(render.image_available.sum()),
        "empty_slot_count": int((~render.image_available).sum()),
        "core_um": 112, "scale_bar_um": 20,
        "panel_preparation_complete": True, "manual_review_status": "pending_external_review",
        "pathology_validation_complete": False, "reviewer_count": 0,
        "blind_package": str((c.ARTIFACT / "pathology_blind_review_package").relative_to(c.ROOT)),
        "blind_manifest_sha256": c.sha256_file(c.ARTIFACT / "pathology_blind_review_package/blind_manifest.tsv"),
        "blank_scoring_table_sha256": c.sha256_file(c.ARTIFACT / "pathology_blind_review_package/blank_scoring_table.tsv"),
        "unblinding_key_sha256": c.sha256_file(panel_dir / "panel_unblinding_key.tsv"),
        "mosaic_sha256": c.sha256_file(mosaic_path), "html_sha256": c.sha256_file(html_path),
        "external_messages_sent": 0,
    }
    c.write_json_new(summary_path, summary)
    return summary
