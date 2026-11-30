"""Outcome-blind cohort screening, nested membership freeze, and cache audit."""
from __future__ import annotations

import math
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_2e import common as c

ALLOWED_METADATA_COLUMNS = (
    "patient_id", "tss", "slide_id", "file_id", "relative_path", "file_name",
    "local_present", "local_file_size_bytes", "gdc_file_size_bytes", "gdc_md5",
    "experimental_strategy", "native_mpp_x", "native_mpp_y", "mpp_source",
    "mpp_status", "level0_width_px", "level0_height_px", "level_count",
    "openslide_vendor", "specimen_type", "is_ffpe", "preservation_method",
    "header_error", "mpp_resolution_status", "mpp_resolution_evidence",
    "primary_mpp_disposition",
)

COHORT_REGISTRATION = c.ROOT / "protocol/registrations/v16_2e_cohort_frontend_v1.yaml"


def role_records(path: Path) -> list[dict[str, Any]]:
    records = c.load_yaml(path).get("records")
    if not isinstance(records, list):
        raise ValueError(f"role records missing: {path}")
    return records


def _metadata_reasons(row: Any) -> list[str]:
    reasons: list[str] = []
    if not bool(row.local_present):
        reasons.append("local_file_absent")
    if str(row.experimental_strategy) != "Diagnostic Slide":
        reasons.append("not_diagnostic_slide")
    if str(row.specimen_type) != "Primary Tumor":
        reasons.append("not_primary_tumor")
    if not bool(row.is_ffpe):
        reasons.append("not_FFPE")
    for name in ("native_mpp_x", "native_mpp_y"):
        value = getattr(row, name)
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            reasons.append(f"{name}_not_trusted_numeric")
    if not str(row.mpp_source or "").strip() or not str(row.mpp_resolution_evidence or "").strip():
        reasons.append("mpp_evidence_missing")
    return reasons


def _header_record(row: Any) -> dict[str, Any]:
    """Read only the non-sequestered slide header; never read image pixels."""
    import openslide

    path = c.INPUT_ROOT / str(row.relative_path)
    record: dict[str, Any] = {
        "patient_id": str(row.patient_id), "slide_id": str(row.slide_id),
        "relative_path": str(row.relative_path), "wsi_path": str(path),
        "metadata_size_bytes": None if pd.isna(row.local_file_size_bytes) else int(row.local_file_size_bytes),
        "header_status": "failed", "header_failure_reason": None,
    }
    try:
        stat = path.stat()
        with openslide.OpenSlide(str(path)) as slide:
            props = slide.properties
            mpp_x = float(props[openslide.PROPERTY_NAME_MPP_X])
            mpp_y = float(props[openslide.PROPERTY_NAME_MPP_Y])
            width, height = map(int, slide.dimensions)
            levels = int(slide.level_count)
            vendor = str(props.get(openslide.PROPERTY_NAME_VENDOR, ""))
        mismatches: list[str] = []
        if record["metadata_size_bytes"] != stat.st_size:
            mismatches.append("file_size_mismatch")
        if not math.isclose(mpp_x, float(row.native_mpp_x), rel_tol=0.0, abs_tol=1e-9):
            mismatches.append("mpp_x_mismatch")
        if not math.isclose(mpp_y, float(row.native_mpp_y), rel_tol=0.0, abs_tol=1e-9):
            mismatches.append("mpp_y_mismatch")
        if int(row.level0_width_px) != width or int(row.level0_height_px) != height:
            mismatches.append("level0_dimensions_mismatch")
        if int(row.level_count) != levels:
            mismatches.append("level_count_mismatch")
        record.update({
            "observed_size_bytes": int(stat.st_size), "observed_mpp_x": mpp_x,
            "observed_mpp_y": mpp_y, "observed_level0_width_px": width,
            "observed_level0_height_px": height, "observed_level_count": levels,
            "observed_vendor": vendor,
            "header_status": "eligible" if not mismatches else "failed",
            "header_failure_reason": "|".join(mismatches) if mismatches else None,
        })
    except Exception as error:
        record["header_failure_reason"] = f"{type(error).__name__}:{error}"
    return record


def _snapshot_inputs() -> None:
    source = c.PROVENANCE / "pre_execution_inputs"
    code = c.PROVENANCE / "code_snapshot_v1"
    source.mkdir(parents=True, exist_ok=True)
    code.mkdir(parents=True, exist_ok=True)
    inputs = [
        c.METADATA_SOURCE, c.TRAINING_SOURCE, c.REFERENCE_SOURCE, c.CONFIRMATION_SOURCE,
        c.ROOT / "AGENTS.md", c.ROOT / "README.md", c.ROOT / "PROJECT_STATUS.md",
        c.ROOT / "ROADMAP.md", c.ROOT / "DECISIONS.md", c.ROOT / "configs/route.yaml",
        c.ROOT / "protocol/STATUS.yaml", c.ROOT / "protocol/ACTIVE_WORK_ORDER.yaml",
        c.ROOT / "protocol/GATES.md", c.ROOT / "protocol/H0_CHECKLIST.md",
        c.ROOT / "protocol/CHANGELOG.md", c.ROOT / "protocol/RUN_LEDGER.tsv",
        c.ROOT / "protocol/OPEN_ITEMS.yaml",
        c.ROOT / "protocol/V16_2E_EXECUTION_WORK_ORDER.md",
        c.ROOT / "protocol/AMENDMENT_EXPANSION_PCA_COMPARISON_V1.md",
        c.ROOT / "configs/stages/v16_2e_expansion_pca_panel_v1.yaml",
        c.ROOT / "configs/stages/v16_2_execution_v1.yaml",
        c.ROOT / "configs/tissue_method_single_patch_v2.yaml",
        c.ROOT / "configs/audit_contract_single_patch_v2.yaml",
        c.ROOT / "configs/execution_resources_v2.yaml",
        c.ROOT / "manifests/role_sources.yaml",
        c.ROOT / "protocol/registrations/v16_2e_controller_dispatch_v1.yaml",
        c.ROOT / "provenance/controller_dispatch_v16_2e_v1/dispatch.json",
    ]
    for path in inputs:
        name = f"{c.sha256_file(path)}_{path.name}"
        target = source / name
        if not target.exists():
            shutil.copy2(path, target)
    for path in c.code_paths():
        target = code / path.relative_to(c.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)


def _nested_order(selected_dev: pd.DataFrame, original_records: list[dict[str, Any]]) -> pd.DataFrame:
    original_ids = [str(row["patient_id"]) for row in original_records]
    selected_by_patient = selected_dev.set_index("patient_id", drop=False)
    if set(original_ids).difference(selected_by_patient.index):
        raise RuntimeError("one or more original 20 training patients failed fixed eligibility")
    if len(original_ids) != 20 or len(set(original_ids)) != 20:
        raise RuntimeError("original training role is not 20 unique patients")
    ordered = list(original_ids)
    current = Counter(str(selected_by_patient.loc[patient].tss) for patient in ordered)
    remaining: dict[str, list[str]] = {}
    for item in selected_dev.loc[~selected_dev.patient_id.isin(original_ids)].itertuples(index=False):
        remaining.setdefault(str(item.tss), []).append(str(item.patient_id))
    for tss in remaining:
        remaining[tss].sort(key=lambda patient: (c.stable_hash("patient", patient), patient.encode("utf-8")))
    while remaining:
        possible = [tss for tss, patients in remaining.items() if patients]
        chosen_tss = min(possible, key=lambda tss: (
            current[tss], c.stable_hash("tss", tss), tss.encode("utf-8")
        ))
        patient = remaining[chosen_tss].pop(0)
        if not remaining[chosen_tss]:
            del remaining[chosen_tss]
        ordered.append(patient)
        current[chosen_tss] += 1
    if len(ordered) != len(selected_dev) or len(set(ordered)) != len(ordered):
        raise RuntimeError("nested ordering did not cover the development cohort exactly once")
    rows = []
    for index, patient in enumerate(ordered, start=1):
        source = selected_by_patient.loc[patient]
        membership = "training20" if index <= 20 else (
            "training60_addition" if index <= 60 else (
                "training100_addition" if index <= 100 else "development_cache_only"
            )
        )
        rows.append({
            "development_order": index, "patient_id": patient, "tss": str(source.tss),
            "wsi_id": str(source.slide_id), "relative_path": str(source.relative_path),
            "membership": membership, "in_training20": index <= 20,
            "in_training60": index <= 60, "in_training100": index <= 100,
            "shared_fit_authorized": index <= 100,
            "patient_order_hash": c.stable_hash("patient", patient),
            "tss_tie_hash": c.stable_hash("tss", str(source.tss)),
        })
    return pd.DataFrame(rows)


def _hash_selected_inputs(selected: pd.DataFrame) -> pd.DataFrame:
    checkpoint = c.WORK / "input_content_hashes"
    checkpoint.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in selected.sort_values(["role", "patient_id", "slide_id"], kind="stable").itertuples(index=False):
        path = Path(item.wsi_path)
        cache_path = checkpoint / f"{item.slide_id}.json"
        stat = path.stat()
        cached = c.load_json(cache_path) if cache_path.exists() else None
        if cached and cached.get("size_bytes") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
            digest = str(cached["sha256"])
        else:
            digest = c.sha256_file(path)
            record = {"path": str(path), "size_bytes": stat.st_size,
                      "mtime_ns": stat.st_mtime_ns, "sha256": digest}
            if cache_path.exists():
                cache_path.unlink()
            c.write_json_new(cache_path, record)
        rows.append({
            "patient_id": str(item.patient_id), "wsi_id": str(item.slide_id),
            "role": str(item.role), "relative_path": str(item.relative_path),
            "wsi_path": str(path), "size_bytes": int(stat.st_size),
            "mtime_ns_at_freeze": int(stat.st_mtime_ns), "wsi_content_sha256": digest,
            "mpp_x": float(item.observed_mpp_x), "mpp_y": float(item.observed_mpp_y),
            "level0_width_px": int(item.observed_level0_width_px),
            "level0_height_px": int(item.observed_level0_height_px),
            "level_count": int(item.observed_level_count), "openslide_vendor": str(item.observed_vendor),
            "development_order": None if pd.isna(item.development_order) else int(item.development_order),
            "membership": str(item.membership), "read_only_reuse_expected": bool(item.read_only_reuse_expected),
        })
    return pd.DataFrame(rows)


def prepare_cohort() -> dict[str, Any]:
    """Freeze E0 cohort and every selected input content identity before production."""
    c.ensure_roots()
    if COHORT_REGISTRATION.exists():
        registration = c.load_yaml(COHORT_REGISTRATION)
        if registration.get("status") != "locked_before_any_V16_2E_pixel_or_model_result":
            raise RuntimeError("invalid existing V16-2E cohort registration")
        return registration
    dispatch = c.load_yaml(c.ROOT / "protocol/registrations/v16_2e_controller_dispatch_v1.yaml")
    for relative, expected in dispatch["locked_files_sha256"].items():
        if c.sha256_file(c.ROOT / relative) != expected:
            raise RuntimeError(f"dispatch-locked file changed: {relative}")
    source_expected = dispatch["source_files_sha256"]
    for path in (c.METADATA_SOURCE, c.TRAINING_SOURCE, c.REFERENCE_SOURCE, c.CONFIRMATION_SOURCE):
        if c.sha256_file(path) != source_expected[str(path)]:
            raise RuntimeError(f"role/metadata source changed: {path}")
    _snapshot_inputs()
    original = role_records(c.TRAINING_SOURCE)
    reference = role_records(c.REFERENCE_SOURCE)
    confirmation = role_records(c.CONFIRMATION_SOURCE)
    original_ids = {str(row["patient_id"]) for row in original}
    reference_ids = {str(row["patient_id"]) for row in reference}
    confirmation_ids = {str(row["patient_id"]) for row in confirmation}
    if len(original_ids) != 20 or len(reference_ids) != 6 or len(confirmation_ids) != 6:
        raise RuntimeError("fixed role patient counts changed")
    if original_ids & reference_ids or original_ids & confirmation_ids or reference_ids & confirmation_ids:
        raise RuntimeError("fixed patient roles overlap")
    metadata = pd.read_parquet(c.METADATA_SOURCE, columns=list(ALLOWED_METADATA_COLUMNS))
    if len(metadata) != 442 or metadata.patient_id.nunique() != 416:
        raise RuntimeError("metadata source population changed")
    screen_rows = []
    header_candidates = []
    for row in metadata.sort_values(["patient_id", "slide_id", "relative_path"], kind="stable").itertuples(index=False):
        reasons = _metadata_reasons(row)
        patient = str(row.patient_id)
        role = "development_candidate"
        if patient in reference_ids:
            role = "old_reference_excluded_from_development"
        elif patient in confirmation_ids:
            role = "confirmation_sequestered_all_WSI"
        screen_rows.append({
            "patient_id": patient, "tss": str(row.tss) if str(row.tss) else "UNKNOWN",
            "slide_id": str(row.slide_id), "file_id": str(row.file_id),
            "relative_path": str(row.relative_path), "role_screen": role,
            "metadata_eligible": not reasons, "metadata_exclusion_reasons": "|".join(reasons),
            "header_checked": False, "header_status": "not_checked_role_or_metadata_excluded",
            "header_failure_reason": None,
        })
        if role == "development_candidate" and not reasons:
            header_candidates.append(row)
    header_rows = [_header_record(row) for row in header_candidates]
    header = pd.DataFrame(header_rows)
    header_lookup = {str(row.slide_id): row for row in header.itertuples(index=False)}
    for row in screen_rows:
        observed = header_lookup.get(row["slide_id"])
        if observed is not None:
            row["header_checked"] = True
            row["header_status"] = observed.header_status
            row["header_failure_reason"] = observed.header_failure_reason
    screening = pd.DataFrame(screen_rows)
    header_eligible = header.loc[header.header_status == "eligible"].copy()
    meta_by_slide = metadata.set_index("slide_id", drop=False)
    eligible_rows = []
    for item in header_eligible.itertuples(index=False):
        source = meta_by_slide.loc[item.slide_id]
        eligible_rows.append({**source.to_dict(), **item._asdict()})
    eligible = pd.DataFrame(eligible_rows)
    fixed_training = {str(row["patient_id"]): str(row["slide_id"]) for row in original}
    selected_rows = []
    for patient, group in eligible.groupby("patient_id", sort=False):
        group = group.sort_values(["slide_id", "relative_path"], kind="stable")
        if patient in fixed_training:
            chosen = group.loc[group.slide_id == fixed_training[patient]]
            if len(chosen) != 1:
                raise RuntimeError(f"fixed original training WSI not header-eligible: {patient}")
            item = chosen.iloc[0]
            rule = "fixed_original_training_WSI_unchanged"
        else:
            item = group.iloc[0]
            rule = "first_UTF8_slide_id_then_relative_path_among_header_eligible"
        record = item.to_dict()
        record["selection_rule"] = rule
        selected_rows.append(record)
    selected_dev = pd.DataFrame(selected_rows)
    nested = _nested_order(selected_dev, original)
    nested_lookup = nested.set_index("patient_id")
    selected_dev["development_order"] = selected_dev.patient_id.map(nested_lookup.development_order)
    selected_dev["membership"] = selected_dev.patient_id.map(nested_lookup.membership)
    selected_dev["role"] = "development"
    selected_dev["read_only_reuse_expected"] = selected_dev.patient_id.isin(original_ids)
    reference_rows = []
    historical_inputs = pd.read_csv(
        c.HISTORICAL_MANIFEST / "fixed_20_training_6_reference_wsi.tsv", sep="\t"
    )
    hist_by_id = historical_inputs.set_index("wsi_id")
    for source in reference:
        wsi = str(source["slide_id"])
        if wsi not in hist_by_id.index:
            raise RuntimeError(f"fixed reference WSI absent from accepted V16-2 inputs: {wsi}")
        old = hist_by_id.loc[wsi]
        reference_rows.append({
            "patient_id": str(source["patient_id"]), "tss": str(source.get("tss", "UNKNOWN")),
            "slide_id": wsi, "relative_path": str(source["relative_path"]),
            "wsi_path": str(old.wsi_path), "observed_mpp_x": float(old.mpp_x),
            "observed_mpp_y": float(old.mpp_y), "observed_level0_width_px": int(source["level0_width_px"]),
            "observed_level0_height_px": int(source["level0_height_px"]),
            "observed_level_count": int(meta_by_slide.loc[wsi].level_count),
            "observed_vendor": str(source["openslide_vendor"]), "development_order": np.nan,
            "membership": "old_reference_shared_fit_forbidden", "role": "old_reference",
            "read_only_reuse_expected": True,
        })
    selected_for_frontend = pd.concat([selected_dev, pd.DataFrame(reference_rows)], ignore_index=True, sort=False)
    frozen_inputs = _hash_selected_inputs(selected_for_frontend)
    # Recheck all accepted historical raw content identities, including the six references.
    old_sha = hist_by_id.wsi_content_sha256.to_dict()
    for item in frozen_inputs.loc[frozen_inputs.read_only_reuse_expected].itertuples(index=False):
        if old_sha[str(item.wsi_id)] != str(item.wsi_content_sha256):
            raise RuntimeError(f"accepted raw WSI content identity changed: {item.wsi_id}")
    c.write_tsv_new(c.MANIFEST / "cohort_slide_screening.tsv", screening)
    c.write_tsv_new(c.MANIFEST / "header_verification.tsv", header)
    c.write_tsv_new(c.MANIFEST / "development_patient_order.tsv", nested)
    c.write_tsv_new(c.MANIFEST / "frozen_frontend_inputs.tsv", frozen_inputs)
    for size in c.TRAINING_SIZES:
        c.write_tsv_new(c.MANIFEST / f"training_{size}_ordered.tsv", nested.iloc[:size].copy())
    chosen_pairs = set(zip(selected_dev.patient_id.astype(str), selected_dev.slide_id.astype(str)))
    unselected = eligible.loc[
        ~eligible.apply(lambda row: (str(row.patient_id), str(row.slide_id)) in chosen_pairs, axis=1)
    ].copy()
    if len(unselected):
        unselected["reason"] = "other_header_eligible_WSI_not_selected_one_WSI_per_patient"
    c.write_tsv_new(c.MANIFEST / "unselected_eligible_development_slides.tsv", unselected)
    patient_exclusions = screening.loc[
        (screening.role_screen != "development_candidate") |
        (~screening.metadata_eligible) | (screening.header_status == "failed")
    ].copy()
    c.write_tsv_new(c.MANIFEST / "cohort_exclusions.tsv", patient_exclusions)
    composition = []
    for size in c.TRAINING_SIZES:
        prefix = nested.iloc[:size]
        for tss, count in prefix.groupby("tss").size().items():
            composition.append({"P": size, "tss": tss, "patients": int(count)})
    c.write_tsv_new(c.MANIFEST / "training_TSS_composition.tsv", pd.DataFrame(composition))
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2E.cohort_frontend.1.0.0",
        "registration_id": "v16_2e_cohort_frontend_v1", "created_at": c.now(),
        "run_id": c.RUN_ID, "status": "locked_before_any_V16_2E_pixel_or_model_result",
        "metadata_projection": list(ALLOWED_METADATA_COLUMNS),
        "metadata_rows": len(metadata), "metadata_patients": int(metadata.patient_id.nunique()),
        "metadata_eligible_slides_pre_role": int(sum(not _metadata_reasons(row) for row in metadata.itertuples(index=False))),
        "metadata_eligible_patients_pre_role": int(metadata.loc[
            [not _metadata_reasons(row) for row in metadata.itertuples(index=False)], "patient_id"
        ].nunique()),
        "header_checked_nonsequestered_candidate_slides": len(header),
        "header_eligible_nonsequestered_candidate_slides": len(header_eligible),
        "eligible_development_patients": len(nested),
        "frontend_denominator_WSI": len(frozen_inputs), "reference_cache_rows": 6,
        "new_frontend_planned": int((~frozen_inputs.read_only_reuse_expected).sum()),
        "reused_frontend_planned": int(frozen_inputs.read_only_reuse_expected.sum()),
        "original_training_patient_ids": [str(row["patient_id"]) for row in original],
        "reference_patient_ids": sorted(reference_ids), "confirmation_patient_ids": sorted(confirmation_ids),
        "confirmation_all_WSI_excluded_count": int(screening.loc[
            screening.patient_id.isin(confirmation_ids)
        ].shape[0]),
        "other_explicit_external_or_sequestered_sources_found": [],
        "nested": {
            str(size): {
                "ordered_hash": c.ordered_identity_hash(nested.iloc[:size].patient_id.astype(str)),
                "set_hash": c.set_identity_hash(nested.iloc[:size].patient_id.astype(str)),
                "manifest": f"manifests/{c.RUN_ID}/training_{size}_ordered.tsv",
                "manifest_sha256": c.sha256_file(c.MANIFEST / f"training_{size}_ordered.tsv"),
            } for size in c.TRAINING_SIZES
        },
        "full_development_ordered_hash": c.ordered_identity_hash(nested.patient_id.astype(str)),
        "full_development_set_hash": c.set_identity_hash(nested.patient_id.astype(str)),
        "frozen_frontend_inputs": f"manifests/{c.RUN_ID}/frozen_frontend_inputs.tsv",
        "frozen_frontend_inputs_sha256": c.sha256_file(c.MANIFEST / "frozen_frontend_inputs.tsv"),
        "source_sha256": {str(path): c.sha256_file(path) for path in (
            c.METADATA_SOURCE, c.TRAINING_SOURCE, c.REFERENCE_SOURCE, c.CONFIRMATION_SOURCE
        )},
        "code_sha256": c.code_hashes(),
        "forbidden_information_read": [],
        "confirmation_pixels_or_headers_read": 0,
        "all_pool_shared_fit_authorized": False,
        "selected_G": None, "analysis_authorized": False,
    }
    c.write_yaml_new(COHORT_REGISTRATION, registration)
    return registration


def audit_reused_26() -> dict[str, Any]:
    """Recompute immutable file hashes and structural checks for all 26 accepted assets."""
    output = c.MANIFEST / "reused_26_asset_audit.json"
    if output.exists():
        return c.load_json(output)
    registration = c.load_yaml(COHORT_REGISTRATION)
    frozen = pd.read_csv(c.MANIFEST / "frozen_frontend_inputs.tsv", sep="\t")
    historical = pd.read_parquet(c.HISTORICAL_MANIFEST / "local_asset_manifest.parquet")
    accepted_ids = set(frozen.loc[c.boolean_series(frozen.read_only_reuse_expected), "wsi_id"].astype(str))
    if len(historical) != 26 or accepted_ids != set(historical.wsi_id.astype(str)):
        raise RuntimeError("accepted 26 WSI reuse identity mismatch")
    upstream = c.load_json(c.ROOT / "logs/v16_2_global_tissue_development_v1/independent_verification.json")
    if upstream.get("status") != "passed" or upstream.get("failed_count") != 0:
        raise RuntimeError("upstream accepted V16-2 receipt is not passing")
    rows = []
    for asset in historical.sort_values(["role", "patient_id", "wsi_id"], kind="stable").itertuples(index=False):
        paths = {
            "acquisition_manifest": Path(asset.acquisition_manifest_path),
            "feature_mapping": Path(asset.feature_mapping_path),
            "descriptor": Path(asset.descriptor_path),
            "cluster_summary": Path(asset.cluster_summary_path),
            "patch_local_mapping": Path(asset.patch_local_mapping_path),
        }
        checks = {
            key: c.sha256_file(path) == str(getattr(asset, f"{key}_sha256"))
            for key, path in paths.items()
        }
        descriptor = np.load(paths["descriptor"], mmap_mode="r", allow_pickle=False)
        clusters = pd.read_csv(paths["cluster_summary"], sep="\t")
        patches = pd.read_parquet(paths["patch_local_mapping"], columns=["patch_id", "local_id"])
        structural = (
            descriptor.shape == (50, 3072) and clusters.local_id.tolist() == list(range(50))
            and len(patches) == int(asset.valid_positions) and not patches.patch_id.duplicated().any()
            and set(patches.local_id.astype(int)) == set(range(50))
        )
        rows.append({
            "patient_id": str(asset.patient_id), "wsi_id": str(asset.wsi_id),
            "role": str(asset.role), "source_run_id": str(asset.source_run_id),
            "all_recorded_file_hashes_match": all(checks.values()),
            "structural_contract_passed": bool(structural),
            "descriptor_shape": "50x3072", "valid_positions": int(asset.valid_positions),
            **{f"{key}_sha256_match": value for key, value in checks.items()},
        })
    frame = pd.DataFrame(rows)
    c.write_tsv_new(c.MANIFEST / "reused_26_asset_audit.tsv", frame)
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.reuse_audit.1.0.0",
        "run_id": c.RUN_ID, "status": "passed" if (
            frame.all_recorded_file_hashes_match.all() and frame.structural_contract_passed.all()
        ) else "failed",
        "accepted_asset_count": len(frame), "recomputed_file_hash_count": len(frame) * 5,
        "full_frontend_recomputations": 0, "upstream_independent_check_count": upstream.get("check_count"),
        "cohort_registration_sha256": c.sha256_file(COHORT_REGISTRATION),
        "audit_table_sha256": c.sha256_file(c.MANIFEST / "reused_26_asset_audit.tsv"),
        "code_sha256_at_cohort_lock": registration["code_sha256"],
    }
    if result["status"] != "passed":
        raise RuntimeError("one or more accepted V16-2 assets failed immutable reuse audit")
    c.write_json_new(output, result)
    return result
