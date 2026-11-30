"""Bound cache-only inputs for the one authorized frozen-prototype probe.

This module never opens a WSI or invokes a missing-cache acquisition fallback.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
NAMESPACE = "v16_3g_frozen_prototype_patch_assignment_v1"
ASSIGNMENT_ID = "patch_to_frozen_seed11_prototype_probe_v1"
DICTIONARY_ID = "v16_2i_full_P356_seed011"
REPEAT_PATIENTS = ("TCGA-3M-AB47", "TCGA-BR-7703", "TCGA-CD-8524")
VARIANTS = ("dx000_dy056", "dx056_dy000", "dx056_dy056")


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve_path(value, route=ROOT):
    path = Path(value)
    route = Path(route)
    if not path.is_absolute():
        return route / path
    mappings = yaml.safe_load((route / "configs/runtime/paths.migrated.yaml").read_text())["prefix_mappings"]
    for item in sorted(mappings, key=lambda item: -len(Path(item["old"]).parts)):
        try:
            suffix = path.relative_to(item["old"])
        except ValueError:
            continue
        return Path(item["new"]) / suffix
    if path.is_relative_to(route.parents[1]):
        return path
    raise ValueError(f"unmapped absolute dependency: {path}")


def latest_complete(parent):
    for receipt in reversed(sorted(Path(parent).glob("attempt*/attempt.json"))):
        if read_json(receipt).get("status") == "complete":
            return receipt.parent
    raise FileNotFoundError(f"no complete attempt under {parent}")


def frozen_binding(route=ROOT):
    route = Path(route)
    candidate = yaml.safe_load((route / "protocol/DEVELOPMENT_CANDIDATE.yaml").read_text())["development_candidate"]
    if (candidate["candidate_id"], candidate["P"], candidate["G"], candidate["representative_seed"]) != (DICTIONARY_ID, 356, 20, 11):
        raise RuntimeError("sole candidate identity changed")
    shared = resolve_path(candidate["full_shared_assets"], route)
    model = resolve_path(candidate["full_model_assets"], route)
    hashes = candidate["checkpoint_hashes_from_existing_receipts_no_rescan"]
    assets = {
        "mean": (shared / "scaler_mean.float64.npy", "scaler_mean", [1536]),
        "std": (shared / "scaler_std.float64.npy", "scaler_std", [1536]),
        "basis": (shared / "pca_basis_32.float64.npy", "PCA_basis", [32, 1536]),
        "centers": (model / "global_centers_PCA32.float64.npy", "G20_centers_seed11", [20, 32]),
    }
    result = {"dictionary_id": DICTIONARY_ID, "assignment_contract_id": ASSIGNMENT_ID,
              "candidate_contract": str(route / "protocol/DEVELOPMENT_CANDIDATE.yaml"),
              "local_to_global": str(model / "local_to_global.parquet"),
              "descriptor_matrix": str(resolve_path(candidate["descriptor_matrix"], route)),
              "assets": {key: {"path": str(path), "sha256": hashes[hash_key], "shape": shape,
                                 "dtype": "float64"} for key, (path, hash_key, shape) in assets.items()}}
    for item in result["assets"].values():
        if not Path(item["path"]).is_file():
            raise FileNotFoundError(item["path"])
    return result


def build_manifest(route=ROOT):
    """Bind exactly 356 ordered baselines and the nine completed developer shifts.

    Only metadata/receipt reads occur here; array payload validation is streamed
    once during assignment. Returns (manifest, four-asset binding).
    """
    route = Path(route)
    order = pd.read_csv(route / "manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv", sep="\t").sort_values("development_order", kind="stable")
    cohort = pd.read_csv(route / "manifests/v16_3c_tissue_role_v3_v1/cohort_362.tsv", sep="\t", keep_default_na=False)
    tasks = pd.read_csv(route / "manifests/v16_3c_tissue_role_v3_v1/tasks_392.tsv", sep="\t", keep_default_na=False)
    if len(order) != 356 or order.patient_id.nunique() != 356 or order.wsi_id.nunique() != 356:
        raise RuntimeError("fixed development denominator changed")
    selected = order[["development_order", "patient_id", "wsi_id", "tss"]].merge(cohort, on=["patient_id", "wsi_id"], how="left", validate="one_to_one")
    if len(selected) != 356 or not selected.role.eq("training").all():
        raise RuntimeError("baseline role/key mismatch")
    seal = pd.read_csv(route / "manifests/v16_2f_full_development_G20_v1/confirmation_patient_seal.tsv", sep="\t")
    if set(selected.patient_id) & set(seal.patient_id):
        raise RuntimeError("confirmation identity in authorized inputs")
    prior_root = route / "results/v16_3c_tissue_role_v3_v1/tasks"
    frontend = route / "results/v16_3_candidate_validation_v1/frontend"
    output = []
    for baseline in selected.to_dict("records"):
        variants = ("original", *VARIANTS) if baseline["patient_id"] in REPEAT_PATIENTS else ("original",)
        for variant in variants:
            kind = "baseline" if variant == "original" else "shift"
            match = tasks.loc[tasks.kind.eq(kind) & tasks.variant.eq(variant) & tasks.patient_id.eq(baseline["patient_id"]) & tasks.wsi_id.eq(baseline["wsi_id"])]
            if len(match) != 1 or not match.role.eq("training").all() or not match.status.eq("complete").all():
                raise RuntimeError(f"3C task not unique completed training: {baseline['wsi_id']} {variant}")
            task = match.iloc[0].to_dict()
            complete = latest_complete(prior_root / task["task_id"])
            prior = read_json(complete / "task_summary.json")
            if prior["task_id"] != task["task_id"] or prior["result"]["status"] != "complete":
                raise RuntimeError("3C complete receipt identity mismatch")
            for key in ("patient_id", "wsi_id", "kind", "variant", "role"):
                if prior["task"][key] != task[key]:
                    raise RuntimeError(f"3C task receipt mismatch: {key}")
            row = {key: task[key] for key in ("task_id", "kind", "variant", "patient_id", "wsi_id", "role")}
            row.update(development_order=int(baseline["development_order"]), tss=baseline["tss"],
                       initial_geometry=baseline["patient_id"] in REPEAT_PATIENTS,
                       old_v3_complete_attempt=str(complete), old_v3_geometry=str(resolve_path(prior["geometry_dir"], route)))
            for key in ("prepared_dir", "source_dir", "existing_region_dir", "region_dir"):
                row[key] = str(resolve_path(task[key], route)) if task[key] else ""
            support = read_json(Path(row["prepared_dir"]) / "support_preparation.json")
            if kind == "baseline":
                for key in ("feature_mapping_path", "patch_local_mapping_path", "acquisition_manifest_path"):
                    row[key] = str(resolve_path(baseline[key], route))
                row["local_dictionary_version"] = baseline["local_dictionary_version"]
                row["old_state_source"] = "candidate_local_to_global.within_state_id"
                row["local_mean_path"] = ""
                row["shift_local_labels_path"] = ""
                expected_origin = [0.0, 0.0]
                if int(baseline["valid_positions"]) != int(support["n_patches"]) or float(baseline["actual_valid_area_um2"]) != float(support["effective_area_um2"]):
                    raise RuntimeError("baseline cohort/support area mismatch")
            else:
                local = latest_complete(frontend / "local_shift" / row["wsi_id"] / variant)
                summary = read_json(local / "local_fit_summary.json")
                feature = resolve_path(summary["feature_dir"], route)
                acquisition = resolve_path(summary["acquisition_dir"], route)
                for dependency in (feature, acquisition):
                    if read_json(dependency / "attempt.json")["status"] != "complete":
                        raise RuntimeError(f"shift dependency lacks complete receipt: {dependency}")
                encoder = read_json(feature / "encoder_summary.json")
                if resolve_path(encoder["acquisition_dir"], route) != acquisition or encoder["wsi_id"] != row["wsi_id"]:
                    raise RuntimeError("shift feature/acquisition receipt mismatch")
                if summary["patient_id"] != row["patient_id"] or summary["wsi_id"] != row["wsi_id"] or summary["local_seed"] != 11:
                    raise RuntimeError("shift local receipt identity mismatch")
                row.update(feature_mapping_path=str(feature / "feature_mapping.parquet"),
                           patch_local_mapping_path=str(local / "all_valid_patch_local_mapping.parquet"),
                           acquisition_manifest_path=str(acquisition / "full_grid_core_only_patch_manifest.parquet"),
                           local_dictionary_version="from_shift_patch_local_mapping",
                           local_mean_path=str(local / "local_mean_1536.float64.npy"),
                           shift_local_labels_path=str(local / "local_to_frozen_global.int32.npy"),
                           old_state_source="completed_shift_seed11_local_to_frozen_global",
                           shift_local_complete_attempt=str(local), shift_feature_complete_attempt=str(feature),
                           shift_acquisition_complete_attempt=str(acquisition))
                expected_origin = [float(summary["offset_um"][0]), float(summary["offset_um"][1])]
                if expected_origin != [float(int(variant[2:5])), float(int(variant[8:11]))]:
                    raise RuntimeError("shift variant/offset mismatch")
            row["feature_path"] = str(Path(row["feature_mapping_path"]).parent / "x112_l2.float64.npy")
            row["acquisition_dir"] = str(Path(row["acquisition_manifest_path"]).parent)
            if resolve_path(support["acquisition_dir"], route) != Path(row["acquisition_dir"]) or support["origin_um"] != expected_origin:
                raise RuntimeError("support/acquisition/origin receipt mismatch")
            row.update(n_patches=int(support["n_patches"]), effective_area_um2=float(support["effective_area_um2"]),
                       origin_x_um=expected_origin[0], origin_y_um=expected_origin[1],
                       dictionary_id=DICTIONARY_ID, assignment_contract_id=ASSIGNMENT_ID,
                       input_status="bound_metadata_payload_pending")
            for key in ("feature_path", "feature_mapping_path", "patch_local_mapping_path", "acquisition_manifest_path"):
                if not Path(row[key]).is_file():
                    raise FileNotFoundError(f"{row['task_id']}: {key}={row[key]}")
            output.append(row)
    frame = pd.DataFrame(output)
    if len(frame) != 365 or frame.task_id.nunique() != 365 or int(frame.initial_geometry.sum()) != 12 or int(frame.kind.eq("baseline").sum()) != 356:
        raise RuntimeError("authorized task counts changed")
    # Baseline order is canonical; shifts are retained alongside their patient.
    return frame, frozen_binding(route)


def aligned_metadata(task, local_to_global):
    """Validate the actual feature/patch/support join; never trust early labels."""
    key_columns = ["patient_id", "wsi_id", "patch_id", "feature_row", "global_grid_row", "global_grid_column", "effective_valid_tissue_area_um2"]
    feature = pd.read_parquet(task["feature_mapping_path"], columns=key_columns).sort_values("feature_row", kind="stable").reset_index(drop=True)
    local = pd.read_parquet(task["patch_local_mapping_path"], columns=[*key_columns, "local_dictionary_version", "local_id"])
    support = pd.read_parquet(Path(task["prepared_dir"]) / "valid_patch_support.parquet",
                              columns=[*key_columns, "effective_support_pixels"])
    for name, table in (("feature", feature), ("local", local), ("support", support)):
        if len(table) != int(task["n_patches"]) or table.patch_id.duplicated().any() or not table.patient_id.eq(task["patient_id"]).all() or not table.wsi_id.eq(task["wsi_id"]).all():
            raise RuntimeError(f"{name} identity/row-count mismatch")
    if not np.array_equal(feature.feature_row.to_numpy(), np.arange(len(feature))):
        raise RuntimeError("feature rows are not canonical contiguous rows")
    result = feature.copy()
    for name, table in (("local", local), ("support", support)):
        aligned = table.set_index("patch_id").loc[result.patch_id].reset_index()
        for key in key_columns:
            if not np.array_equal(result[key].to_numpy(), aligned[key].to_numpy()):
                raise RuntimeError(f"{name}/feature mismatch: {key}")
        if name == "local":
            result["local_dictionary_version"] = aligned.local_dictionary_version.to_numpy()
            result["local_id"] = aligned.local_id.to_numpy(np.int32)
        else:
            result["effective_support_pixels"] = aligned.effective_support_pixels.to_numpy(np.int64)
    area = result.effective_valid_tissue_area_um2.to_numpy(np.float64)
    pixels = result.effective_support_pixels.to_numpy(np.int64)
    if not np.isfinite(area).all() or np.any(area <= 0) or not np.array_equal(area, pixels * .25) or float(area.sum()) != float(task["effective_area_um2"]):
        raise RuntimeError("exact effective support area mismatch")
    if task["kind"] == "baseline":
        keys = ["patient_id", "wsi_id", "local_dictionary_version", "local_id"]
        old = local_to_global.loc[local_to_global.patient_id.eq(task["patient_id"]) & local_to_global.wsi_id.eq(task["wsi_id"])]
        if len(old) != 50 or not old.role.eq("training").all() or not old.local_dictionary_version.eq(task["local_dictionary_version"]).all():
            raise RuntimeError("frozen baseline local dictionary identity mismatch")
        result = result.merge(old[keys + ["within_state_id", "descriptor_row"]], on=keys, how="left", validate="many_to_one", sort=False)
        if result.within_state_id.isna().any():
            raise RuntimeError("missing seed11 within_state_id join")
        result["old_state"] = result.within_state_id.to_numpy(np.int32)
        result = result.drop(columns="within_state_id")
    else:
        labels = np.load(task["shift_local_labels_path"], allow_pickle=False)
        if labels.shape != (50,) or np.any((labels < 0) | (labels >= 20)):
            raise RuntimeError("completed shift frozen local mapping invalid")
        result["old_state"] = labels[result.local_id.to_numpy(np.int32)]
        result["descriptor_row"] = -1
    if not np.array_equal(result.patch_id.to_numpy(), feature.patch_id.to_numpy()):
        raise RuntimeError("join changed patch ordering")
    return result
