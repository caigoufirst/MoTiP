"""Bind the 377 authorized arm configurations to completed immutable caches.

Only receipts and metadata are read here. No acquisition/assignment fallback
exists. In particular a 3C manifest output_dir is not its shared-line source.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from . import common as c
from ..v16_3g.inputs import resolve_path

DICTIONARY = "v16_2i_full_P356_seed011"
OLD_ASSIGNMENT = "frozen_seed11_local_state_broadcast_existing_v1"
G_ASSIGNMENT = "patch_to_frozen_seed11_prototype_probe_v1"
VARIANTS = ("original", "dx000_dy056", "dx056_dy000", "dx056_dy056")


def _json(path):
    return json.loads(Path(path).read_text())


def _complete(parent, receipt="attempt.json"):
    """Bind a real complete attempt; never manufacture an attempt number."""
    for path in reversed(sorted(Path(parent).glob("attempt*"))):
        if (path / receipt).is_file() and _json(path / receipt).get("status") == "complete":
            return path
    raise FileNotFoundError(f"no complete attempt: {parent}")


def _resolve(path, root):
    return resolve_path(str(path), root)


def _old_binding(row, root):
    old_id = row["source_task_id"]
    attempt = _complete(root / "results/v16_3c_tissue_role_v3_v1/tasks" / old_id)
    summary = _json(attempt / "task_summary.json")
    result = summary["result"]
    if summary["task_id"] != old_id or result["status"] != "complete":
        raise ValueError("3C task summary identity/status mismatch")
    for key in ("patient_id", "wsi_id", "kind", "variant"):
        if summary["task"][key] != row[key]:
            raise ValueError(f"3C summary identity mismatch: {key}")
    if summary["task"]["role"] != "training":
        raise ValueError("only authorized development tasks can be bound")
    prepared = _resolve(result["prepared_support_dir"], root)
    parent = _resolve(result["region_dir"], root)
    shared = _resolve(result["shared_segments_dir"], root)
    prep = _json(prepared / "support_preparation.json")
    acquisition = _resolve(prep["acquisition_dir"], root)
    support = _json(acquisition / "support_raster.json")
    if list(map(float, support["pixel_size_um"])) != [.5, .5]:
        raise ValueError("input is not the frozen 0.5 um support")
    if list(map(float, prep["origin_um"])) != list(map(float, support["origin_um"])):
        raise ValueError("prepared/acquisition origin mismatch")
    identity = {"acquisition": str(acquisition), "prepared": str(prepared),
                "support_raster_metadata": support, "effective_support_pixels": prep["effective_support_pixels"]}
    d_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    required = [prepared / "valid_patch_support.parquet", parent / "patch_region_mapping.parquet",
                parent / "regions.parquet", shared / "shared_interface_segments.parquet",
                acquisition / "effective_core_support_global_0p5um.packbits.npy"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    return {"old_complete_attempt": str(attempt), "old_summary_path": str(attempt / "task_summary.json"),
            "prepared_dir": str(prepared), "acquisition_dir": str(acquisition),
            "parent_region_dir": str(parent), "parent_patch_mapping": str(parent / "patch_region_mapping.parquet"),
            "shared_segments_dir": str(shared),
            "shared_segments_path": str(shared / "shared_interface_segments.parquet"),
            "source_dir": str(_resolve(result["source_dir"], root)),
            "origin_x_um": float(support["origin_um"][0]), "origin_y_um": float(support["origin_um"][1]),
            "n_patches": int(prep["n_patches"]), "support_pixels": int(prep["effective_support_pixels"]),
            "effective_area_um2": float(prep["effective_area_um2"]),
            "d_id": d_id, "d_dir": str(root / "results" / c.RUN_ID / "shared_D" / d_id),
            "state_assignment_id": OLD_ASSIGNMENT, "dictionary_id": DICTIONARY}


def _g_binding(base, manifest, root):
    row = manifest.to_dict()
    source = base["source_task_id"]
    assignment = _complete(_resolve(row["assignment_dir"], root).parent)
    geometry = _complete(_resolve(row["geometry_output_dir"], root).parent)
    a = _json(assignment / "assignment_summary.json")
    g = _json(geometry / "geometry/summary.json")
    if a["task_id"] != source or g["task_id"] != source or a["status"] != "complete" or g["status"] != "complete":
        raise ValueError("G complete task identity/status mismatch")
    if _resolve(g["prepared_support_dir"], root) != Path(base["prepared_dir"]):
        raise ValueError("G and old acquisition/D do not match")
    if g["assignment_contract_id"] != G_ASSIGNMENT or g["dictionary_id"] != DICTIONARY:
        raise ValueError("G frozen state identity mismatch")
    parent = _resolve(g["region_dir"], root)
    labels = _resolve(g["labels_path"], root)
    if labels != assignment / "patch_assignments.parquet":
        raise ValueError("G geometry labels are not the bound complete assignment")
    if not (parent / "patch_region_mapping.parquet").is_file() or not labels.is_file():
        raise FileNotFoundError("G cached assignment/parent region missing")
    return {**base, "arm": "G", "task_id": "G/" + source,
            "state_assignment_id": G_ASSIGNMENT, "parent_region_dir": str(parent),
            "parent_patch_mapping": str(parent / "patch_region_mapping.parquet"),
            "assignment_path": str(labels), "assignment_complete_attempt": str(assignment),
            "geometry_complete_attempt": str(geometry),
            "geometry_summary_path": str(geometry / "geometry/summary.json"),
            "old_shared_segments_path": base["shared_segments_path"],
            "shared_segments_dir": str(_resolve(g["geometry_dir"], root)),
            "shared_segments_path": str(_resolve(g["geometry_dir"], root) / "shared_interface_segments.parquet")}


def build_manifest(root=c.ROOT):
    root = Path(root)
    tasks = pd.read_csv(root / "manifests/v16_3c_tissue_role_v3_v1/tasks_392.tsv", sep="\t", keep_default_na=False)
    order = pd.read_csv(root / "manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv", sep="\t").sort_values("development_order")
    seal_path = root / "manifests/v16_2f_full_development_G20_v1/confirmation_patient_seal.tsv"
    seal = pd.read_csv(seal_path, sep="\t", keep_default_na=False)
    if len(order) != 356 or order.patient_id.nunique() != 356 or len(seal) != 6:
        raise ValueError("fixed cohort/sealed count changed")
    if set(order.patient_id) & set(seal.patient_id) or not seal.seal_status.eq("fully_sealed").all():
        raise ValueError("confirmation seal violated")
    g = pd.read_csv(root / "manifests/v16_3g_frozen_prototype_patch_assignment_v1/initial_geometry_12.tsv", sep="\t", keep_default_na=False)
    if len(g) != 12 or set(g.patient_id) != set(c.PANEL):
        raise ValueError("G authorized initial panel changed")
    output = []
    for patient in order.to_dict("records"):
        for variant in VARIANTS if patient["patient_id"] in c.PANEL else VARIANTS[:1]:
            kind = "baseline" if variant == "original" else "shift"
            match = tasks[tasks.patient_id.eq(patient["patient_id"]) & tasks.wsi_id.eq(patient["wsi_id"]) & tasks.kind.eq(kind) & tasks.variant.eq(variant)]
            if len(match) != 1 or match.iloc[0]["role"] != "training" or match.iloc[0]["status"] != "complete":
                raise ValueError("3C manifest is not one complete training task")
            source = match.iloc[0].to_dict()
            row = {k: source[k] for k in ("kind", "variant", "patient_id", "wsi_id", "role")}
            row.update(arm="old", task_id="old/" + source["task_id"], source_task_id=source["task_id"],
                       development_order=int(patient["development_order"]), footprint_panel=patient["patient_id"] in c.PANEL,
                       baseline_origin_x_um=0., baseline_origin_y_um=0., input_status="complete")
            row.update(_old_binding(row, root))
            row["output_dir"] = str(root / "results" / c.RUN_ID / "tasks" / row["task_id"])
            output.append(row)
            if row["footprint_panel"]:
                gm = g[g.task_id.eq(source["task_id"])]
                if len(gm) != 1:
                    raise ValueError("G task not uniquely in authorized initial panel")
                grow = _g_binding(row, gm.iloc[0], root)
                grow["output_dir"] = str(root / "results" / c.RUN_ID / "tasks" / grow["task_id"])
                output.append(grow)
    result = pd.DataFrame(output)
    if len(result) != 377 or result.task_id.nunique() != 377 or result.d_id.nunique() != 365 or int(result.footprint_panel.sum()) != 24:
        raise ValueError("authorized 377 configurations / 365 D / 24 panel mismatch")
    # The baseline grid origin is bound from the actual baseline, never reset
    # at the shift acquisition origin.
    for wsi, subset in result.groupby("wsi_id"):
        baseline = subset[(subset.arm == "old") & (subset.kind == "baseline")].iloc[0]
        result.loc[subset.index, "baseline_origin_x_um"] = baseline.origin_x_um
        result.loc[subset.index, "baseline_origin_y_um"] = baseline.origin_y_um
    priority = ((~result.footprint_panel).astype(int) * 2 + result.kind.ne("baseline").astype(int))
    result = result.assign(execution_phase=priority).sort_values(["execution_phase", "development_order", "variant", "arm"], kind="stable").reset_index(drop=True)
    result["execution_order"] = range(len(result))
    seal_receipt = {"patient_count": 6, "patients": seal.patient_id.tolist(),
                    "all_metadata_WSI_count": int(seal.all_metadata_WSI_count.sum()),
                    "all_WSI_remain_sealed": True, "confirmation_task_intersection": [],
                    "source": str(seal_path), "source_sha256": hashlib.sha256(seal_path.read_bytes()).hexdigest(),
                    "header_or_pixel_access_in_this_task": 0}
    return result, seal_receipt


def read_manifest():
    return pd.read_csv(c.MANIFEST / "tasks_377.tsv", sep="\t", keep_default_na=False)
