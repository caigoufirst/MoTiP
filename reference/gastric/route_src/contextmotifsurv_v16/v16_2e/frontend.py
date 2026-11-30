"""Resumable all-development frontend using the accepted single-patch primitives."""
from __future__ import annotations

import contextlib
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from contextmotifsurv_v16.v16_2 import pipeline as historical_pipeline
from contextmotifsurv_v16.v16_2 import resources
from contextmotifsurv_v16.v16_2e import common as c
from contextmotifsurv_v16.v16_2e.cohort import COHORT_REGISTRATION

ENCODER_REGISTRATION = c.ROOT / "protocol/registrations/v16_2e_encoder_v1.yaml"
LOCAL_REGISTRATION = c.ROOT / "protocol/registrations/v16_2e_local_fit_v1.yaml"


class _MonitorView:
    def __init__(self, full_scheduler_cpu_set: list[int]) -> None:
        self.full_scheduler_cpu_set = full_scheduler_cpu_set


def _assigned_monitor(monitor: resources.PidResourceMonitor, workers: int) -> _MonitorView:
    full = list(monitor.full_scheduler_cpu_set)
    group = int(os.environ.get("V16_CPU_GROUP", "0"))
    if workers == 1:
        slot = int(os.environ.get("V16_CPU_SLOT", str(group)))
        return _MonitorView([full[slot % len(full)]])
    start = (group * workers) % len(full)
    assigned = [full[(start + offset) % len(full)] for offset in range(workers)]
    if len(set(assigned)) != workers:
        raise RuntimeError("scheduler CPU set is smaller than the registered worker group")
    return _MonitorView(assigned)


@contextlib.contextmanager
def v16_2e_adapter(*, cached_identity: dict[str, str] | None = None) -> Iterator[Any]:
    """Bind accepted v1.6 pure production functions to the new immutable namespace.

    The historical source bytes are never edited.  The adapter only changes module globals
    inside one isolated worker process so embedded run/local-dictionary identities are V16-2E.
    """
    p = historical_pipeline
    original = {
        "RUN_ID": p.RUN_ID, "ALGORITHM_VERSION": p.ALGORITHM_VERSION,
        "LOCAL_DICTIONARY_VERSION": p.LOCAL_DICTIONARY_VERSION,
        "local_dictionary_id": p.local_dictionary_id, "sha256_file": p.sha256_file,
    }
    real_sha = p.sha256_file

    def local_dictionary_id(wsi_id: str, source_run_id: str = c.RUN_ID) -> str:
        return f"{source_run_id}|{wsi_id}|K50|seed11"

    def cached_sha(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
        resolved = str(Path(path).resolve())
        if cached_identity and resolved in cached_identity:
            return cached_identity[resolved]
        return real_sha(path, block_size)

    p.RUN_ID = c.RUN_ID
    p.ALGORITHM_VERSION = c.ALGORITHM_VERSION
    p.LOCAL_DICTIONARY_VERSION = "K50_seed11_single_patch_v16_2e"
    p.local_dictionary_id = local_dictionary_id
    p.sha256_file = cached_sha
    try:
        yield p
    finally:
        for name, value in original.items():
            setattr(p, name, value)


def frozen_inputs() -> pd.DataFrame:
    frame = pd.read_csv(c.MANIFEST / "frozen_frontend_inputs.tsv", sep="\t")
    if frame.wsi_id.duplicated().any():
        raise RuntimeError("frozen frontend WSI identities are not unique")
    return frame


def row_for(wsi_id: str) -> pd.Series:
    frame = frozen_inputs()
    selected = frame.loc[frame.wsi_id.astype(str) == str(wsi_id)]
    if len(selected) != 1:
        raise RuntimeError(f"WSI is outside the frozen frontend list: {wsi_id}")
    return selected.iloc[0]


def new_production_rows() -> pd.DataFrame:
    frame = frozen_inputs()
    result = frame.loc[~c.boolean_series(frame.read_only_reuse_expected)].copy()
    return result.sort_values(["development_order", "patient_id", "wsi_id"], na_position="last", kind="stable")


def acquire_one(wsi_id: str, output_dir: Path, monitor: resources.PidResourceMonitor,
                *, workers: int) -> dict[str, Any]:
    row = row_for(wsi_id)
    if bool(c.boolean_series(pd.Series([row.read_only_reuse_expected])).iloc[0]):
        raise RuntimeError("accepted asset must not be reacquired")
    path = Path(row.wsi_path)
    stat = path.stat()
    if stat.st_size != int(row.size_bytes) or stat.st_mtime_ns != int(row.mtime_ns_at_freeze):
        raise RuntimeError("WSI stat identity changed after cohort freeze")
    with v16_2e_adapter() as p:
        return p.acquire_wsi(
            patient_id=str(row.patient_id), wsi_id=wsi_id, slide_path=path,
            expected_sha256=str(row.wsi_content_sha256), output_dir=output_dir,
            registration_sha256=c.sha256_file(COHORT_REGISTRATION), workers=workers,
            monitor=_assigned_monitor(monitor, workers),
        )


def prepare_encoder_registration() -> dict[str, Any]:
    if ENCODER_REGISTRATION.exists():
        registration = c.load_yaml(ENCODER_REGISTRATION)
        if registration.get("status") != "locked_before_new_encoder_execution":
            raise RuntimeError("invalid encoder registration")
        return registration
    cohort = c.load_yaml(COHORT_REGISTRATION)
    if cohort.get("status") != "locked_before_any_V16_2E_pixel_or_model_result":
        raise RuntimeError("cohort is not locked")
    eligible = []
    blocked = []
    for item in new_production_rows().itertuples(index=False):
        summary = c.RESULT / "acquisition" / str(item.wsi_id) / "acquisition_summary.json"
        if not summary.exists():
            blocked.append({"wsi_id": str(item.wsi_id), "reason": "acquisition_not_complete"})
            continue
        value = c.load_json(summary)
        if not value.get("encoder_eligible_nonempty_core_valid_set"):
            blocked.append({"wsi_id": str(item.wsi_id), "reason": "empty_core_valid_set"})
            continue
        eligible.append(str(item.wsi_id))
    snapshot = resources.gpu_snapshot()
    selected = list(snapshot["selected_idle_uuids"][:2])
    if not selected and eligible:
        raise RuntimeError("no verifiably idle GPU for registered encoder work")
    evidence = c.LOG / "gpu_idle_snapshot_before_encoder_registration.json"
    c.write_json_new(evidence, snapshot)
    batch_size = 256
    workers_each = 16 if len(selected) == 2 else 32
    memory_query = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=20,
    )
    memory_total_mib = {}
    for line in memory_query.stdout.splitlines():
        uuid, amount = [value.strip() for value in line.split(",", 1)]
        memory_total_mib[uuid] = int(amount)
    assignment = {
        wsi_id: {
            "gpu_uuid": selected[index % len(selected)], "batch_size": batch_size,
            "independent_decode_workers": workers_each,
        }
        for index, wsi_id in enumerate(eligible)
    }
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2E.encoder.1.0.0",
        "registration_id": "v16_2e_encoder_v1", "created_at": c.now(), "run_id": c.RUN_ID,
        "status": "locked_before_new_encoder_execution",
        "cohort_registration_sha256": c.sha256_file(COHORT_REGISTRATION),
        "checkpoint": str(c.CHECKPOINT), "checkpoint_sha256": c.sha256_file(c.CHECKPOINT),
        "gpu_idle_snapshot": str(evidence.relative_to(c.ROOT)),
        "gpu_idle_snapshot_sha256": c.sha256_file(evidence),
        "selected_idle_gpu_uuids": selected, "gpu_cards_max": 2,
        "assignment": assignment, "blocked_before_encoder": blocked,
        "batch_size_basis": {
            "chosen": batch_size,
            "accepted_V16_2_batch32_peak_owned_gpu_bytes": 4311744512,
            "observed_physical_gpu_memory_bytes": [memory_total_mib[uuid] * 1024 ** 2 for uuid in selected],
            "reason": "conservative_linear_activation_scaling_from_accepted_batch32_on_96GiB_class_idle_cards",
            "fixed_resource_gate_added": False,
        },
        "shared_independent_worker_limit": 32,
        "simultaneous_encoder_processes": min(2, len(selected)),
        "encoder_replay_positions_per_WSI_max": 256, "same_device_and_batch_replay": True,
        "code_sha256": c.code_hashes(),
    }
    c.write_yaml_new(ENCODER_REGISTRATION, registration)
    return registration


def encode_one(wsi_id: str, gpu_uuid: str, output_dir: Path,
               monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    registration = c.load_yaml(ENCODER_REGISTRATION)
    plan = registration["assignment"].get(wsi_id)
    if plan is None or str(plan["gpu_uuid"]) != str(gpu_uuid):
        raise RuntimeError("encoder work does not match locked assignment")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu_uuid):
        raise RuntimeError("CUDA_VISIBLE_DEVICES differs from locked physical UUID")
    c.require_python_identity(gpu=True)
    row = row_for(wsi_id)
    path = Path(row.wsi_path)
    cached = {
        str(path.resolve()): str(row.wsi_content_sha256),
        str(c.CHECKPOINT.resolve()): str(registration["checkpoint_sha256"]),
    }
    with v16_2e_adapter(cached_identity=cached) as p:
        return p.encode_wsi(
            wsi_id=wsi_id, slide_path=path,
            acquisition_dir=c.RESULT / "acquisition" / wsi_id,
            output_dir=output_dir, expected_sha256=str(row.wsi_content_sha256),
            registration_sha256=c.sha256_file(ENCODER_REGISTRATION), checkpoint=c.CHECKPOINT,
            gpu_uuid=str(gpu_uuid), batch_size=int(plan["batch_size"]),
            workers=int(plan["independent_decode_workers"]),
            execution_policy_sha256=c.sha256_file(c.ROOT / "configs/execution_resources_v2.yaml"),
            monitor=_assigned_monitor(monitor, int(plan["independent_decode_workers"])),
        )


def prepare_local_registration() -> dict[str, Any]:
    if LOCAL_REGISTRATION.exists():
        registration = c.load_yaml(LOCAL_REGISTRATION)
        if registration.get("status") != "locked_before_new_local_K50_main_and_replay":
            raise RuntimeError("invalid local registration")
        return registration
    encoder = c.load_yaml(ENCODER_REGISTRATION)
    samples: dict[str, Any] = {}
    blocked = list(encoder.get("blocked_before_encoder", []))
    with v16_2e_adapter() as p:
        for wsi_id in encoder["assignment"]:
            summary_path = c.RESULT / "features" / wsi_id / "encoder_summary.json"
            if not summary_path.exists():
                blocked.append({"wsi_id": wsi_id, "reason": "encoder_not_complete"})
                continue
            summary = c.load_json(summary_path)
            if summary.get("status") != "complete_replay_passed" or not summary.get("minimum_50_distinct_gate"):
                blocked.append({"wsi_id": wsi_id, "reason": "K50_distinct_vector_capacity_failed"})
                continue
            sample = c.MANIFEST / "fit_samples" / f"{wsi_id}.tsv"
            detail = p.make_fit_sample(c.RESULT / "features" / wsi_id, sample)
            detail["path"] = str(sample.relative_to(c.ROOT))
            samples[wsi_id] = detail
    registration = {
        "schema_version": "contextmotifsurv.v16.V16_2E.local_fit.1.0.0",
        "registration_id": "v16_2e_local_fit_v1", "created_at": c.now(), "run_id": c.RUN_ID,
        "status": "locked_before_new_local_K50_main_and_replay",
        "encoder_registration_sha256": c.sha256_file(ENCODER_REGISTRATION),
        "fit_samples": samples, "blocked_before_local": blocked,
        "K": 50, "seed": 11, "n_init": 20, "algorithm": "lloyd",
        "max_iter": 300, "tol": 0.0001, "maximum_fit_patches": 20000,
        "replay_count_per_new_WSI": 1, "diagnostic_seeds_23_37_used": False,
        "code_sha256": c.code_hashes(),
    }
    c.write_yaml_new(LOCAL_REGISTRATION, registration)
    return registration


def local_one(wsi_id: str, kind: str, output_dir: Path,
              monitor: resources.PidResourceMonitor) -> dict[str, Any]:
    registration = c.load_yaml(LOCAL_REGISTRATION)
    if wsi_id not in registration["fit_samples"]:
        raise RuntimeError("WSI is not registered for local K50")
    sample = c.ROOT / registration["fit_samples"][wsi_id]["path"]
    if c.sha256_file(sample) != registration["fit_samples"][wsi_id]["sha256"]:
        raise RuntimeError("local fit sample changed")
    row = row_for(wsi_id)
    main = c.RESULT / "local_fit" / wsi_id / "main"
    if kind == "replay" and not (main / "local_fit_summary.json").exists():
        raise RuntimeError("local replay cannot replace missing main fit")
    with v16_2e_adapter() as p:
        return p.fit_local_wsi(
            patient_id=str(row.patient_id), wsi_id=wsi_id,
            feature_dir=c.RESULT / "features" / wsi_id, sample_path=sample,
            output_dir=output_dir, registration_sha256=c.sha256_file(LOCAL_REGISTRATION),
            monitor=_assigned_monitor(monitor, 1), main_output_dir=main if kind == "replay" else None,
        )


def _failure_reason(wsi_id: str) -> str:
    records = []
    for path in sorted(c.LOG.glob(f"resource_*_{wsi_id}_attempt*.json")):
        value = c.load_json(path)
        if value.get("status") == "failed":
            failure = value.get("failure") or {}
            records.append(f"{value.get('phase')}:{failure.get('type')}:{failure.get('message')}")
    return " || ".join(records[-3:]) if records else "required_frontend_phase_not_complete"


def build_frontend_manifests() -> dict[str, Any]:
    summary_path = c.RESULT / "frontend_summary.json"
    if summary_path.exists():
        return c.load_json(summary_path)
    frozen = frozen_inputs()
    historical = pd.read_parquet(c.HISTORICAL_MANIFEST / "local_asset_manifest.parquet")
    historical_by_id = historical.set_index("wsi_id")
    asset_rows = []
    ledger_rows = []
    for item in frozen.sort_values(["role", "development_order", "patient_id"], na_position="last", kind="stable").itertuples(index=False):
        wsi_id = str(item.wsi_id)
        reused = str(item.read_only_reuse_expected).strip().lower() in {"true", "1", "yes"}
        if reused:
            old = historical_by_id.loc[wsi_id]
            asset = old.to_dict()
            asset.update({
                "membership": str(item.membership), "development_order": item.development_order,
                "frontend_status": "reused_accepted_read_only",
            })
            asset_rows.append(asset)
            ledger_rows.append({
                "patient_id": str(item.patient_id), "wsi_id": wsi_id, "role": str(item.role),
                "membership": str(item.membership), "development_order": item.development_order,
                "frontend_status": "reused_accepted_read_only", "failure_reason": None,
                "nominal_positions": int(old.nominal_positions), "valid_positions": int(old.valid_positions),
                "source_run_id": str(old.source_run_id),
            })
            continue
        acquisition_dir = c.RESULT / "acquisition" / wsi_id
        feature_dir = c.RESULT / "features" / wsi_id
        local_dir = c.RESULT / "local_fit" / wsi_id / "main"
        replay_dir = c.RESULT / "local_fit" / wsi_id / "replay"
        required = [
            acquisition_dir / "acquisition_summary.json", feature_dir / "encoder_summary.json",
            local_dir / "local_fit_summary.json", replay_dir / "local_fit_summary.json",
        ]
        if not all(path.exists() for path in required):
            ledger_rows.append({
                "patient_id": str(item.patient_id), "wsi_id": wsi_id, "role": str(item.role),
                "membership": str(item.membership), "development_order": item.development_order,
                "frontend_status": "engineering_blocked", "failure_reason": _failure_reason(wsi_id),
                "nominal_positions": None, "valid_positions": None, "source_run_id": c.RUN_ID,
            })
            continue
        acquisition = c.load_json(required[0])
        encoder = c.load_json(required[1])
        local = c.load_json(required[2])
        replay = c.load_json(required[3])
        ok = (
            encoder.get("status") == "complete_replay_passed"
            and local.get("status") == "passed" and replay.get("status") == "passed"
            and (replay.get("replay") or {}).get("status") == "passed"
            and local.get("nonempty_clusters") == 50 and local.get("area_conserved_rtol_atol_1e_12")
        )
        if not ok:
            ledger_rows.append({
                "patient_id": str(item.patient_id), "wsi_id": wsi_id, "role": str(item.role),
                "membership": str(item.membership), "development_order": item.development_order,
                "frontend_status": "scientific_or_replay_not_computable",
                "failure_reason": "completed_files_failed_frozen_frontend_contract",
                "nominal_positions": acquisition.get("nominal_positions"),
                "valid_positions": acquisition.get("valid_positions"), "source_run_id": c.RUN_ID,
            })
            continue
        model = c.load_json(local_dir / "local_model.json")
        paths = {
            "acquisition_manifest_path": acquisition_dir / "full_grid_core_only_patch_manifest.parquet",
            "feature_mapping_path": feature_dir / "feature_mapping.parquet",
            "descriptor_path": local_dir / "local_descriptors_3072.float64.npy",
            "cluster_summary_path": local_dir / "local_cluster_summary.tsv",
            "patch_local_mapping_path": local_dir / "all_valid_patch_local_mapping.parquet",
        }
        asset = {
            "patient_id": str(item.patient_id), "wsi_id": wsi_id, "role": str(item.role),
            "source_run_id": c.RUN_ID, "source_kind": "new_V16_2E_production",
            "local_dictionary_version": model["local_dictionary_version"],
            "nominal_positions": int(acquisition["nominal_positions"]),
            "valid_positions": int(acquisition["valid_positions"]),
            "actual_valid_area_um2": float(acquisition["actual_valid_area_um2"]),
            "membership": str(item.membership), "development_order": item.development_order,
            "frontend_status": "new_production_complete",
        }
        for name, path in paths.items():
            asset[name] = str(path)
            asset[name.replace("_path", "_sha256")] = c.sha256_file(path)
        asset_rows.append(asset)
        ledger_rows.append({
            "patient_id": str(item.patient_id), "wsi_id": wsi_id, "role": str(item.role),
            "membership": str(item.membership), "development_order": item.development_order,
            "frontend_status": "new_production_complete", "failure_reason": None,
            "nominal_positions": int(acquisition["nominal_positions"]),
            "valid_positions": int(acquisition["valid_positions"]), "source_run_id": c.RUN_ID,
        })
    assets = pd.DataFrame(asset_rows).sort_values(["role", "development_order", "patient_id"], na_position="last", kind="stable")
    ledger = pd.DataFrame(ledger_rows).sort_values(["role", "development_order", "patient_id"], na_position="last", kind="stable")
    if len(ledger) != len(frozen) or ledger.wsi_id.duplicated().any():
        raise RuntimeError("frontend ledger does not retain its fixed denominator")
    c.write_parquet_new(c.MANIFEST / "local_asset_manifest.parquet", assets)
    c.write_tsv_new(c.MANIFEST / "frontend_task_ledger.tsv", ledger)
    complete = ledger.frontend_status.isin(["reused_accepted_read_only", "new_production_complete"])
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.frontend_summary.1.0.0",
        "run_id": c.RUN_ID, "status": "complete_all_inputs_successful" if complete.all() else "complete_with_fixed_denominator_blockers",
        "fixed_denominator_WSI": len(ledger), "successful_or_reused_WSI": int(complete.sum()),
        "reused_accepted_WSI": int((ledger.frontend_status == "reused_accepted_read_only").sum()),
        "new_successful_WSI": int((ledger.frontend_status == "new_production_complete").sum()),
        "blocked_WSI": int((~complete).sum()),
        "development_cache_only_denominator": int((ledger.membership == "development_cache_only").sum()),
        "development_cache_only_successful": int((complete & (ledger.membership == "development_cache_only")).sum()),
        "total_nominal_positions_successful": int(ledger.loc[complete, "nominal_positions"].sum()),
        "total_valid_positions_successful": int(ledger.loc[complete, "valid_positions"].sum()),
        "frontend_execution_complete": True, "frontend_all_inputs_successful": bool(complete.all()),
        "shared_fit_rows_outside_training100": 0,
        "asset_manifest_sha256": c.sha256_file(c.MANIFEST / "local_asset_manifest.parquet"),
        "task_ledger_sha256": c.sha256_file(c.MANIFEST / "frontend_task_ledger.tsv"),
    }
    c.write_json_new(summary_path, result)
    return result
