"""Second, immutable recovery amendment for the original parallel runner.

V1 extended the verifier startup wait but its child rebuilt the scientific
``TaskContext``.  That context has no immutable storage-route identity, so the
child exited while validating the V1 marker and the parent observed EOF.  V2
uses ``storage_context.TaskContext`` in the child.  It otherwise preserves the
V1 runtime change: 3600 seconds for startup/first idle request and the original
600 seconds for every tile RPC.

The V1 source and marker are predecessors, not mutable inputs.  This module
validates their bytes and essential frozen fields directly; it deliberately
never calls ``inference_parallel_recovery_v1.require_recovery_runner``, whose
historical controller-source binding must differ after the V2 selector lands.
Importing this module has no side effects and never creates a marker.
"""
from pathlib import Path
import gc
import json
import os
import socket
import stat
import subprocess
import threading
import time
import traceback

import pyarrow.parquet as pq

from . import inference_parallel as base
from . import inference_parallel_recovery_v1 as v1
from .storage_context import TaskContext as StorageTaskContext, storage_binding
from .verification import IndependentPatchD, verify_detection_tile


SCHEMA = "v16_3t_parallel_inference_recovery.2"
MARKER_NAME = "parallel_runner_recovery_v2.json"
V1_MARKER_NAME = "parallel_runner_recovery_v1.json"
BASE_MARKER_NAME = "parallel_runner.json"
MODULE_NAME = "inference_parallel_recovery_v2"
MODULE_RELATIVE = "src/contextmotifsurv_v16/v16_3t/" + MODULE_NAME + ".py"
V1_MODULE_RELATIVE = "src/contextmotifsurv_v16/v16_3t/inference_parallel_recovery_v1.py"
STARTUP_TIMEOUT_SECONDS = 3600
FIRST_REQUEST_TIMEOUT_SECONDS = 3600
TILE_TIMEOUT_SECONDS = base.TIMEOUT_SECONDS
RECOVERY_REASON = "v1_child_missing_immutable_storage_context"

# This is a one-WSI repair, not a generally selectable runner.  The allowlist
# is intentionally compiled into the wrapper so a newly written V2 marker
# cannot nominate a different historical chain as its own trust anchor.
AUTHORIZED_HISTORY = {
    "TCGA-RD-A7BW-01Z-00-DX1": {
        "base_marker_sha256": "462fdf528e09743ac5bfaa03560aa2a178d2e6fac86be458ff4644c44749d579",
        "v1_marker_sha256": "531f2726048a84c1a4a7f39338c918ff67f3fb16020bb949c6a53f5fbdad768a",
        "v1_wrapper_sha256": "6d3242deb579895599eb0bffae3de8a5729721a17bfd6d3fdae60561f2e5abc3",
        "original_timeout_sha256": "444ee746d9e50d4116226198ea1494630f20722e15670a1adfc8bc89f813a836",
        "v1_eof_parent_sha256": "1aaf004612eb76adc3cc162596fb1d4afe11a502a07839b85b2d414642f21ea8",
        "v1_eof_child_sha256": "b7aa2d512973c32d71d8e7d2fa6a241d6a18d7fcdc4acb374eb8b494e0654b3a",
        "clean_stop_sha256": "dd3c03f8a21024cfe7ea86357468401e36ee9fe9bd6e47eef524359ed9856c50",
        "clean_stop_audit_sha256": "9c1bf83062cf7a4785f73df4976fabf296dfb2b8d9311a50bc05f8eaae15c034",
        "predecessor_receipt_sha256": "c59f29d5d6b2801f777eb2122599d68f1280d99ce8d84ff86cb6ea1d2c320331",
        "v1_source_revision_sha256": "0ea8cccc9c7a9850827475f19689f6e7b6c646be9aaf8e292c7281dbb905aea3",
        "historical_controls": {
            "src/contextmotifsurv_v16/v16_3t/controller.py": "a656c1b2cfbf095f48545ece479e940ea9e81cbe353ac0d1378a24b286007878",
            "scripts/run_python_v16_3p.sh": "9d2bc7d6f84b133c6bc3fbb32a375e9a05084b9131fc14f2d592358f3b57ae1b",
            "scripts/v16_3t_run.py": "0e9007bf7ded0a45bb3265e21bf98e712965af553a3f91351a481f7a51b48ac5",
            "scripts/v16_3t_infer.py": "440066e2f9fcfb225d716a7908c0ae756ad4a37a6e71a03b8865eac891acdb1a",
        },
    },
}

CONTROL_SOURCES = (
    "src/contextmotifsurv_v16/v16_3t/controller.py",
    "scripts/run_python_v16_3p.sh",
    "scripts/v16_3t_run.py",
    "scripts/v16_3t_infer.py",
)
V1_SOURCE_REVISION_CONTROLS = (
    "src/contextmotifsurv_v16/v16_3t/controller.py",
    "scripts/v16_3t_infer.py",
)

_ORIGINAL_TILE_VERIFIER = base.TileVerifier
_ORIGINAL_INDEPENDENT_PATCH_D = base.IndependentPatchD


def _json(path):
    return json.loads(Path(path).read_text())


def _regular(path, label):
    path = Path(path)
    observed = path.lstat()
    if (not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1
            or path.is_symlink()):
        raise ValueError(label + " must be an unshared regular file")
    return path.resolve()


def _source_path(ctx, relative, label):
    path = _regular(Path(ctx.source_root) / relative, label)
    expected = (Path(ctx.source_root) / relative).resolve()
    if path != expected:
        raise ValueError(label + " is outside its exact source-root path")
    return path


def _wrapper_path(ctx):
    actual = _regular(Path(__file__), "V2 recovery wrapper source")
    expected = (Path(ctx.source_root) / MODULE_RELATIVE).resolve()
    if actual != expected or not expected.is_file():
        raise ValueError("V2 recovery wrapper is outside its exact source-root path")
    return expected


def _marker_path(ctx):
    return Path(ctx.manifest_dir) / MARKER_NAME


def _authorized(ctx):
    value = AUTHORIZED_HISTORY.get(ctx.wsi_id)
    if value is None:
        raise ValueError("V2 recovery is not authorized for this WSI")
    return value


def _base_identity(ctx):
    marker = _regular(Path(ctx.manifest_dir) / BASE_MARKER_NAME,
                      "base parallel runner marker")
    marker_sha, frozen = base.require_parallel_runner(ctx)
    if marker != (Path(ctx.manifest_dir) / BASE_MARKER_NAME).resolve():
        raise ValueError("base parallel runner marker moved")
    if base.digest(marker) != marker_sha:
        raise ValueError("base parallel runner marker identity changed")
    if marker_sha != _authorized(ctx)["base_marker_sha256"]:
        raise ValueError("base runner marker is outside the V2 historical allowlist")
    required = {
        "schema": base.SCHEMA,
        "wsi_id": ctx.wsi_id,
        "batch": 1,
        "GPU_parent_CPUs": [1, 2, 3, 4],
        "postprocessor_CPUs": [8, 9, 10, 11],
        "verifier_CPUs": [14, 15, 16, 17],
        "verifiers_per_slot": 1,
        "maximum_uncommitted_tiles_per_slot": base.MAX_PENDING,
        "maximum_task_python_processes_including_controller": 13,
        "all_task_worker_limit": 32,
        "library_threads": 1,
        "per_PID_CPU_percent_strictly_below": 200,
    }
    for key, value in required.items():
        if frozen.get(key) != value:
            raise ValueError("base parallel topology changed: " + key)
    implementation = frozen.get("runner_implementation_sha256")
    if not isinstance(implementation, dict) or not implementation:
        raise ValueError("base runner source binding missing")
    return marker_sha, frozen


def _sha_map(value, exact_keys, label):
    if not isinstance(value, dict) or set(value) != set(exact_keys):
        raise ValueError(label + " source set changed")
    for digest_value in value.values():
        if (not isinstance(digest_value, str) or len(digest_value) != 64
                or any(c not in "0123456789abcdef" for c in digest_value)):
            raise ValueError(label + " contains an invalid SHA256")
    return value


def _v1_predecessor(ctx, runner_sha, frozen):
    """Validate V1 directly without executing its now-historical validator."""
    path = _regular(Path(ctx.manifest_dir) / V1_MARKER_NAME,
                    "V1 recovery predecessor marker")
    authorized = _authorized(ctx)
    if base.digest(path) != authorized["v1_marker_sha256"]:
        raise ValueError("V1 predecessor marker is outside the fixed historical allowlist")
    marker = _json(path)
    exact = {
        "schema", "wsi_id", "reason", "base_runner_marker",
        "base_runner_marker_sha256", "base_runner_schema",
        "base_runner_implementation_sha256",
        "recovery_wrapper_implementation_sha256",
        "verifier_startup_timeout_seconds",
        "verifier_first_request_timeout_seconds",
        "verifier_tile_rpc_timeout_seconds",
        "parent_independent_D_initialization",
        "child_independent_D_verification",
        "scientific_receipts_keep_base_runner_sha256", "base_marker_preserved",
        "storage_binding", "controller_and_entry_source_sha256",
        "failure_evidence", "stop_evidence", "tile0_resume_evidence", "UTC",
    }
    if set(marker) != exact:
        raise ValueError("V1 predecessor marker fields changed")
    required = {
        "schema": v1.SCHEMA,
        "wsi_id": ctx.wsi_id,
        "reason": v1.RECOVERY_REASON,
        "base_runner_marker": BASE_MARKER_NAME,
        "base_runner_marker_sha256": runner_sha,
        "base_runner_schema": frozen["schema"],
        "base_runner_implementation_sha256": frozen["runner_implementation_sha256"],
        "verifier_startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
        "verifier_first_request_timeout_seconds": FIRST_REQUEST_TIMEOUT_SECONDS,
        "verifier_tile_rpc_timeout_seconds": TILE_TIMEOUT_SECONDS,
        "parent_independent_D_initialization": "lazy_after_committed_tile0_resume",
        "child_independent_D_verification": "unchanged_complete_original_arrays",
        "scientific_receipts_keep_base_runner_sha256": True,
        "base_marker_preserved": True,
        "storage_binding": storage_binding(ctx),
    }
    for key, value in required.items():
        if marker.get(key) != value:
            raise ValueError("V1 predecessor identity changed: " + key)
    source = _source_path(ctx, V1_MODULE_RELATIVE, "V1 recovery wrapper source")
    expected_source = {V1_MODULE_RELATIVE: base.digest(source)}
    if expected_source[V1_MODULE_RELATIVE] != authorized["v1_wrapper_sha256"]:
        raise ValueError("V1 predecessor wrapper is outside the fixed historical allowlist")
    if marker["recovery_wrapper_implementation_sha256"] != expected_source:
        raise ValueError("V1 predecessor wrapper source changed")
    historical_controls = _sha_map(marker["controller_and_entry_source_sha256"],
                                   CONTROL_SOURCES, "V1 historical controls")
    if historical_controls != authorized["historical_controls"]:
        raise ValueError("V1 historical controls are outside the fixed allowlist")
    if not isinstance(marker.get("UTC"), str):
        raise ValueError("V1 predecessor lacks a UTC identity")
    return {
        "marker": V1_MARKER_NAME,
        "marker_sha256": base.digest(path),
        "schema": marker["schema"],
        "reason": marker["reason"],
        "wrapper_implementation_sha256": expected_source,
        "historical_controller_and_entry_source_sha256": historical_controls,
        "failed_before_new_scientific_commit": True,
    }, marker


def _original_timeout_record(ctx, value):
    path = _regular(value, "original timeout evidence")
    root = (Path(ctx.log_dir) / "inference" / ctx.wsi_id).resolve()
    if not path.is_relative_to(root):
        raise ValueError("original timeout evidence is outside this WSI inference log")
    report = _json(path)
    slot = report.get("slot")
    combined = str(report.get("error", "")) + "\n" + str(report.get("traceback", ""))
    if (report.get("status") != "failed" or report.get("wsi_id") != ctx.wsi_id
            or type(slot) is not int or slot not in range(4)
            or "TimeoutError" not in combined or "receive_json" not in combined
            or "inference_parallel.py" not in combined or "TileVerifier" not in combined
            or "__init__" not in combined or "ready = receive_json" not in combined):
        raise ValueError("evidence is not the original verifier startup timeout")
    return {"path": str(path.relative_to(Path(ctx.log_dir).resolve())),
            "sha256": base.digest(path), "slot": slot,
            "failure_kind": v1.RECOVERY_REASON}


def _original_timeout_evidence(ctx, v1_marker):
    rows = v1_marker.get("failure_evidence")
    if not isinstance(rows, list) or not rows:
        raise ValueError("V1 predecessor lacks original timeout evidence")
    observed = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
                "path", "sha256", "slot", "failure_kind"}:
            raise ValueError("invalid V1 timeout evidence record")
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid V1 timeout evidence path")
        current = _original_timeout_record(ctx, Path(ctx.log_dir) / relative)
        if current != row:
            raise ValueError("original timeout evidence changed after V1")
        observed.append(current)
    if len({row["path"] for row in observed}) != len(observed):
        raise ValueError("duplicate original timeout evidence")
    if ([row["sha256"] for row in observed]
            != [_authorized(ctx)["original_timeout_sha256"]]):
        raise ValueError("original timeout is outside the fixed historical allowlist")
    return observed


def _tile0_evidence(ctx, runner_sha):
    tiles = pq.read_table(Path(ctx.manifest_dir) / "tiles.parquet").to_pylist()
    ordinal_zero = [tile for tile in tiles if int(tile["tile_ordinal"]) == 0]
    if len(ordinal_zero) != 1:
        raise ValueError("recovery requires exactly one frozen ordinal-zero tile")
    tile = ordinal_zero[0]
    receipt_path = Path(ctx.result_dir) / "compact/raw" / (tile["tile_id"] + ".complete.json")
    intent_path = base.intent_path(ctx, tile)
    replay_path = Path(ctx.result_dir) / "first_tile_replay.json"
    if not all(path.is_file() for path in (receipt_path, intent_path, replay_path)):
        raise ValueError("recovery requires committed tile zero, intent and first replay")
    receipt, intent, replay = map(_json, (receipt_path, intent_path, replay_path))
    binding = receipt.get("binding")
    if (receipt.get("status") != "complete" or receipt.get("tile") != tile
            or receipt.get("independent_raw_verification", {}).get("passed") is not True
            or not isinstance(binding, dict)):
        raise ValueError("committed ordinal-zero receipt is not reusable")
    base.require_intent(intent, receipt, tile, binding, runner_sha, ctx.wsi_id)
    receipt_sha = base.digest(receipt_path)
    if (replay.get("status") != "complete" or replay.get("passed") is not True
            or replay.get("tile_id") != tile["tile_id"]
            or replay.get("tile_receipt_sha256") != receipt_sha
            or replay.get("binding") != binding):
        raise ValueError("first-tile replay does not bind committed tile zero")
    return {"tile_id": tile["tile_id"], "tile_ordinal": 0,
            "receipt_sha256": receipt_sha, "intent_sha256": base.digest(intent_path),
            "first_tile_replay_sha256": base.digest(replay_path),
            "base_runner_sha256": runner_sha}


def _eof_failure_evidence(ctx, receipt_value, stdout_value, runner_sha):
    receipt_path = _regular(receipt_value, "V1 EOF parent receipt")
    log_root = Path(ctx.log_dir).resolve()
    inference_root = (Path(ctx.log_dir) / "inference" / ctx.wsi_id).resolve()
    if (not receipt_path.is_relative_to(inference_root)
            or receipt_path.name != "receipt.json"):
        raise ValueError("V1 EOF parent receipt is outside a canonical attempt")
    receipt = _json(receipt_path)
    slot = receipt.get("slot")
    combined = str(receipt.get("error", "")) + "\n" + str(receipt.get("traceback", ""))
    if (receipt.get("status") != "failed" or receipt.get("wsi_id") != ctx.wsi_id
            or type(slot) is not int or slot not in range(4)
            or receipt.get("runner_sha256") != runner_sha
            or receipt.get("tiles_completed_this_attempt") != 0
            or receipt.get("tiles_resumed") != 0
            or "EOFError" not in combined
            or "owned tile verifier connection ended" not in combined
            or "inference_parallel_recovery_v1.py" not in combined
            or "ready = base.receive_json" not in combined
            or "_startup_deadline()" not in combined):
        raise ValueError("parent receipt is not the V1 child-startup EOF failure")
    stdout_path = _regular(stdout_value, "V1 failed child stdout")
    expected_stdout = (receipt_path.parent / "verifier/stdout.log").resolve()
    if stdout_path != expected_stdout:
        raise ValueError("V1 child stdout does not belong to the failed parent attempt")
    if stdout_path.stat().st_size <= 0 or stdout_path.stat().st_size > 1_000_000:
        raise ValueError("V1 child stdout has an invalid bounded extent")
    child = stdout_path.read_text(errors="replace")
    required = ("inference_parallel_recovery_v1.py", "require_recovery_runner",
                "storage_binding(ctx)", "AttributeError", "_storage_route")
    if any(text not in child for text in required):
        raise ValueError("child stdout does not prove the missing storage context")
    authorized = _authorized(ctx)
    if base.digest(receipt_path) != authorized["v1_eof_parent_sha256"]:
        raise ValueError("V1 EOF parent receipt is outside the fixed historical allowlist")
    if base.digest(stdout_path) != authorized["v1_eof_child_sha256"]:
        raise ValueError("V1 EOF child stdout is outside the fixed historical allowlist")
    return {
        "parent_receipt": {"path": str(receipt_path.relative_to(log_root)),
                           "sha256": base.digest(receipt_path)},
        "child_stdout": {"path": str(stdout_path.relative_to(log_root)),
                         "sha256": base.digest(stdout_path)},
        "slot": slot,
        "attempt": str(receipt_path.parent.relative_to(log_root)),
        "failure_kind": RECOVERY_REASON,
        "tiles_completed_this_attempt": 0,
        "tiles_resumed": 0,
        "ended_UTC": receipt.get("ended_UTC"),
    }


def _control_binding(ctx):
    result = {}
    for relative in CONTROL_SOURCES:
        result[relative] = base.digest(_source_path(ctx, relative, "V2 control source"))
    return result


def _v1_source_revision(ctx):
    relative = Path("engineering/runtime_recovery_20260918/source_revision.json")
    path = _regular(Path(ctx.provenance_dir) / relative,
                    "V1 source revision receipt")
    authorized = _authorized(ctx)
    if base.digest(path) != authorized["v1_source_revision_sha256"]:
        raise ValueError("V1 source revision is outside the fixed historical allowlist")
    value = _json(path)
    sources = value.get("source_sha256", {})
    tests = value.get("tests")
    if (value.get("schema") != "v16_3t_runtime_recovery_source_revision.1"
            or not isinstance(sources, dict)
            or sources.get(V1_MODULE_RELATIVE) != authorized["v1_wrapper_sha256"]
            or any(sources.get(name) != sha for name, sha in
                   authorized["historical_controls"].items()
                   if name in V1_SOURCE_REVISION_CONTROLS)
            or not isinstance(tests, list)
            or sum(row.get("test_count", -1) for row in tests) != 117
            or any(row.get("passed") is not True for row in tests)):
        raise ValueError("V1 source revision receipt contents changed")
    return {"path": str(relative), "sha256": base.digest(path),
            "schema": value["schema"], "passed_test_count": 117}


def _predecessor_validation_receipt(ctx, value, predecessor, eof, clean_stop):
    path = _regular(value, "V1 failed-predecessor validation receipt")
    root = (Path(ctx.provenance_dir)
            / "engineering/runtime_recovery_v2_20260918").resolve()
    if not path.is_relative_to(root) or not path.name.startswith("v1_failed_predecessor_"):
        raise ValueError("predecessor receipt is outside its exact engineering namespace")
    authorized = _authorized(ctx)
    if base.digest(path) != authorized["predecessor_receipt_sha256"]:
        raise ValueError("predecessor receipt is outside the fixed historical allowlist")
    value_json = _json(path)
    v1_record = value_json.get("v1_marker", {})
    parent = value_json.get("parent_failure", {})
    child = value_json.get("child_failure", {})
    stop = value_json.get("clean_stop", {})
    v1_path = (Path(ctx.manifest_dir) / V1_MARKER_NAME).resolve()
    parent_path = (Path(ctx.log_dir) / eof["parent_receipt"]["path"]).resolve()
    child_path = (Path(ctx.log_dir) / eof["child_stdout"]["path"]).resolve()
    if (value_json.get("schema") != "v16_3t_recovery_v1_failed_predecessor.1"
            or value_json.get("status") != "validated_failed_before_scientific_commit"
            or value_json.get("wsi_id") != ctx.wsi_id
            or value_json.get("controller_lock_held") is not True
            or value_json.get("other_route_python_processes") != []
            or value_json.get("canonical_raw_receipts") != 901
            or value_json.get("canonical_parallel_intents") != 901
            or value_json.get("latest_canonical_mtime_before_attempt") is not True
            or value_json.get("scientific_commit_in_failed_attempt") is not False
            or value_json.get("old_runner_marker_changed") is not False
            or value_json.get("scientific_rules_changed") is not False):
        raise ValueError("predecessor receipt does not prove a quiescent failed V1 attempt")
    if (v1_record.get("path") != str(v1_path)
            or v1_record.get("sha256") != predecessor["marker_sha256"]
            or v1_record.get("schema") != v1.SCHEMA
            or v1_record.get("base_runner_sha256") != authorized["base_marker_sha256"]
            or v1_record.get("wrapper_sha256") != predecessor["wrapper_implementation_sha256"]
            or v1_record.get("historical_control_sha256") != authorized["historical_controls"]):
        raise ValueError("predecessor receipt V1 identity changed")
    if (parent.get("path") != str(parent_path)
            or parent.get("sha256") != eof["parent_receipt"]["sha256"]
            or parent.get("tiles_completed_this_attempt") != 0
            or parent.get("tiles_resumed") != 0
            or child.get("path") != str(child_path)
            or child.get("sha256") != eof["child_stdout"]["sha256"]
            or child.get("exception") != "scientific base TaskContext lacks storage route state"):
        raise ValueError("predecessor receipt EOF evidence changed")
    if stop != clean_stop:
        raise ValueError("predecessor receipt clean-stop evidence changed")
    return {"path": str(path.relative_to(Path(ctx.provenance_dir).resolve())),
            "sha256": base.digest(path), "schema": value_json["schema"],
            "status": value_json["status"], "canonical_raw_receipts": 901,
            "canonical_parallel_intents": 901,
            "scientific_commit_in_failed_attempt": False}


def _validate_stop_receipt(ctx, value, expected_sha=None, require_primary=False,
                           eof_ended_utc=None):
    path = _regular(value, "latest controller stop receipt")
    primary = (Path(ctx.results_dir) / "stop_receipt.json").resolve()
    archive_root = (Path(ctx.provenance_dir) / "resumed_failure_stops").resolve()
    if require_primary and path != primary:
        raise ValueError("V2 adoption requires the latest canonical stop receipt")
    if path != primary and not path.is_relative_to(archive_root):
        raise ValueError("stop receipt is outside its canonical or archived location")
    receipt_sha = base.digest(path)
    if receipt_sha != _authorized(ctx)["clean_stop_sha256"]:
        raise ValueError("clean stop is outside the fixed historical allowlist")
    if expected_sha is not None and receipt_sha != expected_sha:
        raise ValueError("latest stopped-controller receipt hash changed")
    receipt = _json(path)
    audit = receipt.get("process_stop_audit")
    reason = str(receipt.get("reason", ""))
    if (receipt.get("schema") != "v16_3t_stop_receipt.1"
            or receipt.get("status") != "engineering_failure"
            or receipt.get("objective_complete") is not False
            or receipt.get("own_workers_stopped") is not True
            or receipt.get("process_stop_audit_status") != "controller_audited_owned_workers_stopped"
            or not isinstance(audit, dict)
            or "EOFError" not in reason
            or "owned tile verifier connection ended" not in reason):
        raise ValueError("V2 requires the clean controller stop caused by the V1 EOF")
    if (eof_ended_utc is not None and isinstance(receipt.get("UTC"), str)
            and receipt["UTC"] < eof_ended_utc):
        raise ValueError("controller stop predates the bound EOF attempt")
    audit_path = _regular(audit.get("path", ""), "latest controller stop audit")
    if not audit_path.is_relative_to(Path(ctx.provenance_dir).resolve()):
        raise ValueError("controller stop audit is outside provenance")
    if base.digest(audit_path) != audit.get("sha256"):
        raise ValueError("controller stop audit binding changed")
    if audit["sha256"] != _authorized(ctx)["clean_stop_audit_sha256"]:
        raise ValueError("clean stop audit is outside the fixed historical allowlist")
    audit_record = _json(audit_path)
    if (audit_record.get("schema") != "v16_3t_controller_owned_stop_audit.1"
            or audit_record.get("passed") is not True
            or audit_record.get("own_workers_stopped") is not True
            or audit_record.get("live_owned_worker_processes") != []):
        raise ValueError("controller stop audit does not prove clean shutdown")
    return {"canonical_path": str(primary), "sha256": receipt_sha,
            "status": receipt["status"], "reason": receipt.get("reason"),
            "archive_on_same_task_resume": True,
            "process_stop_audit": {"path": str(audit_path), "sha256": audit["sha256"]}}


def _find_bound_stop_receipt(ctx, marker, eof_ended_utc):
    expected = marker.get("latest_clean_stop_evidence")
    if not isinstance(expected, dict) or not isinstance(expected.get("sha256"), str):
        raise ValueError("V2 marker lacks clean stop evidence")
    primary = Path(ctx.results_dir) / "stop_receipt.json"
    candidates = [primary] if primary.is_file() else []
    archive = Path(ctx.provenance_dir) / "resumed_failure_stops"
    if archive.exists():
        candidates.extend(archive.glob("*/stop_receipt.json"))
    matching = [path for path in candidates
                if not path.is_symlink() and base.digest(path) == expected["sha256"]]
    if len(matching) != 1:
        raise ValueError("exact V2 stopped-controller receipt is not uniquely retained")
    observed = _validate_stop_receipt(ctx, matching[0], expected["sha256"],
                                      eof_ended_utc=eof_ended_utc)
    if observed != expected:
        raise ValueError("V2 stopped-controller evidence changed")
    return matching[0]


def _eof_paths_from_marker(ctx, marker):
    row = marker.get("v1_eof_failure_evidence")
    if not isinstance(row, dict):
        raise ValueError("V2 marker lacks V1 EOF evidence")
    paths = []
    for key in ("parent_receipt", "child_stdout"):
        item = row.get(key)
        if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
            raise ValueError("invalid V1 EOF evidence path record")
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid V1 EOF evidence relative path")
        paths.append(Path(ctx.log_dir) / relative)
    return paths


def _predecessor_path_from_marker(ctx, marker):
    row = marker.get("failed_predecessor_validation_receipt")
    if not isinstance(row, dict) or not isinstance(row.get("path"), str):
        raise ValueError("V2 marker lacks the pre-cutover predecessor receipt")
    relative = Path(row["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("invalid predecessor receipt relative path")
    return Path(ctx.provenance_dir) / relative


def _expected_marker(ctx, eof_receipt_path, eof_stdout_path,
                     predecessor_receipt_path, stop_receipt_path,
                     require_primary_stop=False):
    runner_sha, frozen = _base_identity(ctx)
    predecessor, v1_marker = _v1_predecessor(ctx, runner_sha, frozen)
    original = _original_timeout_evidence(ctx, v1_marker)
    tile0 = _tile0_evidence(ctx, runner_sha)
    if v1_marker.get("tile0_resume_evidence") != tile0:
        raise ValueError("V1 predecessor no longer binds the committed tile zero")
    eof = _eof_failure_evidence(ctx, eof_receipt_path, eof_stdout_path, runner_sha)
    wrapper = _wrapper_path(ctx)
    clean_stop = _validate_stop_receipt(
        ctx, stop_receipt_path, require_primary=require_primary_stop,
        eof_ended_utc=eof.get("ended_UTC"))
    predecessor_receipt = _predecessor_validation_receipt(
        ctx, predecessor_receipt_path, predecessor, eof, clean_stop)
    return {
        "schema": SCHEMA,
        "wsi_id": ctx.wsi_id,
        "reason": RECOVERY_REASON,
        "base_runner_marker": BASE_MARKER_NAME,
        "base_runner_marker_sha256": runner_sha,
        "base_runner_schema": frozen["schema"],
        "base_runner_implementation_sha256": frozen["runner_implementation_sha256"],
        "failed_predecessor_recovery_v1": predecessor,
        "failed_predecessor_validation_receipt": predecessor_receipt,
        "v1_source_revision": _v1_source_revision(ctx),
        "original_timeout_failure_evidence": original,
        "v1_eof_failure_evidence": eof,
        "recovery_wrapper_implementation_sha256": {MODULE_RELATIVE: base.digest(wrapper)},
        "verifier_child_context": "storage_context.TaskContext",
        "verifier_startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
        "verifier_first_request_timeout_seconds": FIRST_REQUEST_TIMEOUT_SECONDS,
        "verifier_tile_rpc_timeout_seconds": TILE_TIMEOUT_SECONDS,
        "parent_independent_D_initialization": "lazy_after_committed_tile0_resume",
        "child_independent_D_verification": "unchanged_complete_original_arrays",
        "scientific_receipts_keep_base_runner_sha256": True,
        "base_and_v1_markers_preserved": True,
        "storage_binding": storage_binding(ctx),
        "controller_and_entry_source_sha256": _control_binding(ctx),
        "latest_clean_stop_evidence": clean_stop,
        "tile0_resume_evidence": tile0,
    }


def freeze_recovery_runner(ctx, eof_receipt_path, eof_stdout_path,
                           predecessor_receipt_path, stop_receipt_path=None):
    """Create only the separate V2 marker through the shared task budget."""
    marker = _marker_path(ctx)
    before_base = base.digest(Path(ctx.manifest_dir) / BASE_MARKER_NAME)
    before_v1 = base.digest(Path(ctx.manifest_dir) / V1_MARKER_NAME)
    stop_receipt_path = stop_receipt_path or (Path(ctx.results_dir) / "stop_receipt.json")
    expected = _expected_marker(ctx, eof_receipt_path, eof_stdout_path,
                                predecessor_receipt_path, stop_receipt_path,
                                require_primary_stop=True)
    if marker.exists() or marker.is_symlink():
        observed = _json(_regular(marker, "V2 recovery marker"))
        if set(observed) != set(expected) | {"UTC"} or {
                key: observed[key] for key in expected} != expected:
            raise ValueError("existing V2 recovery marker differs")
    else:
        base.json_artifact(ctx, marker, {**expected, "UTC": base.now()})
    if base.digest(Path(ctx.manifest_dir) / BASE_MARKER_NAME) != before_base:
        raise ValueError("base runner marker changed while adopting V2")
    if base.digest(Path(ctx.manifest_dir) / V1_MARKER_NAME) != before_v1:
        raise ValueError("V1 recovery marker changed while adopting V2")
    return require_recovery_runner(ctx)


def require_recovery_runner(ctx):
    marker_path = _regular(_marker_path(ctx), "V2 recovery marker")
    marker = _json(marker_path)
    eof_receipt, eof_stdout = _eof_paths_from_marker(ctx, marker)
    predecessor_receipt = _predecessor_path_from_marker(ctx, marker)
    eof_ended = marker.get("v1_eof_failure_evidence", {}).get("ended_UTC")
    stop_receipt = _find_bound_stop_receipt(ctx, marker, eof_ended)
    expected = _expected_marker(ctx, eof_receipt, eof_stdout,
                                predecessor_receipt, stop_receipt)
    if set(marker) != set(expected) | {"UTC"}:
        raise ValueError("V2 recovery marker fields changed")
    if ({key: marker[key] for key in expected} != expected
            or not isinstance(marker.get("UTC"), str)):
        raise ValueError("V2 recovery marker identity changed")
    return base.digest(marker_path), marker


def select_worker_module(ctx, base_module):
    root = Path(ctx.manifest_dir)
    found = {path.name for path in root.glob("parallel_runner_recovery*")
             if path.exists() or path.is_symlink()}
    if not found:
        return base_module
    expected = {V1_MARKER_NAME, MARKER_NAME}
    if found != expected:
        raise ValueError("V2 requires exactly the immutable V1+V2 recovery marker chain")
    if base_module != "inference_parallel":
        raise ValueError("V2 recovery marker cannot replace another runner family")
    require_recovery_runner(ctx)
    return MODULE_NAME


def _startup_deadline():
    return time.monotonic() + STARTUP_TIMEOUT_SECONDS


def _first_request_deadline():
    return time.monotonic() + FIRST_REQUEST_TIMEOUT_SECONDS


def _tile_deadline():
    return time.monotonic() + TILE_TIMEOUT_SECONDS


class LazyIndependentPatchD:
    def __init__(self, task, factory=None):
        self._task = task
        self._factory = factory or IndependentPatchD
        self._oracle = None

    @property
    def materialized(self):
        return self._oracle is not None

    def _get(self):
        if self._oracle is None:
            self._oracle = self._factory(self._task)
        return self._oracle

    def __getattr__(self, name):
        return getattr(self._get(), name)


def verifier_server(fd, wsi_id, data_root, source_root, slot, runner_sha,
                    recovery_sha, wrapper_sha, attempt):
    limits = base.scientific.configure_process()
    if os.environ.get("CUDA_VISIBLE_DEVICES") or os.sched_getaffinity(0) != {14 + slot}:
        raise ValueError("V2 verifier must be CPU-only on its fixed affinity")
    # The only context fix relative to V1: retain the immutable storage route.
    ctx = StorageTaskContext.from_wsi(wsi_id, data_root=data_root, source_root=source_root)
    actual_runner_sha, _ = _base_identity(ctx)
    actual_recovery_sha, recovery_marker = require_recovery_runner(ctx)
    actual_wrapper_sha = recovery_marker["recovery_wrapper_implementation_sha256"][MODULE_RELATIVE]
    if (actual_runner_sha != runner_sha or actual_recovery_sha != recovery_sha
            or actual_wrapper_sha != wrapper_sha):
        raise ValueError("V2 verifier identity differs")
    cfg = _json(Path(ctx.manifest_dir) / "inference_config.json")
    from ..v16_3p.runtime_identity import require_runtime
    runtime = require_runtime()
    if runtime != cfg["runtime_id"]:
        raise ValueError("V2 verifier numeric runtime differs")
    binding = base.scientific_binding(ctx, cfg, cfg["GPU_UUIDs"][slot], runtime)
    tiles = {int(tile["tile_ordinal"]): tile for tile in
             pq.read_table(Path(ctx.manifest_dir) / "tiles.parquet").to_pylist()}
    sock = socket.socket(fileno=fd)
    task_name = "parallel_verifier_recovery_v2/" + wsi_id + "/slot" + str(slot)
    resource_path = Path(attempt) / "verifier/resources.jsonl"
    with base.AbsoluteMonitor(ctx, task_name, resource_path):
        try:
            oracle = IndependentPatchD(ctx.task)
            base.send_json(sock, {"kind": "ready", "runner_sha256": runner_sha,
                "recovery_v2_marker_sha256": recovery_sha,
                "recovery_v2_wrapper_sha256": wrapper_sha,
                "pid": os.getpid(), "slot": slot}, _tile_deadline())
            first_request = True
            while True:
                wait_deadline = _first_request_deadline() if first_request else _tile_deadline()
                header = base.receive_json(sock, wait_deadline)
                first_request = False
                if header == {"kind": "stop", "runner_sha256": runner_sha}:
                    break
                deadline = _tile_deadline()
                try:
                    base.validate_wire_header(header)
                    tile = header["tile"]
                    ordinal = int(tile["tile_ordinal"])
                    if (header["runner_sha256"] != runner_sha
                            or header["scientific_binding"] != binding
                            or tile != tiles.get(ordinal) or ordinal % 4 != slot
                            or ordinal == 0):
                        raise ValueError("V2 verifier task differs from frozen binding")
                    table, arrays = base.receive_tile(sock, header, deadline)
                    verified = verify_detection_tile(ctx, tile, table, arrays, oracle=oracle)
                    base.send_json(sock, {"kind": "verified",
                        "request_sha256": header["request_sha256"],
                        "runner_sha256": runner_sha, "tile_id": tile["tile_id"],
                        "verification": verified}, deadline)
                    del table, arrays
                    gc.collect()
                except BaseException as error:
                    try:
                        base.send_json(sock, {"kind": "error", "error": repr(error),
                            "traceback": traceback.format_exc(),
                            "request_sha256": header.get("request_sha256")},
                            time.monotonic() + 10)
                    finally:
                        raise
        finally:
            sock.close()
    del limits


class RecoveryTileVerifier(base.TileVerifier):
    def __init__(self, ctx, slot, attempt, runner_sha):
        from ..v16_3p.runtime import PYTHON
        recovery_sha, marker = require_recovery_runner(ctx)
        wrapper_sha = marker["recovery_wrapper_implementation_sha256"][MODULE_RELATIVE]
        self.ctx, self.slot, self.runner_sha = ctx, slot, runner_sha
        self.recovery_sha, self.wrapper_sha = recovery_sha, wrapper_sha
        self.closed, self.pending = False, None
        self.output_failure = None
        self.reservation = self.output = self.process = self.thread = None
        local, remote = socket.socketpair()
        self.socket = local
        self.path = Path(attempt) / "verifier/stdout.log"
        try:
            self.reservation = ctx.budget.acquire(str(self.path.parent), 2_000_000)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.output = base.BoundedFile(self.path, 1_000_000)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = env["V16_3P_GPU_UUID"] = ""
            self.process = subprocess.Popen(["python"], executable=str(PYTHON),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                pass_fds=[remote.fileno()], env=env, cwd=ctx.source_root)
        except BaseException:
            local.close()
            remote.close()
            if self.output is not None:
                self.output.close()
            if self.reservation is not None:
                ctx.budget.release(self.reservation, "failed_retained")
            raise

        def drain():
            try:
                while True:
                    block = self.process.stdout.read(4096)
                    if not block:
                        break
                    self.output.write(block)
                    self.output.flush()
            except BaseException as error:
                self.output_failure = repr(error)
                if self.process.poll() is None:
                    self.process.terminate()

        code = ("import os,sys\nos.sched_setaffinity(0,[" + str(14 + slot)
                + "])\nsys.path.insert(0,'src')\n"
                + "from contextmotifsurv_v16.v16_3t.inference_parallel_recovery_v2 import verifier_server\n"
                + "verifier_server(" + ",".join(repr(value) for value in
                    (remote.fileno(), ctx.wsi_id, str(ctx.data_root), str(ctx.source_root), slot,
                     runner_sha, recovery_sha, wrapper_sha, str(attempt))) + ")\n")
        try:
            self.thread = threading.Thread(target=drain, daemon=True)
            self.thread.start()
            self.process.stdin.write(code.encode())
            self.process.stdin.close()
            remote.close()
            ready = base.receive_json(self.socket, _startup_deadline())
            expected = {"kind": "ready", "runner_sha256": runner_sha,
                        "recovery_v2_marker_sha256": recovery_sha,
                        "recovery_v2_wrapper_sha256": wrapper_sha,
                        "pid": self.process.pid, "slot": slot}
            if ready != expected:
                raise ValueError("V2 verifier failed explicit startup handshake")
        except BaseException as error:
            remote.close()
            try:
                self.close(abort=True)
            except BaseException as cleanup_error:
                error.add_note("V2 verifier startup cleanup failed: " + repr(cleanup_error))
            raise

    def submit(self, tile, table, arrays, binding):
        if self.pending is not None or self.process.poll() is not None or self.closed:
            raise RuntimeError("one in-flight V2 verifier request required")
        header, encoded_table, values = base.prepare_tile(
            tile, table, arrays, self.runner_sha, binding)
        deadline = _tile_deadline()
        base.send_json(self.socket, header, deadline)
        base._send_bytes(self.socket, encoded_table, deadline)
        for array in values:
            base._send_bytes(self.socket, array, deadline)
        self.pending = (header, deadline)
        return header


def gpu_worker_parallel(ctx, slot=0):
    """Run the exact old worker with only the separately bound V2 shim."""
    require_recovery_runner(ctx)
    if (base.TileVerifier is not _ORIGINAL_TILE_VERIFIER
            or base.IndependentPatchD is not _ORIGINAL_INDEPENDENT_PATCH_D):
        raise RuntimeError("base runner globals changed before V2 wrapper")
    base.TileVerifier = RecoveryTileVerifier
    base.IndependentPatchD = LazyIndependentPatchD
    try:
        return base.gpu_worker_parallel(ctx, slot)
    finally:
        base.TileVerifier = _ORIGINAL_TILE_VERIFIER
        base.IndependentPatchD = _ORIGINAL_INDEPENDENT_PATCH_D
