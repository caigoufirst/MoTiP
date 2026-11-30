"""Versioned recovery wrapper for an already frozen parallel inference runner.

This module is deliberately not a replacement runner.  It requires the exact
existing ``parallel_runner.json`` and continues to put that marker's digest in
tile intents and scientific receipts.  A second, explicit recovery marker
binds the wrapper, the observed verifier-startup timeout evidence and the
already committed ordinal-zero tile.

The only runtime differences are:

* the parent ready handshake and the child's first wait for a request allow
  3600 seconds; normal tile RPC remains at the original 600 seconds; and
* the parent-side ``IndependentPatchD`` object is lazy.  The recovery marker
  requires tile ordinal zero to be committed already, so subsequent tiles are
  still independently checked by the unchanged child verifier.

No code runs at import time and this module never creates its own marker.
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
from .storage_context import storage_binding
from .verification import IndependentPatchD, verify_detection_tile


SCHEMA = "v16_3t_parallel_inference_recovery.1"
MARKER_NAME = "parallel_runner_recovery_v1.json"
BASE_MARKER_NAME = "parallel_runner.json"
MODULE_NAME = "inference_parallel_recovery_v1"
MODULE_RELATIVE = "src/contextmotifsurv_v16/v16_3t/" + MODULE_NAME + ".py"
STARTUP_TIMEOUT_SECONDS = 3600
FIRST_REQUEST_TIMEOUT_SECONDS = 3600
TILE_TIMEOUT_SECONDS = base.TIMEOUT_SECONDS
RECOVERY_REASON = "base_tile_verifier_startup_handshake_timeout"

CONTROL_SOURCES = (
    "src/contextmotifsurv_v16/v16_3t/controller.py",
    "scripts/run_python_v16_3p.sh",
    "scripts/v16_3t_run.py",
    "scripts/v16_3t_infer.py",
)

_ORIGINAL_TILE_VERIFIER = base.TileVerifier
_ORIGINAL_INDEPENDENT_PATCH_D = base.IndependentPatchD


def _json(path):
    return json.loads(Path(path).read_text())


def _wrapper_path(ctx):
    supplied = Path(__file__)
    if supplied.is_symlink():
        raise ValueError("recovery wrapper source cannot be a symlink")
    actual = supplied.resolve()
    expected = (Path(ctx.source_root) / MODULE_RELATIVE).resolve()
    if actual != expected or not expected.is_file():
        raise ValueError("recovery wrapper is outside its exact source-root path")
    return expected


def _marker_path(ctx):
    return Path(ctx.manifest_dir) / MARKER_NAME


def _base_identity(ctx):
    marker = Path(ctx.manifest_dir) / BASE_MARKER_NAME
    marker_stat = marker.lstat()
    if not stat.S_ISREG(marker_stat.st_mode) or marker_stat.st_nlink != 1:
        raise ValueError("base parallel runner marker must be an unshared regular file")
    marker_sha, frozen = base.require_parallel_runner(ctx)
    if not marker.is_file() or base.digest(marker) != marker_sha:
        raise ValueError("base parallel runner marker identity changed")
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


def _failure_record(ctx, value):
    supplied = Path(value)
    supplied_stat = supplied.lstat()
    if (not stat.S_ISREG(supplied_stat.st_mode) or supplied_stat.st_nlink != 1
            or supplied.is_symlink()):
        raise ValueError("recovery failure evidence must be an unshared regular file")
    path = supplied.resolve()
    root = (Path(ctx.log_dir) / "inference" / ctx.wsi_id).resolve()
    if not path.is_relative_to(root):
        raise ValueError("recovery failure evidence is outside this WSI inference log")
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
            "failure_kind": RECOVERY_REASON}


def _failure_records(ctx, paths):
    records = sorted((_failure_record(ctx, path) for path in paths),
                     key=lambda row: (row["slot"], row["path"]))
    if not records or len({row["path"] for row in records}) != len(records):
        raise ValueError("one or more distinct verifier timeout receipts are required")
    return records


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
    if (receipt.get("status") != "complete"
            or receipt.get("tile") != tile
            or receipt.get("independent_raw_verification", {}).get("passed") is not True
            or not isinstance(binding, dict)):
        raise ValueError("committed ordinal-zero receipt is not reusable")
    base.require_intent(intent, receipt, tile, binding, runner_sha, ctx.wsi_id)
    receipt_sha = base.digest(receipt_path)
    if (replay.get("status") != "complete" or replay.get("passed") is not True
            or replay.get("tile_id") != tile["tile_id"]
            or replay.get("tile_receipt_sha256") != receipt_sha
            or replay.get("binding") != binding):
        raise ValueError("first-tile replay does not bind the committed ordinal-zero receipt")
    return {"tile_id": tile["tile_id"], "tile_ordinal": 0,
            "receipt_sha256": receipt_sha, "intent_sha256": base.digest(intent_path),
            "first_tile_replay_sha256": base.digest(replay_path),
            "base_runner_sha256": runner_sha}


def _control_binding(ctx):
    result = {}
    for relative in CONTROL_SOURCES:
        path = Path(ctx.source_root) / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError("recovery control source missing or linked: " + relative)
        result[relative] = base.digest(path)
    return result


def _validate_stop_receipt(ctx, path, expected_sha=None):
    supplied = Path(path)
    supplied_stat = supplied.lstat()
    if (not stat.S_ISREG(supplied_stat.st_mode) or supplied_stat.st_nlink != 1
            or supplied.is_symlink()):
        raise ValueError("stop receipt must be an unshared regular file")
    path = supplied.resolve()
    primary = (Path(ctx.results_dir) / "stop_receipt.json").resolve()
    archive_root = (Path(ctx.provenance_dir) / "resumed_failure_stops").resolve()
    if path != primary and not path.is_relative_to(archive_root):
        raise ValueError("stop receipt is outside its canonical or archived location")
    receipt_sha = base.digest(path)
    if expected_sha is not None and receipt_sha != expected_sha:
        raise ValueError("stopped-controller receipt hash changed")
    receipt = _json(path)
    audit = receipt.get("process_stop_audit")
    if (receipt.get("schema") != "v16_3t_stop_receipt.1"
            or receipt.get("status") not in ("engineering_failure", "storage_budget_block")
            or receipt.get("objective_complete") is not False
            or receipt.get("own_workers_stopped") is not True
            or receipt.get("process_stop_audit_status") != "controller_audited_owned_workers_stopped"
            or not isinstance(audit, dict)):
        raise ValueError("recovery requires a terminal engineering stop with owned workers stopped")
    audit_supplied = Path(audit.get("path", ""))
    audit_stat = audit_supplied.lstat()
    if (not stat.S_ISREG(audit_stat.st_mode) or audit_stat.st_nlink != 1
            or audit_supplied.is_symlink()):
        raise ValueError("controller stop audit must be an unshared regular file")
    audit_path = audit_supplied.resolve()
    if not audit_path.is_relative_to(Path(ctx.provenance_dir).resolve()) or not audit_path.is_file():
        raise ValueError("controller stop audit is outside provenance")
    if base.digest(audit_path) != audit.get("sha256"):
        raise ValueError("controller stop audit binding changed")
    audit_record = _json(audit_path)
    if (audit_record.get("schema") != "v16_3t_controller_owned_stop_audit.1"
            or audit_record.get("passed") is not True
            or audit_record.get("own_workers_stopped") is not True
            or audit_record.get("live_owned_worker_processes") != []):
        raise ValueError("controller stop audit does not prove clean owned-worker shutdown")
    return {"canonical_path": str(primary), "sha256": receipt_sha,
            "status": receipt["status"], "reason": receipt.get("reason"),
            "archive_on_same_task_resume": True,
            "process_stop_audit": {"path": str(audit_path), "sha256": audit["sha256"]}}


def _find_bound_stop_receipt(ctx, marker):
    expected = marker.get("stop_evidence")
    if not isinstance(expected, dict) or not isinstance(expected.get("sha256"), str):
        raise ValueError("recovery marker lacks stop evidence")
    primary = Path(ctx.results_dir) / "stop_receipt.json"
    candidates = [primary] if primary.is_file() else []
    archive = Path(ctx.provenance_dir) / "resumed_failure_stops"
    if archive.exists():
        candidates.extend(archive.glob("*/stop_receipt.json"))
    matching = [path for path in candidates if base.digest(path) == expected["sha256"]]
    if len(matching) != 1:
        raise ValueError("exact stopped-controller receipt is not uniquely retained")
    observed = _validate_stop_receipt(ctx, matching[0], expected["sha256"])
    if observed != expected:
        raise ValueError("stopped-controller evidence changed")
    return matching[0]


def _expected_marker(ctx, failure_paths, stop_receipt_path):
    runner_sha, frozen = _base_identity(ctx)
    wrapper = _wrapper_path(ctx)
    return {
        "schema": SCHEMA,
        "wsi_id": ctx.wsi_id,
        "reason": RECOVERY_REASON,
        "base_runner_marker": BASE_MARKER_NAME,
        "base_runner_marker_sha256": runner_sha,
        "base_runner_schema": frozen["schema"],
        "base_runner_implementation_sha256": frozen["runner_implementation_sha256"],
        "recovery_wrapper_implementation_sha256": {MODULE_RELATIVE: base.digest(wrapper)},
        "verifier_startup_timeout_seconds": STARTUP_TIMEOUT_SECONDS,
        "verifier_first_request_timeout_seconds": FIRST_REQUEST_TIMEOUT_SECONDS,
        "verifier_tile_rpc_timeout_seconds": TILE_TIMEOUT_SECONDS,
        "parent_independent_D_initialization": "lazy_after_committed_tile0_resume",
        "child_independent_D_verification": "unchanged_complete_original_arrays",
        "scientific_receipts_keep_base_runner_sha256": True,
        "base_marker_preserved": True,
        "storage_binding": storage_binding(ctx),
        "controller_and_entry_source_sha256": _control_binding(ctx),
        "failure_evidence": _failure_records(ctx, failure_paths),
        "stop_evidence": _validate_stop_receipt(ctx, stop_receipt_path),
        "tile0_resume_evidence": _tile0_evidence(ctx, runner_sha),
    }


def freeze_recovery_runner(ctx, failure_paths, stop_receipt_path=None):
    """Create only the separate recovery marker through the task budget."""
    marker = _marker_path(ctx)
    before = base.digest(Path(ctx.manifest_dir) / BASE_MARKER_NAME)
    stop_receipt_path = stop_receipt_path or (Path(ctx.results_dir) / "stop_receipt.json")
    expected = _expected_marker(ctx, failure_paths, stop_receipt_path)
    if marker.exists():
        observed = _json(marker)
        if set(observed) != set(expected) | {"UTC"} or {k: observed[k] for k in expected} != expected:
            raise ValueError("existing recovery marker differs")
    else:
        base.json_artifact(ctx, marker, {**expected, "UTC": base.now()})
    if base.digest(Path(ctx.manifest_dir) / BASE_MARKER_NAME) != before:
        raise ValueError("base runner marker changed while adopting recovery wrapper")
    return require_recovery_runner(ctx)


def _paths_from_marker(ctx, marker):
    rows = marker.get("failure_evidence")
    if not isinstance(rows, list) or not rows:
        raise ValueError("recovery marker lacks failure evidence")
    paths = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "sha256", "slot", "failure_kind"}:
            raise ValueError("invalid recovery evidence record")
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid recovery evidence relative path")
        paths.append(Path(ctx.log_dir) / relative)
    return paths


def require_recovery_runner(ctx):
    marker_path = _marker_path(ctx)
    if not marker_path.is_file():
        raise ValueError("explicit recovery marker required")
    marker_stat = marker_path.lstat()
    if (not stat.S_ISREG(marker_stat.st_mode) or marker_stat.st_nlink != 1
            or marker_path.is_symlink()):
        raise ValueError("recovery marker must be an unshared regular file")
    marker = _json(marker_path)
    stop_receipt_path = _find_bound_stop_receipt(ctx, marker)
    expected = _expected_marker(ctx, _paths_from_marker(ctx, marker), stop_receipt_path)
    if set(marker) != set(expected) | {"UTC"}:
        raise ValueError("recovery marker fields changed")
    if {key: marker[key] for key in expected} != expected or not isinstance(marker.get("UTC"), str):
        raise ValueError("recovery marker identity changed")
    return base.digest(marker_path), marker


def select_worker_module(ctx, base_module):
    """Small controller hook: only old primary parallel runners may recover."""
    marker = _marker_path(ctx)
    if not marker.exists():
        return base_module
    if base_module != "inference_parallel":
        raise ValueError("recovery marker cannot replace another runner family")
    require_recovery_runner(ctx)
    return MODULE_NAME


def _startup_deadline():
    return time.monotonic() + STARTUP_TIMEOUT_SECONDS


def _first_request_deadline():
    return time.monotonic() + FIRST_REQUEST_TIMEOUT_SECONDS


def _tile_deadline():
    return time.monotonic() + TILE_TIMEOUT_SECONDS


class LazyIndependentPatchD:
    """Defer the parent oracle; the marker proves tile zero is already done."""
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
    """Old child science and topology with an explicit recovery deadline."""
    limits = base.scientific.configure_process()
    if os.environ.get("CUDA_VISIBLE_DEVICES") or os.sched_getaffinity(0) != {14 + slot}:
        raise ValueError("recovery verifier must be CPU-only on its fixed affinity")
    ctx = base.TaskContext.from_wsi(wsi_id, data_root=data_root, source_root=source_root)
    actual_runner_sha, _ = base.require_parallel_runner(ctx)
    actual_recovery_sha, recovery_marker = require_recovery_runner(ctx)
    actual_wrapper_sha = recovery_marker["recovery_wrapper_implementation_sha256"][MODULE_RELATIVE]
    if (actual_runner_sha != runner_sha or actual_recovery_sha != recovery_sha
            or actual_wrapper_sha != wrapper_sha):
        raise ValueError("recovery verifier identity differs")
    cfg = _json(Path(ctx.manifest_dir) / "inference_config.json")
    from ..v16_3p.runtime_identity import require_runtime
    runtime = require_runtime()
    if runtime != cfg["runtime_id"]:
        raise ValueError("recovery verifier numeric runtime differs")
    binding = base.scientific_binding(ctx, cfg, cfg["GPU_UUIDs"][slot], runtime)
    tiles = {int(tile["tile_ordinal"]): tile for tile in
             pq.read_table(Path(ctx.manifest_dir) / "tiles.parquet").to_pylist()}
    sock = socket.socket(fileno=fd)
    task_name = "parallel_verifier_recovery/" + wsi_id + "/slot" + str(slot)
    resource_path = Path(attempt) / "verifier/resources.jsonl"
    with base.AbsoluteMonitor(ctx, task_name, resource_path):
        try:
            # This construction caused the old 600-second parent handshake to
            # expire.  It is now visible in the existing bounded monitor.
            oracle = IndependentPatchD(ctx.task)
            base.send_json(sock, {"kind": "ready", "runner_sha256": runner_sha,
                "recovery_marker_sha256": recovery_sha,
                "recovery_wrapper_sha256": wrapper_sha,
                "pid": os.getpid(), "slot": slot}, _tile_deadline())
            first_request = True
            while True:
                wait_deadline = _first_request_deadline() if first_request else _tile_deadline()
                header = base.receive_json(sock, wait_deadline)
                first_request = False
                if header == {"kind": "stop", "runner_sha256": runner_sha}:
                    break
                # Only the idle wait for the first request is extended.  Once
                # its header arrives, all payload, science and response work
                # retains the old per-tile 600-second deadline.
                deadline = _tile_deadline()
                try:
                    base.validate_wire_header(header)
                    tile = header["tile"]
                    ordinal = int(tile["tile_ordinal"])
                    if (header["runner_sha256"] != runner_sha or header["scientific_binding"] != binding
                            or tile != tiles.get(ordinal) or ordinal % 4 != slot or ordinal == 0):
                        raise ValueError("recovery verifier task differs from frozen slot/tile binding")
                    table, arrays = base.receive_tile(sock, header, deadline)
                    verified = verify_detection_tile(ctx, tile, table, arrays, oracle=oracle)
                    base.send_json(sock, {"kind": "verified", "request_sha256": header["request_sha256"],
                        "runner_sha256": runner_sha, "tile_id": tile["tile_id"],
                        "verification": verified}, deadline)
                    del table, arrays
                    gc.collect()
                except BaseException as error:
                    try:
                        base.send_json(sock, {"kind": "error", "error": repr(error),
                            "traceback": traceback.format_exc(),
                            "request_sha256": header.get("request_sha256")}, time.monotonic() + 10)
                    finally:
                        raise
        finally:
            sock.close()
    del limits


class RecoveryTileVerifier(base.TileVerifier):
    def __init__(self, ctx, slot, attempt, runner_sha):
        from ..v16_3p.runtime import PYTHON
        recovery_sha, recovery_marker = require_recovery_runner(ctx)
        wrapper_sha = recovery_marker["recovery_wrapper_implementation_sha256"][MODULE_RELATIVE]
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
            self.process = subprocess.Popen(["python"], executable=str(PYTHON), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=[remote.fileno()],
                env=env, cwd=ctx.source_root)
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
                + "from contextmotifsurv_v16.v16_3t.inference_parallel_recovery_v1 import verifier_server\n"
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
                        "recovery_marker_sha256": recovery_sha,
                        "recovery_wrapper_sha256": wrapper_sha,
                        "pid": self.process.pid, "slot": slot}
            if ready != expected:
                raise ValueError("recovery verifier failed explicit startup handshake")
        except BaseException as error:
            remote.close()
            try:
                self.close(abort=True)
            except BaseException as cleanup_error:
                error.add_note("recovery verifier startup cleanup failed: " + repr(cleanup_error))
            raise

    def submit(self, tile, table, arrays, binding):
        if self.pending is not None or self.process.poll() is not None or self.closed:
            raise RuntimeError("one in-flight recovery verifier request required")
        header, encoded_table, values = base.prepare_tile(tile, table, arrays, self.runner_sha, binding)
        deadline = _tile_deadline()
        base.send_json(self.socket, header, deadline)
        base._send_bytes(self.socket, encoded_table, deadline)
        for array in values:
            base._send_bytes(self.socket, array, deadline)
        self.pending = (header, deadline)
        return header


def gpu_worker_parallel(ctx, slot=0):
    """Run the exact old worker through the separately bound recovery shim."""
    require_recovery_runner(ctx)
    if (base.TileVerifier is not _ORIGINAL_TILE_VERIFIER
            or base.IndependentPatchD is not _ORIGINAL_INDEPENDENT_PATCH_D):
        raise RuntimeError("base runner globals changed before recovery wrapper")
    base.TileVerifier = RecoveryTileVerifier
    base.IndependentPatchD = LazyIndependentPatchD
    try:
        return base.gpu_worker_parallel(ctx, slot)
    finally:
        base.TileVerifier = _ORIGINAL_TILE_VERIFIER
        base.IndependentPatchD = _ORIGINAL_INDEPENDENT_PATCH_D
