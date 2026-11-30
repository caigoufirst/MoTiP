"""Official CuPy algorithm, batch4, eight-tile bound and asynchronous cohorts.
Only fresh WSIs can adopt this configuration; prior batch=1 remains immutable.
"""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
import fcntl
import gc
import hashlib
import inspect
import json
import os
import re
import socket
import stat as stat_module
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import inference as scientific
from . import throughput_compute as throughput
from .throughput_commit import commit_pair
from .batch4_compute import FourTileCompute, cohorts, cohort_binding, replay_first, COHORT_POLICY
from .official_pipeline import OfficialBatchCompute
from .official_cupy_worker import CupyPostprocessor
from .official_cupy import POLICY, upstream_binding
from .budget import BoundedFile, now
from .context import PatchStateOracle, digest
from .storage_context import TaskContext, storage_binding
from .runtime import Monitor
from .setup import json_artifact
from .verification import IndependentPatchD, verify_detection_tile

SCHEMA = "v16_3t_parallel_runner_spill_official.1"
RUNNER_MANIFEST = 'parallel_runner_spill_official.json'
OTHER_RUNNER_MANIFESTS = ('parallel_runner_batch4.json', 'parallel_runner_spill_batch4.json', 'parallel_runner_official.json', 'parallel_runner.json', 'parallel_runner_spill.json', 'parallel_runner_lean.json', 'parallel_runner_spill_lean.json', 'parallel_runner_throughput.json', 'parallel_runner_spill_throughput.json', 'parallel_runner_batch4.json')
INTENT_SCHEMA = "v16_3t_parallel_verified_tile_intent.1"
WIRE_SCHEMA = "v16_3t_parallel_tile_wire.1"
MAX_PENDING = 8
MAX_TILE_BYTES = 512 << 20
MAX_TABLE_BYTES = 64 << 20
MAX_HEADER_BYTES = 1 << 20
CHUNK_BYTES = 1 << 20
TIMEOUT_SECONDS = 600
ARRAY_NAMES = {"instance_map", "rgb", "padding_mask", "tokens", "masks", "crops", "token_map"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False, default=lambda v: v.item() if hasattr(v, "item") else str(v)).encode()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def byte_view(value):
    # Flatten before casting: Python memoryview rejects zero-length multidimensional
    # arrays (valid empty-cell tiles carry tokens with shape (0, 1280)).
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)
    return memoryview(value).cast("B")


def scientific_code(ctx):
    return {str(p.relative_to(ctx.source_root)): digest(p) for p in
            [Path(scientific.__file__), Path(scientific.__file__).with_name("replay.py"),
             Path(scientific.__file__).with_name("context.py"), Path(scientific.__file__).with_name("verification.py")]}


def expected_runner(ctx):
    if Path(ctx.bulk_root) == Path(ctx.data_root):
        raise ValueError("spill runner requires an explicit overflow WSI route")
    if (any((ctx.manifest_dir / name).exists() or (ctx.manifest_dir / name).is_symlink()
            for name in OTHER_RUNNER_MANIFESTS)
            or any(path.name != RUNNER_MANIFEST for path in ctx.manifest_dir.glob("parallel_runner*"))):
        raise ValueError("another frozen runner must not be replaced by the lean spill runner")
    storage = storage_binding(ctx)
    if not isinstance(storage, dict) or not storage:
        raise ValueError("spill runner requires a fixed storage policy/route/source binding")
    cfg_path = ctx.manifest_dir / "inference_config.json"
    cfg = json.loads(cfg_path.read_text())
    tiles = pq.read_table(ctx.manifest_dir / "tiles.parquet").to_pandas()
    if (cfg["wsi_id"] != ctx.wsi_id or cfg["patient_id"] != ctx.patient_id or cfg["batch"] != 4
            or cfg.get("batch_grouping_policy") != COHORT_POLICY
            or cfg.get("execution_policy") != POLICY or cfg.get("official_cupy") != upstream_binding()
            or len(cfg["GPU_UUIDs"]) != 4 or len(set(cfg["GPU_UUIDs"])) != 4
            or scientific.BAD_GPU in cfg["GPU_UUIDs"]
            or digest(ctx.manifest_dir / "tiles.parquet") != cfg["tiles_sha256"]
            or len(tiles) != cfg["tile_count"] or not len(tiles)
            or not np.array_equal(tiles.tile_ordinal.to_numpy(), np.arange(len(tiles)))
            or not np.array_equal(tiles.gpu_slot.to_numpy(), tiles.tile_ordinal.to_numpy() % 4)
            or cfg["T_inference_implementation_sha256"] != digest(scientific.__file__)):
        raise ValueError("parallel runner requires unchanged four-slot frozen configuration")
    sources = [Path(__file__), Path(scientific.__file__).with_name("compact.py"),
               Path(scientific.__file__).with_name("setup.py"), Path(scientific.__file__).with_name("runtime.py"),
               Path(__file__).with_name("execution_policy.py"),
               Path(__file__).with_name("budget_transaction.py"),
               ctx.source_root / "src/contextmotifsurv_v16/v16_3p/cpu_postprocess.py"]
    from . import storage_context
    sources.extend([Path(storage_context.__file__), Path(inspect.getfile(type(ctx.budget)))])
    sources.extend(Path(__file__).with_name(name) for name in (
        "official_cupy.py", "official_cupy_worker.py", "official_pipeline.py", "setup_official.py",
        "inference_parallel_batch4.py", "batch4_compute.py", "setup_batch4.py", "throughput_compute.py", "throughput_commit.py", "throughput_pipeline.py", "inference_parallel_lean.py",
        "inference_parallel_spill_lean.py"))
    return {"schema": SCHEMA, "wsi_id": ctx.wsi_id, "config_sha256": digest(cfg_path),
        "tiles_sha256": cfg["tiles_sha256"], "GPU_UUIDs": cfg["GPU_UUIDs"], "batch": 4,
        "scientific_implementation_sha256": scientific_code(ctx),
        "runner_implementation_sha256": {str(p.relative_to(ctx.source_root)): digest(p) for p in sources},
        "scientific_receipt_binding_scope": "unchanged scientific functions; runner identity separately bound",
        "storage_binding": storage,
        "storage_scope": "fixed WSI overflow result/scratch roots; primary manifests/control; grouped root/category reservations",
        "GPU_parent_CPUs": [1, 2, 3, 4], "postprocessor_CPUs": [8, 9, 10, 11],
        "verifier_CPUs": [14, 15, 16, 17], "verifiers_per_slot": 1, "maximum_uncommitted_tiles_per_slot": MAX_PENDING,
        "maximum_tile_wire_bytes": MAX_TILE_BYTES, "maximum_table_wire_bytes": MAX_TABLE_BYTES,
        "maximum_wire_header_bytes": MAX_HEADER_BYTES, "socket_chunk_bytes": CHUNK_BYTES,
        "maximum_task_python_processes_including_controller": 13, "all_task_worker_limit": 48,
        "process_memory_policy": "v16_3t_cpu48_base_pages.1",
        "library_threads": 1, "per_PID_CPU_percent_strictly_below": 200,
        "first_tile": "synchronous original same-device replay and independent verification before commit gate",
        "commit_order": "original tile_ordinal order within each frozen slot",
        "CPU_verification": "unchanged verify_detection_tile on complete original arrays",
        "raw_tile_resume": "original scientific binding plus explicit runner verified intent",
        "large_IPC_temporary_files": False, "cross_WSI_overlap": False,
        "compute_pipeline": "official_CuPy_batch4_two_cohorts_overlaps_forward_verification_commit",
        "official_cupy": upstream_binding(), "maximum_GPU_postprocess_contexts_per_slot": 1,
        "batch_grouping_policy": COHORT_POLICY, "tail_padding": "repeat_last_actual_tile",
        "batch1_numerical_equivalence_claimed": False,
        "ROI_host_transfer": "original_per_ROI_GPU_mean_then_float32_bulk_copy_256_rows",
        "maximum_verified_tiles_per_budget_transaction": 2,
        "checkpoint_policy": "after_one_or_two_original_ordered_scientific_receipts",
        "tile_checkpoint": "exact slot attempt checkpoint committed after scientific receipt in the same finite tile budget"}


def freeze_parallel_runner(ctx):
    """Controller calls only after freeze_wsi, before any raw tile is produced."""
    path = ctx.manifest_dir / RUNNER_MANIFEST
    expected = expected_runner(ctx)
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("parallel runner freeze changed")
        return expected
    evidence = (ctx.result_dir / "compact/raw", ctx.scratch_dir / "raw_tokens",
                ctx.scratch_dir / "failures", ctx.manifest_dir / "parallel_verified_tiles")
    if any(path.exists() and any(path.iterdir()) for path in evidence):
        raise ValueError("cannot adopt spill runner after tile or failure evidence exists")
    if (ctx.result_dir / "first_tile_replay.json").exists():
        raise ValueError("cannot adopt parallel runner after first-tile replay")
    json_artifact(ctx, path, expected)
    return expected


def require_parallel_runner(ctx):
    path = ctx.manifest_dir / RUNNER_MANIFEST
    expected = expected_runner(ctx)
    if not path.is_file() or json.loads(path.read_text()) != expected:
        raise ValueError("explicit unchanged parallel runner freeze required")
    return digest(path), expected


class AbsoluteMonitor(Monitor):
    """Original resource sampling with a scoped absolute-path reservation."""
    def __init__(self, ctx, task, path):
        super().__init__(ctx, task)
        self.path = Path(path)

    def sample(self):
        super().sample()
        if self.peak_cpu >= 200:
            raise RuntimeError("parallel process CPU must remain strictly below 200 percent")

    def __enter__(self):
        self.reservation = self.ctx.budget.acquire(str(self.path.parent), 64_000_000)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = BoundedFile(self.path, 60_000_000)
            self.sample()
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            if hasattr(self, "stream"):
                self.stream.close()
            self.ctx.budget.release(self.reservation, "failed_retained")
            raise


def _remaining(sock, deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("bounded tile-verifier RPC exceeded deadline")
    sock.settimeout(left)


def _send_bytes(sock, value, deadline):
    view = byte_view(value)
    for offset in range(0, len(view), CHUNK_BYTES):
        _remaining(sock, deadline)
        sock.sendall(view[offset:offset + CHUNK_BYTES])


def _receive_into(sock, value, deadline):
    view = byte_view(value)
    offset = 0
    while offset < len(view):
        _remaining(sock, deadline)
        amount = sock.recv_into(view[offset:offset + CHUNK_BYTES])
        if not amount:
            raise EOFError("owned tile verifier connection ended")
        offset += amount


def send_json(sock, value, deadline):
    payload = canonical(value)
    if len(payload) > MAX_HEADER_BYTES:
        raise ValueError("verifier metadata exceeds bounded header")
    _send_bytes(sock, struct.pack("!Q", len(payload)), deadline)
    _send_bytes(sock, payload, deadline)


def receive_json(sock, deadline):
    size = bytearray(8)
    _receive_into(sock, size, deadline)
    count = struct.unpack("!Q", size)[0]
    if count > MAX_HEADER_BYTES:
        raise ValueError("verifier header length exceeds bound")
    value = bytearray(count)
    _receive_into(sock, value, deadline)
    return json.loads(value)


def prepare_tile(tile, table, arrays, runner_sha, binding):
    if set(arrays) != ARRAY_NAMES:
        raise ValueError("whole original scientific tile arrays required")
    if table.nbytes > MAX_TABLE_BYTES or sum(a.nbytes for a in arrays.values()) + table.nbytes > MAX_TILE_BYTES:
        raise ValueError("tile exceeds bounded transport before serialization")
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as stream:
        stream.write_table(table)
    encoded_table = sink.getvalue()
    if encoded_table.size > MAX_TABLE_BYTES:
        raise ValueError("raw tile table exceeds verifier transport bound")
    fields, values = [], []
    size = encoded_table.size
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        if array.dtype.hasobject or array.dtype.fields or array.dtype.kind not in "biuf":
            raise ValueError("non-numeric verifier array")
        array = np.ascontiguousarray(array)
        size += array.nbytes
        if size > MAX_TILE_BYTES:
            raise ValueError("complete tile exceeds bounded verifier RAM payload")
        fields.append({"name": name, "dtype": array.dtype.str, "shape": list(array.shape),
                       "bytes": array.nbytes, "sha256": sha_bytes(byte_view(array))})
        values.append(array)
    header = {"schema": WIRE_SCHEMA, "kind": "verify", "tile": tile, "runner_sha256": runner_sha,
              "scientific_binding": binding, "table_bytes": encoded_table.size,
              "table_sha256": sha_bytes(encoded_table), "arrays": fields, "payload_bytes": size}
    header["request_sha256"] = sha_bytes(canonical(header))
    return header, encoded_table, values


def validate_wire_header(header):
    claimed = header.get("request_sha256")
    body = {k: v for k, v in header.items() if k != "request_sha256"}
    if (header.get("schema") != WIRE_SCHEMA or header.get("kind") != "verify"
            or claimed != sha_bytes(canonical(body))):
        raise ValueError("verifier request identity corrupted")
    ntable = header["table_bytes"]
    if type(ntable) is not int or not 0 <= ntable <= MAX_TABLE_BYTES:
        raise ValueError("invalid raw table allocation")
    fields = header["arrays"]
    if len(fields) != len(ARRAY_NAMES) or {f["name"] for f in fields} != ARRAY_NAMES:
        raise ValueError("incomplete or duplicate verifier array names")
    total = ntable
    for field in fields:
        dtype = np.dtype(field["dtype"])
        shape = field["shape"]
        if (dtype.hasobject or dtype.fields or dtype.kind not in "biuf" or len(shape) > 4
                or any(type(v) is not int or v < 0 for v in shape)):
            raise ValueError("unsafe array allocation description")
        size = dtype.itemsize
        for length in shape:
            size *= length
        if size != field["bytes"] or size > MAX_TILE_BYTES:
            raise ValueError("array shape and byte extent differ")
        total += size
    if total != header["payload_bytes"] or total > MAX_TILE_BYTES:
        raise ValueError("whole request allocation exceeds RAM bound")
    return header


def receive_tile(sock, header, deadline):
    validate_wire_header(header)
    raw = bytearray(header["table_bytes"])
    _receive_into(sock, raw, deadline)
    if sha_bytes(raw) != header["table_sha256"]:
        raise ValueError("raw table changed in verifier transfer")
    table = pa.ipc.open_stream(pa.BufferReader(raw)).read_all()
    arrays = {}
    for field in header["arrays"]:
        array = np.empty(field["shape"], dtype=np.dtype(field["dtype"]))
        _receive_into(sock, array, deadline)
        if sha_bytes(byte_view(array)) != field["sha256"]:
            raise ValueError("scientific array changed in verifier transfer")
        arrays[field["name"]] = array
    return table, arrays


def scientific_binding(ctx, cfg, uuid, runtime):
    return {"config_sha256": digest(ctx.manifest_dir / "inference_config.json"), "runtime_id": runtime,
            "GPU_UUID": uuid, "batch": 4, "implementation_sha256": scientific_code(ctx),
            "checkpoint_sha256": cfg["checkpoint_sha256"], "schema": scientific.SCHEMA}


def verifier_server(fd, wsi_id, data_root, source_root, slot, runner_sha, attempt):
    """Single owned CPU process. No model, CUDA context, or science-file writes."""
    limits = scientific.configure_process()
    if os.environ.get("CUDA_VISIBLE_DEVICES") or os.sched_getaffinity(0) != {14 + slot}:
        raise ValueError("verifier must be CPU-only on its fixed affinity")
    ctx = TaskContext.from_wsi(wsi_id, data_root=data_root, source_root=source_root)
    actual_sha, frozen = require_parallel_runner(ctx)
    if actual_sha != runner_sha:
        raise ValueError("verifier runner identity differs")
    cfg = json.loads((ctx.manifest_dir / "inference_config.json").read_text())
    from ..v16_3p.runtime_identity import require_runtime
    runtime = require_runtime()
    if runtime != cfg["runtime_id"]:
        raise ValueError("verifier numeric runtime differs")
    binding = scientific_binding(ctx, cfg, cfg["GPU_UUIDs"][slot], runtime)
    tiles = {int(t["tile_ordinal"]): t for t in pq.read_table(ctx.manifest_dir / "tiles.parquet").to_pylist()}
    oracle = IndependentPatchD(ctx.task)
    sock = socket.socket(fileno=fd)
    with AbsoluteMonitor(ctx, "parallel_verifier/" + wsi_id + "/slot" + str(slot), Path(attempt) / "verifier/resources.jsonl"):
        try:
            send_json(sock, {"kind": "ready", "runner_sha256": runner_sha, "pid": os.getpid(), "slot": slot}, time.monotonic() + TIMEOUT_SECONDS)
            while True:
                deadline = time.monotonic() + TIMEOUT_SECONDS
                header = receive_json(sock, deadline)
                if header == {"kind": "stop", "runner_sha256": runner_sha}:
                    break
                try:
                    validate_wire_header(header)
                    tile = header["tile"]
                    ordinal = int(tile["tile_ordinal"])
                    if (header["runner_sha256"] != runner_sha or header["scientific_binding"] != binding
                            or tile != tiles.get(ordinal) or ordinal % 4 != slot or ordinal == 0):
                        raise ValueError("verifier task differs from frozen slot/tile binding")
                    table, arrays = receive_tile(sock, header, deadline)
                    verified = verify_detection_tile(ctx, tile, table, arrays, oracle=oracle)
                    send_json(sock, {"kind": "verified", "request_sha256": header["request_sha256"],
                        "runner_sha256": runner_sha, "tile_id": tile["tile_id"], "verification": verified}, deadline)
                    del table, arrays
                    gc.collect()
                except BaseException as error:
                    try:
                        send_json(sock, {"kind": "error", "error": repr(error), "traceback": traceback.format_exc(),
                            "request_sha256": header.get("request_sha256")}, time.monotonic() + 10)
                    finally:
                        raise
        finally:
            sock.close()
    del limits


class TileVerifier:
    def __init__(self, ctx, slot, attempt, runner_sha):
        from ..v16_3p.runtime import PYTHON
        self.ctx, self.slot, self.runner_sha = ctx, slot, runner_sha
        self.closed, self.pending = False, None
        self.output_failure = None
        self.reservation = self.output = self.process = self.thread = None
        local, remote = socket.socketpair()
        self.socket = local
        self.path = Path(attempt) / "verifier/stdout.log"
        try:
            self.reservation = ctx.budget.acquire(str(self.path.parent), 2_000_000)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.output = BoundedFile(self.path, 1_000_000)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = env["V16_3P_GPU_UUID"] = ""
            self.process = subprocess.Popen(["python"], executable=str(PYTHON), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, pass_fds=[remote.fileno()], env=env, cwd=ctx.source_root)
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
        code = ("import os,sys\nos.sched_setaffinity(0,[" + str(14 + slot) + "])\nsys.path.insert(0,'src')\n"
                "from contextmotifsurv_v16.v16_3t.inference_parallel_spill_official import verifier_server\n"
                + "verifier_server(" + ",".join(repr(v) for v in (remote.fileno(), ctx.wsi_id, str(ctx.data_root),
                    str(ctx.source_root), slot, runner_sha, str(attempt))) + ")\n")
        try:
            self.thread = threading.Thread(target=drain, daemon=True)
            self.thread.start()
            self.process.stdin.write(code.encode())
            self.process.stdin.close()
            remote.close()
            ready = receive_json(self.socket, time.monotonic() + TIMEOUT_SECONDS)
            if ready != {"kind": "ready", "runner_sha256": runner_sha, "pid": self.process.pid, "slot": slot}:
                raise ValueError("CPU verifier failed explicit startup handshake")
        except BaseException as error:
            remote.close()
            try:
                self.close(abort=True)
            except BaseException as cleanup_error:
                error.add_note("verifier startup cleanup failed: " + repr(cleanup_error))
            raise

    def submit(self, tile, table, arrays, binding):
        if self.pending is not None or self.process.poll() is not None or self.closed:
            raise RuntimeError("one in-flight verifier request required")
        header, encoded_table, values = prepare_tile(tile, table, arrays, self.runner_sha, binding)
        deadline = time.monotonic() + TIMEOUT_SECONDS
        send_json(self.socket, header, deadline)
        _send_bytes(self.socket, encoded_table, deadline)
        for array in values:
            _send_bytes(self.socket, array, deadline)
        self.pending = (header, deadline)
        return header

    def receive(self):
        if self.pending is None:
            raise RuntimeError("no CPU verification request in flight")
        header, deadline = self.pending
        reply = receive_json(self.socket, deadline)
        if (reply.get("kind") != "verified" or reply.get("runner_sha256") != self.runner_sha
                or reply.get("request_sha256") != header["request_sha256"]
                or reply.get("tile_id") != header["tile"]["tile_id"]
                or reply.get("verification", {}).get("passed") is not True):
            raise RuntimeError("CPU tile verification failed: " + repr(reply))
        self.pending = None
        return reply["verification"]

    def close(self, abort=False):
        if self.closed:
            return
        if self.pending is not None:
            abort = True
        errors = []
        if not abort:
            try:
                send_json(self.socket, {"kind": "stop", "runner_sha256": self.runner_sha}, time.monotonic() + 10)
            except BaseException as error:
                errors.append(repr(error))
                abort = True
        try:
            self.socket.close()
        except BaseException as error:
            errors.append(repr(error))
        try:
            if abort and self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=30)
        except BaseException as error:
            errors.append(repr(error))
            try:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait(timeout=10)
            except BaseException as fatal:
                # Live child may still write: preserve reservation and permit
                # outer cleanup to retry instead of declaring it closed.
                raise RuntimeError("owned verifier could not be reaped; reservation retained") from fatal
            abort = True
        try:
            if self.thread is not None and self.thread.ident is not None:
                self.thread.join(timeout=10)
                if self.thread.is_alive():
                    raise RuntimeError("verifier log drain failed to stop")
        except BaseException as error:
            errors.append(repr(error))
        for stream in (self.output, self.process.stdout, self.process.stdin):
            if stream is not None:
                try:
                    stream.close()
                except BaseException as error:
                    errors.append(repr(error))
        self.ctx.budget.release(self.reservation, "failed_retained" if abort or errors or self.output_failure else "complete")
        self.reservation = None
        self.closed = True
        if errors or (not abort and (self.process.returncode != 0 or self.output_failure)):
            raise RuntimeError("owned verifier shutdown reported: " + repr(errors or self.output_failure or self.process.returncode))


def recover_partial_postprocessor(post, ctx):
    """Close only resources on the exact original postprocessor we constructed."""
    process = getattr(post, "process", None)
    if process is not None:
        try:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
    errors = []
    thread = getattr(post, "output_thread", None)
    if thread is not None and thread.ident is not None:
        thread.join(timeout=10)
        if thread.is_alive():
            raise RuntimeError("original postprocessor log drain still alive; reservation retained")
    streams = [getattr(post, "socket", None), getattr(post, "output_stream", None)]
    if process is not None:
        streams.extend((process.stdout, process.stdin))
    for stream in streams:
        if stream is not None:
            try:
                stream.close()
            except BaseException as error:
                errors.append(repr(error))
    key = getattr(post, "output_reservation", None)
    if key is not None:
        # Original close may already have released it before raising. This is
        # an exact owned-key check, never dead-reservation reconciliation.
        with ctx.budget.locked():
            present = key in ctx.budget._read()["reservations"]
        if present:
            ctx.budget.release(key, "failed_retained")
    post.closed = True
    if errors:
        raise RuntimeError("partial original postprocessor cleanup: " + repr(errors))


def make_postprocessor(ctx, slot, attempt):
    return CupyPostprocessor(ctx,slot,attempt)


def intent_path(ctx, tile):
    return ctx.manifest_dir / "parallel_verified_tiles" / (tile["tile_id"] + ".json")


def verified_intent(ctx, tile, table, arrays, binding, runner_sha, verified, first_replay):
    frame = table.to_pandas()
    return {"schema": INTENT_SCHEMA, "wsi_id": ctx.wsi_id, "tile": tile,
        "runner_sha256": runner_sha, "scientific_binding": binding, "raw_rows": len(table),
        "raw_token_digest": scientific.canonical_token_digest(frame, arrays["tokens"]),
        "tile_RGB_digest": scientific.numeric_digest(arrays["rgb"]),
        "token_map_digest": scientific.numeric_digest(arrays["token_map"]),
        "packed_mask_digest": scientific.numeric_digest(arrays["masks"]),
        "independent_raw_verification": verified, "immediate_first_tile_replay": first_replay,
        "status": "verified_before_scientific_commit", "science_receipt_modified": False}


def require_intent(intent, receipt, tile, binding, runner_sha, wsi_id):
    if (intent.get("schema") != INTENT_SCHEMA or intent.get("status") != "verified_before_scientific_commit"
            or intent.get("wsi_id") != wsi_id or intent.get("tile") != tile
            or intent.get("runner_sha256") != runner_sha or intent.get("scientific_binding") != binding
            or intent.get("science_receipt_modified") is not False):
        raise ValueError("parallel resume lacks its explicit verified runner identity")
    for key in ("raw_rows", "raw_token_digest", "tile_RGB_digest", "token_map_digest", "packed_mask_digest",
                "independent_raw_verification", "immediate_first_tile_replay"):
        if intent.get(key) != receipt.get(key):
            raise ValueError("parallel intent differs from committed scientific receipt: " + key)


def resume_parallel_tile(ctx, tile, binding, runner_sha):
    raw_receipt = ctx.result_dir / "compact/raw" / (tile["tile_id"] + ".complete.json")
    if not raw_receipt.exists():
        return None
    path = intent_path(ctx, tile)
    if not path.is_file():
        raise ValueError("committed tile lacks parallel runner identity")
    # Inspect identity before original resume_tile can repair a first-tile gate.
    require_intent(json.loads(path.read_text()), json.loads(raw_receipt.read_text()), tile, binding, runner_sha, ctx.wsi_id)
    return scientific.resume_tile(ctx, tile, binding)


class BudgetContextProxy:
    """Only the budget implementation differs; science sees the original task."""
    def __init__(self, context, budget):
        self._context, self.budget = context, budget

    def __getattr__(self, name):
        return getattr(self._context, name)


def tile_checkpoint_path(ctx, tile, attempt):
    """Bind one progress file to this WSI's exact current slot attempt."""
    attempt = Path(attempt)
    match = re.fullmatch(r"slot([0-3])_([0-9]+)", attempt.name)
    ordinal = tile.get("tile_ordinal")
    if (type(ordinal) is not int or ordinal < 0 or match is None
            or int(match.group(1)) != ordinal % 4
            or attempt.parent != ctx.log_dir / "inference" / ctx.wsi_id):
        raise ValueError("checkpoint must belong to the exact WSI slot attempt")
    return attempt / "checkpoint.json"


class TileWriteBudget:
    """One exact tile plan under complete physical-root/category reservations.

    Completed files remain charged against the cumulative parent reservation;
    releasing a local artifact never replenishes that reservation. No inventory
    is cached. Original global accounting scans at parent acquire and release.
    """
    def __init__(self, ctx, plan, *, tile, attempt):
        import psutil
        self.ctx, self.parent = ctx, ctx.budget
        checkpoint_path = tile_checkpoint_path(ctx, tile, attempt)
        self.owner_pid = os.getpid()
        self.owner_create_time = psutil.Process().create_time()
        self.plan, self.reservations = {}, {}
        self.claimed, self.active, self.committed = set(), set(), set()
        self.failed = False
        self.started = self.closed = False
        self.maxima, self.groups = {}, {}
        raw_root = ctx.result_dir / "compact/raw"
        for name, specification in plan.items():
            category, maximum = specification
            path = self.parent.resolve_path(name, category)
            root = self.parent.root_for(path)
            if (category not in ("permanent", "scratch") or type(maximum) is not int or maximum <= 0
                    or self.parent.category_for(path) != category):
                raise ValueError("invalid tile suballocation category or size")
            fs = os.statvfs(root)
            device = root.stat().st_dev
            block_bytes = max(4096, fs.f_frsize, fs.f_bsize)
            group = (str(root), category)
            if group not in self.groups:
                scope = (ctx.scratch_dir if category == "scratch" else
                         ctx.result_dir if path.is_relative_to(ctx.result_dir) else
                         ctx.manifest_dir / "parallel_verified_tiles")
                if self.parent.root_for(scope) != root or self.parent.category_for(scope) != category:
                    raise ValueError("tile group reservation scope differs from its physical root/category")
                self.groups[group] = {"root": root, "device": device, "scope": scope,
                                      "block_bytes": block_bytes, "category": category}
                self.maxima[group] = 0
            elif self.groups[group]["device"] != device or self.groups[group]["block_bytes"] != block_bytes:
                raise ValueError("tile physical filesystem changed while planning")
            if path in self.plan:
                raise ValueError("duplicate tile suballocation path")
            temporary = path.with_name(path.name + "." + str(self.owner_pid) + ".tmp")
            if path in self.parent.bulk_roots or path in self.parent.scratch_roots:
                raise ValueError("tile plan cannot name a root")
            self._regular_or_absent(path)
            self._regular_or_absent(temporary)
            # A preexisting abandoned .tmp is evidence, never overwritten by a
            # fresh suballocation under the same PID/name.
            if temporary.exists():
                raise ValueError("existing tile temporary must be retained")
            missing = sum(not p.exists() for p in path.parents if p.is_relative_to(root))
            rounded = ((maximum + block_bytes - 1) // block_bytes) * block_bytes
            allowance = rounded + max(8192, block_bytes) * (missing + 1)
            self.plan[path] = {"category": category, "maximum_bytes": maximum,
                               "file_charged_bound": rounded, "charged_bound": allowance,
                               "temporary": temporary, "group": group}
            self.maxima[group] += allowance
        if not self.plan or {v[1] for v in self.groups} != {"permanent", "scratch"}:
            raise ValueError("tile batch must have explicit permanent and scratch allocations")
        tables = [p for p in self.plan if p.parent == raw_root and p.suffix == ".parquet"]
        if len(tables) != 1:
            raise ValueError("tile batch must name exactly one current-WSI raw table")
        tid = tables[0].stem
        if tid != tile["tile_id"]:
            raise ValueError("checkpoint tile identity differs from the finite raw plan")
        allowed = {raw_root / (tid + suffix): "permanent" for suffix in (".parquet", ".masks.npy", ".complete.json")}
        allowed[ctx.manifest_dir / "parallel_verified_tiles" / (tid + ".json")] = "permanent"
        allowed[ctx.scratch_dir / "raw_tokens" / (tid + ".npy")] = "scratch"
        allowed[checkpoint_path] = "permanent"
        gate = ctx.result_dir / "first_tile_replay.json"
        if gate in self.plan:
            allowed[gate] = "permanent"
        if set(self.plan) != set(allowed) or any(self.plan[p]["category"] != c for p, c in allowed.items()):
            raise ValueError("batch may only write one exact WSI tile, its intent, slot checkpoint and optional first gate")
        targets = set(self.plan)
        if targets & {v["temporary"] for v in self.plan.values()}:
            raise ValueError("tile committed and temporary paths overlap")

    @staticmethod
    def _regular_or_absent(path):
        try:
            current = Path(path).lstat()
        except FileNotFoundError:
            return
        if not stat_module.S_ISREG(current.st_mode) or current.st_nlink != 1:
            raise ValueError("tile writer requires regular unshared files: " + str(path))

    def _guard_locked(self, paths, group):
        from .budget_inventory import require_unsealed
        if os.getpid() != self.owner_pid or not self.started or self.closed:
            raise ValueError("tile allocation is outside its owning active process")
        ledger = self.parent._read()
        definition = self.groups[group]
        category, root = definition["category"], definition["root"]
        key = self.reservations.get(group)
        saved = ledger["reservations"].get(key)
        if (saved is None or saved["pid"] != self.owner_pid or saved["category"] != category
                or saved["maximum_bytes"] != self.maxima[group]
                or saved["process_create_time"] != self.owner_create_time
                or saved["filesystem_device"] != definition["device"]
                or saved["root"] != str(root) or saved["path"] != str(definition["scope"])):
            raise ValueError("tile parent reservation disappeared or changed")
        if root.stat().st_dev != definition["device"]:
            raise ValueError("tile reservation filesystem changed")
        immutable = self.parent._all_immutable(ledger)
        for path in paths:
            if (self.parent.resolve_path(path, category) != path
                    or self.parent.root_for(path) != root
                    or self.parent.category_for(path) != category):
                raise ValueError("tile path changed its physical root/category")
            require_unsealed([path], immutable)
            self._regular_or_absent(path)

    def __enter__(self):
        if self.started or self.closed:
            raise ValueError("tile budget cannot be reused")
        self.started = True
        try:
            # All root/category rows are admitted in one atomic transaction.
            from .budget_transaction import acquire_many
            keys = acquire_many(self.parent, [(str(definition["scope"]),
                self.maxima[group], definition["category"]) for group, definition in self.groups.items()])
            self.reservations.update(zip(self.groups, keys))
            with self.parent.locked():
                for path, specification in self.plan.items():
                    self._guard_locked([path, specification["temporary"]], specification["group"])
            return BudgetContextProxy(self.ctx, self)
        except BaseException as error:
            self._release("failed_retained", error)
            self.closed = True
            raise

    def _release(self, status, original_error=None):
        from .budget_transaction import release_many
        try:
            release_many(self.parent, self.reservations.values(), status)
            self.reservations.clear()
        except BaseException as error:
            if original_error is not None:
                original_error.add_note("tile parent release errors: " + repr(error))
            else:
                raise RuntimeError("tile parent release failed: " + repr(error)) from error

    def __exit__(self, kind, value, tb):
        if self.active:
            raise RuntimeError("open tile artifact at batch exit; reservations retained")
        missing = set(self.plan) - self.committed
        failure = value
        if failure is None and (missing or self.failed):
            failure = ValueError("successful tile batch omitted planned artifacts: " + repr(sorted(map(str, missing))))
        self._release("failed_retained" if failure else "complete", failure)
        self.closed = True
        if value is None and failure is not None:
            raise failure
        return False

    @contextmanager
    def artifact(self, path, maximum_bytes, category="permanent"):
        from .budget import StorageBudgetBlock
        path = self.parent.resolve_path(path, category)
        specification = self.plan.get(path)
        if (specification is None or category != specification["category"]
                or type(maximum_bytes) is not int or not 0 < maximum_bytes <= specification["maximum_bytes"]):
            raise StorageBudgetBlock("artifact outside exact tile path/category/byte plan")
        if path in self.claimed or path in self.active:
            raise ValueError("duplicate or concurrent tile artifact write")
        temporary = specification["temporary"]
        with self.parent.locked():
            self._guard_locked([path, temporary], specification["group"])
            if path in self.claimed or self.active:
                raise ValueError("tile batch only allows sequential one-time artifact writes")
            if temporary.exists():
                raise ValueError("tile temporary already exists; preserve failure evidence")
            path.parent.mkdir(parents=True, exist_ok=True)
            self.claimed.add(path)
            self.active.add(path)
            try:
                stream = BoundedFile(temporary, maximum_bytes)
            except BaseException:
                self.active.remove(path)
                raise
        try:
            with stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            observed = temporary.lstat()
            charged = max(observed.st_size, observed.st_blocks * 512)
            if charged > specification["file_charged_bound"]:
                raise StorageBudgetBlock("tile allocated bytes exceed reserved child allowance")
            with self.parent.locked():
                self._guard_locked([path, temporary], specification["group"])
                temporary.replace(path)
                self.committed.add(path)
        except BaseException:
            self.failed = True
            raise
        finally:
            # A failed close must not release credit for a still-open writer.
            if stream.closed:
                self.active.remove(path)

    def acquire(self, *args, **kwargs):
        raise ValueError("tile proxy forbids nested/unscoped reservations")

    reserve = acquire
    release = acquire
    write = acquire
    rename = acquire
    delete = acquire


def tile_write_plan(ctx, tile, table, arrays, first_replay, *, attempt):
    """The unchanged save_tile payload bounds, plus bounded small JSON files."""
    dest = ctx.result_dir / "compact/raw" / tile["tile_id"]
    compact = scientific.compact_raw_table(table, 0)
    json_limit = 4_000_000  # Includes json_artifact's requested 4096-byte slack.
    plan = {
        intent_path(ctx, tile): ("permanent", json_limit),
        dest.with_suffix(".parquet"): ("permanent", compact.nbytes * 3 + 8_000_000),
        dest.with_suffix(".masks.npy"): ("permanent", arrays["masks"].nbytes + 8192),
        ctx.scratch_dir / "raw_tokens" / (tile["tile_id"] + ".npy"): ("scratch", arrays["tokens"].nbytes + 8192),
        dest.with_suffix(".complete.json"): ("permanent", json_limit),
        tile_checkpoint_path(ctx, tile, attempt): ("permanent", json_limit)}
    if first_replay is not None:
        plan[ctx.result_dir / "first_tile_replay.json"] = ("permanent", json_limit)
    return plan


def commit_parallel_tile(ctx, item, binding, runner_sha, verified, first_replay=None, *, attempt, checkpoint):
    tile, table, arrays = item["tile"], item["table"], item["arrays"]
    checkpoint_path = tile_checkpoint_path(ctx, tile, attempt)
    if (checkpoint.get("wsi_id") != ctx.wsi_id or checkpoint.get("slot") != tile["tile_ordinal"] % 4
            or checkpoint.get("runner_sha256") != runner_sha or checkpoint.get("last_tile_id") != tile["tile_id"]):
        raise ValueError("checkpoint content differs from its committed tile and runner")
    value = verified_intent(ctx, tile, table, arrays, binding, runner_sha, verified, first_replay)
    # Intent precedes original atomic complete.json, making a crash immediately
    # after that original commit recoverable without modifying its contents.
    with TileWriteBudget(ctx, tile_write_plan(ctx, tile, table, arrays, first_replay, attempt=attempt),
                         tile=tile, attempt=attempt) as writer:
        json_artifact(writer, intent_path(ctx, tile), value)
        receipt = scientific.save_tile(writer, tile, table, arrays, binding, verified, first_replay)
        json_artifact(writer, checkpoint_path, checkpoint)
        return receipt


class OrderedTiles:
    """At most two full tiles, with no out-of-order commit or acknowledgment."""
    def __init__(self):
        self.items = deque()
        self.last_committed = -1

    def append(self, item):
        ordinal = int(item["tile"]["tile_ordinal"])
        lower = int(self.items[-1]["tile"]["tile_ordinal"]) if self.items else self.last_committed
        if len(self.items) >= MAX_PENDING or ordinal <= lower:
            raise ValueError("parallel queue capacity or canonical order violation")
        self.items.append(item)

    def pop_committed(self, ordinal):
        if not self.items or int(self.items[0]["tile"]["tile_ordinal"]) != ordinal:
            raise ValueError("parallel commit must acknowledge queue head")
        self.last_committed = ordinal
        return self.items.popleft()


def gpu_worker_parallel(ctx, slot=0):
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    """Explicit next-WSI entry. No controller/setup selection is performed here."""
    limits = scientific.configure_process()
    if slot not in range(4) or os.sched_getaffinity(0) != {slot + 1}:
        raise ValueError("GPU parent must retain its frozen one-CPU slot")
    from ..execution_resources import validate_worker_pools
    cpus = set()
    for part in os.environ.get("V16_ORIGINAL_ALLOWED_CPUS", "").split(","):
        pair = part.split("-")
        if part:
            cpus.update(range(int(pair[0]), int(pair[-1]) + 1))
    required_cpus = {0, 1, 2, 3, 4, 8, 9, 10, 11, 14, 15, 16, 17}
    if not required_cpus <= cpus:
        raise ValueError("parallel CPU layout outside frozen host affinity")
    if sorted(cpus)[8:12] != [8, 9, 10, 11]:
        raise ValueError("original postprocessor CPU index mapping would differ")
    validate_worker_pools([4, 4, 4, 1], len(cpus))
    import psutil
    if psutil.virtual_memory().available < (32 << 30):
        raise RuntimeError("official two-cohort inference requires 32 GiB available host RAM")
    runner_sha, frozen = require_parallel_runner(ctx)
    cfg = json.loads((ctx.manifest_dir / "inference_config.json").read_text())
    uuid = cfg["GPU_UUIDs"][slot]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("parallel GPU UUID differs from frozen slot")
    tiles = pq.read_table(ctx.manifest_dir / "tiles.parquet").to_pandas()
    selected = tiles[tiles.gpu_slot.eq(slot)].sort_values("tile_ordinal")
    stamp = "slot" + str(slot) + "_" + str(time.time_ns())
    attempt = ctx.log_dir / "inference" / ctx.wsi_id / stamp
    temporary = ctx.scratch_dir / ("slot" + str(slot))
    result = {"status": "running", "wsi_id": ctx.wsi_id, "slot": slot, "GPU_UUID": uuid,
              "runner_sha256": runner_sha, "started_UTC": now(), "tiles_completed_this_attempt": 0,
              "tiles_resumed": 0, "maximum_uncommitted_tiles": MAX_PENDING}
    lock = post = verifier = engine = None
    queue = OrderedTiles()
    with ctx.budget.reserve(str(attempt), 64_000_000):
        attempt.mkdir(parents=True, exist_ok=False)
        with ctx.budget.reserve(str(temporary), 1_000_000_000, category="scratch"):
            temporary.mkdir(parents=True, exist_ok=True)
            os.environ["TMPDIR"] = str(temporary)
            tempfile.tempdir = str(temporary)
            with AbsoluteMonitor(ctx, "parallel_inference/" + ctx.wsi_id + "/" + stamp, attempt / "resources.jsonl"):
                try:
                    lock_path = ctx.source_root.parents[1] / "resource_reservations" / (uuid + ".lock")
                    lock = lock_path.open("r")
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    result["preflight_GPU"] = scientific.gpu_snapshot(uuid)
                    import torch
                    import openslide
                    import cv2
                    torch.set_num_threads(1)
                    torch.set_num_interop_threads(1)
                    cv2.setNumThreads(1)
                    from ..v16_3p.runtime_identity import require_runtime
                    runtime = require_runtime()
                    if runtime != cfg["runtime_id"]:
                        raise ValueError("frozen inference runtime differs")
                    binding = scientific_binding(ctx, cfg, uuid, runtime)
                    result["binding"] = binding
                    json_artifact(ctx, attempt / "checkpoint.json", result)
                    from ..v16_3p.cells import SOURCE, CHECKPOINT, MODEL_HASH
                    assert cfg["checkpoint_sha256"] == MODEL_HASH
                    sys.path.insert(0, str(SOURCE))
                    from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
                    cp = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
                    c = cp["config"]
                    assert c["transformations.normalize.mean"] == c["transformations.normalize.std"] == [.5, .5, .5]
                    model = CellViTSAM(model_path=None, num_nuclei_classes=int(c["data.num_nuclei_classes"]),
                        num_tissue_classes=int(c["data.num_tissue_classes"]), vit_structure=c["model.backbone"])
                    msg = model.load_state_dict(cp["model_state_dict"], strict=True)
                    assert not msg.missing_keys and not msg.unexpected_keys and model.patch_size == 16
                    result["pre_CUDA_GPU"] = scientific.gpu_snapshot(uuid)
                    model.eval().to("cuda")
                    del cp
                    gc.collect()
                    result["loaded_GPU"] = scientific.gpu_snapshot(uuid, require_idle=False)
                    assert any(p["pid"] == str(os.getpid()) and p["name"] == "python" for p in result["loaded_GPU"]["processes"])
                    post = make_postprocessor(ctx, slot, attempt)
                    verifier = TileVerifier(ctx, slot, attempt, runner_sha)
                    result["verifier_pid"] = verifier.process.pid
                    oracle = PatchStateOracle(ctx)
                    independent_oracle = IndependentPatchD(ctx.task)
                    header = json.loads((ctx.manifest_dir / "wsi_header.json").read_text())
                    stat = Path(header["path"]).stat()
                    assert (stat.st_size, stat.st_mtime_ns) == (header["size_bytes"], header["mtime_ns"])

                    def commit_head(verified, first_replay=None):
                        item = queue.items[0]
                        tile = item["tile"]
                        progress = {**result, "tiles_completed_this_attempt": result["tiles_completed_this_attempt"] + 1,
                                    "last_tile_id": tile["tile_id"]}
                        commit_parallel_tile(ctx, item, binding, runner_sha, verified, first_replay,
                                             attempt=attempt, checkpoint=progress)
                        result.update(progress)
                        print(json.dumps({"wsi_id": ctx.wsi_id, "slot": slot, "tile": tile["tile_id"],
                            "ordinal": int(tile["tile_ordinal"]), "raw": len(item["table"]),
                            "seconds": time.monotonic() - item["started"], "runner_sha256": runner_sha}), flush=True)
                        queue.pop_committed(int(tile["tile_ordinal"]))
                        gc.collect()

                    # Two immutable cohorts; bounded GPU/CuPy/verification overlap.
                    timings = throughput.PhaseTimes()
                    engine = OfficialBatchCompute(model, None, post, timings)
                    selected_tiles = selected.to_dict("records")
                    committed = set()
                    saw_new = False
                    for tile in selected_tiles:
                        if resume_parallel_tile(ctx,tile,binding,runner_sha) is not None:
                            if saw_new:
                                raise ValueError("official resume found a committed tile after a gap")
                            committed.add(int(tile["tile_ordinal"]))
                            result["tiles_resumed"] += 1
                            queue.last_committed = int(tile["tile_ordinal"])
                        else:
                            saw_new = True
                    work = [group for group in cohorts(selected_tiles)
                            if not all(int(t["tile_ordinal"]) in committed for t in group)]
                    with openslide.OpenSlide(header["path"]) as slide:
                        engine.slide = slide
                        next_index = 0
                        for group_index, group in enumerate(work):
                            first_new = int(group[0]["tile_ordinal"]) == 0 and 0 not in committed
                            if not first_new:
                                gate = ctx.result_dir/"first_tile_replay.json"
                                deadline = time.monotonic()+TIMEOUT_SECONDS
                                while not gate.exists():
                                    if time.monotonic()>deadline:
                                        raise RuntimeError("first tile replay gate unavailable")
                                    time.sleep(1)
                                first = json.loads(gate.read_text())
                                if (not first["passed"] or first["binding"]["config_sha256"]!=binding["config_sha256"]
                                        or first["forward"]["batch"]!=4):
                                    raise ValueError("official first replay binding differs")
                            if not engine.groups:
                                engine.enqueue(group, committed, outstanding_elsewhere=len(queue.items))
                                next_index = group_index+1
                            if not first_new and next_index < len(work):
                                engine.enqueue(work[next_index], committed, outstanding_elsewhere=len(queue.items))
                                next_index += 1
                            result["active_cohorts"] = [cohort_binding(g) for g in work[group_index:next_index]]
                            for item in engine.finish_group(ctx,oracle):
                                queue.append(item)
                            engine.start_head()
                            if first_new:
                                item = queue.items[0]
                                replay = replay_first(ctx,slide,model,group,item,uuid,runtime)
                                checked = verify_detection_tile(ctx,item["tile"],item["table"],item["arrays"],oracle=independent_oracle)
                                commit_head(checked,replay)
                                del item,replay,checked
                                if next_index < len(work):
                                    engine.enqueue(work[next_index], committed, outstanding_elsewhere=len(queue.items))
                                    next_index += 1
                                result["active_cohorts"] = [cohort_binding(g) for g in work[group_index:next_index]]
                            verified = []
                            for item in queue.items:
                                if verifier.pending is not None:
                                    with timings.measure("verifier_receive_wait"):
                                        verified.append(verifier.receive())
                                with timings.measure("verifier_send"):
                                    verifier.submit(item["tile"],item["table"],item["arrays"],binding)
                            if verifier.pending is not None:
                                with timings.measure("verifier_receive_wait"):
                                    verified.append(verifier.receive())
                            while queue.items:
                                items = list(queue.items)[:2]
                                checks,verified = verified[:len(items)],verified[len(items):]
                                progress = {**result,"tiles_completed_this_attempt":result["tiles_completed_this_attempt"]+len(items),
                                            "last_tile_id":items[-1]["tile"]["tile_id"]}
                                with timings.measure("budget_and_scientific_commit"):
                                    commit_pair(ctx,items,binding,runner_sha,checks,attempt=attempt,checkpoint=progress)
                                result.update(progress)
                                for item in items:
                                    print(json.dumps({"wsi_id":ctx.wsi_id,"slot":slot,"tile":item["tile"]["tile_id"],
                                        "ordinal":int(item["tile"]["tile_ordinal"]),"raw":len(item["table"]),
                                        "seconds":time.monotonic()-item["started"],"runner_sha256":runner_sha,
                                        "forward_batch":4,"official_cupy":True,"cohort":cohort_binding(group),
                                        "commit_batch_tiles":len(items)}),flush=True)
                                    queue.pop_committed(int(item["tile"]["tile_ordinal"]))
                                del items,item,checks
                            if verified:
                                raise RuntimeError("unmatched official verification response")
                            gc.collect()
                    result["cupy_actor_compute_seconds"] = post.compute_seconds
                    result["cupy_actor_peak_pool_bytes"] = post.peak_pool_bytes
                    result["phase_timings"] = timings.record()
                    result["peak_prefetched_predictions"] = engine.peak_predictions
                    verifier.close()
                    verifier = None
                    post.close()
                    post = None
                    result["status"] = "complete"
                except BaseException as error:
                    result["status"] = "failed"
                    result["error"], result["traceback"] = repr(error), traceback.format_exc()
                    if engine is not None:
                        try:
                            engine.retain_failure(ctx,attempt,error)
                        except BaseException as evidence_error:
                            error.add_note("pending prediction evidence: "+repr(evidence_error))
                    # Uncommitted complete arrays are retained by the existing
                    # bounded failure writer; no tile is skipped or committed.
                    for item in queue.items:
                        try:
                            scientific._diagnostic(ctx, attempt, item["tile"]["tile_id"], item["arrays"], error)
                        except BaseException as evidence_error:
                            error.add_note("parallel failure evidence write failed: " + repr(evidence_error))
                    raise
                finally:
                    cleanup = []
                    for name, child in (("verifier", verifier), ("postprocessor", post)):
                        if child is not None:
                            try:
                                child.close(abort=True)
                            except BaseException as error:
                                cleanup.append({"child": name, "error": repr(error)})
                            finally:
                                if name == "postprocessor":
                                    try:
                                        child.close(abort=True)
                                    except BaseException as recovery_error:
                                        cleanup.append({"child": name, "error": repr(recovery_error)})
                    if lock is not None:
                        lock.close()
                    result["cleanup_errors"] = cleanup
                    result["ended_UTC"] = now()
                    if cleanup:
                        result["status"] = "failed"
                    json_artifact(ctx, attempt / "checkpoint.json", result)
                    json_artifact(ctx, attempt / "receipt.json", result)
                    if cleanup and sys.exc_info()[0] is None:
                        raise RuntimeError("owned parallel child cleanup failed: " + repr(cleanup))
    del limits
    return result
