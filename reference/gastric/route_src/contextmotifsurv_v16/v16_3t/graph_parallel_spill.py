"""Bounded execution of the unchanged, fixed 8192-candidate graph shards.

Workers are fresh parameter-free Python processes. Only point coordinates use
an anonymous sealed shared mapping; candidates and PackedD retain their original
read-only mappings. Each worker owns disjoint shard directories. The caller
retains ordered graph reduction and all subsequent scientific verification.
"""
from collections import Counter
from pathlib import Path
import fcntl
import hashlib
import json
import mmap
import os
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from .budget import BoundedFile, NS, now
from .bounded_lifecycle import BoundedLifecycle, supported as lifecycle_supported
from .budget_inventory import require_no_symlink
from .context import PatchStateOracle
from .storage_context import TaskContext, storage_binding
from .pipeline import bounded_json, bounded_table, read_json, require_stage, stage_receipt
from .compact import SCHEMA as COMPACT_SCHEMA, sha
from ..v16_3p.graph_opportunities import exact_D_path, EDGE_SCHEMA, WITNESS_SCHEMA

SCHEMA = "v16_3t_parallel_edge_shards_spill.1"
SHARD_SIZE = 8192
from .execution_policy import MAX_PROCESSES, apply_memory_policy
LOG_BYTES = 8_000_000
RESOURCE_BYTES = 16_000_000
WITNESS_BATCH_TABLES = 4
WITNESS_BATCH_BYTES = 64 * 1024 * 1024
SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL


def _array_sha(points):
    return hashlib.sha256(memoryview(points.reshape(-1)).cast("B")).hexdigest()


def sealed_points_fd(points, expected_sha256):
    """Return an owned immutable memfd; caller closes it after reaping children."""
    if (not isinstance(points, np.ndarray) or points.dtype != np.dtype("float64")
            or points.ndim != 2 or points.shape[1] != 2
            or not points.flags.c_contiguous or not np.isfinite(points).all()
            or _array_sha(points) != expected_sha256):
        raise ValueError("shared graph points differ from original contiguous binary64 input")
    descriptor = os.memfd_create("v16_3t_graph_points", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(descriptor, points.nbytes)
        if points.nbytes:
            with mmap.mmap(descriptor, points.nbytes, access=mmap.ACCESS_WRITE) as writable:
                writable.write(memoryview(points).cast("B"))
        fcntl.fcntl(descriptor, fcntl.F_ADD_SEALS, SEALS)
        if fcntl.fcntl(descriptor, fcntl.F_GET_SEALS) & SEALS != SEALS:
            raise ValueError("shared graph points were not sealed")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def open_sealed_points(descriptor, shape, expected_sha256):
    """Return (mapping, readonly array), without transferring descriptor ownership."""
    if (len(shape) != 2 or any(type(v) is not int or v < 0 for v in shape)
            or shape[1] != 2 or fcntl.fcntl(descriptor, fcntl.F_GET_SEALS) & SEALS != SEALS
            or os.fstat(descriptor).st_size != shape[0] * shape[1] * 8):
        raise ValueError("invalid sealed point mapping")
    if not shape[0]:
        points = np.empty(shape, np.float64)
        points.flags.writeable = False
        if hashlib.sha256(b"").hexdigest() != expected_sha256:
            raise ValueError("empty point mapping digest differs")
        return None, points
    # Linux may reject a new MAP_SHARED mapping after F_SEAL_WRITE even when
    # Python requests ACCESS_READ. MAP_PRIVATE + PROT_READ stays immutable and
    # shares the sealed backing pages without introducing writable COW access.
    mapping = mmap.mmap(descriptor, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
    points = np.ndarray(shape, dtype=np.float64, buffer=mapping)
    if points.flags.writeable or _array_sha(points) != expected_sha256:
        del points
        mapping.close()
        raise ValueError("shared graph point bytes differ")
    return mapping, points


def _shard_directory(ctx, start, end):
    return ctx.result_dir / "compact/graph/edge_shards" / f"e{start:09d}_{end:09d}"


def _archive_partial(ctx, directory, binding):
    """Retain all interrupted artifacts outside the canonical shard tree."""
    if not directory.exists():
        return
    if not directory.is_dir():
        raise ValueError("partial graph shard is not a real directory")
    if not any(directory.iterdir()):
        return
    if (directory / "complete.json").exists():
        raise ValueError("a completed shard must never be archived as partial")
    archive = (ctx.bulk_root / "provenance" / NS / "engineering/graph_parallel_partial_shards" / ctx.wsi_id
               / (directory.name + "." + str(os.getpid()) + "." + str(time.time_ns())))
    # The guarded same-category rename accounts for retained bytes and refuses
    # immutable/aliased paths. No file is deleted and no old witness is reused.
    with ctx.budget.reserve(str(archive), 128_000):
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            raise ValueError("partial graph archive already exists")
        ctx.budget.rename(directory, archive)
        bounded_json(ctx, archive.with_name(archive.name + ".archive.json"), {
            "schema": SCHEMA, "UTC": now(), "status": "partial_retained",
            "source": str(directory), "destination": str(archive),
            "binding": binding, "files_deleted": False})


def compute_edge_shard(ctx, points, candidates, oracle, version, start, end, *, use_batch=False):
    """Compute one original shard and return its unchanged scientific receipt."""
    if (type(start) is not int or type(end) is not int or start < 0 or start % SHARD_SIZE
            or end != min(start + SHARD_SIZE, len(candidates)) or start >= end):
        raise ValueError("graph work must preserve original 8192-candidate shard boundaries")
    directory = _shard_directory(ctx, start, end)
    ctx.budget.resolve_path(directory, 'permanent')
    binding = {"graph_version": version, "start": start, "end": end}
    previous = require_stage(directory, binding)
    if previous:
        return previous
    _archive_partial(ctx, directory, binding)
    rows, witnesses, files, local = [], [], [], Counter()
    witness_part = 0
    pending_tables = []
    pending_bytes = 0

    def commit_witness_tables():
        nonlocal pending_bytes
        if not pending_tables:
            return
        from .cpu_write_batch import CPUWriteBatch
        plan = {directory / filename: ("permanent", int(table.nbytes) * 2 + 1_048_576)
                for filename, table in pending_tables}
        with CPUWriteBatch(ctx, plan) as writer:
            for filename, table in pending_tables:
                bounded_table(writer, directory / filename, table)
        pending_tables.clear()
        pending_bytes = 0

    def flush_witnesses():
        nonlocal witness_part, pending_bytes
        if not witnesses:
            return
        filename = f"witness{witness_part:05d}.parquet"
        table = pa.Table.from_pylist(witnesses, schema=WITNESS_SCHEMA)
        if use_batch:
            if pending_tables and pending_bytes + table.nbytes > WITNESS_BATCH_BYTES:
                commit_witness_tables()
            pending_tables.append((filename, table))
            pending_bytes += table.nbytes
            # A single original table can exceed the queue target. Write that
            # unchanged table alone; never split or reject its scientific rows.
            if len(pending_tables) >= WITNESS_BATCH_TABLES or pending_bytes >= WITNESS_BATCH_BYTES:
                commit_witness_tables()
        else:
            bounded_table(ctx, directory / filename, table)
        files.append(filename)
        witnesses.clear()
        witness_part += 1

    for ci in range(start, end):
        a, b = map(int, candidates[ci])
        delta = points[a] - points[b]
        distance = float(delta[0] * delta[0] + delta[1] * delta[1])
        path = exact_D_path(points[a], points[b], oracle)
        row = {"candidate_id": ci, "a": a, "b": b, "distance_sq_um2": distance,
               "length_pass": distance <= 2500., "accepted": distance <= 2500. and path["path_pass"],
               **{k: path[k] for k in ("path_pass", "path_status", "interval_count", "bg_interval_count", "unknown_interval_count", "arithmetic")}}
        rows.append(row)
        witnesses.extend(dict(item, candidate_id=ci) for item in path["witnesses"])
        if len(witnesses) >= 65536:
            flush_witnesses()
        local.update(candidates=1, accepted=int(row["accepted"]), length_rejected=int(not row["length_pass"]),
                     path_rejected=int(not row["path_pass"]), invalid_path=int(path["path_status"] == "invalid_support"),
                     unknown_path=int(path["path_status"] == "input_unknown"), path_intervals=path["interval_count"],
                     background_intervals=path["bg_interval_count"], rational_fallback=int(path["arithmetic"] == "exact_dyadic_fallback"))
    flush_witnesses()
    table = pa.Table.from_pylist(rows, schema=EDGE_SCHEMA)
    files.append("edges.parquet")
    values = dict(totals=dict(local), graph_version=version, witness_parts=witness_part, start=start, end=end)
    if not use_batch:
        bounded_table(ctx, directory / "edges.parquet", table)
        return stage_receipt(ctx, directory, binding, files, **values)
    from .cpu_write_batch import CPUWriteBatch
    # Only SHA contents and the timestamp remain unknown. All SHA strings have
    # exactly 64 characters and this timestamp has the maximum isoformat width.
    # The original stage_receipt still creates and serializes the real receipt.
    receipt_bound = {"schema": COMPACT_SCHEMA, "status": "complete",
        "UTC": "9999-12-31T23:59:59.999999+00:00", "binding": binding,
        "files": {name: "0" * 64 for name in files}, **values}
    receipt_bytes = len(json.dumps(receipt_bound, indent=2, sort_keys=True, ensure_ascii=False,
        allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)).encode()) + 1 + 4096
    plan = {directory / filename: ("permanent", int(witness_table.nbytes) * 2 + 1_048_576)
            for filename, witness_table in pending_tables}
    plan[directory / "edges.parquet"] = ("permanent", int(table.nbytes) * 2 + 1_048_576)
    plan[directory / "complete.json"] = ("permanent", receipt_bytes)
    with CPUWriteBatch(ctx, plan) as writer:
        for filename, witness_table in pending_tables:
            bounded_table(writer, directory / filename, witness_table)
        bounded_table(writer, directory / "edges.parquet", table)
        return stage_receipt(writer, directory, binding, files, **values)


def route_processes(source_root):
    """Host-side point-in-time admission; coordinator must itself be visible."""
    root, observed = Path(source_root).resolve(), []
    for process in psutil.process_iter():
        try:
            if process.uids().real != os.getuid():
                continue
            name, command = process.name(), process.cmdline()
            if "python" not in name.lower() and not (command and "python" in Path(command[0]).name.lower()):
                continue
            if not Path(process.cwd()).resolve().is_relative_to(root):
                continue
            observed.append({"pid": process.pid, "create_time": process.create_time(),
                             "name": name, "cmdline": command, "affinity": process.cpu_affinity()})
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError("cannot audit all route workers") from error
    if not any(row["pid"] == os.getpid() for row in observed):
        raise RuntimeError("coordinator missing from host route process audit")
    if len(observed) > MAX_PROCESSES:
        raise RuntimeError("route already exceeds authorized 48-process limit")
    return observed


def _allowed_cpus():
    cpus = set()
    for part in os.environ.get("V16_ORIGINAL_ALLOWED_CPUS", "").split(","):
        if part:
            pair = part.split("-")
            cpus.update(range(int(pair[0]), int(pair[-1]) + 1))
    if not cpus:
        raise ValueError("original host CPU affinity is required")
    return cpus


def _file_stamp(path):
    value = Path(path).stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns]


def _source_bindings(ctx):
    names = ("graph_parallel_spill.py", "pipeline.py", "context.py", "runtime.py", "compact.py",
             "storage_context.py", "multiroot_budget.py", "cpu_write_batch.py", "bounded_lifecycle.py", "execution_policy.py", "budget.py",
             "budget_history_patch.py", "budget_inventory.py", "single_pass_budget.py", "failed_result_inventory.py", "budget_transaction.py")
    paths = [Path(__file__).with_name(name) for name in names]
    paths.append(ctx.source_root / "src/contextmotifsurv_v16/v16_3p/graph_opportunities.py")
    return {**{str(path.relative_to(ctx.source_root)): sha(path) for path in paths},
            'storage_binding': storage_binding(ctx)}


class GraphMonitor:
    """Own bounded absolute log, all-thread CPU sampling and strict one-core guard."""
    def __init__(self, ctx, path, cpu):
        self.ctx, self.path, self.cpu = ctx, Path(path), cpu
        self.process = psutil.Process()
        self.done = threading.Event()
        self.previous = None
        self.peak_cpu = self.peak_rss = self.samples = 0
        self.failure = None
        self.thread = self.stream = self.reservation = None
        self.lifecycle = None
        self.writer_ctx = ctx
        self.started = time.monotonic()

    def sample(self):
        clock = time.monotonic()
        consumed = sum(self.process.cpu_times()[:2])
        percent = None
        if self.previous and clock - self.previous[0] >= .25:
            percent = 100 * (consumed - self.previous[1]) / (clock - self.previous[0])
        self.previous = clock, consumed
        row = {"UTC": now(), "pid": self.process.pid, "comm": self.process.name(),
               "cmdline": self.process.cmdline(), "affinity": self.process.cpu_affinity(),
               "CPU_percent": percent, "cpu_seconds": consumed,
               "threads": self.process.num_threads(), "rss_bytes": self.process.memory_info().rss}
        import json
        self.stream.write((json.dumps(row) + "\n").encode())
        self.stream.flush()
        self.samples += 1
        self.peak_cpu = max(self.peak_cpu, percent or 0)
        self.peak_rss = max(self.peak_rss, row["rss_bytes"])
        if (row["comm"] != "python" or row["cmdline"] != ["python"]
                or row["affinity"] != [self.cpu] or (percent or 0) >= 200):
            raise RuntimeError("parallel graph worker resource identity violation: " + repr(row))

    def loop(self):
        while not self.done.wait(2):
            try:
                self.sample()
            except BaseException as error:
                self.failure = repr(error)
                os.kill(os.getpid(), 15)
                return

    def __enter__(self):
        try:
            if lifecycle_supported(self.ctx):
                self.lifecycle = BoundedLifecycle(self.ctx, {
                    self.path: ('permanent', RESOURCE_BYTES),
                    self.path.with_suffix('.summary.json'): ('permanent', 64_000)})
                self.writer_ctx = self.lifecycle.__enter__()
                self.stream = self.lifecycle.open_log(self.path)
            else:
                self.reservation = self.ctx.budget.acquire(str(self.path.parent), RESOURCE_BYTES + 128_000)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.stream = BoundedFile(self.path, RESOURCE_BYTES)
            self.sample()
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
            return self
        except BaseException as error:
            if self.stream is not None:
                self.stream.close()
            if self.lifecycle is not None and self.lifecycle.started and not self.lifecycle.closed:
                self.lifecycle.__exit__(type(error), error, error.__traceback__)
            elif self.reservation is not None:
                self.ctx.budget.release(self.reservation, "failed_retained")
            raise

    def __exit__(self, kind, value, tb):
        self.done.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError("graph monitor still running; reservation retained")
        try:
            self.sample()
        except BaseException as error:
            self.failure = repr(error)
            if value is not None:
                value.add_note("final graph monitor sample: " + repr(error))
        finally:
            self.stream.close()
        failure = value
        if failure is None and self.failure:
            failure = RuntimeError(self.failure)
        try:
            bounded_json(self.writer_ctx, self.path.with_suffix(".summary.json"), {
                "schema": SCHEMA, "UTC": now(), "pid": self.process.pid,
                "samples": self.samples, "wall_seconds": time.monotonic() - self.started,
                "peak_CPU_percent": self.peak_cpu, "peak_rss_bytes": self.peak_rss,
                "failure": self.failure, "monitor_scope": "this process, all threads, sampled every 2 seconds"})
        except BaseException as error:
            failure = error
            raise
        finally:
            if self.lifecycle is not None:
                self.lifecycle.__exit__(type(failure) if failure else None, failure,
                                        failure.__traceback__ if failure else None)
            else:
                self.ctx.budget.release(self.reservation, "failed_retained" if kind or self.failure or failure else "complete")
        if self.failure and value is None:
            raise RuntimeError(self.failure)
        return False


def _worker(spec_path, spec_sha256, worker_index, points_fd):
    apply_memory_policy()
    from ..v16_3p.runtime import configure
    limits = configure()
    spec_path = Path(spec_path)
    if sha(spec_path) != spec_sha256:
        raise ValueError("parallel graph attempt specification changed")
    spec = read_json(spec_path)
    assignment = spec["workers"][worker_index]
    cpu = assignment["cpu"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") or os.sched_getaffinity(0) != {cpu}:
        raise ValueError("parallel graph worker must be CPU-only on its assigned CPU")
    ctx = TaskContext.from_wsi(spec["wsi_id"], data_root=spec["data_root"], source_root=spec["source_root"])
    if spec["source_sha256"] != _source_bindings(ctx):
        raise ValueError("parallel graph implementation changed during launch")
    attempt = spec_path.parent / ("worker" + str(worker_index))
    receipt = {"schema": SCHEMA, "status": "running", "started_UTC": now(),
               "pid": os.getpid(), "create_time": psutil.Process().create_time(),
               "cpu": cpu, "worker_index": worker_index, "specification_sha256": spec_sha256,
               "completed_shards": []}
    mapping = points = candidates = None
    try:
        with GraphMonitor(ctx, attempt / "resources.jsonl", cpu):
            mapping, points = open_sealed_points(points_fd, spec["points_shape"], spec["points_sha256"])
            candidate_path = Path(spec["candidates_path"])
            if _file_stamp(candidate_path) != spec["candidates_stamp"] or sha(candidate_path) != spec["candidates_sha256"]:
                raise ValueError("frozen candidate cache changed before graph worker")
            if sha(ctx.result_dir / "compact/graph/triangulation_complete.json") != spec["triangulation_receipt_sha256"]:
                raise ValueError("triangulation binding changed before graph worker")
            if sha(ctx.result_dir / "compact/graph/strict_triangulation_verified.json") != spec["strict_gate_sha256"]:
                raise ValueError("strict triangulation gate changed before graph worker")
            candidates = np.load(candidate_path, mmap_mode="r", allow_pickle=False)
            oracle = PatchStateOracle(ctx)
            for ordinal, (start, end) in enumerate(assignment["shards"], 1):
                value = compute_edge_shard(ctx, points, candidates, oracle, spec["graph_version"], start, end,
                                           use_batch=True)
                receipt["completed_shards"].append({"start": start, "end": end,
                    "complete_sha256": sha(_shard_directory(ctx, start, end) / "complete.json"),
                    "accepted": value["totals"]["accepted"]})
                if ordinal % 4 == 0 or ordinal == len(assignment["shards"]):
                    bounded_json(ctx, attempt / "checkpoint.json", receipt)
            if _file_stamp(candidate_path) != spec["candidates_stamp"]:
                raise ValueError("candidate cache changed while graph worker was reading")
            receipt["status"] = "complete"
    except BaseException as error:
        receipt.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        del candidates, points
        if mapping is not None:
            mapping.close()
        os.close(points_fd)
        receipt["ended_UTC"] = now()
        bounded_json(ctx, attempt / "receipt.json", receipt)
        del limits


def _launch_worker(ctx, attempt, spec_path, spec_sha, assignment, index, points_fd, lock_fd,
                   stdout_lifecycle=None):
    from ..v16_3p.runtime import PYTHON, THREAD_ENV
    directory = attempt / ("worker" + str(index))
    reservation = (None if stdout_lifecycle is not None else
                   ctx.budget.acquire(str(directory), LOG_BYTES + 128_000))
    process = stream = thread = None
    job = {"reservation": reservation, "process": None, "thread": None,
           "stream": None, "output_error": None, "index": index}
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stream = job["stream"] = (stdout_lifecycle.open_log(directory / "stdout.log")
            if stdout_lifecycle is not None else BoundedFile(directory / "stdout.log", LOG_BYTES))
        env = os.environ.copy()
        env.update({name: "1" for name in THREAD_ENV})
        env.update(CUDA_VISIBLE_DEVICES="", V16_3P_GPU_UUID="", PYTHONDONTWRITEBYTECODE="1")
        # Keep the same flock open-file description alive in every child. If
        # the coordinator dies, surviving writers still block another attempt;
        # the lock is released only after its final inherited descriptor closes.
        process = job["process"] = subprocess.Popen(["python"], executable=str(PYTHON),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, cwd=ctx.source_root, pass_fds=[points_fd, lock_fd])
        job["create_time"] = psutil.Process(process.pid).create_time()

        def drain():
            try:
                while True:
                    block = process.stdout.read(4096)
                    if not block:
                        break
                    stream.write(block)
                    stream.flush()
            except BaseException as error:
                job["output_error"] = repr(error)
                if process.poll() is None:
                    process.terminate()

        thread = job["thread"] = threading.Thread(target=drain, daemon=True)
        thread.start()
        code = ("import os,sys\nos.sched_setaffinity(0,[" + str(assignment["cpu"]) + "])\n"
                "sys.path.insert(0,'src')\n"
                "from contextmotifsurv_v16.v16_3t.graph_parallel_spill import _worker\n"
                "_worker(" + ",".join(repr(v) for v in (str(spec_path), spec_sha, index, points_fd)) + ")\n")
        process.stdin.write(code.encode())
        process.stdin.close()
        return job
    except BaseException as error:
        try:
            _close_job(ctx, job, abort=True)
        except BaseException as cleanup:
            error.add_note("parallel graph startup cleanup: " + repr(cleanup))
        raise


def _close_job(ctx, job, abort=False):
    process, thread = job["process"], job["thread"]
    if process is not None:
        if abort and process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
        if thread is not None and thread.ident is not None:
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("graph worker log drain still alive; reservation retained")
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()
    if job["stream"] is not None:
        job["stream"].close()
    if job["reservation"] is not None:
        ctx.budget.release(job["reservation"], "failed_retained" if abort or job["output_error"] else "complete")
        job["reservation"] = None


def _entry(ctx, start, end, version):
    directory = _shard_directory(ctx, start, end)
    receipt = require_stage(directory, {"graph_version": version, "start": start, "end": end})
    if receipt is None:
        return None
    return {"name": directory.name, "complete_sha256": sha(directory / "complete.json"), **receipt}


def compute_pending_edge_shards(ctx, points, candidates_path, version, *, shard_size=SHARD_SIZE,
                                expected_points_sha256, maximum_workers=MAX_PROCESSES):
    """Return all unchanged shard receipts, ordered by original candidate start.

    Caller must own the sole T controller and have passed the original strict
    triangulation gate. Admission counts controller/coordinator/monitor helpers;
    independently launched future route pools must honor the same shared cap.
    """
    from .execution_policy import validate_worker_pools
    apply_memory_policy()
    if shard_size != SHARD_SIZE or type(maximum_workers) is not int or not 1 <= maximum_workers <= MAX_PROCESSES:
        raise ValueError("fixed 8192-shard and shared 48-process limits required")
    points = np.asarray(points)
    if points.dtype != np.dtype("float64") or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("original binary64 point matrix required")
    points = np.ascontiguousarray(points)
    if _array_sha(points) != expected_points_sha256:
        raise ValueError("graph coordinates changed before parallel admission")
    candidates_path = ctx.budget.resolve_path(candidates_path, 'scratch')
    if candidates_path != ctx.scratch_dir / "graph/delaunay_candidates.npy":
        raise ValueError("only the frozen candidate cache may enter graph scheduling")
    graph_directory = ctx.result_dir / "compact/graph"
    tri_path = graph_directory / "triangulation_complete.json"
    tri, strict = read_json(tri_path), read_json(graph_directory / "strict_triangulation_verified.json")
    if (tri.get("status") != "complete" or tri["binding"]["points_sha256"] != expected_points_sha256
            or Path(tri["candidate_path"]) != candidates_path
            or sha(candidates_path) != tri["candidate_sha256"]
            or strict.get("passed") is not True or strict.get("status") != "complete"
            or strict["binding"]["points_sha256"] != expected_points_sha256):
        raise ValueError("original candidate/point/strict-triangulation bindings differ")
    candidates = np.load(candidates_path, mmap_mode="r", allow_pickle=False)
    if (candidates.ndim != 2 or candidates.shape[1] != 2 or candidates.dtype.kind not in "iu"
            or len(candidates) != tri["candidate_count"]):
        raise ValueError("frozen candidate shape/count differs")
    ranges = [(start, min(start + SHARD_SIZE, len(candidates))) for start in range(0, len(candidates), SHARD_SIZE)]
    del candidates
    lock_path = ctx.manifest_dir / "graph_parallel.lock"
    with ctx.budget.reserve(str(lock_path), 16384):
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            complete, pending = {}, []
            for start, end in ranges:
                previous = _entry(ctx, start, end, version)
                if previous is None:
                    pending.append((start, end))
                else:
                    complete[start] = previous
            if not pending:
                return [complete[start] for start, _ in ranges]
            observed = route_processes(ctx.source_root)
            occupied = {cpu for process in observed for cpu in process["affinity"]}
            allowed = _allowed_cpus()
            cpus = sorted(allowed - occupied)
            count = min(maximum_workers, len(pending), MAX_PROCESSES - len(observed), len(cpus))
            if count < 1:
                raise RuntimeError("no free route CPU worker capacity for graph shards")
            validate_worker_pools([len(observed), count], len(allowed))
            stamp = str(time.time_ns())
            attempt = ctx.log_dir / "parallel_graph" / ctx.wsi_id / stamp
            spec_path = attempt / "specification.json"
            assignments = [{"cpu": cpus[i], "shards": pending[i::count]} for i in range(count)]
            spec = {"schema": SCHEMA, "UTC": now(), "wsi_id": ctx.wsi_id,
                "data_root": str(ctx.data_root), "source_root": str(ctx.source_root),
                "graph_version": version, "shard_size": SHARD_SIZE,
                "points_sha256": expected_points_sha256, "points_shape": list(points.shape),
                "points_transport": "sealed anonymous memfd, MAP_PRIVATE PROT_READ child mmap",
                "candidates_path": str(candidates_path), "candidates_sha256": tri["candidate_sha256"],
                "candidates_stamp": _file_stamp(candidates_path),
                "triangulation_receipt_sha256": sha(tri_path),
                "strict_gate_sha256": sha(graph_directory / "strict_triangulation_verified.json"),
                "source_sha256": _source_bindings(ctx), "workers": assignments,
                "existing_route_processes": observed, "maximum_all_route_processes": MAX_PROCESSES,
                "library_threads": 1, "CPU_percent_per_PID_strictly_below": 200,
                "write_batch": {"witness_tables": WITNESS_BATCH_TABLES,
                    "witness_queue_bytes": WITNESS_BATCH_BYTES, "unchanged_oversized_table_written_alone": True,
                    "tail_witness_edge_and_complete_receipt_together": True, "worker_checkpoint_every_shards": 4},
                "reused_complete_shards": len(complete), "new_shards": len(pending)}
            bounded_json(ctx, spec_path, spec)
            spec_sha = sha(spec_path)
            descriptor = sealed_points_fd(points, expected_points_sha256)
            active, records = [], []
            stdout_lifecycle = None
            last_progress = 0.
            last_published_progress = None
            try:
                if lifecycle_supported(ctx):
                    stdout_lifecycle = BoundedLifecycle(ctx, {
                        attempt / ('worker' + str(index)) / 'stdout.log': ('permanent', LOG_BYTES)
                        for index in range(count)})
                    stdout_lifecycle.__enter__()
                for index, assignment in enumerate(assignments):
                    # Recheck after setup, accounting for already-started children.
                    current = route_processes(ctx.source_root)
                    if len(current) + count - len(active) > MAX_PROCESSES:
                        raise RuntimeError("route worker capacity changed before graph launch")
                    occupied_now = {cpu for row in current for cpu in row["affinity"]
                                    if row["pid"] not in {job["process"].pid for job in active}}
                    if assignment["cpu"] in occupied_now:
                        raise RuntimeError("assigned graph CPU became occupied before launch")
                    active.append(_launch_worker(ctx, attempt, spec_path, spec_sha, assignment, index, descriptor,
                                                 lock.fileno(), stdout_lifecycle=stdout_lifecycle))
                while active:
                    for job in list(active):
                        status = job["process"].poll()
                        if status is None:
                            continue
                        _close_job(ctx, job, abort=status != 0)
                        active.remove(job)
                        receipt_path = attempt / ("worker" + str(job["index"])) / "receipt.json"
                        worker_receipt = read_json(receipt_path) if receipt_path.exists() else {}
                        records.append({"worker_index": job["index"], "pid": job["process"].pid,
                            "returncode": status, "receipt_path": str(receipt_path),
                            "output_error": job["output_error"]})
                        if (status != 0 or job["output_error"] or worker_receipt.get("status") != "complete"
                                or worker_receipt.get("specification_sha256") != spec_sha
                                or worker_receipt.get("pid") != job["process"].pid
                                or worker_receipt.get("create_time") != job["create_time"]
                                or worker_receipt.get("cpu") != assignments[job["index"]]["cpu"]
                                or [(r.get("start"), r.get("end")) for r in worker_receipt.get("completed_shards", [])]
                                   != assignments[job["index"]]["shards"]):
                            raise RuntimeError("parallel graph worker failed: " + repr(records[-1]))
                    if time.monotonic() - last_progress >= 5 or not active:
                        route_processes(ctx.source_root)
                        for start, end in pending:
                            if start not in complete and (_shard_directory(ctx, start, end) / "complete.json").exists():
                                complete[start] = _entry(ctx, start, end, version)
                        finished = sum(value["end"] - value["start"] for value in complete.values())
                        prefix = 0
                        for start, end in ranges:
                            if start not in complete:
                                break
                            prefix = end
                        progress = {
                            "stage": "graph", "candidates": finished, "total_candidates": tri["candidate_count"],
                            "accepted": sum(value["totals"]["accepted"] for value in complete.values()),
                            "contiguous_candidates": prefix, "completed_shards": len(complete),
                            "running_workers": len(active)}
                        if progress != last_published_progress:
                            bounded_json(ctx, ctx.result_dir / "pipeline_progress.json", {**progress, "UTC": now()})
                            last_published_progress = progress
                        last_progress = time.monotonic()
                    if active:
                        time.sleep(1)
                if len(complete) != len(ranges):
                    raise ValueError("parallel graph completion omitted shards")
                if _file_stamp(candidates_path) != spec["candidates_stamp"] or _source_bindings(ctx) != spec["source_sha256"]:
                    raise ValueError("parallel graph sources or candidates changed during attempt")
                if stdout_lifecycle is not None:
                    stdout_lifecycle.__exit__(None, None, None)
                bounded_json(ctx, attempt / "complete.json", {"schema": SCHEMA, "status": "complete",
                    "UTC": now(), "specification_sha256": spec_sha, "workers": records,
                    "completed_shards": len(complete), "reused_shards": spec["reused_complete_shards"],
                    "scientific_metadata_unchanged": True})
                return [complete[start] for start, _ in ranges]
            except BaseException as error:
                try:
                    bounded_json(ctx, attempt / "failure.json", {"schema": SCHEMA, "status": "failed",
                        "UTC": now(), "error": repr(error), "traceback": traceback.format_exc(),
                        "specification_sha256": spec_sha, "completed_workers": records})
                except BaseException as publication_error:
                    error.add_note("parallel graph failure publication: " + repr(publication_error))
                raise
            finally:
                cleanup = []
                for job in active:
                    try:
                        _close_job(ctx, job, abort=True)
                    except BaseException as error:
                        cleanup.append(repr(error))
                if stdout_lifecycle is not None and stdout_lifecycle.started and not stdout_lifecycle.closed:
                    try:
                        if cleanup or any(job['process'].poll() is None or
                                (job['thread'] is not None and job['thread'].is_alive()) for job in active):
                            raise RuntimeError('graph child/drain cleanup incomplete; stdout credit retained')
                        failure = sys.exc_info()[1] or RuntimeError('graph attempt did not complete')
                        stdout_lifecycle.__exit__(type(failure), failure, failure.__traceback__)
                    except BaseException as error:
                        cleanup.append(repr(error))
                os.close(descriptor)
                if cleanup:
                    current_error = sys.exc_info()[1]
                    if current_error is not None:
                        current_error.add_note("parallel graph cleanup errors: " + repr(cleanup))
                    else:
                        raise RuntimeError("parallel graph cleanup errors: " + repr(cleanup))
