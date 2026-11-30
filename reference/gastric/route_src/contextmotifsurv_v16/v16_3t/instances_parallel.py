"""Parallel execution of original fixed 4096-node minimal-instance shards.

All numerical predicates, row order, 65536-row batches, and serialized scientific
shards remain the original pipeline rules. This module only schedules disjoint
shards and reduces their original integer counters in ascending shard order.
"""
from contextlib import ExitStack
from pathlib import Path
import fcntl
import hashlib
import json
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

from .budget import BoundedFile, StorageBudgetBlock, NS, now
from .compact import SCHEMA, TOPOLOGIES, STATUSES, sha
from .context import PatchStateOracle
from .storage_context import TaskContext, storage_binding
from .pipeline import bounded_json, bounded_npy, read_json, _counts, empty_totals
from .graph_parallel_spill import (sealed_points_fd, open_sealed_points, _array_sha,
    route_processes, _allowed_cpus, _file_stamp, GraphMonitor, _close_job)
from ..v16_3p.graph_opportunities import iter_topology_indices

EXECUTION_SCHEMA = "v16_3t_parallel_instance_shards.1"
SHARD_SIZE = 4096
from .execution_policy import MAX_PROCESSES, apply_memory_policy
LOG_BYTES = 8_000_000
RESOURCE_BYTES = 16_000_000
SHARD_JSON_BYTES = 65_536
GRAPH_ARRAYS = ("edges.npy", "csr_indptr.npy", "csr_indices.npy")


def _identity(version, start, end):
    name = f"s{start:09d}_{end:09d}"
    binding = {"graph_version": version, "start": start, "end": end,
        "schema": SCHEMA, "host": "equal_member_centroid_exact_D_halfopen_patch_v1"}
    return name, binding


def _entry(ctx, version, start, end):
    name, binding = _identity(version, start, end)
    base = ctx.result_dir / "compact/instances"
    path = ctx.budget.resolve_path(base / (name + ".complete.json"), "permanent")
    if not path.exists():
        return None
    receipt = read_json(path)
    expected = {topology + "/" + name + ".parquet" for topology in ("open_path", "triangle")}
    expected.add(name + ".patch_Q.npy")
    if (receipt.get("status") != "complete" or receipt.get("binding") != binding
            or receipt.get("name") != name or receipt.get("start") != start or receipt.get("end") != end
            or set(receipt.get("files", {})) != expected):
        raise ValueError("instance shard recovery identity differs")
    for filename, digest in receipt["files"].items():
        artifact = ctx.budget.resolve_path(base / filename, "permanent")
        if sha(artifact) != digest:
            raise ValueError("completed instance shard artifact changed")
    return receipt


def _archive_partials(ctx, version, start, end, *, completed):
    name, binding = _identity(version, start, end)
    base = ctx.result_dir / "compact/instances"
    files = [base / topology / (name + ".parquet") for topology in ("open_path", "triangle")]
    files.extend((base / (name + ".patch_Q.npy"), base / (name + ".complete.json")))
    retain = []
    for path in files:
        if not completed and path.exists():
            if path == files[-1]:
                raise ValueError("completed instance receipt cannot be archived as partial")
            retain.append(path)
        retain.extend(sorted(path.parent.glob(path.name + ".*.tmp")))
    if not retain:
        return
    physical_root = ctx.budget.root_for(base)
    archive = physical_root / "provenance" / NS / "engineering/graph_parallel_partial_shards" / ctx.wsi_id / (
        "instances_" + name + "." + str(os.getpid()) + "." + str(time.time_ns()))
    with ctx.budget.reserve(str(archive), 128_000):
        archive.mkdir(parents=True, exist_ok=False)
        moved = []
        for source in retain:
            source = ctx.budget.resolve_path(source, "permanent")
            destination = archive / source.relative_to(base)
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = sha(source)
            ctx.budget.rename(source, destination)
            moved.append({"source": str(source), "destination": str(destination), "sha256": digest})
        bounded_json(ctx, archive / "archive.json", {"schema": EXECUTION_SCHEMA, "UTC": now(),
            "stage": "instances", "status": "partial_retained", "binding": binding,
            "complete_canonical_preserved": completed, "files": moved, "files_deleted": False})


def _instance_write_plan(ctx, name, wedge_bound, patch_count):
    base = ctx.result_dir / 'compact/instances'
    return {
        base / 'open_path' / (name + '.parquet'): ('permanent', wedge_bound * 128 + 1_048_576),
        base / 'triangle' / (name + '.parquet'): ('permanent', wedge_bound * 128 + 1_048_576),
        base / (name + '.patch_Q.npy'): ('permanent', patch_count * 3 * 8 + 65_536),
        base / (name + '.complete.json'): ('permanent', SHARD_JSON_BYTES)}


def compute_instance_shard(ctx, points, edges, indptr, indices, oracle, graph_version,
                           start, end, node_owner=None, node_status=None, *, use_batch=False):
    """Write one original shard; a complete valid shard is reused byte-for-byte."""
    if (type(start) is not int or type(end) is not int or start < 0 or start % SHARD_SIZE
            or end != min(start + SHARD_SIZE, len(points)) or start >= end):
        raise ValueError("instance work must preserve original 4096-node boundaries")
    previous = _entry(ctx, graph_version, start, end)
    if previous is not None:
        _archive_partials(ctx, graph_version, start, end, completed=True)
        return previous
    _archive_partials(ctx, graph_version, start, end, completed=False)
    out = ctx.result_dir / "compact"
    ip, ix = indptr, indices
    name, binding = _identity(graph_version, start, end)
    receipt_path = out / "instances" / (name + ".complete.json")
    index_type = pa.int32() if len(points) <= np.iinfo(np.int32).max else pa.int64()
    if node_owner is None or node_status is None:
        node_owner, node_status = oracle.query_points(points[:, 0], points[:, 1])
    if np.any(node_status):
        raise ValueError("enumeration member not in D")
    lo, hi = np.searchsorted(edges[:, 0], [start, end])
    local_counts = np.zeros((len(oracle.frame), 3), np.int64)
    local_totals = empty_totals()
    filenames = [topology + "/" + name + ".parquet" for topology in ("open_path", "triangle")]
    edge_part = edges[lo:hi]
    dyads = pa.table({"a": edge_part[:, 0], "b": edge_part[:, 1],
                      "c": np.full(len(edge_part), -1, np.int64)})
    _counts(points, dyads, "dyad", oracle, local_counts, local_totals, node_owner, node_status)
    # A fixed center shard can still have many triples. Bound its disk
    # extent from CSR degrees, and stream only 65,536 rows in memory.
    wedge_bound = sum(int(d) * (int(d) - 1) // 2 for d in np.diff(ip[start:end + 1]))
    byte_bound = wedge_bound * 128 + 1_048_576
    pending = {topology: [] for topology in ("open_path", "triangle")}
    schemas = {topology: pa.schema([(key, index_type) for key in ("a", "b", "c")] +
                 ([("center_role", pa.uint8())] if topology == "open_path" else []))
               for topology in pending}
    # Reuse and partial preservation above use the original parent budget.
    # This exact four-file allocation lasts until both Parquet writers, Q and
    # the original final scientific receipt have committed and closed.
    with ExitStack() as batch_stack:
        writer_ctx = ctx
        if use_batch:
            from .cpu_write_batch import CPUWriteBatch
            writer_ctx = batch_stack.enter_context(CPUWriteBatch(
                ctx, _instance_write_plan(ctx, name, wedge_bound, len(oracle.frame))))
        with ExitStack() as stack:
            writers = {}
            for topology in pending:
                stream = stack.enter_context(writer_ctx.budget.artifact(out / "instances" / topology / (name + ".parquet"), byte_bound))
                writers[topology] = stack.enter_context(pq.ParquetWriter(stream, schemas[topology], compression="zstd", compression_level=3))
            def flush(topology):
                if not pending[topology]:
                    return
                rows = np.asarray(pending[topology], np.int64).reshape(-1, 4)
                data = {key: pa.array(rows[:, j], index_type) for j, key in enumerate(("a", "b", "c"))}
                if topology == "open_path":
                    roles = np.argmax(rows[:, :3] == rows[:, 3, None], axis=1).astype(np.uint8)
                    data["center_role"] = pa.array(roles, pa.uint8())
                table = pa.table(data, schema=schemas[topology])
                writers[topology].write_table(table)
                _counts(points, table, topology, oracle, local_counts, local_totals, node_owner, node_status)
                pending[topology].clear()
            for topology, members, center in iter_topology_indices(ip, ix, start, end):
                if topology != "dyad":
                    pending[topology].append((*members, center))
                    if len(pending[topology]) >= 65536:
                        flush(topology)
            for topology in pending:
                flush(topology)
        filename = name + ".patch_Q.npy"
        bounded_npy(writer_ctx, out / "instances" / filename, local_counts)
        filenames.append(filename)
        receipt = {"schema": SCHEMA, "status": "complete", "UTC": now(), "binding": binding,
                   "files": {n: sha(out / "instances" / n) for n in filenames},
                   "name": name, "start": start, "end": end, "dyad_edge_start": int(lo),
                   "dyad_edge_stop": int(hi), "counts": {t: local_totals[t]["total"] for t in TOPOLOGIES},
                   "totals": local_totals}
        bounded_json(writer_ctx, receipt_path, receipt)
    return receipt

def _launch_worker(ctx, attempt, spec_path, spec_sha, assignment, index, points_fd, lock_fd):
    from ..v16_3p.runtime import PYTHON, THREAD_ENV
    directory = attempt / ("worker" + str(index))
    reservation = ctx.budget.acquire(str(directory), LOG_BYTES + 128_000)
    process = stream = thread = None
    job = {"reservation": reservation, "process": None, "thread": None,
           "stream": None, "output_error": None, "index": index}
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stream = job["stream"] = BoundedFile(directory / "stdout.log", LOG_BYTES)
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
                "from contextmotifsurv_v16.v16_3t.instances_parallel import _worker\n"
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


def _source_bindings(ctx):
    names = ('instances_parallel.py', 'pipeline.py', 'graph_parallel_spill.py', 'context.py',
             'compact.py', 'storage_context.py', 'multiroot_budget.py',
             'cpu_write_batch.py', 'bounded_lifecycle.py', 'execution_policy.py', 'budget.py', 'budget_inventory.py',
             'graph_parallel.py', 'budget_transaction.py')
    paths = [Path(__file__).with_name(name) for name in names]
    paths.append(ctx.source_root / 'src/contextmotifsurv_v16/v16_3p/graph_opportunities.py')
    return {**{str(path.relative_to(ctx.source_root)): sha(path) for path in paths},
            'storage_binding': storage_binding(ctx)}


def _graph_inputs(ctx, points, expected_receipt=None):
    base = ctx.result_dir / 'compact/graph'
    path = ctx.budget.resolve_path(base / 'complete.json', 'permanent')
    receipt = read_json(path)
    if (receipt.get('status') != 'complete' or receipt.get('node_count') != len(points)
            or receipt.get('binding', {}).get('points_sha256') != _array_sha(points)
            or (expected_receipt is not None and receipt != expected_receipt)):
        raise ValueError('instances require the original complete graph and exact point binding')
    refs, arrays = {}, []
    for name in GRAPH_ARRAYS:
        artifact = ctx.budget.resolve_path(base / name, 'permanent')
        digest = sha(artifact)
        if receipt.get('files', {}).get(name) != digest:
            raise ValueError('instance graph array differs from complete graph: ' + name)
        refs[name] = {'path': str(artifact), 'sha256': digest, 'stamp': _file_stamp(artifact)}
        arrays.append(np.load(artifact, mmap_mode='r', allow_pickle=False))
    edges, ip, ix = arrays
    if (edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu'
            or len(edges) != receipt.get('edge_count') or ip.ndim != 1 or ix.ndim != 1
            or ip.dtype != np.dtype('int64') or ix.dtype.kind not in 'iu'
            or len(ip) != len(points) + 1 or ip[0] != 0 or ip[-1] != len(ix)
            or np.any(ip[1:] < ip[:-1]) or len(ix) != 2 * len(edges)
            or (len(ix) and (ix.min() < 0 or ix.max() >= len(points)))
            or (len(edges) and (np.any(edges[:, 0] >= edges[:, 1]) or np.any(edges[1:, 0] < edges[:-1, 0])))):
        raise ValueError('completed graph CSR/edge shape or index order differs')
    return receipt, arrays, {'complete_sha256': sha(path), 'arrays': refs}


def _worker(spec_path, spec_sha256, worker_index, points_fd):
    apply_memory_policy()
    from ..v16_3p.runtime import configure
    limits = configure()
    spec_path = Path(spec_path)
    if sha(spec_path) != spec_sha256:
        raise ValueError('instance attempt specification changed')
    spec = read_json(spec_path)
    assignment = spec['workers'][worker_index]
    cpu = assignment['cpu']
    if os.environ.get('CUDA_VISIBLE_DEVICES') or os.sched_getaffinity(0) != {cpu}:
        raise ValueError('instance worker must be CPU-only on its assigned CPU')
    ctx = TaskContext.from_wsi(spec['wsi_id'], data_root=spec['data_root'], source_root=spec['source_root'])
    if spec['source_sha256'] != _source_bindings(ctx):
        raise ValueError('instance worker implementation changed during launch')
    attempt = spec_path.parent / ('worker' + str(worker_index))
    receipt = {'schema': EXECUTION_SCHEMA, 'status': 'running', 'started_UTC': now(),
        'pid': os.getpid(), 'create_time': psutil.Process().create_time(), 'cpu': cpu,
        'worker_index': worker_index, 'specification_sha256': spec_sha256, 'completed_shards': []}
    mapping = points = arrays = edges = ip = ix = None
    try:
        with GraphMonitor(ctx, attempt / 'resources.jsonl', cpu):
            mapping, points = open_sealed_points(points_fd, spec['points_shape'], spec['points_sha256'])
            graph, arrays, graph_binding = _graph_inputs(ctx, points)
            if graph_binding != spec['graph_binding'] or graph['graph_version'] != spec['graph_version']:
                raise ValueError('graph inputs changed before instance worker')
            edges, ip, ix = arrays
            oracle = PatchStateOracle(ctx)
            node_owner, node_status = oracle.query_points(points[:, 0], points[:, 1])
            if np.any(node_status):
                raise ValueError('instance member outside D')
            for shard_number, (start, end) in enumerate(assignment['shards'], 1):
                value = compute_instance_shard(ctx, points, edges, ip, ix, oracle,
                    spec['graph_version'], start, end, node_owner, node_status, use_batch=True)
                name = value['name']
                receipt['completed_shards'].append({'start': start, 'end': end,
                    'complete_sha256': sha(ctx.result_dir / 'compact/instances' / (name + '.complete.json')),
                    'counts': value['counts']})
                # Canonical shard receipts remain individually durable; this
                # attempt-only progress file need not trigger a scan per shard.
                if shard_number % 4 == 0 or shard_number == len(assignment['shards']):
                    bounded_json(ctx, attempt / 'checkpoint.json', receipt)
            for entry in graph_binding['arrays'].values():
                if _file_stamp(entry['path']) != entry['stamp']:
                    raise ValueError('graph array changed during instance worker')
            if sha(ctx.result_dir / 'compact/graph/complete.json') != graph_binding['complete_sha256']:
                raise ValueError('graph completion changed during instance worker')
            receipt['status'] = 'complete'
    except BaseException as error:
        receipt.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        del edges, ip, ix, arrays, points
        if mapping is not None:
            mapping.close()
        os.close(points_fd)
        receipt['ended_UTC'] = now()
        bounded_json(ctx, attempt / 'receipt.json', receipt)
        del limits


def _capacity(ctx, points, oracle_patches, ip, pending, maximum):
    """Conservative concurrency forecast; real per-artifact budgets stay binding."""
    from .budget import HARD, PERMANENT, METADATA_MARGIN
    if not pending:
        return 0, {}
    largest = max(sum(int(d) * (int(d) - 1) // 2 for d in np.diff(ip[start:end + 1]))
                  for start, end in pending)
    root = ctx.budget.root_for(ctx.result_dir)
    fs = os.statvfs(root)
    block = max(4096, fs.f_frsize, fs.f_bsize)
    first_start, first_end = pending[0]
    name, _ = _identity('capacity_forecast', first_start, first_end)
    plan = _instance_write_plan(ctx, name, largest, oracle_patches)
    batch_charged = 0
    for path, (_, maximum_bytes) in plan.items():
        missing = sum(not parent.exists() for parent in path.parents if parent.is_relative_to(root))
        rounded = ((maximum_bytes + block - 1) // block) * block
        batch_charged += rounded + max(8192, block) * (missing + 1)
    # New files and the full unspent batch reservation coexist until release.
    # Include JSON, allocated-block rounding and directories for all four paths.
    per_worker = 2 * batch_charged + LOG_BYTES + RESOURCE_BYTES + 3_000_000
    ledger = ctx.budget.snapshot()
    usage = ledger['usage']
    reserved = sum(row['maximum_bytes'] for row in ledger['reservations'].values())
    permanent_reserved = sum(row['maximum_bytes'] for row in ledger['reservations'].values()
                             if row['category'] == 'permanent')
    headroom = min(HARD - usage['total_bytes'] - reserved - METADATA_MARGIN,
                   PERMANENT - usage['permanent_bytes'] - permanent_reserved - METADATA_MARGIN)
    device = str(root.stat().st_dev)
    local_reserved = sum(row['maximum_bytes'] for row in ledger['reservations'].values()
                         if str(row['filesystem_device']) == device)
    local = usage['filesystem_available_by_device'][device]['available_bytes'] - local_reserved - METADATA_MARGIN
    if root == ctx.data_root:
        from .multiroot_budget import PRIMARY_FLOOR
        local -= PRIMARY_FLOOR
    disk_workers = max(0, min(headroom, local) // max(1, per_worker))
    primary_device = str(ctx.data_root.stat().st_dev)
    control_reserved = sum(row['maximum_bytes'] for row in ledger['reservations'].values()
                           if str(row['filesystem_device']) == primary_device)
    control_free = usage['filesystem_available_by_device'][primary_device]['available_bytes'] - control_reserved - METADATA_MARGIN
    disk_workers = min(disk_workers, max(0, control_free // (LOG_BYTES + RESOURCE_BYTES + 2_000_000)))
    # Coordinate memfd pages are shared; each worker owns owner/status arrays,
    # one oracle and bounded Python/Arrow batches. The estimate is not an RSS cap.
    memory_per_worker = 384_000_000 + len(points) * 24 + oracle_patches * 1024
    available_memory = max(0, psutil.virtual_memory().available - points.nbytes)
    memory_workers = available_memory // memory_per_worker
    count = min(maximum, int(disk_workers), int(memory_workers))
    if count < 1:
        raise StorageBudgetBlock('insufficient forecast capacity for one unchanged instance shard')
    return count, {'largest_wedge_bound': largest, 'estimated_worker_disk_bytes': per_worker,
        'estimated_four_file_batch_charged_bytes': batch_charged,
        'four_file_batch_json_bound_bytes': SHARD_JSON_BYTES,
        'estimated_private_memory_per_worker': memory_per_worker, 'available_memory': available_memory,
        'forecast_workers_by_disk': int(disk_workers), 'forecast_workers_by_memory': int(memory_workers),
        'forecast_is_guaranteed_upper_bound': False}


def compute_pending_instance_shards(ctx, points, graph_receipt, *, shard_nodes=SHARD_SIZE,
                                    maximum_workers=MAX_PROCESSES):
    from .execution_policy import validate_worker_pools
    apply_memory_policy()
    if shard_nodes != SHARD_SIZE or type(maximum_workers) is not int or not 1 <= maximum_workers <= MAX_PROCESSES:
        raise ValueError('original 4096-node shards and shared 48-process cap required')
    points = np.asarray(points)
    if points.dtype != np.dtype('float64') or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError('original binary64 point matrix required')
    points = np.ascontiguousarray(points)
    graph, arrays, graph_binding = _graph_inputs(ctx, points, graph_receipt)
    edges, ip, ix = arrays
    version = graph['graph_version']
    ranges = [(start, min(start + SHARD_SIZE, len(points))) for start in range(0, len(points), SHARD_SIZE)]
    lock_path = ctx.manifest_dir / 'instances_parallel.lock'
    with ctx.budget.reserve(str(lock_path), 16384):
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            complete, pending = {}, []
            for start, end in ranges:
                previous = _entry(ctx, version, start, end)
                if previous is None:
                    pending.append((start, end))
                else:
                    _archive_partials(ctx, version, start, end, completed=True)
                    complete[start] = previous
            if not pending:
                return [complete[start] for start, _ in ranges]
            observed = route_processes(ctx.source_root)
            occupied = {cpu for process in observed for cpu in process['affinity']}
            allowed = _allowed_cpus()
            cpus = sorted(allowed - occupied)
            count = min(maximum_workers, len(pending), MAX_PROCESSES - len(observed), len(cpus))
            if count < 1:
                raise RuntimeError('no route CPU capacity for instance shards')
            count, forecast = _capacity(ctx, points, int(ctx.task['n_patches']), ip, pending, count)
            validate_worker_pools([len(observed), count], len(allowed))
            attempt = ctx.log_dir / 'parallel_instances' / ctx.wsi_id / str(time.time_ns())
            spec_path = attempt / 'specification.json'
            assignments = [{'cpu': cpus[i], 'shards': pending[i::count]} for i in range(count)]
            spec = {'schema': EXECUTION_SCHEMA, 'UTC': now(), 'wsi_id': ctx.wsi_id,
                'data_root': str(ctx.data_root), 'source_root': str(ctx.source_root),
                'graph_version': version, 'shard_nodes': SHARD_SIZE,
                'points_sha256': _array_sha(points), 'points_shape': list(points.shape),
                'points_transport': 'sealed anonymous memfd, MAP_PRIVATE PROT_READ child mmap',
                'graph_binding': graph_binding, 'source_sha256': _source_bindings(ctx),
                'workers': assignments, 'existing_route_processes': observed,
                'maximum_all_route_processes': MAX_PROCESSES, 'library_threads': 1,
                'CPU_percent_per_PID_strictly_below': 200, 'capacity_forecast': forecast,
                'reused_complete_shards': len(complete), 'new_shards': len(pending)}
            bounded_json(ctx, spec_path, spec)
            spec_sha = sha(spec_path)
            descriptor = sealed_points_fd(points, spec['points_sha256'])
            active, records = [], []
            last_progress = 0.
            last_progress_state = None
            try:
                for index, assignment in enumerate(assignments):
                    current = route_processes(ctx.source_root)
                    if len(current) + count - len(active) > MAX_PROCESSES:
                        raise RuntimeError('route capacity changed before instance launch')
                    own = {job['process'].pid for job in active}
                    occupied_now = {cpu for row in current for cpu in row['affinity'] if row['pid'] not in own}
                    if assignment['cpu'] in occupied_now:
                        raise RuntimeError('assigned instance CPU became occupied')
                    active.append(_launch_worker(ctx, attempt, spec_path, spec_sha, assignment, index,
                                                 descriptor, lock.fileno()))
                while active:
                    for job in list(active):
                        status = job['process'].poll()
                        if status is None:
                            continue
                        _close_job(ctx, job, abort=status != 0)
                        active.remove(job)
                        receipt_path = attempt / ('worker' + str(job['index'])) / 'receipt.json'
                        worker = read_json(receipt_path) if receipt_path.exists() else {}
                        records.append({'worker_index': job['index'], 'pid': job['process'].pid,
                            'returncode': status, 'receipt_path': str(receipt_path), 'output_error': job['output_error']})
                        if (status != 0 or job['output_error'] or worker.get('status') != 'complete'
                                or worker.get('specification_sha256') != spec_sha or worker.get('pid') != job['process'].pid
                                or worker.get('create_time') != job['create_time']
                                or worker.get('cpu') != assignments[job['index']]['cpu']
                                or [(r.get('start'), r.get('end')) for r in worker.get('completed_shards', [])]
                                   != assignments[job['index']]['shards']):
                            raise RuntimeError('parallel instance worker failed: ' + repr(records[-1]))
                        for row in worker['completed_shards']:
                            name, _ = _identity(version, row['start'], row['end'])
                            path = ctx.result_dir / 'compact/instances' / (name + '.complete.json')
                            if sha(path) != row['complete_sha256']:
                                raise ValueError('worker instance receipt changed after commit')
                    if time.monotonic() - last_progress >= 5 or not active:
                        route_processes(ctx.source_root)
                        for start, end in pending:
                            name, _ = _identity(version, start, end)
                            if start not in complete and (ctx.result_dir / 'compact/instances' / (name + '.complete.json')).exists():
                                complete[start] = _entry(ctx, version, start, end)
                        prefix = 0
                        for start, end in ranges:
                            if start not in complete:
                                break
                            prefix = end
                        progress_state = (len(complete), len(active))
                        if progress_state != last_progress_state:
                            bounded_json(ctx, ctx.result_dir / 'pipeline_progress.json', {'stage': 'instances',
                                'done_nodes': sum(r['end'] - r['start'] for r in complete.values()),
                                'contiguous_nodes': prefix, 'total_nodes': len(points),
                                'counts': {t: sum(r['counts'][t] for r in complete.values()) for t in TOPOLOGIES},
                                'completed_shards': len(complete), 'running_workers': len(active), 'UTC': now()})
                            last_progress_state = progress_state
                        last_progress = time.monotonic()
                    if active:
                        time.sleep(1)
                if len(complete) != len(ranges):
                    raise ValueError('instance parallel completion omitted shards')
                for row in graph_binding['arrays'].values():
                    if _file_stamp(row['path']) != row['stamp']:
                        raise ValueError('graph inputs changed during instance attempt')
                if sha(ctx.result_dir / 'compact/graph/complete.json') != graph_binding['complete_sha256']:
                    raise ValueError('graph completion changed during instance attempt')
                if _source_bindings(ctx) != spec['source_sha256']:
                    raise ValueError('instance implementation changed during attempt')
                bounded_json(ctx, attempt / 'complete.json', {'schema': EXECUTION_SCHEMA, 'status': 'complete',
                    'UTC': now(), 'specification_sha256': spec_sha, 'workers': records,
                    'completed_shards': len(complete), 'scientific_metadata_unchanged': True})
                return [complete[start] for start, _ in ranges]
            except BaseException as error:
                try:
                    bounded_json(ctx, attempt / 'failure.json', {'schema': EXECUTION_SCHEMA, 'status': 'failed',
                        'UTC': now(), 'specification_sha256': spec_sha, 'error': repr(error),
                        'traceback': traceback.format_exc(), 'completed_workers': records})
                except BaseException as publication_error:
                    error.add_note('instance failure publication: ' + repr(publication_error))
                raise
            finally:
                cleanup = []
                for job in active:
                    try:
                        _close_job(ctx, job, abort=True)
                    except BaseException as error:
                        cleanup.append(repr(error))
                os.close(descriptor)
                if cleanup:
                    error = sys.exc_info()[1]
                    if error is not None:
                        error.add_note('instance worker cleanup: ' + repr(cleanup))
                    else:
                        raise RuntimeError('instance worker cleanup: ' + repr(cleanup))


def enumerate_minimal_parallel(ctx, points, oracle, graph_receipt, shard_nodes=SHARD_SIZE):
    receipts = compute_pending_instance_shards(ctx, points, graph_receipt, shard_nodes=shard_nodes)
    counts = np.zeros((len(oracle.frame), 3), np.int64)
    totals = empty_totals()
    manifests = []
    out = ctx.result_dir / 'compact'
    edges = np.load(out / 'graph/edges.npy', mmap_mode='r', allow_pickle=False)
    ip = np.load(out / 'graph/csr_indptr.npy', mmap_mode='r', allow_pickle=False)
    for receipt in receipts:
        start, end = receipt['start'], receipt['end']
        current = _entry(ctx, graph_receipt['graph_version'], start, end)
        if current != receipt:
            raise ValueError('instance receipt changed before ordered reduction')
        lo, hi = np.searchsorted(edges[:, 0], [start, end])
        if receipt['dyad_edge_start'] != int(lo) or receipt['dyad_edge_stop'] != int(hi):
            raise ValueError('instance shard dyad ownership changed')
        local_counts = np.load(out / 'instances' / (receipt['name'] + '.patch_Q.npy'), allow_pickle=False)
        if local_counts.shape != counts.shape or local_counts.dtype != counts.dtype or np.any(local_counts < 0):
            raise ValueError('instance patch counts shape/type differs')
        counts += local_counts
        for topology in TOPOLOGIES:
            for key in totals[topology]:
                totals[topology][key] += receipt['totals'][topology][key]
        manifests.append({key: receipt[key] for key in ('name', 'start', 'end', 'dyad_edge_start', 'dyad_edge_stop', 'counts')})
    if totals['dyad']['total'] != len(edges):
        raise ValueError('dyad count differs from accepted graph edges')
    degrees = np.diff(ip)
    if totals['open_path']['total'] + 3 * totals['triangle']['total'] != int(sum(int(d) * (int(d) - 1) // 2 for d in degrees)):
        raise ValueError('full induced triple identity failed')
    for i, topology in enumerate(TOPOLOGIES):
        t = totals[topology]
        if t['total'] != sum(t[k] for k in STATUSES) or int(counts[:, i].sum()) != t['assigned']:
            raise ValueError('full opportunity host/Q conservation failed')
    return manifests, counts, totals
