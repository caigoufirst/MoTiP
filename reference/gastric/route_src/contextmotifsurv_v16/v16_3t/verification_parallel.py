"""Parallel execution of the frozen independent whole-WSI audit.

The original verification module remains the source of independent scientific
kernels. This adapter partitions its tile, edge and instance loops only. The
coordinator retains global dedup decisions, triangulation incidence, ordered
integer reduction and the five original scientific evidence publications.
Workers read the original PackedD and compact files; they never call a producer
geometry, graph, host or reconstruction function.
"""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from fractions import Fraction
from pathlib import Path
import fcntl
import hashlib
import json
import math
import mmap
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psutil

from . import verification as v
from . import independent_dedup_fast

SCHEMA = "v16_3t_independent_verification_parallel.1"
SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
RAW_COLUMNS = ["raw_id", "tile_id", "x_um", "y_um", "raw_type", "type_prob", "in_D",
               "contour_area_um2", "contour_wkb"]
_STATE = {}
DEDUP_GEOMETRY_PAIRS = 4096
DEDUP_GEOMETRY_INPUT_BYTES = 16_000_000
PHASE_KINDS = {"raw": ("direct_D_inputs", "coverage", "raw"),
               "dedup_geometry": ("dedup_geometry",), "qualified": ("qualified",),
               "graph_instances": ("edge", "instance")}


def _independent_candidate_pairs(raw, polygons):
    """The frozen independent 3 um / 16 um bins, including nonmatching pairs.

    Candidate discovery and the final conflict/representative decisions remain
    in the coordinator. No producer spatial index or producer geometry is used.
    """
    bounds = np.asarray([polygon.bounds for polygon in polygons], float)
    coords = raw[["x_um", "y_um"]].to_numpy(float)
    tiles = raw.tile_id.to_numpy()
    pairs, center_bins = set(), defaultdict(list)
    for b, (x, y) in enumerate(coords):
        xx, yy = math.floor(x / 3), math.floor(y / 3)
        for ix in range(xx - 1, xx + 2):
            for iy in range(yy - 1, yy + 2):
                for a in center_bins[(ix, iy)]:
                    if tiles[a] != tiles[b] and float(np.linalg.norm(coords[b] - coords[a])) <= 3:
                        pairs.add((a, b))
        center_bins[(xx, yy)].append(b)
    del center_bins
    box_bins = defaultdict(list)
    for b, (x0, y0, x1, y1) in enumerate(bounds):
        keys = [(ix, iy) for ix in range(math.floor(x0 / 16), math.floor(x1 / 16) + 1)
                for iy in range(math.floor(y0 / 16), math.floor(y1 / 16) + 1)]
        possible = set()
        for key in keys:
            possible.update(box_bins[key])
        for a in possible:
            if (tiles[a] != tiles[b] and bounds[a, 0] <= x1 and x0 <= bounds[a, 2]
                    and bounds[a, 1] <= y1 and y0 <= bounds[a, 3]):
                pairs.add((a, b))
        for key in keys:
            box_bins[key].append(b)
    return sorted(pairs), coords


def _dedup_geometry_payloads(pairs, coords, wkbs, *, maximum_pairs=DEDUP_GEOMETRY_PAIRS,
                             maximum_input_bytes=DEDUP_GEOMETRY_INPUT_BYTES):
    """Send only each bounded chunk's unique members, never the WSI table."""
    if maximum_pairs < 1 or maximum_input_bytes < 1:
        raise ValueError("independent dedup geometry chunk limits must be positive")
    start = 0
    while start < len(pairs):
        members, stop, estimated = set(), start, 4096
        while stop < len(pairs) and stop - start < maximum_pairs:
            new_members = set(pairs[stop]) - members
            # Coordinates, original row IDs, WKB pickle/list overhead and pair
            # tuples are covered conservatively in addition to original WKB.
            increment = 128 + sum(len(wkbs[index]) + 160 for index in new_members)
            if estimated + increment > maximum_input_bytes:
                if stop == start:
                    raise MemoryError("one independent candidate exceeds bounded geometry input")
                break
            members.update(new_members)
            estimated += increment
            stop += 1
        indices = np.asarray(sorted(members), np.int64)
        yield {"kind": "dedup_geometry", "start": start,
            "pairs": np.asarray(pairs[start:stop], np.int64), "member_indices": indices,
            "coords": np.ascontiguousarray(coords[indices]),
            "wkbs": [bytes(wkbs[index]) for index in indices]}
        start = stop


def verify_dedup_geometry(payload):
    """Unchanged binary64 distance, GEOS intersection and IoU expressions."""
    from shapely import wkb
    pairs, members, coords = (payload[key] for key in ("pairs", "member_indices", "coords"))
    assert pairs.dtype == np.int64 and pairs.ndim == 2 and pairs.shape[1] == 2
    assert members.dtype == np.int64 and members.ndim == 1
    assert coords.dtype == np.float64 and coords.shape == (len(members), 2)
    assert len(payload["wkbs"]) == len(members) and np.all(members[1:] > members[:-1])
    local = np.searchsorted(members, pairs)
    assert np.all(local < len(members)) and np.array_equal(members[local], pairs)
    polygons = [wkb.loads(value) for value in payload["wkbs"]]
    rows = []
    for (a, b), (ia, ib) in zip(pairs, local):
        distance = float(np.linalg.norm(coords[ia] - coords[ib]))
        area = float(polygons[ia].intersection(polygons[ib]).area)
        denominator = polygons[ia].area + polygons[ib].area - area
        iou = area / denominator if denominator > 0 else 0.
        rows.append((int(a), int(b), distance, iou, distance <= 3, iou >= .2))
    return {"start": payload["start"], "rows": rows}


def independent_dedup_candidates_parallel(context, raw, maximum_workers):
    from shapely import wkb
    wkbs = raw.contour_wkb.tolist()
    polygons = [wkb.loads(bytes(value)) for value in wkbs]
    pairs, coords = _independent_candidate_pairs(raw, polygons)
    rows = []
    with closing(_map(context, "dedup_geometry", _dedup_geometry_payloads(pairs, coords, wkbs),
                      maximum_workers)) as output:
        for value in output:
            assert value["start"] == len(rows)
            actual = value["rows"]
            assert actual and [(row[0], row[1]) for row in actual] == pairs[len(rows):len(rows) + len(actual)]
            rows.extend(actual)
    assert len(rows) == len(pairs)
    return rows, polygons


def _array_sha(array):
    return hashlib.sha256(memoryview(array.reshape(-1)).cast("B")).hexdigest()


def _seal_array(array):
    array = np.ascontiguousarray(array)
    if array.dtype not in (np.dtype("float64"), np.dtype("int64")) or array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("verification shared arrays must be original binary64 points or int64 pairs")
    descriptor = os.memfd_create("v16_3t_independent_audit", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(descriptor, array.nbytes)
        if array.nbytes:
            with mmap.mmap(descriptor, array.nbytes, access=mmap.ACCESS_WRITE) as writable:
                writable.write(memoryview(array).cast("B"))
        fcntl.fcntl(descriptor, fcntl.F_ADD_SEALS, SEALS)
        return descriptor, {"fd": descriptor, "shape": list(array.shape), "dtype": array.dtype.str,
                            "sha256": _array_sha(array)}
    except BaseException:
        os.close(descriptor)
        raise


def _open_array(spec):
    descriptor, shape, dtype = spec["fd"], spec["shape"], np.dtype(spec["dtype"])
    if (type(descriptor) is not int or len(shape) != 2 or shape[1] != 2
            or any(type(value) is not int or value < 0 for value in shape)
            or dtype not in (np.dtype("float64"), np.dtype("int64"))
            or fcntl.fcntl(descriptor, fcntl.F_GET_SEALS) & SEALS != SEALS
            or os.fstat(descriptor).st_size != shape[0] * shape[1] * dtype.itemsize):
        raise ValueError("invalid immutable verification input mapping")
    mapping = None
    if shape[0]:
        mapping = mmap.mmap(descriptor, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
        array = np.ndarray(shape, dtype=dtype, buffer=mapping)
    else:
        array = np.empty(shape, dtype=dtype)
        array.flags.writeable = False
    if array.flags.writeable or _array_sha(array) != spec["sha256"]:
        del array
        if mapping is not None:
            mapping.close()
        raise ValueError("independent verification input bytes changed")
    return mapping, array


@contextmanager
def _shared_arrays(points, candidates):
    descriptors, arrays = [], {}
    try:
        for name, array in (("points", points), ("candidates", candidates)):
            descriptor, specification = _seal_array(array)
            descriptors.append(descriptor)
            arrays[name] = specification
        yield {"arrays": arrays}, tuple(descriptors)
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def initialize_worker(ctx, payload):
    """Called once in each fresh parameter-free CPU pool child."""
    global _STATE
    for path, stamp in (payload or {}).get("input_stamps", {}).items():
        if _file_stamp(path) != stamp:
            raise ValueError("independent verification source changed before worker initialization")
    phase = (payload or {}).get("phase")
    if phase is not None and phase not in PHASE_KINDS:
        raise ValueError("unknown independent verification phase")
    _STATE = {"context": ctx, "phase": phase, "mappings": []}
    # These two phases consume independent geometry/IDs supplied by the
    # coordinator and never query D. Raw and graph/instance audits still build
    # and use their own direct PackedD oracle, including the full input gate.
    if phase not in ("dedup_geometry", "qualified"):
        _STATE["oracle"] = v.IndependentPatchD(ctx.task)
    for name, spec in (payload or {}).get("arrays", {}).items():
        mapping, array = _open_array(spec)
        _STATE["mappings"].append(mapping)
        _STATE[name] = array
    if "points" in _STATE:
        graph = ctx.result_dir / "compact/graph"
        for name, filename in (("edges", "edges.npy"), ("ip", "csr_indptr.npy"), ("ix", "csr_indices.npy")):
            _STATE[name] = np.load(graph / filename, mmap_mode="r", allow_pickle=False)


def verify_raw_tile(context, tile, oracle):
    """One unchanged iteration of verification.verify_wsi's raw tile loop."""
    from shapely.geometry import Polygon
    out, tid = context.result_dir / "compact", tile["tile_id"]
    receipt = v.load(out / "raw" / (tid + ".complete.json"))
    assert receipt["status"] == "complete" and receipt["tile"] == tile
    assert receipt["independent_raw_verification"]["passed"] is True
    assert receipt["independent_raw_verification"]["all_masks_RGB_crops_IDs_affines_ROIs_and_raw_qualification_verified"] is True
    for file, digest in receipt["files"].items():
        assert v.sha(out / "raw" / file) == digest
    frame = pd.read_parquet(out / "raw" / (tid + ".parquet"))
    v.equal_array(frame.raw_index, np.arange(len(frame)), "immutable tile-local raw index")
    mask = np.load(out / "raw" / (tid + ".masks.npy"), allow_pickle=False)
    assert v.independent_numeric_digest(mask) == receipt["packed_mask_digest"]["sha256"]
    token_path = Path(receipt["scratch_tokens"]["path"])
    assert token_path.resolve().is_relative_to(context.scratch_dir.resolve())
    assert token_path.is_file(), "raw token must remain until this independent audit completes"
    tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
    assert v.sha(token_path) == receipt["scratch_tokens"]["file_sha256"]
    assert v.independent_token_digest(frame, tokens) == receipt["raw_token_digest"]["sha256"]
    origin = np.array([tile["read_x0_level0"] * tile["mpp_x"], tile["read_y0_level0"] * tile["mpp_y"]], np.float64)
    scale = np.array([tile["mpp_x"] * tile["actual_read_width"] / tile["resize_width"],
                      tile["mpp_y"] * tile["actual_read_height"] / tile["resize_height"]], np.float64)
    offset = np.array([tile["content_offset_x"], tile["content_offset_y"]], np.float64)
    wkbs, bits_checked = [], 0
    for row in frame.itertuples(index=False):
        assert row.raw_id == f'{context.wsi_id}:{tid}:n{row.local_instance_id:06d}'
        contour = origin + (np.asarray(json.loads(row.contour_local_json), np.float64) - offset + .5) * scale
        polygon = Polygon(contour)
        if row.contour_repaired:
            polygon = polygon.buffer(0)
            assert polygon.wkb == bytes(row.repaired_contour_wkb)
        else:
            assert row.repaired_contour_wkb is None
        assert polygon.area == row.contour_area_um2
        wkbs.append(polygon.wkb)
        binary = np.unpackbits(mask[row.mask_offset:row.mask_offset + row.mask_bytes], bitorder="little")
        count = row.mask_height * row.mask_width
        assert len(binary) >= count and not binary[count:].any()
        assert int(binary[:count].sum()) == row.raw_mask_pixels
        bits_checked += count
    if len(frame):
        v.equal_array(origin + (np.asarray(frame.centroid_local.tolist()) - offset + .5) * scale,
                      frame[["x_um", "y_um"]], "persisted physical centroids")
        _, status = oracle.query(frame[["x_um", "y_um"]].to_numpy(np.float64))
        v.equal_array(frame.in_D, status == 0, "persisted D raw eligibility")
        frame["contour_wkb"] = wkbs
        returned = frame[RAW_COLUMNS]
    else:
        returned = None
    return {"tile_id": tid, "raw_count": len(frame), "bits_checked": bits_checked, "frame": returned}


def verify_qualified_tile(context, payload):
    out, tid = context.result_dir / "compact", payload["tile_id"]
    receipt = v.load(out / "raw" / (tid + ".complete.json"))
    frame = pd.read_parquet(out / "raw" / (tid + ".parquet"))
    tokens = np.load(receipt["scratch_tokens"]["path"], mmap_mode="r", allow_pickle=False)
    digest = v.independent_token_digest(frame, tokens, payload["ordered_ids"])
    assert payload["expected_sha256"] == digest
    return {"tile_id": tid, "digest": digest}


def verify_graph_shard(out, payload, points, candidates, oracle, kernel):
    from ..v16_3p.verification import segment_slow_oracle
    record, checked = payload["record"], payload["start"]
    directory = out / "graph/edge_shards" / record["name"]
    receipt = v.load(directory / "complete.json")
    assert v.sha(directory / "complete.json") == record["complete_sha256"]
    for file, digest in receipt["files"].items():
        assert v.sha(directory / file) == digest
    frame = pd.read_parquet(directory / "edges.parquet")
    pair = frame[["a", "b"]].to_numpy(np.int64)
    v.equal_array(frame.candidate_id, np.arange(checked, checked + len(frame)), "new graph candidate order")
    v.equal_array(pair, candidates[checked:checked + len(frame)], "complete independent Delaunay candidates")
    delta = points[pair[:, 0]] - points[pair[:, 1]]
    distance = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
    v.equal_array(frame.distance_sq_um2, distance, "new edge exact distances")
    answer = kernel(points, pair, oracle.bits, oracle.w, oracle.h, oracle.ox, oracle.oy)
    for k in np.flatnonzero(answer[:, 3]):
        a, b = pair[k]
        ok, intervals = segment_slow_oracle(points[a], points[b], lambda x, y: bool(oracle.grid_D(x, y)))
        answer[k, :3] = [ok, len(intervals), sum(not row[4] for row in intervals)]
    v.equal_array(frame.path_pass, answer[:, 0].astype(bool), "new graph all D paths")
    v.equal_array(frame.interval_count, answer[:, 1], "new graph all positive path intervals")
    v.equal_array(frame.bg_interval_count, answer[:, 2], "new graph all D exclusion evidence")
    v.equal_array(frame.accepted, (distance <= 2500) & answer[:, 0].astype(bool), "new graph all edge acceptance")
    assert not frame.unknown_interval_count.any()
    accepted = pair[frame.accepted.to_numpy()]
    witnesses = 0
    for file in sorted(directory.glob("witness*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=65536, use_threads=False):
            witness = batch.to_pandas()
            assert not oracle.grid_D(witness.x_px.to_numpy(), witness.y_px.to_numpy()).any()
            assert witness.reason.isin(["invalid_support", "endpoint_invalid_support"]).all()
            witnesses += len(witness)
    return {"start": checked, "checked": len(frame), "accepted": accepted, "witnesses": witnesses}


def verify_instance_shard(out, shard, points, edges, ip, ix, oracle):
    name, start, end = shard["name"], shard["start"], shard["end"]
    expected = v._induced_sets(ip, ix, start, end)
    counts = np.zeros((len(oracle.frame), 3), np.int64)
    totals = {topology: Counter() for topology in v.TOPOS}
    for j, topology in enumerate(v.TOPOS):
        if topology == "dyad":
            lo, hi = np.searchsorted(edges[:, 0], [start, end])
            assert (lo, hi) == (shard["dyad_edge_start"], shard["dyad_edge_stop"])
            members = np.column_stack([edges[lo:hi], np.full(hi - lo, -1, np.int64)])
            center = members[:, 0]
        else:
            frame = pd.read_parquet(out / "instances" / topology / (name + ".parquet"))
            members = frame[["a", "b", "c"]].to_numpy(np.int64)
            if topology == "open_path":
                assert frame.center_role.isin([0, 1, 2]).all()
                center = members[np.arange(len(frame)), frame.center_role.to_numpy()]
            else:
                center = members[:, 0]
        observed = set(map(tuple, np.column_stack([members, center]).tolist()))
        assert len(observed) == len(members) and observed == expected[topology], (name, topology)
        anchor = points[members[:, 0]] + points[members[:, 1]]
        if topology != "dyad":
            anchor += points[members[:, 2]]
        anchor /= 2 if topology == "dyad" else 3
        host, status = oracle.query(anchor)
        for code, state in enumerate(v.STATUS):
            totals[topology][state] += int(np.count_nonzero(status == code))
        totals[topology]["total"] += len(members)
        np.add.at(counts[:, j], host[status == 0], 1)
    v.equal_array(np.load(out / "instances" / (name + ".patch_Q.npy")), counts, "independent shard patch Q")
    return {"name": name, "counts": counts, "totals": {t: dict(totals[t]) for t in v.TOPOS}}


def run_worker(payload):
    ctx = _STATE["context"]
    kind = payload["kind"]
    phase = _STATE.get("phase")
    if phase is not None and kind not in PHASE_KINDS[phase]:
        raise ValueError("independent verification task differs from its phase")
    if kind == "direct_D_inputs":
        return _STATE["oracle"].verify_inputs()
    if kind == "coverage":
        return v.verify_tile_coverage(ctx)
    if kind == "raw":
        return verify_raw_tile(ctx, payload["tile"], _STATE["oracle"])
    if kind == "qualified":
        return verify_qualified_tile(ctx, payload)
    if kind == "dedup_geometry":
        return verify_dedup_geometry(payload)
    if kind == "edge":
        if "kernel" not in _STATE:
            from ..v16_3p.verification import _all_paths_kernel
            _STATE["kernel"] = _all_paths_kernel()
        return verify_graph_shard(ctx.result_dir / "compact", payload, _STATE["points"],
                                  _STATE["candidates"], _STATE["oracle"], _STATE["kernel"])
    if kind == "instance":
        return verify_instance_shard(ctx.result_dir / "compact", payload["shard"], _STATE["points"],
                                     _STATE["edges"], _STATE["ip"], _STATE["ix"], _STATE["oracle"])
    raise ValueError("unknown independent verification partition")


def _bindings(context):
    from ..v16_3p import verification as old
    acquisition = Path(context.task["acquisition_dir"])
    return [Path(__file__), Path(v.__file__), Path(old.__file__), Path(independent_dedup_fast.__file__),
            acquisition / "support_raster.json",
            context.manifest_dir / "tiles.parquet", context.manifest_dir / "tile_grid_all.parquet",
            context.manifest_dir / "wsi_header.json", context.manifest_dir / "inference_config.json",
            context.result_dir / "compact/metadata.json", context.result_dir / "compact/raw/tile_index.parquet"]


def _file_stamp(path):
    observed = Path(path).stat()
    return [observed.st_dev, observed.st_ino, observed.st_size, observed.st_mtime_ns]


def _map(context, phase, payloads, maximum_workers, *, shared=None, pass_fds=(), extra_bindings=()):
    from .cpu_pool import parallel_map
    paths = [Path(context.task["acquisition_dir"]) / "effective_core_support_global_0p5um.packbits.npy",
             Path(context.task["assignment_dir"]) / "patch_assignments.parquet",
             Path(context.task["acquisition_manifest_path"]), *extra_bindings]
    stamps = {str(path): _file_stamp(path) for path in paths}
    with closing(parallel_map(context, "independent_verify_" + phase,
            "contextmotifsurv_v16.v16_3t.verification_parallel:run_worker", payloads,
            initializer="contextmotifsurv_v16.v16_3t.verification_parallel:initialize_worker",
            init_payload={**(shared or {}), "input_stamps": stamps, "phase": phase}, maximum_workers=maximum_workers,
            bind_paths=_bindings(context), pass_fds=pass_fds,
            maximum_result_bytes=64_000_000)) as output:
        yield from output
    if {path: _file_stamp(path) for path in stamps} != stamps:
        raise ValueError("independent verification source changed during worker execution")


def _graph_inputs(out, points):
    from ..v16_3p.verification import independent_local_delaunay
    graph_dir = out / "graph"
    graph = v.load(graph_dir / "complete.json")
    edges = np.load(graph_dir / "edges.npy", mmap_mode="r", allow_pickle=False)
    ip = np.load(graph_dir / "csr_indptr.npy", mmap_mode="r", allow_pickle=False)
    ix = np.load(graph_dir / "csr_indices.npy", mmap_mode="r", allow_pickle=False)
    n = len(points)
    assert ip.shape == (n + 1,) and ip.dtype.itemsize == 8 and ip[0] == 0 and ip[-1] == len(ix)
    direct = np.concatenate([edges, edges[:, ::-1]])
    if len(direct):
        direct = direct[np.lexsort((direct[:, 1], direct[:, 0]))]
    v.equal_array(ix, direct[:, 1], "all new CSR neighbors")
    v.equal_array(np.diff(ip), np.bincount(direct[:, 0].astype(np.int64), minlength=n), "new CSR degrees")
    if (graph_dir / "triangulation_simplices.npy").exists():
        simplices = np.load(graph_dir / "triangulation_simplices.npy", mmap_mode="r")
        candidates = np.unique(np.sort(np.concatenate([simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [1, 2]]]), axis=1), axis=0)
        circle = independent_local_delaunay(points, simplices, np.load(graph_dir / "triangulation_neighbors.npy"))
        v.equal_array(np.unique(simplices), np.arange(n), "all graph nodes in global triangulation")
    elif n <= 1:
        candidates = np.empty((0, 2), np.int64)
        circle = {"degenerate": "zero_or_one_node"}
    else:
        a, b = points[0], points[1]
        for c in points[2:]:
            abx = Fraction(float(b[0])) - Fraction(float(a[0]))
            aby = Fraction(float(b[1])) - Fraction(float(a[1]))
            acx = Fraction(float(c[0])) - Fraction(float(a[0]))
            acy = Fraction(float(c[1])) - Fraction(float(a[1]))
            assert abx * acy == aby * acx
        axis = int(np.ptp(points[:, 1]) > np.ptp(points[:, 0]))
        order = np.lexsort((np.arange(n), points[:, 1 - axis], points[:, axis]))
        candidates = np.sort(np.column_stack([order[:-1], order[1:]]), axis=1)
        candidates = candidates[np.lexsort((candidates[:, 1], candidates[:, 0]))]
        circle = {"degenerate": "exact_collinear_adjacency"}
    return graph, edges, ip, ix, np.asarray(candidates, np.int64), circle


def _graph_instance_worker_capacity(points, candidates, edges, ip, shards, patches, maximum_workers):
    """Reduce concurrency for the original in-memory independent set audit.

    Each center contributes at most d dyads and d*(d-1)/2 triples. The frozen
    verifier keeps both expected/observed Python sets plus temporary tuple/list
    and Arrow/NumPy representations. Its per-center neighbor lookup additionally
    holds at most max_degree**2 adjacency integers. This is a conservative
    forecast, not a hard memory bound or a change to a scientific shard.
    """
    largest_rows = 0
    maximum_degree = int(np.diff(ip).max(initial=0))
    for shard in shards:
        degrees = np.diff(ip[shard["start"]:shard["end"] + 1])
        rows = sum(int(d) + int(d) * (int(d) - 1) // 2 for d in degrees)
        largest_rows = max(largest_rows, rows)
    if not len(points):
        return maximum_workers, {"empty_graph": True, "forecast_workers": 0}
    neighbor_integer_bound = maximum_degree * maximum_degree
    private = (512_000_000 + 64_000_000 + patches * 1024
               + largest_rows * 1536 + neighbor_integer_bound * 256)
    # Sealed arrays are allocated once after this admission, and accepted edge
    # pieces plus the original final concatenate remain in the coordinator.
    shared_and_parent = points.nbytes + candidates.nbytes + len(edges) * 2 * 8 * 2
    available = max(0, int(psutil.virtual_memory().available) - shared_and_parent)
    allowance = available // 2
    capacity = min(maximum_workers, allowance // max(1, private))
    if capacity < 1:
        raise MemoryError("insufficient memory forecast for one unchanged independent instance shard")
    return int(capacity), {"largest_shard_dyad_and_wedge_bound": largest_rows,
        "maximum_degree": maximum_degree, "neighbor_adjacency_integer_bound": neighbor_integer_bound,
        "estimated_private_bytes_per_worker": private, "shared_and_parent_future_bytes": shared_and_parent,
        "available_memory_after_shared_bytes": available, "worker_memory_allowance_bytes": allowance,
        "forecast_workers": int(capacity), "forecast_is_guaranteed_upper_bound": False}


def representatives_from_verified_membership(raw, membership, polygons):
    """Keep the independent decision replay, reuse only its verified components."""
    ids = raw.raw_id.astype(str).tolist()
    probabilities = raw.type_prob.to_numpy(copy=False)
    mapping = {}
    for members in membership.values():
        representative = min(members, key=lambda i: (
            -float(probabilities[i]), -float(polygons[i].area), ids[i]))
        for index in members:
            mapping[ids[index]] = ids[representative]
    return mapping


def verify_wsi(context, emit=lambda *args: None, *, maximum_workers=46):
    """Original audit fields and ordered emit calls, with disjoint worker loops."""
    from .execution_policy import MAX_COMPUTE_WORKERS, apply_memory_policy
    if type(maximum_workers) is not int or not 1 <= maximum_workers <= MAX_COMPUTE_WORKERS:
        raise ValueError("shared route CPU limit permits at most 46 additional audit workers")
    apply_memory_policy()
    out = context.result_dir / "compact"
    meta = v.load(out / "metadata.json")
    oracle = v.IndependentPatchD(context.task)
    # Preserve the original configuration read even though the audit uses the
    # per-tile immutable receipts for every geometric and numeric assertion.
    v.load(context.manifest_dir / "inference_config.json")
    tiles = pd.read_parquet(context.manifest_dir / "tiles.parquet")
    index = pd.read_parquet(out / "raw/tile_index.parquet")
    v.equal_array(index.tile_id, tiles.tile_id, "every positive D tile present")
    records = tiles.to_dict("records")
    jobs = [{"kind": "direct_D_inputs"}, {"kind": "coverage"}] + [
        {"kind": "raw", "tile": tile} for tile in records]
    frames, position, bits_checked = [], 0, 0
    received = 0
    with closing(_map(context, "raw", jobs, maximum_workers)) as output:
        for i, value in enumerate(output):
            received += 1
            if i < 2:
                emit(("direct_D_inputs", "coverage")[i], value)
                continue
            assert value["tile_id"] == records[i - 2]["tile_id"]
            position += value["raw_count"]
            bits_checked += value["bits_checked"]
            if value["frame"] is not None:
                frames.append(value["frame"])
    assert received == len(jobs)
    assert position == meta["raw_count"]
    all_raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=RAW_COLUMNS)
    del frames
    assert all_raw.raw_id.tolist() == sorted(set(all_raw.raw_id))
    d = all_raw[all_raw.in_D.astype(bool)].reset_index(drop=True)
    rows, polygons = independent_dedup_candidates_parallel(context, d, maximum_workers)
    expected = pd.DataFrame(rows, columns=["a", "b", "distance_um", "contour_iou", "centroid_match", "iou_match"])
    actual = pd.read_parquet(out / "dedup/candidate_edges.parquet")
    assert len(actual) == len(expected)
    for column in expected:
        v.equal_array(actual[column], expected[column], "all independent dedup candidates " + column)
    membership = v.verify_dedup_decisions(d, actual, rows)
    mapping = representatives_from_verified_membership(d, membership, polygons)
    del membership
    ids = all_raw.raw_id.astype(str).to_numpy()
    ordinal = {value: i for i, value in enumerate(ids)}
    expected_map = np.array([ordinal[mapping[value]] if value in mapping else -1 for value in ids], np.int64)
    v.equal_array(np.load(out / "dedup/raw_to_representative.npy"), expected_map, "all independent representatives")
    reps = (expected_map >= 0) & (expected_map == np.arange(len(ids)))
    nodes = np.flatnonzero(reps & all_raw.raw_type.isin([1, 2, 3, 5]).to_numpy())
    v.equal_array(np.load(out / "dedup/node_raw_index.npy"), nodes, "all independently qualified nodes")
    ids, points = ids[nodes], all_raw[["x_um", "y_um"]].to_numpy(np.float64)[nodes]
    assert len(np.unique(points, axis=0)) == len(points), "duplicate qualified physical coordinates"
    qualified = set(ids)
    qualified_manifest = v.load(out / "dedup/qualified_token_digests.json")
    qualified_by_tile = {row["tile_id"]: row["digest"] for row in qualified_manifest["tiles"]}
    assert qualified_manifest["rows"] == len(nodes)
    ordered_ids = {tid: [value for value in frame.raw_id if value in qualified]
                   for tid, frame in all_raw.groupby("tile_id", sort=False)}
    jobs = [{"kind": "qualified", "tile_id": tile.tile_id,
             "ordered_ids": ordered_ids.get(tile.tile_id, []),
             "expected_sha256": qualified_by_tile[tile.tile_id]["sha256"]}
            for tile in index.itertuples(index=False)]
    received = 0
    with closing(_map(context, "qualified", jobs, maximum_workers)) as output:
        for i, value in enumerate(output):
            job = jobs[i]
            received += 1
            assert value["tile_id"] == job["tile_id"] and value["digest"] == job["expected_sha256"]
    assert received == len(jobs)
    first = v.load(context.result_dir / "first_tile_replay.json")
    assert first["status"] == "complete" and first["passed"] is True and first["tile_id"] == tiles.iloc[0].tile_id
    for field in ("RGB", "tokens"):
        assert first[field]["equal"] is True and first[field]["mismatching_bytes"] == 0
    if len(pd.read_parquet(out / "raw" / (tiles.iloc[0].tile_id + ".parquet"))) == 0:
        assert first["token_map"]["equal"] is True
    emit("raw_dedup", v.result(tiles=len(tiles), all_raw=len(all_raw), mask_bits_checked=bits_checked,
        D_raw=len(d), independent_dedup_candidates=len(rows), qualified_nodes=len(nodes),
        all_persisted_masks_digests_geometry_IDs_and_representative_tokens_verified=True,
        first_positive_D_tile_same_device_replayed=True))
    # None of the workers receives all_raw or the stateful dedup components.
    del d, all_raw, rows, polygons, expected, actual, mapping, ordinal, qualified, ordered_ids
    graph, edges, ip, ix, candidates, circle = _graph_inputs(out, points)
    jobs, planned = [], 0
    for record in graph["edge_shards"]:
        count = pq.ParquetFile(out / "graph/edge_shards" / record["name"] / "edges.parquet").metadata.num_rows
        jobs.append({"kind": "edge", "record": record, "start": planned, "expected_count": count})
        planned += count
    graph_jobs = len(jobs)
    jobs += [{"kind": "instance", "shard": shard} for shard in meta["instance_shards"]]
    checked = witnesses = 0
    accepted = []
    counts = np.zeros((len(oracle.frame), 3), np.int64)
    totals = {topology: Counter() for topology in v.TOPOS}

    def emit_graph():
        assert checked == len(candidates)
        v.equal_array(np.concatenate(accepted) if accepted else np.empty((0, 2), np.int64), edges,
                      "new complete accepted graph")
        emit("graph", v.result(nodes=len(points), edges=len(edges), candidates=checked, witnesses=witnesses,
            independent_local_Delaunay=circle, full_D_path_and_CSR_verified=True))

    if not graph_jobs:
        emit_graph()
    graph_files = [out / "graph" / name for name in ("complete.json", "edges.npy", "csr_indptr.npy", "csr_indices.npy")]
    worker_limit, memory_forecast = _graph_instance_worker_capacity(
        points, candidates, edges, ip, meta["instance_shards"], len(oracle.frame), maximum_workers)
    received = 0
    with _shared_arrays(points, candidates) as (shared, descriptors), closing(_map(
            context, "graph_instances", jobs, worker_limit, shared={**shared, "memory_forecast": memory_forecast},
            pass_fds=descriptors, extra_bindings=graph_files)) as output:
        for i, value in enumerate(output):
            received += 1
            if i < graph_jobs:
                assert value["start"] == checked and value["checked"] == jobs[i]["expected_count"]
                checked += value["checked"]
                witnesses += value["witnesses"]
                accepted.append(value["accepted"])
                if i + 1 == graph_jobs:
                    emit_graph()
            else:
                assert value["name"] == meta["instance_shards"][i - graph_jobs]["name"]
                counts += value["counts"]
                for topology in v.TOPOS:
                    totals[topology].update(value["totals"][topology])
    assert received == len(jobs)
    states = np.zeros((20, 3), np.int64)
    for i, state in enumerate(oracle.states):
        states[state] += counts[i]
    for level, expected, key in (("patch", counts, "patch_id"), ("state", states, "raw_tissue_state")):
        frame = pd.read_parquet(out / "Q" / ("partial_" + level + "_Q.parquet"))
        assert frame.Q.isna().all() and frame.O.isna().all() and frame.F.isna().all()
        assert len(frame) == len(expected) * 3
        for j, topology in enumerate(v.TOPOS):
            selected = frame[frame.cell_topology.eq(topology)].set_index(key)
            selected = selected.loc[oracle.patch_ids] if level == "patch" else selected.loc[np.arange(20)]
            v.equal_array(selected.partial_Q, expected[:, j], "all independent " + level + " Q")
    assert totals["dyad"]["total"] == len(edges)
    assert totals["open_path"]["total"] + 3 * totals["triangle"]["total"] == sum(int(d) * (int(d) - 1) // 2 for d in np.diff(ip))
    for j, topology in enumerate(v.TOPOS):
        assert totals[topology]["total"] == sum(totals[topology][state] for state in v.STATUS)
        assert counts[:, j].sum() == states[:, j].sum() == totals[topology]["assigned"]
        assert totals[topology]["total"] == meta["instance_counts"][topology]
    final = v.result(wsi_id=context.wsi_id, raw_count=position, node_count=len(points), edge_count=len(edges),
        instance_counts={topology: dict(totals[topology]) for topology in v.TOPOS}, patch_Q_rows=len(counts) * 3,
        state_Q_rows=60, all_induced_member_sets_centers_and_hosts_verified=True,
        all_integer_conservation=True, raw_tokens_still_present_and_verified=True,
        metadata_sha256=v.sha(out / "metadata.json"))
    emit("wsi_complete", final)
    return final
