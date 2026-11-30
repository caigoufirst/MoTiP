"""Per-WSI exact deduplication, physical graph and minimal instances for T.

All scientific predicates inherit P. Outputs are explicit context paths, every
file is bounded before writing, and independent validation remains a separate
stage. No original P/S asset is modified and no tissue geometry is constructed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .budget import NS, now
from .compact import (SCHEMA, PARENT, TOPOLOGIES, STATUSES, canonical_json,
                      checked_index, restore_raw_table, sha)
from .context import PatchStateOracle, DICTIONARY, ASSIGNMENT
from .replay import canonical_token_digest, numeric_digest
from .triangulation_gate import require_strict_triangulation, RECEIPT_NAME as STRICT_GATE_RECEIPT
from ..v16_3p.graph_opportunities import (
    _all_collinear_exact, _qhull_library_identity, cocircular_diagnostics,
    exact_D_path, adjacency_csr, iter_topology_indices,
    QHULL_OPTIONS, EDGE_SCHEMA, WITNESS_SCHEMA)


def bounded_json(ctx, path, value):
    data = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)).encode() + b"\n"
    with ctx.budget.artifact(path, len(data) + 4096) as stream:
        stream.write(data)


def bounded_npy(ctx, path, array, category="permanent"):
    value = np.asarray(array)
    with ctx.budget.artifact(path, value.nbytes + 65536, category) as stream:
        np.save(stream, value, allow_pickle=False)


def bounded_table(ctx, path, table):
    with ctx.budget.artifact(path, int(table.nbytes) * 2 + 1_048_576) as stream:
        pq.write_table(table, stream, compression="zstd", compression_level=3,
                       use_dictionary=True, row_group_size=65536)


def read_json(path):
    return json.loads(Path(path).read_text())


def stable(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def stage_receipt(ctx, directory, binding, filenames, **values):
    directory = Path(directory)
    receipt = {"schema": SCHEMA, "status": "complete", "UTC": now(), "binding": binding,
               "files": {str(name): sha(directory / name) for name in filenames}, **values}
    bounded_json(ctx, directory / "complete.json", receipt)
    return receipt


def require_stage(directory, binding):
    path = Path(directory) / "complete.json"
    if not path.exists():
        return None
    receipt = read_json(path)
    if receipt["status"] != "complete" or receipt["binding"] != binding:
        raise ValueError("completed stage has incompatible frozen inputs: " + str(path))
    for name, digest in receipt["files"].items():
        if sha(path.parent / name) != digest:
            raise ValueError("completed stage artifact corrupt: " + str(path.parent / name))
    return receipt


def raw_input(ctx):
    """Finalize global raw indexing; load only needed dedup attributes/geometry."""
    out = ctx.result_dir / "compact"
    tiles = pq.read_table(ctx.manifest_dir / "tiles.parquet").to_pylist()
    fields = ("raw_id", "tile_id", "x_um", "y_um", "raw_type", "type_prob", "in_D", "contour_area_um2")
    columns = {key: [] for key in fields}
    polygons, tile_index, position = [], [], 0
    for tile in tiles:
        tid = tile["tile_id"]
        path = out / "raw" / (tid + ".parquet")
        receipt_path = out / "raw" / (tid + ".complete.json")
        receipt = read_json(receipt_path)
        if receipt["status"] != "complete" or receipt["tile"]["tile_id"] != tid:
            raise ValueError("raw tile not complete")
        for name, digest in receipt["files"].items():
            if sha(receipt_path.parent / name) != digest:
                raise ValueError("raw inference tile checksum changed: " + str(path))
        table = pq.read_table(path)
        original = restore_raw_table(table, tile) if len(table) else table
        ids = table["raw_id"].to_pylist()
        if ids != sorted(set(ids)) or len(table) != receipt["raw_rows"]:
            raise ValueError("raw tile identity/order differs")
        if len(table):
            for key in fields:
                columns[key].extend(original[key].to_pylist())
            inside = original["in_D"].to_numpy()
            polygons.extend(original["contour_wkb"].filter(pa.array(inside)).to_pylist())
        # Raw table+receipt are a committed pair: never rewrite either to add
        # a global ordinal. tile_index supplies the immutable local->global map.
        indexes = np.arange(len(table), dtype=np.int64)
        if not np.array_equal(table["raw_index"].to_numpy(), indexes):
            raise ValueError("production raw index must remain immutable tile-local ordinal")
        tile_index.append({"tile_id": tid, "tile_ordinal": int(tile["tile_ordinal"]),
                           "raw_start": position, "raw_stop": position + len(table),
                           "raw_rows": len(table)})
        position += len(table)
    frame = pd.DataFrame(columns)
    if frame.raw_id.tolist() != sorted(set(frame.raw_id)):
        raise ValueError("canonical tile order is not global raw ID order")
    bounded_table(ctx, out / "raw/tile_index.parquet", pa.Table.from_pylist(tile_index))
    from shapely import from_wkb
    geometry = from_wkb(np.asarray(polygons, object))
    identity = {"raw_ids": stable(frame.raw_id.tolist()), "raw_count": len(frame),
                "tiles": [{"tile_id": t["tile_id"], "raw_rows": t["raw_rows"],
                           "raw_table_sha256": sha(out / "raw" / (t["tile_id"] + ".parquet")),
                           "mask_sha256": sha(out / "raw" / (t["tile_id"] + ".masks.npy"))}
                          for t in tile_index]}
    return frame, geometry, tile_index, identity


DEDUP_EDGE_SCHEMA = pa.schema([
    ("a", pa.int64()), ("b", pa.int64()), ("distance_um", pa.float64()),
    ("contour_iou", pa.float64()), ("centroid_match", pa.bool_()),
    ("iou_match", pa.bool_()), ("matching", pa.bool_()), ("decision", pa.string()),
    ("matching_order", pa.int64())])


def deduplicate(ctx, all_raw, polygons, identity, candidate_provider=None, pair_provider=None):
    """P complete KD/contour search, exact ordering and same-tile conflict rule."""
    out = ctx.result_dir / "compact/dedup"
    binding = {"raw_identity": stable(identity), "scientific_rule": "original_P_global_dedup_v1"}
    previous = require_stage(out, binding)
    if previous:
        return np.load(out / "node_raw_index.npy", allow_pickle=False), previous
    from scipy.spatial import cKDTree
    from shapely.strtree import STRtree
    in_D = all_raw.in_D.to_numpy(bool)
    D_indices = np.flatnonzero(in_D)
    raw = all_raw.loc[in_D].reset_index(drop=True)
    xy = raw[["x_um", "y_um"]].to_numpy(np.float64)
    n = len(raw)
    ids = raw.raw_id.to_numpy(str)
    tids = raw.tile_id.to_numpy(str)
    areas, probs = raw.contour_area_um2.to_numpy(), raw.type_prob.to_numpy()
    if pair_provider is not None:
        pairs = pair_provider(ctx, xy, polygons)
    else:
        tree = STRtree(polygons)
        pairs = set(map(tuple, cKDTree(xy).query_pairs(3., output_type="ndarray"))) if n else set()
        for i, polygon in enumerate(polygons):
            for j in tree.query(polygon):
                if j > i:
                    pairs.add((i, int(j)))
    candidates, matching = [], []
    if candidate_provider is not None:
        candidates = candidate_provider(ctx, pairs, tids, xy, areas, polygons)
        expected_pairs = [(i,j) for i,j in sorted(pairs) if tids[i] != tids[j]]
        if [(r['a'],r['b']) for r in candidates] != expected_pairs:
            raise ValueError('parallel dedup candidate coverage/order differs')
        matching = [row for row in candidates if row['matching']]
    else:
        for i, j in sorted(pairs):
            if tids[i] == tids[j]:
                continue
            distance = float(np.linalg.norm(xy[i] - xy[j]))
            inter = float(polygons[i].intersection(polygons[j]).area)
            union = areas[i] + areas[j] - inter
            iou = inter / union if union > 0 else 0.
            cm, im = distance <= 3., iou >= .2
            row = {"a": i, "b": j, "distance_um": distance, "contour_iou": iou,
                   "centroid_match": cm, "iou_match": im, "matching": cm or im,
                   "decision": "not_matching", "matching_order": -1}
            candidates.append(row)
            if cm or im:
                matching.append(row)
    matching.sort(key=lambda r: (not (r["centroid_match"] and r["iou_match"]),
                    not r["iou_match"], -r["contour_iou"], r["distance_um"], ids[r["a"]], ids[r["b"]]))
    parent = np.arange(n)
    sets = {i: {tids[i]} for i in range(n)}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)
    for ordinal, edge in enumerate(matching):
        a, b = find(edge["a"]), find(edge["b"])
        edge["matching_order"] = ordinal
        if a == b:
            edge["decision"] = "already_connected"
            continue
        if sets[a] & sets[b]:
            edge["decision"] = "reject_edge_same_tile_component_conflict"
            continue
        a, b = min(a, b), max(a, b)
        parent[b] = a
        sets[a] |= sets.pop(b)
        edge["decision"] = "merged"
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    mapping = np.full(len(all_raw), -1, np.int64)
    components = []
    for members in groups.values():
        if len(set(tids[members])) != len(members):
            raise ValueError("dedup component includes the same tile twice")
        rep = min(members, key=lambda i: (-probs[i], -areas[i], ids[i]))
        global_rep = int(D_indices[rep])
        mapping[D_indices[members]] = global_rep
        components.append({"representative_raw_index": global_rep,
                           "member_raw_indices": D_indices[members].tolist()})
    representative = mapping == np.arange(len(all_raw))
    node_index = checked_index(np.flatnonzero(representative & all_raw.raw_type.isin(PARENT).to_numpy()), count=len(all_raw))
    bounded_npy(ctx, out / "raw_to_representative.npy", checked_index(mapping, count=len(all_raw)))
    bounded_npy(ctx, out / "node_raw_index.npy", node_index)
    bounded_table(ctx, out / "candidate_edges.parquet", pa.Table.from_pylist(candidates, schema=DEDUP_EDGE_SCHEMA))
    component_schema = pa.schema([("representative_raw_index", pa.int64()),
                                  ("member_raw_indices", pa.list_(pa.int64()))])
    bounded_table(ctx, out / "components.parquet", pa.Table.from_pylist(components, schema=component_schema))
    receipt = stage_receipt(ctx, out, binding,
            ["raw_to_representative.npy", "node_raw_index.npy", "candidate_edges.parquet", "components.parquet"],
            raw_count=len(all_raw), D_raw_count=n, representative_count=int(representative.sum()),
            node_count=len(node_index), excluded_parent_representatives=int(representative.sum()) - len(node_index),
            candidates=len(candidates), matching_edges=len(matching),
            decisions=dict(Counter(e["decision"] for e in candidates)),
            candidate_complete_basis="all D raw KD pairs union contour bbox pairs; cross-tile only",
            component_conflict_policy="reject_edge", raw_index_dtype=str(mapping.dtype),
            node_index_dtype=str(node_index.dtype))
    return node_index, receipt


def representative_digests(ctx, tile_index, node_ids):
    """Bind retained original high-dimensional input before any later cleanup."""
    out = ctx.result_dir / "compact"
    records = []
    for tile in tile_index:
        tid = tile["tile_id"]
        receipt_path = out / "raw" / (tid + ".complete.json")
        receipt = read_json(receipt_path)
        frame = pq.read_table(out / "raw" / (tid + ".parquet")).to_pandas()
        if not len(frame):
            for key in ("token_row", "bbox_local", "token_grid_bbox"):
                frame[key] = []
        tokens_path = ctx.scratch_dir / "raw_tokens" / (tid + ".npy")
        if not tokens_path.exists():
            subset_path = out / "dedup/qualified_token_digests.json"
            if not subset_path.exists():
                raise ValueError("original token scratch absent before representative digest")
            previous = read_json(subset_path)
            found = [r for r in previous["tiles"] if r["tile_id"] == tid]
            ids = [raw_id for raw_id in frame.raw_id if raw_id in node_ids]
            if len(found) != 1 or found[0]["digest"]["raw_id_order_sha256"] != stable(ids):
                raise ValueError("retained qualified digest does not bind current node order")
            records.append(found[0])
            continue
        tokens = np.load(tokens_path, mmap_mode="r", allow_pickle=False)
        original = canonical_token_digest(frame, tokens)
        if original != receipt["raw_token_digest"]:
            raise ValueError("original token digest mismatch before qualified subset")
        subset = [raw_id for raw_id in frame.raw_id if raw_id in node_ids]
        current = canonical_token_digest(frame, tokens, ordered_ids=subset)
        if receipt.get("qualified_token_digest") not in (None, current):
            raise ValueError("qualified token subset digest changed")
        records.append({"tile_id": tid, "digest": current})
    bounded_json(ctx, out / "dedup/qualified_token_digests.json", {
        "status": "complete", "rows": sum(row["digest"]["rows"] for row in records),
        "representative_order": "canonical graph cell_id order, split by original tile",
        "raw_token_retention": "replay_source_digest_bounded_witnesses", "tiles": records})
    return records


def triangulate(ctx, points):
    """Same non-jittered global Delaunay and exact-degeneracy rules as P."""
    from scipy.spatial import Delaunay
    out = ctx.result_dir / "compact/graph"
    scratch = ctx.scratch_dir / "graph"
    point_digest = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    binding = {"points_sha256": point_digest, "qhull_options": QHULL_OPTIONS,
               "library": _qhull_library_identity()}
    receipt_path = out / "triangulation_complete.json"
    candidates_path = scratch / "delaunay_candidates.npy"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt["binding"] != binding:
            raise ValueError("triangulation input changed")
        if candidates_path.exists() and sha(candidates_path) == receipt["candidate_sha256"]:
            return np.load(candidates_path, mmap_mode="r"), receipt
        if (out / "complete.json").exists():
            return None, receipt
        raise ValueError("triangulation checkpoint lacks registered candidate cache")
    n = len(points)
    if n > 1 and len(np.unique(points, axis=0)) != n:
        raise ValueError("distinct representative duplicate coordinates; no merge/drop/jitter")
    receipt = {"binding": binding, "node_count": n, "global_delaunay_calls": 0,
               "coplanar_count": 0, "omitted_count": 0, "files": {}}
    if n < 2:
        candidates = np.empty((0, 2), np.int64)
        receipt["construction"] = "zero_or_one_node_empty_edges"
    elif n == 2 or _all_collinear_exact(points):
        axis = int(np.argmax(np.ptp(points, axis=0)))
        order = np.lexsort((points[:, 1 - axis], points[:, axis]))
        candidates = np.sort(np.column_stack((order[:-1], order[1:])), axis=1)
        receipt.update(construction="exact_all_collinear_adjacent_in_line_order", collinear_axis=axis,
                       exact_collinear_verified=True)
    else:
        result = Delaunay(points, qhull_options=QHULL_OPTIONS)
        simplices = np.asarray(result.simplices, np.int64)
        neighbors = np.asarray(result.neighbors, np.int64)
        omitted = np.setdiff1d(np.arange(n), np.unique(simplices))
        coplanar = np.asarray(result.coplanar, np.int64)
        for key, array in (("simplices", simplices), ("neighbors", neighbors),
                           ("omitted", omitted), ("coplanar", coplanar)):
            path = out / ("triangulation_" + key + ".npy")
            bounded_npy(ctx, path, checked_index(array))
            receipt["files"][path.name] = sha(path)
        if len(omitted):
            bounded_json(ctx, out / "omitted_nodes_failure.json", {"status": "failed", "omitted": omitted.tolist()})
            raise ValueError("whole-slide Delaunay omitted qualified nodes")
        co_rows, co_summary = cocircular_diagnostics(points, simplices, neighbors)
        bounded_json(ctx, out / "cocircular_diagnostics.json", {"summary": co_summary, "pairs": co_rows})
        receipt.update(construction="single_whole_WSI_Delaunay", global_delaunay_calls=1,
                       coplanar_count=len(coplanar), omitted_count=len(omitted), simplex_count=len(simplices),
                       cocircular=co_summary)
        candidates = np.unique(np.sort(np.concatenate((simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [1, 2]])), axis=1), axis=0)
    if len(candidates):
        candidates = candidates[np.lexsort((candidates[:, 1], candidates[:, 0]))]
    candidates = checked_index(candidates, count=n)
    bounded_npy(ctx, candidates_path, candidates, "scratch")
    receipt.update(status="complete", candidate_count=len(candidates), candidate_sha256=sha(candidates_path),
                   candidate_path=str(candidates_path), UTC=now())
    bounded_json(ctx, receipt_path, receipt)
    return candidates, receipt


def graph(ctx, ids, points, oracle, dedup_receipt, shard_size=8192, parallel_cpu=False):
    out = ctx.result_dir / "compact/graph"
    metadata = {"schema": "v16_3t_global_delaunay_exact_D_v1", "wsi_id": ctx.wsi_id,
                "node_ids_sha256": stable(ids.tolist()), "points_sha256": hashlib.sha256(points.tobytes()).hexdigest(),
                "dedup_binding": dedup_receipt["binding"], "qhull_options": QHULL_OPTIONS,
                "library": _qhull_library_identity(), "maximum_squared_distance_um2": 2500.,
                "path_rule": "original P all positive exact D intervals and endpoints",
                "PackedD": str(oracle.support.directory), "edge_shard_size": shard_size}
    version = "graph_" + stable(metadata)
    previous = require_stage(out, metadata)
    if previous:
        if parallel_cpu:
            from .input_parallel import graph_shards_parallel
            for _ in graph_shards_parallel(ctx, previous['edge_shards'], version, read_edges=False):
                pass
        else:
            for item in previous["edge_shards"]:
                directory = out / "edge_shards" / item["name"]
                if sha(directory / "complete.json") != item["complete_sha256"]:
                    raise ValueError("completed graph edge evidence receipt changed")
                if require_stage(directory, item["binding"]) is None:
                    raise ValueError("completed graph edge evidence is absent")
        for name, digest in previous["triangulation"].get("files", {}).items():
            if sha(out / name) != digest:
                raise ValueError("completed graph triangulation evidence changed")
        return previous
    owners, statuses = oracle.query_points(points[:, 0], points[:, 1])
    if np.any(statuses != 0):
        raise ValueError("qualified graph node lies outside D/known patch input")
    candidates, tri = triangulate(ctx, points)
    require_strict_triangulation(ctx, points, tri)
    if getattr(ctx, 'bulk_root', ctx.data_root) != ctx.data_root:
        from .graph_parallel_spill import compute_pending_edge_shards
    else:
        from .graph_parallel import compute_pending_edge_shards
    shards = compute_pending_edge_shards(
        ctx, points, ctx.scratch_dir / "graph/delaunay_candidates.npy", version,
        shard_size=shard_size, expected_points_sha256=metadata["points_sha256"])
    accepted_parts, totals = [], Counter()
    expected_ranges = [(start, min(start + shard_size, len(candidates)))
                       for start in range(0, len(candidates), shard_size)]
    if [(item["start"], item["end"]) for item in shards] != expected_ranges:
        raise ValueError("parallel graph shard coverage/order differs")
    if parallel_cpu:
        from .input_parallel import graph_shards_parallel
        for row in graph_shards_parallel(ctx, shards, version):
            accepted_parts.append(row['accepted'])
            totals.update(row['totals'])
    else:
        for receipt in shards:
            directory = out / "edge_shards" / receipt["name"]
            binding = {"graph_version": version, "start": receipt["start"], "end": receipt["end"]}
            if (receipt["binding"] != binding
                    or sha(directory / "complete.json") != receipt["complete_sha256"]
                    or require_stage(directory, binding) is None):
                raise ValueError("parallel graph shard evidence changed before aggregation")
            table = pq.read_table(directory / "edges.parquet")
            mask = table["accepted"].to_numpy()
            accepted_parts.append(np.column_stack([table["a"].to_numpy()[mask], table["b"].to_numpy()[mask]]))
            totals.update(receipt["totals"])
    edges = np.concatenate(accepted_parts) if accepted_parts else np.empty((0, 2), np.int64)
    edges = checked_index(edges, count=len(points))
    indptr, indices = adjacency_csr(len(points), edges)
    bounded_npy(ctx, out / "edges.npy", edges)
    bounded_npy(ctx, out / "csr_indptr.npy", indptr.astype(np.int64))
    bounded_npy(ctx, out / "csr_indices.npy", checked_index(indices, count=len(points)))
    if totals["unknown_path"]:
        raise ValueError("graph contains unknown candidate support")
    return stage_receipt(ctx, out, metadata, ["edges.npy", "csr_indptr.npy", "csr_indices.npy", "triangulation_complete.json", STRICT_GATE_RECEIPT],
            graph_version=version, node_count=len(points), edge_count=len(edges), totals=dict(totals),
            triangulation=tri, edge_shards=shards, scientific_predicates="original P unchanged")


def _counts(points, table, topology, oracle, local_counts, totals, node_owner, node_status):
    a, b, c = [table[k].to_numpy() for k in ("a", "b", "c")]
    triple = c >= 0
    anchors = points[a] + points[b]
    anchors[triple] += points[c[triple]]
    anchors /= np.where(triple, 3, 2)[:, None]
    owners, status = oracle.query_points(anchors[:, 0], anchors[:, 1])
    ti = TOPOLOGIES.index(topology)
    good = status == 0
    local_counts[:, ti] += np.bincount(owners[good], minlength=len(oracle.frame))
    total = totals[topology]
    total["total"] += len(table)
    for code, key in enumerate(STATUSES):
        total[key] += int(np.count_nonzero(status == code))
    member_owner = np.column_stack([node_owner[a], node_owner[b], np.where(triple, node_owner[np.maximum(c, 0)], node_owner[a])])
    member_states = oracle.states[member_owner]
    total["cross_patch"] += int(np.any(member_owner != member_owner[:, :1], axis=1).sum())
    total["cross_state"] += int(np.any(member_states != member_states[:, :1], axis=1).sum())
    total["anchor_third_patch"] += int((good & np.all(member_owner != owners[:, None], axis=1)).sum())


def empty_totals():
    return {t: {k: 0 for k in ("total", "assigned", "invalid_support", "input_unknown",
                               "cross_patch", "cross_state", "anchor_third_patch")} for t in TOPOLOGIES}


def enumerate_minimal(ctx, points, oracle, graph_receipt, shard_nodes=4096):
    out = ctx.result_dir / "compact"
    edges = np.load(out / "graph/edges.npy", mmap_mode="r")
    ip = np.load(out / "graph/csr_indptr.npy", mmap_mode="r")
    ix = np.load(out / "graph/csr_indices.npy", mmap_mode="r")
    version = graph_receipt["graph_version"]
    index_type = pa.int32() if len(points) <= np.iinfo(np.int32).max else pa.int64()
    counts = np.zeros((len(oracle.frame), 3), np.int64)
    totals = empty_totals()
    node_owner, node_status = oracle.query_points(points[:, 0], points[:, 1])
    if np.any(node_status):
        raise ValueError("enumeration member not in D")
    manifests = []
    for start in range(0, len(points), shard_nodes):
        end = min(start + shard_nodes, len(points))
        name = f"s{start:09d}_{end:09d}"
        receipt_path = out / "instances" / (name + ".complete.json")
        binding = {"graph_version": version, "start": start, "end": end,
                   "schema": SCHEMA, "host": "equal_member_centroid_exact_D_halfopen_patch_v1"}
        lo, hi = np.searchsorted(edges[:, 0], [start, end])
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if receipt.get("status") != "complete" or receipt["binding"] != binding or any(sha(receipt_path.parent / n) != h for n, h in receipt["files"].items()):
                raise ValueError("instance shard recovery mismatch")
            local_counts = np.load(out / "instances" / (name + ".patch_Q.npy"), allow_pickle=False)
        else:
            local_counts = np.zeros_like(counts)
            local_totals = empty_totals()
            filenames = [topology + "/" + name + ".parquet" for topology in ("open_path", "triangle")]
            edge_part = edges[lo:hi]
            dyads = pa.table({"a": edge_part[:, 0], "b": edge_part[:, 1],
                              "c": np.full(len(edge_part), -1, np.int64)})
            _counts(points, dyads, "dyad", oracle, local_counts, local_totals, node_owner, node_status)
            # A fixed center shard can still have many triples. Bound its disk
            # extent from CSR degrees, and stream only 65,536 rows in memory.
            wedge_bound = sum(int(d) * (int(d) - 1) // 2 for d in np.diff(ip)[start:end])
            byte_bound = wedge_bound * 128 + 1_048_576
            pending = {topology: [] for topology in ("open_path", "triangle")}
            schemas = {topology: pa.schema([(key, index_type) for key in ("a", "b", "c")] +
                         ([("center_role", pa.uint8())] if topology == "open_path" else []))
                       for topology in pending}
            with ExitStack() as stack:
                writers = {}
                for topology in pending:
                    stream = stack.enter_context(ctx.budget.artifact(out / "instances" / topology / (name + ".parquet"), byte_bound))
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
            bounded_npy(ctx, out / "instances" / filename, local_counts)
            filenames.append(filename)
            receipt = {"schema": SCHEMA, "status": "complete", "UTC": now(), "binding": binding,
                       "files": {n: sha(out / "instances" / n) for n in filenames},
                       "name": name, "start": start, "end": end, "dyad_edge_start": int(lo),
                       "dyad_edge_stop": int(hi), "counts": {t: local_totals[t]["total"] for t in TOPOLOGIES},
                       "totals": local_totals}
            bounded_json(ctx, receipt_path, receipt)
        counts += local_counts
        for topology in TOPOLOGIES:
            for key in totals[topology]:
                totals[topology][key] += receipt["totals"][topology][key]
        manifests.append({key: receipt[key] for key in ("name", "start", "end", "dyad_edge_start", "dyad_edge_stop", "counts")})
        if len(manifests) % 20 == 0 or end == len(points):
            bounded_json(ctx, ctx.result_dir / "pipeline_progress.json", {
                "stage": "instances", "done_nodes": end, "total_nodes": len(points),
                "counts": {t: totals[t]["total"] for t in TOPOLOGIES}, "UTC": now()})
        print(json.dumps({"stage": "instances", "WSI": ctx.wsi_id, "done_nodes": end,
                          "total_nodes": len(points), "counts": {t: totals[t]["total"] for t in TOPOLOGIES}}), flush=True)
    if totals["dyad"]["total"] != len(edges):
        raise ValueError("dyad count differs from accepted graph edges")
    degrees = np.diff(ip)
    if totals["open_path"]["total"] + 3 * totals["triangle"]["total"] != int(sum(int(d) * (int(d) - 1) // 2 for d in degrees)):
        raise ValueError("full induced triple identity failed")
    for i, topology in enumerate(TOPOLOGIES):
        t = totals[topology]
        if t["total"] != sum(t[k] for k in STATUSES) or int(counts[:, i].sum()) != t["assigned"]:
            raise ValueError("full opportunity host/Q conservation failed")
    return manifests, counts, totals


def write_partial_Q(ctx, oracle, counts, totals, graph_version):
    """Measured totals are provisional until the separate independent audit."""
    out = ctx.result_dir / "compact/Q"
    states = np.zeros((20, 3), np.int64)
    patch_rows, state_rows = [], []
    common = {"patient_id": ctx.patient_id, "wsi_id": ctx.wsi_id, "graph_version": graph_version,
              "tissue_dictionary_id": DICTIONARY, "assignment_version": ASSIGNMENT,
              "host_contract_version": "equal_member_centroid_exact_D_halfopen_patch_v1",
              "O": None, "F": None, "O_F_reason": "cell_dictionary_not_frozen",
              "measurement_status": "complete_counts_independent_verification_pending"}
    for ordinal, patch in enumerate(oracle.frame.itertuples(index=False)):
        state = int(patch.probe_state)
        states[state] += counts[ordinal]
        for j, topology in enumerate(TOPOLOGIES):
            q = int(counts[ordinal, j])
            patch_rows.append({**common, "patch_id": patch.patch_id, "tissue_patch_id": patch.patch_id,
                 "raw_tissue_state": state, "display_state": f"S{state + 1}", "cell_topology": topology,
                 "partial_Q": q, "Q": None, "tissue_presence_status": "present",
                 "effective_support_pixels": int(patch.effective_support_pixels),
                 "global_grid_row": int(patch.global_grid_row), "global_grid_column": int(patch.global_grid_column)})
    for state in range(20):
        selector = oracle.states == state
        for j, topology in enumerate(TOPOLOGIES):
            state_rows.append({**common, "raw_tissue_state": state, "display_state": f"S{state + 1}",
                 "cell_topology": topology, "partial_Q": int(states[state, j]), "Q": None,
                 "tissue_presence_status": "present" if selector.any() else "known_absent",
                 "patch_count": int(selector.sum()),
                 "effective_support_pixels": int(oracle.frame.loc[selector, "effective_support_pixels"].sum())})
    bounded_table(ctx, out / "partial_patch_Q.parquet", pa.Table.from_pylist(patch_rows))
    bounded_table(ctx, out / "partial_state_Q.parquet", pa.Table.from_pylist(state_rows))
    bounded_json(ctx, out / "exclusion_and_cross_boundary_summary.json", {"topologies": totals,
                 "graph_version": graph_version, "status": "independent_validation_pending"})
    return states


def run_compact_graph_pipeline(ctx, parallel_cpu=False):
    start = time.monotonic()
    oracle = PatchStateOracle(ctx)
    if parallel_cpu:
        from .input_parallel import (raw_input_parallel, representative_digests_parallel,
                                     candidate_rows, candidate_pairs_parallel)
        from .instances_parallel import enumerate_minimal_parallel
        input_reader, digest_writer, enumerator = raw_input_parallel, representative_digests_parallel, enumerate_minimal_parallel
    else:
        input_reader, digest_writer, enumerator = raw_input, representative_digests, enumerate_minimal
        candidate_rows = None
        candidate_pairs_parallel = None
    all_raw, geometry, tile_index, identity = input_reader(ctx)
    node_index, dedup_receipt = deduplicate(ctx, all_raw, geometry, identity,
        candidate_provider=candidate_rows, pair_provider=candidate_pairs_parallel)
    del geometry
    node_ids = all_raw.raw_id.to_numpy(str)[node_index]
    points = all_raw[["x_um", "y_um"]].to_numpy(np.float64)[node_index]
    raw_count = len(all_raw)
    del all_raw
    digest_writer(ctx, tile_index, set(node_ids.tolist()))
    graph_receipt = graph(ctx, node_ids, points, oracle, dedup_receipt, parallel_cpu=parallel_cpu)
    shards, counts, totals = enumerator(ctx, points, oracle, graph_receipt)
    write_partial_Q(ctx, oracle, counts, totals, graph_receipt["graph_version"])
    metadata = {"schema": SCHEMA, "status": "export_complete_independent_validation_pending", "namespace": NS,
                "UTC": now(), "wsi_id": ctx.wsi_id, "patient_id": ctx.patient_id, "task": ctx.task,
                "graph_version": graph_receipt["graph_version"], "raw_count": raw_count,
                "node_count": len(node_index), "edge_count": graph_receipt["edge_count"], "tile_count": len(tile_index),
                "instance_counts": {t: totals[t]["total"] for t in TOPOLOGIES}, "instance_shards": shards,
                "raw_identity": identity, "raw_index_order": "tile-local raw_index; global index = tile_index.raw_start + local",
                "node_index_order": "UTF-8 cell_id order", "raw_token_retention": "replay_source_digest_bounded_witnesses",
                "raw_token_full_cohort_permanent": False, "mask_bitorder": "little", "cumulative_offset_dtype": "int64",
                "new_high_dimensional_scratch_deleted": False, "O": None, "F": None,
                "O_F_reason": "cell_dictionary_not_frozen", "elapsed_seconds": time.monotonic() - start}
    bounded_json(ctx, ctx.result_dir / "compact/metadata.json", metadata)
    bounded_json(ctx, ctx.result_dir / "pipeline_progress.json", {"stage": metadata["status"], "UTC": now(),
                 "raw_count": raw_count, "node_count": len(node_index), "instance_counts": metadata["instance_counts"]})
    return metadata
