"""Lossless T cell/graph storage and query reconstruction.

The BR adapter reads the completed P/S assets without changing them. High
dimensional values are read only to bind numerical digests; no token/RGB copy
is written. Every output is covered by a shared pre-write byte reservation.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import resource
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .budget import NS, atomic_json, now
from .replay import canonical_token_digest, numeric_digest

SCHEMA = "v16_3t_lossless_cell_graph_minimal_instances.1"
BR = "TCGA-BR-7703-01Z-00-DX1"
P_NS = "v16_3p_br_uncolored_opportunity_v1"
S_NS = "v16_3s_br_patch_state_baseline_v1"
TOPOLOGIES = ("dyad", "open_path", "triangle")
STATUSES = ("assigned", "invalid_support", "input_unknown")
PARENT = {1: "tumor", 2: "inflammatory", 3: "stromal", 5: "non_tumor_epithelial"}
BR_RESERVATION = 4_000_000_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def array_digest(array):
    return numeric_digest(array)


def checked_index(values, *, count=None):
    value = np.asarray(values)
    if value.dtype.kind not in "iu":
        raise ValueError("indices must already be integers")
    minimum = int(value.min()) if value.size else -1
    maximum = int(value.max()) if value.size else -1
    if minimum < -1 or (count is not None and maximum >= count):
        raise ValueError("index outside registered range")
    if maximum > np.iinfo(np.int64).max:
        raise ValueError("index exceeds supported signed 64-bit range; explicit schema upgrade required")
    dtype = np.int32 if maximum <= np.iinfo(np.int32).max else np.int64
    return value.astype(dtype, copy=False)


def atomic_npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def atomic_table(path, table):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    pq.write_table(table, temp, compression="zstd", compression_level=3,
                   use_dictionary=True, row_group_size=65536)
    temp.replace(path)


def copy_bound(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temp)
    if sha(source) != sha(temp):
        raise ValueError("lossless copy mismatch: " + str(source))
    temp.replace(destination)


def committed(receipt_path, binding):
    path = Path(receipt_path)
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    if receipt.get("status") != "complete" or receipt.get("binding") != binding:
        raise ValueError("compact checkpoint input changed: " + str(path))
    for filename, expected in receipt["files"].items():
        if sha(path.parent / filename) != expected:
            raise ValueError("compact checkpoint corrupt: " + str(path.parent / filename))
    return receipt


def finish_receipt(path, binding, filenames, **extra):
    path = Path(path)
    value = {"status": "complete", "schema": SCHEMA, "UTC": now(),
             "binding": binding, "files": {str(n): sha(path.parent / n) for n in filenames},
             **extra}
    atomic_json(path, value)
    return value


def compact_raw_table(source, start):
    """Keep original values, with only exactly reconstructible geometry omitted."""
    names = [n for n in source.column_names if n not in ("contour_global_json", "contour_wkb")]
    table = source.select(names)
    repairs = source["contour_repaired"].to_pylist() if len(source) else []
    wkb = source["contour_wkb"].to_pylist() if len(source) else []
    table = table.append_column("repaired_contour_wkb",
                                pa.array([v if repaired else None for repaired, v in zip(repairs, wkb)], pa.binary()))
    return table.append_column("raw_index", pa.array(np.arange(start, start + len(table)), pa.int64()))


def restore_raw_table(table, tile):
    """Recreate original global contour and its actual repaired WKB."""
    if not len(table):
        # Historical P zero-cell tiles deliberately have only three columns.
        out = table.drop([n for n in ("repaired_contour_wkb", "raw_index") if n in table.column_names])
        if "contour_local_json" in out.column_names:
            out = out.append_column("contour_global_json", pa.array([], pa.string()))
            out = out.append_column("contour_wkb", pa.array([], pa.binary()))
        return out
    from shapely.geometry import Polygon
    global_json, wkbs = [], []
    scale = np.asarray([tile["scale_x_um"], tile["scale_y_um"]], np.float64)
    offset = np.asarray([tile["content_offset_x"], tile["content_offset_y"]], np.float64)
    origin = np.asarray([tile["read_x0_level0"] * tile["mpp_x"],
                         tile["read_y0_level0"] * tile["mpp_y"]], np.float64)
    for row in table.select(["contour_local_json", "contour_repaired", "repaired_contour_wkb"]).to_pylist():
        contour = origin + (np.asarray(json.loads(row["contour_local_json"]), np.float64) - offset + .5) * scale
        global_json.append(json.dumps(contour.tolist(), separators=(",", ":")))
        if row["contour_repaired"]:
            if row["repaired_contour_wkb"] is None:
                raise ValueError("missing actual repaired geometry")
            wkbs.append(row["repaired_contour_wkb"])
        else:
            wkbs.append(Polygon(contour).wkb)
    out = table.drop(["repaired_contour_wkb", "raw_index"])
    out = out.append_column("contour_global_json", pa.array(global_json, pa.string()))
    return out.append_column("contour_wkb", pa.array(wkbs, pa.binary()))


def _export_raw(ctx, source, out, tiles, node_ids):
    raw_start, rows, receipts = 0, [], []
    id_parts, xy_parts, D_parts, type_parts = [], [], [], []
    start_time = time.monotonic()
    for t in tiles.to_pylist():
        tile_id = t["tile_id"]
        src = source / "raw_tiles" / tile_id
        original_receipt = json.loads((src / "complete.json").read_text())
        if original_receipt["status"] != "complete" or original_receipt["ordinal"] != t["tile_ordinal"]:
            raise ValueError("incomplete original tile")
        binding = {"original_receipt_sha256": sha(src / "complete.json"),
                   "raw_start": raw_start, "schema": SCHEMA}
        dest = out / "raw" / tile_id
        path = dest.with_suffix(".complete.json")
        receipt = committed(path, binding)
        table = pq.read_table(src / "nuclei.parquet")
        if sha(src / "nuclei.parquet") != original_receipt["files"]["nuclei.parquet"]:
            raise ValueError("original raw table changed")
        if sha(src / "tile.json") != original_receipt["files"]["tile.json"]:
            raise ValueError("original affine changed")
        raw_ids = table["raw_id"].to_pylist()
        if raw_ids != sorted(set(raw_ids)):
            raise ValueError("raw IDs not canonical within tile")
        if receipt is None:
            compact = compact_raw_table(table, raw_start)
            atomic_table(dest.with_suffix(".parquet"), compact)
            # NpzFile reads only requested members, never the large token_map.
            with np.load(src / "assets.npz", allow_pickle=False) as arrays:
                masks = arrays["masks"]
                if masks.dtype != np.uint8:
                    raise ValueError("noncanonical packed mask")
                atomic_npy(dest.with_suffix(".masks.npy"), masks)
                tokens = arrays["tokens"]
                qualified = np.asarray([raw_id in node_ids for raw_id in raw_ids], bool)
                frame = table.to_pandas()
                if not len(frame):
                    for column in ("token_row", "bbox_local", "token_grid_bbox"):
                        frame[column] = []
                raw_digest = canonical_token_digest(frame, tokens)
                node_digest = canonical_token_digest(frame, tokens,
                        ordered_ids=np.asarray(raw_ids)[qualified].tolist())
                rgb_digest = array_digest(arrays["rgb"])
                mask_digest = array_digest(masks)
            receipt = finish_receipt(path, binding,
                    [tile_id + ".parquet", tile_id + ".masks.npy"],
                    tile=t, source_directory=str(src), source_complete=original_receipt,
                    raw_rows=len(table), raw_start=raw_start, raw_stop=raw_start + len(table),
                    raw_token_digest=raw_digest, qualified_token_digest=node_digest,
                    tile_RGB_digest=rgb_digest, packed_mask_digest=mask_digest,
                    high_dimensional_assets_written=False)
        rows.append({"tile_id": tile_id, "tile_ordinal": int(t["tile_ordinal"]),
                     "raw_start": raw_start, "raw_stop": raw_start + len(table),
                     "raw_rows": len(table), "receipt_sha256": sha(path)})
        id_parts.extend(raw_ids)
        if len(table):
            xy_parts.append(np.column_stack([table["x_um"].to_numpy(), table["y_um"].to_numpy()]))
            D_parts.append(table["in_D"].to_numpy())
            type_parts.append(table["raw_type"].to_numpy())
        receipts.append(receipt)
        raw_start += len(table)
        if len(rows) % 25 == 0 or len(rows) == len(tiles):
            atomic_json(out / "progress.json", {"stage": "compact_raw", "tiles": len(rows),
                    "total_tiles": len(tiles), "raw_rows": raw_start, "UTC": now()})
            print(json.dumps({"compact_raw_tiles": len(rows), "raw_rows": raw_start,
                              "seconds": time.monotonic() - start_time}), flush=True)
    if id_parts != sorted(set(id_parts)):
        raise ValueError("tile sequence differs from canonical raw ID order")
    atomic_table(out / "raw/tile_index.parquet", pa.Table.from_pylist(rows))
    return (id_parts, np.concatenate(xy_parts), np.concatenate(D_parts),
            np.concatenate(type_parts), receipts)


def _export_dedup(source, out, raw_ids, in_D, node_ids):
    ids = {v: i for i, v in enumerate(raw_ids)}
    path = source / "dedup/raw_to_representative.parquet"
    mapping = pq.read_table(path)
    if mapping["raw_id"].to_pylist() != raw_ids:
        raise ValueError("dedup source raw order differs")
    representatives = mapping["representative_raw_id"].to_pylist()
    index = checked_index(np.asarray([ids[v] if v is not None else -1 for v in representatives], np.int64), count=len(ids))
    if not np.array_equal(index >= 0, in_D):
        raise ValueError("dedup D qualification mismatch")
    atomic_npy(out / "dedup/raw_to_representative.npy", index)
    node_index = checked_index(np.asarray([ids[v] for v in node_ids], np.int64), count=len(ids))
    atomic_npy(out / "dedup/node_raw_index.npy", node_index)
    D_index = np.flatnonzero(in_D)
    candidates = pq.read_table(source / "dedup/candidate_edges.parquet")
    a, b = candidates["a"].to_numpy(), candidates["b"].to_numpy()
    for key, ind in (("raw_id_a", a), ("raw_id_b", b)):
        if candidates[key].to_pylist() != [raw_ids[i] for i in D_index[ind]]:
            raise ValueError("dedup candidate identity mismatch")
    atomic_table(out / "dedup/candidate_edges.parquet", candidates.drop(["raw_id_a", "raw_id_b"]))
    components = pq.read_table(source / "dedup/components.parquet").to_pylist()
    compact = [{"representative_raw_index": ids[r["representative_raw_id"]],
                "member_raw_indices": [ids[v] for v in r["members"]]} for r in components]
    atomic_table(out / "dedup/components.parquet", pa.Table.from_pylist(compact))
    copy_bound(source / "dedup/complete.json", out / "dedup/source_complete.json")
    return node_index


def _export_graph(source, out, node_count):
    src, dest = source / "graph", out / "graph"
    for name in ("candidate_edges.parquet", "background_intervals.parquet"):
        copy_bound(src / name, dest / name)
    for name in ("input_lock.json", "complete.json", "triangulation_complete.json", "cocircular_diagnostics.json"):
        copy_bound(src / name, dest / ("source_" + name))
    for name in ("edges", "csr_indices", "csr_indptr", "triangulation_simplices",
                 "triangulation_neighbors", "triangulation_coplanar", "triangulation_omitted"):
        values = np.load(src / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        if name == "csr_indptr":
            output = np.asarray(values, np.int64)
        else:
            output = checked_index(values)
        atomic_npy(dest / (name + ".npy"), output)
    edges = np.load(dest / "edges.npy", mmap_mode="r", allow_pickle=False)
    if edges.ndim != 2 or edges.shape[1] != 2 or (len(edges) and
            (np.any(edges[:, 0] >= edges[:, 1]) or edges.min() < 0 or edges.max() >= node_count)):
        raise ValueError("invalid graph edge endpoints")
    if not np.array_equal(np.lexsort((edges[:, 1], edges[:, 0])), np.arange(len(edges))):
        raise ValueError("edge order is not canonical")
    return edges


def _export_instances(source, out, edges, node_count):
    complete = json.loads((source / "opportunities/complete.json").read_text())
    manifest, totals = [], Counter()
    for shard in complete["shards"]:
        name = shard["name"]
        src = source / "opportunities/shards" / (name + ".parquet")
        binding = {"source_sha256": shard["sha256"], "schema": SCHEMA}
        receipt_path = out / "instances" / (name + ".complete.json")
        receipt = committed(receipt_path, binding)
        if receipt is None:
            if sha(src) != shard["sha256"]:
                raise ValueError("original opportunity shard changed")
            table = pq.read_table(src, columns=["a", "b", "c", "enumeration_center", "cell_topology"])
            a, b, c, center = [table[n].to_numpy() for n in ("a", "b", "c", "enumeration_center")]
            topologies = np.asarray(table["cell_topology"].to_pylist())
            members = checked_index(np.column_stack([a, b, c]), count=node_count)
            start, end = map(int, name[1:].split("_"))
            lo, hi = np.searchsorted(edges[:, 0], [start, end])
            dyad = topologies == "dyad"
            if not np.array_equal(members[dyad, :2], edges[lo:hi]) or np.any(c[dyad] != -1) or np.any(center[dyad] != a[dyad]):
                raise ValueError("dyad cannot be represented by its unique accepted edge")
            files, counts = [], {}
            for topology in ("open_path", "triangle"):
                selected = topologies == topology
                chosen = members[selected]
                if len(chosen) and (np.any(chosen[:, 0] >= chosen[:, 1]) or np.any(chosen[:, 1] >= chosen[:, 2])):
                    raise ValueError("unordered or duplicate triple")
                data = {k: pa.array(chosen[:, j]) for j, k in enumerate(("a", "b", "c"))}
                if topology == "open_path":
                    role = np.argmax(chosen == center[selected, None], axis=1).astype(np.uint8)
                    if np.any(chosen[np.arange(len(chosen)), role] != center[selected]):
                        raise ValueError("missing path center")
                    data["center_role"] = pa.array(role, pa.uint8())
                elif np.any(center[selected] != a[selected]):
                    raise ValueError("triangle center differs from least member")
                relative = topology + "/" + name + ".parquet"
                atomic_table(out / "instances" / relative, pa.table(data))
                files.append(relative)
                counts[topology] = int(selected.sum())
            counts["dyad"] = int(dyad.sum())
            receipt = finish_receipt(receipt_path, binding, files, name=name, start=start, end=end,
                    dyad_edge_start=int(lo), dyad_edge_stop=int(hi), counts=counts,
                    source_rows=len(table), source_P_shard=str(src))
        manifest.append({k: receipt[k] for k in ("name", "start", "end", "dyad_edge_start", "dyad_edge_stop", "counts")})
        totals.update(receipt["counts"])
        print(json.dumps({"compact_instance_shards": len(manifest), "total_shards": len(complete["shards"]),
                          "counts": dict(totals)}), flush=True)
    return manifest, dict(totals)


def export_br(ctx):
    if ctx.wsi_id != BR:
        raise ValueError("BR regression adapter cannot process another WSI")
    source = ctx.source_root / "results" / P_NS
    s_source = ctx.source_root / "results" / S_NS
    out = ctx.result_dir / "compact"
    start = time.monotonic()
    with ctx.budget.reserve("BR full lossless compact export", BR_RESERVATION):
        out.mkdir(parents=True, exist_ok=True)
        binding = {"schema": SCHEMA, "P_graph_complete_sha256": sha(source / "graph/complete.json"),
                   "P_dedup_complete_sha256": sha(source / "dedup/complete.json"),
                   "P_opportunities_complete_sha256": sha(source / "opportunities/complete.json"),
                   "S_complete_sha256": sha(s_source / "assignments/complete.json")}
        old = out / "input_lock.json"
        if old.exists() and json.loads(old.read_text()) != binding:
            raise ValueError("BR compact recovery input differs")
        atomic_json(old, binding)
        tiles = pq.read_table(ctx.source_root / "manifests" / P_NS / "tiles.parquet")
        nodes = pq.read_table(source / "graph/nodes.parquet", columns=["cell_index", "cell_id", "x_um", "y_um"])
        node_ids = nodes["cell_id"].to_pylist()
        if len(nodes) != 282356 or not np.array_equal(nodes["cell_index"].to_numpy(), np.arange(len(nodes))):
            raise ValueError("BR frozen node reference differs")
        raw_ids, points, in_D, raw_types, raw_receipts = _export_raw(ctx, source, out, tiles, set(node_ids))
        node_index = _export_dedup(source, out, raw_ids, in_D, node_ids)
        original_points = np.column_stack([nodes["x_um"].to_numpy(), nodes["y_um"].to_numpy()])
        if not np.array_equal(points[node_index].view(np.uint64), original_points.view(np.uint64)):
            raise ValueError("raw reference cannot reproduce original node coordinates")
        edges = _export_graph(source, out, len(nodes))
        shards, counts = _export_instances(source, out, edges, len(nodes))
        # Keep D-outside anchors as instances; assigned Q is a separate subset.
        expected = {"dyad": 736066, "open_path": 2103057, "triangle": 426539}
        if counts != expected or len(raw_ids) != 385056 or len(edges) != 736066 or len(tiles) != 1075:
            raise ValueError("full BR regression count mismatch")
        for name in ("patch_Q.parquet", "state_Q.parquet", "exclusion_and_cross_boundary_summary.json"):
            copy_bound(s_source / name, out / "Q" / name)
        graph = json.loads((source / "graph/complete.json").read_text())
        files = {str(p.relative_to(out)): {"sha256": sha(p), "bytes": p.stat().st_size}
                 for p in sorted(out.rglob("*")) if p.is_file() and p.name not in ("metadata.json", "progress.json")}
        metadata = {"schema": SCHEMA, "status": "export_complete_independent_validation_pending",
                    "namespace": NS, "UTC": now(), "wsi_id": BR, "patient_id": ctx.patient_id,
                    "graph_version": graph["graph_version"], "binding": binding,
                    "source_P": str(source), "source_S": str(s_source), "task": ctx.task,
                    "raw_count": len(raw_ids), "node_count": len(nodes), "edge_count": len(edges),
                    "tile_count": len(tiles), "instance_counts": counts, "instance_shards": shards,
                    "raw_index_order": "UTF-8 raw_id ascending, tile then local_instance_id",
                    "node_index_order": "original frozen graph cell_id order",
                    "raw_node_index_dtype": str(node_index.dtype), "edge_index_dtype": str(edges.dtype),
                    "cumulative_offset_dtype": "int64", "mask_bitorder": "little",
                    "raw_token_retention": "replay_source_digest_bounded_witnesses",
                    "raw_token_full_cohort_permanent": False,
                    "dyad_storage": "unique accepted graph edges, per-center start/stop in instance_shards",
                    "path_storage": "sorted a,b,c and uint8 center_role index into those members",
                    "triangle_storage": "sorted a,b,c; enumeration center a",
                    "anchor_arithmetic": "float64 (points[a]+points[b]+points[c if triple])/member_count",
                    "ID_arithmetic": "opp_ + SHA256(canonical JSON [original graph_version, topology, ordered cell_ids])",
                    "geometry": "original float64 local contour+affine; actual repaired WKB retained only when repaired",
                    "numeric_token_digest": "T_canonical_raw_tokens.1: SHA256(uint64 little-endian header length + canonical raw ID/bbox/ROI/shape/dtype header + C-order little-endian float32 bytes)",
                    "RGB_digest": "SHA256(uint64 little-endian header length + canonical shape/dtype/order header + contiguous original tile RGB bytes)",
                    "files": files, "new_asset_logical_bytes_before_metadata": sum(v["bytes"] for v in files.values()),
                    "resources": {"elapsed_seconds": time.monotonic() - start,
                                  "maximum_RSS_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  "affinity": sorted(os.sched_getaffinity(0)), "pid": os.getpid()},
                    "O": None, "F": None, "O_F_reason": "cell_dictionary_not_frozen"}
        atomic_json(out / "metadata.json", metadata)
        atomic_json(out / "progress.json", {"stage": "export_complete_independent_validation_pending", "UTC": now(),
                    "raw_count": len(raw_ids), "node_count": len(nodes), "instance_counts": counts})
        print(json.dumps({k: metadata[k] for k in ("status", "raw_count", "node_count", "edge_count", "instance_counts", "resources")}), flush=True)
    return metadata


class CompactReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "metadata.json").read_text())
        if self.metadata["schema"] != SCHEMA:
            raise ValueError("unsupported compact schema")
        self.tile_index = pq.read_table(self.directory / "raw/tile_index.parquet").to_pylist()
        self.node_raw_index = np.load(self.directory / "dedup/node_raw_index.npy", mmap_mode="r")
        self.representative_index = np.load(self.directory / "dedup/raw_to_representative.npy", mmap_mode="r")
        self.edges = np.load(self.directory / "graph/edges.npy", mmap_mode="r")
        self.indptr = np.load(self.directory / "graph/csr_indptr.npy", mmap_mode="r")
        self.indices = np.load(self.directory / "graph/csr_indices.npy", mmap_mode="r")

    @lru_cache(maxsize=4)
    def tile_receipt(self, tile_id):
        return json.loads((self.directory / "raw" / (tile_id + ".complete.json")).read_text())

    def raw_tile(self, tile_id, reconstruct=True):
        table = pq.read_table(self.directory / "raw" / (tile_id + ".parquet"))
        return restore_raw_table(table, self.tile_receipt(tile_id)["tile"]) if reconstruct else table

    @lru_cache(maxsize=1)
    def load_raw_arrays(self):
        ids, points = [], []
        for tile in self.tile_index:
            if not tile["raw_rows"]:
                continue
            table = pq.read_table(self.directory / "raw" / (tile["tile_id"] + ".parquet"),
                                  columns=["raw_id", "x_um", "y_um"])
            ids.extend(table["raw_id"].to_pylist())
            points.append(np.column_stack([table["x_um"].to_numpy(), table["y_um"].to_numpy()]))
        return np.asarray(ids, dtype=str), np.concatenate(points) if points else np.empty((0, 2), np.float64)

    @lru_cache(maxsize=1)
    def load_node_arrays(self):
        ids, points = self.load_raw_arrays()
        return ids[self.node_raw_index], points[self.node_raw_index]

    def raw_cell(self, raw_index):
        raw_index = int(raw_index)
        if not 0 <= raw_index < self.metadata["raw_count"]:
            raise IndexError("raw index outside WSI")
        stops = np.asarray([r["raw_stop"] for r in self.tile_index])
        tile = self.tile_index[int(np.searchsorted(stops, raw_index, side="right"))]
        row = self.raw_tile(tile["tile_id"]).slice(raw_index - tile["raw_start"], 1).to_pylist()[0]
        masks = np.load(self.directory / "raw" / (tile["tile_id"] + ".masks.npy"), mmap_mode="r")
        bits = masks[row["mask_offset"]:row["mask_offset"] + row["mask_bytes"]]
        row["mask"] = np.unpackbits(bits, bitorder="little")[:row["mask_height"] * row["mask_width"]].reshape(row["mask_height"], row["mask_width"]).astype(bool)
        row["representative_raw_index"] = int(self.representative_index[raw_index])
        return row

    def cell(self, cell_id_or_index):
        ids, _ = self.load_node_arrays()
        index = int(np.searchsorted(ids, cell_id_or_index)) if isinstance(cell_id_or_index, str) else int(cell_id_or_index)
        if not 0 <= index < len(ids) or (isinstance(cell_id_or_index, str) and ids[index] != cell_id_or_index):
            raise KeyError(cell_id_or_index)
        row = self.raw_cell(self.node_raw_index[index])
        row.update(cell_id=str(ids[index]), cell_index=index, parent_type=PARENT[row["raw_type"]])
        return row

    def iter_instance_parts(self, shard_name=None):
        for shard in self.metadata["instance_shards"]:
            name = shard["name"]
            if shard_name is not None and name != shard_name:
                continue
            for topology in TOPOLOGIES:
                if topology == "dyad":
                    edges = self.edges[shard["dyad_edge_start"]:shard["dyad_edge_stop"]]
                    table = pa.table({"a": edges[:, 0], "b": edges[:, 1],
                                      "c": np.full(len(edges), -1, edges.dtype),
                                      "enumeration_center": edges[:, 0]})
                else:
                    table = pq.read_table(self.directory / "instances" / topology / (name + ".parquet"))
                    if topology == "open_path":
                        members = np.column_stack([table[k].to_numpy() for k in ("a", "b", "c")])
                        roles = table["center_role"].to_numpy()
                        if np.any(roles > 2):
                            raise ValueError("invalid path center role")
                        center = members[np.arange(len(table)), roles]
                        table = table.drop(["center_role"])
                    else:
                        center = table["a"].to_numpy()
                    table = table.append_column("enumeration_center", pa.array(center))
                yield name, topology, table

    def reconstruct_instances(self, table, topology, oracle):
        ids, points = self.load_node_arrays()
        a, b, c = [table[k].to_numpy() for k in ("a", "b", "c")]
        triple = c >= 0
        members = np.column_stack([a, b, c])
        checked_index(members, count=len(ids))
        if np.any(a < 0) or np.any(b < 0):
            raise ValueError("negative required member")
        anchors = points[a] + points[b]
        anchors[triple] += points[c[triple]]
        anchors /= np.where(triple, 3, 2)[:, None]
        owner, status = oracle.query_points(anchors[:, 0], anchors[:, 1])
        node_owner, node_status = oracle.query_points(points[:, 0], points[:, 1])
        result = []
        for i, original in enumerate(table.to_pylist()):
            inds = [int(a[i]), int(b[i])] + ([int(c[i])] if triple[i] else [])
            cell_ids = [str(ids[j]) for j in inds]
            member_patches = [str(oracle.patch_ids[node_owner[j]]) if node_status[j] == 0 else None for j in inds]
            member_states = [int(oracle.states[node_owner[j]]) if node_status[j] == 0 else None for j in inds]
            patch = str(oracle.patch_ids[owner[i]]) if status[i] == 0 else None
            state = int(oracle.states[owner[i]]) if status[i] == 0 else None
            result.append({**original, "cell_topology": topology,
                "opportunity_id": "opp_" + hashlib.sha256(canonical_json([self.metadata["graph_version"], topology, cell_ids])).hexdigest(),
                "cell_ids": cell_ids, "graph_version": self.metadata["graph_version"],
                "wsi_id": self.metadata["wsi_id"], "center_x_um": float(anchors[i, 0]),
                "center_y_um": float(anchors[i, 1]), "anchor_x_um": float(anchors[i, 0]),
                "anchor_y_um": float(anchors[i, 1]), "tissue_patch_id": patch,
                "raw_tissue_state": state, "display_state": f"S{state + 1}" if state is not None else None,
                "host_status": STATUSES[status[i]], "member_patch_ids": member_patches,
                "member_raw_states": member_states, "member_host_statuses": [STATUSES[node_status[j]] for j in inds],
                "cross_patch": len(set(member_patches)) > 1, "cross_state": len(set(member_states)) > 1,
                "anchor_third_patch": bool(patch is not None and patch not in member_patches)})
        return result

    def instances_for_cell(self, cell_id_or_index, oracle):
        ids, _ = self.load_node_arrays()
        index = int(np.searchsorted(ids, cell_id_or_index)) if isinstance(cell_id_or_index, str) else int(cell_id_or_index)
        if not 0 <= index < len(ids) or (isinstance(cell_id_or_index, str) and ids[index] != cell_id_or_index):
            raise KeyError(cell_id_or_index)
        for name, topology, table in self.iter_instance_parts():
            selected = np.any(np.column_stack([table[k].to_numpy() for k in ("a", "b", "c")]) == index, axis=1)
            if selected.any():
                yield from self.reconstruct_instances(table.filter(pa.array(selected)), topology, oracle)


def memory_fixture():
    """Tiny checks of index overflow guards and the identity-bound digest."""
    assert checked_index(np.asarray([0, 1, -1], np.int64)).dtype == np.int32
    assert checked_index(np.asarray([2 ** 31], np.int64)).dtype == np.int64
    for value in (2 ** 63, 2 ** 64 - 1):
        try:
            checked_index(np.asarray([value], np.uint64))
        except ValueError:
            pass
        else:
            raise AssertionError("uint64 value silently wrapped beyond int64")
    try:
        checked_index(np.asarray([3], np.int64), count=3)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range narrowing accepted")
    import pandas as pd
    token = np.asarray([[1., -0., 2.]], np.float32)
    frame = pd.DataFrame({"raw_id": ["x"], "bbox_local": [[0, 0, 1, 1]],
                          "token_grid_bbox": [[0, 0, 1, 1]], "token_row": [0]})
    a = canonical_token_digest(frame, token)
    frame["raw_id"] = ["y"]
    b = canonical_token_digest(frame, token)
    assert a != b
    return {"status": "passed", "index_range_upgrade": True, "identity_bound_numerical_digest": True}
