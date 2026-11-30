"""Lossless columnar observations and exact external-memory spatial loci.

This is an engineering storage revision of the fixed O scientific contract.
Every induced observation, view, actual node tuple, view-specific relation and
four-neighbor locus is retained. Stable public keys are derived using motifs.py's
unchanged formulas; integer IDs only address records within this delivery.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import common as c
from .motifs import CONTRACT, VIEWS, canonical_type, _json, _key

SCHEMA = "v16_3o_lossless_numeric_parent_observations_loci_v1"
COLUMNS = ("a", "b", "c", "view", "relation_code", "type_numeric", "window_ordinal", "observation_ordinal")
ROW_BYTES = 64  # bounded working representation, on-disk Parquet is typed/compressed
LEAF_ROWS = 1_000_000
BUFFER_ROWS = 500_000


def _table(array, names=COLUMNS):
    return pa.table({name: pa.array(array[:, i], type=pa.int64() if name == "observation_ordinal" else pa.int32()) for i, name in enumerate(names)})


def _array(table, names=COLUMNS):
    return np.column_stack([table[name].to_numpy() for name in names]).astype(np.int64, copy=False)


@lru_cache(maxsize=1)
def canonical_lookup():
    """216,000 exact state/edge encodings, all six node relabelings vectorized."""
    colors = np.indices((20, 20, 20)).reshape(3, -1).T
    edges = np.array([[code % 3, (code // 3) % 3, (code // 9) % 3] for code in range(27)], dtype=np.int32)
    pairs = ((0, 1), (0, 2), (1, 2))
    lookup = np.full((8000, 27), np.iinfo(np.int32).max, np.int32)
    for order in itertools.permutations(range(3)):
        cc = colors[:, order]
        ci = cc[:, 0] * 400 + cc[:, 1] * 20 + cc[:, 2]
        perm = [pairs.index(tuple(sorted((order[a], order[b])))) for a, b in pairs]
        ee = edges[:, perm]
        ei = ee[:, 0] * 9 + ee[:, 1] * 3 + ee[:, 2]
        np.minimum(lookup, ci[:, None] * 27 + ei[None, :], out=lookup)
    return lookup


def decode_type(type_numeric):
    code = int(type_numeric)
    view_index, code = divmod(code, 1_000_000)
    order = 3 if code >= 300_000 else 2
    if order == 3:
        code -= 300_000
        ci, ei = divmod(code, 27)
        colors = [ci // 400, (ci // 20) % 20, ci % 20]
        edge_codes = [ei // 9, (ei // 3) % 3, ei % 3]
    else:
        ci, ei = divmod(code, 27)
        colors = [ci // 20, ci % 20]
        edge_codes = [ei]
    return VIEWS[view_index], colors, edge_codes


def type_record(type_numeric, state_schema):
    view, colors, edge_codes = decode_type(type_numeric)
    relations = {pair: ("none", "C", "P")[edge] for pair, edge in zip(itertools.combinations(range(len(colors)), 2), edge_codes)}
    return {"type_numeric": int(type_numeric), **canonical_type(dict(enumerate(colors)), relations, view, state_schema)}


def iter_numeric_window(nodes, relations, window_ordinal=0, batch_rows=65536):
    """All connected induced 2/3-node observations, vectorized by wedge center."""
    ids = np.array(sorted(nodes), np.int64)
    states = np.array([nodes[int(node)] for node in ids], np.int32)
    if np.any((states < 0) | (states >= 20)):
        raise ValueError("Frozen G state indices must be 0..19")
    indices = {int(node): i for i, node in enumerate(ids)}
    matrix = np.zeros((len(ids), len(ids)), np.int8)
    for (a, b), relation in relations.items():
        if relation not in ("none", "C", "P"):
            raise ValueError("Unknown cannot be an induced graph absence")
        ai, bi = indices[a], indices[b]
        if ai == bi:
            raise ValueError("Self edge")
        matrix[ai, bi] = matrix[bi, ai] = ("none", "C", "P").index(relation)
    lookup = canonical_lookup()
    ordinal = 0
    for view in range(3):
        rel = matrix.copy()
        if view < 2:
            rel[rel != view + 1] = 0
        aa, bb = np.nonzero(np.triu(rel, 1))
        for start in range(0, len(aa), batch_rows):
            a, b = aa[start:start + batch_rows], bb[start:start + batch_rows]
            colors = np.sort(np.column_stack((states[a], states[b])), axis=1)
            edge = rel[a, b].astype(np.int64)
            numeric = view * 1_000_000 + (colors[:, 0] * 20 + colors[:, 1]) * 27 + edge
            size = len(a)
            yield np.column_stack((ids[a], ids[b], np.full(size, -1), np.full(size, view), edge, numeric, np.full(size, window_ordinal), np.arange(ordinal, ordinal + size))).astype(np.int64)
            ordinal += size
        for center in range(len(ids)):
            neighbors = np.flatnonzero(rel[center])
            if len(neighbors) < 2:
                continue
            # Per-center triangular index is bounded by the actual window graph;
            # no all-WSI combinations or node/edge subsampling is constructed.
            ia, ib = np.triu_indices(len(neighbors), 1)
            for start in range(0, len(ia), batch_rows):
                a = neighbors[ia[start:start + batch_rows]]
                b = neighbors[ib[start:start + batch_rows]]
                keep = (rel[a, b] == 0) | ((center < a) & (center < b))
                if not np.any(keep):
                    continue
                a, b = a[keep], b[keep]
                ns = np.sort(np.column_stack((a, np.full(len(a), center), b)), axis=1)
                a, b, cc = ns.T
                code = rel[a, b].astype(np.int32) + 3 * rel[a, cc] + 9 * rel[b, cc]
                color = states[a] * 400 + states[b] * 20 + states[cc]
                numeric = view * 1_000_000 + 300_000 + lookup[color, code]
                size = len(a)
                yield np.column_stack((ids[a], ids[b], ids[cc], np.full(size, view), code, numeric, np.full(size, window_ordinal), np.arange(ordinal, ordinal + size))).astype(np.int64)
                ordinal += size


def _group_hash(rows):
    # Hash is solely an external partition key, never a scientific identity.
    value = np.full(len(rows), np.uint64(0x9E3779B97F4A7C15))
    with np.errstate(over="ignore"):
        for column in (0, 1, 2, 3, 4):
            x = rows[:, column].astype(np.uint64)
            value ^= x + np.uint64(0x9E3779B97F4A7C15) + (value << np.uint64(6)) + (value >> np.uint64(2))
        value ^= value >> np.uint64(30)
        value *= np.uint64(0xBF58476D1CE4E5B9)
        value ^= value >> np.uint64(27)
        value *= np.uint64(0x94D049BB133111EB)
        value ^= value >> np.uint64(31)
    return value


class _PartitionWriter:
    def __init__(self, root, shift=0, bits=8):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shift = shift
        self.bits = bits
        if not 1 <= bits <= 8 or shift + bits > 64:
            raise ValueError("External partition must consume 1..8 available hash bits")
        self.buffers = defaultdict(list)
        self.sizes = Counter()
        self.total = 0
        self.serial = Counter()
        self.counts = Counter()
        self.writers = {}

    def add(self, rows):
        buckets = ((_group_hash(rows) >> np.uint64(self.shift)) & np.uint64((1 << self.bits) - 1)).astype(np.int16)
        order = np.argsort(buckets, kind="stable")
        sorted_buckets = buckets[order]
        cuts = np.flatnonzero(np.r_[True, sorted_buckets[1:] != sorted_buckets[:-1], True])
        for start, stop in zip(cuts[:-1], cuts[1:]):
            bucket = int(sorted_buckets[start])
            block = rows[order[start:stop]].copy()
            self.buffers[bucket].append(block)
            self.sizes[bucket] += len(block)
            self.counts[bucket] += len(block)
            self.total += len(block)
        while self.total >= BUFFER_ROWS:
            self.flush(max(self.sizes, key=self.sizes.get))

    def flush(self, bucket):
        if not self.sizes[bucket]:
            return
        array = np.concatenate(self.buffers.pop(bucket))
        directory = self.root / f"b{bucket:03d}"
        directory.mkdir(exist_ok=True)
        table = _table(array)
        if bucket not in self.writers:
            self.writers[bucket] = pq.ParquetWriter(directory / "part000000.parquet", table.schema, compression="zstd", compression_level=3)
        self.writers[bucket].write_table(table, row_group_size=65536)
        self.total -= self.sizes.pop(bucket)

    def close(self):
        for bucket in list(self.sizes):
            self.flush(bucket)
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
        return {str(self.root / f"b{bucket:03d}"): count for bucket, count in sorted(self.counts.items())}


def _leaf_buckets(directory, count, shift):
    directory = Path(directory)
    if count <= LEAF_ROWS:
        yield directory, count
        return
    if shift >= 64:
        raise RuntimeError("One exact observation group exceeds the bounded external bucket; retained for same-configuration recovery")
    child_receipt = directory / "children.json"
    if child_receipt.exists():
        receipt = c.read_json(child_receipt)
        children = receipt.get("children", receipt)
        bits = receipt.get("partition_bits", 8)
        for child, size in children.items():
            yield from _leaf_buckets(child, size, shift + bits)
        return
    if (directory / "children").exists():
        (directory / 'children').replace(directory / ('interrupted_children.'+str(time.time_ns())))
    # Aim for half-full bounded leaves, using only the required next hash bits.
    # This is an exact partition layout choice: it neither filters observations
    # nor changes identity/grouping, and avoids 256 tiny shards per 1M..8M bucket.
    ratio = (count + LEAF_ROWS - 1) // LEAF_ROWS
    bits = min(8, max(1, ratio.bit_length()), 64 - shift)
    writer = _PartitionWriter(directory / "children", shift, bits)
    for file in sorted(directory.glob("part*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=65536):
            writer.add(_array(pa.Table.from_batches([batch])))
    children = writer.close()
    # Child shards are complete exact partitions of these temporary parents;
    # canonical per-window observations remain independently committed.
    if sum(children.values()) != count:
        raise AssertionError("Recursive partition row conservation failure")
    c.write_json(child_receipt, {"partition_bits": bits, "parent_rows": count, "children": children})
    for file in directory.glob("part*.parquet"):
        file.unlink()
    for child, size in children.items():
        yield from _leaf_buckets(child, size, shift + bits)


def _window_locus_components(rows, windows):
    """Vectorized exact four-neighbor connected components within actual groups."""
    sort = np.lexsort((rows[:, 6], rows[:, 4], rows[:, 3], rows[:, 2], rows[:, 1], rows[:, 0]))
    rows = rows[sort]
    coordinates = np.array([[row["i"], row["j"]] for row in windows], dtype=np.int64)
    i_min, j_min = coordinates.min(axis=0)
    i_span = int(coordinates[:, 0].max() - i_min + 1)
    j_span = int(coordinates[:, 1].max() - j_min + 1)
    # Use structured exact group/coordinate search: arbitrary finite window
    # ranges and missing records cannot create a false adjacency.
    dtype = [(name, "<i8") for name in ("a", "b", "c", "v", "r", "i", "j")]
    keys = np.empty(len(rows), dtype=dtype)
    for index, field in enumerate(("a", "b", "c", "v", "r")):
        keys[field] = rows[:, index]
    keys["i"] = coordinates[rows[:, 6], 0]
    keys["j"] = coordinates[rows[:, 6], 1]
    order = np.argsort(keys, kind="stable")
    keys, rows = keys[order], rows[order]
    if len(keys) > 1 and np.any(keys[1:] == keys[:-1]):
        raise AssertionError("Duplicate induced observation for one window/view/node map")
    sources, targets = [], []
    for axis in ("i", "j"):
        query = keys.copy()
        query[axis] += 1
        positions = np.searchsorted(keys, query)
        valid = positions < len(keys)
        source = np.flatnonzero(valid)
        hit = keys[positions[valid]] == query[valid]
        sources.append(source[hit])
        targets.append(positions[valid][hit])
    source = np.concatenate(sources)
    target = np.concatenate(targets)
    graph = coo_matrix((np.ones(len(source), np.int8), (source, target)), shape=(len(rows), len(rows))).tocsr()
    n_components, labels = connected_components(graph, directed=False, return_labels=True)
    counts = np.bincount(labels, minlength=n_components)
    first = np.full(n_components, len(rows), np.int64)
    np.minimum.at(first, labels, np.arange(len(rows)))
    # Structured sorting was group,i,j: first exactly matches old locus min(i,j).
    return rows, labels, first, counts


def enumerate_compact(db, task, out, stop_after_observations=False):
    """Complete persisted graphs -> compressed observations -> exact spatial loci.

    Disk checkpoints retain complete observation shards. A task is marked
    complete only after every locus and reverse window reference is committed.
    Existing graph/old results are never rewritten by this implementation.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return c.read_json(out / "complete.json")
    conn = sqlite3.connect(str(db), timeout=120)
    conn.row_factory = sqlite3.Row
    state_schema = str(task.get("state_schema", str(task["dictionary_id"]) + "|" + str(task["state_assignment_id"])))
    windows = [dict(row) for row in conn.execute("SELECT window_id,i,j,x0,y0,x1,y1,status FROM windows ORDER BY i,j")]
    if any(row["status"] != "complete" for row in windows):
        raise ValueError("Compact production entry requires all persisted windows complete; graph remains queryable with exact partial status")
    metadata = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='graph_metadata'").fetchone()[0]
    contract = conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone() if metadata else None
    if contract is None:
        raise ValueError("O enumeration requires the persisted full-graph contract")
    graph_contract = json.loads(contract[0])
    if graph_contract.get("contract") != CONTRACT or graph_contract.get("graph_contract") != "same_arm_parent_exact_D_C_P_v1":
        raise ValueError("O enumeration cannot silently consume a different historical graph contract")
    expected_windows = graph_contract.get("expected_windows")
    if expected_windows is None or len(windows) != expected_windows:
        raise ValueError("Graph window count is incomplete; unpersisted windows remain unknown, not empty")
    if not windows:
        raise ValueError("No persisted graph windows")
    regions = [dict(row) for row in conn.execute("SELECT region_id,region_key,state FROM regions ORDER BY region_id")]
    c.write_json(out / "contract.json", {"schema": SCHEMA, "scientific_contract": CONTRACT, "task": task, "state_schema": state_schema,
        "graph": str(db), "observation_columns": list(COLUMNS), "view_dictionary": dict(enumerate(VIEWS)), "relation_code": "e01+3*e02+9*e12; dyad c=-1 uses e01; 0 none,1 C,2 P",
        "type_numeric": "view*1000000 + (300000 iff three nodes) + canonical_color_base20*27 + canonical_edge_lex_base3",
        "stable_public_keys": "O-specific motif type, group, observation and locus SHA256 keys recovered from actual region keys, view, map and min(i,j); internal integers never imply cross-config identity",
        "footprint": "union of participating true D clipped by every recorded locus window", "scientific_configuration_changed": False})
    pq.write_table(pa.Table.from_pylist([dict(window_ordinal=i, **row) for i, row in enumerate(windows)]), out / "windows.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(regions), out / "regions.parquet", compression="zstd")
    obs_dir = out / "observations"
    obs_dir.mkdir(exist_ok=True)
    counts, observed_types = {}, set()
    by_view = Counter()
    for window_ordinal, window in enumerate(windows):
        destination = obs_dir / f"w{window_ordinal:07d}.parquet"
        receipt = destination.with_suffix(".json")
        if receipt.exists() and destination.exists():
            record = c.read_json(receipt)
        else:
            nodes = dict(conn.execute("SELECT r.region_id,r.state FROM window_nodes n JOIN regions r USING(region_id) WHERE window_id=? AND n.area_px>0", (window["window_id"],)))
            relations = {(a, b): relation for a, b, relation in conn.execute("SELECT a,b,relation FROM edges WHERE window_id=?", (window["window_id"],))}
            pending = destination.with_suffix(".pending.parquet")
            writer, count, type_counts, view_counts = None, 0, Counter(), Counter()
            try:
                for array in iter_numeric_window(nodes, relations, window_ordinal):
                    table = _table(array)
                    if writer is None:
                        writer = pq.ParquetWriter(pending, table.schema, compression="zstd", compression_level=3)
                    writer.write_table(table, row_group_size=65536)
                    count += len(array)
                    values, numbers = np.unique(array[:, 5], return_counts=True)
                    type_counts.update(dict(zip(map(int, values), map(int, numbers))))
                    values, numbers = np.unique(array[:, 3], return_counts=True)
                    view_counts.update(dict(zip(map(int, values), map(int, numbers))))
                if writer is None:
                    pq.write_table(_table(np.empty((0, 8), np.int64)), pending, compression="zstd")
                else:
                    writer.close()
                    writer = None
                pending.replace(destination)
                record = {"window_id": window["window_id"], "window_ordinal": window_ordinal, "observations": count, "type_counts": dict(type_counts), "view_counts": dict(view_counts)}
                c.write_json(receipt, record)
            finally:
                if writer is not None:
                    writer.close()
        counts[window_ordinal] = record["observations"]
        observed_types.update(map(int, record["type_counts"]))
        by_view.update({int(key): value for key, value in record["view_counts"].items()})
        if window_ordinal % 20 == 0:
            c.write_json(out / "progress.json", {"stage": "numeric_observations", "windows": window_ordinal + 1, "total_windows": len(windows), "observations": sum(counts.values()), "UTC": c.now()})
    conn.close()
    type_schema = pa.schema([("type_numeric", pa.int32()), ("type_key", pa.string()),
        ("view", pa.string()), ("node_count", pa.int32()), ("shape", pa.string()), ("canonical_json", pa.string())])
    pq.write_table(pa.Table.from_pylist([type_record(number, state_schema) for number in sorted(observed_types)], schema=type_schema), out / "types.parquet", compression="zstd")
    observation_summary = {"status": "observations_complete_loci_pending", "schema": SCHEMA,
        "scientific_contract": CONTRACT, "state_schema": state_schema, "windows": len(windows),
        "observations": sum(counts.values()), "observed_types": len(observed_types),
        "views": {VIEWS[key]: count for key, count in sorted(by_view.items())},
        "loci_complete": False, "Q": "not_measured", "UTC": c.now()}
    c.write_json(out / "observations_complete.json", observation_summary)
    if stop_after_observations:
        return observation_summary
    # External partition is reproducible from committed observation shards.
    partitions_root = out / "work_partitions"
    partition_receipt = out / "partitions.json"
    if partition_receipt.exists():
        partitions = c.read_json(partition_receipt)
    else:
        if partitions_root.exists():
            import time
            partitions_root.replace(out / ('interrupted_partitions.' + str(time.time_ns())))
        partitioner = _PartitionWriter(partitions_root)
        for window_ordinal in counts:
            for batch in pq.ParquetFile(obs_dir / f"w{window_ordinal:07d}.parquet").iter_batches(batch_size=65536):
                if batch.num_rows:
                    partitioner.add(_array(pa.Table.from_batches([batch])))
        partitions = partitioner.close()
        c.write_json(partition_receipt, partitions)
    locus_dir = out / "loci"
    locus_dir.mkdir(exist_ok=True)
    refs_dir = out / "window_locus_refs"
    refs_dir.mkdir(exist_ok=True)
    # Each reference is the exact observation ordinal's locus ID. Memory maps
    # are opened in a bounded cache; negative sentinels detect an incomplete pass.
    for ordinal, count in counts.items():
        reference = refs_dir / f"w{ordinal:07d}.npy"
        if reference.exists():
            previous = np.load(reference, mmap_mode="r")
            if previous.shape != (count,) or previous.dtype != np.int64:
                raise ValueError("Existing O locus references have a different frozen observation shape")
            del previous
            continue
        mapped = np.lib.format.open_memmap(reference, mode="w+", dtype=np.int64, shape=(count,))
        mapped[:] = -1
        mapped.flush()
        del mapped

    @lru_cache(maxsize=24)
    def open_reference(ordinal):
        return np.lib.format.open_memmap(refs_dir / f"w{ordinal:07d}.npy", mode="r+")

    locus_total, row_total, shard_records = 0, 0, []
    leaves = []
    for directory, count in sorted(partitions.items()):
        leaves.extend(_leaf_buckets(directory, int(count), 8))
    for leaf_index, (directory, count) in enumerate(leaves):
        shard = locus_dir / f"l{leaf_index:07d}.parquet"
        shard_receipt = shard.with_suffix(".json")
        if shard_receipt.exists() and shard.exists():
            record = c.read_json(shard_receipt)
            if record["first_locus_id"] != locus_total or record["observations"] != count:
                raise ValueError("Existing O locus shard differs from its frozen deterministic partition")
            shard_records.append(record)
            locus_total = record["stop_locus_id"]
            row_total += record["observations"]
            continue
        rows = np.concatenate([_array(pq.read_table(file)) for file in sorted(Path(directory).glob("part*.parquet"))])
        if len(rows) != count:
            raise AssertionError("External partition row conservation failure")
        rows, labels, first, component_counts = _window_locus_components(rows, windows)
        ids = labels.astype(np.int64) + locus_total
        component_rows = rows[first]
        group_order = np.argsort(labels, kind="stable")
        offsets = np.r_[0, np.cumsum(component_counts)].astype(np.int64)
        list_type = pa.large_list(pa.int32())
        columns = {name: pa.array(component_rows[:, i], type=pa.int32()) for i, name in enumerate(COLUMNS[:6])}
        columns.update({"locus_id": pa.array(np.arange(locus_total, locus_total + len(first)), type=pa.int64()),
            "seed_i": pa.array([windows[int(row[6])]["i"] for row in component_rows], type=pa.int32()),
            "seed_j": pa.array([windows[int(row[6])]["j"] for row in component_rows], type=pa.int32()),
            "window_count": pa.array(component_counts, type=pa.int32()),
            "window_ordinals": pa.LargeListArray.from_arrays(pa.array(offsets), pa.array(rows[group_order, 6], type=pa.int32())),
            "observation_ordinals": pa.LargeListArray.from_arrays(pa.array(offsets), pa.array(rows[group_order, 7], type=pa.int64()))})
        pending_shard = shard.with_suffix(".pending.parquet")
        pq.write_table(pa.table(columns), pending_shard, compression="zstd", compression_level=3, row_group_size=65536)
        # Vectorized per-window reverse mapping; every observation gets one locus.
        window_order = np.argsort(rows[:, 6], kind="stable")
        ordered_windows = rows[window_order, 6]
        cuts = np.flatnonzero(np.r_[True, ordered_windows[1:] != ordered_windows[:-1], True])
        for start, stop in zip(cuts[:-1], cuts[1:]):
            selected = window_order[start:stop]
            ordinal = int(ordered_windows[start])
            reference = open_reference(ordinal)
            reference[rows[selected, 7]] = ids[selected]
            reference.flush()
        pending_shard.replace(shard)
        record = {"file": str(shard), "first_locus_id": locus_total, "stop_locus_id": locus_total + len(first), "loci": len(first), "observations": len(rows)}
        c.write_json(shard_receipt, record)
        shard_records.append(record)
        locus_total += len(first)
        row_total += len(rows)
        c.write_json(out / "progress.json", {"stage": "exact_four_neighbor_loci", "leaves": leaf_index + 1, "total_leaves": len(leaves), "observations": row_total, "loci": locus_total, "UTC": c.now()})
    open_reference.cache_clear()
    if row_total != sum(counts.values()):
        raise AssertionError("Observation conservation failed after locus aggregation")
    for ordinal in counts:
        reference = np.load(refs_dir / f"w{ordinal:07d}.npy", mmap_mode="r")
        if np.any(reference < 0):
            raise AssertionError("An observation is missing its exact locus reference")
    result = {"status": "complete", "schema": SCHEMA, "scientific_contract": CONTRACT, "state_schema": state_schema,
              "windows": len(windows), "observations": row_total, "loci": locus_total, "observed_types": len(observed_types),
              "views": {VIEWS[key]: count for key, count in sorted(by_view.items())}, "locus_shards": shard_records,
              "observations_retained": "every actual tuple, view, view-specific relation and window stored losslessly",
              "Q": "not_measured", "primary_host": "primary_context_not_frozen", "footprints": "queryable_reference", "UTC": c.now()}
    c.write_json(out / "complete.json", result)
    return result


class CompactReader:
    """Bounded query adapter; stable public keys reproduce the original oracle."""
    def __init__(self, out):
        self.out = Path(out)
        self.contract = c.read_json(self.out / "contract.json")
        self.summary = c.read_json(self.out / "complete.json")
        self.windows = pq.read_table(self.out / "windows.parquet").to_pylist()
        self.region_keys = {row["region_id"]: row["region_key"] for row in pq.read_table(self.out / "regions.parquet").to_pylist()}
        self.types = {row["type_numeric"]: row for row in pq.read_table(self.out / "types.parquet").to_pylist()}
        self._shard_cache = lru_cache(maxsize=2)(lambda filename: pq.read_table(filename))
        self._shard_starts = np.asarray([shard["first_locus_id"] for shard in self.summary["locus_shards"]], np.int64)

    def decode(self, row, with_keys=True):
        row = dict(row)
        ns = [int(row["a"]), int(row["b"])] + ([] if row["c"] < 0 else [int(row["c"])])
        code = int(row["relation_code"])
        relation_map = []
        for a, b in itertools.combinations(ns, 2):
            relation_map.append([a, b, ("none", "C", "P")[code % 3]])
            code //= 3
        row.update({"region_ids": ns, "relation_map": relation_map, "node_count": len(ns), "view": VIEWS[int(row["view"])], "type_key": self.types[int(row["type_numeric"])]["type_key"]})
        if with_keys:
            task = self.contract["task"]
            task_key = str(task.get("task_id", task.get("task_key", Path(self.contract["graph"]).parent.name)))
            actual_keys = [self.region_keys[node] for node in ns]
            actual_map = [[self.region_keys[a], self.region_keys[b], relation] for a, b, relation in relation_map]
            group_key = _key("group_", [CONTRACT, task_key, str(task.get("arm", "unspecified_arm")), row["view"], actual_keys, actual_map])
            row["group_key"] = group_key
            if "seed_i" in row:
                row["locus_key"] = _key("locus_", [CONTRACT, group_key, [row["seed_i"], row["seed_j"]]])
            if "window_ordinal" in row:
                window_id = self.windows[int(row["window_ordinal"])]["window_id"]
                row["window_id"] = window_id
                row["observation_key"] = _key("observation_", [group_key, window_id])
        return row

    def iter_loci(self, decoded=True, with_keys=True):
        for shard in self.summary["locus_shards"]:
            for batch in pq.ParquetFile(shard["file"]).iter_batches(batch_size=65536):
                for row in batch.to_pylist():
                    yield self.decode(row, with_keys) if decoded else row

    def get_locus(self, locus_id, decoded=True):
        index = int(np.searchsorted(self._shard_starts, locus_id, side="right")) - 1
        if index >= 0:
            shard = self.summary["locus_shards"][index]
            if locus_id < shard["stop_locus_id"]:
                table = self._shard_cache(shard["file"])
                row = table.slice(locus_id - shard["first_locus_id"], 1).to_pylist()[0]
                return self.decode(row) if decoded else row
        raise KeyError(locus_id)

    def iter_window_observations(self, window_ordinal, decoded=True):
        refs = np.load(self.out / "window_locus_refs" / f"w{window_ordinal:07d}.npy", mmap_mode="r")
        for batch in pq.ParquetFile(self.out / "observations" / f"w{window_ordinal:07d}.parquet").iter_batches(batch_size=65536):
            for row in batch.to_pylist():
                row["locus_id"] = int(refs[row["observation_ordinal"]])
                yield self.decode(row) if decoded else row
