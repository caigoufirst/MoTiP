"""Complete induced point motifs and exact, factored source-region support.

No SQLite database is opened here. O is read only through its committed
Parquet catalogue. Source support is provenance, never a cell carrier.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

NAMESPACE = "v16_tissue_point_baseline_v1_20260922"
GRAPH_CONTRACT = "radius_224um_point_proximity_v1"
REPRESENTATIVE_CONTRACT = "region_nearest_area_centroid_D_pixel_v1"
SCHEMA = "q_complete_induced_point_motifs_source_union_v1"
SUPPORT_ROLE = "source_region_union"


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def object_key(prefix, value):
    return prefix + hashlib.sha256(json_text(value).encode()).hexdigest()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def write_table(path, rows, schema=None):
    path = Path(path)
    pending = path.with_suffix(".pending.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pending, compression="zstd")
    pending.replace(path)


def write_array(path, array):
    path = Path(path)
    pending = path.with_suffix(".pending.npy")
    with pending.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def shape_for_bits(bits, order):
    count = sum(bits)
    if order == 2:
        return "dyad" if count == 1 else "disconnected"
    return "triangle" if count == 3 else "open_path" if count == 2 else "disconnected"


def roles_for_bits(bits, order):
    degrees = [0] * order
    for (a, b), edge in zip(itertools.combinations(range(order), 2), bits):
        degrees[a] += int(edge)
        degrees[b] += int(edge)
    shape = shape_for_bits(bits, order)
    return (["dyad_endpoint"] * 2 if shape == "dyad" else
            ["triangle_vertex"] * 3 if shape == "triangle" else
            ["path_center" if degree == 2 else "path_endpoint" for degree in degrees])


@lru_cache(maxsize=32768)
def canonical_type(states, edge_bits, state_schema):
    """Canonicalize colors and all pair relations together; never rename S."""
    states, edge_bits = tuple(map(int, states)), tuple(map(int, edge_bits))
    order = len(states)
    if order not in (2, 3) or len(edge_bits) != order * (order - 1) // 2:
        raise ValueError("Only full two/three-node relation matrices are supported")
    if any(s < 0 or s >= 20 for s in states) or any(b not in (0, 1) for b in edge_bits):
        raise ValueError("Frozen G20 colors and binary point relations required")
    pairs = tuple(itertools.combinations(range(order), 2))
    maps = dict(zip(pairs, edge_bits))
    variants = []
    for permutation in itertools.permutations(range(order)):
        colors = tuple(states[i] for i in permutation)
        bits = tuple(maps[tuple(sorted((permutation[a], permutation[b])))] for a, b in pairs)
        variants.append((colors, bits))
    colors, bits = min(variants)
    shape = shape_for_bits(bits, order)
    if shape == "disconnected":
        raise ValueError("Disconnected node sets are not catalogue instances")
    payload = {"namespace": NAMESPACE, "graph_contract": GRAPH_CONTRACT,
               "representative_contract": REPRESENTATIVE_CONTRACT, "radius_um": 224,
               "state_schema": str(state_schema), "node_count": order, "shape": shape,
               "states": list(colors), "roles": roles_for_bits(bits, order),
               "pair_relations": [[a, b, "point_proximity" if edge else "none"]
                                  for (a, b), edge in zip(pairs, bits)]}
    return {"type_key": object_key("qtype_", payload), "node_count": order,
            "shape": shape, "canonical_json": json_text(payload)}


def iter_induced_tuples(node_ids, edge_pairs):
    """Each dyad once; open path by unique center; triangle by minimum ID."""
    ids = sorted(map(int, node_ids))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate node ID")
    adjacency = {node: set() for node in ids}
    pairs = set()
    for a, b in edge_pairs:
        a, b = sorted((int(a), int(b)))
        if a == b or a not in adjacency or b not in adjacency or (a, b) in pairs:
            raise ValueError("Graph is not a simple graph on all registered nodes")
        pairs.add((a, b))
        adjacency[a].add(b)
        adjacency[b].add(a)
    for pair in sorted(pairs):
        yield pair, "dyad"
    for center in ids:
        for a, b in itertools.combinations(sorted(adjacency[center]), 2):
            joined = b in adjacency[a]
            if not joined or center < a and center < b:
                yield tuple(sorted((a, center, b))), "triangle" if joined else "open_path"


