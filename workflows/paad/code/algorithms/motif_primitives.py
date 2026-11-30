from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
VIEWS=["C","P","U"]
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
