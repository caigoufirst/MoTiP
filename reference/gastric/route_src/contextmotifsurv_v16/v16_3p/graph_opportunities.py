"""P whole-slide physical graph and selection-independent streamed opportunities.

The O adapter below reads only Parquet/NPY/JSON and the frozen packed D.
No SQLite connection, WSI read, or tissue model is used by this module.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.spatial import Delaunay, QhullError

from .runtime import ROOT, RUN_ID, RESULT, now, write_json

WSI_ID = "TCGA-BR-7703-01Z-00-DX1"
CATALOGUE = "v16_3o_fixed_baseline_motif_catalogue_v1"
GRAPH_SCHEMA = "v16_3p_global_delaunay_exact_D_v1"
OPPORTUNITY_SCHEMA = "v16_3p_uncolored_induced_opportunity_v1"
QHULL_OPTIONS = "Qbb Qc Qz Q12"
TOPOLOGIES = ("dyad", "open_path", "triangle")


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic_npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_table(path, table):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


class OAtomOracle:
    """Vectorized exact O half-open D/atom lookup without opening any SQLite.

    Status encoding is complete=0, invalid_support=1, input_unknown=2.
    Atom IDs are nonnegative for complete, -1 outside D, -2 unknown.
    ``query_points`` returns (atom_ids, status_codes); ``query_grid`` takes
    integer absolute 0.5 um grid indices and returns the same pair.
    """

    def __init__(self, task, o_directory):
        from ..v16_3.spatial import PackedSupport

        self.task = dict(task)
        if self.task["wsi_id"] != WSI_ID:
            raise ValueError("P permits only the fixed BR WSI")
        self.directory = Path(o_directory)
        support_directory = self.directory / "support"
        self.factorization = json.loads((support_directory / "factorization.json").read_text())
        complete = json.loads((support_directory / "complete.json").read_text())
        compact = json.loads((self.directory / "compact" / "complete.json").read_text())
        if complete.get("status") != "measured_exact_0p5um" or self.factorization.get("status") != "complete":
            raise ValueError("O support is incomplete")
        if int(self.factorization["support_area_px"]) != 150743585:
            raise ValueError("BR D identity/area differs from the frozen task")
        if int(self.task["n_patches"]) != 3294 or int(self.task["expected_windows"]) != 2009:
            raise ValueError("BR patch/window identity differs from the frozen task")
        self.packed_support = PackedSupport.open(self.task["acquisition_dir"])
        self.packed = self.packed_support.packed
        self.shape = self.packed_support.shape
        raw_origin = np.asarray(self.packed_support.origin) * 2
        if not np.array_equal(raw_origin, raw_origin.astype(np.int64)):
            raise ValueError("D origin is not on the frozen 0.5 um lattice")
        self.origin_px = raw_origin.astype(np.int64)
        self.atoms = pq.read_table(support_directory / "atoms.parquet").to_pandas()
        self.atoms.sort_values("atom_id", inplace=True)
        if not np.array_equal(self.atoms.atom_id, np.arange(len(self.atoms))):
            raise ValueError("O atom IDs are not complete contiguous ordinals")
        if int(self.atoms.area_px.sum()) != 150743585:
            raise ValueError("O atoms do not conserve BR D")
        self.atom_count = len(self.atoms)
        if "input_complete" not in self.atoms:
            raise ValueError("O atom input completeness evidence is absent")
        self.atom_unknown = ~np.asarray(self.atoms["input_complete"], bool)
        self.base_x = int(self.factorization["base_x"])
        self.base_y = int(self.factorization["base_y"])
        self.step = int(self.factorization["cell_step_px"])
        self.patch_frame = pd.read_parquet(self.task["parent_patch_mapping"])
        if len(self.patch_frame) != 3294 or self.patch_frame.patch_id.duplicated().any():
            raise ValueError("BR parent patch coverage is incomplete")
        atom_lookup = {(int(r.region_id), int(r.cell_i), int(r.cell_j)): int(r.atom_id)
                       for r in self.atoms.itertuples(index=False)}
        self.parent_grid = np.full(tuple(v // 224 for v in self.shape), -2, np.int32)
        self.atom_grid = np.full(self.parent_grid.shape, -2, np.int32)
        ox, oy = map(int, self.origin_px)
        for row in self.patch_frame.itertuples(index=False):
            rr, cc, rid = int(row.global_grid_row), int(row.global_grid_column), int(row.region_id)
            x, y = ox + 224 * cc, oy + 224 * rr
            i, j = (x - self.base_x) // self.step, (y - self.base_y) // self.step
            if ((x + 223 - self.base_x) // self.step, (y + 223 - self.base_y) // self.step) != (i, j):
                raise ValueError("O atom boundaries must align with complete organization patches")
            self.parent_grid[rr, cc] = rid
            self.atom_grid[rr, cc] = atom_lookup.get((rid, i, j), -2)
        windows = pq.read_table(self.directory / "compact" / "windows.parquet").to_pandas()
        if len(windows) != 2009 or not windows.status.eq("complete").all():
            raise ValueError("O BR catalogue window input is incomplete")
        window_set = set(zip(windows.i.astype(int), windows.j.astype(int)))
        for atom in self.atoms.itertuples(index=False):
            i, j = int(atom.cell_i), int(atom.cell_j)
            if any((x, y) not in window_set for x in (i - 1, i) for y in (j - 1, j)):
                self.atom_unknown[int(atom.atom_id)] = True
        self.source_identity = {
            "catalogue_version": CATALOGUE, "wsi_id": WSI_ID,
            "D_pixels": 150743585, "atoms": self.atom_count,
            "packed_D_path": str(self.packed_support.directory),
            "parent_mapping": str(self.task["parent_patch_mapping"]),
            "factorization_sha256": file_sha256(support_directory / "factorization.json"),
            "atoms_sha256": file_sha256(support_directory / "atoms.parquet"),
            "parent_mapping_sha256": file_sha256(self.task["parent_patch_mapping"]),
            "O_complete_status": complete["status"], "compact_status": compact.get("status"),
            "unknown_atoms": int(self.atom_unknown.sum()), "SQLite_opened": False,
        }

    @classmethod
    def from_br(cls):
        tasks = pd.read_csv(ROOT / "manifests" / CATALOGUE / "tasks_3.tsv", sep="\t", keep_default_na=False)
        selected = tasks[tasks.wsi_id.eq(WSI_ID)]
        if len(selected) != 1:
            raise ValueError("BR is not uniquely registered in O")
        task = selected.iloc[0].to_dict()
        return cls(task, ROOT / "results" / CATALOGUE / "configurations" / task["task_id"])

    def query_grid(self, x_px, y_px):
        x, y = np.broadcast_arrays(np.asarray(x_px, np.int64), np.asarray(y_px, np.int64))
        result = np.full(x.shape, -1, np.int32)
        status = np.ones(x.shape, np.uint8)
        rx, ry = x - self.origin_px[0], y - self.origin_px[1]
        inside = (rx >= 0) & (ry >= 0) & (rx < self.shape[1]) & (ry < self.shape[0])
        flat = np.flatnonzero(inside)
        xx, yy = rx.ravel()[flat], ry.ravel()[flat]
        is_D = ((self.packed[yy, xx // 8] >> (xx % 8)) & 1).astype(bool)
        flat = flat[is_D]
        xx, yy = xx[is_D], yy[is_D]
        ids = self.atom_grid[yy // 224, xx // 224]
        known = ids >= 0
        known[known] &= ~self.atom_unknown[ids[known]]
        result.ravel()[flat] = np.where(known, ids, -2)
        status.ravel()[flat] = np.where(known, 0, 2)
        return result, status

    def query_points(self, x_um, y_um):
        x, y = np.broadcast_arrays(np.asarray(x_um, np.float64), np.asarray(y_um, np.float64))
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("finite physical coordinates are required")
        return self.query_grid(np.floor(x * 2).astype(np.int64), np.floor(y * 2).astype(np.int64))

    def contains_grid(self, x_px, y_px):
        return self.query_grid(x_px, y_px)[1] == 0

    def contains_points(self, x_um, y_um):
        return self.query_points(x_um, y_um)[1] == 0


def _fraction_intervals(p, q):
    """Exact dyadic-coordinate fallback for coincident/nearly coincident cuts."""
    x0, y0 = (Fraction(float(v)) * 2 for v in p)
    x1, y1 = (Fraction(float(v)) * 2 for v in q)
    dx, dy = x1 - x0, y1 - y0
    cuts = {Fraction(0), Fraction(1)}
    for a, b, delta in ((x0, x1, dx), (y0, y1, dy)):
        if delta:
            lower, upper = min(a, b), max(a, b)
            for grid in range(math.floor(lower) + 1, math.ceil(upper)):
                cuts.add((grid - a) / delta)
    cuts = sorted(cuts)
    xx, yy = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = (a + b) / 2
        xx.append(math.floor(x0 + mid * dx))
        yy.append(math.floor(y0 + mid * dy))
    return cuts, np.asarray(xx, np.int64), np.asarray(yy, np.int64)


def segment_grid_intervals(p, q):
    """All positive-length half-open grid intervals, with exact tie fallback.

    Floating arithmetic handles well-separated intersections. A proximity test
    only chooses exact rational arithmetic; it never accepts an edge or merges
    positive intervals. This preserves isolated corner touches and floor
    ownership for a segment lying exactly on a grid line.
    """
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    if p.shape != (2,) or q.shape != (2,) or not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ValueError("a finite two-dimensional segment is required")
    start, stop = p * 2, q * 2
    delta = stop - start
    if np.array_equal(start, stop):
        return np.asarray([0., 1.]), np.floor(start[:1]).astype(np.int64), np.floor(start[1:]).astype(np.int64), "zero_length"
    parts = [np.asarray([0., 1.])]
    for axis in range(2):
        if delta[axis]:
            low, high = sorted((start[axis], stop[axis]))
            grid = np.arange(math.floor(low) + 1, math.ceil(high), dtype=np.float64)
            parts.append((grid - start[axis]) / delta[axis])
    cuts = np.sort(np.concatenate(parts))
    diffs = np.diff(cuts)
    use_exact = bool(np.any(diffs <= 32 * np.finfo(np.float64).eps))
    mid = (cuts[:-1] + cuts[1:]) / 2
    points = start[None, :] + mid[:, None] * delta[None, :]
    for axis in range(2):
        if delta[axis]:
            uncertainty = 32 * np.finfo(np.float64).eps * np.maximum(1., np.abs(points[:, axis]))
            use_exact |= bool(np.any(np.abs(points[:, axis] - np.rint(points[:, axis])) <= uncertainty))
    if use_exact:
        exact_cuts, xx, yy = _fraction_intervals(p, q)
        return exact_cuts, xx, yy, "exact_dyadic_fallback"
    return cuts, np.floor(points[:, 0]).astype(np.int64), np.floor(points[:, 1]).astype(np.int64), "grid_intersections"


def exact_D_path(p, q, oracle):
    """Return every background/unknown interval and endpoint qualification."""
    cuts, xx, yy, mode = segment_grid_intervals(p, q)
    _, statuses = oracle.query_grid(xx, yy)
    endpoint_atom, endpoint_status = oracle.query_points([p[0], q[0]], [p[1], q[1]])
    witnesses = []
    if mode != "zero_length":
        for index in np.flatnonzero(statuses != 0):
            witnesses.append({"interval_index": int(index), "t0": float(cuts[index]),
                              "t1": float(cuts[index + 1]), "x_px": int(xx[index]), "y_px": int(yy[index]),
                              "reason": "invalid_support" if statuses[index] == 1 else "input_unknown",
                              "t0_exact": str(cuts[index]) if mode == "exact_dyadic_fallback" else None,
                              "t1_exact": str(cuts[index + 1]) if mode == "exact_dyadic_fallback" else None})
    for side in np.flatnonzero(endpoint_status != 0):
        witnesses.append({"interval_index": -1 - int(side), "t0": float(side), "t1": float(side),
                          "x_px": math.floor(float((p, q)[side][0]) * 2),
                          "y_px": math.floor(float((p, q)[side][1]) * 2),
                          "reason": "endpoint_invalid_support" if endpoint_status[side] == 1 else "endpoint_input_unknown",
                          "t0_exact": None, "t1_exact": None})
    unknown = bool(np.any(statuses == 2) or np.any(endpoint_status == 2))
    passed = not witnesses
    return {"path_pass": passed, "path_status": "complete" if passed else ("input_unknown" if unknown else "invalid_support"),
            "interval_count": 0 if mode == "zero_length" else len(xx),
            "bg_interval_count": int(np.count_nonzero(statuses == 1)) if mode != "zero_length" else 0,
            "unknown_interval_count": int(np.count_nonzero(statuses == 2)) if mode != "zero_length" else 0,
            "arithmetic": mode, "endpoint_atom_ids": endpoint_atom.tolist(), "witnesses": witnesses}


def _all_collinear_exact(points):
    if len(points) < 3:
        return True
    # A conservative long-double quick rejection; a near-zero result is never
    # called collinear until all determinants vanish on exact float rationals.
    p = points.astype(np.longdouble)
    delta = p[-1] - p[0]
    rel = p - p[0]
    cross = rel[:, 0] * delta[1] - rel[:, 1] * delta[0]
    scale = np.abs(rel[:, 0] * delta[1]) + np.abs(rel[:, 1] * delta[0])
    if np.any(np.abs(cross) > 32 * np.finfo(np.longdouble).eps * np.maximum(scale, 1)):
        return False
    x, y = (Fraction(float(v)) for v in points[0])
    dx, dy = (Fraction(float(points[-1, k])) - (x, y)[k] for k in range(2))
    return all((Fraction(float(a)) - x) * dy == (Fraction(float(b)) - y) * dx for a, b in points)


def _incircle_exact(a, b, c, d):
    rows = []
    d = [Fraction(float(v)) for v in d]
    for point in (a, b, c):
        x, y = (Fraction(float(point[k])) - d[k] for k in range(2))
        rows.append((x, y, x * x + y * y))
    p, q, r = rows
    return (p[0] * (q[1] * r[2] - q[2] * r[1])
            - p[1] * (q[0] * r[2] - q[2] * r[0])
            + p[2] * (q[0] * r[1] - q[1] * r[0]))


def cocircular_diagnostics(points, simplices, neighbors):
    """Inspect all neighboring simplex pairs; exactly verify numeric ties."""
    rows = []
    checked, uncertain = 0, 0
    for start in range(0, len(simplices), 65536):
        stop = min(start + 65536, len(simplices))
        current = np.repeat(np.arange(start, stop), 3)
        opposite = neighbors[start:stop].reshape(-1)
        good = opposite > current
        current, opposite = current[good], opposite[good]
        if not len(current):
            continue
        tri = simplices[current]
        other = simplices[opposite]
        outsider_mask = ~np.any(other[:, :, None] == tri[:, None, :], axis=2)
        if not np.all(outsider_mask.sum(axis=1) == 1):
            raise ValueError("invalid Delaunay neighbor incidence")
        outsider = other[outsider_mask]
        v = points[tri].astype(np.longdouble) - points[outsider, None, :].astype(np.longdouble)
        a, b = v[:, :, 0], v[:, :, 1]
        z = a * a + b * b
        terms = np.stack((a[:, 0] * b[:, 1] * z[:, 2], -a[:, 0] * z[:, 1] * b[:, 2],
                          -b[:, 0] * a[:, 1] * z[:, 2], b[:, 0] * z[:, 1] * a[:, 2],
                          z[:, 0] * a[:, 1] * b[:, 2], -z[:, 0] * b[:, 1] * a[:, 2]), axis=1)
        determinant = terms.sum(axis=1)
        bound = np.maximum(1, np.abs(terms).sum(axis=1)) * 128 * np.finfo(np.longdouble).eps
        candidates = np.flatnonzero(np.abs(determinant) <= bound)
        checked += len(current)
        uncertain += len(candidates)
        for i in candidates:
            ids = sorted(map(int, [*tri[i], outsider[i]]))
            exact_zero = _incircle_exact(*points[ids]) == 0
            rows.append({"simplex_a": int(current[i]), "simplex_b": int(opposite[i]),
                         "cells": ids, "exact_cocircular": exact_zero,
                         "determinant_longdouble": str(determinant[i])})
    return rows, {"neighbor_pairs_checked": checked, "near_zero_exact_checked": uncertain,
                  "exact_cocircular_pairs": sum(r["exact_cocircular"] for r in rows),
                  "diagnostic_role": "reported only; no point perturbation or topology replacement"}


@lru_cache(maxsize=1)
def _qhull_library_identity():
    import scipy.spatial._qhull as qhull
    path = Path(qhull.__file__)
    data = path.read_bytes()
    matches = sorted({x.decode("ascii") for x in re.findall(rb"(?:Qhull [0-9]{4}\.[0-9]+(?:\.[0-9]+)?|qhull_r [0-9.]+)[^\x00\n]{0,64}", data)})
    return {"scipy": scipy.__version__, "qhull_extension": str(path),
            "qhull_extension_sha256": hashlib.sha256(data).hexdigest(), "embedded_qhull_versions": matches}


def delaunay_candidates(points, output_dir):
    """Exactly one global call for nondegenerate points; persisted recovery."""
    out = Path(output_dir)
    points = np.asarray(points, np.float64)
    points_digest = hashlib.sha256(points.tobytes()).hexdigest()
    cache = out / "triangulation_complete.json"
    if cache.exists():
        receipt = json.loads(cache.read_text())
        if receipt["points_sha256"] != points_digest or receipt["qhull_options"] != QHULL_OPTIONS:
            raise ValueError("triangulation resume input/configuration differs")
        if file_sha256(out / "delaunay_candidates.npy") != receipt["candidate_sha256"]:
            raise ValueError("saved global triangulation is corrupt")
        return np.load(out / "delaunay_candidates.npy", mmap_mode="r"), receipt
    out.mkdir(parents=True, exist_ok=True)
    count = len(points)
    if count > 1:
        _, inverse, frequencies = np.unique(points, axis=0, return_inverse=True, return_counts=True)
        duplicates = np.flatnonzero(frequencies[inverse] > 1)
        if len(duplicates):
            write_json(out / "duplicate_coordinates_failure.json", {"status": "failed", "cell_indices": duplicates,
                       "points": points[duplicates], "action": "stop; do not merge, drop, or jitter", "UTC": now()})
            raise ValueError("distinct qualified representatives have duplicate coordinates")
    receipt = {"schema": GRAPH_SCHEMA, "points_sha256": points_digest, "node_count": count,
               "qhull_options": QHULL_OPTIONS, "library": _qhull_library_identity(),
               "input_order": "cell_id UTF-8 byte lexicographic", "UTC": now(),
               "coplanar_count": 0, "omitted_count": 0, "global_delaunay_calls": 0}
    if count < 2:
        candidates = np.empty((0, 2), np.int64)
        receipt["construction"] = "zero_or_one_node_empty_edges"
    elif count == 2 or _all_collinear_exact(points):
        axis = int(np.argmax(np.ptp(points, axis=0)))
        order = np.lexsort((points[:, 1 - axis], points[:, axis]))
        candidates = np.sort(np.column_stack((order[:-1], order[1:])), axis=1)
        receipt.update(construction="exact_all_collinear_adjacent_in_line_order", collinear_axis=axis,
                       exact_collinear_verified=True)
    else:
        try:
            triangulation = Delaunay(points, qhull_options=QHULL_OPTIONS)
        except QhullError as error:
            write_json(out / "qhull_failure.json", {**receipt, "status": "failed", "error": str(error),
                       "reason": "noncollinear_Qhull_error_not_reclassified", "UTC": now()})
            raise
        receipt.update(construction="single_whole_BR_Delaunay", global_delaunay_calls=1)
        simplices = np.asarray(triangulation.simplices, np.int64)
        neighbors = np.asarray(triangulation.neighbors, np.int64)
        omitted = np.setdiff1d(np.arange(count), np.unique(simplices))
        coplanar = np.asarray(triangulation.coplanar, np.int64)
        for name, value in (("simplices", simplices), ("neighbors", neighbors), ("coplanar", coplanar), ("omitted", omitted)):
            atomic_npy(out / ("triangulation_" + name + ".npy"), value)
        receipt.update(coplanar_count=len(coplanar), omitted_count=len(omitted), simplex_count=len(simplices))
        if len(omitted):
            write_json(out / "omitted_nodes_failure.json", {**receipt, "status": "failed", "omitted": omitted})
            raise ValueError("global Delaunay omitted qualified nodes")
        co_rows, co_summary = cocircular_diagnostics(points, simplices, neighbors)
        write_json(out / "cocircular_diagnostics.json", {"summary": co_summary, "pairs": co_rows})
        receipt["cocircular"] = co_summary
        candidates = np.sort(np.concatenate((simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [1, 2]])), axis=1)
        candidates = np.unique(candidates, axis=0)
    if len(candidates):
        candidates = candidates[np.lexsort((candidates[:, 1], candidates[:, 0]))]
    atomic_npy(out / "delaunay_candidates.npy", candidates)
    receipt.update(status="complete", candidate_count=len(candidates),
                   candidate_sha256=file_sha256(out / "delaunay_candidates.npy"))
    write_json(cache, receipt)
    return candidates, receipt


def adjacency_csr(node_count, edges):
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    if len(edges):
        directed = np.concatenate((edges, edges[:, ::-1]))
        directed = directed[np.lexsort((directed[:, 1], directed[:, 0]))]
        counts = np.bincount(directed[:, 0], minlength=node_count)
        indices = directed[:, 1].astype(np.int64)
    else:
        counts, indices = np.zeros(node_count, np.int64), np.empty(0, np.int64)
    return np.r_[0, np.cumsum(counts, dtype=np.int64)], indices


EDGE_SCHEMA = pa.schema([
    ("candidate_id", pa.int64()), ("a", pa.int64()), ("b", pa.int64()),
    ("distance_sq_um2", pa.float64()), ("length_pass", pa.bool_()),
    ("path_pass", pa.bool_()), ("accepted", pa.bool_()), ("path_status", pa.string()),
    ("interval_count", pa.int64()), ("bg_interval_count", pa.int64()),
    ("unknown_interval_count", pa.int64()), ("arithmetic", pa.string())])
WITNESS_SCHEMA = pa.schema([
    ("candidate_id", pa.int64()), ("interval_index", pa.int64()),
    ("t0", pa.float64()), ("t1", pa.float64()), ("x_px", pa.int64()), ("y_px", pa.int64()),
    ("reason", pa.string()), ("t0_exact", pa.string()), ("t1_exact", pa.string())])


def build_graph(nodes_path, output_dir, qualification_receipt, oracle=None, edge_shard_size=8192):
    """Freeze every qualified node, globally triangulate, and check every edge."""
    oracle = OAtomOracle.from_br() if oracle is None else oracle
    out, nodes_path = Path(output_dir), Path(nodes_path)
    out.mkdir(parents=True, exist_ok=True)
    qualification = json.loads(Path(qualification_receipt).read_text()) if isinstance(qualification_receipt, (str, Path)) else dict(qualification_receipt)
    for key in ("D_coverage_complete", "raw_detection_complete", "deduplication_complete", "node_qualification_complete"):
        if qualification.get(key) is not True:
            raise ValueError("real graph requires completed upstream evidence: " + key)
    source_hash = file_sha256(nodes_path)
    if qualification.get("nodes_sha256") != source_hash:
        raise ValueError("node qualification receipt does not bind the exact source table")
    frame = pq.read_table(nodes_path).to_pandas()
    required = {"cell_id", "x_um", "y_um", "raw_type", "representative_raw_id"}
    if not required <= set(frame):
        raise ValueError("qualified node table lacks required identity/geometry columns")
    if (frame.cell_id.isna().any() or frame.cell_id.duplicated().any()
            or frame.representative_raw_id.isna().any() or frame.representative_raw_id.duplicated().any()
            or not frame.raw_type.isin([1, 2, 3, 5]).all()):
        raise ValueError("node identity or frozen parent qualification is invalid")
    source_ids = frame.cell_id.astype(str).tolist()
    order = sorted(range(len(frame)), key=lambda i: source_ids[i].encode("utf-8"))
    frame = frame.iloc[order].reset_index(drop=True)
    frame["cell_index"] = np.arange(len(frame), dtype=np.int64)
    points = frame[["x_um", "y_um"]].to_numpy(np.float64)
    atom_ids, statuses = oracle.query_points(points[:, 0], points[:, 1])
    if np.any(statuses != 0):
        atomic_table(out / "invalid_nodes.parquet", pa.Table.from_pandas(frame.loc[statuses != 0], preserve_index=False))
        raise ValueError("qualified nodes include D-outside or unknown points")
    frame["D_atom_id"] = atom_ids
    metadata = {"schema": GRAPH_SCHEMA, "namespace": RUN_ID, "wsi_id": WSI_ID,
                "source_nodes_sha256": source_hash, "qualification_sha256": stable_hash(qualification),
                "oracle": oracle.source_identity, "edge_maximum_squared_um2": 2500,
                "path_rule": "all positive grid intersection intervals by half-open midpoint plus endpoints; floor on grid lines",
                "qhull_options": QHULL_OPTIONS, "library": _qhull_library_identity(),
                "implementation_sha256": file_sha256(__file__),
                "input_order": "UTF-8 byte lexicographic cell_id", "edge_shard_size": edge_shard_size}
    graph_version = "graph_" + stable_hash(metadata)
    if (out / "complete.json").exists():
        complete = json.loads((out / "complete.json").read_text())
        if complete["graph_version"] != graph_version:
            raise ValueError("completed graph cannot be resumed with changed inputs/configuration")
        for name, key in (("nodes.parquet", "node_table_sha256"), ("edges.npy", "edges_sha256"),
                          ("csr_indptr.npy", "csr_indptr_sha256"), ("csr_indices.npy", "csr_indices_sha256")):
            if file_sha256(out / name) != complete[key]:
                raise ValueError("completed graph artifact is corrupt: " + name)
        return complete
    input_lock = dict(metadata, graph_version=graph_version)
    if (out / "input_lock.json").exists():
        if json.loads((out / "input_lock.json").read_text()) != input_lock:
            raise ValueError("graph recovery changes frozen input/configuration")
    else:
        write_json(out / "input_lock.json", input_lock)
    atomic_table(out / "nodes.parquet", pa.Table.from_pandas(frame, preserve_index=False))
    candidates, triangulation = delaunay_candidates(points, out)
    edge_dir = out / "edge_shards"
    edge_dir.mkdir(exist_ok=True)
    accepted_parts, totals = [], Counter()
    for start in range(0, len(candidates), edge_shard_size):
        end = min(start + edge_shard_size, len(candidates))
        name = f"e{start:09d}_{end:09d}"
        complete_path = edge_dir / (name + ".complete.json")
        edge_path, witness_path = edge_dir / (name + ".parquet"), edge_dir / (name + ".witness.parquet")
        if complete_path.exists():
            receipt = json.loads(complete_path.read_text())
            if receipt["graph_version"] != graph_version or receipt["edge_sha256"] != file_sha256(edge_path) or receipt["witness_sha256"] != file_sha256(witness_path):
                raise ValueError("edge shard resume identity/corruption error")
            batch = pq.read_table(edge_path, columns=["a", "b", "accepted"]).to_pandas()
            accepted_parts.append(batch.loc[batch.accepted, ["a", "b"]].to_numpy(np.int64))
            totals.update(receipt["totals"])
            continue
        rows, witnesses, shard_totals = [], [], Counter()
        for ci in range(start, end):
            a, b = map(int, candidates[ci])
            delta = points[a] - points[b]
            distance_sq = float(delta[0] * delta[0] + delta[1] * delta[1])
            path = exact_D_path(points[a], points[b], oracle)
            row = {"candidate_id": ci, "a": a, "b": b, "distance_sq_um2": distance_sq,
                   "length_pass": distance_sq <= 2500., "accepted": distance_sq <= 2500. and path["path_pass"],
                   **{key: path[key] for key in ("path_pass", "path_status", "interval_count", "bg_interval_count", "unknown_interval_count", "arithmetic")}}
            rows.append(row)
            witnesses.extend(dict(item, candidate_id=ci) for item in path["witnesses"])
            shard_totals.update(candidates=1, accepted=int(row["accepted"]), length_rejected=int(not row["length_pass"]),
                                path_rejected=int(not row["path_pass"]), invalid_path=int(path["path_status"] == "invalid_support"),
                                unknown_path=int(path["path_status"] == "input_unknown"), path_intervals=path["interval_count"],
                                background_intervals=path["bg_interval_count"], rational_fallback=int(path["arithmetic"] == "exact_dyadic_fallback"))
        atomic_table(edge_path, pa.Table.from_pylist(rows, schema=EDGE_SCHEMA))
        atomic_table(witness_path, pa.Table.from_pylist(witnesses, schema=WITNESS_SCHEMA))
        accepted_parts.append(np.asarray([[r["a"], r["b"]] for r in rows if r["accepted"]], np.int64).reshape(-1, 2))
        receipt = {"status": "complete", "graph_version": graph_version, "start": start, "end": end,
                   "totals": dict(shard_totals), "edge_sha256": file_sha256(edge_path),
                   "witness_sha256": file_sha256(witness_path), "UTC": now()}
        write_json(complete_path, receipt)
        totals.update(shard_totals)
        print(json.dumps({"stage": "edge_paths", "done": end, "total": len(candidates), "accepted": totals["accepted"], "UTC": now()}), flush=True)
    edges = np.concatenate(accepted_parts) if accepted_parts else np.empty((0, 2), np.int64)
    indptr, indices = adjacency_csr(len(frame), edges)
    for name, values in (("edges", edges), ("csr_indptr", indptr), ("csr_indices", indices)):
        atomic_npy(out / (name + ".npy"), values)
    isolated = np.flatnonzero(np.diff(indptr) == 0)
    atomic_table(out / "isolated_nodes.parquet", pa.Table.from_pandas(frame.iloc[isolated], preserve_index=False))
    # Concatenate through Arrow batches; no full edge/witness table is collected.
    for suffix, destination, schema in ((".parquet", "candidate_edges.parquet", EDGE_SCHEMA),
                                        (".witness.parquet", "background_intervals.parquet", WITNESS_SCHEMA)):
        temporary = out / (destination + ".tmp")
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for start in range(0, len(candidates), edge_shard_size):
                end = min(start + edge_shard_size, len(candidates))
                path = edge_dir / (f"e{start:09d}_{end:09d}" + suffix)
                for batch in pq.ParquetFile(path).iter_batches(batch_size=65536):
                    writer.write_batch(batch)
        temporary.replace(out / destination)
    complete = {"schema": GRAPH_SCHEMA, "status": "complete", "graph_version": graph_version,
                "wsi_id": WSI_ID, "catalogue_version": CATALOGUE, "node_count": len(frame),
                "edge_count": len(edges), "isolated_node_count": len(isolated), "totals": dict(totals),
                "triangulation": triangulation, "upstream_qualification": qualification,
                "node_table_sha256": file_sha256(out / "nodes.parquet"), "edges_sha256": file_sha256(out / "edges.npy"),
                "csr_indptr_sha256": file_sha256(out / "csr_indptr.npy"),
                "csr_indices_sha256": file_sha256(out / "csr_indices.npy"),
                "UTC": now(), "O": None, "F": None, "color_reason": "cell_dictionary_not_frozen"}
    if totals["unknown_path"]:
        write_json(out / "graph_input_unknown.json", dict(complete, status="input_unknown"))
        raise ValueError("unknown candidate-edge support prevents complete graph")
    write_json(out / "complete.json", complete)
    return complete


def iter_topology_indices(indptr, indices, start=0, end=None):
    """Unique induced connected sets, assigned to deterministic center ranges.

    A dyad belongs to its lesser endpoint. An open path belongs to its unique
    degree-two center. A triangle belongs to its least vertex. Within a center
    all neighbors/pairs are ascending. This iterator never stores all sets.
    """
    count = len(indptr) - 1
    end = count if end is None else end
    if not 0 <= start <= end <= count:
        raise ValueError("invalid deterministic center range")
    for center in range(start, end):
        neighbors = indices[indptr[center]:indptr[center + 1]]
        for other in neighbors:
            if other > center:
                yield "dyad", (center, int(other)), center
        for ia in range(len(neighbors)):
            a = int(neighbors[ia])
            adjacent_to_a = indices[indptr[a]:indptr[a + 1]]
            for ib in range(ia + 1, len(neighbors)):
                b = int(neighbors[ib])
                position = int(np.searchsorted(adjacent_to_a, b))
                closed = position < len(adjacent_to_a) and adjacent_to_a[position] == b
                if closed:
                    if center < a:  # a < b by CSR order
                        yield "triangle", (center, a, b), center
                else:
                    yield "open_path", tuple(sorted((a, center, b))), center


OP_SCHEMA = pa.schema([
    ("opportunity_id", pa.string()), ("cell_topology", pa.string()),
    ("a", pa.int64()), ("b", pa.int64()), ("c", pa.int64()),
    ("cell_ids", pa.list_(pa.string())), ("enumeration_center", pa.int64()),
    ("center_x_um", pa.float64()), ("center_y_um", pa.float64()),
    ("atom_id", pa.int32()), ("support_status", pa.string()),
    ("graph_version", pa.string()), ("catalogue_version", pa.string()), ("wsi_id", pa.string())])
Q_SCHEMA = pa.schema([
    ("atom_id", pa.int32()), ("cell_topology", pa.string()), ("q_atom", pa.int64()),
    ("graph_version", pa.string()), ("catalogue_version", pa.string()), ("wsi_id", pa.string())])


def _flush_opportunities(writer, pending, cell_ids, points, oracle, graph_version, q_counts, totals, examples):
    if not pending:
        return
    centers = np.empty((len(pending), 2), np.float64)
    for i, (_, members, _) in enumerate(pending):
        centers[i] = points[np.asarray(members)].mean(axis=0, dtype=np.float64)
    atoms, statuses = oracle.query_points(centers[:, 0], centers[:, 1])
    rows = []
    for i, (topology, members, center) in enumerate(pending):
        topo_index = TOPOLOGIES.index(topology)
        status = ("complete", "invalid_support", "input_unknown")[statuses[i]]
        ids = [cell_ids[j] for j in members]
        row = {"opportunity_id": "opp_" + stable_hash([graph_version, topology, ids]),
               "cell_topology": topology, "a": members[0], "b": members[1], "c": members[2] if len(members) == 3 else -1,
               "cell_ids": ids, "enumeration_center": center, "center_x_um": float(centers[i, 0]),
               "center_y_um": float(centers[i, 1]), "atom_id": int(atoms[i]), "support_status": status,
               "graph_version": graph_version, "catalogue_version": CATALOGUE, "wsi_id": WSI_ID}
        rows.append(row)
        totals[topo_index, 0] += 1
        totals[topo_index, 1 + int(statuses[i])] += 1
        if statuses[i] == 0:
            q_counts[int(atoms[i]), topo_index] += 1
        # Stable-ID minima for fixed technical visualizations; no result ranking.
        for key in (topology, "support_" + status):
            if key not in examples or row["opportunity_id"] < examples[key]["opportunity_id"]:
                examples[key] = row
    writer.write_table(pa.Table.from_pylist(rows, schema=OP_SCHEMA))
    pending.clear()


def _totals_dict(totals):
    keys = ("total", "valid_atom", "invalid_support", "input_unknown")
    return {topo: {key: int(totals[i, j]) for j, key in enumerate(keys)}
            for i, topo in enumerate(TOPOLOGIES)}


def enumerate_opportunities(graph_dir, output_dir, oracle=None, shard_nodes=4096, batch_rows=65536,
                            *, _fixture_interrupt_after_shards=None):
    """Stream all opportunities with atomic center shards and integer resume.

    ``_fixture_interrupt_after_shards`` only exists for synthetic recovery
    verification. Production cannot set it via an environment variable.
    """
    if shard_nodes <= 0 or batch_rows <= 0:
        raise ValueError("positive engineering shard dimensions required")
    oracle = OAtomOracle.from_br() if oracle is None else oracle
    graph_dir, out = Path(graph_dir), Path(output_dir)
    graph_complete = json.loads((graph_dir / "complete.json").read_text())
    if graph_complete.get("status") != "complete":
        raise ValueError("opportunities require a completed frozen graph")
    if file_sha256(graph_dir / "nodes.parquet") != graph_complete["node_table_sha256"] or file_sha256(graph_dir / "edges.npy") != graph_complete["edges_sha256"]:
        raise ValueError("graph node/edge file differs from completion receipt")
    for array_name in ("csr_indptr", "csr_indices"):
        if array_name + "_sha256" in graph_complete and file_sha256(graph_dir / (array_name + ".npy")) != graph_complete[array_name + "_sha256"]:
            raise ValueError("graph adjacency differs from completion receipt")
    graph_version = graph_complete["graph_version"]
    nodes = pq.read_table(graph_dir / "nodes.parquet", columns=["cell_index", "cell_id", "x_um", "y_um"]).to_pandas()
    if not np.array_equal(nodes.cell_index, np.arange(len(nodes))):
        raise ValueError("frozen graph node ordinal order differs")
    cell_ids = nodes.cell_id.astype(str).tolist()
    points = nodes[["x_um", "y_um"]].to_numpy(np.float64)
    indptr = np.load(graph_dir / "csr_indptr.npy", mmap_mode="r")
    indices = np.load(graph_dir / "csr_indices.npy", mmap_mode="r")
    if len(indptr) != len(nodes) + 1 or indptr[-1] != len(indices):
        raise ValueError("graph adjacency CSR is incomplete")
    out.mkdir(parents=True, exist_ok=True)
    lock = {"schema": OPPORTUNITY_SCHEMA, "namespace": RUN_ID, "graph_version": graph_version,
            "catalogue_version": CATALOGUE, "wsi_id": WSI_ID, "shard_nodes": shard_nodes, "batch_rows": batch_rows,
            "node_count": len(nodes), "atom_count": oracle.atom_count,
            "enumeration_rule": "dyad lesser endpoint; path unique center; triangle least vertex",
            "barycenter_rule": "arithmetic mean of sorted member centroids; no snapping",
            "oracle": oracle.source_identity}
    lock_id = stable_hash(lock)
    if (out / "input_lock.json").exists():
        old_lock = json.loads((out / "input_lock.json").read_text())
        if old_lock != lock:
            raise ValueError("opportunity recovery changes frozen inputs/configuration")
    else:
        write_json(out / "input_lock.json", lock)
    if (out / "complete.json").exists():
        receipt = json.loads((out / "complete.json").read_text())
        if receipt.get("input_lock_sha256") != lock_id:
            raise ValueError("opportunity completion input mismatch")
        if file_sha256(out / "q_atom.parquet") != receipt["q_atom_sha256"]:
            raise ValueError("completed atom count table is corrupt")
        for shard in receipt["shards"]:
            for suffix, key in ((".parquet", "sha256"), (".q_atom.npy", "q_atom_sha256")):
                if file_sha256(out / "shards" / (shard["name"] + suffix)) != shard[key]:
                    raise ValueError("completed opportunity shard is corrupt")
        return receipt
    shard_dir = out / "shards"
    shard_dir.mkdir(exist_ok=True)
    counts = np.zeros((oracle.atom_count, 3), np.int64)
    totals = np.zeros((3, 4), np.int64)
    examples, receipts = {}, []
    newly_done = 0
    for start in range(0, len(nodes), shard_nodes):
        end = min(start + shard_nodes, len(nodes))
        name = f"s{start:09d}_{end:09d}"
        receipt_path = shard_dir / (name + ".complete.json")
        shard_path, count_path = shard_dir / (name + ".parquet"), shard_dir / (name + ".q_atom.npy")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if (receipt["input_lock_sha256"] != lock_id or receipt["sha256"] != file_sha256(shard_path)
                    or receipt["q_atom_sha256"] != file_sha256(count_path)):
                raise ValueError("opportunity shard changed/corrupt at resume")
            shard_counts = np.load(count_path, allow_pickle=False)
            shard_totals = np.asarray(receipt["totals_array"], np.int64)
        else:
            started = time.monotonic()
            temporary = shard_path.with_name(shard_path.name + ".tmp")
            shard_counts = np.zeros_like(counts)
            shard_totals = np.zeros_like(totals)
            shard_examples, pending = {}, []
            with pq.ParquetWriter(temporary, OP_SCHEMA, compression="zstd") as writer:
                for opportunity in iter_topology_indices(indptr, indices, start, end):
                    pending.append(opportunity)
                    if len(pending) >= batch_rows:
                        _flush_opportunities(writer, pending, cell_ids, points, oracle, graph_version,
                                             shard_counts, shard_totals, shard_examples)
                _flush_opportunities(writer, pending, cell_ids, points, oracle, graph_version,
                                     shard_counts, shard_totals, shard_examples)
            temporary.replace(shard_path)
            atomic_npy(count_path, shard_counts)
            receipt = {"schema": OPPORTUNITY_SCHEMA, "status": "complete", "start": start, "end": end,
                       "input_lock_sha256": lock_id, "graph_version": graph_version,
                       "sha256": file_sha256(shard_path), "q_atom_sha256": file_sha256(count_path),
                       "opportunities": int(shard_totals[:, 0].sum()), "totals_array": shard_totals.tolist(),
                       "totals": _totals_dict(shard_totals), "examples": shard_examples,
                       "wall_seconds": time.monotonic() - started, "UTC": now()}
            write_json(receipt_path, receipt)
            newly_done += 1
            if _fixture_interrupt_after_shards is not None and newly_done >= _fixture_interrupt_after_shards:
                raise RuntimeError("intentional synthetic recovery interruption after atomic shard commit")
        counts += shard_counts
        totals += shard_totals
        for key, row in receipt["examples"].items():
            if key not in examples or row["opportunity_id"] < examples[key]["opportunity_id"]:
                examples[key] = row
        receipts.append({"name": name, "opportunities": receipt["opportunities"], "sha256": receipt["sha256"],
                         "q_atom_sha256": receipt["q_atom_sha256"]})
        write_json(out / "progress.json", {"status": "running", "completed_center_stop": end, "nodes": len(nodes),
                                          "totals": _totals_dict(totals), "shards": len(receipts), "UTC": now()})
        print(json.dumps({"stage": "opportunities", "centers_done": end, "nodes": len(nodes),
                          "opportunities": int(totals[:, 0].sum()), "UTC": now()}), flush=True)
    if not np.array_equal(totals[:, 0], totals[:, 1:].sum(axis=1)) or not np.array_equal(counts.sum(axis=0), totals[:, 1]):
        raise ValueError("opportunity/atom integer conservation failure")
    degree = np.diff(indptr)
    wedge_count = int(sum(int(d) * (int(d) - 1) // 2 for d in degree))
    if int(totals[0, 0]) != int(graph_complete["edge_count"]) or int(totals[1, 0] + 3 * totals[2, 0]) != wedge_count:
        raise ValueError("induced topology totals fail edge/wedge conservation")
    q_rows = [{"atom_id": atom, "cell_topology": topo, "q_atom": int(counts[atom, i]),
               "graph_version": graph_version, "catalogue_version": CATALOGUE, "wsi_id": WSI_ID}
              for atom in range(oracle.atom_count) for i, topo in enumerate(TOPOLOGIES)]
    atomic_table(out / "q_atom.parquet", pa.Table.from_pylist(q_rows, schema=Q_SCHEMA))
    write_json(out / "opportunity_totals.json", _totals_dict(totals))
    write_json(out / "stable_id_examples.json", {"rule": "minimum opportunity_id per topology/support status", "examples": examples})
    receipt = {"schema": OPPORTUNITY_SCHEMA, "status": "complete", "graph_version": graph_version,
               "input_lock_sha256": lock_id, "catalogue_version": CATALOGUE, "wsi_id": WSI_ID,
               "node_count": len(nodes), "edge_count": graph_complete["edge_count"],
               "opportunity_count": int(totals[:, 0].sum()), "totals": _totals_dict(totals),
               "shards": receipts, "wedge_count": wedge_count, "integer_conservation": True,
               "q_atom_sha256": file_sha256(out / "q_atom.parquet"),
               "graph_complete_path": str((graph_dir / "complete.json").resolve()),
               "source_graph_receipt_sha256": file_sha256(graph_dir / "complete.json"),
               "real_O": None, "real_F": None, "color_reason": "cell_dictionary_not_frozen", "UTC": now()}
    write_json(out / "complete.json", receipt)
    return receipt
