"""Exact factored footprint geometry and compact membership queries.

The 224 um anchor cells partition the plane. Every witness window is exactly
four such cells. An atom is one actual region's D in one cell, including every
one of its disconnected fragments. Therefore a locus footprint is an exact set
of atoms, never a box/area proxy. Fragment adjacency retains all positive pixel
edges, so connected-component counts of any atom union are exact as well.
"""
from __future__ import annotations

import json
import fcntl
import itertools
import math
import os
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from skimage.measure import label
from scipy.ndimage import find_objects

from . import common as c
from .compact import CompactReader
from .membership import MembershipQuery, STEP_PX, WINDOW_PX
from .motifs import CONTRACT, VIEWS

SCHEMA = "v16_3o_exact_parent_anchor_cell_factorization_v1"


def _grid(windows):
    if not windows:
        raise ValueError("No graph windows")
    row = windows[0]
    bx, by = row["x0"] - row["i"] * STEP_PX, row["y0"] - row["j"] * STEP_PX
    for row in windows:
        if (row["x0"] - row["i"] * STEP_PX, row["y0"] - row["j"] * STEP_PX) != (bx, by):
            raise ValueError("Windows do not share the fixed physical anchor grid")
        if (row["x1"] - row["x0"], row["y1"] - row["y0"]) != (WINDOW_PX, WINDOW_PX):
            raise ValueError("Window scale is not the fixed 448 um")
    return int(bx), int(by)


def _write_table(path, rows, schema):
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _candidate_cells(support, bx, by):
    """Only a conservative acceleration; every positive D square is retained."""
    if hasattr(support, "patches"):
        cells = set()
        ox, oy = support.origin_px
        for row in support.patches.itertuples(index=False):
            x0 = ox + int(row.global_grid_column) * 224
            y0 = oy + int(row.global_grid_row) * 224
            for j in range((y0 - by) // STEP_PX, (y0 + 223 - by) // STEP_PX + 1):
                for i in range((x0 - bx) // STEP_PX, (x0 + 223 - bx) // STEP_PX + 1):
                    cells.add((j, i))
        return sorted(cells)
    if hasattr(support, "support_bbox_px"):
        x0, y0, x1, y1 = support.support_bbox_px
    else:
        x0, y0 = support.origin_px
        y1, x1 = y0 + support.shape[0], x0 + support.shape[1]
    return [(j, i) for j in range((y0 - by) // STEP_PX, (y1 - 1 - by) // STEP_PX + 1)
            for i in range((x0 - bx) // STEP_PX, (x1 - 1 - bx) // STEP_PX + 1)]


def _positive_edges(left, right):
    good = (left >= 0) & (right >= 0) & (left != right)
    if not np.any(good):
        return np.empty((0, 2), np.int64)
    pairs = np.column_stack((left[good], right[good])).astype(np.int64)
    pairs.sort(axis=1)
    return np.unique(pairs, axis=0)


def build_support_factorization(db_path, compact_dir, support, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "factorization.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build_support_factorization(db_path, compact_dir, support, out)


def _build_support_factorization(db_path, compact_dir, support, out_dir):
    """One bounded 448x448 raster at a time; no locus is expanded over D."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "factorization.json"
    if receipt.exists():
        return c.read_json(receipt)
    windows = pq.read_table(Path(compact_dir) / "windows.parquet").to_pylist()
    bx, by = _grid(windows)
    window_status = {(w["i"], w["j"]): w["status"] for w in windows}
    atoms, edges = [], []
    fragment_schema = pa.schema([(name, pa.int64()) for name in ("fragment_id", "atom_id", "area_px", "cell_local_component", "x0_px", "y0_px", "x1_px", "y1_px")])
    fragment_pending = out / "fragments.parquet.pending"
    fragment_batches, buffered_fragments = [], 0
    fragment_area_total = 0
    prior_bottom, current_bottom = {}, {}
    prior_j, previous_i, right = None, None, None
    fragment_total = 0
    cells = _candidate_cells(support, bx, by)
    with pq.ParquetWriter(fragment_pending, fragment_schema, compression="zstd") as fragment_writer:
        for serial, (j, i) in enumerate(cells):
            if prior_j != j:
                prior_bottom = current_bottom if prior_j is not None and j == prior_j + 1 else {}
                current_bottom = {}
                previous_i, right, prior_j = None, None, j
            x0, y0 = bx + i * STEP_PX, by + j * STEP_PX
            raster = support.read_global(y0, y0 + STEP_PX, x0, x0 + STEP_PX)
            labels = label(raster, background=-1, connectivity=1).astype(np.int32, copy=False)
            n = int(labels.max())
            if not n:
                previous_i, right = i, None
                continue
            input_complete = all(window_status.get((wi, wj)) == "complete" for wi in (i - 1, i) for wj in (j - 1, j))
            ids, first = np.unique(labels, return_index=True)
            keep = ids > 0
            ids, first = ids[keep], first[keep]
            if not np.array_equal(ids, np.arange(1, n + 1)):
                raise AssertionError("Local fragment labels are not dense")
            region_by_fragment = raster.ravel()[first]
            regions, inverse = np.unique(region_by_fragment, return_inverse=True)
            area = np.bincount(labels.ravel(), minlength=n + 1)[1:].astype(np.int64)
            # Integer-valued weighted sums are exactly represented here (< 2**53).
            xweights = np.broadcast_to(2 * (x0 + np.arange(STEP_PX)) + 1, raster.shape)
            yweights = np.broadcast_to((2 * (y0 + np.arange(STEP_PX)) + 1)[:, None], raster.shape)
            if max(np.max(np.abs(xweights)), np.max(np.abs(yweights))) * STEP_PX**2 >= 2**53:
                raise OverflowError("Moment accumulation exceeds exact integer float range")
            xm = np.bincount(labels.ravel(), weights=xweights.ravel(), minlength=n + 1)[1:].astype(np.int64)
            ym = np.bincount(labels.ravel(), weights=yweights.ravel(), minlength=n + 1)[1:].astype(np.int64)
            atom_start = len(atoms)
            atom_areas = np.zeros(len(regions), np.int64)
            atom_xm, atom_ym = atom_areas.copy(), atom_areas.copy()
            np.add.at(atom_areas, inverse, area)
            np.add.at(atom_xm, inverse, xm)
            np.add.at(atom_ym, inverse, ym)
            counts = np.bincount(inverse, minlength=len(regions))
            slices = find_objects(labels, max_label=n)
            fragment_boxes = np.asarray([(x0+s[1].start, y0+s[0].start, x0+s[1].stop, y0+s[0].stop) for s in slices], np.int64)
            for k, region_id in enumerate(regions):
                boxes = fragment_boxes[inverse == k]
                atoms.append({"atom_id": atom_start + k, "region_id": int(region_id), "cell_i": i, "cell_j": j,
                              "area_px": int(atom_areas[k]), "fragment_count": int(counts[k]),
                              "x_moment2": int(atom_xm[k]), "y_moment2": int(atom_ym[k]),
                              "x0_px": int(boxes[:,0].min()), "y0_px": int(boxes[:,1].min()),
                              "x1_px": int(boxes[:,2].max()), "y1_px": int(boxes[:,3].max()),
                              "input_complete": int(input_complete)})
            # Numeric columns in bounded batches replace whole-WSI Python dicts.
            # Row order, integer values, schema and fragment IDs remain unchanged.
            fragment_batches.append(pa.Table.from_arrays([
                pa.array(np.arange(fragment_total, fragment_total + n, dtype=np.int64)),
                pa.array(atom_start + inverse), pa.array(area),
                pa.array(np.arange(1, n + 1, dtype=np.int64)),
                *[pa.array(fragment_boxes[:, k]) for k in range(4)]], schema=fragment_schema))
            buffered_fragments += n
            fragment_area_total += int(area.sum())
            if buffered_fragments >= 65536:
                fragment_writer.write_table(pa.concat_tables(fragment_batches))
                fragment_batches.clear()
                buffered_fragments = 0
            global_labels = np.where(labels > 0, labels.astype(np.int64) + fragment_total - 1, -1)
            edges.append(_positive_edges(global_labels[:, :-1], global_labels[:, 1:]))
            edges.append(_positive_edges(global_labels[:-1, :], global_labels[1:, :]))
            if previous_i is not None and previous_i + 1 == i and right is not None:
                edges.append(_positive_edges(right, global_labels[:, 0]))
            if i in prior_bottom:
                edges.append(_positive_edges(prior_bottom[i], global_labels[0, :]))
            right = global_labels[:, -1].copy()
            current_bottom[i] = global_labels[-1, :].copy()
            previous_i = i
            fragment_total += n
            if serial % 25 == 0:
                c.write_json(out / "progress.json", {"stage": "exact_support_atoms", "cells": serial + 1,
                             "candidate_cells": len(cells), "atoms": len(atoms), "fragments": fragment_total, "UTC": c.now()})
        if fragment_batches:
            fragment_writer.write_table(pa.concat_tables(fragment_batches))
        fragment_batches.clear()
    os.replace(fragment_pending, out / "fragments.parquet")
    atom_schema = pa.schema([(name, pa.int64()) for name in ("atom_id", "region_id", "cell_i", "cell_j", "area_px", "fragment_count", "x_moment2", "y_moment2", "x0_px", "y0_px", "x1_px", "y1_px", "input_complete")])
    fragment_schema = pa.schema([(name, pa.int64()) for name in ("fragment_id", "atom_id", "area_px", "cell_local_component", "x0_px", "y0_px", "x1_px", "y1_px")])
    _write_table(out / "atoms.parquet", atoms, atom_schema)
    edge_array = np.unique(np.concatenate(edges), axis=0) if edges else np.empty((0, 2), np.int64)
    np.save(out / "fragment_edges.npy", edge_array, allow_pickle=False)
    fragment_atoms = pq.read_table(out / "fragments.parquet", columns=["atom_id"])["atom_id"].to_numpy()
    np.save(out / "fragment_atoms.npy", fragment_atoms, allow_pickle=False)
    atom_fragment_offsets = np.r_[0, np.cumsum(np.bincount(fragment_atoms, minlength=len(atoms)))]
    np.save(out / "atom_fragment_offsets.npy", atom_fragment_offsets, allow_pickle=False)
    np.save(out / "atom_fragments.npy", np.argsort(fragment_atoms, kind="stable"), allow_pickle=False)
    area_total = sum(row["area_px"] for row in atoms)
    expected = getattr(support, "summary", {}).get("support_pixels")
    if expected is None:
        raise ValueError("Prepared exact D support_pixels is required; area check cannot be skipped")
    if area_total != int(expected):
        raise AssertionError("Support atom area does not conserve original D")
    if area_total != fragment_area_total:
        raise AssertionError("Atom fragment source areas do not conserve D")
    result = {"schema": SCHEMA, "status": "complete", "graph": str(db_path), "compact_dir": str(compact_dir),
              "support_dir": str(getattr(support, "directory", "synthetic")), "base_x": bx, "base_y": by,
              "cell_step_px": STEP_PX, "atoms": len(atoms), "fragments": fragment_total,
              "fragment_edges": len(edge_array), "support_area_px": area_total,
              "input_unknown_area_px": sum(a["area_px"] for a in atoms if not a["input_complete"]),
              "area_conservation_exact": True, "fragment_connectivity": 4,
              "support_reference": "actual L parent region_id + half-open grid cell + frozen D ParentSupport; no gap filled",
              "fragment_identity": "atom cell raster skimage equal-region connectivity=1 local component, plus persisted global ID",
              "moments": "x_moment2=sum_D(2*x_px+1), y_moment2=sum_D(2*y_px+1); centroid_um=moment2/(4*area_px)", "UTC": c.now()}
    c.write_json(receipt, result)
    return result


class SupportFactorization:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.summary = c.read_json(self.out / "factorization.json")
        self.atoms = pq.read_table(self.out / "atoms.parquet").to_pylist()
        self.atom_lookup = {(row["region_id"], row["cell_i"], row["cell_j"]): row["atom_id"] for row in self.atoms}
        self.area = np.asarray([r["area_px"] for r in self.atoms], np.int64)
        self.x_moment2 = np.asarray([r["x_moment2"] for r in self.atoms], np.int64)
        self.y_moment2 = np.asarray([r["y_moment2"] for r in self.atoms], np.int64)
        self.fragment_count = np.asarray([r["fragment_count"] for r in self.atoms], np.int64)
        self.bbox = np.asarray([[r[k] for k in ("x0_px", "y0_px", "x1_px", "y1_px")] for r in self.atoms], np.int64)
        self._fragment_counts = self.fragment_count.tolist()
        self.neighbor_edges = None

    def load_topology(self):
        if self.neighbor_edges is not None:
            return
        fragment_atoms = pq.read_table(self.out / "fragments.parquet", columns=["atom_id"])["atom_id"].to_numpy()
        self.neighbor_edges = defaultdict(list)
        pairs = np.load(self.out / "fragment_edges.npy", mmap_mode="r")
        if not len(pairs):
            return
        atom_pairs = fragment_atoms[pairs]
        atom_pairs.sort(axis=1)
        if np.any(atom_pairs[:, 0] == atom_pairs[:, 1]):
            raise AssertionError("Fragments within one atom cannot share a positive edge")
        order = np.lexsort((atom_pairs[:, 1], atom_pairs[:, 0]))
        sorted_atoms = atom_pairs[order]
        cuts = np.flatnonzero(np.r_[True, np.any(sorted_atoms[1:] != sorted_atoms[:-1], axis=1), True])
        for begin, end in zip(cuts[:-1], cuts[1:]):
            a, b = map(int, sorted_atoms[begin])
            self.neighbor_edges[a].append((b, np.asarray(pairs[order[begin:end]])))

    def component_count(self, atom_ids):
        self.load_topology()
        selected = set(map(int, atom_ids))
        count = sum(self._fragment_counts[atom] for atom in selected)
        parents = {}
        def root(a):
            parents.setdefault(a, a)
            while parents[a] != a:
                parents[a] = parents[parents[a]]
                a = parents[a]
            return a
        for a in selected:
            for b, pairs in self.neighbor_edges.get(a, ()):
                if b not in selected:
                    continue
                for left, right in pairs:
                    left, right = root(int(left)), root(int(right))
                    if left != right:
                        parents[right] = left
                        count -= 1
        return count


def _union_batch_rows(batch, reference_budget=500_000):
    """Bound decoding by saved witnesses as well as locus row count.

    The complete input list array remains a compact Arrow buffer. Python rows,
    derived atom lists and dictionaries only materialize in bounded slices. A
    single locus may legitimately have many witnesses and is never truncated.
    """
    field = batch.column(batch.schema.get_field_index("window_ordinals"))
    offsets = field.offsets.to_numpy()
    begin = 0
    while begin < batch.num_rows:
        stop = min(batch.num_rows, int(np.searchsorted(offsets, offsets[begin] + reference_budget, side="right")) - 1)
        stop = max(begin + 1, stop)
        yield batch.slice(begin, stop - begin).to_pylist()
        begin = stop


def _reverse_memberships(out, locus_count, atom_count):
    lo = np.load(out / "locus_atom_offsets.npy", mmap_mode="r")
    total = int(lo[-1])
    la = np.memmap(out / "locus_atoms.i32", mode="r", dtype=np.int32, shape=(total,)) if total else np.empty(0, np.int32)
    counts = np.zeros(atom_count, np.int64)
    for begin in range(0, total, 1_000_000):
        counts += np.bincount(la[begin:begin + 1_000_000], minlength=atom_count)
    ao = np.lib.format.open_memmap(out / "atom_locus_offsets.npy", mode="w+", dtype=np.int64, shape=(atom_count + 1,))
    ao[0] = 0
    np.cumsum(counts, out=ao[1:])
    ao.flush()
    al = np.memmap(out / "atom_loci.i64", mode="w+", dtype=np.int64, shape=(total,)) if total else None
    if al is None:
        (out / "atom_loci.i64").write_bytes(b"")
    cursor = np.asarray(ao[:-1]).copy()
    # Bound the materialized incidence, not the number of loci: one long
    # spatial locus can cover many cells. A fixed locus batch alone would
    # still permit an arbitrarily large np.repeat/sort/scatter working set.
    for begin in range(0, total, 1_000_000):
        end = min(begin + 1_000_000, total)
        start = int(np.searchsorted(lo, begin, side="right")) - 1
        stop = int(np.searchsorted(lo, end - 1, side="right"))
        if stop - start > end - begin:
            raise AssertionError("Observed loci must each have positive support incidence")
        bounds = np.clip(lo[start:stop + 1], begin, end)
        atoms = la[begin:end]
        loci = np.repeat(np.arange(start, stop, dtype=np.int64), np.diff(bounds))
        if len(loci) != end - begin:
            raise AssertionError("Reverse membership reference batch does not conserve incidence")
        order = np.argsort(atoms, kind="stable")
        sorted_atoms = atoms[order]
        cuts = np.flatnonzero(np.r_[True, sorted_atoms[1:] != sorted_atoms[:-1], True])
        sizes = np.diff(cuts)
        within_atom_rank = np.arange(len(atoms), dtype=np.int64) - np.repeat(cuts[:-1], sizes)
        destinations = cursor[sorted_atoms] + within_atom_rank
        al[destinations] = loci[order]
        cursor[sorted_atoms[cuts[:-1]]] += sizes
    if not np.array_equal(cursor, ao[1:]):
        raise AssertionError("Reverse atom membership count conservation failed")
    if al is not None:
        al.flush()
    return total


def measure_compact_footprints(db_path, compact_dir, component_support, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "measurement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _measure_compact_footprints(db_path, compact_dir, component_support, out)


def _measure_compact_footprints(db_path, compact_dir, component_support, out_dir):
    """Persist exact per-locus areas/4-CC/sources and lossless atom membership."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return c.read_json(out / "complete.json")
    build_support_factorization(db_path, compact_dir, component_support, out)
    factors = SupportFactorization(out)
    factors.load_topology()
    reader = CompactReader(compact_dir)
    n = int(reader.summary["loci"])
    state_path = out / "measurement_state.json"
    prior = c.read_json(state_path) if state_path.exists() else None
    identity = {"schema": SCHEMA, "loci": n, "compact_dir": str(Path(compact_dir)), "graph": str(db_path)}
    if prior is not None and prior != identity:
        raise ValueError("Existing footprint measurement state belongs to different compact inputs")
    mode = "r+" if prior is not None else "w+"
    offsets = np.lib.format.open_memmap(out / "locus_atom_offsets.npy", mode=mode, dtype=np.int64, shape=(n + 1,))
    offsets[0] = 0
    arrays = {name: np.lib.format.open_memmap(out / (name + ".npy"), mode=mode, dtype=dtype, shape=(n,))
              for name, dtype in (("locus_type_numeric", np.int32), ("footprint_area_px", np.int64),
                                  ("footprint_components", np.int64), ("x_moment2", np.int64), ("y_moment2", np.int64))}
    bbox_array = np.lib.format.open_memmap(out / "footprint_bbox_px.npy", mode=mode, dtype=np.int64, shape=(n, 4))
    if offsets.shape != (n + 1,) or any(value.shape != (n,) for value in arrays.values()):
        raise AssertionError("Resumed dense footprint index shape mismatch")
    c.write_json(state_path, identity)
    windows = reader.windows
    window_cells = [((w["i"], w["j"]), (w["i"] + 1, w["j"]), (w["i"], w["j"] + 1), (w["i"] + 1, w["j"] + 1)) for w in windows]
    @lru_cache(maxsize=4096)
    def locus_cells(ordinals):
        return tuple(sorted({cell for ordinal in ordinals for cell in window_cells[ordinal]}))

    @lru_cache(maxsize=131072)
    def region_atoms(region, ordinals):
        ids = tuple(sorted(factors.atom_lookup[(region, i, j)] for i, j in locus_cells(ordinals)
                           if (region, i, j) in factors.atom_lookup))
        return (ids, sum(int(factors.area[i]) for i in ids), sum(int(factors.x_moment2[i]) for i in ids),
                sum(int(factors.y_moment2[i]) for i in ids))

    cached_components = lru_cache(maxsize=65536)(factors.component_count)
    atoms_per_region = defaultdict(list)
    for atom in factors.atoms:
        atoms_per_region[atom["region_id"]].append(atom["atom_id"])
    single_atoms = {region: ids[0] for region, ids in atoms_per_region.items() if len(ids) == 1}
    connected_atom_pairs = {(a, b) for a, links in factors.neighbor_edges.items() for b, _ in links}
    simple_regions = {region: atom for region, atom in single_atoms.items() if factors._fragment_counts[atom] == 1}
    simple_supports = {region: ((atom,), int(factors.area[atom]), int(factors.x_moment2[atom]), int(factors.y_moment2[atom]))
                       for region, atom in simple_regions.items()}
    shard_records = []
    (out / "loci").mkdir(exist_ok=True)
    schema = pa.schema([("locus_id", pa.int64()), ("footprint_area_px", pa.int64()), ("footprint_components", pa.int64()),
                        ("region_ids", pa.list_(pa.int32())), ("region_area_px", pa.list_(pa.int64())),
                        ("atom_ids", pa.list_(pa.int32())), ("x_moment2", pa.int64()), ("y_moment2", pa.int64()),
                        ("footprint_bbox_px", pa.list_(pa.int64()))])
    reference_count = locus_count = 0
    resume_shards = 0
    for shard_index, shard in enumerate(reader.summary["locus_shards"]):
        destination = out / "loci" / f"f{shard_index:07d}.parquet"
        checkpoint = destination.with_suffix(".json")
        if not checkpoint.exists():
            break
        saved = c.read_json(checkpoint)
        if saved["first_locus_id"] != locus_count or saved["stop_locus_id"] != shard["stop_locus_id"] or not destination.exists():
            raise AssertionError("Footprint shard checkpoint is inconsistent")
        locus_count, reference_count = saved["stop_locus_id"], saved["stop_atom_reference"]
        if offsets[locus_count] != reference_count:
            raise AssertionError("Footprint shard offset is inconsistent")
        shard_records.append({key: saved[key] for key in ("file", "first_locus_id", "stop_locus_id", "loci")})
        resume_shards += 1
    started = time.monotonic()
    raw_path = out / "locus_atoms.i32"
    if reference_count and (not raw_path.exists() or raw_path.stat().st_size < reference_count * 4):
        raise AssertionError("Committed footprint atom references are missing")
    with raw_path.open("r+b" if raw_path.exists() else "w+b") as atomfile:
        atomfile.truncate(reference_count * 4)
        atomfile.seek(reference_count * 4)
        for shard_index, shard in enumerate(reader.summary["locus_shards"]):
            if shard_index < resume_shards:
                continue
            destination = out / "loci" / f"f{shard_index:07d}.parquet"
            writer = pq.ParquetWriter(destination, schema, compression="zstd")
            try:
                def row_batches():
                    for batch in pq.ParquetFile(shard["file"]).iter_batches(batch_size=8192):
                        yield from _union_batch_rows(batch)
                for batch_rows in row_batches():
                    records = []
                    flat_atoms = []
                    first_id = locus_count
                    types = []
                    for row in batch_rows:
                        locus_id = int(row["locus_id"])
                        if locus_id != locus_count:
                            raise AssertionError("Compact locus IDs are not dense and ordered")
                        regions = [int(row["a"]), int(row["b"])] + ([] if int(row["c"]) < 0 else [int(row["c"])])
                        if all(region in simple_regions for region in regions):
                            # A globally single-cell, single-fragment region is
                            # fully included whenever it enters an observation.
                            # Count positive-edge connectivity of 2/3 actual
                            # atoms; ignored view relations are not substituted.
                            supports = [simple_supports[region] for region in regions]
                            ids_tuple = tuple(sorted(simple_regions[region] for region in regions))
                            edge_count = sum(pair in connected_atom_pairs for pair in itertools.combinations(ids_tuple, 2))
                            components = max(1, len(ids_tuple) - edge_count)
                        else:
                            ordinals = tuple(sorted(row["window_ordinals"]))
                            supports = [region_atoms(region, ordinals) for region in regions]
                            ids_tuple = tuple(sorted(i for item in supports for i in item[0]))
                            components = cached_components(ids_tuple)
                        area = sum(item[1] for item in supports)
                        if area <= 0 or components <= 0:
                            raise AssertionError("Observed locus has nonpositive exact footprint")
                        source = [item[1] for item in supports]
                        if sum(source) != area or min(source) <= 0:
                            raise AssertionError("Footprint source region conservation failed")
                        xm, ym = sum(item[2] for item in supports), sum(item[3] for item in supports)
                        boxes = factors.bbox[list(ids_tuple)]
                        bbox = [int(boxes[:,0].min()), int(boxes[:,1].min()), int(boxes[:,2].max()), int(boxes[:,3].max())]
                        bbox_array[locus_id] = bbox
                        types.append(row["type_numeric"])
                        reference_count += len(ids_tuple)
                        offsets[locus_id + 1] = reference_count
                        flat_atoms.append(ids_tuple)
                        records.append({"locus_id": locus_id, "footprint_area_px": area, "footprint_components": components,
                                        "region_ids": regions, "region_area_px": source, "atom_ids": ids_tuple, "x_moment2": xm, "y_moment2": ym,
                                        "footprint_bbox_px": bbox})
                        locus_count += 1
                    writer.write_table(pa.Table.from_pylist(records, schema=schema))
                    arrays["locus_type_numeric"][first_id:locus_count] = types
                    for name in ("footprint_area_px", "footprint_components", "x_moment2", "y_moment2"):
                        arrays[name][first_id:locus_count] = [record[name] for record in records]
                    if flat_atoms:
                        atomfile.write(np.fromiter(itertools.chain.from_iterable(flat_atoms), dtype=np.int32).tobytes())
            finally:
                writer.close()
            shard_records.append({"file": str(destination), "first_locus_id": shard["first_locus_id"],
                                  "stop_locus_id": shard["stop_locus_id"], "loci": shard["loci"]})
            atomfile.flush()
            os.fsync(atomfile.fileno())
            offsets.flush()
            bbox_array.flush()
            for value in arrays.values():
                value.flush()
            c.write_json(destination.with_suffix(".json"), dict(shard_records[-1], stop_atom_reference=reference_count))
            c.write_json(out / "progress.json", {"stage": "exact_locus_footprints", "loci": locus_count, "total_loci": n,
                         "atom_memberships": reference_count, "locus_measurement_seconds": time.monotonic() - started,
                         "region_atom_cache": region_atoms.cache_info()._asdict(), "component_cache": cached_components.cache_info()._asdict(), "UTC": c.now()})
    if locus_count != n:
        raise AssertionError("Footprint locus cardinality mismatch")
    offsets.flush()
    bbox_array.flush()
    for value in arrays.values():
        value.flush()
    if _reverse_memberships(out, n, len(factors.atoms)) != reference_count:
        raise AssertionError("Atom membership reference count mismatch")
    ao = np.load(out / "atom_locus_offsets.npy", mmap_mode="r")
    al = np.memmap(out / "atom_loci.i64", mode="r", dtype=np.int64, shape=(reference_count,)) if reference_count else np.empty(0, np.int64)
    overlaps = Counter()
    for atom in factors.atoms:
        atom_id, area = atom["atom_id"], atom["area_px"]
        ids = al[int(ao[atom_id]):int(ao[atom_id + 1])]
        counts = np.zeros(6, np.int64)
        for start in range(0, len(ids), 65536):
            numeric = arrays["locus_type_numeric"][ids[start:start + 65536]]
            family = (numeric // 1_000_000) * 2 + ((numeric % 1_000_000) >= 300_000)
            counts += np.bincount(family, minlength=6)
        total, families = len(ids), int(np.count_nonzero(counts))
        overlaps[("all_candidates", "all", 0, "none" if total == 0 else "single" if total == 1 else "multiple")] += area
        overlaps[("cross_family", "all", 0, "none" if families == 0 else "one_family" if families == 1 else "multiple_families")] += area
        for index, count in enumerate(counts):
            overlaps[("within_family", VIEWS[index // 2], index % 2 + 2, "none" if count == 0 else "single" if count == 1 else "multiple")] += area
    overlap_rows = [{"scope": key[0], "view": key[1], "node_count": key[2], "pattern": key[3], "area_px": value} for key, value in sorted(overlaps.items())]
    _write_table(out / "membership_overlap_summary.parquet", overlap_rows,
                 pa.schema([("scope", pa.string()), ("view", pa.string()), ("node_count", pa.int32()), ("pattern", pa.string()), ("area_px", pa.int64())]))
    diagnostic = measure_engineering_selections(out, reader, factors, arrays["locus_type_numeric"], ao, al)
    result = {"contract": CONTRACT, "schema": SCHEMA, "status": "measured_exact_0p5um", "loci_measured": n,
              "support_area_px": int(factors.area.sum()), "support_area_um2": int(factors.area.sum()) * .25,
              "atoms": len(factors.atoms), "atom_memberships": reference_count, "measurement_shards": shard_records,
              "input_unknown_area_px": factors.summary["input_unknown_area_px"], "area_is_Q": False, "cell_opportunities": "not_measured",
              "engineering_diagnostics": diagnostic,
              "footprint_definition": "exact participating region D union over all locus witness windows",
              "atom_loci_order": "ascending locus_id; each atom/locus pair once",
              "locus_measurement_and_index_seconds": time.monotonic() - started,
              "output_bytes": sum(path.stat().st_size for path in out.rglob("*") if path.is_file()),
              "primary_host": "primary_context_not_frozen", "UTC": c.now()}
    c.write_json(out / "complete.json", result)
    return result


class CompactMembershipQuery:
    """Exact public membership/primary API, with optional factored measured cache."""
    def __init__(self, db_path, compact_dir, component_support, support_dir=None):
        self.db_path, self.support = str(db_path), component_support
        self.reader = CompactReader(compact_dir)
        self.base_x, self.base_y = _grid(self.reader.windows)
        self.windows = {(w["i"], w["j"]): w for w in self.reader.windows}
        self.window_ordinals = {w["window_id"]: i for i, w in enumerate(self.reader.windows)}
        self.conn = sqlite3.connect("file:" + str(Path(self.db_path).resolve()) + "?mode=ro", uri=True, timeout=120)
        self.conn.row_factory = sqlite3.Row
        self._window_region_cache = lru_cache(maxsize=16)(self._window_region_uncached)
        self._membership_cache = lru_cache(maxsize=32768)(self._memberships_uncached)
        self._locus_cache = lru_cache(maxsize=8192)(self._get_locus_uncached)
        self.has_junctions = bool(self.conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='junction_events'").fetchone()[0])
        self.factorization = None
        self.atom_lookup = {}
        out = Path(support_dir) if support_dir is not None else Path(compact_dir).parent / "footprints"
        self.support_dir = out
        if (out / "complete.json").exists():
            self.factorization = SupportFactorization(out)
            self.atoms = self.factorization.atoms
            self.atom_lookup = self.factorization.atom_lookup
            self.locus_atom_offsets = np.load(out / "locus_atom_offsets.npy", mmap_mode="r")
            total = int(self.locus_atom_offsets[-1])
            self.locus_atoms = np.memmap(out / "locus_atoms.i32", mode="r", dtype=np.int32, shape=(total,)) if total else np.empty(0, np.int32)
            self.atom_locus_offsets = np.load(out / "atom_locus_offsets.npy", mmap_mode="r")
            self.atom_loci = np.memmap(out / "atom_loci.i64", mode="r", dtype=np.int64, shape=(total,)) if total else np.empty(0, np.int64)
            self.fragment_atoms = np.load(out / "fragment_atoms.npy", mmap_mode="r")
            self.atom_fragment_offsets = np.load(out / "atom_fragment_offsets.npy", mmap_mode="r")
            self.atom_fragments = np.load(out / "atom_fragments.npy", mmap_mode="r")
            for name in ("locus_type_numeric", "footprint_area_px", "footprint_components", "x_moment2", "y_moment2"):
                setattr(self, name, np.load(out / (name + ".npy"), mmap_mode="r"))
        self._junction_loci = defaultdict(list)
        junction_path = Path(compact_dir) / "junction_loci.parquet"
        if junction_path.exists():
            for row in pq.read_table(junction_path).to_pylist():
                self._junction_loci[int(row["locus_id"])].append(row["junction_key"])

    def close(self):
        self._window_region_cache.cache_clear()
        self._membership_cache.cache_clear()
        self._locus_cache.cache_clear()
        self.reader._shard_cache.cache_clear()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _get_locus_uncached(self, locus_id):
        row = self.reader.get_locus(int(locus_id))
        windows = {self.reader.windows[int(i)]["window_id"] for i in row["window_ordinals"]}
        junctions = []
        if self._junction_loci:
            junctions = self._junction_loci.get(int(locus_id), [])
        elif self.has_junctions and row["node_count"] == 3 and row["relation_code"] == 13 and row["view"] in ("contact_only", "typed_union"):
            for event in self.conn.execute("SELECT e.junction_key,e.region_ids_json,w.window_id FROM junction_events e JOIN junction_windows w USING(junction_key)"):
                if event["window_id"] in windows and json.loads(event["region_ids_json"]) == row["region_ids"]:
                    junctions.append(event["junction_key"])
        row["junction_event_ids"] = sorted(set(junctions))
        return row

    def get_locus(self, locus_id):
        return dict(self._locus_cache(int(locus_id)))

    def get_atom_loci(self, atom_id):
        if self.factorization is None:
            raise ValueError("Measured support factorization is unavailable")
        begin, end = self.atom_locus_offsets[int(atom_id):int(atom_id) + 2]
        return self.atom_loci[int(begin):int(end)]

    def get_locus_atom_ids(self, locus_id):
        if self.factorization is None:
            raise ValueError("Measured support factorization is unavailable")
        begin, end = self.locus_atom_offsets[int(locus_id):int(locus_id) + 2]
        return self.locus_atoms[int(begin):int(end)]

    def get_atom_fragment_ids(self, atom_id):
        if self.factorization is None:
            raise ValueError("Measured support factorization is unavailable")
        begin, end = self.atom_fragment_offsets[int(atom_id):int(atom_id) + 2]
        return self.atom_fragments[int(begin):int(end)]

    def get_fragment_loci(self, fragment_id):
        if self.factorization is None:
            raise ValueError("Measured support factorization is unavailable")
        return self.get_atom_loci(int(self.fragment_atoms[int(fragment_id)]))

    def iter_locus_fragment_ids(self, locus_id):
        """Lossless transitive locus/fragment index, streamed without expansion."""
        for atom_id in self.get_locus_atom_ids(locus_id):
            yield from map(int, self.get_atom_fragment_ids(int(atom_id)))

    def _covering_windows(self, cell_i, cell_j):
        return tuple(self.windows[(i, j)] for i in (cell_i - 1, cell_i) for j in (cell_j - 1, cell_j) if (i, j) in self.windows)

    def _window_region_uncached(self, ordinal, region_id):
        parts = []
        refs = np.load(self.reader.out / "window_locus_refs" / f"w{ordinal:07d}.npy", mmap_mode="r")
        columns = ["a", "b", "c", "observation_ordinal"]
        for batch in pq.ParquetFile(self.reader.out / "observations" / f"w{ordinal:07d}.parquet").iter_batches(batch_size=65536, columns=columns):
            values = [column.to_numpy() for column in batch.columns]
            selected = (values[0] == region_id) | (values[1] == region_id) | (values[2] == region_id)
            if np.any(selected):
                parts.append(np.asarray(refs[values[3][selected]]))
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)

    def memberships_for_region_windows(self, region_id, window_ids):
        parts = []
        for window_id in sorted(set(window_ids)):
            ordinal = self.window_ordinals[window_id]
            ids = self._window_region_cache(ordinal, int(region_id))
            if len(ids):
                parts.append(ids)
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)

    def _memberships_uncached(self, region_id, cell_i, cell_j):
        windows = self._covering_windows(cell_i, cell_j)
        status = "complete" if len(windows) == 4 and all(w["status"] == "complete" for w in windows) else "unknown"
        if self.factorization is not None:
            atom_id = self.atom_lookup.get((region_id, cell_i, cell_j))
            if atom_id is None:
                return np.empty(0, np.int64), "unknown"
            return self.get_atom_loci(atom_id), status
        return self.memberships_for_region_windows(region_id, [w["window_id"] for w in windows if w["status"] == "complete"]), status

    def memberships_for_atom(self, region_id, cell_i, cell_j):
        return self._membership_cache(int(region_id), int(cell_i), int(cell_j))[0]

    def query_grid(self, x_px, y_px):
        if not math.isfinite(x_px) or not math.isfinite(y_px):
            raise ValueError("Coordinates must be finite")
        x, y = math.floor(x_px), math.floor(y_px)
        region_id = int(self.support.read_global(y, y + 1, x, x + 1)[0, 0])
        if region_id < 0:
            return {"status": "invalid_support", "region_id": None, "parent_id": None,
                    "reason": "point_outside_frozen_optical_D", "memberships": []}
        i, j = math.floor((x_px - self.base_x) / STEP_PX), math.floor((y_px - self.base_y) / STEP_PX)
        ids, status = self._membership_cache(region_id, i, j)
        members = []
        for locus_id in ids:
            row = self._locus_cache(int(locus_id))
            members.append({"locus_id": int(locus_id), "locus_key": row["locus_key"], "type_key": row["type_key"],
                            "type_numeric": row["type_numeric"], "view": row["view"], "node_count": row["node_count"],
                            "region_id": region_id, "parent_id": region_id, "parent_ids": row["region_ids"],
                            "membership": "exact_parent_D_atom_in_locus_window_union", "junction_event_ids": list(row["junction_event_ids"]),
                            "junction_membership_meaning": "subevents_linked_to_parent_triangle_footprint"})
        members.sort(key=lambda row: row["locus_key"])
        return {"status": "complete" if status == "complete" else "input_unknown", "region_id": region_id,
                "parent_id": region_id, "D_pixel_px": [x, y], "atom_cell": [i, j], "memberships": members}

    def query_memberships(self, x, y):
        return self.query_grid(2.0 * float(x), 2.0 * float(y))

    query_selected_primary_host = MembershipQuery.query_selected_primary_host


def measure_engineering_selections(out, reader, factors, locus_types, atom_offsets, atom_loci):
    """Exact disjoint atom accounting for the six preregistered groups."""
    total = int(factors.area.sum())
    groups = {(view, order): Counter({name: 0 for name in ("none", "single", "multi", "unknown",
                                                        "same_type_multiple_loci", "different_type_conflict")})
              for view in VIEWS for order in (2, 3)}
    type_counts = {int(t): Counter({name: 0 for name in ("union_area_px", "group_single_hit_area_px",
                                   "within_type_single_locus_area_px", "same_type_multi_locus_area_px",
                                   "different_type_conflict_area_px", "unknown_area_px")}) for t in reader.types}
    atom_records = []
    for atom in factors.atoms:
        aid, area = int(atom["atom_id"]), int(atom["area_px"])
        ids = atom_loci[int(atom_offsets[aid]):int(atom_offsets[aid + 1])]
        unique, counts = np.unique(locus_types[ids], return_counts=True)
        by_group = defaultdict(list)
        for numeric, count in zip(unique, counts):
            numeric, count = int(numeric), int(count)
            index = numeric // 1_000_000
            order = 3 if numeric % 1_000_000 >= 300_000 else 2
            by_group[(VIEWS[index], order)].append((numeric, count))
            type_counts[numeric]["union_area_px"] += area
            if not atom["input_complete"]:
                type_counts[numeric]["unknown_area_px"] += area
            else:
                type_counts[numeric]["within_type_single_locus_area_px" if count == 1 else "same_type_multi_locus_area_px"] += area
        for group, ledger in groups.items():
            entries = by_group[group]
            n_loci = sum(count for _, count in entries)
            pattern = "unknown" if not atom["input_complete"] else "none" if n_loci == 0 else "single" if n_loci == 1 else "multi"
            same = any(count > 1 for _, count in entries)
            different = len(entries) > 1
            ledger[pattern] += area
            if pattern != "unknown":
                if same:
                    ledger["same_type_multiple_loci"] += area
                if different:
                    ledger["different_type_conflict"] += area
                for numeric, count in entries:
                    if pattern == "single":
                        type_counts[numeric]["group_single_hit_area_px"] += area
                    if different:
                        type_counts[numeric]["different_type_conflict_area_px"] += area
            atom_records.append({"atom_id": aid, "view": group[0], "node_count": group[1], "pattern": pattern,
                                 "area_px": area, "locus_count": n_loci, "type_count": len(entries),
                                 "type_numeric": [n for n, _ in entries], "type_locus_counts": [n for _, n in entries],
                                 "same_type_multiple_loci": same, "different_type_conflict": different})
    group_records = []
    for (view, order), ledger in groups.items():
        if sum(ledger[k] for k in ("none", "single", "multi", "unknown")) != total:
            raise AssertionError("six-group disjoint area accounting failed")
        group_records.append({"view": view, "node_count": order, "support_area_px": total, **dict(ledger)})
    type_records = []
    for numeric, ledger in sorted(type_counts.items()):
        rec = reader.types[numeric]
        if ledger["union_area_px"] > total:
            raise AssertionError("type union exceeds source D area")
        type_records.append({"type_numeric": numeric, "type_key": rec["type_key"], "view": rec["view"],
                             "node_count": int(rec["node_count"]), **dict(ledger)})
    pq.write_table(pa.Table.from_pylist(atom_records), out / "engineering_atom_groups.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(group_records), out / "engineering_selection_summary.parquet", compression="zstd")
    if type_records:
        pq.write_table(pa.Table.from_pylist(type_records), out / "type_support_summary.parquet", compression="zstd")
    else:
        schema=pa.schema([(n,pa.string() if n in ('type_key','view') else pa.int64()) for n in
            ('type_numeric','type_key','view','node_count','union_area_px','group_single_hit_area_px',
             'within_type_single_locus_area_px','same_type_multi_locus_area_px','different_type_conflict_area_px','unknown_area_px')])
        pq.write_table(pa.Table.from_pylist([],schema=schema), out / "type_support_summary.parquet", compression="zstd")
    result = {"status": "complete", "groups": group_records, "type_count": len(type_records),
              "state_partition": "none/single/multi/unknown disjoint; conflict subcategories may overlap",
              "rules": "each view x node_count 2/3: all loci in that group; frozen before production",
              "area_unit": "0.5um square = 0.25um2", "scientific_primary_selected": False}
    c.write_json(out / "engineering_selection_summary.json", result)
    return result


def build_compact_junction_memberships(db_path, compact_dir):
    """Lossless real vertex -> observed CCC triangle -> spatial locus mapping."""
    out = Path(compact_dir)
    receipt = out / "junction_memberships.json"
    if receipt.exists():
        return c.read_json(receipt)
    reader = CompactReader(out)
    conn = sqlite3.connect(str(db_path), timeout=120)
    by_window = defaultdict(lambda: defaultdict(list))
    events = set()
    for junction_key, nodes, window_id in conn.execute("SELECT e.junction_key,e.region_ids_json,w.window_id FROM junction_events e JOIN junction_windows w USING(junction_key)"):
        by_window[window_id][tuple(json.loads(nodes))].append(junction_key)
        events.add(junction_key)
    conn.close()
    schema = pa.schema([("junction_key", pa.string()), ("locus_id", pa.int64()), ("window_ordinal", pa.int32()),
                        ("observation_ordinal", pa.int64()), ("view", pa.int32())])
    writer = pq.ParquetWriter(out / "junction_memberships.parquet", schema, compression="zstd")
    locus_links, observed_event_windows = set(), Counter()
    total = 0
    try:
        for ordinal, window in enumerate(reader.windows):
            mapping = by_window.get(window["window_id"])
            if not mapping:
                continue
            refs = np.load(out / "window_locus_refs" / f"w{ordinal:07d}.npy", mmap_mode="r")
            for batch in pq.ParquetFile(out / "observations" / f"w{ordinal:07d}.parquet").iter_batches(batch_size=65536,
                          columns=["a", "b", "c", "view", "relation_code", "observation_ordinal"]):
                a, b, cc, view, relation, obs = [col.to_numpy() for col in batch.columns]
                hits = np.flatnonzero((cc >= 0) & (relation == 13) & ((view == 0) | (view == 2)))
                rows = []
                for hit in hits:
                    for key in mapping.get((int(a[hit]), int(b[hit]), int(cc[hit])), ()):
                        locus_id = int(refs[obs[hit]])
                        rows.append({"junction_key": key, "locus_id": locus_id, "window_ordinal": ordinal,
                                     "observation_ordinal": int(obs[hit]), "view": int(view[hit])})
                        locus_links.add((key, locus_id, int(view[hit])))
                        observed_event_windows[(key, window["window_id"])] += 1
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                    total += len(rows)
    finally:
        writer.close()
    expected = {(key, window) for window, mapping in by_window.items() for keys in mapping.values() for key in keys}
    if set(observed_event_windows) != expected or any(number != 2 for number in observed_event_windows.values()):
        raise AssertionError("Each real junction/window must have both contact and typed-union CCC observations")
    _write_table(out / "junction_loci.parquet", [{"junction_key": key, "locus_id": locus, "view": view} for key, locus, view in sorted(locus_links)],
                 pa.schema([("junction_key", pa.string()), ("locus_id", pa.int64()), ("view", pa.int32())]))
    result = {"status": "complete", "events": len(events), "event_window_records": len(expected),
              "junction_observation_memberships": total, "junction_locus_memberships": len(locus_links),
              "meaning": "geometric subevents of CCC triangle footprints; no additional independent carrier or opportunity", "UTC": c.now()}
    c.write_json(receipt, result)
    return result
