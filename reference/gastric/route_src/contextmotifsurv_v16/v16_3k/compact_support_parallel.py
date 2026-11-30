"""Optional deterministic shard-parallel exact footprint measurement.

Workers independently measure committed compact locus shards against the same
immutable support factorization. A single merger preserves original locus IDs,
constructs bounded dense/CSR indexes and publishes complete.json last. Worker
completion order is immaterial. This module launches no additional processes.
"""
from __future__ import annotations

import fcntl
import itertools
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as c
from .compact_support import SCHEMA, SupportFactorization, _grid, _reverse_memberships, _write_table
from .motifs import CONTRACT, VIEWS

SHARD_SCHEMA = pa.schema([
    ("locus_id", pa.int64()), ("type_numeric", pa.int32()),
    ("footprint_area_px", pa.int64()), ("footprint_components", pa.int64()),
    ("region_ids", pa.list_(pa.int32())), ("region_area_px", pa.list_(pa.int64())),
    ("atom_ids", pa.list_(pa.int32())), ("x_moment2", pa.int64()), ("y_moment2", pa.int64())])


def _column(batch, name):
    return batch.column(batch.schema.get_field_index(name)).to_numpy()


def _list_array(values, counts, dtype):
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    return pa.ListArray.from_arrays(pa.array(offsets), pa.array(values, type=dtype))


def _bounded_list_batches(parquet, list_column, row_budget, reference_budget):
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=row_budget):
        offsets = batch.column(batch.schema.get_field_index(list_column)).offsets.to_numpy()
        begin = 0
        while begin < batch.num_rows:
            stop = min(batch.num_rows, int(np.searchsorted(offsets, offsets[begin] + reference_budget, side="right")) - 1)
            stop = max(begin + 1, stop)
            yield batch.slice(begin, stop - begin)
            begin = stop


class FootprintKernel:
    """Vectorized exact simple-atom unions; general geometry remains exact."""
    def __init__(self, compact_dir, factor_dir):
        self.compact_dir, self.factor_dir = Path(compact_dir), Path(factor_dir)
        self.windows = pq.read_table(self.compact_dir / "windows.parquet").to_pylist()
        self.factors = f = SupportFactorization(factor_dir)
        f.load_topology()
        self.window_cells = [((w["i"], w["j"]), (w["i"] + 1, w["j"]), (w["i"], w["j"] + 1), (w["i"] + 1, w["j"] + 1)) for w in self.windows]
        groups = defaultdict(list)
        for atom in f.atoms:
            groups[atom["region_id"]].append(atom["atom_id"])
        max_region = max(groups, default=-1)
        self.simple_atom = np.full(max_region + 2, -1, np.int64)
        self.padding_region = max_region + 1
        self.padding_atom = len(f.atoms)
        self.simple_atom[-1] = self.padding_atom
        for region, atoms in groups.items():
            if len(atoms) == 1 and f._fragment_counts[atoms[0]] == 1:
                self.simple_atom[region] = atoms[0]
        self.area = np.r_[f.area, 0]
        self.x_moment2 = np.r_[f.x_moment2, 0]
        self.y_moment2 = np.r_[f.y_moment2, 0]
        if (self.padding_atom + 1) ** 2 > np.iinfo(np.int64).max:
            raise OverflowError("Exact atom pair encoding exceeds int64")
        self.pair_base = self.padding_atom + 1
        self.contact_codes = np.array(sorted(a * self.pair_base + b for a, links in f.neighbor_edges.items() for b, _ in links), np.int64)
        self._cells = lru_cache(maxsize=4096)(self._cells_uncached)
        self._region_support = lru_cache(maxsize=65536)(self._region_support_uncached)
        self._components = lru_cache(maxsize=32768)(f.component_count)
        self.simple_rows = self.general_rows = 0

    def _cells_uncached(self, ordinals):
        return tuple(sorted({cell for ordinal in ordinals for cell in self.window_cells[ordinal]}))

    def reset_caches(self):
        self._cells.cache_clear()
        self._region_support.cache_clear()
        self._components.cache_clear()

    def _region_support_uncached(self, region, ordinals):
        f = self.factors
        ids = tuple(sorted(f.atom_lookup[(region, i, j)] for i, j in self._cells(ordinals) if (region, i, j) in f.atom_lookup))
        return ids, sum(int(f.area[i]) for i in ids), sum(int(f.x_moment2[i]) for i in ids), sum(int(f.y_moment2[i]) for i in ids)

    def _contact(self, a, b):
        code = np.minimum(a, b) * self.pair_base + np.maximum(a, b)
        if not len(self.contact_codes):
            return np.zeros(len(a), bool)
        pos = np.searchsorted(self.contact_codes, code)
        valid = pos < len(self.contact_codes)
        hit = np.zeros(len(a), bool)
        hit[valid] = self.contact_codes[pos[valid]] == code[valid]
        return hit

    def measure_batch(self, batch):
        n = batch.num_rows
        regions = np.column_stack([_column(batch, key) for key in ("a", "b", "c")]).astype(np.int32)
        node_counts = 2 + (regions[:, 2] >= 0).astype(np.int32)
        padded_regions = np.where(regions >= 0, regions, self.padding_region)
        atoms = self.simple_atom[padded_regions]
        simple = np.all(atoms >= 0, axis=1)
        simple_indices = np.flatnonzero(simple)
        area, cc, xm, ym = [np.zeros(n, np.int64) for _ in range(4)]
        source_area = np.zeros((n, 3), np.int64)
        atom_counts = node_counts.copy()
        simple_atoms = atoms[simple]
        if len(simple_indices):
            source_area[simple] = self.area[simple_atoms]
            area[simple] = source_area[simple].sum(axis=1)
            xm[simple] = self.x_moment2[simple_atoms].sum(axis=1)
            ym[simple] = self.y_moment2[simple_atoms].sum(axis=1)
            edge_count = sum(self._contact(simple_atoms[:, a], simple_atoms[:, b]).astype(np.int32) for a, b in ((0, 1), (0, 2), (1, 2)))
            cc[simple] = np.maximum(1, node_counts[simple] - edge_count)
        complex_atoms = {}
        window_lists = batch.column(batch.schema.get_field_index("window_ordinals"))
        for index in np.flatnonzero(~simple):
            selected_regions = regions[index, :node_counts[index]]
            ordinals = tuple(sorted(window_lists[int(index)].as_py()))
            # A very large exact locus remains queryable, but its full witness
            # key is not retained in thousands of independent LRU entries.
            if len(ordinals) > 2048:
                cells = self._cells_uncached(ordinals)
                f = self.factors
                supports = []
                for region in selected_regions:
                    ids = tuple(sorted(f.atom_lookup[(int(region), i, j)] for i, j in cells if (int(region), i, j) in f.atom_lookup))
                    supports.append((ids, sum(int(f.area[a]) for a in ids), sum(int(f.x_moment2[a]) for a in ids), sum(int(f.y_moment2[a]) for a in ids)))
            else:
                supports = [self._region_support(int(region), ordinals) for region in selected_regions]
            ids = tuple(sorted(atom for value in supports for atom in value[0]))
            complex_atoms[int(index)] = ids
            atom_counts[index] = len(ids)
            area[index] = sum(value[1] for value in supports)
            cc[index] = self._components(ids) if len(ids) <= 2048 else self.factors.component_count(ids)
            xm[index] = sum(value[2] for value in supports)
            ym[index] = sum(value[3] for value in supports)
            source_area[index, :node_counts[index]] = [value[1] for value in supports]
        if np.any(area <= 0) or np.any(cc <= 0) or not np.array_equal(source_area.sum(axis=1), area):
            raise AssertionError("Exact footprint area/CC/source conservation failed")
        if np.any(source_area[:, :2] <= 0) or np.any(source_area[node_counts == 3, 2] <= 0):
            raise AssertionError("A participating region has empty exact support")
        atom_offsets = np.r_[0, np.cumsum(atom_counts)].astype(np.int64)
        if atom_offsets[-1] > np.iinfo(np.int32).max:
            raise OverflowError("One footprint batch exceeds Arrow list offset capacity")
        flat_atoms = np.empty(int(atom_offsets[-1]), np.int32)
        if len(simple_indices):
            sorted_atoms = np.sort(simple_atoms, axis=1)
            for position in range(3):
                valid = node_counts[simple_indices] > position
                flat_atoms[atom_offsets[simple_indices[valid]] + position] = sorted_atoms[valid, position]
        for index, ids in complex_atoms.items():
            flat_atoms[atom_offsets[index]:atom_offsets[index + 1]] = ids
        membership = np.arange(3)[None, :] < node_counts[:, None]
        columns = {
            "locus_id": pa.array(_column(batch, "locus_id"), type=pa.int64()),
            "type_numeric": pa.array(_column(batch, "type_numeric"), type=pa.int32()),
            "footprint_area_px": pa.array(area), "footprint_components": pa.array(cc),
            "region_ids": _list_array(regions[membership], node_counts, pa.int32()),
            "region_area_px": _list_array(source_area[membership], node_counts, pa.int64()),
            "atom_ids": pa.ListArray.from_arrays(pa.array(atom_offsets.astype(np.int32)), pa.array(flat_atoms)),
            "x_moment2": pa.array(xm), "y_moment2": pa.array(ym)}
        self.simple_rows += len(simple_indices)
        self.general_rows += n - len(simple_indices)
        return pa.Table.from_arrays([columns[name] for name in SHARD_SCHEMA.names], schema=SHARD_SCHEMA)


def measure_footprint_shard(compact_dir, factor_dir, output_dir, shard_index, kernel=None):
    """Independent worker: exactly one source shard, committed atomically."""
    compact_dir, output_dir = Path(compact_dir), Path(output_dir)
    summary = c.read_json(compact_dir / "complete.json")
    shard = summary["locus_shards"][int(shard_index)]
    directory = output_dir / "parallel_shards"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"f{int(shard_index):07d}.parquet"
    receipt = destination.with_suffix(".json")
    with destination.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = {"source_file": shard["file"], "source_bytes": Path(shard["file"]).stat().st_size,
                    "first_locus_id": shard["first_locus_id"], "stop_locus_id": shard["stop_locus_id"], "loci": shard["loci"]}
        if receipt.exists():
            result = c.read_json(receipt)
            if result["input"] != identity or not destination.exists():
                raise ValueError("Footprint shard source mismatch")
            return result
        kernel = kernel or FootprintKernel(compact_dir, factor_dir)
        if kernel.compact_dir.resolve() != compact_dir.resolve() or kernel.factor_dir.resolve() != Path(factor_dir).resolve():
            raise ValueError("Supplied footprint kernel input identity mismatch")
        simple_before, general_before = kernel.simple_rows, kernel.general_rows
        pending = destination.with_suffix(".pending.parquet")
        started, count, references = time.monotonic(), 0, 0
        writer = pq.ParquetWriter(pending, SHARD_SCHEMA, compression="zstd", compression_level=3)
        try:
            for batch in _bounded_list_batches(shard["file"], "window_ordinals", 16384, 100000):
                # Arrow list buffers retain compact witnesses. General rows are
                # decoded singly; no Python all-locus witness lists are created.
                table = kernel.measure_batch(batch)
                ids = table["locus_id"].to_numpy()
                expected = np.arange(shard["first_locus_id"] + count, shard["first_locus_id"] + count + len(ids))
                if not np.array_equal(ids, expected):
                    raise AssertionError("Source shard locus IDs are not dense in declared order")
                writer.write_table(table)
                count += len(ids)
                references += len(table["atom_ids"].combine_chunks().values)
        finally:
            writer.close()
        if count != shard["loci"]:
            raise AssertionError("Footprint shard cardinality mismatch")
        pending.replace(destination)
        result = {"status": "complete", "schema": SCHEMA, "input": identity, "file": str(destination),
                  "shard_index": int(shard_index), "loci": count, "atom_memberships": references,
                  "simple_rows": kernel.simple_rows - simple_before, "general_rows": kernel.general_rows - general_before,
                  "wall_seconds": time.monotonic() - started, "output_bytes": destination.stat().st_size, "UTC": c.now()}
        c.write_json(receipt, result)
        return result


def measure_footprint_shards(compact_dir, factor_dir, output_dir, shard_indices):
    """Worker wrapper for deterministic assigned indices; caller owns pool cap."""
    kernel = FootprintKernel(compact_dir, factor_dir)
    return [measure_footprint_shard(compact_dir, factor_dir, output_dir, index, kernel) for index in shard_indices]


def merge_footprint_shards(db_path, compact_dir, factor_dir, output_dir):
    """Single deterministic merger; failed/missing shards never become zeros."""
    compact_dir, output_dir = Path(compact_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "measurement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output_dir / "complete.json").exists():
            return c.read_json(output_dir / "complete.json")
        summary = c.read_json(compact_dir / "complete.json")
        if Path(factor_dir).resolve() != output_dir.resolve():
            raise ValueError("Final indexes must accompany their original factorization")
        factors = SupportFactorization(factor_dir)
        n = summary["loci"]
        receipts = []
        for index, shard in enumerate(summary["locus_shards"]):
            receipt = output_dir / "parallel_shards" / f"f{index:07d}.json"
            if not receipt.exists():
                raise ValueError(f"Exact footprint shard {index} is not complete")
            result = c.read_json(receipt)
            if result["status"] != "complete" or result["input"]["first_locus_id"] != shard["first_locus_id"] or result["input"]["stop_locus_id"] != shard["stop_locus_id"]:
                raise AssertionError("Footprint shard identity is inconsistent")
            receipts.append(result)
        start_time = time.monotonic()
        offsets = np.lib.format.open_memmap(output_dir / "locus_atom_offsets.npy", mode="w+", dtype=np.int64, shape=(n + 1,))
        offsets[0] = 0
        arrays = {name: np.lib.format.open_memmap(output_dir / (name + ".npy"), mode="w+", dtype=dtype, shape=(n,))
                  for name, dtype in (("locus_type_numeric", np.int32), ("footprint_area_px", np.int64), ("footprint_components", np.int64), ("x_moment2", np.int64), ("y_moment2", np.int64))}
        locus_count = ref_count = 0
        measurement_shards = []
        with (output_dir / "locus_atoms.i32").open("wb") as raw:
            for result in receipts:
                for batch in _bounded_list_batches(result["file"], "atom_ids", 65536, 1000000):
                    ids = _column(batch, "locus_id")
                    stop = locus_count + len(ids)
                    if not np.array_equal(ids, np.arange(locus_count, stop)):
                        raise AssertionError("Merged footprint locus IDs do not conserve dense source order")
                    atoms = batch.column(batch.schema.get_field_index("atom_ids"))
                    local_offsets = atoms.offsets.to_numpy()
                    flat_atoms = atoms.values.to_numpy()[int(local_offsets[0]):int(local_offsets[-1])]
                    counts = np.diff(local_offsets)
                    offsets[locus_count + 1:stop + 1] = ref_count + np.cumsum(counts)
                    for name in arrays:
                        source = "type_numeric" if name == "locus_type_numeric" else name
                        arrays[name][locus_count:stop] = _column(batch, source)
                    raw.write(flat_atoms.astype(np.int32, copy=False).tobytes())
                    locus_count, ref_count = stop, ref_count + len(flat_atoms)
                measurement_shards.append({"file": result["file"], "first_locus_id": result["input"]["first_locus_id"],
                                           "stop_locus_id": result["input"]["stop_locus_id"], "loci": result["loci"]})
                raw.flush()
                offsets.flush()
                for array in arrays.values():
                    array.flush()
                c.write_json(output_dir / "parallel_merge_progress.json", {"loci": locus_count, "total_loci": n, "atom_memberships": ref_count, "UTC": c.now()})
        if locus_count != n or ref_count != sum(r["atom_memberships"] for r in receipts):
            raise AssertionError("Merged footprint cardinality mismatch")
        if _reverse_memberships(output_dir, n, len(factors.atoms)) != ref_count:
            raise AssertionError("Reverse membership cardinality mismatch")
        ao = np.load(output_dir / "atom_locus_offsets.npy", mmap_mode="r")
        al = np.memmap(output_dir / "atom_loci.i64", mode="r", dtype=np.int64, shape=(ref_count,)) if ref_count else np.empty(0, np.int64)
        overlaps = Counter()
        for atom in factors.atoms:
            aid, area = atom["atom_id"], atom["area_px"]
            ids = al[int(ao[aid]):int(ao[aid + 1])]
            counts = np.zeros(6, np.int64)
            for begin in range(0, len(ids), 65536):
                types = arrays["locus_type_numeric"][ids[begin:begin + 65536]]
                family = (types // 1_000_000) * 2 + ((types % 1_000_000) >= 300_000)
                counts += np.bincount(family, minlength=6)
            total, families = len(ids), int(np.count_nonzero(counts))
            overlaps[("all_candidates", "all", 0, "none" if total == 0 else "single" if total == 1 else "multiple")] += area
            overlaps[("cross_family", "all", 0, "none" if families == 0 else "one_family" if families == 1 else "multiple_families")] += area
            for index, count in enumerate(counts):
                overlaps[("within_family", VIEWS[index // 2], index % 2 + 2, "none" if count == 0 else "single" if count == 1 else "multiple")] += area
        rows = [{"scope": k[0], "view": k[1], "node_count": k[2], "pattern": k[3], "area_px": v} for k, v in sorted(overlaps.items())]
        _write_table(output_dir / "membership_overlap_summary.parquet", rows,
                     pa.schema([("scope", pa.string()), ("view", pa.string()), ("node_count", pa.int32()), ("pattern", pa.string()), ("area_px", pa.int64())]))
        result = {"contract": CONTRACT, "schema": SCHEMA, "status": "measured_exact_0p5um", "loci_measured": n,
                  "support_area_px": int(factors.area.sum()), "support_area_um2": int(factors.area.sum()) * .25,
                  "atoms": len(factors.atoms), "atom_memberships": ref_count, "measurement_shards": measurement_shards,
                  "input_unknown_area_px": 0, "area_is_Q": False, "cell_opportunities": "not_measured",
                  "footprint_definition": "exact participating region D union over all locus witness windows",
                  "atom_loci_order": "ascending locus_id; each atom/locus pair once", "measurement_execution": "independent exact source shards with deterministic ID-order merge",
                  "merge_seconds": time.monotonic() - start_time, "output_bytes": sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file()),
                  "primary_host": "primary_context_not_frozen", "UTC": c.now()}
        c.write_json(output_dir / "complete.json", result)
        return result
