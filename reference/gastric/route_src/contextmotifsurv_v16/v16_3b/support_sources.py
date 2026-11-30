"""Exact diagnostic attribution of the observed effective-support boundary.

This module never changes the observed support or production geometry. Invalid
closed pixel squares use eight-neighbour connectivity; exterior connectivity
and closed holes are topological descriptions, not histological diagnoses.
Source attribution applies only to exposed valid/invalid unit edges. Nearby
invalid cells buried behind another source cannot acquire an attribution.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from ..v16_3.spatial import PX, UM, AREA, WIDTH_PIXELS

SCHEMA = "contextmotifsurv.v16.v16_3b.support_sources.1"
SOURCE_BITS = {"exterior_connected": 1, "closed_hole": 2,
               "qualified_patch_background_unresolved": 4,
               "whole_patch_qc_exclusion": 8, "missing_image": 16,
               "roi_or_canvas_truncation": 32, "source_unresolved": 64}
STRUCTURE8 = np.ones((3, 3), dtype=np.uint8)
TILE = 896  # four complete 224-pixel patches; finite float buffers only


def external_connected(valid: np.ndarray) -> np.ndarray:
    """Small-array API for independent topology checks (eight neighbours)."""
    lab, _ = ndimage.label(~np.asarray(valid, dtype=bool), STRUCTURE8)
    edge = np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1])))
    edge = edge[edge != 0]
    return np.isin(lab, edge)


def _directions(valid: np.ndarray) -> np.ndarray:
    """Exposed edges of each invalid carrier cell: up/right/down/left bits."""
    out = np.zeros(valid.shape, dtype=np.uint8)
    out[1:, :] |= ((~valid[1:, :]) & valid[:-1, :]).astype(np.uint8)
    out[:, :-1] |= (((~valid[:, :-1]) & valid[:, 1:]).astype(np.uint8) << 1)
    out[:-1, :] |= (((~valid[:-1, :]) & valid[1:, :]).astype(np.uint8) << 2)
    out[:, 1:] |= (((~valid[:, 1:]) & valid[:, :-1]).astype(np.uint8) << 3)
    return out


@lru_cache(maxsize=4)
def _edge_shell(radius: int) -> tuple[tuple[int, int, int], ...]:
    """Offsets plus exposed-edge flags whose exact distances can be <= r."""
    lower2, upper2 = (radius - .5) ** 2, (radius + math.sqrt(.5)) ** 2
    bound = radius + 1
    out = []
    for dy in range(-bound, bound + 1):
        for dx in range(-bound, bound + 1):
            if not lower2 < dy * dy + dx * dx <= upper2:
                continue
            along_x = max(2 * abs(dx) - 1, 0) ** 2
            along_y = max(2 * abs(dy) - 1, 0) ** 2
            flags = ((1 if along_x + (-2 * dy + 1) ** 2 <= 4 * radius ** 2 else 0)
                     | (2 if along_y + (-2 * dx - 1) ** 2 <= 4 * radius ** 2 else 0)
                     | (4 if along_x + (-2 * dy - 1) ** 2 <= 4 * radius ** 2 else 0)
                     | (8 if along_y + (-2 * dx + 1) ** 2 <= 4 * radius ** 2 else 0))
            if flags:
                out.append((dy, dx, flags))
    return tuple(out)


def boundary_neighborhood_bits(valid: np.ndarray, invalid_source_bits: np.ndarray,
                               core: tuple[slice, slice], radius: int = WIDTH_PIXELS
                               ) -> np.ndarray:
    """Exact <=radius distance to exposed source edges, at every core centre.

    The caller supplies radius+1 halo pixels, including explicit invalid cells
    outside its canvas. Distances to carrier-cell centres bound distances to
    exposed edges by d-.sqrt(.5) and d+.5. The inconclusive lattice annulus is
    exhaustively tested against every exposed edge, using integer quarter-pixel
    squared distances. No nearest-source-only attribution is used.
    """
    valid = np.asarray(valid, dtype=bool)
    sources = np.asarray(invalid_source_bits, dtype=np.uint8)
    if valid.shape != sources.shape or np.any(sources[valid]):
        raise ValueError("source bits must describe invalid cells exclusively")
    y0, y1, _ = core[0].indices(valid.shape[0])
    x0, x1, _ = core[1].indices(valid.shape[1])
    if min(y0, x0, valid.shape[0] - y1, valid.shape[1] - x1) < radius + 1:
        raise ValueError("exact boundary distance requires radius+1 real halo")
    dirs = _directions(valid)
    core_valid = valid[core]
    out = np.zeros(core_valid.shape, dtype=np.uint8)
    prior = []
    for bit in SOURCE_BITS.values():
        carriers = (dirs != 0) & ((sources & bit) != 0)
        if not carriers.any():
            continue
        hit = None
        for prior_carriers, prior_hit in prior:
            if np.array_equal(carriers, prior_carriers):
                hit = prior_hit
                break
        if hit is None:
            distance = ndimage.distance_transform_edt(~carriers)[core]
            hit = core_valid & (distance <= radius - .5)
            unresolved = core_valid & ~hit & (distance <= radius + math.sqrt(.5))
            yy, xx = np.nonzero(unresolved)
            yy += y0
            xx += x0
            near = np.zeros(len(yy), dtype=bool)
            for dy, dx, edge_flags in _edge_shell(radius):
                # A source carrier can expose several unit edges. The flags
                # retain every edge whose analytic segment distance qualifies.
                near |= (((sources[yy + dy, xx + dx] & bit) != 0)
                         & ((dirs[yy + dy, xx + dx] & edge_flags) != 0))
            hit[(yy - y0)[near], (xx - x0)[near]] = True
            prior.append((carriers, hit))
        out[hit] |= bit
    return out


class _Union:
    def __init__(self, n):
        self.p = list(range(n))

    def add(self, n):
        start = len(self.p)
        self.p.extend(range(start, start + n))
        return np.arange(start, start + n, dtype=np.int32)

    def find(self, x):
        x = int(x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)

    def edge(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        take = (a != 0) & (b != 0) & (a != b)
        if take.any():
            for x, y in np.unique(np.stack((a[take], b[take]), axis=1), axis=0):
                self.union(x, y)


class SourceDiagnostics:
    """Lazy per-acquisition diagnostic with caches only in a new directory.

    ``classify_patch`` fits the V16-3B stream runner. ``patch_bits`` provides
    exact bitsets for a bounded independent verifier. Multiple labelings of one
    acquisition may sequentially reuse the same ``output_dir``.
    """
    def __init__(self, prepared, output_dir=None, tile_pixels=TILE):
        self.prepared = prepared
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is not None:
            if self.output_dir.resolve() == prepared.directory.resolve():
                raise ValueError("source diagnostics cannot write prepared production support")
            self.output_dir.mkdir(parents=True, exist_ok=True)
        if tile_pixels % PX:
            raise ValueError("source tiles must contain whole 224-pixel patches")
        self.tile = int(tile_pixels)
        self._ready = False
        self._tiles = OrderedDict()
        self._topology_patch_cache = OrderedDict()
        self.total = np.zeros(128, dtype=np.int64)
        self.role_totals = {name: np.zeros(128, dtype=np.int64) for name in ("interior", "interface", "exclusion_multi", "exclusion_outer_other")}
        self._seen = set()
        self._aggregate = {"effective_support_pixels": 0, "support_upper_pixels": 0,
                           "actual_interior_pixels": 0, "state_interface_further_limit_pixels": 0}

    def _prepare(self):
        if self._ready:
            return
        lookup = self.prepared.lookup
        nominal = pd.read_parquet(self.prepared.support.directory / "full_grid_core_only_patch_manifest.parquet")
        self.cause_grid = np.full(lookup.shape, SOURCE_BITS["source_unresolved"], dtype=np.uint8)
        reasons_col = next((x for x in ("qc_exclusion_reasons", "qc_reasons", "core_qc_reasons") if x in nominal), None)
        reasons = nominal[reasons_col].fillna("").astype(str) if reasons_col else pd.Series("", index=nominal.index)
        types = nominal.get("invalid_boundary_type", nominal.get("boundary_type", pd.Series("", index=nominal.index))).fillna("").astype(str)
        passed = nominal.qc_pass.to_numpy(bool)
        causes = np.where(passed, 4, 8).astype(np.uint8)
        missing = types.eq("missing_image").to_numpy() | reasons.str.contains("out_of_bounds|read_error|metrics_missing", regex=True).to_numpy()
        roi = types.str.contains("roi|truncation", case=False, regex=True).to_numpy()
        causes[~passed & missing] = 16
        causes[~passed & roi] = 32
        rr = nominal.global_grid_row.to_numpy(int)
        cc = nominal.global_grid_column.to_numpy(int)
        self.cause_grid[rr, cc] = causes
        if np.any(self.cause_grid[lookup >= 0] != 4):
            raise ValueError("qualified patch/source metadata disagree")
        self._metadata = {"schema_version": SCHEMA, "topology_connectivity": 8,
                          "topology_semantics": "closed invalid squares; exterior connected or closed hole; no biological inference",
                          "source_definition": "source of exposed valid/invalid unit boundary edge, never buried invalid cells",
                          "boundary_distance": "exact centre-to-unit-segment <=100um at 0.5um support positions",
                          "source_bits": SOURCE_BITS, "nominal_patches": len(nominal),
                          "qualified_patches": len(self.prepared.frame),
                          "qc_reasons_column": reasons_col,
                          "roi_caveat": "outside stored canvas is identifiable truncation; no biological ROI/whole-slide distinction without explicit metadata",
                          "background_caveat": "false pixels inside qualified patches are observed mask background; biological identity and QC causality unresolved",
                          "overlaps": "full seven-bit intersection histogram; single-source marginal areas overlap",
                          "actual_pixel_area_um2": AREA, "tile_pixels": self.tile,
                          "acquisition_dir": str(self.prepared.support.directory.resolve())}
        cache = self.output_dir / "topology_components.npz" if self.output_dir else None
        if cache is not None and cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                self.ext_offsets = saved["ext_offsets"]
                self.ext_labels = saved["ext_labels"]
                self.fullinvalid_exterior = saved["fullinvalid_exterior"]
            if len(self.ext_offsets) != len(self.prepared.frame) + 1 or self.fullinvalid_exterior.shape != lookup.shape:
                raise ValueError("source topology cache identity/shape mismatch")
            old = json.loads((self.output_dir / "source_definitions.json").read_text())
            if old["acquisition_dir"] != self._metadata["acquisition_dir"] or old["tile_pixels"] != self.tile:
                raise ValueError("source topology cache acquisition/tile mismatch")
            self._metadata = old
            self._ready = True
            return
        # Full-invalid patches have a single component and are compressed at
        # patch resolution. This is an exact topological optimization only.
        full, full_n = ndimage.label(lookup < 0, STRUCTURE8)
        union = _Union(int(full_n) + 1)
        nodes_per_patch = [None] * len(self.prepared.frame)
        labels_per_patch = [None] * len(self.prepared.frame)
        previous = np.zeros((lookup.shape[1], PX), dtype=np.int32)
        exterior_nodes = set()
        internal_components = 0
        for r in range(lookup.shape[0]):
            left = np.zeros(PX, dtype=np.int32)
            current = np.zeros_like(previous)
            for c in range(lookup.shape[1]):
                i = int(lookup[r, c])
                if i < 0:
                    top = bottom = right = first = np.full(PX, full[r, c], dtype=np.int32)
                else:
                    labels, number = ndimage.label(~self.prepared.support.patch(r, c), STRUCTURE8)
                    boundary_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
                    boundary_labels = boundary_labels[boundary_labels != 0]
                    nodes = union.add(len(boundary_labels))
                    mapping = np.zeros(number + 1, dtype=np.int32)
                    mapping[boundary_labels] = nodes
                    top, bottom = mapping[labels[0]], mapping[labels[-1]]
                    first, right = mapping[labels[:, 0]], mapping[labels[:, -1]]
                    nodes_per_patch[i], labels_per_patch[i] = nodes, boundary_labels
                    internal_components += number - len(boundary_labels)
                if c:
                    union.edge(first, left)
                    union.edge(first[1:], left[:-1])
                    union.edge(first[:-1], left[1:])
                if r:
                    union.edge(top, previous[c])
                    union.edge(top[1:], previous[c, :-1])
                    union.edge(top[:-1], previous[c, 1:])
                    if c and top[0] and previous[c - 1, -1]:
                        union.union(top[0], previous[c - 1, -1])
                    if c + 1 < lookup.shape[1] and top[-1] and previous[c + 1, 0]:
                        union.union(top[-1], previous[c + 1, 0])
                if r == 0:
                    exterior_nodes.update(top.tolist())
                if r + 1 == lookup.shape[0]:
                    exterior_nodes.update(bottom.tolist())
                if c == 0:
                    exterior_nodes.update(first.tolist())
                if c + 1 == lookup.shape[1]:
                    exterior_nodes.update(right.tolist())
                current[c], left = bottom, right
            previous = current
        exterior_roots = {union.find(x) for x in exterior_nodes if x}
        roots = np.asarray([union.find(x) for x in range(len(union.p))], dtype=np.int32)
        node_external = np.isin(roots, list(exterior_roots))
        node_external[0] = False
        self.fullinvalid_exterior = node_external[full]
        ext_values, offsets = [], [0]
        for local_labels, nodes in zip(labels_per_patch, nodes_per_patch):
            values = local_labels[node_external[nodes]]
            ext_values.append(values)
            offsets.append(offsets[-1] + len(values))
        self.ext_offsets = np.asarray(offsets, dtype=np.int64)
        self.ext_labels = np.concatenate(ext_values).astype(np.int32)
        component_roots = set(roots[1:].tolist())
        self._metadata.update({"invalid_exterior_connected_components": len(exterior_roots),
                               "invalid_closed_hole_components": len(component_roots - exterior_roots) + internal_components,
                               "compact_union_nodes": len(union.p) - 1,
                               "within_patch_closed_hole_components": internal_components})
        if cache is not None:
            np.savez_compressed(cache, ext_offsets=self.ext_offsets, ext_labels=self.ext_labels,
                                fullinvalid_exterior=self.fullinvalid_exterior)
            (self.output_dir / "source_definitions.json").write_text(json.dumps(self._metadata, indent=2, sort_keys=True) + "\n")
        self._ready = True

    def _invalid_patch_sources(self, r, c):
        key = (r, c)
        if key in self._topology_patch_cache:
            self._topology_patch_cache.move_to_end(key)
            return self._topology_patch_cache[key]
        i = int(self.prepared.lookup[r, c])
        if i < 0:
            out = np.full((PX, PX), int(self.cause_grid[r, c]) | (1 if self.fullinvalid_exterior[r, c] else 2), dtype=np.uint8)
        else:
            invalid = ~self.prepared.support.patch(r, c)
            labels, _ = ndimage.label(invalid, STRUCTURE8)
            external_ids = self.ext_labels[self.ext_offsets[i]:self.ext_offsets[i + 1]]
            external = np.isin(labels, external_ids)
            out = np.where(invalid, 4 | np.where(external, 1, 2), 0).astype(np.uint8)
        self._topology_patch_cache[key] = out
        while len(self._topology_patch_cache) > 96:
            self._topology_patch_cache.popitem(last=False)
        return out

    def _read_sources(self, y0, y1, x0, x1):
        h, w = self.prepared.support.shape
        out = np.full((y1 - y0, x1 - x0), 1 | 32, dtype=np.uint8)
        for r in range(max(0, y0) // PX, (min(h, y1) + PX - 1) // PX):
            for c in range(max(0, x0) // PX, (min(w, x1) + PX - 1) // PX):
                ya, yb = max(y0, r * PX), min(y1, (r + 1) * PX)
                xa, xb = max(x0, c * PX), min(x1, (c + 1) * PX)
                out[ya - y0:yb - y0, xa - x0:xb - x0] = self._invalid_patch_sources(r, c)[ya - r * PX:yb - r * PX, xa - c * PX:xb - c * PX]
        return out

    def _tile_bits(self, ty, tx):
        key = (ty, tx)
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        path = self.output_dir / f"source_bits_y{ty:06d}_x{tx:06d}.npz" if self.output_dir else None
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as saved:
                bits = saved["bits"]
        else:
            h, w = self.prepared.support.shape
            y, x = ty * self.tile, tx * self.tile
            hh, ww = min(self.tile, h - y), min(self.tile, w - x)
            halo = WIDTH_PIXELS + 1
            source = self._read_sources(y - halo, y + hh + halo, x - halo, x + ww + halo)
            bits = boundary_neighborhood_bits(source == 0, source, (slice(halo, halo + hh), slice(halo, halo + ww)))
            if path is not None:
                np.savez_compressed(path, bits=bits)
        self._tiles[key] = bits
        while len(self._tiles) > 8:
            self._tiles.popitem(last=False)
        return bits

    def patch_bits(self, index):
        self._prepare()
        row = self.prepared.frame.iloc[index]
        y, x = int(row.global_grid_row) * PX, int(row.global_grid_column) * PX
        tile = self._tile_bits(y // self.tile, x // self.tile)
        return tile[y % self.tile:y % self.tile + PX, x % self.tile:x % self.tile + PX]

    def classify_patch(self, index, mask, clear, tokens):
        bits = self.patch_bits(index)
        if bits.shape != mask.shape or np.any(bits[~mask]) or not np.array_equal((bits == 0) & mask, mask & clear):
            raise RuntimeError("source-boundary neighborhood union differs from exact production support clearance")
        interior = int(np.count_nonzero((tokens >= 10) & (tokens < 100)))
        upper = int(np.count_nonzero(mask & clear))
        if interior > upper:
            raise RuntimeError("actual interior exceeds label-independent support upper bound")
        histogram = np.bincount(bits[mask], minlength=128).astype(np.int64)
        output = {"support_upper_pixels": upper,
                  "support_boundary_limited_pixels": int(mask.sum()) - upper,
                  "state_interface_further_limit_pixels": upper - interior}
        for name, bit in SOURCE_BITS.items():
            output["boundary_near_" + name + "_pixels"] = int(histogram[(np.arange(128) & bit) != 0].sum())
        for number, count in enumerate(histogram):
            if count:
                output[f"boundary_intersection_bits_{number:03d}_pixels"] = int(count)
        role_masks = {"interior": (tokens >= 10) & (tokens < 100),
                      "interface": tokens >= 100, "exclusion_multi": tokens == 2,
                      "exclusion_outer_other": tokens == 1}
        for role, selected in role_masks.items():
            local = np.bincount(bits[selected & mask], minlength=128).astype(np.int64)
            self.role_totals[role] += local
            for name, bit in SOURCE_BITS.items():
                output[role + "_boundary_near_" + name + "_pixels"] = int(local[(np.arange(128) & bit) != 0].sum())
            for number, count in enumerate(local):
                if count:
                    output[f"{role}_boundary_intersection_bits_{number:03d}_pixels"] = int(count)
        if index in self._seen:
            raise ValueError("each source-diagnostic instance must aggregate a patch only once")
        self._seen.add(index)
        self.total += histogram
        self._aggregate["effective_support_pixels"] += int(mask.sum())
        self._aggregate["support_upper_pixels"] += upper
        self._aggregate["actual_interior_pixels"] += interior
        self._aggregate["state_interface_further_limit_pixels"] += upper - interior
        return output

    def summary(self):
        self._prepare()
        return {**self._metadata, **self._aggregate,
                "patches_aggregated": len(self._seen),
                "intersection_counts": {str(i): int(n) for i, n in enumerate(self.total)},
                "marginal_counts": {name: int(self.total[(np.arange(128) & bit) != 0].sum()) for name, bit in SOURCE_BITS.items()},
                "role_intersection_counts": {role: {str(i): int(n) for i, n in enumerate(hist)} for role, hist in self.role_totals.items()},
                "role_marginal_counts": {role: {name: int(hist[(np.arange(128) & bit) != 0].sum()) for name, bit in SOURCE_BITS.items()} for role, hist in self.role_totals.items()}}

    def finish(self):
        # Label-independent topology and bit tiles can be shared across models;
        # the caller writes this labeling-specific summary in its own task slot.
        return self.summary()
