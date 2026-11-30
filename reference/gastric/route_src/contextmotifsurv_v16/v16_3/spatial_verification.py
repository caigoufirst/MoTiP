"""Independent V16-3 region, geometry and shifted-anchor verification.

All 648 region tasks and 48 geometry tasks are explicitly enumerated.  This
module reads only stored masks, labels and outputs.  No fitting, WSI access,
UNI calls or new acceptance threshold is introduced.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import common as c

ROOT = c.RESULT / "spatial"
VERIFY = c.RESULT / "spatial_verification"
OFFSETS = ((56, 0), (0, 56), (56, 56))
ROLE_COLUMNS = ("interior", "interface", "exclusion_multi", "exclusion_outer_other")
BITCOUNT = np.array([int(value).bit_count() for value in range(256)], dtype=np.int64)


def _latest(task):
    found, index = None, 1
    while True:
        path = ROOT / task / f"attempt{index:03d}" / "attempt.json"
        if not path.is_file():
            break
        if c.load_json(path)["status"] == "complete":
            found = path.parent
        index += 1
    return found


class Support:
    def __init__(self, directory):
        self.directory = Path(directory)
        meta = c.load_json(self.directory / "support_preparation.json")
        acquisition = Path(meta["acquisition_dir"])
        self.meta = c.load_json(acquisition / "support_raster.json")
        self.packed = np.load(acquisition / "effective_core_support_global_0p5um.packbits.npy", mmap_mode="r")
        self.frame = pd.read_parquet(self.directory / "valid_patch_support.parquet")
        self.h, self.w = self.meta["unpacked_shape"]
        self.lookup = {(int(row.global_grid_row), int(row.global_grid_column)): i
                       for i, row in enumerate(self.frame.itertuples(index=False))}
        self.areas, self.edges, self.segments, self.checks = self._independent_contacts()

    def patch(self, r, col):
        if not (0 <= r < self.h // 224 and 0 <= col < self.w // 224):
            return np.zeros((224, 224), dtype=bool)
        return np.unpackbits(self.packed[r * 224:(r + 1) * 224, col * 28:(col + 1) * 28],
                             axis=1, bitorder="little").astype(bool)

    def rectangle(self, y0, y1, x0, x1):
        result = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        a, b, l, r = max(y0, 0), min(y1, self.h), max(x0, 0), min(x1, self.w)
        if a < b and l < r:
            first, last = l // 8, (r + 7) // 8
            bits = np.unpackbits(self.packed[a:b, first:last], axis=1, bitorder="little")
            result[a - y0:b - y0, l - x0:r - x0] = bits[:, l - first * 8:r - first * 8]
        return result

    def _independent_contacts(self):
        n = len(self.frame)
        areas = np.zeros(n, dtype=np.int64)
        boundaries = np.empty((n, 4, 224), dtype=bool)
        for i, row in enumerate(self.frame.itertuples(index=False)):
            mask = self.patch(int(row.global_grid_row), int(row.global_grid_column))
            areas[i] = int(mask.sum())
            boundaries[i] = [mask[:, 0], mask[:, -1], mask[0], mask[-1]]
        edges, segments = [], []
        for i, row in enumerate(self.frame.itertuples(index=False)):
            r, col = int(row.global_grid_row), int(row.global_grid_column)
            for dr, dc, ia, ib in ((0, 1, 1, 0), (1, 0, 3, 2)):
                j = self.lookup.get((r + dr, col + dc))
                if j is None:
                    continue
                common = np.flatnonzero(boundaries[i, ia] & boundaries[j, ib])
                if not len(common):
                    continue
                edges.append((i, j, int(len(common))))
                groups = np.split(common, np.flatnonzero(np.diff(common) != 1) + 1)
                for group in groups:
                    start, stop = int(group[0]), int(group[-1] + 1)
                    if dc:
                        segments.append((i, j, (col + 1) * 224, r * 224 + start,
                                         (col + 1) * 224, r * 224 + stop))
                    else:
                        segments.append((i, j, col * 224 + start, (r + 1) * 224,
                                         col * 224 + stop, (r + 1) * 224))
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 3)
        segments = np.asarray(segments, dtype=np.int64).reshape(-1, 6)
        saved = pd.read_parquet(self.directory / "actual_patch_contacts.parquet")
        saved_segments = pd.read_parquet(self.directory / "actual_contact_segments.parquet")
        checks = {"support_area_exact": np.array_equal(areas, self.frame.effective_support_pixels),
                  "physical_area_exact": np.array_equal(areas * .25, self.frame.actual_valid_tissue_area_um2),
                  "contacts_exact": np.array_equal(edges[:, :2], saved[["patch_a", "patch_b"]].to_numpy())
                  and np.array_equal(edges[:, 2] * .5, saved.length_um),
                  "contact_segments_exact": np.array_equal(segments, saved_segments[["patch_a", "patch_b", "x0_px", "y0_px", "x1_px", "y1_px"]].to_numpy())}
        return areas, edges, segments, {k: bool(v) for k, v in checks.items()}


def _regions(support, directory):
    patch = pd.read_parquet(directory / "patch_region_mapping.parquet")
    regions = pd.read_parquet(directory / "regions.parquet").sort_values("region_id")
    rag = pd.read_parquet(directory / "region_adjacency.parquet")
    summary = c.load_json(directory / "region_summary.json")
    labels = patch.final_global_state.to_numpy(dtype=int)
    got = patch.region_id.to_numpy(dtype=int)
    a, b = support.edges[:, 0], support.edges[:, 1]
    same = labels[a] == labels[b]
    graph = coo_matrix((np.ones(int(same.sum()), dtype=bool), (a[same], b[same])), shape=(len(labels), len(labels))).tocsr()
    nregions, cc = connected_components(graph, directed=False)
    # Canonical component order is the minimum canonical patch row.
    minimum = np.full(nregions, len(labels), dtype=np.int64)
    np.minimum.at(minimum, cc, np.arange(len(labels)))
    remap = np.empty(nregions, dtype=np.int64)
    remap[np.argsort(minimum)] = np.arange(nregions)
    expected = remap[cc]
    counts = np.bincount(expected, minlength=nregions)
    pixels = np.bincount(expected, weights=support.areas, minlength=nregions).astype(np.int64)
    states = labels[np.sort(minimum)]
    expected_rag = defaultdict(int)
    for i, j, length in support.edges:
        ra, rb = int(expected[i]), int(expected[j])
        if ra != rb:
            expected_rag[tuple(sorted((ra, rb)))] += int(length)
    actual_rag = {(int(r.region_a), int(r.region_b)): float(r.shared_boundary_um) for r in rag.itertuples(index=False)}
    checks = {**support.checks,
              "patch_keys_exact": np.array_equal(patch.patch_id, support.frame.patch_id),
              "complete_component_memberships_exact": np.array_equal(expected, got),
              "region_count_exact": len(regions) == nregions == summary["region_count"],
              "region_patch_counts_exact": np.array_equal(regions.valid_patch_count, counts),
              "region_support_pixels_exact": np.array_equal(regions.effective_support_pixels, pixels),
              "region_areas_exact": np.array_equal(regions.area_um2, pixels * .25),
              "region_states_exact": np.array_equal(regions.final_global_state, states),
              "RAG_lengths_exact": actual_rag == {key: value * .5 for key, value in expected_rag.items()},
              "RAG_positive_and_unique": len(actual_rag) == len(rag) and all(v > 0 for v in actual_rag.values()),
              "total_area_exact": int(pixels.sum()) == int(support.areas.sum()) == summary["total_support_pixels"],
              "small_region_pixels_exact": int(pixels[counts < 3].sum()) == summary["small_region_support_pixels"]}
    return {"checks": {k: bool(v) for k, v in checks.items()}, "patches": len(patch),
            "regions": nregions, "RAG_edges": len(expected_rag), "anchor_pixels": int(pixels.sum())}, patch


def _interfaces(support, patch, geo):
    """Rebuild endpoint-sharing components with a sparse segment graph."""
    region = patch.region_id.to_numpy(int)
    seg = support.segments
    pair = np.sort(np.column_stack((region[seg[:, 0]], region[seg[:, 1]])), axis=1)
    keep = pair[:, 0] != pair[:, 1]
    seg, pair = seg[keep], pair[keep]
    adjacency_a, adjacency_b, endpoint_first = [], [], {}
    for i, (coords, p) in enumerate(zip(seg, pair)):
        for x, y in ((coords[2], coords[3]), (coords[4], coords[5])):
            key = (int(p[0]), int(p[1]), int(x), int(y))
            previous = endpoint_first.get(key)
            if previous is None:
                endpoint_first[key] = i
            else:
                adjacency_a.append(i)
                adjacency_b.append(previous)
    graph = coo_matrix((np.ones(len(adjacency_a), dtype=bool), (adjacency_a, adjacency_b)), shape=(len(seg), len(seg))).tocsr()
    ncomp, comp = connected_components(graph, directed=False)
    saved = pd.read_parquet(geo / "shared_interface_segments.parquet")
    saved_ids = saved.interface_id.to_numpy(int)
    comps = pd.read_parquet(geo / "shared_interface_components.parquet")
    checks = {"all_interface_segments_from_actual_support_exact": np.array_equal(seg, saved[["patch_a", "patch_b", "x0_px", "y0_px", "x1_px", "y1_px"]].to_numpy()),
              "all_interface_region_pairs_exact": np.array_equal(pair, saved[["region_a", "region_b"]].to_numpy())}
    if len(saved_ids) == len(comp):
        partition = pd.DataFrame({"expected": comp, "saved": saved_ids})
        checks["all_interface_connected_components_exact"] = (partition.groupby("expected").saved.nunique().max() <= 1
            and partition.groupby("saved").expected.nunique().max() <= 1) if len(partition) else len(comps) == 0
    else:
        checks["all_interface_connected_components_exact"] = False
    checks["interface_count_exact"] = ncomp == len(comps)
    return seg, pair, comp, {k: bool(v) for k, v in checks.items()}


def _tokens(geo, summary, index):
    chunk = next(row for row in summary["chunks"] if row["begin"] <= index < row["end"])
    with np.load(geo / chunk["filename"]) as source:
        return source["tokens"][index - chunk["begin"]]


def _square_clearance_oracle(support, row, col):
    """Exact closed-square distance using an independent doubled-grid EDT.

    Every invalid pixel square occupies nine 0.25um lattice vertices. The
    nearest point from a support pixel centre is always among these vertices,
    including edge midpoints. A 201 pixel halo covers a 100um query exactly.
    """
    halo = 201
    mask = support.rectangle(row * 224 - halo, (row + 1) * 224 + halo,
                             col * 224 - halo, (col + 1) * 224 + halo)
    invalid = ~mask
    fine = np.ones((2 * mask.shape[0] + 1, 2 * mask.shape[1] + 1), dtype=bool)
    for iy in range(3):
        for ix in range(3):
            fine[iy:iy + 2 * mask.shape[0]:2, ix:ix + 2 * mask.shape[1]:2] &= ~invalid
    distances = distance_transform_edt(fine)
    ys = 2 * (halo + np.arange(224)) + 1
    clear = distances[np.ix_(ys, ys)] > 400
    return clear


def _geometry(support, directory, patch, full_baseline):
    geo = directory / "geometry"
    summary = c.load_json(geo / "geometry_summary.json")
    areas = pd.read_parquet(geo / "patch_geometry_areas.parquet")
    seg, pair, components, interface_checks = _interfaces(support, patch, geo)
    selected = sorted(set([0, len(patch) // 2, len(patch) - 1]))
    checks = {**interface_checks,
              "geometry_patch_keys_exact": np.array_equal(areas.patch_id, patch.patch_id),
              "all_patch_geometry_counts_conserved": np.array_equal(areas[[k + "_pixels" for k in ROLE_COLUMNS]].sum(axis=1), support.areas),
              "all_patch_geometry_support_counts_exact": np.array_equal(areas.effective_support_pixels, support.areas),
              "summary_support_count_exact": summary["pixel_count"] == int(support.areas.sum())}
    for key in ROLE_COLUMNS:
        checks[key + "_summary_count_exact"] = int(areas[key + "_pixels"].sum()) == summary[key + "_pixels"]
    labels = patch.final_global_state.to_numpy(int)
    region = patch.region_id.to_numpy(int)
    state_by_region = patch.groupby("region_id").final_global_state.first().to_dict()
    oracles = []
    for i in selected:
        row, col = int(patch.iloc[i].global_grid_row), int(patch.iloc[i].global_grid_column)
        mask = support.patch(row, col)
        clear = _square_clearance_oracle(support, row, col)
        yy, xx = np.indices((224, 224), dtype=np.float64)
        yy += row * 224 + .5
        xx += col * 224 + .5
        # Independently scan actual segments, with only an exact distance bbox rejection.
        host_count = np.zeros((224, 224), dtype=np.int32)
        host_token = np.zeros((224, 224), dtype=np.uint16)
        candidate = ((pair[:, 0] == region[i]) | (pair[:, 1] == region[i]))
        candidate &= np.minimum(seg[:, 2], seg[:, 4]) <= (col + 1) * 224 - .5 + 200
        candidate &= np.maximum(seg[:, 2], seg[:, 4]) >= col * 224 + .5 - 200
        candidate &= np.minimum(seg[:, 3], seg[:, 5]) <= (row + 1) * 224 - .5 + 200
        candidate &= np.maximum(seg[:, 3], seg[:, 5]) >= row * 224 + .5 - 200
        chosen = np.flatnonzero(candidate)
        for component in np.unique(components[chosen]):
            indices = chosen[components[chosen] == component]
            hit = np.zeros((224, 224), dtype=bool)
            for index in indices:
                xlo, xhi = sorted((seg[index, 2], seg[index, 4]))
                ylo, yhi = sorted((seg[index, 3], seg[index, 5]))
                dx = np.maximum(np.maximum(xlo - xx, xx - xhi), 0)
                dy = np.maximum(np.maximum(ylo - yy, yy - yhi), 0)
                hit |= dx * dx + dy * dy <= 200 ** 2
            hit &= mask
            state_a, state_b = sorted(state_by_region[int(r)] for r in pair[indices[0]])
            host_count += hit
            host_token[hit] = 100 + 20 * state_a + state_b
        expect = np.zeros((224, 224), dtype=np.uint16)
        expect[mask] = 1
        expect[mask & clear & (host_count == 0)] = 10 + labels[i]
        expect[mask & (host_count == 1)] = host_token[mask & (host_count == 1)]
        expect[mask & (host_count > 1)] = 2
        observed = _tokens(geo, summary, i)
        difference = int(np.count_nonzero(observed != expect))
        oracles.append({"patch_index": i, "patch_id": str(patch.iloc[i].patch_id),
                        "qualified_anchor_pixels": int(mask.sum()), "all_pixel_positions": 224 * 224,
                        "candidate_segments": len(chosen), "token_mismatches": difference})
    checks["first_middle_last_geometry_exact_oracle"] = all(x["token_mismatches"] == 0 for x in oracles)
    if full_baseline:
        totals = defaultdict(int)
        all_support_equal, all_patch_counts, all_semantics, processed = True, True, True, 0
        for chunk in summary["chunks"]:
            with np.load(geo / chunk["filename"]) as source:
                tokens = source["tokens"]
                for local, values in enumerate(tokens):
                    index = int(chunk["begin"]) + local
                    row, col = int(patch.iloc[index].global_grid_row), int(patch.iloc[index].global_grid_column)
                    mask = support.patch(row, col)
                    all_support_equal &= bool(np.array_equal(values > 0, mask))
                    category = {"interior": (values >= 10) & (values < 30), "interface": values >= 100,
                                "exclusion_multi": values == 2, "exclusion_outer_other": values == 1}
                    counts = {key: int(value.sum()) for key, value in category.items()}
                    for key, count in counts.items():
                        totals[key] += count
                        all_patch_counts &= count == int(areas.iloc[index][key + "_pixels"])
                    inside = category["interior"]
                    all_semantics &= bool(np.all(values[inside] == 10 + labels[index]))
                    pairs = values[category["interface"]].astype(int) - 100
                    if len(pairs):
                        state_a, state_b = pairs // 20, pairs % 20
                        all_semantics &= bool(np.all((state_a < state_b) & ((state_a == labels[index]) | (state_b == labels[index]))))
                    all_semantics &= sum(counts.values()) == int(mask.sum())
                    processed += 1
        checks.update(baseline_all_tokens_support_exact=all_support_equal,
                      baseline_all_tokens_patch_counts_exact=all_patch_counts,
                      baseline_all_tokens_semantic_host_valid=all_semantics,
                      baseline_all_tokens_complete=processed == len(patch),
                      baseline_all_tokens_summary_counts_exact=all(totals[k] == summary[k + "_pixels"] for k in ROLE_COLUMNS))
    return {"checks": {k: bool(v) for k, v in checks.items()}, "oracle_patches": oracles,
            "geometry_oracle_scope": "first/middle/last qualified patch, every pixel centre; all interface components",
            "baseline_all_tokens_checked": bool(full_baseline), "coverage_threshold_added": False}


def _shift_quadrants(original, shifted, baseline, perturbed, directory):
    """Independent half-grid block overlaps on exactly 2 or 4 subrectangles."""
    dx = int(round((shifted.meta["origin_um"][0] - original.meta["origin_um"][0]) / .5))
    dy = int(round((shifted.meta["origin_um"][1] - original.meta["origin_um"][1]) / .5))
    if (dx, dy) not in ((112, 0), (0, 112), (112, 112)):
        raise ValueError("only the three registered half-grid transforms are valid")
    total = common = equal = 0
    for i, item in enumerate(original.frame.itertuples(index=False)):
        r, col = int(item.global_grid_row), int(item.global_grid_column)
        mask = original.patch(r, col)
        total += int(mask.sum())
        yparts = [(0, 224, r, 0)] if dy == 0 else [(0, 112, r - 1, 112), (112, 224, r, 0)]
        xparts = [(0, 224, col, 0)] if dx == 0 else [(0, 112, col - 1, 112), (112, 224, col, 0)]
        for y0, y1, rr, sy in yparts:
            for x0, x1, cc, sx in xparts:
                j = shifted.lookup.get((rr, cc))
                if j is None:
                    continue
                other = shifted.patch(rr, cc)
                intersection = mask[y0:y1, x0:x1] & other[sy:sy + y1 - y0, sx:sx + x1 - x0]
                amount = int(intersection.sum())
                common += amount
                if baseline[i] == perturbed[j]:
                    equal += amount
    saved = c.load_json(directory / "anchor_comparison.json")
    checks = {"full_original_anchor_denominator_exact": total == saved["original_anchor_pixels"],
              "all_half_grid_common_anchors_exact": common == saved["common_anchor_pixels"],
              "all_same_S_anchors_exact": equal == saved["same_state_anchor_pixels"],
              "coverage_exact": total > 0 and common / total == saved["coverage"],
              "agreement_exact": common > 0 and equal / common == saved["agreement"]}
    return {"checks": checks, "original_anchor_pixels": total, "common_anchor_pixels": common,
            "same_S_anchor_pixels": equal, "coverage": common / total,
            "agreement": equal / common if common else None, "anchor_subsampling": False}


def verify_spatial_outputs(include_original: bool = True, include_shifts: bool = True,
                           reuse_verified: bool = True):
    """Incremental fixed-denominator verification; absent tasks remain explicit."""
    c.assert_authorized()
    VERIFY.mkdir(parents=True, exist_ok=True)
    call = VERIFY / f"run_{time.time_ns()}_{os.getpid()}"
    call.mkdir()
    fixed = c.fixed_six()
    supports, tasks, records = {}, [], []
    for wsi in fixed.wsi_id:
        if include_original:
            tasks.append((wsi, "baseline", "original", f"baseline/{wsi}", None))
            tasks.extend((wsi, "bootstrap", f"b{b:03d}", f"bootstrap/{wsi}", f"b{b:03d}") for b in range(100))
            tasks.extend((wsi, kind, f"seed{seed:03d}", f"{kind}/seed{seed:03d}/{wsi}", None)
                         for kind in ("local_seed", "global_diagnostic") for seed in (23, 37))
        if include_shifts:
            tasks.extend((wsi, "shift", f"dx{dx:03d}_dy{dy:03d}", f"shift/dx{dx:03d}_dy{dy:03d}/{wsi}", None)
                         for dx, dy in OFFSETS)
    for wsi, kind, variant, task, subdir in tasks:
        cache = VERIFY / "tasks" / kind / variant / f"{wsi}.json"
        directory = _latest(task)
        if directory is not None and subdir:
            directory /= subdir
        record = {"wsi_id": wsi, "kind": kind, "variant": variant, "task": task,
                  "source": str(directory) if directory else None, "status": "missing"}
        if reuse_verified and cache.is_file():
            old = c.load_json(cache)
            if old.get("status") == "passed" and old.get("source") == record["source"]:
                records.append(old)
                continue
        if directory is not None and (directory / "region_summary.json").is_file():
            try:
                support_variant = variant if kind == "shift" else "original"
                support_key = (wsi, support_variant)
                if support_key not in supports:
                    support_dir = _latest(f"support/{wsi}/{support_variant}")
                    if support_dir is None:
                        raise FileNotFoundError(f"missing prepared support {support_key}")
                    supports[support_key] = Support(support_dir)
                support = supports[support_key]
                region, patch = _regions(support, directory)
                record["region"] = region
                passed = all(region["checks"].values())
                if kind != "bootstrap":
                    geometry = _geometry(support, directory, patch, full_baseline=(kind == "baseline"))
                    record["geometry"] = geometry
                    passed &= all(geometry["checks"].values())
                if kind == "shift":
                    if (wsi, "original") not in supports:
                        supports[(wsi, "original")] = Support(_latest(f"support/{wsi}/original"))
                    original = supports[(wsi, "original")]
                    base = pd.read_parquet(_latest(f"baseline/{wsi}") / "patch_region_mapping.parquet")
                    anchors = _shift_quadrants(original, support, base.final_global_state.to_numpy(int),
                                               patch.final_global_state.to_numpy(int), directory)
                    record["anchors"] = anchors
                    passed &= all(anchors["checks"].values())
                record["status"] = "passed" if passed else "failed"
            except BaseException as error:
                record.update(status="failed", error=repr(error), traceback=traceback.format_exc())
            c.write_json(cache, record)
        records.append(record)
        c.write_json(call / "progress.json", {"UTC": c.now(), "done": len(records), "total": len(tasks),
                                               "task": task, "variant": variant, "status": record["status"]})
    summary = {"UTC": c.now(), "explicit_region_denominator": len(tasks),
               "explicit_geometry_denominator": (30 if include_original else 0) + (18 if include_shifts else 0),
               "passed": sum(r["status"] == "passed" for r in records),
               "failed": sum(r["status"] == "failed" for r in records),
               "missing": sum(r["status"] == "missing" for r in records),
               "all_passed": all(r["status"] == "passed" for r in records),
               "geometry_scope": "fixed first/middle/last qualified patches, all pixel centres; six baseline full token conservation",
               "geometry_oracle_maximum_patches": 3 * ((30 if include_original else 0) + (18 if include_shifts else 0)),
               "no_WSI_or_fit_or_UNI": True, "no_coverage_threshold_added": True,
               "output_dir": str(call), "reused_verified_results": reuse_verified}
    c.write_json(call / "records.json", records)
    c.write_json(call / "summary.json", summary)
    c.write_json(VERIFY / "latest_summary.json", summary)
    return summary
