"""Read-only production-geometry replay and exact V16-3B multi decomposition.

All region pairs are examined.  Within one pair and one straight boundary line,
the nearest two distinct components are sufficient to decide one versus several
components.  Unlike the old global nearest-two optimization this cannot hide a
third component belonging to another region pair.  Distances and clipping are
exactly the original 100 um / 0.5 um lattice contract.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from ..v16_3 import spatial as s

PX, AREA, RADIUS = s.PX, s.AREA, s.WIDTH_PIXELS
SCHEMA = "contextmotifsurv.v16.v16_3b.measurability.1"
ROLE_NAMES = ("interior", "interface", "exclusion_multi", "exclusion_outer_other")
MULTI_NAMES = ("multi_same_region_pair", "multi_different_region_pairs",
               "multi_same_state_pair", "multi_different_state_pairs",
               "different_pairs_any_pair_fragmented",
               "different_pairs_multiple_pairs_fragmented")
AXIS = np.arange(PX, dtype=np.float64) + .5


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def interface_metadata(interfaces):
    """Small integer lookup, reusable across all patches in an acquisition."""
    if isinstance(interfaces, dict):
        return interfaces
    result = {}
    for row in interfaces.itertuples(index=False):
        lo, hi = sorted((int(row.state_a), int(row.state_b)))
        result[int(row.interface_id)] = (int(row.region_a), int(row.region_b), 100 + 20 * lo + hi)
    return result


def candidate_index(prepared, region_result, segments):
    """Exact conservative patch index; final distances still use all centres."""
    candidates = defaultdict(list)
    height, width = prepared.lookup.shape
    patch_region = region_result["patch_region"]
    for row in segments.itertuples(index=False):
        xlo = min(row.x0_px, row.x1_px) - RADIUS
        xhi = max(row.x0_px, row.x1_px) + RADIUS
        ylo = min(row.y0_px, row.y1_px) - RADIUS
        yhi = max(row.y0_px, row.y1_px) + RADIUS
        for rr in range(max(0, int(ylo) // PX), min(height - 1, int(yhi) // PX) + 1):
            for cc in range(max(0, int(xlo) // PX), min(width - 1, int(xhi) // PX) + 1):
                index = int(prepared.lookup[rr, cc])
                if index >= 0 and int(patch_region[index]) in (int(row.region_a), int(row.region_b)):
                    candidates[index].append(row)
    return candidates


def patch_geometry(mask, row, column, patch_region, patch_state, segments, interfaces, clear):
    """Pure complete-patch primitive for independent direct-segment oracles.

    ``row`` and ``column`` are patch-grid coordinates; ``segments`` may contain
    all segments (or a conservatively indexed subset).  Pair count arrays are
    saturated at two, since only 0/1/>=2 are used by the diagnostic contract.
    ``host`` is a production component ID, -1 for no interface and -2 for multi.
    No counterfactual host is produced.
    """
    mask = np.asarray(mask, dtype=bool)
    clear = np.asarray(clear, dtype=bool)
    if mask.shape != (PX, PX) or clear.shape != mask.shape:
        raise ValueError("a complete registered 224-square patch is required")
    metadata = interface_metadata(interfaces)
    source = segments.itertuples(index=False) if isinstance(segments, pd.DataFrame) else segments
    pairs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for segment in source:
        component = int(segment.interface_id)
        a, b, state_token = metadata[component]
        if int(patch_region) not in (a, b):
            continue
        if segment.x0_px == segment.x1_px:
            key = (0, int(segment.x0_px))
            interval = (min(segment.y0_px, segment.y1_px), max(segment.y0_px, segment.y1_px))
        elif segment.y0_px == segment.y1_px:
            key = (1, int(segment.y0_px))
            interval = (min(segment.x0_px, segment.x1_px), max(segment.x0_px, segment.x1_px))
        else:
            raise ValueError("production shared boundaries must be axis aligned")
        pairs[(min(a, b), max(a, b), state_token)][key][component].append(interval)
    host = np.full(mask.shape, -1, dtype=np.int32)
    state_host = np.full(mask.shape, -1, dtype=np.int16)
    pair_count = np.zeros(mask.shape, dtype=np.uint8)
    fragmented_pair_count = np.zeros(mask.shape, dtype=np.uint8)
    ys, xs = int(row) * PX + AXIS, int(column) * PX + AXIS
    for (_, _, state_token), lines in pairs.items():
        pair_host = np.full(mask.shape, -1, dtype=np.int32)
        for (horizontal, location), components in lines.items():
            along, across = (xs, ys) if horizontal else (ys, xs)
            ids = np.asarray(sorted(components), dtype=np.int32)
            distances = np.full((len(ids), PX), np.inf)
            for k, component in enumerate(ids):
                for start, stop in components[int(component)]:
                    np.minimum(distances[k], np.maximum(np.maximum(start - along, along - stop), 0), out=distances[k])
            across2 = (across - location) ** 2
            for _ in range(min(2, len(ids))):
                nearest = np.argmin(distances, axis=0)
                minimum = distances[nearest, np.arange(PX)]
                line_ids = ids[nearest]
                hit = minimum[:, None] ** 2 + across2[None, :] <= RADIUS ** 2
                candidate_ids = np.broadcast_to(line_ids[:, None], mask.shape)
                if horizontal:
                    hit, candidate_ids = hit.T, candidate_ids.T
                hit &= mask
                conflict = hit & (pair_host >= 0) & (pair_host != candidate_ids)
                empty = hit & (pair_host == -1)
                pair_host[empty] = candidate_ids[empty]
                pair_host[conflict] = -2
                distances[nearest, np.arange(PX)] = np.inf
        hit = pair_host != -1
        conflict = hit & (host != -1)
        empty = hit & (host == -1)
        host[empty] = pair_host[empty]
        host[conflict] = -2
        pair_count[hit] = np.minimum(pair_count[hit] + 1, 2)
        fragmented = pair_host == -2
        fragmented_pair_count[fragmented] = np.minimum(fragmented_pair_count[fragmented] + 1, 2)
        state_conflict = hit & (state_host >= 0) & (state_host != state_token)
        state_host[hit & (state_host == -1)] = state_token
        state_host[state_conflict] = -2
    interior = mask & clear & (host == -1)
    interface = mask & (host >= 0)
    multi = mask & (host == -2)
    other = mask & ~(interior | interface | multi)
    tokens = np.zeros(mask.shape, dtype=np.uint16)
    tokens[other], tokens[multi] = 1, 2
    tokens[interior] = 10 + int(patch_state)
    # State-pair token is already tracked exactly per hit and does not require
    # allocating a lookup up to the largest WSI interface ID for each patch.
    tokens[interface] = state_host[interface]
    state_pair_count = np.where(state_host == -1, 0, np.where(state_host == -2, 2, 1)).astype(np.uint8)
    different = multi & (pair_count >= 2)
    result = {
        "tokens": tokens, "host": host,
        "region_pair_count": pair_count, "state_pair_count": state_pair_count,
        "fragmented_pair_count": fragmented_pair_count,
        "interior": interior, "interface": interface,
        "exclusion_multi": multi, "exclusion_outer_other": other,
        "multi_same_region_pair": multi & (pair_count == 1),
        "multi_different_region_pairs": different,
        "multi_same_state_pair": multi & (state_pair_count == 1),
        "multi_different_state_pairs": multi & (state_pair_count >= 2),
        "different_pairs_any_pair_fragmented": different & (fragmented_pair_count >= 1),
        "different_pairs_multiple_pairs_fragmented": different & (fragmented_pair_count >= 2),
    }
    return result


def analyze_geometry(prepared, region_result, output_dir, existing_geometry_dir=None,
                     support_sources=None, progress=None, block_patches=128,
                     replay_patch_indices=None):
    """One streaming count pass; existing geometry/clearance are read-only.

    The six baseline and thirty perturbation geometries are compared bit for bit
    on every patch.  Other acquisitions retain scalar patch/instance statistics
    and only three fixed replay patches, never full-canvas floating arrays.
    """
    start = time.monotonic()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    old_store = None
    if existing_geometry_dir is not None:
        old_store = s.GeometryStore(existing_geometry_dir, prepared)
        clearance_path = prepared.directory / "strict_over100um_support_clearance.packbits.npy"
        if not clearance_path.exists():
            raise FileNotFoundError("existing geometry clearance missing; do not recompute old six")
        segments = pd.read_parquet(Path(existing_geometry_dir) / "shared_interface_segments.parquet")
        interfaces = pd.read_parquet(Path(existing_geometry_dir) / "shared_interface_components.parquet")
    else:
        clearance_path = s.prepare_edge_clearance(prepared, progress=progress)
        segments, interfaces = s.interface_segments(prepared, region_result)
    clearance = np.load(clearance_path, mmap_mode="r", allow_pickle=False)
    segments.to_parquet(output_dir / "shared_interface_segments.parquet", index=False)
    metadata = interface_metadata(interfaces)
    candidates = candidate_index(prepared, region_result, segments)
    n_patches = len(prepared.frame)
    replay_indices = set(replay_patch_indices if replay_patch_indices is not None else (0, n_patches // 2, n_patches - 1))
    counts = {key: 0 for key in (*ROLE_NAMES, *MULTI_NAMES)}
    counts.update(support_clearance_upper=0, support_limit=0, interior_gap_below_support_upper=0)
    state_tissue = np.zeros(20, dtype=np.int64)
    state_interior = np.zeros(20, dtype=np.int64)
    state_clear = np.zeros(20, dtype=np.int64)
    pair_interface = np.zeros(500, dtype=np.int64)
    region_interior = np.zeros(len(region_result["regions"]), dtype=np.int64)
    region_clear = np.zeros_like(region_interior)
    interface_area = np.zeros(len(interfaces), dtype=np.int64)
    patch_rows, block_rows, replay_rows = [], [], []
    source_totals = defaultdict(int)
    old_differences = 0
    old_checked = 0
    block_start_time = time.monotonic()
    block_count = defaultdict(int)
    for index, row in enumerate(prepared.frame.itertuples(index=False)):
        rr, cc = int(row.global_grid_row), int(row.global_grid_column)
        mask = prepared.support.patch(rr, cc)
        clear = np.unpackbits(clearance[rr * PX:(rr + 1) * PX, cc * (PX // 8):(cc + 1) * (PX // 8)], axis=1, bitorder="little").astype(bool)
        reg, state = int(region_result["patch_region"][index]), int(region_result["patch_labels"][index])
        result = patch_geometry(mask, rr, cc, reg, state, candidates.get(index, ()), metadata, clear)
        local = {key: int(np.count_nonzero(result[key])) for key in (*ROLE_NAMES, *MULTI_NAMES)}
        total, clear_count = int(mask.sum()), int(np.count_nonzero(mask & clear))
        local.update(support_clearance_upper=clear_count, support_limit=total - clear_count,
                     interior_gap_below_support_upper=clear_count - local["interior"])
        if (sum(local[key] for key in ROLE_NAMES) != total or
                local["multi_same_region_pair"] + local["multi_different_region_pairs"] != local["exclusion_multi"] or
                local["multi_same_state_pair"] + local["multi_different_state_pairs"] != local["exclusion_multi"] or
                local["interior"] > clear_count or np.any((result["tokens"] > 0) != mask)):
            raise RuntimeError(f"geometry/multi/support conservation failure at patch {index}")
        if old_store is not None:
            previous = old_store.patch(index)
            differences = int(np.count_nonzero(previous != result["tokens"]))
            old_differences += differences
            old_checked += total
            if differences:
                np.savez_compressed(output_dir / f"token_disagreement_patch_{index:06d}.npz", previous=previous, current=result["tokens"])
                raise RuntimeError(f"existing production token disagreement at patch {index}: {differences}")
        source_values = support_sources.classify_patch(index, mask, clear, result["tokens"]) if support_sources is not None else {}
        for key, value in source_values.items():
            source_totals[key] += int(value)
        for key, value in local.items():
            counts[key] += value
            block_count[key] += value
        state_tissue[state] += total
        state_interior[state] += local["interior"]
        state_clear[state] += clear_count
        region_interior[reg] += local["interior"]
        region_clear[reg] += clear_count
        if local["interface"]:
            ids, values = np.unique(result["host"][result["interface"]], return_counts=True)
            interface_area[ids] += values
            tok, values = np.unique(result["tokens"][result["interface"]], return_counts=True)
            pair_interface[tok] += values
        patch_rows.append({"patch_index": index, "patch_id": str(row.patch_id),
                           "global_grid_row": rr, "global_grid_column": cc,
                           "region_id": reg, "state_id": state,
                           "effective_support_pixels": total,
                           **{key + "_pixels": value for key, value in local.items()},
                           **{"source_" + key: int(value) for key, value in source_values.items()}})
        if index in replay_indices:
            name = f"replay_patch_{index:06d}.npz"
            packed = {key: np.packbits(result[key], axis=1, bitorder="little") for key in (*ROLE_NAMES, *MULTI_NAMES)}
            np.savez_compressed(output_dir / name, tokens=result["tokens"], host=result["host"],
                                mask=np.packbits(mask, axis=1, bitorder="little"),
                                clear=np.packbits(clear, axis=1, bitorder="little"),
                                region_pair_count=result["region_pair_count"],
                                state_pair_count=result["state_pair_count"],
                                fragmented_pair_count=result["fragmented_pair_count"], **packed)
            replay_rows.append({"patch_index": index, "filename": name, "row": rr, "column": cc,
                                "patch_region": reg, "patch_state": state, "selection": "fixed first/middle/last patch index"})
        if (index + 1) % block_patches == 0 or index + 1 == n_patches:
            end, begin = index + 1, (index // block_patches) * block_patches
            block_rows.append({"begin": begin, "end": end, "source_prepared_dir": str(prepared.directory.resolve()),
                               "clearance_path": str(clearance_path.resolve()),
                               "exact_all_support_centres": True,
                               "wall_seconds": time.monotonic() - block_start_time,
                               **{key + "_pixels": value for key, value in block_count.items()}})
            block_count = defaultdict(int)
            block_start_time = time.monotonic()
            if progress:
                progress({"step": "v16_3b_geometry", "patches_complete": end, "patches_total": n_patches,
                          "elapsed_seconds": time.monotonic() - start})
    patch_frame = pd.DataFrame(patch_rows)
    # Source intersection membership is sparse by construction: an omitted
    # histogram bin is a known zero, never a missing computation. Other columns
    # retain their ordinary missing-data behavior.
    for column in patch_frame.columns:
        if column.startswith("source_"):
            patch_frame[column] = patch_frame[column].fillna(0).astype(np.int64)
    patch_frame.to_parquet(output_dir / "patch_geometry_diagnostics.parquet", index=False)
    pd.DataFrame(block_rows).to_parquet(output_dir / "geometry_block_replay_index.parquet", index=False)
    pd.DataFrame(replay_rows).to_csv(output_dir / "replay_patches.tsv", sep="\t", index=False)
    state_rows = [{"state_id": state, "tissue_pixels": int(state_tissue[state]),
                   "interior_pixels": int(state_interior[state]), "support_clearance_upper_pixels": int(state_clear[state]),
                   "tissue_area_um2": int(state_tissue[state]) * AREA,
                   "interior_area_um2": int(state_interior[state]) * AREA,
                   "tissue_area_mm2": int(state_tissue[state]) * AREA / 1e6,
                   "interior_area_mm2": int(state_interior[state]) * AREA / 1e6} for state in range(20)]
    pd.DataFrame(state_rows).to_csv(output_dir / "state_areas.tsv", sep="\t", index=False)
    pair_rows = [{"state_a": a, "state_b": b, "interface_pixels": int(pair_interface[100 + 20 * a + b]),
                  "interface_area_um2": int(pair_interface[100 + 20 * a + b]) * AREA,
                  "interface_area_mm2": int(pair_interface[100 + 20 * a + b]) * AREA / 1e6}
                 for a in range(20) for b in range(a + 1, 20)]
    pd.DataFrame(pair_rows).to_csv(output_dir / "state_pair_areas.tsv", sep="\t", index=False)
    regions = region_result["regions"].copy()
    regions["interior_pixels"] = region_interior
    regions["interior_area_um2"] = region_interior * AREA
    regions["support_clearance_upper_pixels"] = region_clear
    regions.to_parquet(output_dir / "region_diagnostic_areas.parquet", index=False)
    interfaces = interfaces.copy()
    interfaces["unique_interface_pixels"] = interface_area
    interfaces["unique_interface_area_um2"] = interface_area * AREA
    interfaces.to_parquet(output_dir / "shared_interface_components.parquet", index=False)
    if int(state_tissue.sum()) != sum(counts[key] for key in ROLE_NAMES) or int(state_interior.sum()) != counts["interior"] or int(pair_interface.sum()) != counts["interface"] or int(interface_area.sum()) != counts["interface"]:
        raise RuntimeError("state/region/pair/component reductions disagree")
    total = int(state_tissue.sum())
    summary = {"schema_version": SCHEMA, "status": "complete", "patient_id": str(prepared.frame.patient_id.iloc[0]),
               "wsi_id": str(prepared.frame.wsi_id.iloc[0]), "n_patches": n_patches,
               "pixel_count": total, "area_um2": total * AREA, "area_mm2": total * AREA / 1e6,
               **{key + "_pixels": value for key, value in counts.items()},
               **{key + "_area_um2": value * AREA for key, value in counts.items()},
               **{key + "_fraction": value / total if total else None for key, value in counts.items()},
               "core_coverage": (counts["interior"] + counts["interface"]) / total if total else None,
               "region_count": len(regions), "interface_components": len(interfaces),
               "existing_geometry_dir": str(Path(existing_geometry_dir).resolve()) if existing_geometry_dir else None,
               "prepared_support_dir": str(prepared.directory.resolve()), "clearance_path": str(clearance_path.resolve()),
               "old_production_tokens_checked_pixels": old_checked, "old_production_token_differences": old_differences,
               "old_clearance_reused": existing_geometry_dir is not None,
               "production_geometry_changed": False, "radius_um": 100, "pixel_um": .5,
               "area_conservation_exact": True, "multi_partition_conservation_exact": True,
               "all_region_pairs_examined": True, "same_region_pair_reassignment_is_diagnostic_only": True,
               "full_canvas_float_saved": False, "wall_seconds": time.monotonic() - start,
               "boundary_source_counts": dict(source_totals)}
    if support_sources is not None:
        source_summary = support_sources.summary()
        _write_json(output_dir / "boundary_source_summary.json", source_summary)
        intersections = []
        histograms = {"all_support": source_summary["intersection_counts"],
                      **source_summary.get("role_intersection_counts", {})}
        for role, histogram in histograms.items():
            for bits in range(128):
                value = int(histogram[str(bits)])
                intersections.append({"role": role, "bits": bits,
                                      "sources": "|".join(name for name, bit in source_summary["source_bits"].items() if bits & int(bit)),
                                      "pixels": value, "area_um2": value * AREA,
                                      "area_mm2": value * AREA / 1e6})
        pd.DataFrame(intersections).to_csv(output_dir / "boundary_source_intersections.tsv", sep="\t", index=False)
        summary["boundary_source_summary_file"] = "boundary_source_summary.json"
    _write_json(output_dir / "measurability_summary.json", summary)
    return summary
