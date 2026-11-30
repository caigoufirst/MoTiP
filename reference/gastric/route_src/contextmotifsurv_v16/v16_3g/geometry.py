"""V16-3G geometry rebuilt from probe labels on unchanged prepared support.

Only the registered 0.5 um support centres are queried.  The owner is an
actual region or unordered actual region pair, never the semantic token or
the inherited fragment host returned by the historical 3C primitive.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..v16_3 import spatial as s
from ..v16_3b.multi import candidate_index, interface_metadata
from ..v16_3c.geometry import RetainedBoundaryCache

PX, AREA, RADIUS = s.PX, s.AREA, s.WIDTH_PIXELS
AXIS = np.arange(PX, dtype=np.float64) + .5
RUN_ID = "v16_3g_frozen_prototype_patch_assignment_v1"
ASSIGNMENT_ID = "patch_to_frozen_seed11_prototype_probe_v1"
DICTIONARY_ID = "v16_2i_full_P356_seed011"
ROLE_NAMES = ("interior", "interface", "exclusion_multi", "exclusion_outer_other")
INVALID_OWNER, OUTER_OWNER, MULTI_OWNER = -1, -2, -3


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def encode(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"cannot encode {type(item).__name__}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=encode) + "\n")


def owner_metadata(regions, interfaces, task):
    """Create a versioned bijection between nonnegative owner IDs and owners."""
    region_frame = regions["regions"]
    ids = region_frame.region_id.to_numpy(np.int64)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("registered canonical contiguous region IDs required")
    pairs = sorted({tuple(sorted((int(r.region_a), int(r.region_b))))
                    for r in interfaces.itertuples(index=False)})
    pair_ids = {pair: len(ids) + i for i, pair in enumerate(pairs)}
    states = region_frame.final_global_state.to_numpy(np.int32)
    shared = {"dictionary_id": DICTIONARY_ID, "assignment_contract_id": ASSIGNMENT_ID,
              "geometry_contract_id": "tissue_role_contract_v3_registered_v1",
              "task_id": str(task["task_id"]), "patient_id": str(task["patient_id"]),
              "wsi_id": str(task["wsi_id"]), "support_ref": str(task["prepared_dir"])}
    rows = []
    for region_id, state in enumerate(states):
        rows.append({**shared, "actual_owner": region_id, "owner_kind": "interior",
                     "region_a": region_id, "region_b": -1, "state_a": int(state),
                     "state_b": -1, "semantic_token": 10 + int(state),
                     "partition_instance_id": f"{ASSIGNMENT_ID}|{task['task_id']}|interior|r{region_id}"})
    for (a, b), owner in pair_ids.items():
        lo, hi = sorted((int(states[a]), int(states[b])))
        if lo == hi:
            raise ValueError("same-state adjacent regions must already be merged")
        rows.append({**shared, "actual_owner": owner, "owner_kind": "interface",
                     "region_a": a, "region_b": b, "state_a": int(states[a]),
                     "state_b": int(states[b]), "semantic_token": 100 + 20 * lo + hi,
                     "partition_instance_id": f"{ASSIGNMENT_ID}|{task['task_id']}|interface|r{a},r{b}"})
    return pd.DataFrame(rows), pair_ids


def patch_partition(mask, row, column, patch_region, patch_state,
                    segments, interfaces, retained_clear, pair_owner):
    """Evaluate exact Core tokens and actual owners at all 224-square centres.

    Segments are first grouped by actual region pair.  Their closed distance
    buffers are unioned before a pair is counted, so disjoint fragments of one
    pair never conflict; distinct pairs with identical colours still conflict.
    The caller may conservatively index segments but cannot truncate a hit.
    """
    mask, retained_clear = np.asarray(mask, bool), np.asarray(retained_clear, bool)
    if mask.shape != (PX, PX) or retained_clear.shape != mask.shape:
        raise ValueError("registered complete 224-square patch required")
    metadata = interface_metadata(interfaces)
    source = segments.itertuples(index=False) if isinstance(segments, pd.DataFrame) else segments
    lines = defaultdict(lambda: defaultdict(list))
    pair_tokens = {}
    for segment in source:
        a, b, token = metadata[int(segment.interface_id)]
        if int(patch_region) not in (a, b):
            continue
        pair = (min(a, b), max(a, b))
        if pair not in pair_owner:
            raise ValueError("unregistered actual region-pair owner")
        if pair in pair_tokens and pair_tokens[pair] != token:
            raise ValueError("one actual pair has inconsistent semantic colours")
        pair_tokens[pair] = int(token)
        if segment.x0_px == segment.x1_px:
            key = (0, int(segment.x0_px))
            interval = (min(segment.y0_px, segment.y1_px), max(segment.y0_px, segment.y1_px))
        elif segment.y0_px == segment.y1_px:
            key = (1, int(segment.y0_px))
            interval = (min(segment.x0_px, segment.x1_px), max(segment.x0_px, segment.x1_px))
        else:
            raise ValueError("actual shared segments must be axis aligned")
        lines[pair][key].append(interval)
    tokens = np.where(mask, 1, 0).astype(np.uint16)
    owners = np.where(mask, OUTER_OWNER, INVALID_OWNER).astype(np.int32)
    counts = np.zeros(mask.shape, np.uint8)
    ys, xs = int(row) * PX + AXIS, int(column) * PX + AXIS
    for pair, pair_lines in lines.items():
        hit = np.zeros(mask.shape, bool)
        for (horizontal, location), intervals in pair_lines.items():
            along, across = (xs, ys) if horizontal else (ys, xs)
            distance = np.full(PX, np.inf)
            for start, stop in intervals:
                np.minimum(distance, np.maximum(np.maximum(start - along, along - stop), 0), out=distance)
            line_hit = distance[:, None] ** 2 + (across[None, :] - location) ** 2 <= RADIUS ** 2
            hit |= line_hit.T if horizontal else line_hit
        hit &= mask
        first = hit & (counts == 0)
        conflict = hit & (counts != 0)
        tokens[first], owners[first] = pair_tokens[pair], int(pair_owner[pair])
        tokens[conflict], owners[conflict] = 2, MULTI_OWNER
        counts[hit] = np.minimum(counts[hit] + 1, 2)
    interior = mask & (counts == 0) & retained_clear
    tokens[interior], owners[interior] = 10 + int(patch_state), int(patch_region)
    if np.any((tokens > 0) != mask) or np.any((owners >= 0) != (tokens >= 10)):
        raise RuntimeError("owner/Core/support partition invariant violated")
    return {"tokens": tokens, "actual_owner": owners, "region_pair_count": counts}


def read_labels(prepared, labels_path):
    """Align saved probe labels explicitly through immutable patch IDs."""
    path = Path(labels_path)
    if path.suffix != ".parquet":
        raise ValueError("patch-keyed probe assignment parquet required")
    supplied = pd.read_parquet(path, columns=["patch_id", "probe_state", "probe_state_key",
                                           "assignment_contract_id", "dictionary_id"])
    if not supplied.assignment_contract_id.eq(ASSIGNMENT_ID).all() or not supplied.dictionary_id.eq(DICTIONARY_ID).all():
        raise ValueError("probe assignment/dictionary identity differs from registered contract")
    if supplied.probe_state_key.tolist() != [f"probe:S{int(j)}" for j in supplied.probe_state]:
        raise ValueError("probe state key differs from technical prototype index")
    if supplied.patch_id.duplicated().any() or len(supplied) != len(prepared.frame):
        raise ValueError("probe patch identity cardinality differs from prepared D")
    aligned = prepared.frame[["patch_id"]].merge(supplied, on="patch_id", how="left", sort=False,
                                                 validate="one_to_one")
    if aligned.probe_state.isna().any() or not np.array_equal(aligned.patch_id, prepared.frame.patch_id):
        raise ValueError("probe patch IDs do not cover the unchanged prepared D")
    values = aligned.probe_state.to_numpy()
    if not np.issubdtype(values.dtype, np.integer) or np.any(values < 0) or np.any(values >= 20):
        raise ValueError("G20 integer labels required")
    return values.astype(np.int32, copy=False)


def run_geometry(task, labels_path, output_dir, save_tokens=True, progress=None):
    """Rebuild one authorized geometry; return scalar summary and output paths.

    ``output_dir/geometry`` contains 64-patch compressed token/owner blocks for
    the 12 sentinel configurations.  Conditional 353 geometries use the same
    stream with ``save_tokens=False``.  Only small scalar tables and the fixed
    first/middle/last replay patches then persist.
    """
    out = Path(output_dir)
    geo, region_dir = out / "geometry", out / "regions"
    geo.mkdir(parents=True, exist_ok=True)
    if (geo / "geometry_summary.json").exists():
        raise FileExistsError("complete geometry output must be reused by its owning attempt")
    task = dict(task)
    prep = s.load_prepared(task["prepared_dir"])
    if not prep.frame.patient_id.eq(task["patient_id"]).all() or not prep.frame.wsi_id.eq(task["wsi_id"]).all():
        raise ValueError("prepared patient/WSI identity differs from authorized task")
    labels = read_labels(prep, labels_path)
    old_present = set(pd.read_parquet(labels_path, columns=["old_state"]).old_state.astype(int))
    start = time.monotonic()
    rebuilt = s.build_regions(prep, labels, region_dir, ASSIGNMENT_ID)
    segments, interfaces = s.interface_segments(prep, rebuilt)
    segments.to_parquet(geo / "shared_interface_segments.parquet", index=False)
    interfaces.to_parquet(geo / "shared_interface_components.parquet", index=False)
    owners, pair_owner = owner_metadata(rebuilt, interfaces, task)
    owners.to_parquet(geo / "partition_owners.parquet", index=False)
    fragments = interfaces.copy()
    fragments["actual_owner"] = [pair_owner[tuple(sorted((int(a), int(b))))]
                                  for a, b in zip(fragments.region_a, fragments.region_b)]
    fragments.to_parquet(geo / "fragment_to_region_pair_host.parquet", index=False)
    metadata = interface_metadata(interfaces)
    candidates = candidate_index(prep, rebuilt, segments)
    sources = RetainedBoundaryCache(prep, task["source_dir"])
    clear = np.load(prep.directory / "strict_over100um_support_clearance.packbits.npy",
                    mmap_mode="r", allow_pickle=False)
    owner_tokens = owners.semantic_token.to_numpy(np.uint16)
    owner_pixels = np.zeros(len(owners), np.int64)
    state = np.zeros((20, 3), np.int64)
    pair = np.zeros(500, np.int64)
    totals = {name + "_pixels": 0 for name in ROLE_NAMES}
    totals.update(pixel_count=0, retained_boundary_clearance_upper_pixels=0)
    rows, replays, chunks, blocks, token_block, owner_block = [], [], [], [], [], []
    replay_indices = {0, len(prep.frame) // 2, len(prep.frame) - 1}
    block_start = time.monotonic()
    for i, row in enumerate(prep.frame.itertuples(index=False)):
        rr, cc = int(row.global_grid_row), int(row.global_grid_column)
        mask = prep.support.patch(rr, cc)
        n = int(mask.sum())
        if n != int(row.effective_support_pixels) or n * AREA != float(row.actual_valid_tissue_area_um2):
            raise RuntimeError("unchanged support area metadata differs")
        bits = sources.patch_bits(i)
        retained_clear = (bits & 121) == 0
        old_clear = np.unpackbits(clear[rr*PX:(rr+1)*PX, cc*(PX//8):(cc+1)*(PX//8)],
                                  axis=1, bitorder="little").astype(bool)
        if np.any(mask & ((bits == 0) != old_clear)):
            raise RuntimeError("unchanged support clearance/source identity differs")
        region, state_id = int(rebuilt["patch_region"][i]), int(labels[i])
        result = patch_partition(mask, rr, cc, region, state_id, candidates.get(i, ()),
                                 metadata, retained_clear, pair_owner)
        tokens, actual = result["tokens"], result["actual_owner"]
        core = actual >= 0
        if np.any(owner_tokens[actual[core]] != tokens[core]):
            raise RuntimeError("actual owner does not match its semantic type")
        values, numbers = np.unique(actual[core], return_counts=True)
        owner_pixels[values] += numbers
        roles = s._roles(tokens)
        counts = {name + "_pixels": int((roles == role).sum())
                  for name, role in zip(ROLE_NAMES, (3, 4, 2, 1))}
        if sum(counts.values()) != n:
            raise RuntimeError("Core/exclusion areas do not partition original D")
        counts.update(pixel_count=n, retained_boundary_clearance_upper_pixels=int((mask & retained_clear).sum()))
        for key, value in counts.items():
            totals[key] += value
        state[state_id] += (n, counts["interior_pixels"], counts["retained_boundary_clearance_upper_pixels"])
        values, numbers = np.unique(tokens[tokens >= 100], return_counts=True)
        pair[values] += numbers
        rows.append({"patch_index": i, "patch_id": str(row.patch_id), "region_id": region,
                     "state_id": state_id, "global_grid_row": rr, "global_grid_column": cc, **counts})
        if i in replay_indices:
            name = f"replay_patch_{i:06d}.npz"
            np.savez_compressed(geo / name, tokens=tokens, actual_owner=actual,
                                mask=np.packbits(mask, axis=1, bitorder="little"),
                                retained_clear=np.packbits(retained_clear, axis=1, bitorder="little"))
            replays.append({"patch_index": i, "filename": name, "row": rr, "column": cc,
                            "patch_region": region, "patch_state": state_id})
        if save_tokens:
            token_block.append(tokens)
            owner_block.append(actual)
        if (i + 1) % 64 == 0 or i + 1 == len(prep.frame):
            end, begin = i + 1, (i // 64) * 64
            if save_tokens:
                name = f"tokens_{begin:06d}_{end:06d}.npz"
                np.savez_compressed(geo / name, tokens=np.stack(token_block), actual_owner=np.stack(owner_block))
                chunks.append({"begin": begin, "end": end, "filename": name})
                token_block.clear()
                owner_block.clear()
            blocks.append({"begin": begin, "end": end, "wall_seconds": time.monotonic() - block_start})
            block_start = time.monotonic()
            state_progress = {"task_id": str(task["task_id"]), "step": "probe_geometry",
                              "patches_complete": end, "patches_total": len(prep.frame),
                              "elapsed_seconds": time.monotonic() - start}
            _write_json(out / "progress.json", state_progress)
            if progress:
                progress(state_progress)
    owners["carrier_pixels"] = owner_pixels
    owners["carrier_area_um2"] = owner_pixels * AREA
    owners.to_parquet(geo / "partition_owners.parquet", index=False)
    pd.DataFrame(rows).to_parquet(geo / "patch_statistics.parquet", index=False)
    pd.DataFrame(replays).to_csv(geo / "replay_patches.tsv", sep="\t", index=False)
    pd.DataFrame(blocks).to_parquet(geo / "geometry_block_replay_index.parquet", index=False)
    pd.DataFrame([{"state_id": i, "state_key": f"probe:S{i}", "tissue_pixels": int(state[i, 0]),
                   "v3_interior_pixels": int(state[i, 1]),
                   "v3_retained_boundary_clearance_upper_pixels": int(state[i, 2])}
                  for i in range(20)]).to_csv(geo / "state_areas.tsv", sep="\t", index=False)
    pd.DataFrame([{"state_a": a, "state_b": b, "v3_interface_pixels": int(pair[100 + 20*a + b])}
                  for a in range(20) for b in range(a+1, 20)]).to_csv(geo / "state_pair_areas.tsv", sep="\t", index=False)
    region_frame = rebuilt["regions"]
    region_state = []
    for st in range(20):
        selected = region_frame[region_frame.final_global_state.eq(st)]
        area = selected.area_um2.to_numpy(float)
        region_state.append({"state_id": st, "state_key": f"probe:S{st}", "region_count": len(selected),
                             "old_state_present": st in old_present, "probe_state_present": bool(len(selected)),
                             "state_newly_present": bool(len(selected)) and st not in old_present,
                             "state_lost": not bool(len(selected)) and st in old_present,
                             "tissue_pixels": int(selected.effective_support_pixels.sum()),
                             "small_region_pixels": int(selected.loc[selected.valid_patch_count.lt(3), "effective_support_pixels"].sum()),
                             "region_area_min_um2": float(area.min()) if len(area) else None,
                             "region_area_median_um2": float(np.median(area)) if len(area) else None,
                             "region_area_max_um2": float(area.max()) if len(area) else None})
    pd.DataFrame(region_state).to_csv(geo / "state_fragmentation.tsv", sep="\t", index=False)
    summary = {"schema_version": "contextmotifsurv.v16.v16_3g.geometry.1", "status": "complete",
               **{key: str(task.get(key, "")) for key in ("task_id", "kind", "variant", "patient_id", "wsi_id", "role")},
               **totals, "prepared_support_dir": str(prep.directory), "source_dir": str(task["source_dir"]),
               "region_dir": str(region_dir), "geometry_dir": str(geo), "labels_path": str(labels_path),
               "assignment_contract_id": ASSIGNMENT_ID, "dictionary_id": DICTIONARY_ID,
               "geometry_contract_id": "tissue_role_contract_v3_registered_v1",
               "n_patches": len(prep.frame), "area_um2": totals["pixel_count"] * AREA,
               "region_count": len(region_frame), "rag_edges": len(rebuilt["rag"]),
               "fragment_count": len(interfaces), "actual_interface_owner_count": len(pair_owner),
               "small_region_support_pixels": int(rebuilt["summary"]["small_region_support_pixels"]),
               "small_region_area_fraction": float(rebuilt["summary"]["small_region_area_fraction"]),
               "chunks": chunks, "full_tokens_and_owners_saved": bool(save_tokens), "block_patches": 64,
               "radius_um": 100, "pixel_um": .5, "area_per_center_um2": AREA,
               "owner_exclusion_codes": {"invalid_support": INVALID_OWNER, "outer_other": OUTER_OWNER, "multi": MULTI_OWNER},
               "owner_identity": "versioned actual region or unordered actual region pair; components of same pair unioned",
               "query_scope": "registered 0.5um centres only; no arbitrary cell barycenter query",
               "D_changed_pixels": 0, "area_conservation_exact": sum(totals[k + "_pixels"] for k in ROLE_NAMES) == totals["pixel_count"],
               "actual_owner_semantic_mismatches": 0, "region_RAG_rebuilt_from_probe_labels": True,
               "support_source_clearance_immutable_reused": True, "wall_seconds": time.monotonic() - start}
    if int(owner_pixels.sum()) != totals["interior_pixels"] + totals["interface_pixels"]:
        raise RuntimeError("unique actual owner carrier areas do not equal Core area")
    _write_json(geo / "summary.json", summary)
    _write_json(geo / "geometry_summary.json", summary)
    return summary


class OwnerGeometryStore:
    """Bounded cached access to emitted actual owners at registered centres."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.summary = json.loads((self.directory / "geometry_summary.json").read_text())
        self.chunks = self.summary["chunks"]
        if not self.chunks:
            raise ValueError("this geometry intentionally saved scalar results only")
        self.ends = np.asarray([row["end"] for row in self.chunks])
        self.cache = OrderedDict()
        self.owners = pd.read_parquet(self.directory / "partition_owners.parquet")

    def patch(self, index):
        number = int(np.searchsorted(self.ends, index, side="right"))
        if number >= len(self.chunks) or index < 0:
            raise IndexError(index)
        if number not in self.cache:
            with np.load(self.directory / self.chunks[number]["filename"], allow_pickle=False) as saved:
                self.cache[number] = saved["actual_owner"]
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(number)
        return self.cache[number][index - int(self.chunks[number]["begin"])]
