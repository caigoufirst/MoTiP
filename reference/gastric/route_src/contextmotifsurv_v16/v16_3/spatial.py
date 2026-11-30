"""Exact 0.5 um V16-3 support, patch regions, anchors and 100 um geometry.

No WSI, feature or clinical input is read here.  A prepared acquisition is reused
for every label perturbation.  Areas count effective pixel squares; geometry is
evaluated at *all* support-pixel centres against the actual square edges.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PX = 224
UM = .5
AREA = .25
WIDTH_PIXELS = 200
SCHEMA = "contextmotifsurv.v16.v16_3.spatial.1"
ALGORITHM = "actual_support_patch_graph_exact_square_distance_v1"


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


class UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int64)

    def find(self, x: int) -> int:
        while int(self.parent[x]) != x:
            self.parent[x] = self.parent[int(self.parent[x])]
            x = int(self.parent[x])
        return x

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


@dataclass
class PackedSupport:
    directory: Path
    metadata: dict
    packed: np.ndarray

    @classmethod
    def open(cls, directory: str | Path) -> "PackedSupport":
        directory = Path(directory)
        metadata = json.loads((directory / "support_raster.json").read_text())
        packed = np.load(directory / "effective_core_support_global_0p5um.packbits.npy",
                         mmap_mode="r", allow_pickle=False)
        if metadata.get("bitorder", "little") != "little":
            raise ValueError("registered little-endian support bits required")
        if tuple(metadata["pixel_size_um"]) != (UM, UM):
            raise ValueError("registered 0.5 um support required")
        h, w = map(int, metadata["unpacked_shape"])
        if h % PX or w % PX or packed.shape != (h, (w + 7) // 8):
            raise ValueError("support shape is inconsistent with 224-pixel patches")
        return cls(directory, metadata, packed)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(map(int, self.metadata["unpacked_shape"]))

    @property
    def origin(self) -> tuple[float, float]:
        return tuple(map(float, self.metadata["origin_um"]))

    def read(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Exact rectangular bit extraction; out-of-bounds squares are invalid."""
        if y1 < y0 or x1 < x0:
            raise ValueError("negative rectangle")
        result = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        h, w = self.shape
        ya, yb, xa, xb = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
        if yb > ya and xb > xa:
            ba, bb = xa // 8, (xb + 7) // 8
            bits = np.unpackbits(self.packed[ya:yb, ba:bb], axis=1, bitorder="little")
            result[ya-y0:yb-y0, xa-x0:xb-x0] = bits[:, xa-8*ba:xb-8*ba]
        return result

    def patch(self, row: int, column: int) -> np.ndarray:
        return self.read(row*PX, (row+1)*PX, column*PX, (column+1)*PX)


@dataclass
class PreparedSupport:
    support: PackedSupport
    frame: pd.DataFrame
    lookup: np.ndarray
    contacts: pd.DataFrame
    segments: pd.DataFrame
    boundary: pd.DataFrame
    directory: Path

    def patch(self, index: int) -> np.ndarray:
        row = self.frame.iloc[index]
        return self.support.patch(int(row.global_grid_row), int(row.global_grid_column))


def _true_runs(value: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], np.asarray(value, bool), [False])).astype(np.int8)
    change = np.diff(padded)
    return list(zip(np.flatnonzero(change == 1).tolist(), np.flatnonzero(change == -1).tolist()))


def prepare_support(acquisition_dir: str | Path, valid_patch_frame: pd.DataFrame,
                    output_dir: str | Path) -> PreparedSupport:
    """Persist exact contact runs and boundary lengths in the supplied row order.

    The frame must enumerate every qualified patch exactly once.  It is normally
    the immutable feature mapping, not the full nominal-grid manifest.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    support = PackedSupport.open(acquisition_dir)
    frame = valid_patch_frame.reset_index(drop=True).copy()
    for column in ("patient_id", "wsi_id", "global_grid_row", "global_grid_column", "patch_id"):
        if column not in frame:
            raise ValueError(f"missing spatial patch identity {column}")
    if frame.patch_id.duplicated().any() or frame[["global_grid_row", "global_grid_column"]].duplicated().any():
        raise ValueError("duplicate spatial patch")
    if frame.patient_id.nunique() != 1 or frame.wsi_id.nunique() != 1:
        raise ValueError("one WSI and one patient per support")
    grid_shape = tuple(v // PX for v in support.shape)
    lookup = np.full(grid_shape, -1, dtype=np.int32)
    nominal = pd.read_parquet(Path(acquisition_dir) / "full_grid_core_only_patch_manifest.parquet")
    qualified = nominal[nominal.qc_pass.astype(bool)]
    if set(qualified.patch_id.astype(str)) != set(frame.patch_id.astype(str)):
        raise ValueError("valid frame does not equal the complete QC-qualified patch set")
    nominal_lookup = {(int(r.global_grid_row), int(r.global_grid_column)): r for r in nominal.itertuples(index=False)}
    edges = np.zeros((len(frame), 4, PX), dtype=bool)  # left/right/top/bottom
    areas = np.zeros(len(frame), dtype=np.int64)
    internal_edges = np.zeros(len(frame), dtype=np.int64)
    for i, row in enumerate(frame.itertuples(index=False)):
        r, col = int(row.global_grid_row), int(row.global_grid_column)
        lookup[r, col] = i
        mask = support.patch(r, col)
        areas[i] = np.count_nonzero(mask)
        if not areas[i]:
            raise ValueError("qualified patch has empty effective support")
        edges[i] = np.stack((mask[:, 0], mask[:, -1], mask[0, :], mask[-1, :]))
        internal_edges[i] = np.count_nonzero(mask[:, 1:] != mask[:, :-1]) + np.count_nonzero(mask[1:, :] != mask[:-1, :])
    if "actual_valid_tissue_area_um2" in frame:
        supplied = frame.actual_valid_tissue_area_um2.to_numpy(float)
        if not np.array_equal(supplied, areas * AREA):
            raise ValueError("spatial patch area disagrees with exact effective support")
    frame["effective_support_pixels"] = areas
    frame["actual_valid_tissue_area_um2"] = areas * AREA
    contacts, segments, boundaries = [], [], []
    for i, row in enumerate(frame.itertuples(index=False)):
        r, col = int(row.global_grid_row), int(row.global_grid_column)
        lengths = defaultdict(int, {"background": int(internal_edges[i]), "qc_hole": 0, "missing_image": 0, "roi_truncation": 0})
        for direction, dr, dc, side, other_side in (("left", 0, -1, 0, 1), ("right", 0, 1, 1, 0), ("up", -1, 0, 2, 3), ("down", 1, 0, 3, 2)):
            rr, cc = r+dr, col+dc
            inside = 0 <= rr < grid_shape[0] and 0 <= cc < grid_shape[1]
            j = int(lookup[rr, cc]) if inside else -1
            if j >= 0:
                lengths["background"] += int(np.count_nonzero(edges[i, side] & ~edges[j, other_side]))
                common = edges[i, side] & edges[j, other_side]
                if direction in ("right", "down") and common.any():
                    contact_id = len(contacts)
                    contacts.append({"contact_id": contact_id, "patch_a": i, "patch_b": j, "direction": direction, "length_um": int(common.sum())*UM})
                    for start, stop in _true_runs(common):
                        if direction == "right":
                            x0 = x1 = (col+1)*PX
                            y0, y1 = r*PX+start, r*PX+stop
                        else:
                            y0 = y1 = (r+1)*PX
                            x0, x1 = col*PX+start, col*PX+stop
                        segments.append({"contact_id": contact_id, "patch_a": i, "patch_b": j, "x0_px": x0, "y0_px": y0, "x1_px": x1, "y1_px": y1})
            else:
                kind = "roi_truncation" if not inside else "qc_hole"
                record = nominal_lookup.get((rr, cc))
                if record is not None:
                    explicit = str(getattr(record, "invalid_boundary_type", getattr(record, "boundary_type", "")))
                    reasons = str(getattr(record, "qc_reasons", "")) + str(getattr(record, "core_qc_reasons", ""))
                    if explicit == "missing_image" or any(word in reasons for word in ("out_of_bounds", "read_error", "metrics_missing")):
                        kind = "missing_image"
                lengths[kind] += int(edges[i, side].sum())
        boundaries.append({"patch_index": i, **{f"{key}_boundary_um": value*UM for key, value in lengths.items()}})
    contacts = pd.DataFrame(contacts, columns=["contact_id", "patch_a", "patch_b", "direction", "length_um"])
    segments = pd.DataFrame(segments, columns=["contact_id", "patch_a", "patch_b", "x0_px", "y0_px", "x1_px", "y1_px"])
    boundaries = pd.DataFrame(boundaries)
    frame.to_parquet(output_dir / "valid_patch_support.parquet", index=False)
    contacts.to_parquet(output_dir / "actual_patch_contacts.parquet", index=False)
    segments.to_parquet(output_dir / "actual_contact_segments.parquet", index=False)
    boundaries.to_parquet(output_dir / "patch_support_boundaries.parquet", index=False)
    _json(output_dir / "support_preparation.json", {
        "schema_version": SCHEMA, "algorithm_version": ALGORITHM,
        "acquisition_dir": str(Path(acquisition_dir).resolve()), "n_patches": len(frame),
        "effective_support_pixels": int(areas.sum()), "effective_area_um2": int(areas.sum())*AREA,
        "origin_um": list(support.origin), "unpacked_shape": list(support.shape),
        "anchors": "every true original effective-support-pixel centre, weight 0.25 um2",
        "contact_count": len(contacts), "positive_contact_only": True,
        "within_patch_support_components": "not split: registered region nodes are qualified patches",
        "background_boundary_semantics": "includes external and internal background; biological type unresolved",
    })
    return PreparedSupport(support, frame, lookup, contacts, segments, boundaries, output_dir)


def load_prepared(output_dir: str | Path) -> PreparedSupport:
    output_dir = Path(output_dir)
    meta = json.loads((output_dir / "support_preparation.json").read_text())
    support = PackedSupport.open(meta["acquisition_dir"])
    frame = pd.read_parquet(output_dir / "valid_patch_support.parquet")
    lookup = np.full(tuple(v // PX for v in support.shape), -1, dtype=np.int32)
    lookup[frame.global_grid_row.to_numpy(int), frame.global_grid_column.to_numpy(int)] = np.arange(len(frame))
    return PreparedSupport(support, frame, lookup,
                           pd.read_parquet(output_dir / "actual_patch_contacts.parquet"),
                           pd.read_parquet(output_dir / "actual_contact_segments.parquet"),
                           pd.read_parquet(output_dir / "patch_support_boundaries.parquet"), output_dir)


def build_regions(prepared: PreparedSupport, labels: np.ndarray,
                  output_dir: str | Path | None = None, model_id: str = "unspecified") -> dict:
    labels = np.asarray(labels, dtype=np.int32)
    frame, contacts = prepared.frame, prepared.contacts
    if labels.shape != (len(frame),) or np.any(labels < 0) or np.any(labels >= 20):
        raise ValueError("one G20 state per complete valid patch is required")
    union = UnionFind(len(frame))
    for edge in contacts.itertuples(index=False):
        a, b = int(edge.patch_a), int(edge.patch_b)
        if labels[a] == labels[b]:
            union.union(a, b)
    roots = np.array([union.find(i) for i in range(len(frame))])
    _, patch_region = np.unique(roots, return_inverse=True)
    patch_region = patch_region.astype(np.int32)
    patch = frame.copy()
    patch["patch_index"] = np.arange(len(frame))
    patch["final_global_state"] = labels
    patch["region_id"] = patch_region
    patch["model_id"] = model_id
    boundary_names = [col for col in prepared.boundary if col.endswith("_boundary_um")]
    for col in boundary_names:
        patch[col] = prepared.boundary[col].to_numpy(float)
    regions = patch.groupby("region_id", sort=True).agg(
        final_global_state=("final_global_state", "first"),
        valid_patch_count=("patch_id", "size"),
        effective_support_pixels=("effective_support_pixels", "sum"),
        area_um2=("actual_valid_tissue_area_um2", "sum"),
        **{col: (col, "sum") for col in boundary_names}).reset_index()
    regions["small_region_less_than_3_patches"] = regions.valid_patch_count < 3
    rag_lengths = defaultdict(float)
    for edge in contacts.itertuples(index=False):
        a, b = int(patch_region[int(edge.patch_a)]), int(patch_region[int(edge.patch_b)])
        if a != b:
            rag_lengths[tuple(sorted((a, b)))] += float(edge.length_um)
    rag = pd.DataFrame([{"region_a": a, "region_b": b,
                         "state_a": int(regions.iloc[a].final_global_state),
                         "state_b": int(regions.iloc[b].final_global_state),
                         "shared_boundary_um": length,
                         "region_a_area_um2": float(regions.iloc[a].area_um2),
                         "region_b_area_um2": float(regions.iloc[b].area_um2)}
                        for (a, b), length in sorted(rag_lengths.items())],
                       columns=["region_a", "region_b", "state_a", "state_b", "shared_boundary_um", "region_a_area_um2", "region_b_area_um2"])
    total = int(frame.effective_support_pixels.sum())
    small = int(regions.loc[regions.small_region_less_than_3_patches, "effective_support_pixels"].sum())
    state_boundary = np.zeros(len(regions), dtype=float)
    for row in rag.itertuples(index=False):
        state_boundary[int(row.region_a)] += row.shared_boundary_um
        state_boundary[int(row.region_b)] += row.shared_boundary_um
    regions["state_boundary_um"] = state_boundary
    regions["total_perimeter_um"] = regions[boundary_names].sum(axis=1) + state_boundary
    regions["model_id"] = model_id
    summary = {"schema_version": SCHEMA, "algorithm_version": ALGORITHM, "model_id": model_id,
               "patient_id": str(frame.patient_id.iloc[0]), "wsi_id": str(frame.wsi_id.iloc[0]),
               "n_valid_patches": len(frame), "region_count": len(regions), "rag_edges": len(rag),
               "total_support_pixels": total, "effective_area_um2": total*AREA,
               "small_region_support_pixels": small, "small_region_area_um2": small*AREA,
               "small_region_area_fraction": small/total,
               "area_conservation_exact": int(regions.effective_support_pixels.sum()) == total,
               "region_connectivity": "same-state patch components of positive-length true-support four-neighbour graph",
               "rag_positive_length_only": bool(rag.empty or rag.shared_boundary_um.gt(0).all())}
    result = {"patch_region": patch_region, "patch_labels": labels, "patch_mapping": patch,
              "regions": regions, "rag": rag, "summary": summary}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        patch.to_parquet(out / "patch_region_mapping.parquet", index=False)
        regions.to_parquet(out / "regions.parquet", index=False)
        rag.to_parquet(out / "region_adjacency.parquet", index=False)
        _json(out / "region_summary.json", summary)
    return result


def interface_segments(prepared: PreparedSupport, region_result: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Connected shared-boundary components for each unordered region pair.

    Closed line segments meeting at an endpoint belong to the same component;
    distinct region pairs always remain distinct, including at junctions.
    """
    patch_region = region_result["patch_region"]
    segments = prepared.segments.copy()
    a = patch_region[segments.patch_a.to_numpy(int)]
    b = patch_region[segments.patch_b.to_numpy(int)]
    segments["region_a"], segments["region_b"] = np.minimum(a, b), np.maximum(a, b)
    segments = segments[segments.region_a != segments.region_b].reset_index(drop=True)
    union = UnionFind(len(segments))
    vertices = {}
    for i, row in enumerate(segments.itertuples(index=False)):
        pair = (int(row.region_a), int(row.region_b))
        for x, y in ((row.x0_px, row.y0_px), (row.x1_px, row.y1_px)):
            key = (*pair, int(x), int(y))
            if key in vertices:
                union.union(i, vertices[key])
            else:
                vertices[key] = i
    roots = np.array([union.find(i) for i in range(len(segments))], dtype=np.int64)
    _, components = np.unique(roots, return_inverse=True)
    segments["interface_id"] = components.astype(np.int32)
    segments["length_um"] = (abs(segments.x1_px-segments.x0_px) + abs(segments.y1_px-segments.y0_px))*UM
    interfaces = segments.groupby("interface_id", sort=True).agg(
        region_a=("region_a", "first"), region_b=("region_b", "first"),
        shared_boundary_um=("length_um", "sum"), segment_count=("contact_id", "size")).reset_index()
    states = region_result["regions"].final_global_state.to_numpy(int)
    interfaces["state_a"] = states[interfaces.region_a.to_numpy(int)]
    interfaces["state_b"] = states[interfaces.region_b.to_numpy(int)]
    return segments, interfaces


@lru_cache(maxsize=4)
def _shell_offsets(radius: int) -> np.ndarray:
    """Only offsets not conclusively classified by centre EDT bounds."""
    value = []
    lower2 = (radius+.5)**2
    upper2 = (radius+math.sqrt(.5))**2
    for dy in range(-radius-1, radius+2):
        for dx in range(-radius-1, radius+2):
            centre2 = dx*dx+dy*dy
            square2 = max(abs(dx)-.5, 0)**2 + max(abs(dy)-.5, 0)**2
            if lower2 < centre2 <= upper2 and square2 <= radius*radius:
                value.append((dy, dx))
    return np.asarray(value, dtype=np.int32).reshape(-1, 2)


def exact_away_from_support_edge(mask_with_halo: np.ndarray, core: tuple[slice, slice],
                                radius: int = WIDTH_PIXELS) -> np.ndarray:
    """True iff centre-to-complement-pixel-square distance strictly exceeds r.

    For centre distance d, square distance is bounded by [d-sqrt(.5), d-.5].
    The thin unresolved lattice annulus is checked exhaustively.  The caller
    supplies radius+1 real-support pixels of halo (false beyond image bounds).
    """
    from scipy.ndimage import distance_transform_edt
    mask = np.asarray(mask_with_halo, dtype=bool)
    distance = distance_transform_edt(mask)[core]
    core_mask = mask[core]
    result = core_mask & (distance > radius+.5)
    unresolved = result & (distance <= radius+math.sqrt(.5))
    yy, xx = np.nonzero(unresolved)
    yy += int(core[0].start or 0)
    xx += int(core[1].start or 0)
    near = np.zeros(len(yy), dtype=bool)
    for dy, dx in _shell_offsets(radius):
        near |= ~mask[yy+int(dy), xx+int(dx)]
    result[(yy-int(core[0].start or 0))[near], (xx-int(core[1].start or 0))[near]] = False
    return result


def prepare_edge_clearance(prepared: PreparedSupport, tile_pixels: int = 2048,
                           progress=None) -> Path:
    """Cache strict >100 um support-edge clearance; exact and label-independent."""
    target = prepared.directory / "strict_over100um_support_clearance.packbits.npy"
    meta = prepared.directory / "strict_over100um_support_clearance.json"
    if target.exists() and meta.exists():
        return target
    if tile_pixels % 8:
        raise ValueError("tile width must be divisible by 8")
    h, w = prepared.support.shape
    result = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint8, shape=(h, w//8))
    halo = WIDTH_PIXELS+1
    tiles = 0
    for y in range(0, h, tile_pixels):
        for x in range(0, w, tile_pixels):
            hh, ww = min(tile_pixels, h-y), min(tile_pixels, w-x)
            block = prepared.support.read(y-halo, y+hh+halo, x-halo, x+ww+halo)
            if block[halo:halo+hh, halo:halo+ww].any():
                clear = exact_away_from_support_edge(block, (slice(halo, halo+hh), slice(halo, halo+ww)))
                result[y:y+hh, x//8:(x+ww)//8] = np.packbits(clear, axis=1, bitorder="little")
            else:
                result[y:y+hh, x//8:(x+ww)//8] = 0
            tiles += 1
            if progress:
                progress({"step": "support_clearance", "tiles": tiles, "y": y, "x": x})
    result.flush()
    _json(meta, {"schema_version": SCHEMA, "algorithm_version": ALGORITHM,
                 "threshold_um": 100, "strict_greater_than": True, "tiles": tiles,
                 "distance_target": "union of closed invalid support pixel squares and image exterior",
                 "method": "centre EDT bounds plus exhaustive exact square-distance annulus",
                 "approximation": False})
    return target


def geometry100(prepared: PreparedSupport, region_result: dict, output_dir: str | Path,
                chunk_patches: int = 64, progress=None) -> dict:
    """Compute all-anchor mutually exclusive geometry, stored as lossless chunks.

    Tokens: 0 invalid, 1 outer/other exclusion, 2 multi-interface exclusion,
    10+S interior, 100+20*min(S,T)+max(S,T) interface.  These encode semantic
    state/pair roles, not unstable cross-grid region-instance IDs.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clearance = np.load(prepare_edge_clearance(prepared, progress=progress), mmap_mode="r", allow_pickle=False)
    segments, interfaces = interface_segments(prepared, region_result)
    segments.to_parquet(output_dir / "shared_interface_segments.parquet", index=False)
    interfaces.to_parquet(output_dir / "shared_interface_components.parquet", index=False)
    candidates = defaultdict(list)
    grid_h, grid_w = prepared.lookup.shape
    patch_region = region_result["patch_region"]
    for row in segments.itertuples(index=False):
        xlo, xhi = min(row.x0_px, row.x1_px)-WIDTH_PIXELS, max(row.x0_px, row.x1_px)+WIDTH_PIXELS
        ylo, yhi = min(row.y0_px, row.y1_px)-WIDTH_PIXELS, max(row.y0_px, row.y1_px)+WIDTH_PIXELS
        for r in range(max(0, int(ylo)//PX), min(grid_h-1, int(yhi)//PX)+1):
            for col in range(max(0, int(xlo)//PX), min(grid_w-1, int(xhi)//PX)+1):
                index = int(prepared.lookup[r, col])
                if index >= 0 and int(patch_region[index]) in (int(row.region_a), int(row.region_b)):
                    candidates[index].append(row)
    interface_tokens = np.zeros(len(interfaces), dtype=np.uint16)
    for row in interfaces.itertuples(index=False):
        lo, hi = sorted((int(row.state_a), int(row.state_b)))
        interface_tokens[int(row.interface_id)] = 100+20*lo+hi
    counts = {"interior": 0, "interface": 0, "exclusion_multi": 0, "exclusion_outer_other": 0}
    patch_rows, chunks = [], []
    axis = np.arange(PX, dtype=np.float64)+.5
    for begin in range(0, len(prepared.frame), chunk_patches):
        end = min(len(prepared.frame), begin+chunk_patches)
        tokens = np.zeros((end-begin, PX, PX), dtype=np.uint16)
        for i in range(begin, end):
            row = prepared.frame.iloc[i]
            r, col = int(row.global_grid_row), int(row.global_grid_column)
            mask = prepared.support.patch(r, col)
            host = np.full((PX, PX), -1, dtype=np.int32)
            ys, xs = r*PX+axis, col*PX+axis
            # Boundaries lie on patch-grid lines.  Along each such line the two
            # closest *distinct* components suffice: further components can
            # only confirm already-ambiguous pixels.  This replaces repeated
            # 224x224 work for fragmented runs by exact one-dimensional minima.
            lines = defaultdict(lambda: defaultdict(list))
            for segment in candidates[i]:
                if segment.x0_px == segment.x1_px:
                    key, interval = ("vertical", int(segment.x0_px)), (segment.y0_px, segment.y1_px)
                else:
                    key, interval = ("horizontal", int(segment.y0_px)), (segment.x0_px, segment.x1_px)
                lines[key][int(segment.interface_id)].append(interval)
            for (orientation, location), components in lines.items():
                along, across = (ys, xs) if orientation == "vertical" else (xs, ys)
                ids = np.asarray(sorted(components), dtype=np.int32)
                distance = np.full((len(ids), PX), np.inf)
                for k, component in enumerate(ids):
                    for start, stop in components[int(component)]:
                        np.minimum(distance[k], np.maximum(np.maximum(start-along, along-stop), 0), out=distance[k])
                for _ in range(min(2, len(ids))):
                    nearest = np.argmin(distance, axis=0)
                    minimum = distance[nearest, np.arange(PX)]
                    line_ids = ids[nearest]
                    hit = (minimum[:, None]**2+(across-location)[None, :]**2 <= WIDTH_PIXELS**2)
                    candidate_ids = np.broadcast_to(line_ids[:, None], (PX, PX))
                    if orientation == "horizontal":
                        hit, candidate_ids = hit.T, candidate_ids.T
                    hit &= mask
                    conflict = hit & (host >= 0) & (host != candidate_ids)
                    host[hit & (host == -1)] = candidate_ids[hit & (host == -1)]
                    host[conflict] = -2
                    distance[nearest, np.arange(PX)] = np.inf
            clear = np.unpackbits(clearance[r*PX:(r+1)*PX, col*(PX//8):(col+1)*(PX//8)], axis=1, bitorder="little").astype(bool)
            interior = mask & clear & (host == -1)
            interface = mask & (host >= 0)
            multi = mask & (host == -2)
            other = mask & ~(interior | interface | multi)
            token = tokens[i-begin]
            token[other], token[multi] = 1, 2
            token[interior] = 10+int(region_result["patch_labels"][i])
            token[interface] = interface_tokens[host[interface]]
            local = {"interior": int(interior.sum()), "interface": int(interface.sum()),
                     "exclusion_multi": int(multi.sum()), "exclusion_outer_other": int(other.sum())}
            if sum(local.values()) != int(mask.sum()) or np.any((token > 0) != mask):
                raise RuntimeError("100 um geometry conservation failure")
            for key, value in local.items():
                counts[key] += value
            patch_rows.append({"patch_index": i, "patch_id": str(row.patch_id),
                               "effective_support_pixels": int(mask.sum()),
                               **{key+"_pixels": value for key, value in local.items()},
                               **{key+"_area_um2": value*AREA for key, value in local.items()}})
        name = f"tokens_{begin:06d}_{end:06d}.npz"
        np.savez_compressed(output_dir / name, tokens=tokens)
        chunks.append({"begin": begin, "end": end, "filename": name})
        if progress:
            progress({"step": "geometry100", "patches_complete": end, "patches_total": len(prepared.frame)})
    pd.DataFrame(patch_rows).to_parquet(output_dir / "patch_geometry_areas.parquet", index=False)
    total = int(prepared.frame.effective_support_pixels.sum())
    summary = {"schema_version": SCHEMA, "algorithm_version": ALGORITHM,
               "patient_id": str(prepared.frame.patient_id.iloc[0]), "wsi_id": str(prepared.frame.wsi_id.iloc[0]),
               "prepared_support_dir": str(prepared.directory.resolve()), "radius_um": 100,
               "pixel_count": total, "area_um2": total*AREA,
               **{key+"_pixels": value for key, value in counts.items()},
               **{key+"_area_um2": value*AREA for key, value in counts.items()},
               "core_coverage": (counts["interior"]+counts["interface"])/total,
               "coverage_acceptance_threshold": None, "coverage_adjudication": "measured_threshold_unregistered",
               "area_conservation_exact": sum(counts.values()) == total,
               "mutually_exclusive_exact": True, "interface_components": len(interfaces),
               "interface_connectivity": "closed actual edge segments sharing endpoints, per region pair",
               "semantic_tokens": "0 invalid; 1 outer/other exclusion; 2 multi exclusion; 10+S interior; 100+20*min(S,T)+max(S,T) interface",
               "model_id": region_result["summary"].get("model_id"), "chunks": chunks}
    _json(output_dir / "geometry_summary.json", summary)
    return summary


class GeometryStore:
    def __init__(self, directory: str | Path, prepared: PreparedSupport | None = None,
                 state_mapping: dict[int, int] | None = None):
        self.directory = Path(directory)
        self.summary = json.loads((self.directory / "geometry_summary.json").read_text())
        self.prepared = prepared or load_prepared(self.summary["prepared_support_dir"])
        self.chunks = self.summary["chunks"]
        self.ends = np.asarray([row["end"] for row in self.chunks])
        self.cache = OrderedDict()
        self.token_mapping = None
        if state_mapping is not None:
            # Distinct unmatched semantic tokens never equal candidate tokens;
            # role category is preserved even for an unmatched semantic host.
            self.token_mapping = np.arange(500, dtype=np.uint16)
            for state in range(20):
                self.token_mapping[10+state] = 10+state_mapping[state] if state in state_mapping else 40+state
            for a in range(20):
                for b in range(a+1, 20):
                    token = 100+20*a+b
                    if a in state_mapping and b in state_mapping:
                        lo, hi = sorted((state_mapping[a], state_mapping[b]))
                        self.token_mapping[token] = 100+20*lo+hi
                    else:
                        self.token_mapping[token] = 600+20*a+b

    def patch(self, index: int) -> np.ndarray:
        number = int(np.searchsorted(self.ends, index, side="right"))
        if number not in self.cache:
            with np.load(self.directory / self.chunks[number]["filename"], allow_pickle=False) as source:
                self.cache[number] = source["tokens"]
            if self.token_mapping is not None:
                self.cache[number] = self.token_mapping[self.cache[number]]
            while len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(number)
        return self.cache[number][index-int(self.chunks[number]["begin"]) ]

    def read(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        result = np.zeros((y1-y0, x1-x0), dtype=np.uint16)
        h, w = self.prepared.support.shape
        for r in range(max(0, y0)//PX, (min(h, y1)+PX-1)//PX):
            for col in range(max(0, x0)//PX, (min(w, x1)+PX-1)//PX):
                index = int(self.prepared.lookup[r, col])
                if index < 0:
                    continue
                ya, yb = max(y0, r*PX), min(y1, (r+1)*PX)
                xa, xb = max(x0, col*PX), min(x1, (col+1)*PX)
                result[ya-y0:yb-y0, xa-x0:xb-x0] = self.patch(index)[ya-r*PX:yb-r*PX, xa-col*PX:xb-col*PX]
        return result


def _roles(tokens: np.ndarray) -> np.ndarray:
    # Invalid 0; outer exclusion 1; multi exclusion 2; interior 3; interface 4.
    return np.where(tokens >= 100, 4, np.where(tokens >= 10, 3, tokens)).astype(np.uint8)


def compare_anchors(original: PreparedSupport, original_labels: np.ndarray,
                    perturbed: PreparedSupport, perturbed_labels: np.ndarray,
                    original_geometry: GeometryStore | None = None,
                    perturbed_geometry: GeometryStore | None = None) -> dict:
    """Exact full-anchor state/semantic-role comparison; never matches state IDs.

    For refitted models callers must explicitly map labels and geometry tokens
    using the separately locked training-only mapping before comparing semantics.
    """
    base = np.asarray(original_labels, dtype=np.int32)
    other = np.asarray(perturbed_labels, dtype=np.int32)
    if base.shape != (len(original.frame),) or other.shape != (len(perturbed.frame),):
        raise ValueError("complete patch label vectors required")
    dx = (original.support.origin[0]-perturbed.support.origin[0])/UM
    dy = (original.support.origin[1]-perturbed.support.origin[1])/UM
    if dx != int(dx) or dy != int(dy):
        raise ValueError("registered half-grid shifts must align to the 0.5 um lattice")
    dx, dy = int(dx), int(dy)
    # -1 is a legitimate unmatched *semantic* state after a locked global-refit
    # alignment.  It remains valid support but contributes zero agreement.
    invalid_state = -1000
    other_grid = np.full(perturbed.lookup.shape, invalid_state, dtype=np.int32)
    selected = perturbed.lookup >= 0
    other_grid[selected] = other[perturbed.lookup[selected]]
    total = common = agreement = role_equal = host_equal = core_common = core_host_equal = 0
    roles_enabled = original_geometry is not None and perturbed_geometry is not None
    confusion = np.zeros((5, 5), dtype=np.int64)
    for i, row in enumerate(original.frame.itertuples(index=False)):
        r, col = int(row.global_grid_row), int(row.global_grid_column)
        mask = original.support.patch(r, col)
        ya, xa = r*PX+dy, col*PX+dx
        valid = mask & perturbed.support.read(ya, ya+PX, xa, xa+PX)
        ys = np.arange(ya, ya+PX)//PX
        xs = np.arange(xa, xa+PX)//PX
        inside_y, inside_x = (ys >= 0) & (ys < other_grid.shape[0]), (xs >= 0) & (xs < other_grid.shape[1])
        states = np.full((PX, PX), invalid_state, dtype=np.int32)
        states[np.ix_(inside_y, inside_x)] = other_grid[np.ix_(ys[inside_y], xs[inside_x])]
        if np.any(valid & (states == invalid_state)):
            raise RuntimeError("true perturbed support has no qualified patch/state")
        total += int(mask.sum())
        common += int(valid.sum())
        agreement += int(np.count_nonzero(valid & (states == base[i])))
        if roles_enabled:
            first = original_geometry.patch(i)
            second = perturbed_geometry.read(ya, ya+PX, xa, xa+PX)
            if np.any((first > 0) != mask) or np.any(valid & (second == 0)):
                raise RuntimeError("geometry support differs from fixed anchors")
            ar, br = _roles(first), _roles(second)
            role_equal += int(np.count_nonzero(valid & (ar == br)))
            host_equal += int(np.count_nonzero(valid & (first == second)))
            both_core = valid & (first >= 10) & (second >= 10)
            core_common += int(both_core.sum())
            core_host_equal += int(np.count_nonzero(both_core & (first == second)))
            confusion += np.bincount((ar[valid]*5+br[valid]).astype(int), minlength=25).reshape(5, 5)
    result = {"schema_version": SCHEMA, "algorithm_version": ALGORITHM,
              "patient_id": str(original.frame.patient_id.iloc[0]), "wsi_id": str(original.frame.wsi_id.iloc[0]),
              "offset_x_um": perturbed.support.origin[0]-original.support.origin[0],
              "offset_y_um": perturbed.support.origin[1]-original.support.origin[1],
              "original_anchor_pixels": total, "common_anchor_pixels": common,
              "same_state_anchor_pixels": agreement,
              "original_anchor_area_um2": total*AREA, "common_anchor_area_um2": common*AREA,
              "same_state_anchor_area_um2": agreement*AREA,
              "coverage": common/total, "agreement": agreement/common if common else None,
              "state_rematching": False, "anchor_subsampling": False}
    if roles_enabled:
        result.update({"same_role_pixels": role_equal, "same_semantic_host_pixels": host_equal,
                       "role_agreement": role_equal/common if common else None,
                       "semantic_host_agreement": host_equal/common if common else None,
                       "common_core_pixels": core_common, "same_core_host_pixels": core_host_equal,
                       "common_core_host_agreement": core_host_equal/core_common if core_common else None,
                       "role_confusion_counts": confusion.tolist(),
                       "role_stability_acceptance_threshold": None})
    return result


def patient_balanced_summary(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate actual area within patients, then average patient rates equally."""
    metrics = (("small_region_area_um2", "effective_area_um2", "small_region_area_fraction"),
               ("common_anchor_area_um2", "original_anchor_area_um2", "coverage"),
               ("same_state_anchor_area_um2", "common_anchor_area_um2", "agreement"),
               ("same_role_pixels", "common_anchor_pixels", "role_agreement"),
               ("same_semantic_host_pixels", "common_anchor_pixels", "semantic_host_agreement"),
               ("same_core_host_pixels", "common_core_pixels", "common_core_host_agreement"))
    value_cols = sorted({col for numerator, denominator, _ in metrics if numerator in rows and denominator in rows for col in (numerator, denominator)})
    patient = rows.groupby("patient_id", sort=True)[value_cols].sum().reset_index()
    summary = {"patients": len(patient), "wsi_count": int(rows.wsi_id.nunique()) if "wsi_id" in rows else len(rows),
               "aggregation": "sum actual areas across WSI within patient, then equal patient mean"}
    for numerator, denominator, metric in metrics:
        if numerator in patient and denominator in patient:
            patient[metric] = patient[numerator]/patient[denominator].replace(0, np.nan)
            values = patient[metric].to_numpy(float)
            summary["patient_balanced_"+metric] = float(np.mean(values)) if np.isfinite(values).all() else None
            summary["worst_patient_"+metric] = float(np.max(values) if metric == "small_region_area_fraction" else np.min(values)) if np.isfinite(values).all() else None
    return patient, summary


def synthetic_verification(output_dir: str | Path) -> dict:
    """Bounded independent geometry and physical-anchor oracles, no WSI reads."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, condition, **detail):
        record = {"check": name, "passed": bool(condition), **detail}
        checks.append(record)
        if not condition:
            _json(output_dir / "verification.json", {"passed": False, "checks": checks})
            raise AssertionError(name)

    rng = np.random.RandomState(160399)
    for radius in (1, 2, 3, 5, 8):
        side, halo = 23, radius+1
        mask = rng.uniform(size=(side+2*halo, side+2*halo)) > .03
        core = (slice(halo, halo+side), slice(halo, halo+side))
        got = exact_away_from_support_edge(mask, core, radius)
        iy, ix = np.nonzero(~mask)
        yy, xx = np.indices((side, side))
        dy = np.maximum(np.abs(yy.ravel()[:, None]+halo-iy[None, :])-.5, 0)
        dx = np.maximum(np.abs(xx.ravel()[:, None]+halo-ix[None, :])-.5, 0)
        expect = (np.min(dx*dx+dy*dy, axis=1) > radius*radius).reshape(side, side)
        check(f"exact_square_distance_random_radius_{radius}", np.array_equal(got, expect))
    mask = np.ones((812, 812), dtype=bool)
    mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1] = False, False, False, False
    mask[406, 406] = False
    core = (slice(202, 610), slice(202, 610))
    got = exact_away_from_support_edge(mask, core)
    yy, xx = np.indices(got.shape)
    dx = np.maximum(abs(xx+202-406)-.5, 0)
    dy = np.maximum(abs(yy+202-406)-.5, 0)
    expected = dx*dx+dy*dy > WIDTH_PIXELS**2
    check("exact_square_distance_100um_full_lattice_annulus", np.array_equal(got, expected),
          anchors=got.size, unresolved_offset_count=len(_shell_offsets(WIDTH_PIXELS)))

    def fixture(name, support, origin=(0., 0.), excluded=()):
        directory = output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "effective_core_support_global_0p5um.packbits.npy",
                np.packbits(support, axis=1, bitorder="little"))
        _json(directory / "support_raster.json", {"origin_um": list(origin), "pixel_size_um": [UM, UM],
                                                  "unpacked_shape": list(support.shape), "bitorder": "little"})
        rows = []
        for r in range(support.shape[0]//PX):
            for col in range(support.shape[1]//PX):
                pixels = int(support[r*PX:(r+1)*PX, col*PX:(col+1)*PX].sum())
                passed = (r, col) not in excluded
                rows.append({"patient_id": "synthetic", "wsi_id": "synthetic", "patch_id": f"r{r}c{col}",
                             "global_grid_row": r, "global_grid_column": col,
                             "qc_pass": passed, "boundary_type": "none" if passed else "qc_hole",
                             "actual_valid_tissue_area_um2": pixels*AREA})
        nominal = pd.DataFrame(rows)
        nominal.to_parquet(directory / "full_grid_core_only_patch_manifest.parquet", index=False)
        return prepare_support(directory, nominal[nominal.qc_pass].reset_index(drop=True), directory / "prepared")

    support = np.ones((PX*2, PX*2), dtype=bool)
    prepared = fixture("square", support)
    reg = build_regions(prepared, np.array([0, 1, 2, 2]), output_dir / "square_regions", "synthetic")
    check("four_neighbour_regions_and_real_rag", len(reg["regions"]) == 3 and len(reg["rag"]) == 3)
    geom = geometry100(prepared, reg, output_dir / "square_geometry")
    check("geometry_conservation_and_ambiguity", geom["area_conservation_exact"] and geom["exclusion_multi_pixels"] > 0)
    # Independent direct analytic oracle at every pixel against the three full
    # shared segments; no candidate filtering, EDT, or geometry helper reused.
    store = GeometryStore(output_dir / "square_geometry", prepared)
    yy, xx = np.indices(support.shape)
    x, y = xx+.5, yy+.5
    expected_tokens = np.ones(support.shape, dtype=np.uint16)
    states = np.repeat(np.repeat(np.array([[0, 1], [2, 2]]), PX, axis=0), PX, axis=1)
    memberships = []
    for pair, (x0, y0, x1, y1) in [((0, 1), (PX, 0, PX, PX)),
                                  ((0, 2), (0, PX, PX, PX)),
                                  ((1, 2), (PX, PX, PX*2, PX))]:
        dx = np.maximum(np.maximum(x0-x, x-x1), 0)
        dy = np.maximum(np.maximum(y0-y, y-y1), 0)
        memberships.append(((dx*dx+dy*dy <= WIDTH_PIXELS**2) & np.isin(states, pair), pair))
    multiplicity = sum(hit.astype(np.uint8) for hit, _ in memberships)
    outside_clear = np.minimum.reduce([x, y, PX*2-x, PX*2-y]) > WIDTH_PIXELS
    expected_tokens[(multiplicity == 0) & outside_clear] = (10+states[(multiplicity == 0) & outside_clear]).astype(np.uint16)
    expected_tokens[multiplicity >= 2] = 2
    for hit, pair in memberships:
        expected_tokens[hit & (multiplicity == 1)] = 100+20*pair[0]+pair[1]
    got_tokens = store.read(0, PX*2, 0, PX*2)
    check("all_anchor_100um_interface_oracle", np.array_equal(got_tokens, expected_tokens), anchors=int(support.sum()))
    same = compare_anchors(prepared, np.array([0, 1, 2, 2]), prepared, np.array([0, 1, 2, 2]), store, store)
    check("identity_state_role_anchor_agreement", same["coverage"] == same["agreement"] == same["role_agreement"] == same["semantic_host_agreement"] == 1)
    shifted = fixture("shift", support, (56., 56.))
    equal = compare_anchors(prepared, np.zeros(4, np.int32), shifted, np.zeros(4, np.int32))
    check("half_open_real_shift_coverage_full_anchor_denominator", equal["original_anchor_pixels"] == (PX*2)**2 and equal["common_anchor_pixels"] == (PX*2-112)**2 and equal["agreement"] == 1)
    broken = support.copy()
    broken[:PX, PX] = False
    broken[PX, :] = False
    no_contact = fixture("broken_contact", broken)
    disconnected = build_regions(no_contact, np.zeros(4, np.int32))
    check("same_state_contact_never_crosses_false_pixels", len(disconnected["regions"]) == 3,
          region_count=len(disconnected["regions"]))
    check("small_region_uses_actual_partial_support_area", disconnected["summary"]["effective_area_um2"] == broken.sum()*AREA and
          disconnected["summary"]["small_region_area_um2"] == broken.sum()*AREA)
    summary = {"schema_version": SCHEMA, "algorithm_version": ALGORITHM,
               "passed": all(item["passed"] for item in checks), "checks": checks,
               "real_WSI_reads": 0, "confirmation_reads": 0,
               "scope": "bounded independent primitive verification; not real WSI acceptance"}
    _json(output_dir / "verification.json", summary)
    return summary
