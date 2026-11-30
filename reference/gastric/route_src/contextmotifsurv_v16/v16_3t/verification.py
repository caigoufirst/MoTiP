"""Independent T audits: source readers and scientific checks have no producer imports.

The compact reader is exercised separately as a public query interface. All
expected values below come directly from original PackedD, acquisition/G tables,
P raw/graph and S instance assets. Audit outputs are supplied to an explicit,
budgeted sink by the caller; this module never writes scratch implicitly.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

NS = "v16_3t_development_cell_graphs_2tb_v1"
BR = "TCGA-BR-7703-01Z-00-DX1"
DICTIONARY = "v16_2i_full_P356_seed011"
ASSIGNMENT = "patch_to_frozen_seed11_prototype_probe_v1"
TOPOS = ("dyad", "open_path", "triangle")
STATUS = ("assigned", "invalid_support", "input_unknown")


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def independent_numeric_digest(array):
    a = np.ascontiguousarray(array)
    header = json.dumps(dict(dtype=a.dtype.str, shape=list(a.shape), order="C"),
                        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(len(header).to_bytes(8, "little") + header + a.tobytes()).hexdigest()


def independent_token_digest(frame, tokens, ordered_ids=None):
    ids = sorted(frame.raw_id.astype(str)) if ordered_ids is None else list(ordered_ids)
    index = frame.set_index("raw_id", drop=False)
    selected = index.loc[ids] if ids else frame.iloc[:0]
    values = np.ascontiguousarray(tokens[selected.token_row.to_numpy(np.int64)] if ids else tokens[:0])
    assert values.dtype.str == "<f4"
    header = dict(schema="T_canonical_raw_tokens.1", raw_ids=ids,
                  bbox_local=[list(map(int, v)) for v in selected.bbox_local] if ids else [],
                  token_grid_bbox=[list(map(int, v)) for v in selected.token_grid_bbox] if ids else [],
                  shape=list(values.shape), dtype="<f4", order="C",
                  row_order="raw_id_lexicographic" if ordered_ids is None else "explicit_frozen_representative_order")
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(len(encoded).to_bytes(8, "little") + encoded + values.tobytes()).hexdigest()


def equal_array(actual, expected, field):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape, (field, a.shape, b.shape)
    assert np.array_equal(a, b), field
    if a.dtype.kind == b.dtype.kind == "f":
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), (field, "float bits")


def result(**values):
    return {"status": "complete", "passed": True,
            "UTC": datetime.now(timezone.utc).isoformat(), **values}


def source_baselines(root):
    root = Path(root)
    directory = root / "manifests/v16_2f_full_development_G20_v1"
    tasks = pd.read_csv(root / "manifests/v16_3g_frozen_prototype_patch_assignment_v1/tasks_365.tsv",
                        sep="\t", keep_default_na=False)
    baseline = tasks[tasks.kind.eq("baseline")].sort_values("development_order").reset_index(drop=True)
    development = pd.read_csv(directory / "development_patient_order_356.tsv", sep="\t")
    development = development.sort_values("development_order").reset_index(drop=True)
    sealed = pd.read_csv(directory / "confirmation_patient_seal.tsv", sep="\t")
    reference = pd.read_csv(directory / "reference_patients_6.tsv", sep="\t")
    assert len(tasks) == 365 and len(baseline) == len(development) == 356
    assert baseline.patient_id.is_unique and baseline.wsi_id.is_unique
    for field in ("development_order", "patient_id", "wsi_id"):
        equal_array(baseline[field], development[field], field)
    equal_array(baseline.development_order, np.arange(1, 357), "consecutive development order")
    assert int(baseline.n_patches.sum()) == 4769793
    assert set(baseline.patient_id).isdisjoint(sealed.patient_id)
    assert set(baseline.patient_id).isdisjoint(reference.patient_id)
    assert len(sealed) == len(reference) == 6 and sealed.seal_status.eq("fully_sealed").all()
    assert baseline.dictionary_id.eq(DICTIONARY).all()
    assert baseline.assignment_contract_id.eq(ASSIGNMENT).all()
    assert baseline.iloc[0].wsi_id == BR
    assert baseline.iloc[1].wsi_id == "TCGA-D7-8574-01Z-00-DX1"
    assert baseline.iloc[16].wsi_id == "TCGA-HU-8249-01Z-00-DX1"
    return baseline


def verify_source_manifest(root, frozen_manifest=None):
    """Cross-check all 356 identities and registered assignment row counts."""
    f = source_baselines(root)
    count = 0
    for row in f.itertuples(index=False):
        assignment = Path(row.assignment_dir) / "patch_assignments.parquet"
        for path in (Path(row.acquisition_dir) / "support_raster.json",
                     Path(row.acquisition_dir) / "effective_core_support_global_0p5um.packbits.npy",
                     Path(row.acquisition_manifest_path), assignment):
            assert path.is_file(), str(path)
        g = pd.read_parquet(assignment, columns=["patient_id", "wsi_id", "patch_id", "probe_state",
                 "dictionary_id", "assignment_contract_id", "effective_support_pixels"])
        assert len(g) == row.n_patches and g.patch_id.is_unique
        assert g.patient_id.eq(row.patient_id).all() and g.wsi_id.eq(row.wsi_id).all()
        assert g.probe_state.between(0, 19).all()
        assert g.dictionary_id.eq(DICTIONARY).all() and g.assignment_contract_id.eq(ASSIGNMENT).all()
        assert int(g.effective_support_pixels.sum()) * .25 == row.effective_area_um2
        count += len(g)
    if frozen_manifest is not None:
        t = pd.read_csv(frozen_manifest, sep="\t", keep_default_na=False).sort_values("development_order")
        assert len(t) == 356
        for field in ("patient_id", "wsi_id", "development_order", "acquisition_dir", "n_patches"):
            equal_array(t[field], f[field], "frozen " + field)
    schedule = [2, 17] + [i for i in range(2, 357) if i not in (2, 17)]
    return result(development_patients=356, baseline_WSIs=356, patches=count,
                  BR_reused=True, remaining_production_order=schedule,
                  first_new_WSI=f.iloc[1].wsi_id, native20x_check_WSI=f.iloc[16].wsi_id,
                  sealed_patients_excluded=6, old_reference_patients_excluded=6,
                  assignment_identity=ASSIGNMENT, dictionary_identity=DICTIONARY,
                  WSI_headers_or_pixels_read=False)


class IndependentPatchD:
    """Direct source PackedD bit reader; no regions, O atoms or production host."""

    def __init__(self, task):
        self.task = dict(task)
        self.acquisition = Path(task["acquisition_dir"])
        self.meta_path = self.acquisition / "support_raster.json"
        self.meta = load(self.meta_path)
        assert self.meta["wsi_id"] == task["wsi_id"]
        assert self.meta["bitorder"] == "little" and self.meta["pixel_size_um"] == [.5, .5]
        origin = np.asarray(self.meta["origin_um"], np.float64) * 2
        assert np.array_equal(origin, origin.astype(np.int64))
        self.ox, self.oy = map(int, origin)
        self.h, self.w = map(int, self.meta["unpacked_shape"])
        assert self.h % 224 == self.w % 224 == 0
        self.bits_path = self.acquisition / "effective_core_support_global_0p5um.packbits.npy"
        self.bits = np.load(self.bits_path, mmap_mode="r")
        assert self.bits.dtype == np.uint8 and self.bits.shape == (self.h, (self.w + 7) // 8)
        self.assignment_path = Path(task["assignment_dir"]) / "patch_assignments.parquet"
        self.frame = pd.read_parquet(self.assignment_path).sort_values(
            ["global_grid_row", "global_grid_column", "patch_id"], kind="stable").reset_index(drop=True)
        self.manifest_path = Path(task["acquisition_manifest_path"])
        columns = ["patient_id", "wsi_id", "patch_id", "global_grid_row", "global_grid_column",
                   "center_x_um", "center_y_um", "effective_valid_tissue_area_um2"]
        self.manifest = pd.read_parquet(self.manifest_path, columns=columns)
        self.grid = np.full((self.h // 224, self.w // 224), -1, np.int32)
        for k, row in enumerate(self.frame.itertuples(index=False)):
            rr, cc = int(row.global_grid_row), int(row.global_grid_column)
            assert 0 <= rr < self.grid.shape[0] and 0 <= cc < self.grid.shape[1]
            assert self.grid[rr, cc] == -1
            self.grid[rr, cc] = k
        self.patch_ids = self.frame.patch_id.astype(str).to_numpy()
        self.states = self.frame.probe_state.to_numpy(np.int8)

    def grid_D(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, np.int64) - self.ox,
                                   np.asarray(y, np.int64) - self.oy)
        inside = (x >= 0) & (y >= 0) & (x < self.w) & (y < self.h)
        output = np.zeros(x.shape, bool)
        output[inside] = ((self.bits[y[inside], x[inside] // 8] >> (x[inside] % 8)) & 1) != 0
        return output

    def query(self, points):
        p = np.asarray(points, np.float64)
        assert p.ndim == 2 and p.shape[1] == 2 and np.isfinite(p).all()
        x, y = np.floor(p[:, 0] * 2).astype(np.int64), np.floor(p[:, 1] * 2).astype(np.int64)
        valid = self.grid_D(x, y)
        patch = np.full(len(p), -1, np.int32)
        patch[valid] = self.grid[(y[valid] - self.oy) // 224, (x[valid] - self.ox) // 224]
        status = np.where(valid, np.where(patch >= 0, 0, 2), 1).astype(np.uint8)
        patch[status == 2] = -2
        return patch, status

    def describe(self, members):
        p = np.asarray(members, np.float64)
        anchor = p[0].copy()
        for point in p[1:]:
            anchor += point
        anchor /= len(p)
        patches, status = self.query(np.vstack([anchor, p]))
        ids = [str(self.patch_ids[i]) if s == 0 else None for i, s in zip(patches, status)]
        states = [int(self.states[i]) if s == 0 else None for i, s in zip(patches, status)]
        return dict(anchor_x_um=float(anchor[0]), anchor_y_um=float(anchor[1]),
                    tissue_patch_id=ids[0], raw_tissue_state=states[0], host_status=STATUS[status[0]],
                    display_state=None if states[0] is None else f"S{states[0]+1}",
                    member_patch_ids=ids[1:], member_raw_states=states[1:],
                    member_host_statuses=[STATUS[s] for s in status[1:]],
                    cross_patch=len(set(ids[1:])) > 1, cross_state=len(set(states[1:])) > 1,
                    anchor_third_patch=status[0] == 0 and ids[0] not in ids[1:])

    def verify_inputs(self):
        f, m = self.frame, self.manifest
        assert len(f) == int(self.task["n_patches"]) and f.patch_id.is_unique and m.patch_id.is_unique
        assert not f[["global_grid_row", "global_grid_column"]].duplicated().any()
        assert f.patient_id.eq(self.task["patient_id"]).all() and f.wsi_id.eq(self.task["wsi_id"]).all()
        assert f.dictionary_id.eq(DICTIONARY).all() and f.assignment_contract_id.eq(ASSIGNMENT).all()
        assert f.probe_state.between(0, 19).all()
        joined = f.merge(m, on="patch_id", suffixes=("_g", "_source"), validate="one_to_one")
        assert len(joined) == len(f)
        for field in ("patient_id", "wsi_id", "global_grid_row", "global_grid_column",
                      "effective_valid_tissue_area_um2"):
            equal_array(joined[field + "_g"], joined[field + "_source"], "G/source " + field)
        equal_array(joined.center_x_um, self.ox / 2 + 112 * joined.global_grid_column_g + 56, "x centers")
        equal_array(joined.center_y_um, self.oy / 2 + 112 * joined.global_grid_row_g + 56, "y centers")
        counts = np.zeros(self.grid.shape, np.int64)
        for rr in range(self.grid.shape[0]):
            bits = np.unpackbits(self.bits[224 * rr:224 * (rr + 1)], axis=1, bitorder="little")[:, :self.w]
            counts[rr] = bits.reshape(224, self.grid.shape[1], 224).sum(axis=(0, 2), dtype=np.int64)
        actual = counts[f.global_grid_row.to_numpy(), f.global_grid_column.to_numpy()]
        equal_array(actual, f.effective_support_pixels, "all patch exact D areas")
        equal_array(actual * .25, f.effective_valid_tissue_area_um2, "all patch D um2")
        assert not np.any(counts[self.grid < 0])
        assert int(counts.sum()) * .25 == float(self.task["effective_area_um2"])
        return result(patches=len(f), all_D_pixels_checked=int(counts.sum()), D_pixels_without_patch=0,
                      acquisition_manifest_rows=len(m), production_host_functions_called=False,
                      region_geometry_or_O_atoms_used=False,
                      sources={str(p): sha(p) for p in (self.meta_path, self.bits_path,
                                                       self.manifest_path, self.assignment_path)})


def verify_compact_raw(root, compact, oracle, emit=lambda *args: None):
    """Read every compact raw/mask and reconstruct every removed geometry value."""
    from shapely.geometry import Polygon
    root, compact = Path(root), Path(compact)
    old = root / "results/v16_3p_br_uncolored_opportunity_v1"
    tiles = pd.read_parquet(root / "manifests/v16_3p_br_uncolored_opportunity_v1/tiles.parquet")
    index = pd.read_parquet(compact / "raw/tile_index.parquet")
    equal_array(index.tile_id, tiles.tile_id, "all raw tiles")
    raw_count = mask_bits = mask_bytes = repaired = 0
    raw_frames = []
    old_nodes = pd.read_parquet(old / "graph/nodes.parquet", columns=["cell_id"])
    node_ids = set(old_nodes.cell_id)
    for tile_no, tile in enumerate(tiles.itertuples(index=False)):
        source = old / "raw_tiles" / tile.tile_id
        original = pq.read_table(source / "nuclei.parquet")
        actual = pq.read_table(compact / "raw" / (tile.tile_id + ".parquet"))
        keep = [c for c in original.column_names if c not in ("contour_global_json", "contour_wkb")]
        assert actual.select(keep).equals(original.select(keep), check_metadata=False), tile.tile_id
        f = original.to_pandas()
        g = actual.to_pandas()
        equal_array(g.raw_index, np.arange(raw_count, raw_count + len(f)), "raw global ordinals")
        mask = np.load(compact / "raw" / (tile.tile_id + ".masks.npy"), allow_pickle=False)
        with np.load(source / "assets.npz", allow_pickle=False) as archive:
            original_mask = archive["masks"]
            instance_map = archive["instance_map"]
            tokens = archive["tokens"]
            rgb = archive["rgb"]
        receipt = load(compact / "raw" / (tile.tile_id + ".complete.json"))
        assert receipt["binding"]["original_receipt_sha256"] == sha(source / "complete.json")
        assert receipt["raw_token_digest"]["sha256"] == independent_token_digest(f, tokens)
        subset = [name for name in f.raw_id if name in node_ids]
        assert receipt["qualified_token_digest"]["sha256"] == independent_token_digest(f, tokens, subset)
        assert receipt["tile_RGB_digest"]["sha256"] == independent_numeric_digest(rgb)
        assert receipt["packed_mask_digest"]["sha256"] == independent_numeric_digest(mask)
        equal_array(mask, original_mask, "all original packed mask bytes: " + tile.tile_id)
        t = load(source / "tile.json")
        origin = np.array([t["read_x0_level0"] * t["mpp_x"], t["read_y0_level0"] * t["mpp_y"]], np.float64)
        scale = np.array([t["mpp_x"] * t["actual_read_width"] / t["resize_width"],
                          t["mpp_y"] * t["actual_read_height"] / t["resize_height"]], np.float64)
        offset = np.array([t["content_offset_x"], t["content_offset_y"]], np.float64)
        if len(f):
            xy = origin + (np.asarray(f.centroid_local.tolist(), np.float64) - offset + .5) * scale
            equal_array(xy, f[["x_um", "y_um"]], "all raw centroid float64")
            _, ds = oracle.query(xy)
            equal_array(ds == 0, f.in_D, "all raw D qualification")
        for r, c in zip(f.itertuples(index=False), g.itertuples(index=False)):
            assert r.raw_id == f"{BR}:{tile.tile_id}:n{r.local_instance_id:06d}"
            global_contour = origin + (np.asarray(json.loads(r.contour_local_json), np.float64) - offset + .5) * scale
            equal_array(global_contour, json.loads(r.contour_global_json), "all raw global contour bits")
            poly = Polygon(global_contour)
            if r.contour_repaired:
                assert bytes(c.repaired_contour_wkb) == bytes(r.contour_wkb)
                poly = poly.buffer(0)
                repaired += 1
            else:
                assert c.repaired_contour_wkb is None
            assert poly.wkb == bytes(r.contour_wkb), (r.raw_id, "repaired geometry")
            assert poly.area == r.contour_area_um2
            y0, x0, y1, x1 = map(int, r.bbox_local)
            box = origin + (np.array([[x0, y0], [x1, y1]], np.float64) - offset) * scale
            equal_array(box.ravel(), r.bbox_global_um, "all raw bbox float64")
            assert (y1 - y0, x1 - x0) == (r.mask_height, r.mask_width)
            start, end = int(r.mask_offset), int(r.mask_offset + r.mask_bytes)
            assert 0 <= start <= end <= len(mask)
            unpacked = np.unpackbits(mask[start:end], bitorder="little")
            length = int(r.mask_height * r.mask_width)
            assert len(unpacked) >= length and not unpacked[length:].any()
            binary = unpacked[:length].reshape(r.mask_height, r.mask_width).astype(bool)
            equal_array(binary, instance_map[y0:y1, x0:x1] == r.local_instance_id, "all raw exact mask including holes")
            assert int(binary.sum()) == r.raw_mask_pixels
            mask_bits += length
        raw_count += len(f)
        mask_bytes += len(mask)
        if len(f):
            raw_frames.append(f[["raw_id", "tile_id", "x_um", "y_um", "raw_type", "type_prob", "in_D",
                                  "contour_area_um2", "contour_wkb"]])
        if (tile_no + 1) % 100 == 0:
            emit("raw_progress", dict(tiles=tile_no + 1, raw_nuclei=raw_count))
    assert raw_count == 385056 and len(tiles) == 1075
    all_raw = pd.concat(raw_frames, ignore_index=True)
    assert all_raw.raw_id.is_unique and all_raw.raw_id.tolist() == sorted(all_raw.raw_id)
    emit("raw", result(tiles=len(tiles), all_raw_nuclei=raw_count, binary_mask_bits_checked=mask_bits,
                       packed_mask_payload_bytes=mask_bytes, all_masks_equal=True,
                       repaired_contours_checked=repaired, all_ID_geometry_D_qualification_equal=True,
                       all_raw_and_qualified_original_token_digests_independently_reconstructed=True,
                       all_original_tile_RGB_and_mask_digests_equal=True,
                       original_raw_assets_copied=False))
    return all_raw


def verify_compact_dedup(root, compact, all_raw, emit=lambda *args: None):
    """Independent spatial bins and component sets, never production KD/STR trees."""
    from ..v16_3p.verification import independent_dedup_candidates, replay_dedup
    root, compact = Path(root), Path(compact)
    source = root / "results/v16_3p_br_uncolored_opportunity_v1"
    d = all_raw.loc[all_raw.in_D].reset_index(drop=True)
    rows, polys = independent_dedup_candidates(d)
    expected = pd.DataFrame(rows, columns=["a", "b", "distance_um", "contour_iou", "centroid_match", "iou_match"])
    original = pd.read_parquet(source / "dedup/candidate_edges.parquet")
    actual = pd.read_parquet(compact / "dedup/candidate_edges.parquet")
    assert len(expected) == len(original) == len(actual) == 90841
    for column in expected:
        equal_array(original[column], expected[column], "independent dedup " + column)
    for column in actual:
        equal_array(actual[column], original[column], "compact dedup " + column)
    mapping, rejected, joined = replay_dedup(d, rows, polys)
    ids = all_raw.raw_id.tolist()
    ordinal = {name: i for i, name in enumerate(ids)}
    expected_map = np.array([ordinal[mapping[name]] if name in mapping else -1 for name in ids], np.int64)
    actual_map = np.load(compact / "dedup/raw_to_representative.npy", allow_pickle=False)
    equal_array(actual_map, expected_map, "complete raw representative/exclusion mapping")
    old_map = pd.read_parquet(source / "dedup/raw_to_representative.parquet")
    equal_array(old_map.raw_id, ids, "old canonical raw order")
    equal_array(old_map.in_D, expected_map >= 0, "outside D excluded")
    assert old_map.loc[expected_map < 0, "representative_raw_id"].isna().all()
    equal_array(old_map.loc[expected_map >= 0, "representative_raw_id"],
                np.asarray(ids)[expected_map[expected_map >= 0]], "old independent representatives")
    reps = (expected_map == np.arange(len(ids))) & (expected_map >= 0)
    nodes = np.flatnonzero(reps & all_raw.raw_type.isin([1, 2, 3, 5]).to_numpy())
    actual_nodes = np.load(compact / "dedup/node_raw_index.npy", allow_pickle=False)
    equal_array(actual_nodes, nodes, "every node raw reference and original order")
    old_nodes = pd.read_parquet(source / "graph/nodes.parquet", columns=["cell_id", "x_um", "y_um", "raw_type"])
    equal_array(old_nodes.cell_id, all_raw.raw_id.iloc[nodes], "node stable cell ID")
    equal_array(old_nodes[["x_um", "y_um"]], all_raw[["x_um", "y_um"]].iloc[nodes], "node coordinates")
    assert len(nodes) == 282356 and int(reps.sum()) == 283824
    emit("dedup", result(all_raw=len(ids), D_raw=len(d), candidates=len(rows), representatives=int(reps.sum()),
                         eligible_nodes=len(nodes), same_tile_component_rejections=len(rejected),
                         component_merges=len(joined), independent_spatial_bins=True,
                         complete_integer_mapping_and_old_cell_IDs_equal=True))
    return old_nodes


def verify_compact_graph(root, compact, nodes, oracle, emit=lambda *args: None):
    # These are existing independent verification kernels, not producer code.
    from ..v16_3p.verification import _all_paths_kernel, segment_slow_oracle, independent_local_delaunay
    root, compact = Path(root), Path(compact)
    src = root / "results/v16_3p_br_uncolored_opportunity_v1/graph"
    dst = compact / "graph"
    points = nodes[["x_um", "y_um"]].to_numpy(np.float64)
    n = len(points)
    loaded = {}
    for name in ("edges.npy", "csr_indptr.npy", "csr_indices.npy",
                 "triangulation_simplices.npy", "triangulation_neighbors.npy", "triangulation_omitted.npy",
                 "triangulation_coplanar.npy"):
        a = np.load(dst / name, mmap_mode="r", allow_pickle=False)
        b = np.load(src / name, mmap_mode="r", allow_pickle=False)
        equal_array(a, b, "full graph " + name)
        loaded[name] = a
    edges = loaded["edges.npy"]
    candidates = np.load(src / "delaunay_candidates.npy", mmap_mode="r", allow_pickle=False)
    ip, ix = loaded["csr_indptr.npy"], loaded["csr_indices.npy"]
    assert len(edges) == 736066 and len(candidates) == 847019
    assert np.all(edges[:, 0] < edges[:, 1]) and edges.min() >= 0 and edges.max() < n
    direct = np.concatenate([edges, edges[:, ::-1]])
    direct = direct[np.lexsort((direct[:, 1], direct[:, 0]))]
    equal_array(ix, direct[:, 1], "complete CSR destinations")
    equal_array(np.diff(ip), np.bincount(direct[:, 0], minlength=n), "complete CSR degrees")
    assert ip[0] == 0 and ip[-1] == len(ix) and ip.dtype.itemsize == 8
    simplices = loaded["triangulation_simplices.npy"]
    simplex_edges = np.unique(np.sort(np.concatenate([simplices[:, [0, 1]], simplices[:, [0, 2]],
                                                       simplices[:, [1, 2]]]), axis=1), axis=0)
    equal_array(simplex_edges, candidates, "all Delaunay candidates")
    equal_array(np.unique(simplices), np.arange(n), "all Delaunay nodes present")
    circle = independent_local_delaunay(points, simplices, loaded["triangulation_neighbors.npy"])
    kernel = _all_paths_kernel()
    count = unknown = intervals = backgrounds = rational = 0
    accepted = []
    reader = pq.ParquetFile(dst / "candidate_edges.parquet")
    source = pq.ParquetFile(src / "candidate_edges.parquet")
    for batch, old in zip(reader.iter_batches(batch_size=8192, use_threads=False),
                          source.iter_batches(batch_size=8192, use_threads=False), strict=True):
        assert batch.equals(old, check_metadata=False)
        f = batch.to_pandas()
        pairs = f[["a", "b"]].to_numpy(np.int64)
        equal_array(f.candidate_id, np.arange(count, count + len(f)), "candidate ordinal")
        equal_array(pairs, candidates[count:count + len(f)], "candidate pair")
        delta = points[pairs[:, 0]] - points[pairs[:, 1]]
        distance = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
        equal_array(f.distance_sq_um2, distance, "all edge distances")
        calculated = kernel(points, pairs, oracle.bits, oracle.w, oracle.h, oracle.ox, oracle.oy)
        for k in np.flatnonzero(calculated[:, 3]):
            a, b = pairs[k]
            okay, cells = segment_slow_oracle(points[a], points[b], lambda x, y: bool(oracle.grid_D(x, y)))
            calculated[k, :3] = [okay, len(cells), sum(not item[4] for item in cells)]
            rational += 1
        equal_array(f.path_pass, calculated[:, 0].astype(bool), "all independent D paths")
        equal_array(f.interval_count, calculated[:, 1], "all positive path intervals")
        equal_array(f.bg_interval_count, calculated[:, 2], "all path backgrounds")
        equal_array(f.length_pass, distance <= 2500, "50um length limit")
        equal_array(f.accepted, (distance <= 2500) & calculated[:, 0].astype(bool), "all graph acceptance")
        assert not f.unknown_interval_count.any()
        accepted.append(pairs[f.accepted.to_numpy()])
        count += len(f)
        intervals += int(f.interval_count.sum())
        backgrounds += int(f.bg_interval_count.sum())
        if count % 65536 == 0:
            emit("graph_progress", dict(candidates=count))
    equal_array(np.concatenate(accepted), edges, "all accepted edges exactly")
    witnesses = 0
    source = pq.ParquetFile(src / "background_intervals.parquet")
    reader = pq.ParquetFile(dst / "background_intervals.parquet")
    for batch, old in zip(reader.iter_batches(batch_size=65536, use_threads=False),
                          source.iter_batches(batch_size=65536, use_threads=False), strict=True):
        assert batch.equals(old, check_metadata=False)
        f = batch.to_pandas()
        assert not oracle.grid_D(f.x_px.to_numpy(), f.y_px.to_numpy()).any()
        assert f.reason.isin(["invalid_support", "endpoint_invalid_support"]).all()
        witnesses += len(f)
    emit("graph", result(nodes=n, candidate_edges=count, accepted_edges=len(edges),
                         all_D_path_intervals=intervals, background_intervals=backgrounds,
                         rejection_witness_rows=witnesses, independent_local_Delaunay=circle,
                         exact_fraction_fallbacks=rational, full_graph_CSR_and_decisions_equal=True,
                         independent_oracle="direct PackedD plus serial DDA and rational clipping"))
    return edges, ip, ix


def _induced_sets(ip, ix, start, end):
    """Independent bounded sets enumerate neighborhood pairs without producer use."""
    found = {name: set() for name in TOPOS}
    for center in range(start, end):
        near = [int(v) for v in ix[ip[center]:ip[center + 1]]]
        links = {v: set(map(int, ix[ip[v]:ip[v + 1]])) for v in near}
        for other in near:
            if center < other:
                found["dyad"].add((center, other, -1, center))
        for a, b in combinations(near, 2):
            members = tuple(sorted((a, center, b)))
            if b in links[a]:
                if center == members[0]:
                    found["triangle"].add((*members, center))
            else:
                found["open_path"].add((*members, center))
    return found


def verify_dedup_decisions(raw, actual, rows):
    """Replay candidate priority and explicit component conflict decisions."""
    n = len(raw)
    ids, tiles = raw.raw_id.to_numpy(), raw.tile_id.to_numpy()
    membership = {i: {i} for i in range(n)}
    owner = np.arange(n)
    expected_decisions = ["not_matching"] * len(rows)
    expected_order = np.full(len(rows), -1, np.int64)
    matching = [i for i, row in enumerate(rows) if row[4] or row[5]]
    matching.sort(key=lambda i: (not (rows[i][4] and rows[i][5]), not rows[i][5],
                                 -rows[i][3], rows[i][2], ids[rows[i][0]], ids[rows[i][1]]))
    for rank, i in enumerate(matching):
        a, b = int(owner[rows[i][0]]), int(owner[rows[i][1]])
        expected_order[i] = rank
        if a == b:
            expected_decisions[i] = "already_connected"
        elif {tiles[j] for j in membership[a]} & {tiles[j] for j in membership[b]}:
            expected_decisions[i] = "reject_edge_same_tile_component_conflict"
        else:
            members = membership.pop(a) | membership.pop(b)
            root = min(members)
            membership[root] = members
            owner[list(members)] = root
            expected_decisions[i] = "merged"
    equal_array(actual.matching_order, expected_order, "all matching priorities")
    equal_array(actual.decision, expected_decisions, "all candidate component decisions")
    equal_array(actual.matching, [r[4] or r[5] for r in rows], "all candidate match flags")
    return membership


def verify_compact_instances(root, compact, nodes, edges, ip, ix, oracle, emit=lambda *args: None):
    root, compact = Path(root), Path(compact)
    src = root / "results/v16_3s_br_patch_state_baseline_v1"
    complete = load(src / "assignments/complete.json")
    meta = load(compact / "metadata.json")
    graph_version = load(root / "results/v16_3p_br_uncolored_opportunity_v1/graph/complete.json")["graph_version"]
    assert meta["graph_version"] == graph_version
    ids = nodes.cell_id.astype(str).to_numpy()
    points = nodes[["x_um", "y_um"]].to_numpy(np.float64)
    node_patch, node_status = oracle.query(points)
    assert not node_status.any()
    node_states = oracle.states[node_patch]
    counts = np.zeros((len(oracle.frame), 3), np.int64)
    totals = {name: Counter() for name in TOPOS}
    examples = {}
    checked = 0
    for shard_no, original in enumerate(complete["shards"]):
        name = original["name"]
        start, end = map(int, name[1:].split("_"))
        expected_sets = _induced_sets(ip, ix, start, end)
        source = pd.read_parquet(src / "assignments/shards" / (name + ".parquet"))
        for topo_index, topology in enumerate(TOPOS):
            f = source.loc[source.cell_topology.eq(topology)].reset_index(drop=True)
            if topology == "dyad":
                begin = np.searchsorted(edges[:, 0], start)
                stop = np.searchsorted(edges[:, 0], end)
                pairs = edges[begin:stop]
                members = np.column_stack((pairs, np.full(len(pairs), -1, np.int64)))
                centers = pairs[:, 0]
            else:
                saved = pd.read_parquet(compact / "instances" / topology / (name + ".parquet"))
                members = saved[["a", "b", "c"]].to_numpy(np.int64)
                if topology == "open_path":
                    role = saved.center_role.to_numpy(np.int64)
                    assert np.isin(role, [0, 1, 2]).all()
                    centers = members[np.arange(len(members)), role]
                else:
                    centers = members[:, 0]
            equal_array(members, f[["a", "b", "c"]], "all compact " + topology + " members")
            equal_array(centers, f.enumeration_center, "all compact topology center roles")
            found = set(map(tuple, np.column_stack((members, centers)).tolist()))
            assert len(found) == len(members), (name, topology, "duplicate unordered set")
            assert found == expected_sets[topology], (name, topology, "all induced member sets")
            assert np.all(members[:, 0] < members[:, 1])
            if topology != "dyad":
                assert np.all(members[:, 1] < members[:, 2])
            assert members[:, :2].min(initial=0) >= 0 and members.max(initial=0) < len(nodes)
            means = points[members[:, 0]] + points[members[:, 1]]
            if topology != "dyad":
                means += points[members[:, 2]]
            means /= 2 if topology == "dyad" else 3
            equal_array(means, f[["center_x_um", "center_y_um"]], "all original mean float64 bits")
            equal_array(means, f[["anchor_x_um", "anchor_y_um"]], "all original anchor float64 bits")
            host, status = oracle.query(means)
            equal_array(f.host_status, np.asarray(STATUS)[status], "all independent hosts")
            assigned = status == 0
            assert f.loc[~assigned, "tissue_patch_id"].isna().all()
            assert f.loc[~assigned, "raw_tissue_state"].isna().all()
            equal_array(f.loc[assigned, "tissue_patch_id"], oracle.patch_ids[host[assigned]], "all host patch IDs")
            equal_array(f.loc[assigned, "raw_tissue_state"], oracle.states[host[assigned]], "all host raw S")
            np.add.at(counts[:, topo_index], host[assigned], 1)
            for i, row in enumerate(f.itertuples(index=False)):
                indices = list(map(int, members[i, :2 if topology == "dyad" else 3]))
                cell_ids = ids[indices].tolist()
                assert list(row.cell_ids) == cell_ids
                identifier = "opp_" + stable([graph_version, topology, cell_ids])
                assert row.opportunity_id == identifier
                mp = oracle.patch_ids[node_patch[indices]].tolist()
                ms = node_states[indices].tolist()
                assert list(row.member_patch_ids) == mp and list(row.member_raw_states) == ms
                assert list(row.member_host_statuses) == ["assigned"] * len(indices)
                cross = len(set(mp)) > 1
                cross_state = len(set(ms)) > 1
                third = status[i] == 0 and oracle.patch_ids[host[i]] not in mp
                assert (row.cross_patch, row.cross_state, row.anchor_third_patch) == (cross, cross_state, third)
                slots = ["topology_" + topology, "host_" + STATUS[status[i]]]
                if topology == "open_path":
                    slots.append("path_center_role_" + str(indices.index(int(centers[i]))))
                if cross:
                    slots.append("cross_patch")
                if cross_state:
                    slots.append("cross_S")
                if third:
                    slots.append("anchor_third_patch")
                for slot in slots:
                    if slot not in examples:
                        examples[slot] = dict(shard=name, topology=topology, row=i,
                            opportunity_id=identifier, members=indices, enumeration_center=int(centers[i]),
                            expected=oracle.describe(points[indices]))
                totals[topology].update(total=1, cross_patch=int(cross), cross_state=int(cross_state),
                                        anchor_third_patch=int(third))
                totals[topology][STATUS[status[i]]] += 1
            checked += len(f)
        emit("instances_progress", dict(shards=shard_no + 1, instances=checked))
    assert checked == 3265662
    assert [totals[t]["total"] for t in TOPOS] == [736066, 2103057, 426539]
    assert [totals[t]["assigned"] for t in TOPOS] == [736066, 2090482, 424989]
    assert sum(totals[t]["invalid_support"] for t in TOPOS) == 14125
    assert sum(totals[t]["input_unknown"] for t in TOPOS) == 0
    degree = np.diff(ip)
    assert totals["dyad"]["total"] == len(edges)
    assert totals["open_path"]["total"] + 3 * totals["triangle"]["total"] == sum(int(v) * (int(v) - 1) // 2 for v in degree)
    assert all(totals[t]["total"] == sum(totals[t][s] for s in STATUS) for t in TOPOS)
    patch_q = pd.read_parquet(src / "patch_Q.parquet")
    state_q = pd.read_parquet(src / "state_Q.parquet")
    assert len(patch_q) == len(oracle.frame) * 3 and len(state_q) == 60
    state_counts = np.zeros((20, 3), np.int64)
    for i, state in enumerate(oracle.states):
        state_counts[state] += counts[i]
    for topo_index, topology in enumerate(TOPOS):
        p = patch_q.loc[patch_q.cell_topology.eq(topology)].set_index("patch_id").loc[oracle.patch_ids]
        s = state_q.loc[state_q.cell_topology.eq(topology)].sort_values("raw_tissue_state")
        equal_array(p.Q, counts[:, topo_index], "all patch Q " + topology)
        equal_array(s.Q, state_counts[:, topo_index], "all S Q " + topology)
        assert int(counts[:, topo_index].sum()) == int(state_counts[:, topo_index].sum()) == totals[topology]["assigned"]
    assert patch_q.O.isna().all() and patch_q.F.isna().all() and state_q.O.isna().all() and state_q.F.isna().all()
    emit("instances", result(instances=checked, all_members_roles_IDs_hosts_equal=True,
                              independently_enumerated_all_induced_sets=True, topology_counts=dict(totals),
                              patch_Q_rows=len(patch_q), S_Q_rows=len(state_q), all_integer_conservation=True,
                              invalid_support=14125, input_unknown=0, examples=examples))
    return examples


def verify_production_host(context):
    from .context import PatchStateOracle
    independent = IndependentPatchD(context.task)
    actual = PatchStateOracle(context)
    f = independent.frame
    x = independent.ox / 2 + 112 * f.global_grid_column.to_numpy(np.float64)
    y = independent.oy / 2 + 112 * f.global_grid_row.to_numpy(np.float64)
    probes = []
    for dx, dy in ((0, 56), (112, 56), (56, 0), (56, 112), (0, 0), (112, 112)):
        p = np.column_stack((x + dx, y + dy))
        probes.extend([p, np.nextafter(p, -np.inf), np.nextafter(p, np.inf)])
    probes.extend([np.array([[independent.ox / 2 - .25, independent.oy / 2],
                            [(independent.ox + independent.w) / 2, independent.oy / 2],
                            [independent.ox / 2, (independent.oy + independent.h) / 2]])])
    probes = np.concatenate(probes)
    expected_patch, expected_status = independent.query(probes)
    output_patch, output_status = actual.query_points(probes[:, 0], probes[:, 1])
    equal_array(output_patch, expected_patch, "production exact/nextafter boundary patch")
    equal_array(output_status, expected_status, "production exact/nextafter boundary status")
    equal_array(actual.patch_ids, independent.patch_ids, "production patch order")
    equal_array(actual.states, independent.states, "production state order")
    return result(boundary_points=len(probes), exact_and_adjacent_float64_halfopen_boundaries=True,
                  raster_outside_boundaries=True, oracle="independent direct PackedD and original acquisition/G",
                  production_oracle_uses_no_O_or_region_geometry=True)


def verify_reader_queries(context, compact, examples):
    from .compact import CompactReader
    from .context import PatchStateOracle
    reader = CompactReader(compact)
    producer_host = PatchStateOracle(context)
    expected_host = IndependentPatchD(context.task)
    ids, points = reader.load_node_arrays()
    results = {}
    by_shard = defaultdict(list)
    for label, example in examples.items():
        by_shard[example["shard"]].append((label, example))
    for name, items in by_shard.items():
        parts = {topology: table for _, topology, table in reader.iter_instance_parts(name)}
        for label, example in items:
            table = parts[example["topology"]].slice(example["row"], 1)
            begin = time.monotonic()
            actual = reader.reconstruct_instances(table, example["topology"], producer_host)[0]
            for field, value in example["expected"].items():
                assert actual[field] == value, (label, field)
            assert actual["opportunity_id"] == example["opportunity_id"]
            assert actual["enumeration_center"] == example["enumeration_center"]
            assert actual["cell_ids"] == ids[example["members"]].tolist()
            cells = [reader.cell(str(ids[i])) for i in example["members"]]
            for i, cell in zip(example["members"], cells):
                assert cell["cell_id"] == ids[i]
                equal_array([cell["x_um"], cell["y_um"]], points[i], "query cell geometry")
                assert cell["mask"].dtype == bool and cell["mask"].any()
            results[label] = {"opportunity_id": actual["opportunity_id"],
                              "cell_ids": actual["cell_ids"], "latency_seconds": time.monotonic() - begin,
                              "passed": True}
    expected_labels = {"path_center_role_0", "path_center_role_1", "path_center_role_2",
                       "cross_patch", "cross_S", "anchor_third_patch", "host_invalid_support"}
    assert expected_labels.issubset(results), ("missing real query cases", expected_labels - set(results))
    first = examples["path_center_role_1"]
    cell_id = str(ids[first["members"][0]])
    begin = time.monotonic()
    matches = list(reader.instances_for_cell(cell_id, producer_host))
    assert any(v["opportunity_id"] == first["opportunity_id"] for v in matches)
    for match in matches:
        assert cell_id in match["cell_ids"]
        expected = expected_host.describe(points[np.searchsorted(ids, match["cell_ids"])])
        for field, value in expected.items():
            assert match[field] == value, ("by_cell", field)
    return result(real_query_cases=results, by_cell_ID=cell_id, by_cell_instances=len(matches),
                  by_cell_latency_seconds=time.monotonic() - begin,
                  no_path_center_cross_patch_cross_S_third_patch_or_D_outside_lost=True,
                  geometric_boundary_test=verify_production_host(context),
                  visual_pathology_semantics_review_performed=False)


def verify_replay_evidence(context, gpu_receipts=None):
    """Independently bind original numbers to frozen replay witnesses and reports.

    Model execution is performed by the replay worker. This audit reconstructs
    the numerical reference hashes independently and verifies every per-GPU
    forward report; it does not falsely claim a second independent GPU forward.
    """
    base = context.results_dir / "replay" / BR
    reference = load(base / "reference/complete.json")
    old = context.source_root / "results/v16_3p_br_uncolored_opportunity_v1"
    nodes = set(pd.read_parquet(old / "graph/nodes.parquet", columns=["cell_id"]).cell_id)
    expected_ordinals = [0, 1, 214, 429, 644, 859, 1074]
    assert reference["frozen_ordinals"] == expected_ordinals
    token_digests, rgb_digests, representative_digests, token_map_digests = {}, {}, {}, {}
    rows = 0
    for tile in reference["tiles"]:
        source = old / "raw_tiles" / tile["tile_id"]
        f = pd.read_parquet(source / "nuclei.parquet")
        with np.load(source / "assets.npz", allow_pickle=False) as archive:
            values = archive["tokens"]
            rgb = archive["rgb"]
            token_map = archive["token_map"]
        with np.load(base / "reference" / tile["tile_id"] / "witness.npz", allow_pickle=False) as witness:
            equal_array(witness["tokens"], values, "original replay token witness bits")
            equal_array(witness["rgb"], rgb, "original replay RGB witness bits")
        assert tile["old_receipt_sha256"] == sha(source / "complete.json")
        key = tile["tile_id"]
        token_digests[key] = independent_token_digest(f, values)
        representative_digests[key] = independent_token_digest(f, values, [i for i in f.raw_id if i in nodes])
        rgb_digests[key] = independent_numeric_digest(rgb)
        token_map_digests[key] = independent_numeric_digest(token_map)
        assert tile["raw_tokens"]["sha256"] == token_digests[key]
        assert tile["qualified_representatives"]["sha256"] == representative_digests[key]
        rows += len(f)
    paths = list(gpu_receipts) if gpu_receipts is not None else sorted(base.glob("GPU-*/attempt_*/receipt.json"))
    assert paths, "no actual GPU replay receipt"
    coverage = []
    for path in paths:
        report = load(path)
        assert report["status"] == "complete" and report["passed"] is True, str(path)
        assert report["reference_manifest_sha256"] == sha(base / "reference/complete.json")
        assert report["required_ordinals"] == expected_ordinals
        assert len(report["tiles"]) == 7
        for item in report["tiles"]:
            key = item["tile_id"]
            assert item["status"] == "complete" and item["passed"] is True
            assert item["raw_token_digest"]["sha256"] == token_digests[key]
            assert item["representative_token_digest"]["sha256"] == representative_digests[key]
            assert item["RGB_digest"]["sha256"] == rgb_digests[key]
            assert item["token_map_digest"]["sha256"] == token_map_digests[key]
            for field in ("RGB_comparison", "token_comparison", "token_map_comparison"):
                assert item[field]["equal"] is True and item[field]["mismatching_bytes"] == 0
            assert not item["RGB_crop_comparison"]["failures"]
            assert item["forward"]["batch"] == 1 and item["forward"]["eval"] is True
            assert item["forward"]["postprocessing_called"] is False
            assert item["replay_GPU_UUID"] != "GPU-9b9d70f0-cf68-eb21-1b20-f97d13b84476"
        coverage.append({"path": str(path), "sha256": sha(path),
                         "GPU_UUID": report["tiles"][0]["replay_GPU_UUID"], "tiles": 7,
                         "runtime_id": report.get("runtime_id"), "all_bit_comparisons_zero_difference": True})
    return result(reference_tiles=7, raw_cells_per_device=rows, GPU_reports=coverage,
                  original_numeric_references_and_witnesses_independently_verified=True,
                  verification_scope="independent original numeric binding and actual forward reports; no second independent GPU forward",
                  same_token_map_pooling_error_bound_used=False,
                  cross_hardware_future_reproducibility_guaranteed=False)


def verify_detection_tile(context, tile, frame, arrays, oracle=None):
    """Independent full raw verification while this tile's tensors still exist.

    ``frame`` may be a DataFrame, Arrow table or list of raw records. Return a
    receipt for the caller's budgeted atomic commit. The error envelope applies
    only to pooling this SAME token_map; model replay remains exact-bit gated.
    """
    from ..v16_3p.verification import token_mean_error_envelope
    from shapely.geometry import Polygon
    t = dict(tile)
    if isinstance(frame, pa.Table):
        f = frame.to_pandas()
    elif isinstance(frame, pd.DataFrame):
        f = frame
    else:
        f = pd.DataFrame(frame)
    o = oracle or IndependentPatchD(context.task)
    inst, rgb = arrays["instance_map"], arrays["rgb"]
    tokens, token_map = arrays["tokens"], arrays["token_map"]
    masks, crops = arrays["masks"], arrays["crops"]
    assert inst.dtype == np.int32 and inst.shape == (1024, 1024) and inst.min() >= 0
    assert rgb.dtype == np.uint8 and rgb.shape == (1024, 1024, 3)
    ox, oy = int(t["content_offset_x"]), int(t["content_offset_y"])
    padding = np.ones((1024, 1024), bool)
    padding[oy:oy + t["resize_height"], ox:ox + t["resize_width"]] = False
    if "padding_mask" in arrays:
        equal_array(arrays["padding_mask"], padding, "exact white padding positions")
    assert (rgb[padding] == 255).all()
    assert tokens.dtype == np.float32 and np.isfinite(tokens).all() and len(tokens) == len(f)
    assert token_map.shape == (1280, 64, 64) and token_map.dtype in (np.float32, np.float16)
    assert masks.dtype == crops.dtype == np.uint8
    local_ids = set(map(int, f.local_instance_id)) if len(f) else set()
    assert len(local_ids) == len(f)
    map_ids = set(map(int, np.unique(inst))) - {0}
    assert local_ids <= map_ids
    omitted = sorted(map_ids - local_ids)
    if omitted:
        import cv2
        cv2.setNumThreads(1)
        for local_id in omitted:
            contours = cv2.findContours((inst == local_id).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]
            first = np.squeeze(contours[0])
            assert first.ndim != 2 or first.shape[0] < 3, (local_id, "unexplained postprocessor omission")
    sizes = np.bincount(inst.ravel())
    origin = np.array([t["mpp_x"] * t["read_x0_level0"], t["mpp_y"] * t["read_y0_level0"]], np.float64)
    scale = np.array([t["mpp_x"] * t["actual_read_width"] / t["resize_width"],
                      t["mpp_y"] * t["actual_read_height"] / t["resize_height"]], np.float64)
    equal_array(scale, [t["scale_x_um"], t["scale_y_um"]], "independent two-axis realized affine")
    offset = np.array([ox, oy], np.float64)
    mo = co = dcount = 0
    maximum_difference = 0.
    for i, row in enumerate(f.itertuples(index=False)):
        assert row.raw_id == f'{context.wsi_id}:{t["tile_id"]}:n{row.local_instance_id:06d}'
        assert row.tile_id == t["tile_id"] and row.tile_ordinal == t["tile_ordinal"]
        y0, x0, y1, x1 = map(int, row.bbox_local)
        assert 0 <= y0 < y1 <= 1024 and 0 <= x0 < x1 <= 1024
        exact = inst[y0:y1, x0:x1] == row.local_instance_id
        assert exact.any() and int(exact.sum()) == row.raw_mask_pixels == sizes[row.local_instance_id]
        yy, xx = np.nonzero(exact)
        assert np.allclose([xx.mean() + x0, yy.mean() + y0], row.centroid_local, rtol=0, atol=1e-12)
        assert (xx.min(), xx.max() + 1, yy.min(), yy.max() + 1) == (0, x1 - x0, 0, y1 - y0)
        assert row.mask_offset == mo and row.crop_offset == co and row.token_row == i
        assert row.mask_height == y1 - y0 and row.mask_width == x1 - x0
        assert row.mask_bytes == (exact.size + 7) // 8 and row.crop_bytes == exact.size * 3
        packed = np.packbits(exact.ravel(), bitorder="little")
        equal_array(masks[mo:mo + row.mask_bytes], packed, "complete mask including holes and tail bits")
        crop = crops[co:co + row.crop_bytes].reshape(y1 - y0, x1 - x0, 3)
        equal_array(crop, rgb[y0:y1, x0:x1], "all original RGB crops")
        roi = [y0 // 16, x0 // 16, (y1 + 15) // 16, (x1 + 15) // 16]
        assert list(row.token_grid_bbox) == roi
        r0, c0, r1, c1 = roi
        reference, bound = token_mean_error_envelope(token_map[:, r0:r1, c0:c1])
        difference = np.abs(reference - tokens[i])
        assert np.all(difference <= bound), (row.raw_id, "same token_map pooling numerical failure")
        maximum_difference = max(maximum_difference, float(difference.max()))
        xy = origin + (np.asarray(row.centroid_local, np.float64) - offset + .5) * scale
        equal_array([row.x_um, row.y_um], xy, "raw centroid affine bits")
        local = np.asarray(json.loads(row.contour_local_json), np.float64)
        contour = origin + (local - offset + .5) * scale
        if hasattr(row, "contour_global_json"):
            equal_array(json.loads(row.contour_global_json), contour, "raw contour affine bits")
        box = origin + (np.array([[x0, y0], [x1, y1]], np.float64) - offset) * scale
        equal_array(row.bbox_global_um, box.ravel(), "bbox edge affine bits")
        polygon = Polygon(contour)
        repair = not polygon.is_valid
        if repair:
            polygon = polygon.buffer(0)
        assert not polygon.is_empty and polygon.area > 0
        assert polygon.area == row.contour_area_um2 and repair == row.contour_repaired
        assert polygon.wkb == bytes(row.contour_wkb)
        _, status = o.query(np.array([[row.x_um, row.y_um]], np.float64))
        assert status[0] != 2 and row.in_D == (status[0] == 0)
        dcount += int(row.in_D)
        assert row.raw_type in range(6) and 0 <= row.type_prob <= 1
        assert row.type_prob_semantics == "instance_type_pixel_vote_count_divided_by_mask_count_plus_1e-6"
        mo += row.mask_bytes
        co += row.crop_bytes
    assert mo == len(masks) and co == len(crops)
    return result(tile_id=t["tile_id"], tile_ordinal=int(t["tile_ordinal"]), raw_count=len(f), D_raw=dcount,
                  postprocessor_map_only_IDs=omitted,
                  all_masks_RGB_crops_IDs_affines_ROIs_and_raw_qualification_verified=True,
                  token_numpy_mean_max_abs_difference=maximum_difference,
                  pooling_comparison="same_map_gamma_n_plus_1_float32_mean_abs_with_reference_underflow_native_rounding",
                  model_forward_replay_bit_comparison_performed_by_this_check=False,
                  independent_D_reader="original PackedD and acquisition/G source tables",
                  native_mpp_x=t["mpp_x"], native_mpp_y=t["mpp_y"],
                  actual_scale_x_um=t["scale_x_um"], actual_scale_y_um=t["scale_y_um"])


def verify_tile_coverage(context, directory=None):
    """Re-enumerate every target tile and prove complete D-square read coverage."""
    directory = Path(directory or context.manifest_dir)
    header = load(directory / "wsi_header.json")
    tiles = pd.read_parquet(directory / "tiles.parquet")
    grid = pd.read_parquet(directory / "tile_grid_all.parquet")
    o = IndependentPatchD(context.task)
    mx, my = float(header["mpp_x"]), float(header["mpp_y"])
    width, height = map(int, header["dimensions_level0"])
    nw, nh = math.ceil(width * mx / .25), math.ceil(height * my / .25)
    assert len(grid) == math.ceil(nw / 960) * math.ceil(nh / 960)
    assert tiles.tile_id.is_unique and grid.tile_id.is_unique
    selected = []
    for t in grid.itertuples(index=False):
        x, y = int(t.column_index) * 960, int(t.row_index) * 960
        vw, vh = min(1024, nw - x), min(1024, nh - y)
        rx, ry = round(x * .25 / mx), round(y * .25 / my)
        rw = min(max(1, round(vw * .25 / mx)), width - rx)
        rh = min(max(1, round(vh * .25 / my)), height - ry)
        assert (t.read_x0_level0, t.read_y0_level0, t.actual_read_width, t.actual_read_height) == (rx, ry, rw, rh)
        assert (t.resize_width, t.resize_height) == (vw, vh)
        assert (t.scale_x_um, t.scale_y_um) == (mx * rw / vw, my * rh / vh)
        assert (t.actual_x0_um, t.actual_y0_um, t.actual_x1_um, t.actual_y1_um) == (rx * mx, ry * my, (rx + rw) * mx, (ry + rh) * my)
        assert (t.pad_left, t.pad_top, t.pad_right, t.pad_bottom) == (0, 0, 1024 - vw, 1024 - vh)
        xa, xb = max(0, math.floor(rx * mx * 2) - o.ox), min(o.w, math.ceil((rx + rw) * mx * 2) - o.ox)
        ya, yb = max(0, math.floor(ry * my * 2) - o.oy), min(o.h, math.ceil((ry + rh) * my * 2) - o.oy)
        count = 0
        if xa < xb and ya < yb:
            bits = np.unpackbits(o.bits[ya:yb, xa // 8:(xb + 7) // 8], axis=1, bitorder="little")
            count = int(bits[:, xa % 8:xa % 8 + xb - xa].sum())
        assert count == t.actual_intersection_D_pixels and bool(count) == t.selected
        if count:
            selected.append(t.tile_id)
    assert selected == tiles.tile_id.tolist()
    rectangles = tiles[["actual_x0_um", "actual_y0_um", "actual_x1_um", "actual_y1_um"]].to_numpy(float) * 2
    bounds = np.unique(np.r_[o.oy, o.oy + o.h, rectangles[:, 1], rectangles[:, 3]])
    slabs = 0
    for ya, yb in zip(bounds, bounds[1:]):
        if yb <= o.oy or ya >= o.oy + o.h or ya == yb:
            continue
        middle = (ya + yb) / 2
        active = rectangles[(rectangles[:, 1] <= middle) & (rectangles[:, 3] > middle)]
        merged = []
        for xa, xb in sorted((r[0], r[2]) for r in active):
            if merged and xa <= merged[-1][1]:
                merged[-1][1] = max(xb, merged[-1][1])
            else:
                merged.append([xa, xb])
        covered = np.zeros(o.w, bool)
        for xa, xb in merged:
            covered[max(0, math.ceil(xa) - o.ox):min(o.w, math.floor(xb) - o.ox)] = True
        y0, y1 = max(0, math.floor(ya) - o.oy), min(o.h, math.ceil(yb) - o.oy)
        for y in range(y0, y1, 128):
            bits = np.unpackbits(o.bits[y:min(y + 128, y1)], axis=1, bitorder="little")[:, :o.w]
            assert not ((bits != 0) & ~covered[None, :]).any(), ("uncovered full D square", ya, yb)
        slabs += 1
    return result(WSI=context.wsi_id, canonical_tiles=len(grid), positive_D_tiles=len(tiles),
                  full_positive_length_sweep_slabs=slabs, entire_D_pixel_squares_covered=True,
                  actual_integer_readbox_resize_padding_biaxial_affine_verified=True,
                  native_mpp_x=mx, native_mpp_y=my,
                  native20x=bool(.48 <= mx <= .51 and .48 <= my <= .51),
                  upsampling_claimed_native40x=False, new_WSI_header_or_pixels_read=False)


def verify_wsi(context, emit=lambda *args: None):
    """Audit one newly detected WSI without any old BR numerical dependency."""
    from shapely.geometry import Polygon
    from ..v16_3p.verification import (independent_dedup_candidates, replay_dedup,
        independent_local_delaunay, _all_paths_kernel, segment_slow_oracle)
    out = context.result_dir / "compact"
    meta = load(out / "metadata.json")
    o = IndependentPatchD(context.task)
    emit("direct_D_inputs", o.verify_inputs())
    emit("coverage", verify_tile_coverage(context))
    cfg = load(context.manifest_dir / "inference_config.json")
    tiles = pd.read_parquet(context.manifest_dir / "tiles.parquet")
    index = pd.read_parquet(out / "raw/tile_index.parquet")
    equal_array(index.tile_id, tiles.tile_id, "every positive D tile present")
    frames = []
    position = bits_checked = 0
    for t in tiles.to_dict("records"):
        tid = t["tile_id"]
        receipt = load(out / "raw" / (tid + ".complete.json"))
        assert receipt["status"] == "complete" and receipt["tile"] == t
        assert receipt["independent_raw_verification"]["passed"] is True
        assert receipt["independent_raw_verification"]["all_masks_RGB_crops_IDs_affines_ROIs_and_raw_qualification_verified"] is True
        for file, digest in receipt["files"].items():
            assert sha(out / "raw" / file) == digest
        f = pd.read_parquet(out / "raw" / (tid + ".parquet"))
        equal_array(f.raw_index, np.arange(len(f)), "immutable tile-local raw index")
        mask = np.load(out / "raw" / (tid + ".masks.npy"), allow_pickle=False)
        assert independent_numeric_digest(mask) == receipt["packed_mask_digest"]["sha256"]
        token_path = Path(receipt["scratch_tokens"]["path"])
        assert token_path.resolve().is_relative_to(context.scratch_dir.resolve())
        assert token_path.is_file(), "raw token must remain until this independent audit completes"
        tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
        assert sha(token_path) == receipt["scratch_tokens"]["file_sha256"]
        assert independent_token_digest(f, tokens) == receipt["raw_token_digest"]["sha256"]
        origin = np.array([t["read_x0_level0"] * t["mpp_x"], t["read_y0_level0"] * t["mpp_y"]], np.float64)
        scale = np.array([t["mpp_x"] * t["actual_read_width"] / t["resize_width"],
                          t["mpp_y"] * t["actual_read_height"] / t["resize_height"]], np.float64)
        offset = np.array([t["content_offset_x"], t["content_offset_y"]], np.float64)
        wkbs = []
        for row in f.itertuples(index=False):
            assert row.raw_id == f'{context.wsi_id}:{tid}:n{row.local_instance_id:06d}'
            contour = origin + (np.asarray(json.loads(row.contour_local_json), np.float64) - offset + .5) * scale
            poly = Polygon(contour)
            if row.contour_repaired:
                poly = poly.buffer(0)
                assert poly.wkb == bytes(row.repaired_contour_wkb)
            else:
                assert row.repaired_contour_wkb is None
            assert poly.area == row.contour_area_um2
            wkbs.append(poly.wkb)
            binary = np.unpackbits(mask[row.mask_offset:row.mask_offset + row.mask_bytes], bitorder="little")
            count = row.mask_height * row.mask_width
            assert len(binary) >= count and not binary[count:].any()
            assert int(binary[:count].sum()) == row.raw_mask_pixels
            bits_checked += count
        if len(f):
            equal_array(origin + (np.asarray(f.centroid_local.tolist()) - offset + .5) * scale,
                        f[["x_um", "y_um"]], "persisted physical centroids")
            _, status = o.query(f[["x_um", "y_um"]].to_numpy(np.float64))
            equal_array(f.in_D, status == 0, "persisted D raw eligibility")
            f["contour_wkb"] = wkbs
            frames.append(f[["raw_id", "tile_id", "x_um", "y_um", "raw_type", "type_prob", "in_D",
                             "contour_area_um2", "contour_wkb"]])
        position += len(f)
    assert position == meta["raw_count"]
    all_raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[
        "raw_id", "tile_id", "x_um", "y_um", "raw_type", "type_prob", "in_D", "contour_area_um2", "contour_wkb"])
    assert all_raw.raw_id.tolist() == sorted(set(all_raw.raw_id))
    d = all_raw[all_raw.in_D.astype(bool)].reset_index(drop=True)
    rows, polys = independent_dedup_candidates(d)
    expected = pd.DataFrame(rows, columns=["a", "b", "distance_um", "contour_iou", "centroid_match", "iou_match"])
    actual = pd.read_parquet(out / "dedup/candidate_edges.parquet")
    assert len(actual) == len(expected)
    for column in expected:
        equal_array(actual[column], expected[column], "all independent dedup candidates " + column)
    verify_dedup_decisions(d, actual, rows)
    mapping, rejected, joined = replay_dedup(d, rows, polys)
    ids = all_raw.raw_id.astype(str).to_numpy()
    ordinal = {value: i for i, value in enumerate(ids)}
    expected_map = np.array([ordinal[mapping[value]] if value in mapping else -1 for value in ids], np.int64)
    equal_array(np.load(out / "dedup/raw_to_representative.npy"), expected_map, "all independent representatives")
    reps = (expected_map >= 0) & (expected_map == np.arange(len(ids)))
    nodes = np.flatnonzero(reps & all_raw.raw_type.isin([1, 2, 3, 5]).to_numpy())
    equal_array(np.load(out / "dedup/node_raw_index.npy"), nodes, "all independently qualified nodes")
    ids, points = ids[nodes], all_raw[["x_um", "y_um"]].to_numpy(np.float64)[nodes]
    assert len(np.unique(points, axis=0)) == len(points), "duplicate qualified physical coordinates"
    qualified = set(ids)
    qualified_manifest = load(out / "dedup/qualified_token_digests.json")
    qualified_by_tile = {row["tile_id"]: row["digest"] for row in qualified_manifest["tiles"]}
    assert qualified_manifest["rows"] == len(nodes)
    for t in index.itertuples(index=False):
        receipt = load(out / "raw" / (t.tile_id + ".complete.json"))
        f = pd.read_parquet(out / "raw" / (t.tile_id + ".parquet"))
        tokens = np.load(receipt["scratch_tokens"]["path"], mmap_mode="r", allow_pickle=False)
        digest = independent_token_digest(f, tokens, [value for value in f.raw_id if value in qualified])
        assert qualified_by_tile[t.tile_id]["sha256"] == digest
    first = load(context.result_dir / "first_tile_replay.json")
    assert first["status"] == "complete" and first["passed"] is True and first["tile_id"] == tiles.iloc[0].tile_id
    for field in ("RGB", "tokens"):
        assert first[field]["equal"] is True and first[field]["mismatching_bytes"] == 0
    if len(pd.read_parquet(out / "raw" / (tiles.iloc[0].tile_id + ".parquet"))) == 0:
        assert first["token_map"]["equal"] is True
    emit("raw_dedup", result(tiles=len(tiles), all_raw=len(all_raw), mask_bits_checked=bits_checked,
          D_raw=len(d), independent_dedup_candidates=len(rows), qualified_nodes=len(nodes),
          all_persisted_masks_digests_geometry_IDs_and_representative_tokens_verified=True,
          first_positive_D_tile_same_device_replayed=True))
    graph_dir = out / "graph"
    graph = load(graph_dir / "complete.json")
    edges = np.load(graph_dir / "edges.npy", mmap_mode="r", allow_pickle=False)
    ip = np.load(graph_dir / "csr_indptr.npy", mmap_mode="r", allow_pickle=False)
    ix = np.load(graph_dir / "csr_indices.npy", mmap_mode="r", allow_pickle=False)
    n = len(points)
    assert ip.shape == (n + 1,) and ip.dtype.itemsize == 8 and ip[0] == 0 and ip[-1] == len(ix)
    direct = np.concatenate([edges, edges[:, ::-1]])
    if len(direct):
        direct = direct[np.lexsort((direct[:, 1], direct[:, 0]))]
    equal_array(ix, direct[:, 1], "all new CSR neighbors")
    equal_array(np.diff(ip), np.bincount(direct[:, 0].astype(np.int64), minlength=n), "new CSR degrees")
    if (graph_dir / "triangulation_simplices.npy").exists():
        simplices = np.load(graph_dir / "triangulation_simplices.npy", mmap_mode="r")
        candidates = np.unique(np.sort(np.concatenate([simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [1, 2]]]), axis=1), axis=0)
        circle = independent_local_delaunay(points, simplices, np.load(graph_dir / "triangulation_neighbors.npy"))
        equal_array(np.unique(simplices), np.arange(n), "all graph nodes in global triangulation")
    elif n <= 1:
        candidates = np.empty((0, 2), np.int64)
        circle = {"degenerate": "zero_or_one_node"}
    else:
        # Exact rational determinant decides collinearity, without producer use.
        a, b = points[0], points[1]
        for c in points[2:]:
            abx = Fraction(float(b[0])) - Fraction(float(a[0]))
            aby = Fraction(float(b[1])) - Fraction(float(a[1]))
            acx = Fraction(float(c[0])) - Fraction(float(a[0]))
            acy = Fraction(float(c[1])) - Fraction(float(a[1]))
            assert abx * acy == aby * acx
        axis = int(np.ptp(points[:, 1]) > np.ptp(points[:, 0]))
        order = np.lexsort((np.arange(n), points[:, 1 - axis], points[:, axis]))
        candidates = np.sort(np.column_stack([order[:-1], order[1:]]), axis=1)
        candidates = candidates[np.lexsort((candidates[:, 1], candidates[:, 0]))]
        circle = {"degenerate": "exact_collinear_adjacency"}
    kernel = _all_paths_kernel()
    checked = witnesses = 0
    accepted = []
    for record in graph["edge_shards"]:
        directory = graph_dir / "edge_shards" / record["name"]
        receipt = load(directory / "complete.json")
        assert sha(directory / "complete.json") == record["complete_sha256"]
        for file, digest in receipt["files"].items():
            assert sha(directory / file) == digest
        f = pd.read_parquet(directory / "edges.parquet")
        pair = f[["a", "b"]].to_numpy(np.int64)
        equal_array(f.candidate_id, np.arange(checked, checked + len(f)), "new graph candidate order")
        equal_array(pair, candidates[checked:checked + len(f)], "complete independent Delaunay candidates")
        delta = points[pair[:, 0]] - points[pair[:, 1]]
        distance = delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]
        equal_array(f.distance_sq_um2, distance, "new edge exact distances")
        answer = kernel(points, pair, o.bits, o.w, o.h, o.ox, o.oy)
        for k in np.flatnonzero(answer[:, 3]):
            a, b = pair[k]
            ok, intervals = segment_slow_oracle(points[a], points[b], lambda x, y: bool(o.grid_D(x, y)))
            answer[k, :3] = [ok, len(intervals), sum(not row[4] for row in intervals)]
        equal_array(f.path_pass, answer[:, 0].astype(bool), "new graph all D paths")
        equal_array(f.interval_count, answer[:, 1], "new graph all positive path intervals")
        equal_array(f.bg_interval_count, answer[:, 2], "new graph all D exclusion evidence")
        equal_array(f.accepted, (distance <= 2500) & answer[:, 0].astype(bool), "new graph all edge acceptance")
        assert not f.unknown_interval_count.any()
        accepted.append(pair[f.accepted.to_numpy()])
        for file in sorted(directory.glob("witness*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=65536, use_threads=False):
                w = batch.to_pandas()
                assert not o.grid_D(w.x_px.to_numpy(), w.y_px.to_numpy()).any()
                assert w.reason.isin(["invalid_support", "endpoint_invalid_support"]).all()
                witnesses += len(w)
        checked += len(f)
    assert checked == len(candidates)
    equal_array(np.concatenate(accepted) if accepted else np.empty((0, 2), np.int64), edges, "new complete accepted graph")
    emit("graph", result(nodes=n, edges=len(edges), candidates=checked, witnesses=witnesses,
                         independent_local_Delaunay=circle, full_D_path_and_CSR_verified=True))
    counts = np.zeros((len(o.frame), 3), np.int64)
    totals = {t: Counter() for t in TOPOS}
    for shard in meta["instance_shards"]:
        name, start, end = shard["name"], shard["start"], shard["end"]
        expected = _induced_sets(ip, ix, start, end)
        before = counts.copy()
        for j, topology in enumerate(TOPOS):
            if topology == "dyad":
                lo, hi = np.searchsorted(edges[:, 0], [start, end])
                assert (lo, hi) == (shard["dyad_edge_start"], shard["dyad_edge_stop"])
                members = np.column_stack([edges[lo:hi], np.full(hi - lo, -1, np.int64)])
                center = members[:, 0]
            else:
                f = pd.read_parquet(out / "instances" / topology / (name + ".parquet"))
                members = f[["a", "b", "c"]].to_numpy(np.int64)
                if topology == "open_path":
                    assert f.center_role.isin([0, 1, 2]).all()
                    center = members[np.arange(len(f)), f.center_role.to_numpy()]
                else:
                    center = members[:, 0]
            observed = set(map(tuple, np.column_stack([members, center]).tolist()))
            assert len(observed) == len(members) and observed == expected[topology], (name, topology)
            anchor = points[members[:, 0]] + points[members[:, 1]]
            if topology != "dyad":
                anchor += points[members[:, 2]]
            anchor /= 2 if topology == "dyad" else 3
            host, status = o.query(anchor)
            for code, state in enumerate(STATUS):
                totals[topology][state] += int(np.count_nonzero(status == code))
            totals[topology]["total"] += len(members)
            np.add.at(counts[:, j], host[status == 0], 1)
        equal_array(np.load(out / "instances" / (name + ".patch_Q.npy")), counts - before, "independent shard patch Q")
    states = np.zeros((20, 3), np.int64)
    for i, state in enumerate(o.states):
        states[state] += counts[i]
    for level, expected, key in (("patch", counts, "patch_id"), ("state", states, "raw_tissue_state")):
        f = pd.read_parquet(out / "Q" / ("partial_" + level + "_Q.parquet"))
        assert f.Q.isna().all() and f.O.isna().all() and f.F.isna().all()
        assert len(f) == len(expected) * 3
        for j, topology in enumerate(TOPOS):
            t = f[f.cell_topology.eq(topology)].set_index(key)
            t = t.loc[o.patch_ids] if level == "patch" else t.loc[np.arange(20)]
            equal_array(t.partial_Q, expected[:, j], "all independent " + level + " Q")
    assert totals["dyad"]["total"] == len(edges)
    assert totals["open_path"]["total"] + 3 * totals["triangle"]["total"] == sum(int(d) * (int(d) - 1) // 2 for d in np.diff(ip))
    for j, topology in enumerate(TOPOS):
        assert totals[topology]["total"] == sum(totals[topology][s] for s in STATUS)
        assert counts[:, j].sum() == states[:, j].sum() == totals[topology]["assigned"]
        assert totals[topology]["total"] == meta["instance_counts"][topology]
    final = result(wsi_id=context.wsi_id, raw_count=position, node_count=n, edge_count=len(edges),
                   instance_counts={t: dict(totals[t]) for t in TOPOS}, patch_Q_rows=len(counts) * 3,
                   state_Q_rows=60, all_induced_member_sets_centers_and_hosts_verified=True,
                   all_integer_conservation=True, raw_tokens_still_present_and_verified=True,
                   metadata_sha256=sha(out / "metadata.json"))
    emit("wsi_complete", final)
    return final
