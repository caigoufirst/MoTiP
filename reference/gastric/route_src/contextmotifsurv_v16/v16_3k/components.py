"""True four-connected tissue components with bounded exact RLE support.

D-only patch components are shared between arms. Same-state cross-patch
positive-edge unions are rebuilt independently for each immutable labeling.
No morphology, eight-connectivity, filling, label reassignment or size cutoff
is used. Coordinates in persisted runs/boxes are integer 0.5 um squares.
"""
from __future__ import annotations

from collections import OrderedDict
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from . import common as c
from ..v16_3.spatial import PackedSupport, UnionFind

PX = 224
STRUCTURE4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
SCHEMA = "contextmotifsurv.v16.v16_3k.component_resolved.1"


def _metadata(path):
    return json.loads(Path(path).read_text())


def label_patch(mask):
    """Standalone exact CCL used by production and geometric tests."""
    return ndimage.label(np.asarray(mask, dtype=bool), STRUCTURE4)


def label_runs(labels, component_offset=0):
    """Local y,x0,x1,id runs; IDs are zero-based, while CCL zero is D-out."""
    labels = np.asarray(labels, dtype=np.int32)
    start = (labels > 0) & (labels != np.pad(labels[:, :-1], ((0, 0), (1, 0))))
    stop = (labels > 0) & (labels != np.pad(labels[:, 1:], ((0, 0), (0, 1))))
    sy, sx = np.nonzero(start)
    ey, ex = np.nonzero(stop)
    if not np.array_equal(sy, ey):
        raise ValueError("RLE start/end rows differ")
    return np.column_stack((sy, sx, ex + 1, labels[sy, sx] + component_offset - 1)).astype(np.int32)


def _reconstruct_runs(runs):
    """Vectorized exact change-point reconstruction of one 224x224 patch."""
    markers = np.zeros(PX * PX + 1, dtype=np.int32)
    values = np.full(PX * PX + 1, -1, dtype=np.int32)
    if len(runs):
        begin = runs[:, 0] * PX + runs[:, 1]
        end = runs[:, 0] * PX + runs[:, 2]
        markers[end] = end
        values[end] = -1
        markers[begin] = begin
        values[begin] = runs[:, 3]
    np.maximum.accumulate(markers, out=markers)
    return values[markers[:-1]].reshape(PX, PX)


def retain_assignment_attributes(task, output_dir):
    """Link immutable distances/margins as descriptive attributes only."""
    out = Path(output_dir)
    target = out / "assignment_attributes.json"
    if target.exists():
        return _metadata(target)
    receipt = {"task_id": task["task_id"], "state_assignment_id": task["state_assignment_id"],
               "dictionary_id": task["dictionary_id"], "parent_patch_source": task["parent_patch_mapping"],
               "interpretation": "uncalibrated allocation distances/margins; no probability, filtering or S reassignment"}
    if task["arm"] == "G":
        assignment = pd.read_parquet(task["assignment_path"])
        fields = [name for name in ("patch_id", "probe_state", "runner_up_state", "nearest_distance", "runner_up_distance",
                  "nearest_runner_up_gap", "nearest_runner_up_squared_gap", "old_prototype_distance", "roundoff_near_tie") if name in assignment]
        assignment[fields].to_parquet(out / "patch_assignment_attributes.parquet", index=False)
        receipt.update(status="immutable_cached_attributes_retained", source=task["assignment_path"], columns=fields)
    else:
        receipt.update(status="original_parent_patch_columns_retained", source=str(out / "frozen_patch_sources.parquet"),
                       missing_distance_or_margin_fields="NA; none recomputed")
    c.write_json(target, receipt)
    return receipt


def build_d_components(task, output_dir=None):
    """Stream each D patch once; complete caches are protected by a file lock."""
    out = Path(output_dir or task["d_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "summary.json").exists():
            summary = _metadata(out / "summary.json")
            if summary["status"] == "complete" and summary["d_id"] == task["d_id"]:
                return summary
            raise ValueError("D cache identity mismatch")
        prepared = Path(task["prepared_dir"])
        prep = _metadata(prepared / "support_preparation.json")
        support = PackedSupport.open(task["acquisition_dir"])
        frame = pd.read_parquet(prepared / "valid_patch_support.parquet").reset_index(drop=True)
        if frame.patient_id.nunique() != 1 or str(frame.patient_id.iloc[0]) != str(task["patient_id"]):
            raise ValueError("D patient identity mismatch")
        if str(frame.wsi_id.iloc[0]) != str(task["wsi_id"]):
            raise ValueError("D WSI identity mismatch")
        if frame.patch_id.duplicated().any() or frame[["global_grid_row", "global_grid_column"]].duplicated().any():
            raise ValueError("D duplicate patch identity")
        origin = np.asarray(support.origin) / .5
        if not np.equal(origin, np.rint(origin)).all():
            raise ValueError("D origin does not align to 0.5 um physical grid")
        ox, oy = map(int, origin)
        chunks = out / "chunks"
        chunks.mkdir(exist_ok=True)
        edges = np.lib.format.open_memmap(out / "edges.npy", mode="w+", dtype=np.int32, shape=(len(frame), 4, PX))
        edges[:] = -1
        patch_rows, component_rows, chunk_rows = [], [], []
        total_components = total_pixels = total_runs = 0
        for begin in range(0, len(frame), 64):
            stop = min(len(frame), begin + 64)
            filename = f"runs_{begin:06d}_{stop:06d}.npz"
            runs_in_chunk = []
            run_offset = 0
            for i in range(begin, stop):
                row = frame.iloc[i]
                rr, cc = int(row.global_grid_row), int(row.global_grid_column)
                mask = support.patch(rr, cc)
                labels, n = label_patch(mask)
                pixels = int(mask.sum())
                if not pixels or pixels != int(row.effective_support_pixels):
                    raise ValueError(f"D patch area mismatch at {i}")
                runs = label_runs(labels, total_components)
                # Independent support reconstruction catches RLE implementation
                # errors without rescanning any old scientific geometry.
                if not np.array_equal(_reconstruct_runs(runs) >= 0, mask):
                    raise ValueError(f"D RLE reconstruction mismatch at {i}")
                areas = np.bincount(labels.ravel(), minlength=n + 1)[1:]
                ids, first = np.unique(labels.ravel(), return_index=True)
                first_by_id = dict(zip(ids.tolist(), first.tolist()))
                boxes = ndimage.find_objects(labels, max_label=n)
                for local in range(1, n + 1):
                    ysl, xsl = boxes[local - 1]
                    f = first_by_id[local]
                    component_rows.append({"d_component_id": total_components + local - 1,
                        "patch_index": i, "local_component_id": local,
                        "support_pixels": int(areas[local - 1]),
                        "min_y_px": oy + rr * PX + f // PX, "min_x_px": ox + cc * PX + f % PX,
                        "bbox_x0_px": ox + cc * PX + xsl.start, "bbox_y0_px": oy + rr * PX + ysl.start,
                        "bbox_x1_px": ox + cc * PX + xsl.stop, "bbox_y1_px": oy + rr * PX + ysl.stop})
                local_edges = np.stack((labels[:, 0], labels[:, -1], labels[0, :], labels[-1, :]))
                edges[i] = np.where(local_edges > 0, local_edges + total_components - 1, -1)
                patch_rows.append({"patch_index": i, "patch_id": str(row.patch_id),
                    "global_grid_row": rr, "global_grid_column": cc, "feature_row": int(getattr(row, "feature_row", i)),
                    "support_pixels": pixels, "component_start": total_components,
                    "component_stop": total_components + n, "component_count": n,
                    "chunk_file": filename, "run_start": run_offset, "run_stop": run_offset + len(runs)})
                runs_in_chunk.append(runs)
                run_offset += len(runs)
                total_components += n
                total_pixels += pixels
            block = np.concatenate(runs_in_chunk, axis=0) if runs_in_chunk else np.empty((0, 4), np.int32)
            np.savez_compressed(chunks / filename, runs=block)
            chunk_rows.append({"patch_begin": begin, "patch_end": stop, "filename": filename, "run_count": len(block)})
            total_runs += len(block)
            c.write_json(out / "progress.json", {"UTC": c.now(), "status": "running", "patches_complete": stop,
                         "n_patches": len(frame), "d_components": total_components, "pixels": total_pixels})
        edges.flush()
        del edges
        patches = pd.DataFrame(patch_rows)
        components = pd.DataFrame(component_rows)
        patches.to_parquet(out / "patches.parquet", index=False)
        components.to_parquet(out / "components.parquet", index=False)
        pd.DataFrame(chunk_rows).to_parquet(out / "chunks.parquet", index=False)
        expected = int(prep["effective_support_pixels"])
        if total_pixels != expected or int(components.support_pixels.sum()) != expected:
            raise ValueError("D component area conservation failed")
        bbox = [int(components.bbox_x0_px.min()), int(components.bbox_y0_px.min()),
                int(components.bbox_x1_px.max()), int(components.bbox_y1_px.max())]
        summary = {"schema_version": SCHEMA, "status": "complete", "d_id": task["d_id"],
                   "acquisition_dir": str(support.directory), "prepared_dir": str(prepared),
                   "patient_id": task["patient_id"], "wsi_id": task["wsi_id"],
                   "origin_um": list(support.origin), "origin_px": [ox, oy], "shape": list(support.shape),
                   "support_bbox_px": bbox, "n_patches": len(frame), "d_components": total_components,
                   "split_patches": int(patches.component_count.gt(1).sum()),
                   "max_patch_components": int(patches.component_count.max()), "support_pixels": total_pixels,
                   "area_um2": total_pixels * .25, "RLE_runs": total_runs, "connectivity": 4,
                   "area_conservation_exact": True, "D_RLE_reconstruction_exact": True,
                   "component_ids_scope": "D-only per-patch components; union separately per arm",
                   "runs_schema": ["local_y", "local_x0", "local_x1", "d_component_id"],
                   "state_independent": True, "new_S_assignment": False, "created_UTC": c.now()}
        c.write_json(out / "summary.json", summary)
        return summary


def build_regions(task, d_dir=None, output_dir=None):
    """Union D patch components through real positive shared edges of equal S."""
    d_dir = Path(d_dir or task["d_dir"])
    out = Path(output_dir or Path(task["output_dir"]) / "regions")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        old = _metadata(out / "summary.json")
        if old["status"] == "complete" and old["task_id"] == task["task_id"]:
            retain_assignment_attributes(task, out)
            return old
        raise ValueError("region output task identity mismatch")
    dm = _metadata(d_dir / "summary.json")
    if dm["status"] != "complete" or dm["d_id"] != task["d_id"]:
        raise ValueError("incomplete or mismatched D cache")
    patches = pd.read_parquet(d_dir / "patches.parquet")
    components = pd.read_parquet(d_dir / "components.parquet")
    frozen = pd.read_parquet(task["parent_patch_mapping"])
    if frozen.patch_id.duplicated().any() or len(frozen) != len(patches):
        raise ValueError("same-arm parent patch identity cardinality mismatch")
    source = patches[["patch_index", "patch_id", "global_grid_row", "global_grid_column"]].merge(
        frozen.drop(columns=["patch_index"], errors="ignore"), on="patch_id", how="left", sort=False,
        suffixes=("", "_parent"), validate="one_to_one")
    if source.region_id.isna().any() or not np.array_equal(source.patch_id, patches.patch_id):
        raise ValueError("same-arm parent patches do not cover the frozen D")
    for name in ("global_grid_row", "global_grid_column"):
        if not np.array_equal(source[name], source[name + "_parent"]):
            raise ValueError("parent patch physical grid mismatch")
    states = source.final_global_state.to_numpy(np.int32)
    parents = source.region_id.to_numpy(np.int32)
    if np.any(states < 0) or np.any(states >= 20):
        raise ValueError("frozen patch state out of G20 bounds")
    if task["arm"] == "G":
        assignment = pd.read_parquet(task["assignment_path"])
        check = patches[["patch_id"]].merge(assignment[["patch_id", "probe_state"]], on="patch_id", how="left", validate="one_to_one")
        if not np.array_equal(check.probe_state.to_numpy(), states):
            raise ValueError("G region parent labels differ from immutable G assignment")
    comp_patch = components.patch_index.to_numpy(np.int64)
    union = UnionFind(len(components))
    edges = np.load(d_dir / "edges.npy", mmap_mode="r", allow_pickle=False)
    grid = {(int(r.global_grid_row), int(r.global_grid_column)): int(r.patch_index) for r in patches.itertuples(index=False)}
    cross_pairs = 0
    for row in patches.itertuples(index=False):
        i = int(row.patch_index)
        for rr, cc, a_side, b_side in ((row.global_grid_row, row.global_grid_column + 1, 1, 0),
                                      (row.global_grid_row + 1, row.global_grid_column, 3, 2)):
            j = grid.get((int(rr), int(cc)))
            if j is None or states[i] != states[j]:
                continue
            a, b = edges[i, a_side], edges[j, b_side]
            valid = (a >= 0) & (b >= 0)
            if not valid.any():
                continue
            if parents[i] != parents[j]:
                raise ValueError("same-state positive-edge union crosses an existing same-arm parent")
            pairs = np.unique(np.stack((a[valid], b[valid]), axis=1), axis=0)
            cross_pairs += len(pairs)
            for ca, cb in pairs:
                union.union(int(ca), int(cb))
    roots = np.fromiter((union.find(i) for i in range(len(components))), dtype=np.int64, count=len(components))
    mapping = components.copy()
    mapping["root"] = roots
    mapping["state"] = states[comp_patch]
    mapping["parent_region_id"] = parents[comp_patch]
    mapping["patch_id"] = patches.patch_id.to_numpy()[comp_patch]
    groups = mapping.groupby("root", sort=False)
    if groups.state.nunique().max() != 1 or groups.parent_region_id.nunique().max() != 1:
        raise ValueError("new component mixes states or old same-arm parents")
    representative = mapping.sort_values(["min_y_px", "min_x_px"], kind="stable").drop_duplicates("root")
    representative = representative.sort_values(["parent_region_id", "min_y_px", "min_x_px"], kind="stable").reset_index(drop=True)
    root_to_id = {int(root): i for i, root in enumerate(representative.root)}
    mapping["region_id"] = mapping.root.map(root_to_id).astype(np.int32)
    mapping = mapping.drop(columns="root")
    regions = mapping.groupby("region_id", sort=True).agg(
        state=("state", "first"), parent_region_id=("parent_region_id", "first"),
        support_pixels=("support_pixels", "sum"), patch_component_count=("d_component_id", "size"),
        valid_patch_count=("patch_index", "nunique"),
        bbox_x0_px=("bbox_x0_px", "min"), bbox_y0_px=("bbox_y0_px", "min"),
        bbox_x1_px=("bbox_x1_px", "max"), bbox_y1_px=("bbox_y1_px", "max")).reset_index()
    regions["min_y_px"] = representative.min_y_px.to_numpy()
    regions["min_x_px"] = representative.min_x_px.to_numpy()
    regions["area_um2"] = regions.support_pixels * .25
    regions["state_assignment_id"] = task["state_assignment_id"]
    regions["dictionary_id"] = task["dictionary_id"]
    regions["region_key"] = [f"{c.RUN_ID}|{task['task_id']}|parent:{r.parent_region_id}|y:{r.min_y_px}|x:{r.min_x_px}" for r in regions.itertuples(index=False)]
    regions["support_ref"] = str(out / "patch_component_regions.parquet")
    mapping["region_key"] = regions.region_key.to_numpy()[mapping.region_id.to_numpy()]
    # An old parent may split; the new regions partition it exactly.
    old_areas = source.groupby("region_id").effective_support_pixels.sum().sort_index()
    new_areas = regions.groupby("parent_region_id").support_pixels.sum().sort_index()
    if not old_areas.equals(new_areas.rename_axis("region_id")):
        if not np.array_equal(old_areas.index.to_numpy(), new_areas.index.to_numpy()) or not np.array_equal(old_areas.to_numpy(), new_areas.to_numpy()):
            raise ValueError("new components do not exactly partition old same-arm parent areas")
    if int(regions.support_pixels.sum()) != int(dm["support_pixels"]):
        raise ValueError("new region area conservation failed")
    regions.to_parquet(out / "regions.parquet", index=False)
    mapping.to_parquet(out / "patch_component_regions.parquet", index=False)
    source.to_parquet(out / "frozen_patch_sources.parquet", index=False)
    retain_assignment_attributes(task, out)
    np.save(out / "d_component_to_region.npy", mapping.region_id.to_numpy(np.int32), allow_pickle=False)
    splits = regions.groupby("parent_region_id").agg(new_region_count=("region_id", "size"), support_pixels=("support_pixels", "sum")).reset_index()
    splits.to_parquet(out / "parent_region_splits.parquet", index=False)
    summary = {"schema_version": SCHEMA, "status": "complete", "task_id": task["task_id"], "arm": task["arm"],
               "patient_id": task["patient_id"], "wsi_id": task["wsi_id"], "variant": task["variant"],
               "d_id": task["d_id"], "d_dir": str(d_dir), "region_dir": str(out),
               "parent_region_dir": task["parent_region_dir"], "parent_patch_mapping": task["parent_patch_mapping"],
               "state_assignment_id": task["state_assignment_id"], "dictionary_id": task["dictionary_id"],
               "origin_um": dm["origin_um"], "origin_px": dm["origin_px"], "shape": dm["shape"],
               "support_bbox_px": dm["support_bbox_px"], "baseline_origin_um": [float(task["baseline_origin_x_um"]), float(task["baseline_origin_y_um"])],
               "region_count": len(regions), "old_parent_region_count": int(source.region_id.nunique()),
               "split_parent_regions": int(splits.new_region_count.gt(1).sum()), "max_parent_children": int(splits.new_region_count.max()),
               "support_pixels": int(dm["support_pixels"]), "area_um2": float(dm["area_um2"]),
               "d_components": len(components), "within_patch_split_patches": int(dm["split_patches"]),
               "cross_patch_component_pairs_unioned": cross_pairs, "connectivity": 4,
               "area_conservation_exact": True, "parent_partition_area_exact": True,
               "one_state_and_same_arm_parent_per_new_region": True, "patch_state_validation_passed": True,
               "stable_key": "task/arm, same-arm parent, lexicographic minimum absolute (y,x)",
               "old_region_files_modified": False, "created_UTC": c.now()}
    c.write_json(out / "summary.json", summary)
    return summary


class ComponentSupport:
    """Bounded exact region queries; arbitrary windows never redefine nodes."""
    def __init__(self, region_dir, max_patch_cache=64, max_chunk_cache=2):
        self.directory = Path(region_dir)
        self.summary = _metadata(self.directory / "summary.json")
        if self.summary["status"] != "complete":
            raise ValueError("region support is incomplete")
        self.d_dir = Path(self.summary["d_dir"])
        self.origin_um = tuple(self.summary["origin_um"])
        self.origin_px = tuple(map(int, self.summary["origin_px"]))
        self.origin = self.origin_um
        self.shape = tuple(map(int, self.summary["shape"]))
        self.support_bbox_px = tuple(map(int, self.summary["support_bbox_px"]))
        self.regions = pd.read_parquet(self.directory / "regions.parquet")
        self.patches = pd.read_parquet(self.d_dir / "patches.parquet")
        self.frame = self.patches
        self.component_to_region = np.load(self.directory / "d_component_to_region.npy", mmap_mode="r", allow_pickle=False)
        self.lookup = {(int(row.global_grid_row), int(row.global_grid_column)): int(row.patch_index) for row in self.patches.itertuples(index=False)}
        self._records = list(self.patches.itertuples(index=False))
        self._patch_cache, self._chunk_cache = OrderedDict(), OrderedDict()
        self.max_patch_cache, self.max_chunk_cache = max_patch_cache, max_chunk_cache

    def _chunk(self, filename):
        if filename not in self._chunk_cache:
            with np.load(self.d_dir / "chunks" / filename, allow_pickle=False) as z:
                self._chunk_cache[filename] = z["runs"]
            while len(self._chunk_cache) > self.max_chunk_cache:
                self._chunk_cache.popitem(last=False)
        self._chunk_cache.move_to_end(filename)
        return self._chunk_cache[filename]

    def patch_runs(self, index, global_coordinates=False):
        record = self._records[int(index)]
        runs = self._chunk(record.chunk_file)[record.run_start:record.run_stop].copy()
        runs[:, 3] = self.component_to_region[runs[:, 3]]
        if global_coordinates:
            runs[:, 0] += self.origin_px[1] + record.global_grid_row * PX
            runs[:, 1:3] += self.origin_px[0] + record.global_grid_column * PX
        return runs

    def patch(self, index):
        index = int(index)
        if index not in self._patch_cache:
            self._patch_cache[index] = _reconstruct_runs(self.patch_runs(index))
            while len(self._patch_cache) > self.max_patch_cache:
                self._patch_cache.popitem(last=False)
        self._patch_cache.move_to_end(index)
        return self._patch_cache[index]

    def read(self, y0, y1, x0, x1):
        """Acquisition-relative integer square indices; half-open rectangle."""
        y0, y1, x0, x1 = map(int, (y0, y1, x0, x1))
        if y1 < y0 or x1 < x0:
            raise ValueError("negative read extent")
        result = np.full((y1 - y0, x1 - x0), -1, dtype=np.int32)
        if y1 == y0 or x1 == x0:
            return result
        for rr in range(max(0, y0 // PX), min((self.shape[0] - 1) // PX, (y1 - 1) // PX) + 1):
            for cc in range(max(0, x0 // PX), min((self.shape[1] - 1) // PX, (x1 - 1) // PX) + 1):
                i = self.lookup.get((rr, cc))
                if i is None:
                    continue
                ya, yb, xa, xb = max(y0, rr * PX), min(y1, (rr + 1) * PX), max(x0, cc * PX), min(x1, (cc + 1) * PX)
                result[ya-y0:yb-y0, xa-x0:xb-x0] = self.patch(i)[ya-rr*PX:yb-rr*PX, xa-cc*PX:xb-cc*PX]
        return result

    def read_global(self, y0, y1, x0, x1):
        """Absolute physical integer 0.5 um square coordinates."""
        ox, oy = self.origin_px
        return self.read(y0 - oy, y1 - oy, x0 - ox, x1 - ox)

    def iter_runs(self):
        """Yield global y/x-sorted exact region RLE in bounded patch-row strips.

        Each yielded array has columns absolute_y,absolute_x0,absolute_x1,
        region_id; all rows of a strip precede the next strip. Adjacent same-ID
        runs may be retained separately; they describe an exact disjoint union.
        """
        for rr, rows in self.patches.groupby("global_grid_row", sort=True):
            arrays = [self.patch_runs(int(i), global_coordinates=True) for i in rows.patch_index]
            block = np.concatenate(arrays, axis=0)
            order = np.lexsort((block[:, 1], block[:, 0]))
            yield block[order]
