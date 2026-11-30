"""Bounded L source diagnostics and independent parent/geometry checks.

No production filters are applied. Baseline optical IDs are read from complete
K caches; shifted IDs describe only four-connected fragments inside the window.
Integer square vertices provide an independent exact distance calculation.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

STRUCTURE4 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _k_directory(task):
    """Respect the explicitly bound old output when L supplies its own output."""
    if task.get("k_region_dir"):
        result = Path(task["k_region_dir"])
    else:
        result = Path(task.get("k_output_dir", task["output_dir"])) / "components"
    meta = _read_json(result / "summary.json")
    if meta["status"] != "complete" or meta["task_id"] != task["task_id"]:
        raise ValueError("K component cache is incomplete or has a different task identity")
    return result


def verify_parent_contract(tasks):
    """Verify 24 patch partitions and six baseline K partitions using tables.

The real contact segments are cached input evidence; this does not re-open the
whole D raster or claim a new whole-slide pixel audit.
"""
    rows, baselines = [], []
    for task in tasks:
        prepared = Path(task["prepared_dir"])
        frame = pd.read_parquet(prepared / "valid_patch_support.parquet")
        patch = pd.read_parquet(task["parent_patch_mapping"])
        regions = pd.read_parquet(Path(task["parent_region_dir"]) / "regions.parquet")
        contacts = pd.read_parquet(prepared / "actual_patch_contacts.parquet")
        segments = pd.read_parquet(prepared / "actual_contact_segments.parquet")
        meta = _read_json(prepared / "support_preparation.json")
        if frame.patch_id.duplicated().any() or patch.patch_id.duplicated().any():
            raise AssertionError("duplicate patch identity")
        if len(frame) != len(patch) or set(frame.patch_id) != set(patch.patch_id):
            raise AssertionError("parent patch domain differs from complete qualified support")
        ordered = patch.set_index("patch_id").loc[frame.patch_id].reset_index()
        for name in ("global_grid_row", "global_grid_column", "effective_support_pixels"):
            if not np.array_equal(frame[name], ordered[name]):
                raise AssertionError(f"parent source differs for {name}")
        if frame[["global_grid_row", "global_grid_column"]].duplicated().any():
            raise AssertionError("duplicate physical patch")
        state = ordered.final_global_state.to_numpy(np.int64)
        parent = ordered.region_id.to_numpy(np.int64)
        if np.any((state < 0) | (state >= 20)) or np.any(parent < 0):
            raise AssertionError("invalid frozen state/parent")
        if ordered.groupby("region_id").final_global_state.nunique().max() != 1:
            raise AssertionError("parent mixes concrete states")
        if contacts.contact_id.duplicated().any() or contacts[["patch_a", "patch_b"]].duplicated().any():
            raise AssertionError("duplicate cached contact")
        if len(contacts) and (not contacts.length_um.gt(0).all() or
                              not np.equal(contacts.length_um * 2, np.rint(contacts.length_um * 2)).all()):
            raise AssertionError("contact must have positive integer square-edge length")
        for name in ("patch_a", "patch_b"):
            if len(contacts) and not contacts[name].between(0, len(frame) - 1).all():
                raise AssertionError("contact patch index out of range")
        ca, cb = contacts.patch_a.to_numpy(int), contacts.patch_b.to_numpy(int)
        rr, cc = frame.global_grid_row.to_numpy(int), frame.global_grid_column.to_numpy(int)
        right = contacts.direction.eq("right").to_numpy()
        down = contacts.direction.eq("down").to_numpy()
        if not (right | down).all() or not np.all(np.where(right, (rr[ca] == rr[cb]) & (cc[cb] == cc[ca] + 1),
                                                         (rr[cb] == rr[ca] + 1) & (cc[cb] == cc[ca]))):
            raise AssertionError("contact is not an adjacent right/down patch pair")
        lengths = np.abs(segments.x1_px - segments.x0_px) + np.abs(segments.y1_px - segments.y0_px)
        if len(segments) and (not lengths.gt(0).all() or not ((segments.x0_px == segments.x1_px) ^
                                                            (segments.y0_px == segments.y1_px)).all()):
            raise AssertionError("cached contact segment is not a positive axis-aligned line")
        sj = segments.merge(contacts, on="contact_id", suffixes=("", "_contact"), how="left", validate="many_to_one")
        if sj.direction.isna().any() or not np.array_equal(sj.patch_a, sj.patch_a_contact) or not np.array_equal(sj.patch_b, sj.patch_b_contact):
            raise AssertionError("contact segment patch provenance differs")
        if len(sj):
            sa = sj.patch_a.to_numpy(int); sr = sj.direction.eq("right").to_numpy()
            x0, x1 = sj.x0_px.to_numpy(int), sj.x1_px.to_numpy(int)
            y0, y1 = sj.y0_px.to_numpy(int), sj.y1_px.to_numpy(int)
            ok_r = (x0 == (cc[sa] + 1) * 224) & (x1 == x0) & (y0 >= rr[sa] * 224) & (y1 <= (rr[sa] + 1) * 224) & (y1 > y0)
            ok_d = (y0 == (rr[sa] + 1) * 224) & (y1 == y0) & (x0 >= cc[sa] * 224) & (x1 <= (cc[sa] + 1) * 224) & (x1 > x0)
            if not np.where(sr, ok_r, ok_d).all():
                raise AssertionError("cached segment does not lie on actual patch common side")
            check = sj.assign(length_px=np.abs(x1-x0)+np.abs(y1-y0)).groupby("contact_id").length_px.sum()
            expected = contacts.set_index("contact_id").length_um * 2
            if not np.array_equal(check.reindex(expected.index).to_numpy(), expected.to_numpy()):
                raise AssertionError("contact lengths differ from complete source segments")
            for _, group in sj.groupby("contact_id", sort=False):
                variable = "y" if group.direction.iloc[0] == "right" else "x"
                intervals = group.sort_values(variable + "0_px")[[variable + "0_px", variable + "1_px"]].to_numpy()
                if len(intervals) > 1 and np.any(intervals[1:, 0] < intervals[:-1, 1]):
                    raise AssertionError("overlapping duplicate cached contact segments")
        # Independent UF and bidirectional partition comparison (numeric IDs need not match).
        roots = list(range(len(frame)))
        def find(i):
            while roots[i] != i:
                roots[i] = roots[roots[i]]; i = roots[i]
            return i
        same_edges = 0
        for a, b in zip(ca, cb):
            if state[a] == state[b]:
                roots[find(int(b))] = find(int(a)); same_edges += 1
        canonical = np.asarray([find(i) for i in range(len(frame))])
        partition = pd.DataFrame({"root": canonical, "parent": parent})
        if partition.groupby("root").parent.nunique().max() != 1 or partition.groupby("parent").root.nunique().max() != 1:
            raise AssertionError("cached parent is not exactly the same-S positive-contact patch partition")
        agg = ordered.groupby("region_id").agg(pixels=("effective_support_pixels", "sum"),
                    state=("final_global_state", "first"), patches=("patch_id", "size")).sort_index()
        region = regions.set_index("region_id").sort_index()
        if not np.array_equal(agg.index, region.index):
            raise AssertionError("parent region table identity differs")
        for computed, cached in (("pixels", "effective_support_pixels"), ("state", "final_global_state"), ("patches", "valid_patch_count")):
            if not np.array_equal(agg[computed], region[cached]):
                raise AssertionError(f"parent table {cached} differs from patch aggregation")
        total = int(frame.effective_support_pixels.sum())
        if total != int(meta["effective_support_pixels"]) or total != int(task["support_pixels"]):
            raise AssertionError("whole-D area table conservation failed")
        if not np.array_equal(region.area_um2, region.effective_support_pixels * .25):
            raise AssertionError("parent physical area conversion differs")
        row = {"task_id": task["task_id"], "patient_id": task["patient_id"], "arm": task["arm"],
               "variant": task["variant"], "n_patches": len(frame), "parents": len(regions), "support_pixels": total,
               "actual_positive_patch_contacts": len(contacts), "actual_contact_segments": len(segments),
               "same_state_positive_contacts": same_edges, "partition_bijection_exact": True,
               "state_and_area_conservation_exact": True,
               "prepared_dir": str(prepared), "parent_patch_mapping": task["parent_patch_mapping"],
               "source_evidence": "complete cached patch contacts and all positive-length segments; no whole-D rescan"}
        rows.append(row)
        if task["kind"] == "baseline":
            kd = _k_directory(task)
            km = _read_json(kd / "summary.json")
            kr = pd.read_parquet(kd / "regions.parquet", columns=["region_id", "state", "parent_region_id", "support_pixels"])
            kc = pd.read_parquet(kd / "patch_component_regions.parquet", columns=["d_component_id", "patch_index", "patch_id", "state", "parent_region_id", "region_id", "support_pixels"])
            if kr.region_id.duplicated().any() or kc.d_component_id.duplicated().any():
                raise AssertionError("K source IDs are not unique")
            pmap = ordered.set_index("patch_id")
            bound = pmap.loc[kc.patch_id]
            if not np.array_equal(bound.region_id, kc.parent_region_id) or not np.array_equal(bound.final_global_state, kc.state):
                raise AssertionError("K components changed frozen parent/state")
            if not np.array_equal(bound.patch_index, kc.patch_index):
                raise AssertionError("K component patch indices differ from frozen mapping")
            lookup = np.load(kd / "d_component_to_region.npy", mmap_mode="r", allow_pickle=False)
            if len(lookup) != len(kc) or not np.array_equal(lookup[kc.d_component_id.to_numpy(int)], kc.region_id):
                raise AssertionError("K pixel-query lookup differs from cached component mapping")
            groups = kc.groupby("region_id")
            if groups.parent_region_id.nunique().max() != 1 or groups.state.nunique().max() != 1:
                raise AssertionError("K optical component mixes parent/state")
            cg = groups.agg(pixels=("support_pixels", "sum"), state=("state", "first"), parent=("parent_region_id", "first"))
            kr = kr.set_index("region_id").sort_index(); cg = cg.reindex(kr.index)
            if cg.isna().any().any() or not np.array_equal(cg.pixels, kr.support_pixels) or not np.array_equal(cg.state, kr.state) or not np.array_equal(cg.parent, kr.parent_region_id):
                raise AssertionError("K per-patch optical pieces do not exactly reproduce global components")
            kg = kr.groupby("parent_region_id").agg(pixels=("support_pixels", "sum"), state=("state", "first"))
            if not np.array_equal(kg.index, agg.index) or not np.array_equal(kg.pixels, agg.pixels) or not np.array_equal(kg.state, agg.state):
                raise AssertionError("K global components fail parent area/state conservation")
            if int(km["support_pixels"]) != total or int(kr.support_pixels.sum()) != total:
                raise AssertionError("baseline K complete-D area differs")
            baselines.append({**row, "k_component_dir": str(kd), "K_global_components": len(kr),
                              "K_patch_components": len(kc), "K_parent_area_state_exact": True})
        print(json.dumps({"parent_contract_checked": task["task_id"], "ordinal": len(rows),
                          "baseline_conservation_complete": len(baselines)}), flush=True)
    return {"status": "complete", "parent_contract_configurations": len(rows), "baseline_conservation_configurations": len(baselines),
            "configurations": rows, "baseline_conservation": baselines, "whole_WSI_D_CCL_run": False,
            "whole_WSI_D_pixels_scanned": False, "all_checks_passed": True}


def _vertices(mask):
    """All integer vertices of the union of closed unit D squares."""
    out = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), bool)
    out[:-1, :-1] |= mask; out[:-1, 1:] |= mask
    out[1:, :-1] |= mask; out[1:, 1:] |= mask
    return out


def _distance_from_indices(vertices, indices):
    yy, xx = np.nonzero(vertices)
    if len(yy) == 0:
        return None
    dy = yy.astype(np.int64) - indices[0, yy, xx]
    dx = xx.astype(np.int64) - indices[1, yy, xx]
    return int(np.min(dx * dx + dy * dy))


def exact_square_distances(labels, pairs):
    """Exact squared boundary distances, independent of rectangle/tree code.

For integer unit squares a closest pair can always be chosen at integer square
vertices. EDT supplies a nearest vertex index; final distance is integer, with
no floating comparison. Every requested pair is retained, including empty sides.
"""
    pairs = [tuple(sorted(map(int, pair))) for pair in pairs]
    nodes = sorted({n for pair in pairs for n in pair})
    vertices = {n: _vertices(labels == n) for n in nodes}
    groups = defaultdict(list)
    for a, b in pairs: groups[b].append(a)
    result = {}
    for b, aa in groups.items():
        if not vertices[b].any():
            for a in aa: result[(a, b)] = None
            continue
        indices = ndimage.distance_transform_edt(~vertices[b], return_distances=False, return_indices=True)
        for a in aa: result[(a, b)] = _distance_from_indices(vertices[a], indices)
    return result


def _point_sources(point, parent_id, labels, source_labels, patch_labels, box):
    x, y = map(int, point); x0, y0, _, _ = map(int, box)
    result = []
    for yy in (y - 1, y):
        for xx in (x - 1, x):
            iy, ix = yy - y0, xx - x0
            if 0 <= iy < labels.shape[0] and 0 <= ix < labels.shape[1] and int(labels[iy, ix]) == parent_id:
                result.append({"square_x_px": xx, "square_y_px": yy, "source_id": int(source_labels[iy, ix]),
                               "patch_index": int(patch_labels[iy, ix])})
    if not result:
        raise AssertionError("representative endpoint has no positive-area in-window support closure")
    return result


def _locus_bounds(a, b):
    ar, br = [], []
    for low, high in ((0, 2), (1, 3)):
        if a[high] < b[low]: ar.append((a[high], a[high])); br.append((b[low], b[low]))
        elif b[high] < a[low]: ar.append((a[low], a[low])); br.append((b[high], b[high]))
        else:
            overlap = (max(a[low], b[low]), min(a[high], b[high]))
            ar.append(overlap); br.append(overlap)
    return [(ar[0][0], ar[1][0], ar[0][1], ar[1][1]), (br[0][0], br[1][0], br[0][1], br[1][1])]


def _locus_sources(locus, parent, labels, source_labels, patch_labels, box):
    """All squares whose closures meet a point/segment of nearest endpoints."""
    x0, y0, _, _ = box; lx0, ly0, lx1, ly1 = map(int, locus)
    ya, yb = max(0, ly0 - y0 - 1), min(labels.shape[0], ly1 - y0 + 1)
    xa, xb = max(0, lx0 - x0 - 1), min(labels.shape[1], lx1 - x0 + 1)
    mask = labels[ya:yb, xa:xb] == parent
    if not mask.any(): raise AssertionError("nearest endpoint locus lacks positive-area support")
    ids = np.unique(source_labels[ya:yb, xa:xb][mask])
    patches = np.unique(patch_labels[ya:yb, xa:xb][mask])
    return {"source_ids": ids.astype(int).tolist(), "patch_indices": patches.astype(int).tolist()}


class SourceDiagnostics:
    def __init__(self, task, patch_frame=None):
        self.task = task
        self.patches = pd.read_parquet(task["parent_patch_mapping"]) if patch_frame is None else patch_frame
        if "patch_index" not in self.patches:
            self.patches = self.patches.assign(patch_index=np.arange(len(self.patches)))
        self.patch_metadata = {int(r.patch_index): {"patch_id": str(r.patch_id), "feature_row": int(r.feature_row),
                    "global_grid_row": int(r.global_grid_row), "global_grid_column": int(r.global_grid_column)}
                    for r in self.patches.itertuples(index=False)}
        self.baseline = task["kind"] == "baseline"
        self.k_support = None
        if self.baseline:
            from .v16_3k.components import ComponentSupport
            self.k_support = ComponentSupport(_k_directory(task))
            self.metadata = {int(r.region_id): {"source_id": int(r.region_id), "source_scope": "global_K_four_connected_D_component",
                "parent_region_id": int(r.parent_region_id), "state": int(r.state),
                "support_pixels": int(r.support_pixels), "area_um2": int(r.support_pixels) * .25,
                "global_single_pixel": int(r.support_pixels) == 1}
                for r in self.k_support.regions.itertuples(index=False)}

    def annotate_window(self, labels, patch_labels, box_px, graph):
        labels = np.asarray(labels, np.int32); patch_labels = np.asarray(patch_labels, np.int32)
        box = tuple(map(int, box_px))
        if self.baseline:
            x0, y0, x1, y1 = box
            sources = self.k_support.read_global(y0, y1, x0, x1)
            if not np.array_equal(sources >= 0, labels >= 0): raise AssertionError("baseline K and L D differ")
            ids = np.unique(sources[sources >= 0]).astype(int).tolist()
            metadata = {i: self.metadata[i] for i in ids}
            for i in ids:
                if not np.all(labels[sources == i] == metadata[i]["parent_region_id"]):
                    raise AssertionError("baseline K source belongs to a different parent")
            scope = "global_K_four_connected_D_component"
        else:
            sources = np.full(labels.shape, -1, np.int32); metadata = {}; offset = 0
            for parent in sorted(graph["nodes"]):
                mask = labels == int(parent); yy, xx = np.nonzero(mask)
                ya, yb, xa, xb = int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1
                fragments, n = ndimage.label(mask[ya:yb, xa:xb], STRUCTURE4)
                present = fragments > 0
                view = sources[ya:yb, xa:xb]; view[present] = fragments[present] + offset - 1
                sizes = np.bincount(fragments.ravel())[1:]
                for j, pixels in enumerate(sizes):
                    metadata[offset + j] = {"source_id": offset + j, "source_scope": "window_clipped_four_connected_D_fragment",
                        "parent_region_id": int(parent), "support_pixels_in_window": int(pixels),
                        "global_support_pixels": None, "global_single_pixel": None,
                        "global_component_identity": None}
                offset += n
            scope = "window_clipped_four_connected_D_fragment"
        used_patches = sorted(map(int, np.unique(patch_labels[labels >= 0])))
        removed = labels.copy()
        singleton_ids = [i for i, row in metadata.items() if row.get("global_single_pixel") is True]
        if self.baseline and singleton_ids: removed[np.isin(sources, singleton_ids)] = -1
        p_pairs = [(e["a"], e["b"]) for e in graph["edges"] if e["relation"] == "P"]
        removed_distances = exact_square_distances(removed, p_pairs) if self.baseline else {}
        counters = {"C_edges": 0, "P_edges": 0, "representative_singleton_involved_edges": 0,
                    "any_closest_singleton_involved_P_edges": 0, "singleton_dependent_P_edges": 0,
                    "singleton_distance_changed_P_edges": 0, "singleton_removed_empty_P_edges": 0}
        for edge in graph["edges"]:
            a, b = int(edge["a"]), int(edge["b"])
            witness = json.loads(edge["witness_json"]) if isinstance(edge["witness_json"], str) else edge["witness_json"]
            diag = {"source_scope": scope, "a": a, "b": b, "production_support_filtered": False}
            counters[edge["relation"] + "_edges"] += 1
            if edge["relation"] == "P":
                w = witness["endpoints_px"]
                endpoints = {str(a): _point_sources(w[:2], a, labels, sources, patch_labels, box),
                             str(b): _point_sources(w[2:], b, labels, sources, patch_labels, box)}
                representative = {str(n): sorted({r["source_id"] for r in endpoints[str(n)]}) for n in (a, b)}
                families = witness.get("closest_families_px")
                if families is None: raise AssertionError("L must retain all nearest rectangle families")
                family_rows = []; all_closest = {str(a): set(), str(b): set()}
                for ordinal, family in enumerate(families):
                    loci = _locus_bounds(family["a_rect"], family["b_rect"])
                    attrs = {str(n): _locus_sources(locus, n, labels, sources, patch_labels, box)
                             for n, locus in zip((a, b), loci)}
                    for n in (a, b): all_closest[str(n)].update(attrs[str(n)]["source_ids"])
                    family_rows.append({"family_index": ordinal, "endpoint_loci_px": loci, "sources": attrs})
                diag.update(representative_endpoint_support_squares=endpoints, representative_source_ids=representative,
                            closest_family_sources=family_rows,
                            all_closest_source_ids={k: sorted(v) for k, v in all_closest.items()},
                            endpoint_attribution_rule="all in-window positive-area support squares whose closed square contains the endpoint; no floor-only ownership")
                if self.baseline:
                    remaining = {str(n): int(np.count_nonzero(removed == n)) for n in (a, b)}
                    d2 = removed_distances[tuple(sorted((a, b)))]
                    relation = "empty_support" if d2 is None else ("P" if d2 <= 224 ** 2 else "none")
                    # Removing pixels cannot create C; original production pair is P.
                    diag["without_global_singletons"] = {"status": "measured", "remaining_pixels": remaining,
                        "C_positive_length_px": 0, "relation": relation, "distance_sq_px": d2,
                        "distance_um": None if d2 is None else float(np.sqrt(d2) * .5),
                        "depends_on_singletons_for_P_existence": relation != "P",
                        "nearest_distance_changed": d2 is None or d2 != int(edge["distance_sq"]),
                        "applies_to": "this baseline production P edge only; diagnostic copy; no C-edge or shift ablation"}
                    counters["singleton_dependent_P_edges"] += relation != "P"
                    counters["singleton_removed_empty_P_edges"] += relation == "empty_support"
                    counters["singleton_distance_changed_P_edges"] += d2 is None or d2 != int(edge["distance_sq"])
                    counters["any_closest_singleton_involved_P_edges"] += any(metadata[i]["global_single_pixel"] for s in all_closest.values() for i in s)
                else:
                    diag["without_global_singletons"] = {"status": "NA_no_global_K_component_identity", "relation": None,
                        "distance_sq_px": None, "depends_on_singletons_for_P_existence": None}
            else:
                groups = defaultdict(list); units = []
                for seg in witness["segments_px"]:
                    sx, sy, ex, ey = map(int, seg)
                    if sx == ex:
                        iterator = ((sx - 1, yy, sx, yy, [sx, yy, sx, yy + 1]) for yy in range(sy, ey))
                    else:
                        iterator = ((xx, sy - 1, xx, sy, [xx, sy, xx + 1, sy]) for xx in range(sx, ex))
                    for ax, ay, bx, by, line in iterator:
                        ia, ja, ib, jb = ay - box[1], ax - box[0], by - box[1], bx - box[0]
                        na, nb = int(labels[ia, ja]), int(labels[ib, jb])
                        if {na, nb} != {a, b}: raise AssertionError("contact segment is not genuine pair support")
                        data = {na: (int(sources[ia, ja]), int(patch_labels[ia, ja])), nb: (int(sources[ib, jb]), int(patch_labels[ib, jb]))}
                        key = (*data[a], *data[b])
                        groups[key].append(line); units.append((tuple(line), key))
                source_runs = []
                for (sa, pa, sb, pb), lines in sorted(groups.items()):
                    # Unit segments are exact and preserve arbitrary source transitions.
                    source_runs.append({"source_a": sa, "patch_a": pa, "source_b": sb, "patch_b": pb,
                                        "length_px": len(lines), "segments_px": lines})
                line, key = min(units)
                representative = {str(a): [key[0]], str(b): [key[2]]}
                diag.update(contact_source_segments=source_runs, representative_contact_unit_px=list(line),
                            representative_source_ids=representative,
                            representative_rule="lexicographically first actual unit contact segment; both adjacent square interiors",
                            all_contact_source_ids={str(a): sorted({k[0] for k in groups}), str(b): sorted({k[2] for k in groups})})
                if sum(row["length_px"] for row in source_runs) != int(edge["length_px"]):
                    raise AssertionError("contact source attribution lost length")
            involved = None if not self.baseline else any(metadata[i]["global_single_pixel"] for ss in representative.values() for i in ss)
            diag["representative_involves_global_single_pixel"] = involved
            counters["representative_singleton_involved_edges"] += bool(involved)
            edge["source_diagnostic"] = diag
        if not self.baseline:
            for name in counters:
                if "singleton" in name: counters[name] = None
        return {"source_scope": scope, "source_labels": sources, "source_metadata": metadata,
                "patch_metadata": {i: self.patch_metadata[i] for i in used_patches}, "summary": counters,
                "source_identity_limit": "baseline IDs are global K optical components; shifted IDs are only clipped window fragments, not global components"}


def motif_incident_sources(node_ids, edges):
    """Retain each occurrence's actual incident witnesses without filtering it."""
    nodes = list(map(int, node_ids)); result = []; disjoint = 0
    for node in nodes:
        incident = []
        for edge in edges:
            if int(edge["a"]) not in nodes or int(edge["b"]) not in nodes: continue
            if node not in (int(edge["a"]), int(edge["b"])): continue
            diag = edge["source_diagnostic"]
            incident.append({"pair": [int(edge["a"]), int(edge["b"])], "relation": edge["relation"],
                             "edge_key": edge.get("edge_key"), "source_scope": diag["source_scope"],
                             "representative_source_ids": diag["representative_source_ids"][str(node)],
                             "all_relation_source_ids": diag.get("all_closest_source_ids", diag.get("all_contact_source_ids"))[str(node)]})
        sets = [set(item["representative_source_ids"]) for item in incident]
        common = sorted(set.intersection(*sets)) if sets else []
        separate = len(sets) >= 2 and not common
        disjoint += separate
        result.append({"parent_region_id": node, "incident": incident,
                       "shared_representative_source_ids": common,
                       "degree_at_least_two_and_representative_sources_disjoint": separate})
    return {"nodes": result, "nodes_with_disjoint_representative_sources": disjoint,
            "interpretation": "describes chosen representative witnesses; different representatives do not prove every tied witness differs; clipped separation does not prove disconnection outside the window"}


def independent_window_check(labels, states, box, graph):
    """Direct unit boundaries and all square vertices independently check a graph."""
    labels = np.asarray(labels, np.int32)
    ids, sizes = np.unique(labels[labels >= 0], return_counts=True)
    expected_nodes = dict(zip(map(int, ids), map(int, sizes)))
    if graph["nodes"] != expected_nodes: raise AssertionError("independent node support area differs")
    contacts = defaultdict(int)
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        hit = (a >= 0) & (b >= 0) & (a != b)
        lo = np.minimum(a[hit], b[hit]); hi = np.maximum(a[hit], b[hit])
        pairs, counts = np.unique(np.stack((lo, hi), axis=1), axis=0, return_counts=True)
        for pair, count in zip(pairs, counts): contacts[tuple(map(int, pair))] += int(count)
    all_pairs = list(combinations(sorted(expected_nodes), 2))
    distances = exact_square_distances(labels, [pair for pair in all_pairs if pair not in contacts])
    expected = {}
    for pair in all_pairs:
        if pair in contacts: expected[pair] = ("C", 0, contacts[pair])
        elif distances[pair] <= 224 ** 2: expected[pair] = ("P", distances[pair], None)
    actual = {(int(e["a"]), int(e["b"])): (e["relation"], int(e["distance_sq"]), e["length_px"]) for e in graph["edges"]}
    if expected != actual: raise AssertionError(f"independent complete unit-square graph differs: expected={expected}, actual={actual}")
    return {"status": "passed", "positive_nodes": len(expected_nodes), "all_pairs_checked": len(all_pairs),
            "C_pairs": len(contacts), "P_pairs": sum(e[0] == "P" for e in expected.values()),
            "direct_unit_boundary_and_integer_square_vertex_distance": True,
            "distance_method_independent_of_production_rectangle_search": True}


def _normalize_graph(graph):
    graph["nodes"] = {int(k): int(v) for k, v in graph["nodes"].items()}
    graph["states"] = {int(k): int(v) for k, v in graph["states"].items()}
    return graph


def diagnose_task(task, windows, result_root):
    """Read the completed L artifacts and write separate diagnostic evidence."""
    from .v16_3l_runtime import write_json
    result_root = Path(result_root)
    diagnostics = None; summaries = []
    for window in windows:
        if window["patient_id"] != task["patient_id"]: continue
        relative = Path(window["window_id"]) / task["arm"] / task["variant"]
        source_dir = result_root / "windows" / relative
        output = result_root / "diagnostics/windows" / relative
        done = output / "complete.json"
        if done.exists():
            summaries.append(_read_json(done)); continue
        if not (source_dir / "complete.json").exists():
            raise FileNotFoundError(f"production local graph has no completion receipt: {source_dir}")
        graph = _normalize_graph(_read_json(source_dir / "graph.json"))
        if graph["task_id"] != task["task_id"] or graph["window_id"] != window["window_id"]:
            raise AssertionError("diagnostic input graph task/window mismatch")
        if graph["completeness"]["status"] != "complete" or graph["completeness"]["unknown_pairs"]:
            raise AssertionError("source diagnosis requires known complete local graph")
        labels = np.load(source_dir / "parent_labels.npy", allow_pickle=False)
        patches = np.load(source_dir / "patch_labels.npy", allow_pickle=False)
        occurrences = pd.read_parquet(source_dir / "occurrences.parquet")
        if diagnostics is None: diagnostics = SourceDiagnostics(task)
        box = tuple(int(window[key]) for key in ("x0_px", "y0_px", "x1_px", "y1_px"))
        annotated = diagnostics.annotate_window(labels, patches, box, graph)
        # Source tables/raster remain factorized by node/window, not copied per occurrence.
        output.mkdir(parents=True, exist_ok=True)
        np.save(output / "source_labels.npy", annotated["source_labels"], allow_pickle=False)
        write_json(output / "source_metadata.json", {"source_scope": annotated["source_scope"],
                   "sources": annotated["source_metadata"], "identity_limit": annotated["source_identity_limit"],
                   "task_id": task["task_id"], "window_id": window["window_id"]})
        write_json(output / "patch_metadata.json", annotated["patch_metadata"])
        write_json(output / "edges.json", {"task_id": task["task_id"], "window_id": window["window_id"],
                   "source_scope": annotated["source_scope"], "edges": graph["edges"],
                   "production_graph_source": str(source_dir / "graph.json"),
                   "production_graph_modified": False, "support_or_nodes_filtered": False})
        edge_lookup = {e["edge_key"]: e for e in graph["edges"]}
        incidence_rows = []
        for row in occurrences[occurrences.node_count.eq(3)].itertuples(index=False):
            keys = json.loads(row.edge_keys_json)
            incident = motif_incident_sources(json.loads(row.parent_ids_json), [edge_lookup[k] for k in keys])
            incidence_rows.append({"occurrence_key": row.occurrence_key, "type_key": row.type_key,
                "view": row.view, "shape": row.shape, "parent_ids_json": row.parent_ids_json,
                "source_scope": annotated["source_scope"], "node_count": 3,
                "nodes_with_disjoint_representative_sources": incident["nodes_with_disjoint_representative_sources"],
                "any_disjoint_representative_sources": incident["nodes_with_disjoint_representative_sources"] > 0,
                "incident_json": json.dumps(incident, separators=(",", ":"))})
        incidence = pd.DataFrame(incidence_rows, columns=["occurrence_key", "type_key", "view", "shape", "parent_ids_json",
                    "source_scope", "node_count", "nodes_with_disjoint_representative_sources", "any_disjoint_representative_sources", "incident_json"])
        incidence.to_parquet(output / "motif_incident.parquet", index=False)
        row = {"status": "complete", "task_id": task["task_id"], "patient_id": task["patient_id"],
            "arm": task["arm"], "variant": task["variant"], "kind": task["kind"], "window_id": window["window_id"],
            "source_scope": annotated["source_scope"], "source_components_in_window": len(annotated["source_metadata"]),
            "source_raster_ref": str(output / "source_labels.npy"), "edges_ref": str(output / "edges.json"),
            "source_metadata_ref": str(output / "source_metadata.json"), "patch_metadata_ref": str(output / "patch_metadata.json"),
            "motif_incident_ref": str(output / "motif_incident.parquet"), **annotated["summary"],
            "three_node_occurrences": len(incidence),
            "three_node_occurrences_with_disjoint_representative_sources": int(incidence.any_disjoint_representative_sources.sum()) if len(incidence) else 0,
            "baseline_all_P_singleton_ablation_completed": task["kind"] == "baseline",
            "C_edges_singleton_ablation_run": False, "shift_global_singleton_ablation_run": False,
            "global_WSI_CCL_run": False, "production_files_modified": False,
            "interpretation": annotated["source_identity_limit"]}
        write_json(done, row); summaries.append(row)
        print(json.dumps({"diagnostic_window_complete": window["window_id"], "task": task["task_id"],
                          "edges": len(graph["edges"]), "three_node_occurrences": len(incidence)}), flush=True)
    return summaries


def summarize_diagnostics(result_root, tasks, windows):
    """Aggregate diagnostic records; retain denominators and source scopes."""
    from .v16_3l_runtime import write_json
    result_root = Path(result_root); summaries = []; edge_rows = []; incidence_rows = []
    for task in tasks:
        for window in windows:
            if task["patient_id"] != window["patient_id"]: continue
            directory = result_root / "diagnostics/windows" / window["window_id"] / task["arm"] / task["variant"]
            summary = _read_json(directory / "complete.json"); summaries.append(summary)
            source_meta = _read_json(directory / "source_metadata.json")["sources"] if task["kind"] == "baseline" else None
            for edge in _read_json(directory / "edges.json")["edges"]:
                diag = edge["source_diagnostic"]; ab = diag.get("without_global_singletons", {})
                closest_singleton = (any(source_meta[str(i)]["global_single_pixel"] for ss in diag["all_closest_source_ids"].values() for i in ss)
                                     if task["kind"] == "baseline" and edge["relation"] == "P" else None)
                edge_rows.append({"task_id": task["task_id"], "patient_id": task["patient_id"], "kind": task["kind"],
                    "arm": task["arm"], "variant": task["variant"], "window_id": window["window_id"],
                    "edge_key": edge["edge_key"], "a": edge["a"], "b": edge["b"], "relation": edge["relation"],
                    "source_scope": diag["source_scope"], "length_px": edge["length_px"], "distance_sq_px": edge["distance_sq"],
                    "representative_involves_global_single_pixel": diag["representative_involves_global_single_pixel"],
                    "any_closest_witness_involves_global_single_pixel": closest_singleton,
                    "without_singleton_relation": ab.get("relation"), "without_singleton_distance_sq_px": ab.get("distance_sq_px"),
                    "singleton_dependent_P_existence": ab.get("depends_on_singletons_for_P_existence"),
                    "singleton_nearest_distance_changed": ab.get("nearest_distance_changed"), "source_ref": str(directory / "edges.json")})
            inc = pd.read_parquet(directory / "motif_incident.parquet")
            for (view, shape), group in inc.groupby(["view", "shape"], sort=True):
                incidence_rows.append({"patient_id": task["patient_id"], "kind": task["kind"], "arm": task["arm"],
                    "variant": task["variant"], "window_id": window["window_id"], "source_scope": summary["source_scope"],
                    "view": view, "shape": shape, "three_node_occurrences": len(group),
                    "occurrences_with_disjoint_representative_sources": int(group.any_disjoint_representative_sources.sum()),
                    "nodes_with_disjoint_representative_sources": int(group.nodes_with_disjoint_representative_sources.sum())})
    output = result_root / "diagnostics"; output.mkdir(parents=True, exist_ok=True)
    windows_frame = pd.DataFrame(summaries); windows_frame.to_csv(output / "window_summary.tsv", sep="\t", index=False)
    edges = pd.DataFrame(edge_rows); edges.to_parquet(output / "edge_diagnostics.parquet", index=False)
    inc = pd.DataFrame(incidence_rows); inc.to_csv(output / "motif_source_by_window_view_shape.tsv", sep="\t", index=False)
    edge_groups = []
    for (kind, arm, relation), group in edges.groupby(["kind", "arm", "relation"], sort=True):
        baseline = kind == "baseline"; proximity = relation == "P"
        edge_groups.append({"kind": kind, "arm": arm, "relation": relation, "edge_observations": len(group),
            "representative_singleton_involved": int(group.representative_involves_global_single_pixel.eq(True).sum()) if baseline else None,
            "any_closest_witness_singleton_involved": int(group.any_closest_witness_involves_global_single_pixel.eq(True).sum()) if baseline and proximity else None,
            "singleton_dependent_P_existence": int(group.singleton_dependent_P_existence.eq(True).sum()) if baseline and proximity else None,
            "singleton_nearest_distance_changed": int(group.singleton_nearest_distance_changed.eq(True).sum()) if baseline and proximity else None,
            "without_singleton_empty_support": int(group.without_singleton_relation.eq("empty_support").sum()) if baseline and proximity else None})
    pd.DataFrame(edge_groups).to_csv(output / "edge_source_summary.tsv", sep="\t", index=False)
    fields = ["kind", "arm", "source_scope", "view", "shape"]
    if len(inc):
        grouped = inc.groupby(fields, sort=True)[["three_node_occurrences", "occurrences_with_disjoint_representative_sources", "nodes_with_disjoint_representative_sources"]].sum().reset_index()
    else: grouped = pd.DataFrame(columns=fields)
    grouped.to_csv(output / "motif_source_summary.tsv", sep="\t", index=False)
    receipt = {"status": "complete", "local_graphs_diagnosed": len(summaries), "edge_observations": len(edges),
        "baseline_graphs_diagnosed": int(windows_frame.kind.eq("baseline").sum()),
        "shift_graphs_diagnosed": int(windows_frame.kind.eq("shift").sum()),
        "three_node_occurrences_diagnosed": int(windows_frame.three_node_occurrences.sum()),
        "edge_source_summary": edge_groups, "motif_source_summary": grouped.to_dict("records"),
        "scope": "all sampled local edges; global singleton removal only on every baseline production P edge; all 3-node occurrence incident witnesses retained",
        "limitations": ["representative witness source difference does not prove all tied witnesses differ",
                        "shift source IDs are clipped fragments; global identity, area and singleton status are NA",
                        "window observations and overlapping views are not independent tissue events or Q",
                        "no C-edge removal experiment, no broader microcomponent ablation, no production filters"],
        "whole_WSI_CCL_run": False, "production_files_modified": False}
    write_json(output / "complete.json", receipt)
    return receipt


def baseline_K_comparison(tasks, windows, manifest_root, result_root):
    """Only selected K window rows and existing small observation receipts.

No K edges, enormous occurrence parquet, or loci are read or enumerated.
"""
    import math
    import sqlite3
    from .v16_3l_runtime import write_json
    manifest_root = Path(manifest_root); result_root = Path(result_root)
    rows = []; connections = {}; db_ordinals = {}
    try:
        for task in tasks:
            if task["kind"] != "baseline": continue
            snapshots = pd.read_csv(manifest_root / f"baseline_K_windows_{task['patient_id']}_{task['arm']}.tsv", sep="\t", keep_default_na=False)
            # These are small physical-window index tables, not observations.
            compact = Path(task.get("k_output_dir", task["output_dir"])) / "compact"
            ordinal_path = compact / "windows.parquet"
            ordinals = None
            if ordinal_path.exists():
                ordinals = pd.read_parquet(ordinal_path, columns=["window_ordinal", "window_id", "i", "j"])
                if ordinals.window_id.duplicated().any(): raise AssertionError("K compact window IDs duplicated")
                ordinals = ordinals.set_index("window_id")
            for window in windows:
                if window["patient_id"] != task["patient_id"]: continue
                match = snapshots[snapshots.i.eq(window["i"]) & snapshots.j.eq(window["j"])]
                if len(match) != 1: raise AssertionError("selected K snapshot window is not unique")
                record = match.iloc[0]; completeness = json.loads(record.completeness_json)
                if record.status != "complete" or completeness["unknown_pairs"]:
                    raise AssertionError("selected baseline K graph is not complete")
                db = str(record.source_db)
                if db not in connections: connections[db] = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                conn = connections[db]
                # Indexed WHERE on window_id counts only this selected window.
                n = int(conn.execute("SELECT count(*) FROM window_nodes WHERE window_id=? AND area_px>0", (str(record.window_id),)).fetchone()[0])
                if n * (n - 1) // 2 != completeness["node_pairs"]:
                    raise AssertionError("K selected node count disagrees with locked completeness receipt")
                p = int(completeness["distance_candidates"] - completeness["exact_distance_excluded"])
                c = int(completeness["C"])
                if p < 0 or c + p > completeness["node_pairs"]:
                    raise AssertionError("K selected completeness counts inconsistent")
                ldir = result_root / "windows" / window["window_id"] / task["arm"] / "original"
                lgraph = _read_json(ldir / "graph.json"); locc = pd.read_parquet(ldir / "occurrences.parquet", columns=["view", "node_count", "shape"])
                receipt = None; receipt_path = None
                ordinal = None
                if ordinals is not None and str(record.window_id) in ordinals.index:
                    ordinal = int(ordinals.loc[str(record.window_id), "window_ordinal"])
                elif db == str(Path(task.get("k_output_dir", task["output_dir"])) / "graph.sqlite"):
                    # AB parallel observe_shard wrote receipts without publishing
                    # compact/windows.parquet; its ordinal is ORDER BY i,j in
                    # the complete graph's tiny windows table.
                    if db not in db_ordinals:
                        db_ordinals[db] = {str(row[0]): i for i, row in enumerate(conn.execute("SELECT window_id FROM windows ORDER BY i,j"))}
                    ordinal = db_ordinals[db].get(str(record.window_id))
                if ordinal is not None:
                    receipt_path = compact / "observations" / f"w{ordinal:07d}.json"
                    if receipt_path.exists():
                        receipt = _read_json(receipt_path)
                        if receipt["window_id"] != str(record.window_id) or int(receipt["window_ordinal"]) != ordinal:
                            raise AssertionError("K observation receipt window identity mismatch")
                        if int(receipt["observations"]) != sum(map(int, receipt["view_counts"].values())):
                            raise AssertionError("K compact receipt total/view counts inconsistent")
                row = {"patient_id": task["patient_id"], "arm": task["arm"], "window_id": window["window_id"],
                    "stratum": window["stratum"], "K_window_id": str(record.window_id), "K_graph_source": db,
                    "K_graph_nodes": n, "K_graph_node_pairs": int(completeness["node_pairs"]), "K_C": c, "K_P": p,
                    "K_window_motif_observations": None if receipt is None else int(receipt["observations"]),
                    "K_observation_receipt_status": "NA_no_existing_selected_window_receipt" if receipt is None else "existing_small_receipt_read_only",
                    "K_observation_receipt_source": str(receipt_path) if receipt is not None else None,
                    "L_graph_nodes": len(lgraph["nodes"]), "L_C": sum(e["relation"] == "C" for e in lgraph["edges"]),
                    "L_P": sum(e["relation"] == "P" for e in lgraph["edges"]), "L_window_motif_observations": len(locc),
                    "K_observation_instances_read": False, "K_new_enumeration_run": False}
                for index, view in enumerate(("contact_only", "proximity_only", "typed_union")):
                    row[f"K_{view}_observations"] = None if receipt is None else int(receipt["view_counts"].get(str(index), 0))
                    row[f"L_{view}_observations"] = int(locc.view.eq(view).sum())
                rows.append(row)
    finally:
        for conn in connections.values(): conn.close()
    output = result_root / "diagnostics"; output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows); frame.to_csv(output / "baseline_comparison_72.tsv", sep="\t", index=False)
    summary = {"status": "complete", "selected_baseline_windows": len(frame),
        "K_existing_small_observation_receipts": int(frame.K_window_motif_observations.notna().sum()),
        "K_observation_count_unknown_windows": int(frame.K_window_motif_observations.isna().sum()),
        "K_selected_node_observations": int(frame.K_graph_nodes.sum()), "L_selected_node_observations": int(frame.L_graph_nodes.sum()),
        "K_C": int(frame.K_C.sum()), "K_P": int(frame.K_P.sum()), "L_C": int(frame.L_C.sum()), "L_P": int(frame.L_P.sum()),
        "selected_L_motif_observations": int(frame.L_window_motif_observations.sum()),
        "known_selected_K_motif_observations": int(frame.K_window_motif_observations.sum()),
        "K_instances_or_loci_read": False, "K_new_enumeration_run": False,
        "interpretation": "L is a new graph definition rebuilt from all parent support, not a lossless compression of K motif counts; merged self-relations, local C priority and induced topology change. Count reductions do not demonstrate tissue validity or Q."}
    write_json(output / "baseline_comparison_summary.json", summary)
    return summary
