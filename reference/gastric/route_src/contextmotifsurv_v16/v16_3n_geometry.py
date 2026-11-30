"""N namespace adapter of the frozen L exact local graph implementation.

This module only reads requested windows from existing packed D and parent
tables.  It has no full-WSI CCL, fit, assignment, graph runner or locus path.
Coordinates are absolute integer 0.5 um square coordinates; -1 denotes no D.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

from .v16_3.spatial import PackedSupport
from .v16_3k.graph import rectangles_by_region, contact_segments, junction_events, rect_witness

CONTRACT = "v16_3n_fixed_metric_patch_center_adaptation_v1"
VIEWS = ("contact_only", "proximity_only", "typed_union")
OCCURRENCE_COLUMNS = ["occurrence_key", "type_key", "canonical_json", "view", "node_count", "shape",
                      "parent_ids_json", "relation_map_json", "edge_keys_json", "footprint_area_px", "support_ref"]


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def object_key(prefix, value):
    return prefix + hashlib.sha256(json_text(value).encode()).hexdigest()


class ParentSupport:
    """Query true D only; global parent identity is never recomputed or cropped."""

    def __init__(self, task):
        self.task = dict(task)
        self.support = PackedSupport.open(task["acquisition_dir"])
        self.frame = pd.read_parquet(task["parent_patch_mapping"])
        self.regions = pd.read_parquet(Path(task["parent_region_dir"]) / "regions.parquet")
        self.origin = self.support.origin
        exact_origin = np.asarray(self.origin) * 2
        if not np.array_equal(exact_origin, exact_origin.astype(np.int64)):
            raise ValueError("origin must lie on the exact 0.5 um lattice")
        self.origin_px = tuple(map(int, exact_origin))
        self.shape = self.support.shape
        needed = ["patch_index", "patch_id", "global_grid_row", "global_grid_column", "region_id", "final_global_state"]
        if any(col not in self.frame for col in needed):
            raise ValueError("parent patch schema incomplete")
        if any(self.frame[col].duplicated().any() for col in ("patch_index", "patch_id")) or self.frame[["global_grid_row", "global_grid_column"]].duplicated().any():
            raise ValueError("duplicate parent patch identity")
        if self.regions.region_id.duplicated().any():
            raise ValueError("duplicate parent identity")
        self.states = {int(r.region_id): int(r.final_global_state) for r in self.regions.itertuples(index=False)}
        if not all(0 <= state < 20 for state in self.states.values()):
            raise ValueError("frozen G20 S labels required")
        self.lookup = {}
        for row in self.frame.itertuples(index=False):
            rid = int(row.region_id)
            if self.states.get(rid) != int(row.final_global_state):
                raise ValueError("parent mapping and state table disagree")
            self.lookup[(int(row.global_grid_row), int(row.global_grid_column))] = (rid, int(row.patch_index))
        self.node_keys = {rid: object_key("parent_", [CONTRACT, task["task_id"], rid]) for rid in self.states}

    def read_window(self, box_px):
        """Return parent and patch arrays for one absolute half-open rectangle."""
        x0, y0, x1, y1 = map(int, box_px)
        if x1 < x0 or y1 < y0:
            raise ValueError("negative window extent")
        ox, oy = self.origin_px
        rx0, ry0, rx1, ry1 = x0 - ox, y0 - oy, x1 - ox, y1 - oy
        mask = self.support.read(ry0, ry1, rx0, rx1)
        labels = np.full(mask.shape, -1, np.int32)
        patch_labels = np.full(mask.shape, -1, np.int32)
        if x0 == x1 or y0 == y1:
            return labels, patch_labels
        intersecting_patches = 0
        for rr in range(ry0 // 224, (ry1 - 1) // 224 + 1):
            for cc in range(rx0 // 224, (rx1 - 1) // 224 + 1):
                record = self.lookup.get((rr, cc))
                if record is None:
                    continue
                ya, yb = max(ry0, rr * 224), min(ry1, (rr + 1) * 224)
                xa, xb = max(rx0, cc * 224), min(rx1, (cc + 1) * 224)
                if ya >= yb or xa >= xb:
                    continue
                intersecting_patches += 1
                sl = np.s_[ya - ry0:yb - ry0, xa - rx0:xb - rx0]
                labels[sl][mask[sl]] = record[0]
                patch_labels[sl][mask[sl]] = record[1]
        if np.any(mask != (labels >= 0)):
            raise ValueError("true D lacks a qualified parent patch mapping")
        if (x1 - x0, y1 - y0) == (896, 896):
            if intersecting_patches > 25 or len(np.unique(labels[labels >= 0])) > 25:
                raise ValueError("448 um window violates the 25 patch/parent geometry bound")
        return labels, patch_labels

    def read_global(self, y0, y1, x0, x1):
        return self.read_window((x0, y0, x1, y1))[0]


def _nearest_complete_families(a, b, threshold, tree=None):
    """Exact integer minimum and all minimizing rectangle-pair families.

    GEOS supplies a candidate bound only.  A second conservative integer
    envelope search collects *all* ties, with exact integer square distances.
    A family stores closed rectangles, including any continuous endpoint ties.
    """
    if tree is None:
        tree = STRtree(shapely.box(b[:, 0], b[:, 1], b[:, 2], b[:, 3]))
    candidates = tree.query_nearest(shapely.box(a[:, 0], a[:, 1], a[:, 2], a[:, 3]),
                                    max_distance=float(threshold), all_matches=True)
    if candidates.size == 0:
        return None
    best = None
    for ai, bi in candidates.T:
        d, _, _ = rect_witness(a[ai], b[bi])
        if d <= threshold * threshold and (best is None or d < best):
            best = d
    if best is None:
        return None
    radius = math.isqrt(best)
    radius += radius * radius < best
    families = []
    for start in range(0, len(a), 64):
        aa = a[start:start + 64]
        broad = tree.query(shapely.box(aa[:, 0] - radius, aa[:, 1] - radius,
                                      aa[:, 2] + radius, aa[:, 3] + radius))
        for ai, bi in broad.T:
            left, right = aa[ai], b[bi]
            d, w, continuum = rect_witness(left, right)
            if d < best:
                # Should a spatial library return a non-minimal candidate,
                # strict integer geometry remains the deciding computation.
                best, families = d, []
            if d == best:
                families.append({"a_rect": list(map(int, left)), "b_rect": list(map(int, right)),
                                 "endpoints_px": list(w), "tie_continuum": bool(continuum)})
    families.sort(key=lambda f: (f["endpoints_px"], f["a_rect"], f["b_rect"]))
    if not families:
        raise AssertionError("the conservative all-tie query lost the known minimum")
    witness = tuple(families[0]["endpoints_px"])
    tie = any(f["tie_continuum"] or tuple(f["endpoints_px"]) != witness for f in families)
    return best, witness, tie, families


def bridge_attributes(w, labels, box, states, a, b):
    """Piecewise bridge attribution to every incident closed D square.

    An internal grid-line bridge is attributed to both sides; an outside-D
    interval means no incident in-window support, rather than arbitrary floor
    ownership.  This is a geometric annotation, never filled footprint.
    """
    x0, y0, _, _ = box
    ax, ay, bx, by = w
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    result = {"D_complement_length_px": 0., "third_region_length_px": 0., "third_region_states": {},
              "multiple_incident_owner_length_px": 0., "QC_length_px": None, "missing_data_length_px": None,
              "source_attribution_status": "all_incident_in_window_closed_D_squares; complement_not_classified",
              "applies_to": "representative_bridge_only"}
    if not length:
        return result
    cuts = {0., 1.}
    if dx:
        cuts.update((x - ax) / dx for x in range(min(ax, bx) + 1, max(ax, bx)))
    if dy:
        cuts.update((y - ay) / dy for y in range(min(ay, by) + 1, max(ay, by)))
    cuts = sorted(cuts)
    for lower, upper in zip(cuts[:-1], cuts[1:]):
        mid = (lower + upper) / 2
        mx, my = ax + dx * mid, ay + dy * mid
        xx = [math.floor(mx)] if dx else [ax - 1, ax]
        yy = [math.floor(my)] if dy else [ay - 1, ay]
        owners = {int(labels[y - y0, x - x0]) for y in yy for x in xx
                  if 0 <= y - y0 < labels.shape[0] and 0 <= x - x0 < labels.shape[1]
                  and labels[y - y0, x - x0] >= 0}
        piece = (upper - lower) * length
        if not owners:
            result["D_complement_length_px"] += piece
        if len(owners) > 1:
            result["multiple_incident_owner_length_px"] += piece
        others = owners - {a, b}
        if others:
            result["third_region_length_px"] += piece
            for state in {int(states[rid]) for rid in others}:
                key = str(state)
                result["third_region_states"][key] = result["third_region_states"].get(key, 0.) + piece
    return result


def build_window(pixel_regions, states, box_px, threshold_px=224):
    """Decide every pair using C priority and exact positive-area D closures."""
    labels = np.asarray(pixel_regions, dtype=np.int32)
    box = tuple(map(int, box_px))
    if labels.shape != (box[3] - box[1], box[2] - box[0]):
        raise ValueError("labels do not match the physical half-open box")
    if threshold_px != 224:
        raise ValueError("L freezes the 112 um = 224 pixel P threshold")
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    nodes = {int(r): int(n) for r, n in zip(ids, counts)}
    states = {int(r): int(states[int(r)]) for r in ids}
    segments = contact_segments(labels, box)
    edges = []
    for (a, b), segs in sorted(segments.items()):
        if states[a] == states[b]:
            raise ValueError("same-S parents with real contact must already be one global parent")
        length = sum(abs(s[2] - s[0]) + abs(s[3] - s[1]) for s in segs)
        edges.append({"a": a, "b": b, "relation": "C", "length_px": length, "distance_sq": 0,
                      "witness_json": json_text({"segments_px": segs})})
    rectangles = rectangles_by_region(labels, box) if len(nodes) > 1 else {}
    boxes = {r: (int(v[:, 0].min()), int(v[:, 1].min()), int(v[:, 2].max()), int(v[:, 3].max()))
             for r, v in rectangles.items()}
    trees = {}
    bbox_excluded = exact_excluded = candidates = 0
    for a, b in combinations(sorted(nodes), 2):
        if (a, b) in segments:
            continue
        if rect_witness(boxes[a], boxes[b])[0] > threshold_px * threshold_px:
            bbox_excluded += 1
            continue
        candidates += 1
        if b not in trees:
            v = rectangles[b]
            trees[b] = STRtree(shapely.box(v[:, 0], v[:, 1], v[:, 2], v[:, 3]))
        result = _nearest_complete_families(rectangles[a], rectangles[b], threshold_px, trees[b])
        if result is None:
            exact_excluded += 1
            continue
        distance, w, tie, families = result
        witness = {"endpoints_px": list(w), "tie": bool(tie), "point_touch": distance == 0,
                   "tie_rule": "lexicographic (ax,ay,bx,by); a is lesser parent ID; all minimizing closed-rectangle families retained",
                   "closest_families_px": families,
                   "family_semantics": "each rectangle pair represents its full nearest-point continuum; rectangles use only positive-area in-window D squares",
                   "window_truncated_witness": any(x in (box[0], box[2]) or y in (box[1], box[3]) for x, y in (w[:2], w[2:])),
                   "bridge": bridge_attributes(w, labels, box, states, a, b)}
        edges.append({"a": a, "b": b, "relation": "P", "length_px": None, "distance_sq": distance,
                      "witness_json": json_text(witness)})
    edges.sort(key=lambda edge: (edge["a"], edge["b"]))
    node_pairs = len(nodes) * (len(nodes) - 1) // 2
    if node_pairs != len(edges) + bbox_excluded + exact_excluded:
        raise AssertionError("pair completeness accounting failed")
    return {"status": "complete", "box_px": list(box), "nodes": nodes, "states": states, "edges": edges,
            "junctions": junction_events(labels, box, segments),
            "completeness": {"status": "complete", "node_pairs": node_pairs, "C": len(segments),
                             "P": len(edges) - len(segments), "distance_candidates": candidates,
                             "bbox_excluded": bbox_excluded, "exact_distance_excluded": exact_excluded,
                             "unknown_pairs": 0}}


@lru_cache(maxsize=32768)
def _canonical(states, edge_codes, view, state_schema):
    pairs = tuple(combinations(range(len(states)), 2))
    rel = dict(zip(pairs, edge_codes))
    colors, codes = min((tuple(states[i] for i in order),
                         tuple(rel[tuple(sorted((order[a], order[b])))] for a, b in pairs))
                        for order in permutations(range(len(states))))
    count = sum(bool(code) for code in codes)
    shape = "dyad" if len(states) == 2 else "triangle" if count == 3 else "open_path"
    degree = [sum(bool(code) for pair, code in zip(pairs, codes) if i in pair) for i in range(len(states))]
    roles = ["center" if value == 2 else "endpoint" for value in degree] if shape == "open_path" else [shape + "_vertex"] * len(states)
    payload = {"contract": CONTRACT, "graph_contract": "same_arm_parent_exact_D_C_P_v1",
               "state_schema": state_schema, "view": view, "node_count": len(states), "shape": shape,
               "states": list(colors), "roles": roles, "pair_order": [list(p) for p in pairs],
               "edge_codes": list(codes), "edge_code_dictionary": {"0": "none", "1": "C", "2": "P"},
               "induced_relative_to_view": True}
    return object_key("type_", payload), shape, json_text(payload)


def enumerate_window(graph, state_schema="frozen_seed11_G20_state_index_v1", support_ref="parent_labels.npy"):
    """Exhaustively enumerate every connected induced set; no K observations."""
    if graph["completeness"]["status"] != "complete" or graph["completeness"]["unknown_pairs"]:
        raise ValueError("unknown relations cannot be enumerated as absent")
    nodes = {int(r): int(n) for r, n in graph["nodes"].items()}
    states = {int(r): int(s) for r, s in graph["states"].items()}
    relations = {(int(e["a"]), int(e["b"])): e for e in graph["edges"]}
    task_id, window_id = graph.get("task_id", "synthetic"), graph.get("window_id", "synthetic")
    rows = []
    for view in VIEWS:
        allowed = {"C"} if view == "contact_only" else {"P"} if view == "proximity_only" else {"C", "P"}
        for order in (2, 3):
            for actual in combinations(sorted(nodes), order):
                pairs = tuple(combinations(actual, 2))
                view_relations = [relations[p]["relation"] if p in relations and relations[p]["relation"] in allowed else "none" for p in pairs]
                if sum(rel != "none" for rel in view_relations) < order - 1:
                    continue
                codes = tuple({"none": 0, "C": 1, "P": 2}[rel] for rel in view_relations)
                key, shape, canonical = _canonical(tuple(states[node] for node in actual), codes, view, state_schema)
                edge_keys = [relations[p].get("edge_key", object_key("edge_", [CONTRACT, task_id, window_id, list(p)]))
                             for p, rel in zip(pairs, view_relations) if rel != "none"]
                rows.append({"occurrence_key": object_key("occurrence_", [CONTRACT, task_id, window_id, view, list(actual)]),
                             "type_key": key, "canonical_json": canonical, "view": view, "node_count": order, "shape": shape,
                             "parent_ids_json": json_text(actual),
                             "relation_map_json": json_text([[a, b, rel] for (a, b), rel in zip(pairs, view_relations)]),
                             "edge_keys_json": json_text(edge_keys), "footprint_area_px": sum(nodes[r] for r in actual),
                             "support_ref": support_ref})
    return pd.DataFrame(rows, columns=OCCURRENCE_COLUMNS)


def build(task, window, support=None):
    """Main bounded API: (graph, parent_labels, patch_labels, occurrences)."""
    support = support or ParentSupport(task)
    box = tuple(int(window[key]) for key in ("x0_px", "y0_px", "x1_px", "y1_px"))
    labels, patches = support.read_window(box)
    graph = build_window(labels, support.states, box)
    state_schema = str(task.get("dictionary_id", "frozen_seed11_G20_state_index_v1")) + "|" + str(task.get("state_assignment_id", "unspecified_assignment"))
    graph.update({"contract": CONTRACT, "task_id": str(task["task_id"]), "window_id": str(window["window_id"]),
                  "patient_id": str(task["patient_id"]), "arm": str(task["arm"]), "variant": str(task["variant"]),
                  "dictionary_id": task.get("dictionary_id"), "state_assignment_id": task.get("state_assignment_id"),
                  "state_schema": state_schema,
                  "i": int(window["i"]), "j": int(window["j"]),
                  "node_keys": {r: support.node_keys[r] for r in graph["nodes"]},
                  "support_ref": "parent_labels.npy", "patch_support_ref": "patch_labels.npy",
                  "support_area_px": int(np.count_nonzero(labels >= 0)),
                  "intersecting_positive_D_patches": int(len(np.unique(patches[patches >= 0]))),
                  "all_subset_upper_bound": 3 * (math.comb(len(graph["nodes"]), 2) + math.comb(len(graph["nodes"]), 3))})
    for edge in graph["edges"]:
        edge["edge_key"] = object_key("edge_", [CONTRACT, task["task_id"], window["window_id"], edge["a"], edge["b"]])
    occurrences = enumerate_window(graph, state_schema)
    graph["occurrences"] = int(len(occurrences))
    if len(occurrences) > graph["all_subset_upper_bound"]:
        raise AssertionError("exhaustive induced enumeration exceeds the exact combinatorial bound")
    return graph, labels, patches, occurrences


class LocalMembership:
    """Exact factorized multi-membership query; queries create no opportunities."""

    def __init__(self, labels, occurrences):
        self.labels = labels
        self.occurrences = occurrences.set_index("occurrence_key", drop=False)
        self.by_parent = defaultdict(set)
        for row in occurrences.itertuples(index=False):
            for parent in json.loads(row.parent_ids_json):
                self.by_parent[int(parent)].add(row.occurrence_key)

    def at_square(self, y, x):
        return frozenset(self.by_parent.get(int(self.labels[y, x]), ()))

    def footprint(self, occurrence_key):
        return np.isin(self.labels, json.loads(self.occurrences.loc[occurrence_key, "parent_ids_json"]))
