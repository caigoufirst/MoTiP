"""Bounded L window comparisons and a cache-only, source-traceable atlas.

No K runner, locus catalogue, WSI reader, or global support constructor is used.
The comparisons use the exact physical 0.5 um window raster.  Parent-pair
overlap is a sufficient factorization because each occurrence footprint is the
union of all of its participating parents' D inside this one fixed window.
Overlapping windows are retained separately; summaries are window means, never
an estimate of independent tissue exposure or a full-WSI stability rate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .v16_3l_runtime import RESULT, MANIFEST, now, write_json

VIEWS = ("contact_only", "proximity_only", "typed_union")
FAMILIES = tuple((view, order) for view in VIEWS for order in (2, 3))
CATEGORIES = ("only_same", "same_plus_other", "only_other", "neither", "lost_D", "input_unknown")
COLORS = ("#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5")
PALETTE = np.array([tuple(bytes.fromhex(color[1:])) for color in COLORS], np.uint8)
AGGREGATION = "Unweighted means of the fixed selected-window diagnostics within patient/arm/shift; overlapping windows are not independent exposure and no full-WSI/356-patient rate is estimated."
MEMBERSHIP_INTERPRETATION = "At each baseline-footprint pixel, same means at least one target type intersects the baseline type set in that view/order; other means a target type outside that baseline set. Family only_same need not retain every baseline type or instance. Per-type rows separately retain each type's exact baseline union denominator. Lost D and unknown are separate categories; zero baseline footprints have undefined fractions."
EDGE_INTERPRETATION = "All positive parent-support overlaps define alternatives without a threshold. Any same-colored relation among these alternatives is a descriptive existence result, not a unique instance match or proof that its contact/bridge witness stayed in place. Endpoint overlap areas and all alternatives are saved, including collapse, absent relations, and no overlap."


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rows(value):
    if isinstance(value, (str, Path)):
        return pd.read_csv(value, sep="\t", keep_default_na=False).to_dict("records")
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    return list(value)


def _write_table(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=columns)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, sep="\t", index=False)


def _box(window):
    value = window.get("box_px", window.get("box_px_json"))
    if value is not None:
        if isinstance(value, str):
            value = json.loads(value)
        return tuple(map(int, value))
    keys = ("x0_px", "y0_px", "x1_px", "y1_px") if "x0_px" in window else ("x0", "y0", "x1", "y1")
    return tuple(int(window[key]) for key in keys)


def window_directory(window_id, arm, variant, result=RESULT):
    return Path(result) / "windows" / str(window_id) / str(arm) / str(variant)


def load_window(window, config, result=RESULT):
    """Read only one committed L window; absent inputs stay explicitly unknown."""
    directory = window_directory(window["window_id"], config["arm"], config["variant"], result)
    graph_path = directory / "graph.json"
    common = {"directory": directory, "window_id": str(window["window_id"]),
              "task_id": config.get("task_id", ""), "config": config, "box_px": _box(window)}
    if not graph_path.exists():
        return {**common, "status": "input_unknown", "reason": "graph.json absent", "graph": {},
                "labels": None, "occurrences": [], "nodes": {}, "states": {}, "edges": []}
    graph = json.loads(graph_path.read_text())
    status = graph.get("status", graph.get("completeness", {}).get("status", "input_unknown"))
    if status != "complete":
        return {**common, "status": "input_unknown", "reason": status, "graph": graph,
                "labels": None, "occurrences": [], "nodes": {}, "states": {}, "edges": []}
    if tuple(map(int, graph["box_px"])) != common["box_px"]:
        raise AssertionError("L physical window box changed across configurations")
    labels = np.load(directory / "parent_labels.npy", allow_pickle=False)
    x0, y0, x1, y1 = common["box_px"]
    if labels.shape != (y1-y0, x1-x0) or not np.issubdtype(labels.dtype, np.integer):
        raise AssertionError("L labels do not match their physical raster contract")
    nodes = {int(key): int(value) for key, value in graph["nodes"].items()}
    states = {int(key): int(value) for key, value in graph["states"].items()}
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    if dict(zip(map(int, ids), map(int, counts))) != nodes:
        raise AssertionError("L graph node areas and authoritative D raster disagree")
    occurrences = pd.read_parquet(directory / "occurrences.parquet").to_dict("records")
    seen = set()
    for row in occurrences:
        row["parent_ids"] = list(map(int, json.loads(row["parent_ids_json"])))
        if row["occurrence_key"] in seen:
            raise AssertionError("duplicate local motif occurrence")
        seen.add(row["occurrence_key"])
        if sum(nodes[parent] for parent in row["parent_ids"]) != int(row["footprint_area_px"]):
            raise AssertionError("occurrence footprint is not the exact participating D union")
    return {**common, "status": "complete", "graph": graph, "labels": labels,
            "occurrences": occurrences, "nodes": nodes, "states": states, "edges": graph["edges"]}


def _membership(window):
    """All occurrence IDs and typed memberships per parent, without priority."""
    member = {parent: {family: {"types": set(), "occurrences": []} for family in FAMILIES}
              for parent in window["nodes"]}
    for row in window["occurrences"]:
        family = (row["view"], int(row["node_count"]))
        for parent in row["parent_ids"]:
            member[parent][family]["types"].add(row["type_key"])
            member[parent][family]["occurrences"].append(row["occurrence_key"])
    return member


def _category(baseline_types, target_types):
    same = bool(baseline_types & target_types)
    other = bool(target_types - baseline_types)
    return "same_plus_other" if same and other else "only_same" if same else "only_other" if other else "neither"


def _ratio(a, b):
    return float(a / b) if b else None


def _exact_parent_pairs(baseline, target):
    """All physical overlaps including D loss and D gains, no ID matching."""
    b = baseline["labels"].ravel()
    t = target["labels"].ravel()
    # Dense local coding avoids dependence on magnitude or reuse of parent IDs.
    bids, bi = np.unique(b, return_inverse=True)
    tids, ti = np.unique(t, return_inverse=True)
    n = len(tids)
    histogram = np.bincount(bi * n + ti, minlength=len(bids) * n).reshape(len(bids), n)
    pairs = []
    for i, j in zip(*np.nonzero(histogram)):
        if bids[i] >= 0 or tids[j] >= 0:
            pairs.append((int(bids[i]), int(tids[j]), int(histogram[i, j])))
    return pairs


def query_instance_overlap(comparison_directory, baseline_occurrence, target_occurrence):
    """Exact persisted local footprint overlap; never assign a primary host."""
    directory = Path(comparison_directory)
    memberships = pd.read_parquet(directory / "parent_membership.parquet")
    parents = {"baseline": set(), "target": set()}
    requested = {"baseline": baseline_occurrence, "target": target_occurrence}
    for row in memberships.itertuples(index=False):
        if requested[row.side] in json.loads(row.occurrence_keys_json):
            parents[row.side].add(int(row.parent_id))
    if not all(parents.values()):
        raise KeyError("occurrence not present in this fixed local comparison")
    overlap = pd.read_parquet(directory / "parent_overlap.parquet")
    baseline = overlap.baseline_parent.isin(parents["baseline"])
    target = overlap.target_parent.isin(parents["target"])
    ba = int(overlap.loc[baseline, "area_px"].sum())
    ta = int(overlap.loc[target, "area_px"].sum())
    area = int(overlap.loc[baseline & target, "area_px"].sum())
    return {"baseline_occurrence": baseline_occurrence, "target_occurrence": target_occurrence,
            "overlap_area_px": area, "overlap_area_um2": .25*area,
            "baseline_footprint_area_px": ba, "target_footprint_area_px": ta,
            "baseline_overlap_fraction": _ratio(area, ba), "target_overlap_fraction": _ratio(area, ta),
            "support_IoU": _ratio(area, ba+ta-area), "physical_matching_threshold": None}


def compare_window(baseline, target, metadata, output_dir):
    """Persist a complete, small factorization and exact fixed-denominator rows."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status = "complete" if baseline["status"] == target["status"] == "complete" else "input_unknown"
    summary = {**metadata, "status": status, "baseline_status": baseline["status"],
               "target_status": target["status"], "baseline_footprint_is_fixed": True,
               "physical_pixel_size_um": .5, "pixel_area_um2": .25,
               "no_matching_threshold": True, "primary_context_not_frozen": True,
               "locus_constructed": False, "Q": "not_measured", "scientific_tolerance": None,
               "aggregation_scope": AGGREGATION, "membership_interpretation": MEMBERSHIP_INTERPRETATION,
               "edge_overlap_interpretation": EDGE_INTERPRETATION}
    if baseline["status"] != "complete":
        summary.update(baseline_D_px=None, target_D_px=None, common_D_px=None, families={})
        write_json(output_dir / "summary.json", summary)
        return summary
    bmembers = _membership(baseline)
    tmembers = _membership(target) if target["status"] == "complete" else {}
    if target["status"] == "complete":
        pairs = _exact_parent_pairs(baseline, target)
    else:
        pairs = [(parent, -2, area) for parent, area in baseline["nodes"].items()]
    overlap_rows = []
    mapping, reverse = defaultdict(set), defaultdict(set)
    barea, tarea = baseline["nodes"], target["nodes"]
    for bp, tp, area in pairs:
        bs = baseline["states"].get(bp)
        ts = target["states"].get(tp)
        if bp >= 0 and tp >= 0:
            mapping[bp].add(tp)
            reverse[tp].add(bp)
        overlap_rows.append({"baseline_parent": bp, "target_parent": tp, "area_px": area,
                             "area_um2": .25*area, "baseline_state": bs, "target_state": ts,
                             "baseline_fraction": _ratio(area, barea.get(bp)),
                             "target_fraction": _ratio(area, tarea.get(tp)),
                             "support_IoU": _ratio(area, barea[bp]+tarea[tp]-area) if bp >= 0 and tp >= 0 else None,
                             "status": "input_unknown" if tp == -2 else "lost_D" if tp < 0 else "added_D" if bp < 0 else "positive_overlap"})
    _write_table(output_dir / "parent_overlap.parquet", overlap_rows,
                 ["baseline_parent", "target_parent", "area_px", "area_um2", "baseline_state", "target_state",
                  "baseline_fraction", "target_fraction", "support_IoU", "status"])
    membership_rows = []
    for side, members in (("baseline", bmembers), ("target", tmembers)):
        for parent, families in members.items():
            for (view, order), info in families.items():
                membership_rows.append({"side": side, "parent_id": parent, "view": view, "node_count": order,
                                        "type_keys_json": _json(sorted(info["types"])),
                                        "occurrence_keys_json": _json(sorted(info["occurrences"])),
                                        "occurrence_count": len(info["occurrences"])})
    _write_table(output_dir / "parent_membership.parquet", membership_rows,
                 ["side", "parent_id", "view", "node_count", "type_keys_json", "occurrence_keys_json", "occurrence_count"])
    retention, multiplicity, denominators = Counter(), Counter(), Counter()
    for bp, families in bmembers.items():
        for family, info in families.items():
            if info["types"]:
                denominators[(*family, "__family_union__")] += barea[bp]
                for kind in info["types"]:
                    denominators[(*family, kind)] += barea[bp]
    for bp, tp, area in pairs:
        if bp < 0:
            continue
        for family in FAMILIES:
            binfo = bmembers[bp][family]
            bt = binfo["types"]
            if not bt:
                continue
            tinfo = tmembers[tp][family] if tp >= 0 else {"types": set(), "occurrences": []}
            tt = tinfo["types"]
            special = "input_unknown" if tp == -2 else "lost_D" if tp < 0 else None
            retention[(*family, "__family_union__", special or _category(bt, tt))] += area
            for kind in bt:
                retention[(*family, kind, special or _category({kind}, tt))] += area
            multiplicity[(*family, len(binfo["occurrences"]), len(tinfo["occurrences"]), special or "complete")] += area
    retention_rows = []
    family_summary = {}
    for family in FAMILIES:
        for kind in ["__family_union__"] + sorted(k[2] for k in denominators if k[:2] == family and k[2] != "__family_union__"):
            denominator = int(denominators[(*family, kind)])
            row = {"view": family[0], "node_count": family[1], "baseline_type": kind,
                   "baseline_union_area_px": denominator, "baseline_union_area_um2": .25*denominator}
            for category in CATEGORIES:
                area = int(retention[(*family, kind, category)])
                row[category+"_px"] = area
                row[category+"_fraction"] = _ratio(area, denominator)
            if sum(row[category+"_px"] for category in CATEGORIES) != denominator:
                raise AssertionError("fixed baseline footprint category partition is not exact")
            retention_rows.append(row)
            if kind == "__family_union__":
                family_summary[family[0]+":"+str(family[1])] = row
    _write_table(output_dir / "membership_retention.tsv", retention_rows)
    _write_table(output_dir / "membership_multiplicity.parquet", [
        {"view": key[0], "node_count": key[1], "baseline_instances": key[2], "target_instances": key[3],
         "target_status": key[4], "area_px": area} for key, area in multiplicity.items()],
        ["view", "node_count", "baseline_instances", "target_instances", "target_status", "area_px"])
    # Full states 0..19, including zeros and D changes, preserve the frozen dictionary.
    state_rows = []
    for state in range(20):
        ba = sum(area for parent, area in barea.items() if baseline["states"][parent] == state)
        ta = sum(area for parent, area in tarea.items() if target["states"][parent] == state) if status == "complete" else None
        same = sum(area for bp, tp, area in pairs if bp >= 0 and tp >= 0 and baseline["states"][bp] == target["states"][tp] == state) if status == "complete" else None
        state_rows.append({"state": state, "baseline_area_px": ba, "target_area_px": ta,
                           "same_state_overlap_px": same, "baseline_fraction_retained_same_state": _ratio(same, ba) if same is not None else None,
                           "target_minus_baseline_area_px": ta-ba if ta is not None else None})
    _write_table(output_dir / "state_area.tsv", state_rows)
    # Every positive overlap alternative is retained, with no best-match cutoff.
    edge_lookup = {tuple(sorted((int(edge["a"]), int(edge["b"])))): edge for edge in target["edges"]}
    edge_rows = []
    for edge in baseline["edges"]:
        a, b, relation = int(edge["a"]), int(edge["b"]), edge["relation"]
        candidates = []
        for u in sorted(mapping[a]):
            for v in sorted(mapping[b]):
                target_edge = edge_lookup.get(tuple(sorted((u, v))))
                target_relation = "collapsed_same_parent" if u == v else target_edge["relation"] if target_edge else "none"
                same_states = baseline["states"][a] == target["states"][u] and baseline["states"][b] == target["states"][v]
                candidates.append({"target_for_a": u, "target_for_b": v, "relation": target_relation,
                                   "same_endpoint_states": same_states,
                                   "same_colored_relation": same_states and target_relation == relation,
                                   "target_edge_key": target_edge.get("edge_key") if target_edge else None,
                                   "target_contact_length_px": target_edge.get("length_px") if target_edge else None,
                                   "target_distance_sq_px": target_edge.get("distance_sq") if target_edge else None,
                                   "a_overlap_area_px": next(area for bp, tp, area in pairs if (bp, tp) == (a, u)),
                                   "b_overlap_area_px": next(area for bp, tp, area in pairs if (bp, tp) == (b, v))})
        edge_rows.append({"baseline_a": a, "baseline_b": b, "baseline_relation": relation,
                          "baseline_edge_key": edge.get("edge_key"),
                          "baseline_contact_length_px": edge.get("length_px"),
                          "baseline_distance_sq_px": edge.get("distance_sq"),
                          "baseline_states_json": _json([baseline["states"][a], baseline["states"][b]]),
                          "target_alternatives_json": _json(candidates), "target_alternatives": len(candidates),
                          "with_same_colored_relation_overlap": any(x["same_colored_relation"] for x in candidates) if status == "complete" else None,
                          "target_status": status, "endpoint_no_overlap": status == "complete" and not candidates})
    _write_table(output_dir / "edge_overlap_comparison.parquet", edge_rows,
                 ["baseline_a", "baseline_b", "baseline_relation", "baseline_edge_key", "baseline_contact_length_px", "baseline_distance_sq_px", "baseline_states_json", "target_alternatives_json",
                  "target_alternatives", "with_same_colored_relation_overlap", "target_status", "endpoint_no_overlap"])
    bc = Counter((row["view"], int(row["node_count"]), row["type_key"]) for row in baseline["occurrences"])
    tc = Counter((row["view"], int(row["node_count"]), row["type_key"]) for row in target["occurrences"])
    type_rows = [{"view": key[0], "node_count": key[1], "type_key": key[2], "baseline_occurrences": bc[key],
                  "target_occurrences": tc[key] if status == "complete" else None, "target_status": status}
                 for key in sorted(bc.keys() | tc.keys())]
    _write_table(output_dir / "typed_motif_presence.parquet", type_rows,
                 ["view", "node_count", "type_key", "baseline_occurrences", "target_occurrences", "target_status"])
    for family in FAMILIES:
        bs = {key[2] for key in bc if key[:2] == family}
        ts = {key[2] for key in tc if key[:2] == family}
        family_summary[family[0]+":"+str(family[1])].update(
            baseline_type_count=len(bs), target_type_count=len(ts) if status == "complete" else None,
            shared_type_count=len(bs & ts) if status == "complete" else None,
            type_set_jaccard=_ratio(len(bs & ts), len(bs | ts)) if status == "complete" else None)
    common = sum(area for bp, tp, area in pairs if bp >= 0 and tp >= 0)
    lost = sum(area for bp, tp, area in pairs if bp >= 0 and tp == -1)
    added = sum(area for bp, tp, area in pairs if bp == -1 and tp >= 0)
    base_total, target_total = sum(barea.values()), sum(tarea.values()) if status == "complete" else None
    if status == "complete" and (common+lost != base_total or common+added != target_total):
        raise AssertionError("D support overlap partition does not conserve both configurations")
    same_state = sum(area for bp, tp, area in pairs if bp >= 0 and tp >= 0 and baseline["states"][bp] == target["states"][tp])
    summary.update(baseline_D_px=base_total, target_D_px=target_total,
                   common_D_px=common if status == "complete" else None,
                   lost_D_px=lost if status == "complete" else None, added_D_px=added if status == "complete" else None,
                   common_D_fraction_of_baseline=_ratio(common, base_total) if status == "complete" else None,
                   same_state_overlap_fraction_of_baseline=_ratio(same_state, base_total) if status == "complete" else None,
                   baseline_parents=len(barea), target_parents=len(tarea) if status == "complete" else None,
                   baseline_parents_one_to_many=sum(len(values) > 1 for values in mapping.values()),
                   target_parents_many_to_one=sum(len(values) > 1 for values in reverse.values()),
                   baseline_motif_occurrences=len(baseline["occurrences"]), target_motif_occurrences=len(target["occurrences"]) if status == "complete" else None,
                   baseline_type_count=len(bc), target_type_count=len(tc) if status == "complete" else None,
                   shared_type_count=len(bc.keys() & tc.keys()) if status == "complete" else None,
                   type_set_jaccard=_ratio(len(bc.keys() & tc.keys()), len(bc.keys() | tc.keys())) if status == "complete" else None,
                   baseline_edges=len(edge_rows),
                   baseline_edges_with_same_colored_relation_overlap=sum(bool(row["with_same_colored_relation_overlap"]) for row in edge_rows) if status == "complete" else None,
                   families=family_summary, exact_partition_verified=True,
                   instance_overlap_query="Join parent_overlap positive pairs to each side's parent_membership occurrence lists, and sum area_px by occurrence pair. This gives every positive footprint overlap without a materialized Cartesian product.")
    write_json(output_dir / "summary.json", summary)
    return summary


def run_repeats(configs, windows, result=RESULT):
    """Exactly the locked windows, 2 arms, and the three existing shifts."""
    configs, windows, result = _rows(configs), _rows(windows), Path(result)
    out = result / "repeat"
    summaries = []
    for window in windows:
        patient = window["patient_id"]
        for arm in ("old", "G"):
            panel = [c for c in configs if c["patient_id"] == patient and c["arm"] == arm]
            bases = [c for c in panel if c["kind"] == "baseline"]
            shifts = sorted([c for c in panel if c["kind"] != "baseline"], key=lambda c: c["variant"])
            if len(bases) != 1 or len(shifts) != 3:
                raise AssertionError("repeat requires the frozen one-baseline/three-shift input binding")
            baseline = load_window(window, bases[0], result)
            for config in shifts:
                target = load_window(window, config, result)
                metadata = {"patient_id": patient, "arm": arm, "shift": config["variant"],
                            "window_id": window["window_id"], "box_px": _box(window),
                            "baseline_task_id": bases[0].get("task_id"), "target_task_id": config.get("task_id")}
                summary = compare_window(baseline, target, metadata, out / str(window["window_id"]) / arm / config["variant"])
                summaries.append(summary)
        print(_json({"stage": "repeat", "window_id": window["window_id"], "window_pairs_done": len(summaries)}), flush=True)
    ledger = [{key: value for key, value in row.items() if key not in ("families", "box_px", "instance_overlap_query", "membership_interpretation", "edge_overlap_interpretation")} for row in summaries]
    _write_table(out / "window_comparison_ledger.tsv", ledger)
    unit_rows, family_rows = [], []
    groups = defaultdict(list)
    for row in summaries:
        groups[(row["patient_id"], row["arm"], row["shift"])].append(row)
    for (patient, arm, shift), rows in sorted(groups.items()):
        base = {"patient_id": patient, "arm": arm, "shift": shift, "selected_windows": len(rows),
                "complete_windows": sum(row["status"] == "complete" for row in rows),
                "input_unknown_windows": sum(row["status"] != "complete" for row in rows), "aggregation_scope": AGGREGATION}
        unit = dict(base)
        for metric in ("common_D_fraction_of_baseline", "same_state_overlap_fraction_of_baseline", "type_set_jaccard",
                       "baseline_D_px", "target_D_px", "baseline_parents", "target_parents", "baseline_motif_occurrences", "target_motif_occurrences"):
            values = [row[metric] for row in rows if row.get(metric) is not None]
            unit[metric+"_window_mean"] = float(np.mean(values)) if values else None
            unit[metric+"_defined_windows"] = len(values)
        unit_rows.append(unit)
        for family in FAMILIES:
            name = family[0]+":"+str(family[1])
            available = [row["families"][name] for row in rows if name in row.get("families", {})]
            fr = {**base, "view": family[0], "node_count": family[1],
                  "positive_baseline_footprint_windows": sum(row["baseline_union_area_px"] > 0 for row in available),
                  "zero_baseline_footprint_windows": sum(row["baseline_union_area_px"] == 0 for row in available),
                  "baseline_footprint_unknown_windows": len(rows)-len(available)}
            fr["baseline_union_area_px_window_mean"] = float(np.mean([row["baseline_union_area_px"] for row in available])) if available else None
            for category in CATEGORIES:
                values = [row[category+"_fraction"] for row in available if row[category+"_fraction"] is not None]
                fr[category+"_fraction_window_mean"] = float(np.mean(values)) if values else None
            type_values = [row["type_set_jaccard"] for row in available if row.get("type_set_jaccard") is not None]
            fr["type_set_jaccard_window_mean"] = float(np.mean(type_values)) if type_values else None
            fr["type_set_jaccard_defined_windows"] = len(type_values)
            family_rows.append(fr)
    _write_table(out / "patient_arm_shift_window_means.tsv", unit_rows)
    _write_table(out / "patient_arm_shift_family_window_means.tsv", family_rows)
    receipt = {"status": "complete", "completed_UTC": now(), "selected_physical_positions": len(windows),
               "expected_window_pairs": len(windows)*6, "window_pairs": len(summaries),
               "complete_window_pairs": sum(row["status"] == "complete" for row in summaries),
               "unknown_window_pairs": sum(row["status"] != "complete" for row in summaries),
               "patient_arm_shift_units": len(groups), "independent_patients": len({row["patient_id"] for row in windows}),
               "aggregation_scope": AGGREGATION, "baseline_footprint_fixed": True,
               "membership_interpretation": MEMBERSHIP_INTERPRETATION, "edge_overlap_interpretation": EDGE_INTERPRETATION,
               "all_multiple_memberships_retained": True, "primary_context_not_frozen": True,
               "Q_O_F": "not_measured", "changes_G_historical_80_percent_stop": False}
    if len(summaries) != len(windows)*6 or len(summaries) > 216:
        raise AssertionError("bounded repeat ledger cardinality failed")
    write_json(out / "complete.json", receipt)
    return receipt


def _state_image(window, selected=None):
    labels = window["labels"]
    image = np.full((*labels.shape, 3), 246, np.uint8)
    for parent in window["nodes"]:
        color = PALETTE[window["states"][parent] % 20]
        if selected is not None and parent not in selected:
            color = np.array([213, 216, 220], np.uint8)
        image[labels == parent] = color
    return Image.fromarray(image)


def _representative_order(row):
    """Order the canonical encoding itself; a type digest is only an identity."""
    return (row["canonical_json"], tuple(row["parent_ids"]), row["occurrence_key"])


def _read_rgb_window(window, config, output_path):
    """Seek feature rows only; place them on their registered physical grid."""
    if config["kind"] == "baseline":
        return {"status": "NA_baseline_RGB_not_cached", "WSI_accessed": False,
                "shift_substituted_for_baseline": False, "patches": []}
    acquisition = Path(config["acquisition_dir"])
    rgb_path = acquisition / "valid_rgb.uint8.bin"
    manifest_path = acquisition / "valid_patch_manifest.parquet"
    if not rgb_path.exists() or not manifest_path.exists():
        return {"status": "input_unknown_existing_shift_RGB_missing", "rgb_path": str(rgb_path),
                "manifest_path": str(manifest_path), "WSI_accessed": False, "patches": []}
    frame = pd.read_parquet(manifest_path)
    metadata = json.loads((acquisition / "support_raster.json").read_text())
    ox, oy = map(float, metadata["origin_um"])
    if tuple(metadata["pixel_size_um"]) != (.5, .5):
        raise AssertionError("RGB physical grid pixel size changed")
    if frame.feature_row.duplicated().any() or sorted(map(int, frame.feature_row)) != list(range(len(frame))):
        raise AssertionError("RGB feature_row bijection failed")
    expected = len(frame)*224*224*3
    if rgb_path.stat().st_size != expected:
        raise AssertionError("existing RGB cache bytes do not match feature rows")
    if ox*2 != round(ox*2) or oy*2 != round(oy*2):
        raise AssertionError("physical grid does not align to fixed 0.5 um cells")
    x0, y0, x1, y1 = _box(window)
    px0 = frame.global_grid_column.to_numpy(np.int64)*224 + int(round(ox*2))
    py0 = frame.global_grid_row.to_numpy(np.int64)*224 + int(round(oy*2))
    take = (px0 < x1) & (px0+224 > x0) & (py0 < y1) & (py0+224 > y0)
    selected = frame.loc[take].copy()
    selected["physical_x0_px"] = px0[take]
    selected["physical_y0_px"] = py0[take]
    if len(selected) > 25:
        raise AssertionError("RGB selected more than 25 positive-area patches")
    canvas = np.full((y1-y0, x1-x0, 3), 230, np.uint8)
    coverage = np.zeros(canvas.shape[:2], bool)
    patches = []
    with rgb_path.open("rb") as stream:
        for row in selected.sort_values("feature_row").to_dict("records"):
            feature_row = int(row["feature_row"])
            ax, ay = int(row["physical_x0_px"]), int(row["physical_y0_px"])
            if abs(float(row["center_x_um"])-(ax+112)*.5) > 1e-8 or abs(float(row["center_y_um"])-(ay+112)*.5) > 1e-8:
                raise AssertionError("RGB source center and registered physical grid disagree")
            stream.seek(feature_row*224*224*3)
            raw = stream.read(224*224*3)
            if len(raw) != 224*224*3:
                raise AssertionError("short RGB feature-row read")
            patch = np.frombuffer(raw, np.uint8).reshape(224, 224, 3)
            xa, ya, xb, yb = max(x0, ax), max(y0, ay), min(x1, ax+224), min(y1, ay+224)
            region = np.s_[ya-y0:yb-y0, xa-x0:xb-x0]
            if coverage[region].any():
                raise AssertionError("RGB patch grid overlaps within one acquisition")
            canvas[region] = patch[ya-ay:yb-ay, xa-ax:xb-ax]
            coverage[region] = True
            source = {key: row.get(key) for key in ("patch_id", "feature_row", "global_grid_row", "global_grid_column",
                      "center_x_um", "center_y_um", "core_read_x0_level0_px", "core_read_y0_level0_px",
                      "core_read_width_level0_px", "core_read_height_level0_px", "native_mpp_x", "native_mpp_y",
                      "core_realized_center_error_x_um", "core_realized_center_error_y_um")}
            source.update(byte_offset=feature_row*224*224*3, physical_box_px=[ax, ay, ax+224, ay+224],
                          clip_box_px=[xa, ya, xb, yb])
            patches.append(source)
    Image.fromarray(canvas).save(output_path)
    return {"status": "complete_existing_shift_RGB", "rgb_path": str(rgb_path), "manifest_path": str(manifest_path),
            "support_metadata": str(acquisition / "support_raster.json"), "expected_and_actual_bytes": expected,
            "image_file": Path(output_path).name, "registered_origin_um": [ox, oy], "patches": patches,
            "covered_window_px": int(coverage.sum()), "uncovered_window_px": int((~coverage).sum()),
            "placement": "0.5 um registered physical grid. Original read rounding/native MPP/realized center errors retained per patch; no nonrigid registration or WSI access.",
            "WSI_accessed": False, "pathology_truth": False}


def _witness(edge):
    value = edge.get("witness_json", {})
    return json.loads(value) if isinstance(value, str) else value


def _svg_geometry(window, image_file, svg_id, choices):
    x0, y0, x1, y1 = window["box_px"]
    width, height = x1-x0, y1-y0
    pieces = [f'<svg id="{svg_id}" class="geometry" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
              f'<image class="support" href="{html.escape(image_file)}" width="{width}" height="{height}" style="image-rendering:pixelated"/>']
    for index, edge in enumerate(window["edges"]):
        witness = _witness(edge)
        pieces.append(f'<g class="edge" data-a="{edge["a"]}" data-b="{edge["b"]}" data-relation="{edge["relation"]}"><title>{html.escape(_json(edge))}</title>')
        if edge["relation"] == "C":
            for ax, ay, bx, by in witness["segments_px"]:
                pieces.append(f'<line x1="{ax-x0}" y1="{ay-y0}" x2="{bx-x0}" y2="{by-y0}" stroke="#c60045" stroke-width="2.5"/>')
        else:
            ax, ay, bx, by = witness["endpoints_px"]
            pieces.append(f'<line x1="{ax-x0}" y1="{ay-y0}" x2="{bx-x0}" y2="{by-y0}" stroke="#101820" stroke-width="2.2" stroke-dasharray="7 4"/>')
            for x, y in ((ax, ay), (bx, by)):
                pieces.append(f'<circle cx="{x-x0}" cy="{y-y0}" r="2.6" fill="#101820"/>')
        pieces.append('</g>')
    # Put labels at an actual support pixel nearest the support's mean position.
    for parent in sorted(window["nodes"]):
        yy, xx = np.nonzero(window["labels"] == parent)
        distance = (xx-xx.mean())**2+(yy-yy.mean())**2
        first = int(np.argmin(distance))
        x, y = float(xx[first])+.5, float(yy[first])+.5
        text = f'P{parent}/S{window["states"][parent]}'
        pieces.append(f'<text class="parent-label" x="{x:g}" y="{y:g}" font-size="18" text-anchor="middle" paint-order="stroke" stroke="white" stroke-width="4" fill="#17212b"><title>{html.escape(window["graph"].get("node_keys", {}).get(str(parent), text))}</title>{text}</text>')
    pieces.append('</svg>')
    return "".join(pieces)


STYLE = """body{font:15px/1.45 system-ui,sans-serif;background:#f5f6f8;color:#18232d;margin:24px}a{color:#0957a2}h1{font-size:25px}h2{font-size:20px}.notice{max-width:1100px}.grid{display:grid;grid-template-columns:repeat(2,minmax(450px,1fr));gap:20px}.card{background:white;border:1px solid #cbd2da;border-radius:8px;padding:16px;min-width:0}.geometry{width:100%;max-height:700px;border:1px solid #aaa;background:#f6f6f6}.geometry.zoom{max-height:none;min-width:896px}img.rgb{width:100%;max-width:896px;image-rendering:pixelated}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #d6dbe1;padding:5px;text-align:left;vertical-align:top}code,pre{overflow-wrap:anywhere;white-space:pre-wrap;font-size:12px}select{max-width:100%;padding:5px}.key{font-size:12px;overflow-wrap:anywhere}details{margin:8px 0}.swatch{display:inline-block;width:13px;height:13px;margin-right:3px}.legend{display:flex;flex-wrap:wrap;gap:8px;font-size:12px}.rgb-grid{display:grid;grid-template-columns:repeat(3,minmax(250px,1fr));gap:15px}@media(max-width:1050px){.grid,.rgb-grid{grid-template-columns:1fr}}"""
SCRIPT = """function motifChoice(sel,id){const d=JSON.parse(sel.options[sel.selectedIndex].dataset.choice);const s=document.getElementById(id);s.querySelector('image.support').setAttribute('href',d.image);s.querySelectorAll('.edge').forEach(e=>{const allowed=d.view==='contact_only'?['C']:d.view==='proximity_only'?['P']:['C','P'];e.style.opacity=!d.parents||(d.parents.includes(Number(e.dataset.a))&&d.parents.includes(Number(e.dataset.b))&&allowed.includes(e.dataset.relation))?'1':'.13'});document.getElementById(id+'-key').textContent=d.description;}function zoomGraph(id){document.getElementById(id).classList.toggle('zoom')}"""


def build_atlas(configs, windows, result=RESULT):
    """Render all locked positions and configurations; no image-driven selection."""
    configs, windows, result = _rows(configs), _rows(windows), Path(result)
    out = result / "atlas"
    out.mkdir(parents=True, exist_ok=True)
    all_selections, selections_by_config = [], {}
    # Register deterministic representatives for every slot before any RGB access.
    for window in windows:
        panel = [config for config in configs if config["patient_id"] == window["patient_id"]]
        for config in panel:
            value = load_window(window, config, result)
            chosen = {}
            for family in FAMILIES:
                rows = [row for row in value["occurrences"] if (row["view"], int(row["node_count"])) == family]
                row = min(rows, key=_representative_order) if rows else None
                chosen[family] = row
                all_selections.append({"patient_id": window["patient_id"], "window_id": window["window_id"],
                                       "arm": config["arm"], "variant": config["variant"], "view": family[0], "node_count": family[1],
                                       "status": "selected" if row else "none" if value["status"] == "complete" else "input_unknown",
                                       "type_key": row["type_key"] if row else "", "occurrence_key": row["occurrence_key"] if row else "",
                                       "parent_ids_json": row["parent_ids_json"] if row else "[]"})
            selections_by_config[(window["window_id"], config["arm"], config["variant"])] = chosen
    _write_table(out / "representative_selection.tsv", all_selections)
    write_json(out / "representative_selection_registration.json", {
        "registered_UTC": now(), "RGB_accessed_before_registration": False, "slots": len(all_selections),
        "rule": "Per fixed position/config/view/order, first (canonical_json encoding, actual parent ID tuple, occurrence_key); type digest is an identity, not a sort key. Absent/unknown retained, no aesthetic or stability replacement.",
        "window_manifest_precedes_candidate_and_RGB": True})
    index_rows, rgb_rows, graph_rows = [], [], []
    for ordinal, window in enumerate(windows):
        window_id = str(window["window_id"])
        directory = out / window_id
        directory.mkdir(parents=True, exist_ok=True)
        panel = [config for config in configs if config["patient_id"] == window["patient_id"]]
        panel.sort(key=lambda c: (0 if c["arm"] == "old" else 1, 0 if c["kind"] == "baseline" else 1, c["variant"]))
        body = [f'<h1>{html.escape(window["patient_id"])} · {html.escape(window_id)}</h1><p><a href="../index.html">All 36 positions</a></p>',
                f'<p class="notice">Fixed physical box (0.5 µm cells): {html.escape(str(_box(window)))}. Exact cached D is shown at native pixel resolution; use native size to inspect small islands. Red lines: all real C segments. Dashed black: representative P bridges. Labels are computational parent/S identities.</p>',
                '<p class="notice">Same-S patch-contact parents may contain disconnected D islands. Parent identities are not matched by integer ID between configurations. Baseline RGB is NA. Cached geometry and RGB are technical observations, not pathology truth or Q/O/F measurement.</p>',
                '<div class="legend">'+''.join(f'<span><i class="swatch" style="background:{color}"></i>S{state}</span>' for state, color in enumerate(COLORS))+'</div>',
                '<h2>Existing shift RGB at this physical location</h2><div class="rgb-grid">']
        rgb_configs = {config["variant"]: config for config in panel if config["kind"] != "baseline"}
        for variant, config in sorted(rgb_configs.items()):
            filename = "rgb_"+variant+".png"
            rgb = _read_rgb_window(window, config, directory / filename)
            write_json(directory / ("rgb_"+variant+".json"), rgb)
            rgb_rows.append({"window_id": window_id, "patient_id": window["patient_id"], "variant": variant,
                             "status": rgb["status"], "source_patches": len(rgb["patches"]), "WSI_accessed": False})
            body.append(f'<div><strong>{html.escape(variant)}</strong>')
            if rgb["status"] == "complete_existing_shift_RGB":
                body.append(f'<a href="{filename}"><img class="rgb" src="{filename}" alt="Cached {variant} RGB"/></a>')
            else:
                body.append(f'<p>{html.escape(rgb["status"])}</p>')
            body.append(f'<p><a href="rgb_{html.escape(variant)}.json">Feature rows, source IDs, physical placement and original read errors</a></p></div>')
        body.append('</div><h2>All eight local graph configurations</h2><div class="grid">')
        for config in panel:
            value = load_window(window, config, result)
            stem = config["arm"]+"__"+config["variant"]
            graph_rows.append({"window_id": window_id, "patient_id": window["patient_id"], "arm": config["arm"],
                               "variant": config["variant"], "status": value["status"], "nodes": len(value["nodes"]), "edges": len(value["edges"]), "motif_occurrences": len(value["occurrences"])})
            body.append(f'<section class="card"><h2>{html.escape(config["arm"])} · {html.escape(config["variant"])}</h2>')
            if value["status"] != "complete":
                body.append(f'<p>Input unknown: {html.escape(value.get("reason", ""))}</p></section>')
                continue
            base_image = stem+"__full.png"
            _state_image(value).save(directory / base_image)
            choices = [{"label": "Complete graph / all true D", "image": base_image, "parents": None, "view": "typed_union",
                        "description": f'{len(value["nodes"])} parents; {len(value["edges"])} complete C/P edges; {len(value["occurrences"])} window occurrences.'}]
            chosen = selections_by_config[(window_id, config["arm"], config["variant"])]
            for (view, order), row in chosen.items():
                if row is None:
                    choices.append({"label": f'{view} / {order}: none', "image": base_image, "parents": [], "view": view,
                                    "description": "No connected induced occurrence for this view/order in this complete window."})
                    continue
                filename = stem+"__"+view+"_"+str(order)+".png"
                _state_image(value, set(row["parent_ids"])).save(directory / filename)
                choices.append({"label": f'{view} / {order}: first canonical key', "image": filename, "parents": row["parent_ids"], "view": view,
                                "description": f'{row["type_key"]} | {row["occurrence_key"]} | parents {row["parent_ids"]} | exact footprint {row["footprint_area_px"]} cells ({.25*int(row["footprint_area_px"]):g} µm²) | {row["canonical_json"]}'})
            svg_id = "graph_"+str(ordinal)+"_"+stem
            options = ''.join(f'<option data-choice="{html.escape(_json(choice), quote=True)}">{html.escape(choice["label"])}</option>' for choice in choices)
            body.append(f'<select onchange="motifChoice(this,\'{svg_id}\')">{options}</select> <button onclick="zoomGraph(\'{svg_id}\')">Native size / fit</button>')
            body.append(_svg_geometry(value, base_image, svg_id, choices))
            body.append(f'<p class="key" id="{svg_id}-key">{html.escape(choices[0]["description"])}</p>')
            payload = {"window": dict(window), "config": dict(config), "graph": value["graph"],
                       "selected_representatives": [row for row in chosen.values() if row is not None],
                       "support_source": str(value["directory"] / "parent_labels.npy"),
                       "patch_source": str(value["directory"] / "patch_labels.npy"),
                       "all_occurrences_source": str(value["directory"] / "occurrences.parquet"),
                       "RGB_status": "NA_baseline_RGB_not_cached" if config["kind"] == "baseline" else "existing_shift_RGB_above",
                       "display": "PNG retains all 0.5um cells; browser display scaling may hide small islands. Authoritative geometry is parent_labels.npy and graph.json. No filled gaps, convex hulls or centroid distances used.",
                       "pathology_truth": False, "Q_O_F": "not_measured"}
            diagnostic = result / "diagnostics" / "windows" / window_id / config["arm"] / config["variant"]
            payload["diagnostic_sources"] = {name: str(diagnostic / name) for name in
                                             ("edges.json", "source_labels.npy", "source_metadata.json", "patch_metadata.json", "motif_incident.parquet", "complete.json")}
            write_json(directory / (stem+".json"), payload)
            body.append(f'<p><a href="{html.escape(stem)}.json">Complete graph, selected motifs and authoritative source references</a> · <a href="{base_image}">Native exact-D image</a></p>')
            if (diagnostic / "complete.json").exists():
                edge_ref = html.escape(os.path.relpath(diagnostic / "edges.json", directory))
                motif_ref = html.escape(os.path.relpath(diagnostic / "motif_incident.parquet", directory))
                body.append(f'<p><a href="{edge_ref}">Edge component/patch sources and singleton sensitivity</a> · <a href="{motif_ref}">All three-node incident-fragment diagnostics (Parquet)</a></p>')
            else:
                body.append('<p>Component-source diagnostics: pending in the independent diagnostics directory; source paths retained in the graph JSON.</p>')
            body.append('<details><summary>All local graph nodes</summary><table><tr><th>Parent</th><th>S</th><th>D area µm²</th><th>Source identity</th></tr>')
            for parent, area in sorted(value["nodes"].items()):
                node_key = value["graph"].get("node_keys", {}).get(str(parent), str(parent))
                body.append(f'<tr><td>{parent}</td><td>S{value["states"][parent]}</td><td>{area*.25:g}</td><td class="key">{html.escape(str(node_key))}</td></tr>')
            body.append('</table></details><details><summary>All C/P graph edges and witnesses</summary><table><tr><th>Pair</th><th>Relation</th><th>Length/distance µm</th><th>Witness</th></tr>')
            for edge in value["edges"]:
                measurement = float(edge["length_px"])*.5 if edge["relation"] == "C" else np.sqrt(float(edge["distance_sq"] ))*.5
                body.append(f'<tr><td>{edge["a"]}–{edge["b"]}</td><td>{edge["relation"]}</td><td>{measurement:.6g}</td><td><details><summary>Exact source</summary><pre>{html.escape(_json(edge))}</pre></details></td></tr>')
            body.append('</table></details></section>')
        body.append('</div>')
        content = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(window_id)+'</title><style>'+STYLE+'</style><body>'+''.join(body)+'<script>'+SCRIPT+'</script></body></html>'
        (directory / "index.html").write_text(content)
        index_rows.append({"patient_id": window["patient_id"], "window_id": window_id,
                           "stratum": window.get("stratum", window.get("complexity_stratum", "")),
                           "page": window_id+"/index.html", "configurations": len(panel), "box_px_json": _json(_box(window))})
        print(_json({"stage": "atlas", "window_id": window_id, "positions_done": ordinal+1}), flush=True)
    _write_table(out / "position_index.tsv", index_rows)
    _write_table(out / "graph_render_ledger.tsv", graph_rows)
    _write_table(out / "rgb_render_ledger.tsv", rgb_rows)
    links = ''.join(f'<tr><td>{html.escape(row["patient_id"])}</td><td>{html.escape(str(row["stratum"]))}</td><td><a href="{html.escape(row["page"])}">{html.escape(row["window_id"])}</a></td><td>{row["configurations"]}</td><td>{html.escape(row["box_px_json"])}</td></tr>' for row in index_rows)
    (out / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>L fixed local motif atlas</title><style>'+STYLE+'</style><body><h1>L fixed local tissue motif atlas</h1><p class="notice">All selected positions, both arms and all four configurations. Exact cached D, complete local C/P graphs, deterministic view/order motif representatives and source IDs are available on every page. RGB uses only the three existing shift caches at each location; baseline RGB is NA. This stratified three-patient technical panel does not establish pathology truth, Q/O/F, full-WSI coverage, or stability in all 356 patients.</p><table><tr><th>Patient</th><th>K complexity stratum</th><th>Fixed position</th><th>Configs</th><th>Physical box / 0.5 µm cells</th></tr>'+links+'</table></body></html>')
    receipt = {"status": "complete", "completed_UTC": now(), "positions": len(index_rows), "graph_configurations": len(graph_rows),
               "complete_graph_configurations": sum(row["status"] == "complete" for row in graph_rows),
               "representative_slots": len(all_selections), "selected_representatives": sum(row["status"] == "selected" for row in all_selections),
               "existing_shift_RGB_windows": len(rgb_rows), "complete_existing_shift_RGB_windows": sum(row["status"] == "complete_existing_shift_RGB" for row in rgb_rows),
               "baseline_RGB": "NA_not_cached", "WSI_accessed": False, "pathology_truth": False,
               "selection_rule": "fixed manifest plus first canonical type/parent occurrence per view/order", "entry": str(out / "index.html")}
    if len(index_rows) != len(windows) or len(graph_rows) != len(windows)*8 or len(rgb_rows) != len(windows)*3:
        raise AssertionError("bounded atlas cardinality failed")
    write_json(out / "complete.json", receipt)
    return receipt


def run_repeat_atlas(configs=None, windows=None, result=RESULT):
    configs = MANIFEST / "inputs_24.tsv" if configs is None else configs
    windows = MANIFEST / "windows_36.tsv" if windows is None else windows
    return {"repeat": run_repeats(configs, windows, result), "atlas": build_atlas(configs, windows, result)}


def verify_delivery(configs=None, windows=None, result=RESULT):
    """Verify local links, every partition, and fixed first-slot raster queries."""
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlsplit
    configs = _rows(MANIFEST / "inputs_24.tsv" if configs is None else configs)
    windows = _rows(MANIFEST / "windows_36.tsv" if windows is None else windows)
    result = Path(result)
    out = result / "verification" / "repeat_atlas_delivery"
    out.mkdir(parents=True, exist_ok=True)
    missing, link_count = [], 0
    class Parser(HTMLParser):
        def __init__(self, source):
            super().__init__()
            self.source = source
        def handle_starttag(self, tag, attrs):
            nonlocal link_count
            attrs = dict(attrs)
            references = [attrs[name] for name in ("href", "src") if name in attrs]
            if "data-choice" in attrs:
                references.append(json.loads(attrs["data-choice"])["image"])
            for ref in references:
                url = urlsplit(ref)
                if url.scheme or url.netloc or not url.path:
                    continue
                link_count += 1
                path = (self.source.parent / unquote(url.path)).resolve()
                if not path.exists():
                    missing.append({"source": str(self.source), "reference": ref, "resolved": str(path)})
    pages = sorted((result / "atlas").rglob("*.html"))
    for path in pages:
        Parser(path).feed(path.read_text())
    selections = pd.read_csv(result / "atlas" / "representative_selection.tsv", sep="\t", keep_default_na=False)
    selection_checks = []
    for window in windows:
        for config in configs:
            if config["patient_id"] != window["patient_id"]:
                continue
            value = load_window(window, config, result)
            for family in FAMILIES:
                candidates = [row for row in value["occurrences"] if (row["view"], int(row["node_count"])) == family]
                expected = min(candidates, key=_representative_order)["occurrence_key"] if candidates else ""
                saved = selections[(selections.window_id == window["window_id"]) & (selections.arm == config["arm"]) &
                                   (selections.variant == config["variant"]) & (selections.view == family[0]) & (selections.node_count == family[1])]
                selection_checks.append(len(saved) == 1 and saved.occurrence_key.iloc[0] == expected)
    partitions, family_unions, type_unions = 0, 0, 0
    query_samples = []
    # A fixed first manifest window per patient and arm. If a slot has no motif,
    # retain that zero/absence rather than replacing the selected location.
    first = {}
    for window in windows:
        first.setdefault(window["patient_id"], window)
    for window in windows:
        for arm in ("old", "G"):
            panel = [config for config in configs if config["patient_id"] == window["patient_id"] and config["arm"] == arm]
            base_config = next(config for config in panel if config["kind"] == "baseline")
            baseline = load_window(window, base_config, result)
            bm = _membership(baseline)
            for config in sorted((c for c in panel if c["kind"] != "baseline"), key=lambda c: c["variant"]):
                directory = result / "repeat" / window["window_id"] / arm / config["variant"]
                frame = pd.read_csv(directory / "membership_retention.tsv", sep="\t")
                for row in frame.to_dict("records"):
                    if sum(int(row[category+"_px"]) for category in CATEGORIES) != int(row["baseline_union_area_px"]):
                        raise AssertionError("delivery category conservation failed")
                    family = (row["view"], int(row["node_count"]))
                    parents = [parent for parent, families in bm.items() if families[family]["types"] and
                               (row["baseline_type"] == "__family_union__" or row["baseline_type"] in families[family]["types"])]
                    if sum(baseline["nodes"][parent] for parent in parents) != int(row["baseline_union_area_px"]):
                        raise AssertionError("delivery per-family/type baseline union denominator failed")
                    partitions += 1
                    family_unions += row["baseline_type"] == "__family_union__"
                    type_unions += row["baseline_type"] != "__family_union__"
                if window["window_id"] != first[window["patient_id"]]["window_id"]:
                    continue
                target = load_window(window, config, result)
                row = {"patient_id": window["patient_id"], "window_id": window["window_id"], "arm": arm, "shift": config["variant"]}
                if not baseline["occurrences"] or not target["occurrences"]:
                    row.update(status="no_queryable_occurrence_pair_in_fixed_first_window",
                               baseline_occurrences=len(baseline["occurrences"]), target_occurrences=len(target["occurrences"]))
                else:
                    bo = min(baseline["occurrences"], key=lambda value: value["occurrence_key"])
                    to = min(target["occurrences"], key=lambda value: value["occurrence_key"])
                    queried = query_instance_overlap(directory, bo["occurrence_key"], to["occurrence_key"])
                    direct = int((np.isin(baseline["labels"], bo["parent_ids"]) & np.isin(target["labels"], to["parent_ids"])).sum())
                    if queried["overlap_area_px"] != direct:
                        raise AssertionError("persisted real instance overlap query differs from direct raster")
                    row.update(status="passed", direct_overlap_area_px=direct, **queried)
                query_samples.append(row)
    _write_table(out / "fixed_first_window_instance_queries.tsv", query_samples)
    _write_table(out / "missing_HTML_references.tsv", missing, ["source", "reference", "resolved"])
    receipt = {"status": "complete", "passed": not missing and all(selection_checks), "HTML_pages": len(pages),
               "local_HTML_image_data_choice_and_diagnostic_references": link_count,
               "missing_local_references": len(missing), "representative_slots_rechecked": len(selection_checks),
               "canonical_order_all_exact": all(selection_checks), "category_partitions_rechecked": partitions,
               "family_union_denominators_rechecked": family_unions, "type_union_denominators_rechecked": type_unions,
               "fixed_first_window_instance_query_slots": len(query_samples),
               "real_instance_queries_equal_direct_raster": sum(row["status"] == "passed" for row in query_samples),
               "query_slots_with_no_occurrence_pair": sum(row["status"] != "passed" for row in query_samples),
               "visual_review": "not_performed_by_this_verifier; primary agent separately reviews representative images",
               "baseline_RGB": "NA", "new_WSI_reads": 0}
    write_json(out / "verification.json", receipt)
    if not receipt["passed"]:
        raise AssertionError(receipt)
    return receipt


def targeted_verification(output_dir=None):
    """Independent tiny raster oracle for union, membership and D-loss semantics."""
    import tempfile
    directory = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="v16_3l_repeat_verify_"))
    b = np.array([[0, 0, 1, 1], [2, 2, 1, -1]], np.int32)
    t = np.array([[8, 9, 9, -1], [7, 7, 8, 8]], np.int32)
    def fixture(labels, states, occurrences):
        ids, counts = np.unique(labels[labels >= 0], return_counts=True)
        return {"status": "complete", "labels": labels, "nodes": dict(zip(map(int, ids), map(int, counts))),
                "states": states, "occurrences": occurrences, "edges": []}
    def occurrence(key, kind, parents):
        return {"occurrence_key": key, "type_key": kind, "view": "typed_union", "node_count": 2,
                "parent_ids": parents}
    baseline = fixture(b, {0: 1, 1: 2, 2: 3}, [occurrence("b1", "X", [0, 1]), occurrence("b2", "X", [1, 2]), occurrence("b3", "Y", [0, 2])])
    target = fixture(t, {7: 3, 8: 2, 9: 1}, [occurrence("t1", "X", [8, 9]), occurrence("t2", "Z", [7, 9])])
    summary = compare_window(baseline, target, {"window_id": "synthetic"}, directory / "complete")
    bm, tm = _membership(baseline), _membership(target)
    direct = Counter()
    for row in range(b.shape[0]):
        for col in range(b.shape[1]):
            bp, tp = int(b[row, col]), int(t[row, col])
            if bp < 0:
                continue
            bt = bm[bp][("typed_union", 2)]["types"]
            tt = tm[tp][("typed_union", 2)]["types"] if tp >= 0 else set()
            direct["lost_D" if tp < 0 else _category(bt, tt)] += 1
    got = summary["families"]["typed_union:2"]
    checks = {"all_multimemberships_count_baseline_union_once": got["baseline_union_area_px"] == 7,
              "factorized_categories_equal_independent_pixel_loop": all(got[key+"_px"] == direct[key] for key in CATEGORIES),
              "lost_D_separate_from_neither": got["lost_D_px"] == 1,
              "one_to_many_retained": summary["baseline_parents_one_to_many"] == 2,
              "many_to_one_retained": summary["target_parents_many_to_one"] == 2,
              "baseline_parent_zero_is_valid": summary["baseline_D_px"] == 7,
              "target_added_D_not_baseline_denominator": summary["added_D_px"] == 1}
    unknown = {**target, "status": "input_unknown", "labels": None, "nodes": {}, "states": {}, "occurrences": []}
    missing = compare_window(baseline, unknown, {"window_id": "synthetic_unknown"}, directory / "unknown")
    checks["input_unknown_never_becomes_none_or_lost_D"] = missing["families"]["typed_union:2"]["input_unknown_px"] == 7 and missing["lost_D_px"] is None
    checks["type_specific_unions_preserve_overlapping_instances"] = int(pd.read_csv(directory / "complete" / "membership_retention.tsv", sep="\t").query("baseline_type == 'X'").baseline_union_area_px.iloc[0]) == 7
    checks["same_plus_other_preserved"] = got["same_plus_other_px"] == 2
    empty_target = fixture(np.full(b.shape, -1, np.int32), {}, [])
    empty = compare_window(baseline, empty_target, {"window_id": "synthetic_empty"}, directory / "empty")
    checks["known_empty_target_is_lost_D_not_unknown"] = empty["families"]["typed_union:2"]["lost_D_px"] == 7 and empty["status"] == "complete"
    no_motif_target = fixture(t, target["states"], [])
    none = compare_window(baseline, no_motif_target, {"window_id": "synthetic_no_motif"}, directory / "no_motif")
    checks["known_D_without_motif_is_neither"] = none["families"]["typed_union:2"]["neither_px"] == 6
    empty_baseline = fixture(np.full(b.shape, -1, np.int32), {}, [])
    zero = compare_window(empty_baseline, target, {"window_id": "synthetic_zero"}, directory / "zero")
    checks["zero_baseline_denominator_is_undefined_not_success"] = zero["families"]["typed_union:2"]["only_same_fraction"] is None and zero["baseline_D_px"] == 0
    factorized, direct_instances = Counter(), Counter()
    for bp, tp, area in _exact_parent_pairs(baseline, target):
        if bp >= 0 and tp >= 0:
            for bo in bm[bp][("typed_union", 2)]["occurrences"]:
                for to in tm[tp][("typed_union", 2)]["occurrences"]:
                    factorized[(bo, to)] += area
    for bo in baseline["occurrences"]:
        for to in target["occurrences"]:
            area = int((np.isin(b, bo["parent_ids"]) & np.isin(t, to["parent_ids"])).sum())
            if area:
                direct_instances[(bo["occurrence_key"], to["occurrence_key"])] = area
    checks["all_instance_pair_areas_equal_direct_mask_intersections"] = factorized == direct_instances
    # RGB feature-row order deliberately differs from manifest row order.
    acquisition = directory / "rgb_fixture"
    acquisition.mkdir(exist_ok=True)
    np.concatenate([np.full((224, 224, 3), (10, 20, 30), np.uint8),
                    np.full((224, 224, 3), (70, 80, 90), np.uint8)]).tofile(acquisition / "valid_rgb.uint8.bin")
    pd.DataFrame([{"patch_id": "right", "feature_row": 1, "global_grid_row": 0, "global_grid_column": 1,
                   "center_x_um": 224., "center_y_um": 56.},
                  {"patch_id": "left", "feature_row": 0, "global_grid_row": 0, "global_grid_column": 0,
                   "center_x_um": 112., "center_y_um": 56.}]).to_parquet(acquisition / "valid_patch_manifest.parquet", index=False)
    write_json(acquisition / "support_raster.json", {"origin_um": [56., 0.], "pixel_size_um": [.5, .5]})
    rw = {"box_px": [224, 0, 448, 224]}
    rr = _read_rgb_window(rw, {"kind": "shift", "acquisition_dir": str(acquisition)}, directory / "rgb_fixture.png")
    ri = np.asarray(Image.open(directory / "rgb_fixture.png"))
    checks["RGB_feature_row_and_physical_origin_not_manifest_row_order"] = bool(np.all(ri[:, :112] == (10, 20, 30)) and np.all(ri[:, 112:] == (70, 80, 90)))
    checks["RGB_source_row_offsets_retained"] = [patch["byte_offset"] for patch in rr["patches"]] == [0, 150528]
    checks["baseline_RGB_remains_NA"] = _read_rgb_window(rw, {"kind": "baseline"}, directory / "never_written.png")["status"] == "NA_baseline_RGB_not_cached"
    representatives = [{"canonical_json": "B", "type_key": "000", "parent_ids": [1, 2], "occurrence_key": "z"},
                       {"canonical_json": "A", "type_key": "zzz", "parent_ids": [1, 2], "occurrence_key": "a"}]
    checks["representative_order_uses_canonical_encoding_not_hash"] = min(representatives, key=_representative_order)["canonical_json"] == "A"
    receipt = {"status": "complete", "checks": checks, "passed": all(checks.values()),
               "scope": "Independent pixel oracle over fixed tiny arrays; verifies factorized footprint union/multiplicity, zero parent ID, D loss/gain and unknown distinction."}
    write_json(directory / "verification.json", receipt)
    if not receipt["passed"]:
        raise AssertionError(receipt)
    return receipt
