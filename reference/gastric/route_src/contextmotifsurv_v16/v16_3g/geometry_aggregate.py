"""Scalar-only geometry aggregation with fixed populations and explicit NA."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c

VARIANTS = ("original", "dx000_dy056", "dx056_dy000", "dx056_dy056")
ROLES = ("interior", "interface", "exclusion_multi", "exclusion_outer_other")


def _read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def _load_geometry(task, arm):
    if arm == "old":
        directory = Path(task["old_v3_geometry"])
    else:
        directory = Path(task.get("probe_geometry_dir") or Path(task["geometry_output_dir"]) / "geometry")
    receipt = directory / "geometry_summary.json"
    if not receipt.exists():
        return directory, None, None, None
    summary = json.loads(receipt.read_text())
    if summary.get("status") != "complete" or summary["task_id"] != task["task_id"]:
        raise RuntimeError("completed geometry scalar identity mismatch")
    states = _read(directory / "state_areas.tsv")
    pairs = _read(directory / "state_pair_areas.tsv")
    if states.state_id.tolist() != list(range(20)) or len(pairs) != 190 or set(zip(pairs.state_a, pairs.state_b)) != set(combinations(range(20), 2)):
        raise RuntimeError("geometry Core dictionary incomplete")
    if int(states.tissue_pixels.sum()) != int(summary["pixel_count"]):
        raise RuntimeError("state tissue pixels do not sum to D")
    if int(states.v3_interior_pixels.sum()) != int(summary[("v3_" if arm == "old" else "") + "interior_pixels"]):
        raise RuntimeError("state interiors do not sum to role")
    if int(pairs.v3_interface_pixels.sum()) != int(summary[("v3_" if arm == "old" else "") + "interface_pixels"]):
        raise RuntimeError("pair interfaces do not sum to role")
    return directory, summary, states, pairs


def _geometric_screen(patient_cores, baseline, arm, out):
    """Independent set-based 210-type and all 21,945 distinct-type screening."""
    patients = baseline.patient_id.tolist()
    if len(patients) != 356 or len(set(patients)) != 356:
        raise RuntimeError("all-stage geometry requires fixed356")
    source = patient_cores.loc[patient_cores.arm.eq(arm) & patient_cores.kind.eq("baseline")]
    complete = source.geometry_status.eq("complete").all() and len(source) == 356 * 210
    type_ids = [f"interior:S{i}" for i in range(20)] + [f"interface:S{a}:S{b}" for a in range(20) for b in range(a + 1, 20)]
    sets = {}
    types = []
    for type_id in type_ids:
        rows = source.loc[source.type_id.eq(type_id)]
        present = set(rows.loc[rows.carrier_pixels.gt(0), "patient_id"])
        sets[type_id] = present
        types.append({"arm": arm, "type_id": type_id, "geometric_nonzero_patients": len(present),
                      "fixed_denominator": 356, "completed_patients": int(rows.geometry_status.eq("complete").sum()),
                      "single_285_possible": len(present) >= 285 if complete else None,
                      "patient_ids": "|".join(p for p in patients if p in present)})
    pairs, possible = [], 0
    for a, b in combinations(type_ids, 2):
        na, nb, joint = len(sets[a]), len(sets[b]), len(sets[a] & sets[b])
        passed = na >= 285 and nb >= 285 and joint >= 250
        possible += int(passed)
        pairs.append({"arm": arm, "type_a": a, "type_b": b, "patient_count_a": na,
                      "patient_count_b": nb, "joint_patient_count": joint, "fixed_denominator": 356,
                      "individual_required": 285, "joint_required": 250,
                      "possible_under_geometry_necessary_screen": passed if complete else None,
                      "status": "complete" if complete else "indeterminate_geometry_not_complete"})
    c.write_tsv(out / f"{arm}_geometry_core_support_210.tsv", types)
    c.write_tsv(out / f"{arm}_geometry_all_different_pairs_21945.tsv", pairs)
    return {"status": "complete" if complete else "indeterminate_geometry_not_complete",
            "fixed_denominator": 356, "types": 210, "different_type_pairs": 21945,
            "individually_possible_types": sum(len(x) >= 285 for x in sets.values()) if complete else None,
            "possible_pairs": possible if complete else None,
            "max_distinct_type_joint_patients": max(row["joint_patient_count"] for row in pairs),
            "Q100_tested": False}


def summarize(tasks_df=None, output_dir=None, phase="initial"):
    if phase not in ("initial", "all"):
        raise ValueError("phase must be initial or all")
    tasks = tasks_df if tasks_df is not None else _read(c.MANIFEST / "tasks_365.tsv")
    if len(tasks) != 365 or tasks.task_id.nunique() != 365:
        raise RuntimeError("geometry aggregate requires bound365 manifest")
    baseline = tasks.loc[tasks.kind.eq("baseline")]
    if len(baseline) != 356 or baseline.patient_id.nunique() != 356:
        raise RuntimeError("geometry fixed356 denominator changed")
    out = Path(output_dir or c.RESULT / "geometry_summary" / phase)
    out.mkdir(parents=True, exist_ok=True)
    patient_rows, core_rows, state_rows, ledger = [], [], [], []
    for task in tasks.to_dict("records"):
        common = {key: task[key] for key in ("task_id", "patient_id", "wsi_id", "kind", "variant", "tss")}
        assignment = _read(Path(task["assignment_dir"]) / "state_areas.tsv")
        for arm in ("old", "probe"):
            directory, summary, states, pairs = _load_geometry(task, arm)
            status = "complete" if summary is not None else "not_run_or_incomplete"
            ledger.append({**common, "arm": arm, "geometry_status": status, "geometry_dir": str(directory)})
            row = {**common, "arm": arm, "geometry_status": status, "fixed_baseline_denominator": 356,
                   "initial_panel_member": task["patient_id"] in c.PANEL,
                   "n_patches": None, "D_pixels": None, "D_area_um2": None,
                   "region_count": None, "rag_edges": None, "small_region_pixels": None,
                   "small_region_area_fraction": None,
                   **{role + "_pixels": None for role in ROLES},
                   **{role + "_D_fraction": None for role in ROLES}}
            if summary is not None:
                prefix = "v3_" if arm == "old" else ""
                row.update(n_patches=int(summary["n_patches"]), D_pixels=int(summary["pixel_count"]),
                           D_area_um2=float(summary["area_um2"]), region_count=int(summary["region_count"]),
                           rag_edges=int(summary["rag_edges"]))
                for role in ROLES:
                    value = int(summary[prefix + role + "_pixels"])
                    row[role + "_pixels"] = value
                    row[role + "_D_fraction"] = value / row["D_pixels"]
                if sum(row[role + "_pixels"] for role in ROLES) != row["D_pixels"]:
                    raise RuntimeError("geometry roles do not partition D")
                if row["D_area_um2"] != float(task["effective_area_um2"]):
                    raise RuntimeError("geometry and bound D areas differ")
                if arm == "probe":
                    row["small_region_pixels"] = int(summary["small_region_support_pixels"])
                    row["small_region_area_fraction"] = float(summary["small_region_area_fraction"])
                else:
                    # Old 3C geometry summaries omit small-region statistics;
                    # reuse the already complete region scalar summary only.
                    old_region_summary = Path(task["region_dir"]) / "region_summary.json"
                    if old_region_summary.exists():
                        regions = json.loads(old_region_summary.read_text())
                        row["small_region_pixels"] = int(regions["small_region_support_pixels"])
                        row["small_region_area_fraction"] = float(regions["small_region_area_fraction"])
            patient_rows.append(row)
            for state in range(20):
                pixels = int(states.loc[states.state_id.eq(state), "v3_interior_pixels"].iloc[0]) if states is not None else None
                core_rows.append({**common, "arm": arm, "geometry_status": status, "type_id": f"interior:S{state}",
                                  "carrier_pixels": pixels, "carrier_area_um2": pixels * .25 if pixels is not None else None})
            pair_lookup = {(int(r.state_a), int(r.state_b)): int(r.v3_interface_pixels) for r in pairs.itertuples(index=False)} if pairs is not None else {}
            for a, b in combinations(range(20), 2):
                pixels = pair_lookup.get((a, b))
                core_rows.append({**common, "arm": arm, "geometry_status": status, "type_id": f"interface:S{a}:S{b}",
                                  "carrier_pixels": pixels, "carrier_area_um2": pixels * .25 if pixels is not None else None})
            if arm == "probe":
                fragment_path = directory / "state_fragmentation.tsv"
                fragmentation = _read(fragment_path) if summary is not None else None
                if fragmentation is not None and fragmentation.state_id.tolist() != list(range(20)):
                    raise RuntimeError("all20 fragmentation states absent")
                for state in range(20):
                    assigned = assignment.loc[assignment.state_id.eq(state)].iloc[0].to_dict()
                    entry = {**common, "state_id": state, "state_key": f"probe:S{state}", "geometry_status": status,
                             "old_area_um2": assigned["old_area_um2"], "probe_area_um2": assigned["probe_area_um2"],
                             "old_present": assigned["old_present"], "probe_present": assigned["probe_present"],
                             "newly_present": assigned["newly_present"], "lost_presence": assigned["lost_presence"],
                             "inflow_area_um2": assigned["inflow_area_um2"], "outflow_area_um2": assigned["outflow_area_um2"],
                             "nearest_distance_area_mean": assigned["nearest_distance_area_mean"],
                             "distance_gap_area_mean": assigned["distance_gap_area_mean"],
                             "region_count": None, "small_region_pixels": None, "small_region_area_fraction_of_state": None,
                             "region_area_min_um2": None, "region_area_median_um2": None, "region_area_max_um2": None,
                             "interior_carrier_area_um2": None}
                    if fragmentation is not None:
                        frag = fragmentation.loc[fragmentation.state_id.eq(state)].iloc[0]
                        if float(frag.tissue_pixels) * .25 != float(assigned["probe_area_um2"]):
                            raise RuntimeError("assignment and region state tissue areas differ")
                        entry.update({key: frag[key] for key in ("region_count", "small_region_pixels", "region_area_min_um2", "region_area_median_um2", "region_area_max_um2")})
                        entry["small_region_area_fraction_of_state"] = float(frag.small_region_pixels / frag.tissue_pixels) if frag.tissue_pixels else None
                        entry["interior_carrier_area_um2"] = float(states.loc[states.state_id.eq(state), "v3_interior_pixels"].iloc[0]) * .25
                    state_rows.append(entry)
    patient_frame, core_frame, state_frame = pd.DataFrame(patient_rows), pd.DataFrame(core_rows), pd.DataFrame(state_rows)
    c.write_tsv(out / "all365_geometry_status.tsv", ledger)
    c.write_tsv(out / "patient_geometry_scalar_old_probe.tsv", patient_frame)
    c.write_tsv(out / "patient_core_210_old_probe.tsv", core_frame)
    c.write_tsv(out / "all_state_assignment_area_region_fragmentation.tsv", state_frame)
    # Matching original D is an exact old/probe check on every completed task;
    # no comparison is manufactured for absent geometry.
    compared = []
    for task_id, group in patient_frame.groupby("task_id", sort=False):
        old = group.loc[group.arm.eq("old")].iloc[0]
        probe = group.loc[group.arm.eq("probe")].iloc[0]
        done = old.geometry_status == "complete" and probe.geometry_status == "complete"
        same = old.D_pixels == probe.D_pixels if done else None
        if done and not same:
            raise RuntimeError("same-input old/probe D changed")
        compared.append({"task_id": task_id, "patient_id": old.patient_id, "kind": old.kind, "variant": old.variant,
                         "comparison_status": "complete" if done else "probe_geometry_not_run_or_incomplete",
                         "same_D_pixels_exact": same,
                         **{role + "_probe_minus_old_pixels": probe[role + "_pixels"] - old[role + "_pixels"] if done else None for role in ROLES}})
    c.write_tsv(out / "same_input_old_probe_scalar_differences.tsv", compared)
    panel_rows = []
    for variant in VARIANTS:
        subset = patient_frame.loc[patient_frame.arm.eq("probe") & patient_frame.patient_id.isin(c.PANEL) & patient_frame.variant.eq(variant)]
        complete = len(subset) == 3 and subset.geometry_status.eq("complete").all() and subset.small_region_area_fraction.notna().all()
        mean = float(subset.small_region_area_fraction.mean()) if complete else None
        maximum = float(subset.small_region_area_fraction.max()) if complete else None
        panel_rows.append({"variant": variant, "fixed_patients": 3, "completed_patients": int(subset.geometry_status.eq("complete").sum()),
                           "patient_equal_small_region_area_fraction": mean,
                           "any_patient_max_small_region_area_fraction": maximum,
                           "mean_required_max": .35, "any_patient_required_max": .75,
                           "small_region_stop_pass": mean <= .35 and maximum <= .75 if complete else None,
                           "status": "complete" if complete else "indeterminate_missing_geometry"})
    c.write_tsv(out / "initial12_small_region_stops_by_variant.tsv", panel_rows)
    # Patient and TSS concentration are computed within each variant and the
    # same declared cohort; baseline356 and sentinel baseline3 are separate.
    concentration, state_aggregate = [], []
    for scope in ("initial_panel3", "full_baseline356"):
        scoped = state_frame.loc[state_frame.patient_id.isin(c.PANEL)] if scope == "initial_panel3" else state_frame.loc[state_frame.kind.eq("baseline")]
        for variant, variant_rows in scoped.groupby("variant", sort=False):
            expected_n = 3 if scope == "initial_panel3" else 356
            for state in range(20):
                rows = variant_rows.loc[variant_rows.state_id.eq(state)]
                geom_complete = len(rows) == expected_n and rows.geometry_status.eq("complete").all()
                state_aggregate.append({"scope": scope, "variant": variant, "state_id": state, "fixed_patients": expected_n,
                    "completed_geometry_patients": int(rows.geometry_status.eq("complete").sum()),
                    "probe_area_um2": float(rows.probe_area_um2.sum()),
                    "newly_present_patients": int(rows.newly_present.sum()), "lost_presence_patients": int(rows.lost_presence.sum()),
                    "newly_present_area_um2": float(rows.loc[rows.newly_present.eq(True), "probe_area_um2"].sum()),
                    "region_count": int(rows.region_count.sum()) if geom_complete else None,
                    "patient_equal_region_count": float(rows.region_count.mean()) if geom_complete else None,
                    "small_region_area_um2": float(rows.small_region_pixels.sum() * .25) if geom_complete else None,
                    "interior_carrier_area_um2": float(rows.interior_carrier_area_um2.sum()) if geom_complete else None,
                    "geometry_summary_status": "complete" if geom_complete else "not_all_geometry_run"})
                for source_kind in ("all_probe_area", "newly_present_state_area", "inflow_area"):
                    if source_kind == "all_probe_area": values = rows.probe_area_um2.to_numpy(float)
                    elif source_kind == "newly_present_state_area": values = np.where(rows.newly_present.eq(True), rows.probe_area_um2, 0).astype(float)
                    else: values = rows.inflow_area_um2.to_numpy(float)
                    total = float(values.sum())
                    fraction = values / total if total else np.zeros_like(values)
                    source = pd.DataFrame({"tss": rows.tss.to_numpy(), "area": values}).groupby("tss").area.sum()
                    sf = source / total if total else source * 0
                    concentration.append({"scope": scope, "variant": variant, "state_id": state, "area_kind": source_kind,
                        "fixed_patients": expected_n, "area_um2": total, "positive_area_patients": int((values > 0).sum()),
                        "patient_area_HHI": float(np.sum(fraction ** 2)) if total else None,
                        "largest_patient_area_fraction": float(fraction.max()) if total else None,
                        "TSS_area_HHI": float(np.sum(sf.to_numpy() ** 2)) if total else None,
                        "largest_TSS_area_fraction": float(sf.max()) if total else None,
                        "largest_TSS": str(sf.idxmax()) if total else None})
    c.write_tsv(out / "all_state_fragmentation_by_scope_variant.tsv", state_aggregate)
    c.write_tsv(out / "state_patient_TSS_concentration_by_scope_variant.tsv", concentration)
    screen = {"old": _geometric_screen(core_frame, baseline, "old", out)}
    if phase == "all":
        screen["probe"] = _geometric_screen(core_frame, baseline, "probe", out)
        full = patient_frame.loc[patient_frame.arm.eq("probe") & patient_frame.kind.eq("baseline")]
        complete = len(full) == 356 and full.geometry_status.eq("complete").all()
        screen["full356_fragmentation"] = {"status": "complete" if complete else "indeterminate_missing_geometry",
            "fixed_patients": 356, "completed_patients": int(full.geometry_status.eq("complete").sum()),
            "patient_equal_small_region_area_fraction": float(full.small_region_area_fraction.mean()) if complete else None,
            "any_patient_max_small_region_area_fraction": float(full.small_region_area_fraction.max()) if complete else None,
            "inherited_mean035_any075_pass": bool(full.small_region_area_fraction.mean() <= .35 and full.small_region_area_fraction.max() <= .75) if complete else None}
    else:
        screen["probe"] = {"status": "not_evaluated_full356_geometry_not_authorized_without_gate", "possible_pairs": None}
    all_stops = all(row["small_region_stop_pass"] is True for row in panel_rows)
    result = {"status": "complete_scalar_aggregation", "phase": phase,
              "fixed_development_patients": 356, "fixed_repeat_patients": 3,
              "old_geometry_complete": int(patient_frame.loc[patient_frame.arm.eq("old"), "geometry_status"].eq("complete").sum()),
              "probe_geometry_complete": int(patient_frame.loc[patient_frame.arm.eq("probe"), "geometry_status"].eq("complete").sum()),
              "initial12_small_region_stops_by_variant": panel_rows,
              "C_all_variant_small_region_stops_pass": all_stops,
              "geometry_necessary_screen": screen, "not_run_new_geometry_preserved_as_NA": True,
              "same_D_scalar_mismatches": 0, "Q100_tested": False,
              "arbitrary_cell_barycenter_query_implemented": False,
              "full356_positionwise_old_new_comparison_claimed": False}
    c.write_json(out / "geometry_aggregate.json", result)
    return result
