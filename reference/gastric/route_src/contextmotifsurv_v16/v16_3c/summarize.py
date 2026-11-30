"""Patient-equal v3 census, support/concentration and fixed-denominator stability."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c, stability

ROLES = ("interior", "interface", "exclusion_multi", "exclusion_outer_other")
OLD_RESULT = c.ROOT / "results/v16_3b_measurability_v1"


def distribution(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    result = {"n": len(valid), "missing": len(values) - len(valid),
              "zero": int(np.count_nonzero(valid == 0))}
    for key in ("mean", "p10", "median", "p90", "min", "max"):
        result[key] = None
    if len(valid):
        result.update(mean=float(valid.mean()), p10=float(np.quantile(valid, .1)),
                      median=float(np.median(valid)), p90=float(np.quantile(valid, .9)),
                      min=float(valid.min()), max=float(valid.max()))
    return result


def concentration(values):
    values = np.asarray(values, dtype=float)
    result = {"max_patient_share": None, "top5_patient_share": None, "HHI": None}
    if not np.isfinite(values).all() or values.sum() == 0:
        return result
    if np.any(values < 0):
        raise ValueError("area concentration requires nonnegative areas")
    share = values / values.sum()
    result.update(max_patient_share=float(share.max()),
                  top5_patient_share=float(np.sort(share)[-5:].sum()),
                  HHI=float(np.square(share).sum()))
    return result


def _summary(out):
    for filename in ("summary.json", "geometry_summary.json"):
        path = out / "geometry" / filename
        if path.exists():
            return c.load_json(path)
    return c.load_json(out / "task_summary.json")["result"]


def _v3_pixels(summary, role):
    for key in ("v3_" + role + "_pixels", role + "_pixels"):
        if key in summary:
            return int(summary[key])
    raise KeyError("missing v3 count: " + role)


def census():
    tasks = stability.tasks()
    old = pd.read_csv(OLD_RESULT / "all_task_measurability.tsv", sep="\t").set_index("task_id")
    rows, states, pairs, ledger = [], [], [], []
    for task in tasks.to_dict("records"):
        task_id = task["task_id"]
        original = old.loc[task_id]
        out = stability.latest(task_id)
        ledger.append({**task, "status": "complete" if out else "missing", "output_dir": str(out) if out else ""})
        row = {**task, "status": "complete" if out else "missing", "output_dir": str(out) if out else "",
               "pixel_count": int(original.pixel_count), "area_mm2": float(original.pixel_count) / 4e6}
        for role in ROLES:
            row["old_" + role + "_pixels"] = int(original[role + "_pixels"])
        row["support_clearance_upper_pixels"] = int(original.support_clearance_upper_pixels)
        row["same_region_pair_multi_predicted_interface_gain_pixels"] = int(original.multi_same_region_pair_pixels)
        row["different_region_pairs_multi_expected_pixels"] = int(original.multi_different_region_pairs_pixels)
        if out is not None:
            summary = _summary(out)
            if int(summary["pixel_count"]) != row["pixel_count"]:
                raise AssertionError("v3 altered observed support area")
            for role in ROLES:
                row["v3_" + role + "_pixels"] = _v3_pixels(summary, role)
            row["v3_retained_boundary_clearance_upper_pixels"] = int(summary["v3_retained_boundary_clearance_upper_pixels"])
            for role in ("interior", "interface"):
                row["added_" + role + "_pixels"] = row["v3_" + role + "_pixels"] - row["old_" + role + "_pixels"]
            row["added_core_pixels"] = row["added_interior_pixels"] + row["added_interface_pixels"]
            if (sum(row["v3_" + name + "_pixels"] for name in ROLES) != row["pixel_count"]
                    or row["added_interior_pixels"] < 0
                    or row["added_interface_pixels"] != row["same_region_pair_multi_predicted_interface_gain_pixels"]
                    or row["v3_exclusion_multi_pixels"] != row["different_region_pairs_multi_expected_pixels"]
                    or row["old_exclusion_outer_other_pixels"] - row["v3_exclusion_outer_other_pixels"] != row["added_interior_pixels"]):
                raise AssertionError("v3 scalar transition rules or conservation failed")
            for filename, store, expected, keys in (
                    ("state_areas.tsv", states, 20, ["state_id"]),
                    ("state_pair_areas.tsv", pairs, 190, ["state_a", "state_b"])):
                detail = pd.read_csv(out / "geometry" / filename, sep="\t")
                if len(detail) != expected or detail.duplicated(keys).any():
                    raise AssertionError("all 20 states and 190 state pairs must include explicit zero rows")
                for value in detail.to_dict("records"):
                    store.append({**task, "status": "complete", **value})
        else:
            for state in range(20):
                states.append({**task, "status": "missing", "state_id": state})
            for a in range(20):
                for b in range(a + 1, 20):
                    pairs.append({**task, "status": "missing", "state_a": a, "state_b": b})
        for version in ("old", "v3"):
            if version + "_interior_pixels" in row:
                row[version + "_core_pixels"] = row[version + "_interior_pixels"] + row[version + "_interface_pixels"]
        for key, value in list(row.items()):
            if key.endswith("_pixels"):
                row[key.removesuffix("_pixels") + "_area_mm2"] = value / 4e6
                row[key.removesuffix("_pixels") + "_fraction"] = value / row["pixel_count"]
        rows.append(row)
    frame, state_frame, pair_frame = pd.DataFrame(rows), pd.DataFrame(states), pd.DataFrame(pairs)
    c.write_tsv(c.MANIFEST / "final_task_ledger.tsv", ledger)
    c.write_tsv(c.RESULT / "all_task_role_metrics.tsv", frame)
    baselines = frame[frame.kind.eq("baseline")]
    summaries = {}
    changes = []
    for cohort_role, expected in (("training", 356), ("old_reference", 6)):
        cohort = baselines[baselines.role.eq(cohort_role)].copy()
        if len(cohort) != expected or cohort.patient_id.nunique() != expected:
            raise AssertionError("registered one-WSI-per-patient cohort changed")
        # Thus each row already equals the sum of WSI areas within a patient.
        c.write_tsv(c.RESULT / f"{cohort_role}_patient_roles.tsv", cohort)
        metrics = [name for name in cohort if name.endswith(("_fraction", "_area_mm2"))]
        ds = {name: distribution(cohort[name]) for name in metrics}
        concentrations = {}
        for label in ("old_interior", "v3_interior", "added_interior", "old_interface", "v3_interface", "added_interface", "added_core"):
            concentrations[label] = {"absolute_area": concentration(cohort[label + "_pixels"]),
                                      "patient_support_normalized": concentration(cohort[label + "_fraction"])}
        summaries[cohort_role] = {
            "patients": expected, "complete": int(cohort.status.eq("complete").sum()),
            "patient_equal": ds, "area_concentration": concentrations,
            "newly_nonzero_interior_patients": int((cohort.old_interior_pixels.eq(0) & cohort.v3_interior_pixels.gt(0)).sum()),
            "added_interior_nonzero_patients": int(cohort.added_interior_pixels.gt(0).sum()),
            "total_observed_area_mm2": cohort.area_mm2.sum(min_count=expected),
            "pooled_area_weighted": {key.removesuffix("_pixels") + "_fraction": cohort[key].sum(min_count=expected) / cohort.pixel_count.sum(min_count=expected)
                                     for key in cohort if key.endswith("_pixels")},
            "support_is_geometric_necessary_condition_only": True,
        }
        for detail, label, keys, value_cols in (
                (state_frame, "state", ["state_id"], ["tissue_pixels", "old_interior_pixels", "v3_interior_pixels", "added_interior_pixels"]),
                (pair_frame, "state_pair", ["state_a", "state_b"], ["old_interface_pixels", "v3_interface_pixels", "added_interface_pixels"])):
            part = detail[detail.kind.eq("baseline") & detail.role.eq(cohort_role)].copy()
            part = part.merge(cohort[["patient_id", "pixel_count"]], on="patient_id", validate="many_to_one")
            for column in value_cols:
                part[column.removesuffix("_pixels") + "_area_mm2"] = part[column] / 4e6
                part[column.removesuffix("_pixels") + "_fraction_of_patient_support"] = part[column] / part.pixel_count
            c.write_tsv(c.RESULT / f"{cohort_role}_patient_{label}_areas.tsv", part)
            aggregated = []
            for identity, group in part.groupby(keys, sort=True):
                identity = identity if isinstance(identity, tuple) else (identity,)
                record = {**dict(zip(keys, identity)), "patients_denominator": expected,
                          "complete": int(group.status.eq("complete").sum())}
                for column in value_cols:
                    prefix = column.removesuffix("_pixels")
                    values = group[column]
                    record.update({prefix + "_nonzero_patients": int(values.gt(0).sum()),
                                   prefix + "_zero_patients": int(values.eq(0).sum()),
                                   prefix + "_missing_patients": int(values.isna().sum()),
                                   prefix + "_total_area_mm2": values.sum(min_count=expected) / 4e6})
                    for key, value in distribution(values / 4e6).items():
                        record[prefix + "_area_mm2_" + key] = value
                    fractions = group[prefix + "_fraction_of_patient_support"]
                    for key, value in distribution(fractions).items():
                        record[prefix + "_patient_support_fraction_" + key] = value
                    for key, value in concentration(values).items():
                        record[prefix + "_" + key] = value
                    for key, value in concentration(fractions).items():
                        record[prefix + "_patient_balanced_" + key] = value
                if label == "state":
                    record["newly_nonzero_interior_patients"] = int((group.old_interior_pixels.eq(0) & group.v3_interior_pixels.gt(0)).sum())
                else:
                    record["newly_nonzero_interface_patients"] = int((group.old_interface_pixels.eq(0) & group.v3_interface_pixels.gt(0)).sum())
                aggregated.append(record)
            aggregate = pd.DataFrame(aggregated)
            if label == "state":
                for version in ("old", "v3", "added"):
                    total = aggregate[version + "_interior_total_area_mm2"].sum(min_count=20)
                    aggregate[version + "_share_of_all_interior_area"] = aggregate[version + "_interior_total_area_mm2"] / (total if total else np.nan)
                summaries[cohort_role]["state_support"] = {version: distribution(aggregate[version + "_interior_nonzero_patients"])
                                                          for version in ("old", "v3", "added")}
            else:
                summaries[cohort_role]["pair_support"] = {version: distribution(aggregate[version + "_interface_nonzero_patients"])
                                                         for version in ("old", "v3", "added")}
            c.write_tsv(c.RESULT / f"{cohort_role}_{label}_summary.tsv", aggregate)
        for row in frame[frame.role.eq(cohort_role)].to_dict("records"):
            for source, before, after, added in (
                    ("same_region_pair_host_union", "multi", "interface", "added_interface"),
                    ("closed_qualified_background_edge_exemption", "outer_other", "interior", "added_interior")):
                changes.append({"task_id": row["task_id"], "kind": row["kind"], "variant": row["variant"],
                                "patient_id": row["patient_id"], "wsi_id": row["wsi_id"],
                                "role": cohort_role, "change_source": source, "from_role": before, "to_role": after,
                                "pixels": row[added + "_pixels"], "area_mm2": row[added + "_area_mm2"],
                                "fraction_of_patient_support": row[added + "_fraction"]})
    change_frame = pd.DataFrame(changes)
    for role in ("training", "old_reference"):
        c.write_tsv(c.RESULT / f"{role}_deterministic_change_sources.tsv", change_frame[change_frame.role.eq(role)])
    panel_manifest = pd.read_csv(c.ROOT / "manifests/v16_3b_measurability_v1/cohort_362.tsv", sep="\t")
    panel_wsi = panel_manifest.loc[panel_manifest.original_fixed_six.astype(bool), "wsi_id"]
    positions = []
    for row in baselines[baselines.wsi_id.isin(panel_wsi)].to_dict("records"):
        comparison = baselines[baselines.role.eq(row["role"])]
        for metric in ("old_interior_fraction", "v3_interior_fraction", "added_interior_fraction", "old_interface_fraction", "v3_interface_fraction", "added_interface_fraction", "old_core_fraction", "v3_core_fraction", "added_core_fraction"):
            value = row.get(metric, np.nan)
            values = comparison[metric].dropna().to_numpy(float)
            positions.append({"patient_id": row["patient_id"], "wsi_id": row["wsi_id"], "role": row["role"],
                              "metric": metric, "value": value, "comparison_n": len(comparison), "available_n": len(values),
                              "strictly_lower": int(np.count_nonzero(values < value)), "equal": int(np.count_nonzero(values == value)),
                              "midrank_percentile": float(100 * (np.count_nonzero(values < value) + .5 * np.count_nonzero(values == value)) / len(values)) if len(values) and np.isfinite(value) else None,
                              "random_sample": False})
    panel_frame = pd.DataFrame(positions)
    for role in ("training", "old_reference"):
        c.write_tsv(c.RESULT / f"{role}_original_panel_distribution_positions.tsv", panel_frame[panel_frame.role.eq(role)])
    c.write_tsv(c.RESULT / "existing36_role_metrics.tsv", frame[frame.geometry_reused.astype(bool)])
    summaries.update(total_tasks=len(tasks), complete_tasks=int(frame.status.eq("complete").sum()),
                     created_UTC=c.now(), coverage_acceptance_threshold=None,
                     original_failed_conditions_reclassified=False, confirmation_all_WSI_sealed=True,
                     spatial_stability_scope="original six WSI only; 12 local and 18 existing real shifts",
                     interior_semantics="observed locations inside estimated tissue states; no guarantee of 100 um clearance from biological lumina")
    c.write_json(c.RESULT / "census_summary.json", summaries)
    return summaries


def perturbations():
    selected = stability.tasks()
    selected = selected[~selected.kind.eq("baseline")]
    metrics, sets, transfers, ledger = [], [], [], []
    for task in selected.to_dict("records"):
        out = stability.latest(task["task_id"], "stability")
        ledger.append({**task, "status": "complete" if out else "missing", "output_dir": str(out) if out else ""})
        if out is None:
            continue
        result = c.load_json(out / "anchor_comparison.json")
        row = {**task, **{key: result[key] for key in ("original_anchor_pixels", "common_anchor_pixels", "same_state_anchor_pixels", "coverage", "agreement", "offset_x_um", "offset_y_um")},
               "old_anchor_replay_passed": result["old_anchor_replay_passed"], "output_dir": str(out)}
        for version in ("old", "v3"):
            row.update({version + "_" + key: value for key, value in result[version].items()})
        for name, set_metrics in result["sets"].items():
            sets.append({**task, "baseline_set": name, **set_metrics})
            row.update({name + "_" + key: value for key, value in set_metrics.items()})
        metrics.append(row)
        for contract, values in result["role_confusion_counts_including_invalid"].items():
            confusion = np.asarray(values, dtype=np.int64)
            for origin in (3, 4):
                denominator = int(confusion[origin].sum())
                for destination in range(5):
                    pixels = int(confusion[origin, destination])
                    transfers.append({**task, "baseline_contract_or_set": contract,
                                      "from_role": stability.ROLE_NAMES[origin], "to_role": stability.ROLE_NAMES[destination],
                                      "baseline_role_pixels": denominator, "transfer_pixels": pixels,
                                      "area_mm2": pixels / 4e6, "fraction_baseline_role": pixels / denominator if denominator else np.nan,
                                      "zero_denominator": denominator == 0})
    c.write_tsv(c.MANIFEST / "stability_task_ledger.tsv", ledger)
    frame, set_frame, transfer_frame = pd.DataFrame(metrics), pd.DataFrame(sets), pd.DataFrame(transfers)
    summary, transfer_summary = [], []
    if len(frame):
        metric_names = [name for name in frame if name in ("coverage", "agreement") or name.endswith(("_retention", "_agreement"))]
        for (kind, variant, role), group in frame.groupby(["kind", "variant", "role"], sort=True):
            if group.patient_id.duplicated().any():
                raise AssertionError("variant summaries require one physical comparison per patient")
            for metric in metric_names:
                summary.append({"kind": kind, "variant": variant, "role": role, "metric": metric,
                                "patients": len(group), **distribution(group[metric])})
        for keys, group in transfer_frame.groupby(["kind", "variant", "role", "baseline_contract_or_set", "from_role", "to_role"], sort=True):
            transfer_summary.append({**dict(zip(["kind", "variant", "role", "baseline_contract_or_set", "from_role", "to_role"], keys)),
                                     "patients": len(group), **distribution(group.fraction_baseline_role),
                                     "pooled_area_mm2": float(group.area_mm2.sum())})
        # Separate cohort files keep three development and three exposed-old
        # panel patients from becoming an implicit six-patient training cohort.
        summary_frame, ts_frame = pd.DataFrame(summary), pd.DataFrame(transfer_summary)
        for role in ("training", "old_reference"):
            for table, suffix in ((frame, "patient_metrics"), (set_frame, "baseline_set_metrics"),
                                  (transfer_frame, "role_transfers"), (summary_frame, "patient_equal_summary"),
                                  (ts_frame, "transfer_summary")):
                c.write_tsv(c.RESULT / f"{role}_perturbation_{suffix}.tsv", table[table.role.eq(role)])
    result = {"comparisons_expected": 30, "comparisons_complete": len(frame), "created_UTC": c.now(),
              "all_original_anchor_replays_passed": bool(len(frame) == 30 and frame.old_anchor_replay_passed.all()),
              "added_core_fixed_baseline_denominator": True, "lost_support_and_exclusion_are_failures": True,
              "conditional_common_core_agreement_separate": True, "semantic_state_rematching": False,
              "spatial_stability_patients": 6, "training_panel_patients": 3, "old_reference_panel_patients": 3,
              "role_transfer_rows": len(transfer_frame), "acceptance_threshold": None}
    c.write_json(c.RESULT / "perturbation_summary.json", result)
    return result


def all_summaries():
    result = census()
    result["perturbations"] = perturbations()
    result["summary_reduction_verification"] = verify_reductions()
    return result


def verify_reductions():
    """Recompute delivered reductions from task scalars with plain arithmetic.

    This checks the aggregation and NA denominators, independently of the
    geometry oracle. It does not re-execute geometry or add scientific gates.
    """
    import math
    checks = []

    def check(name, condition, **detail):
        checks.append({"check": name, "passed": bool(condition), **detail})

    def near(a, b):
        if a is None or pd.isna(a):
            return b is None or pd.isna(b)
        return b is not None and not pd.isna(b) and math.isclose(float(a), float(b), rel_tol=2e-12, abs_tol=2e-12)

    tasks = stability.tasks()
    census_json = c.load_json(c.RESULT / "census_summary.json")
    all_complete = all(stability.latest(task_id) is not None for task_id in tasks.task_id)
    check("392_registered_tasks_complete", len(tasks) == 392 and all_complete)
    state_identity_checks, pair_identity_checks = [], []
    # Independently bind state identity to each immutable patch label, beyond
    # checking just a table's grand total. Pair semantic keys also replay 3B.
    for task in tasks.to_dict("records"):
        out = stability.latest(task["task_id"])
        if out is None:
            continue
        geometry = out / "geometry"
        patch = pd.read_parquet(geometry / "patch_statistics.parquet")
        states = pd.read_csv(geometry / "state_areas.tsv", sep="\t").set_index("state_id")
        fields = ["pixel_count", "old_interior_pixels", "v3_interior_pixels", "added_interior_pixels", "v3_retained_boundary_clearance_upper_pixels"]
        sums = patch.groupby("state_id")[fields].sum().reindex(range(20), fill_value=0)
        sums = sums.rename(columns={"pixel_count": "tissue_pixels"})
        state_identity_checks.append(np.array_equal(sums.to_numpy(np.int64), states.loc[range(20), sums.columns].to_numpy(np.int64)))
        pairs = pd.read_csv(geometry / "state_pair_areas.tsv", sep="\t").set_index(["state_a", "state_b"])
        prior_pairs = pd.read_csv(Path(task["v16_3b_output_dir"]) / "geometry/state_pair_areas.tsv", sep="\t").set_index(["state_a", "state_b"])
        expected_pairs = [(a, b) for a in range(20) for b in range(a + 1, 20)]
        pair_identity_checks.extend([set(pairs.index) == set(expected_pairs),
                                     np.array_equal(pairs.loc[expected_pairs, "old_interface_pixels"].to_numpy(np.int64),
                                                    prior_pairs.loc[expected_pairs, "interface_pixels"].to_numpy(np.int64)),
                                     bool((pairs.v3_interface_pixels == pairs.old_interface_pixels + pairs.added_interface_pixels).all()),
                                     bool((pairs.added_interface_pixels >= 0).all())])
    check("392_state_identity_patch_reductions", len(state_identity_checks) == 392 and all(state_identity_checks))
    check("392_pair_identity_original_replay_and_added_conservation", len(pair_identity_checks) == 392 * 4 and all(pair_identity_checks))
    for role, expected_n in (("training", 356), ("old_reference", 6)):
        manifest = tasks[tasks.kind.eq("baseline") & tasks.role.eq(role)]
        patient = pd.read_csv(c.RESULT / f"{role}_patient_roles.tsv", sep="\t")
        check(role + "_patient_identity_and_separation", len(patient) == expected_n
              and set(patient.patient_id) == set(manifest.patient_id)
              and patient.role.eq(role).all() and patient.patient_id.nunique() == expected_n)
        base = {}
        for record in manifest.to_dict("records"):
            out = stability.latest(record["task_id"])
            if out is None:
                continue
            value = _summary(out)
            base[record["patient_id"]] = value
        if len(base) != expected_n:
            continue
        extra_checks = []
        for label in ("old_interior", "v3_interior", "added_interior", "old_interface", "v3_interface", "added_interface", "added_core"):
            absolute = []
            for value in base.values():
                if label == "added_core":
                    area = int(value["added_interior_pixels"]) + int(value["added_interface_pixels"])
                else:
                    area = int(value[label + "_pixels"])
                absolute.append(area)
            fractional = [area / int(value["pixel_count"]) for area, value in zip(absolute, base.values())]
            reported_dist = census_json[role]["patient_equal"][label + "_fraction"]
            extra_checks.extend([near(reported_dist["mean"], sum(fractional) / expected_n),
                                 reported_dist["zero"] == sum(x == 0 for x in absolute),
                                 reported_dist["missing"] == 0])
            for name, values in (("absolute_area", absolute), ("patient_support_normalized", fractional)):
                total = sum(values)
                reported = census_json[role]["area_concentration"][label][name]
                extra_checks.extend([near(reported["max_patient_share"], max(values) / total if total else None),
                                     near(reported["top5_patient_share"], sum(sorted(values)[-5:]) / total if total else None),
                                     near(reported["HHI"], sum(x*x for x in values) / (total*total) if total else None)])
        check(role + "_added_support_and_overall_area_concentration", all(extra_checks), scalar_comparisons=len(extra_checks))
        for version in ("old", "v3"):
            for tissue_role in ROLES:
                column = version + "_" + tissue_role + "_pixels"
                actual = patient.set_index("patient_id")[column].to_dict()
                check(role + "_" + column + "_from_task_sums", all(int(actual[key]) == int(value[column]) for key, value in base.items()))
                fractions = [int(value[column]) / int(value["pixel_count"]) for value in base.values()]
                reported = census_json[role]["patient_equal"][version + "_" + tissue_role + "_fraction"]
                ordered = sorted(fractions)
                median = (ordered[(expected_n - 1) // 2] + ordered[expected_n // 2]) / 2
                def quantile(q):
                    position = (expected_n - 1) * q
                    lower, upper = math.floor(position), math.ceil(position)
                    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])
                check(role + "_" + column + "_patient_equal_mean_median_zero",
                      near(reported["mean"], sum(fractions) / expected_n)
                      and near(reported["median"], median)
                      and near(reported["p10"], quantile(.1)) and near(reported["p90"], quantile(.9))
                      and reported["zero"] == sum(x == 0 for x in fractions)
                      and reported["missing"] == 0)
        for label, keys, expected_combinations, value_cols in (
                ("state", ["state_id"], 20, ["tissue_pixels", "old_interior_pixels", "v3_interior_pixels", "added_interior_pixels"]),
                ("state_pair", ["state_a", "state_b"], 190, ["old_interface_pixels", "v3_interface_pixels", "added_interface_pixels"])):
            detail = pd.read_csv(c.RESULT / f"{role}_patient_{label}_areas.tsv", sep="\t")
            aggregate = pd.read_csv(c.RESULT / f"{role}_{label}_summary.tsv", sep="\t")
            check(role + "_" + label + "_complete_zero_grid", len(detail) == expected_n * expected_combinations
                  and len(aggregate) == expected_combinations and not detail.duplicated(["patient_id", *keys]).any()
                  and detail.role.eq(role).all())
            expected_keys = {(i,) for i in range(20)} if label == "state" else {(a, b) for a in range(20) for b in range(a + 1, 20)}
            check(role + "_" + label + "_exact_registered_combinations",
                  set(map(tuple, aggregate[keys].to_numpy())) == expected_keys)
            source_checks = []
            indexed = detail.set_index(["patient_id", *keys])
            filename = "state_areas.tsv" if label == "state" else "state_pair_areas.tsv"
            for task in manifest.to_dict("records"):
                source = pd.read_csv(stability.latest(task["task_id"]) / "geometry" / filename, sep="\t")
                for value in source.to_dict("records"):
                    identity = (task["patient_id"], *(value[key] for key in keys))
                    delivered = indexed.loc[identity]
                    source_checks.extend(int(delivered[column]) == int(value[column]) for column in value_cols)
            check(role + "_" + label + "_patient_detail_matches_task_sources", all(source_checks), scalar_comparisons=len(source_checks))
            table_checks = []
            for record in aggregate.to_dict("records"):
                group = detail
                for key in keys:
                    group = group[group[key].eq(record[key])]
                for column in value_cols:
                    values = [int(x) for x in group[column]]
                    prefix = column.removesuffix("_pixels")
                    total = sum(values)
                    max_share = max(values) / total if total else None
                    top5 = sum(sorted(values)[-5:]) / total if total else None
                    hhi = sum(x * x for x in values) / (total * total) if total else None
                    table_checks.extend([record[prefix + "_nonzero_patients"] == sum(x > 0 for x in values),
                                         record[prefix + "_zero_patients"] == sum(x == 0 for x in values),
                                         record[prefix + "_missing_patients"] == 0,
                                         near(record[prefix + "_total_area_mm2"], total / 4e6),
                                         near(record[prefix + "_max_patient_share"], max_share),
                                         near(record[prefix + "_top5_patient_share"], top5),
                                         near(record[prefix + "_HHI"], hhi)])
            check(role + "_" + label + "_support_area_concentration", all(table_checks), scalar_comparisons=len(table_checks))
    for role in ("training", "old_reference"):
        path = c.RESULT / f"{role}_perturbation_patient_metrics.tsv"
        if not path.exists():
            check(role + "_15_perturbations_complete", False)
            continue
        patients = pd.read_csv(path, sep="\t")
        set_rows = pd.read_csv(c.RESULT / f"{role}_perturbation_baseline_set_metrics.tsv", sep="\t")
        transfer_rows = pd.read_csv(c.RESULT / f"{role}_perturbation_role_transfers.tsv", sep="\t")
        equal = pd.read_csv(c.RESULT / f"{role}_perturbation_patient_equal_summary.tsv", sep="\t")
        check(role + "_15_perturbations_complete", len(patients) == 15 and patients.role.eq(role).all()
              and patients.patient_id.nunique() == 3)
        ratio_checks = []
        for row in set_rows.to_dict("records"):
            n = int(row["baseline_pixels"])
            core = int(row["retained_core_pixels"])
            semantic = int(row["same_semantic_pixels"])
            ratio_checks.extend([near(row["core_retention"], core / n if n else None),
                                 near(row["same_semantic_retention"], semantic / n if n else None),
                                 near(row["common_core_conditional_semantic_agreement"], semantic / core if core else None),
                                 semantic <= core <= n])
        check(role + "_fixed_denominators_and_NA", all(ratio_checks), scalar_comparisons=len(ratio_checks))
        baseline_checks = []
        for patient_id, group in set_rows.groupby("patient_id"):
            baseline = _summary(stability.latest("baseline/" + str(group.wsi_id.iloc[0])))
            old_core = int(baseline["old_interior_pixels"]) + int(baseline["old_interface_pixels"])
            v3_core = int(baseline["v3_interior_pixels"]) + int(baseline["v3_interface_pixels"])
            expected = {"old_core": old_core, "old_core_under_v3": old_core,
                        "v3_core": v3_core, "added_core": v3_core - old_core,
                        "added_interior": int(baseline["added_interior_pixels"]),
                        "added_interface": int(baseline["added_interface_pixels"])}
            baseline_checks.extend(int(row.baseline_pixels) == expected[row.baseline_set] for row in group.itertuples())
        check(role + "_A_fixed_to_full_baseline_difference_across_all_variants", all(baseline_checks), scalar_comparisons=len(baseline_checks))
        transfer_checks = []
        for _, group in transfer_rows.groupby(["task_id", "baseline_contract_or_set", "from_role"]):
            n = int(group.baseline_role_pixels.iloc[0])
            transfer_checks.append(len(group) == 5 and int(group.transfer_pixels.sum()) == n)
            transfer_checks.extend(near(row.fraction_baseline_role, row.transfer_pixels / n if n else None)
                                   for row in group.itertuples())
        check(role + "_role_transfers_include_invalid", all(transfer_checks), scalar_comparisons=len(transfer_checks))
        mean_checks = []
        for row in equal.to_dict("records"):
            group = patients[patients.kind.eq(row["kind"]) & patients.variant.eq(row["variant"])]
            values = [float(x) for x in group[row["metric"]] if pd.notna(x)]
            mean_checks.extend([int(row["n"]) == len(values), int(row["missing"]) == len(group) - len(values),
                                near(row["mean"], sum(values) / len(values) if values else None)])
        check(role + "_perturbation_equal_patient_aggregation", all(mean_checks), scalar_comparisons=len(mean_checks))
    result = {"passed": all(row["passed"] for row in checks), "checks": checks,
              "created_UTC": c.now(), "scope": "independent scalar sums/counts/concentrations/NA, no geometry recomputation",
              "new_scientific_thresholds": 0}
    c.write_json(c.RESULT / "verification/summary_reductions.json", result)
    if not result["passed"]:
        raise AssertionError("delivered summary reductions failed: " + ", ".join(row["check"] for row in checks if not row["passed"]))
    return result
