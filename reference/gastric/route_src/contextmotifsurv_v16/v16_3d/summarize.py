"""Patient-equal semantic reliability and links to delivered cohort scalars.

Only the 30 new scalar count tables and the existing V16-3C scalar tables are
read here.  No geometry, support raster, token archive, or WSI is opened.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c


SET_NAMES = ("old_core", "v3_core", "added_core", "added_interior",
             "added_interface", "old_core_under_v3")
COUNTS = ("baseline_pixels", "supported_pixels", "retained_core_pixels",
          "same_role_pixels", "same_semantic_pixels")
FATES = ("lost_support_pixels", "excluded_with_support_pixels",
         "core_role_changed_pixels", "same_role_semantic_changed_pixels",
         "same_semantic_pixels")
RATES = ("support_retention", "core_retention", "same_role_retention",
         "same_semantic_retention", "lost_support_rate",
         "excluded_with_support_rate", "core_role_changed_rate",
         "same_role_semantic_changed_rate", "same_semantic_rate",
         "common_core_conditional_semantic_agreement")
SEMANTIC_KEYS = ("semantic_token", "semantic_role", "state_a", "state_b")
OLD_RESULT = c.ROOT / "results/v16_3c_tissue_role_v3_v1"


def semantic_catalog():
    rows = [{"semantic_token": 10 + state, "semantic_role": "interior",
             "state_a": state, "state_b": np.nan,
             "semantic_label": f"S{state:02d}"} for state in range(20)]
    rows.extend({"semantic_token": 100 + 20 * a + b,
                 "semantic_role": "interface", "state_a": a, "state_b": b,
                 "semantic_label": f"S{a:02d}-S{b:02d}"}
                for a in range(20) for b in range(a + 1, 20))
    return pd.DataFrame(rows)


def _distribution(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    result = {"n": int(len(valid)), "missing": int(len(values) - len(valid)),
              "zero": int(np.count_nonzero(valid == 0))}
    for name in ("mean", "median", "p10", "p90", "min", "max"):
        result[name] = np.nan
    if len(valid):
        result.update(mean=float(valid.mean()), median=float(np.median(valid)),
                      p10=float(np.quantile(valid, .1)),
                      p90=float(np.quantile(valid, .9)),
                      min=float(valid.min()), max=float(valid.max()))
    return result


def _table_path(task):
    value = task.get("table_path", "")
    if isinstance(value, str) and value:
        path = Path(value)
        if not path.is_absolute():
            path = c.ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"missing registered scalar table: {path}")
        return path
    for meta in reversed(sorted((c.RESULT / "tasks" / task["task_id"]).glob(
            "attempt*/attempt.json"))):
        if json.loads(meta.read_text()).get("status") == "complete":
            path = meta.parent / "semantic_counts.tsv"
            if path.exists():
                return path
    raise FileNotFoundError(f"no complete scalar table for {task['task_id']}")


def _check_counts_and_rates(frame):
    counts = frame[list(COUNTS)].to_numpy()
    if not np.isfinite(counts).all() or not np.equal(counts, counts.astype(np.int64)).all():
        raise AssertionError("semantic counts must be finite exact integers")
    counts = counts.astype(np.int64)
    if np.any(counts < 0) or np.any(counts[:, 1:] > counts[:, :-1]):
        raise AssertionError("semantic nested counts must be nonnegative and monotone")
    for index, name in enumerate(COUNTS):
        frame[name] = counts[:, index]
    fate_counts = np.column_stack((counts[:, :-1] - counts[:, 1:], counts[:, 4]))
    for index, name in enumerate(FATES):
        if name in frame and not np.array_equal(frame[name].to_numpy(), fate_counts[:, index]):
            raise AssertionError(f"stored fate differs from exact integer difference: {name}")
        frame[name] = fate_counts[:, index]
    if not np.array_equal(fate_counts.sum(axis=1), counts[:, 0]):
        raise AssertionError("five fates must partition the full fixed denominator")
    numerators = [counts[:, 1], counts[:, 2], counts[:, 3], counts[:, 4],
                  *[fate_counts[:, index] for index in range(5)], counts[:, 4]]
    denominators = [counts[:, 0]] * 9 + [counts[:, 2]]
    for name, numerator, denominator in zip(RATES, numerators, denominators):
        expected = np.divide(numerator, denominator,
                             out=np.full(len(frame), np.nan), where=denominator > 0)
        if name in frame and not np.allclose(frame[name].to_numpy(float), expected,
                                             rtol=1e-13, atol=1e-15, equal_nan=True):
            raise AssertionError(f"stored rate differs from its fixed denominator: {name}")
        frame[name] = expected
    frame["baseline_area_mm2"] = frame.baseline_pixels / 4e6
    frame["zero_denominator"] = frame.baseline_pixels.eq(0)
    return frame


def _load_counts():
    tasks = pd.read_csv(c.MANIFEST / "tasks_30.tsv", sep="\t", keep_default_na=False)
    if len(tasks) != 30 or tasks.task_id.duplicated().any():
        raise AssertionError("exactly 30 distinct registered comparisons are required")
    tables, inputs = [], []
    catalog = semantic_catalog().set_index("semantic_token")
    for task in tasks.to_dict("records"):
        path = _table_path(task)
        table = pd.read_csv(path, sep="\t")
        required = {"task_id", "kind", "variant", "patient_id", "wsi_id", "cohort",
                    "set_name", *SEMANTIC_KEYS, *COUNTS}
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f"{path}: missing scalar columns {sorted(missing)}")
        if len(table) != 6 * 210 or not table.task_id.eq(task["task_id"]).all():
            raise AssertionError(f"incorrect task or incomplete 6 x 210 catalog: {path}")
        if set(table.set_name) != set(SET_NAMES) or table.duplicated(
                ["set_name", "semantic_token"]).any():
            raise AssertionError(f"duplicate or missing fixed set/semantic rows: {path}")
        for name, group in table.groupby("set_name", sort=False):
            if set(group.semantic_token) != set(catalog.index):
                raise AssertionError(f"incomplete semantic catalog in {path}: {name}")
        decoded = catalog.loc[table.semantic_token]
        if (not np.array_equal(table.semantic_role, decoded.semantic_role)
                or not np.array_equal(table.state_a, decoded.state_a)
                or not np.allclose(table.state_b, decoded.state_b, equal_nan=True)):
            raise AssertionError(f"fixed semantic labels disagree with registered token convention: {path}")
        for key in ("kind", "variant", "patient_id", "wsi_id"):
            if key in task and not table[key].eq(task[key]).all():
                raise AssertionError(f"task metadata differs: {key}: {path}")
        expected_cohort = task.get("cohort", task.get("role"))
        if expected_cohort is not None and not table.cohort.eq(expected_cohort).all():
            raise AssertionError(f"registered patient cohort differs: {path}")
        table = _check_counts_and_rates(table)
        table["semantic_label"] = decoded.semantic_label.to_numpy()
        tables.append(table)
        inputs.append({"task_id": task["task_id"], "table_path": str(path),
                       "rows": len(table), "source": "new_semantic_scalar_counts"})
    frame = pd.concat(tables, ignore_index=True)
    if set(frame.cohort) != {"training", "old_reference"}:
        raise AssertionError("only training and old_reference panel cohorts are allowed")
    for cohort, part in frame.groupby("cohort"):
        identities = part[["patient_id", "wsi_id"]].drop_duplicates()
        if len(identities) != 3 or identities.patient_id.nunique() != 3:
            raise AssertionError(f"{cohort}: exactly three original panel patients required")
        comparisons = part[["task_id", "kind", "variant", "patient_id"]].drop_duplicates()
        if len(comparisons) != 15 or not comparisons.groupby("patient_id").size().eq(5).all():
            raise AssertionError(f"{cohort}: five original comparisons per patient required")
        if comparisons.duplicated(["kind", "variant", "patient_id"]).any():
            raise AssertionError("one comparison per patient within each variant is required")
    if set(frame.loc[frame.cohort.eq("training"), "patient_id"]) & set(
            frame.loc[frame.cohort.eq("old_reference"), "patient_id"]):
        raise AssertionError("development and old reference patients must remain disjoint")
    return frame, inputs


def _patient_baselines(frame):
    keys = ["cohort", "patient_id", "wsi_id", "set_name", "semantic_token"]
    groups = frame.groupby(keys, sort=False)
    if not groups.size().eq(5).all() or not groups.baseline_pixels.nunique().eq(1).all():
        raise AssertionError("baseline denominators changed across original perturbations")
    columns = [*keys, "semantic_role", "state_a", "state_b", "semantic_label",
               "baseline_pixels", "baseline_area_mm2", "zero_denominator"]
    baseline = frame[columns].drop_duplicates(keys).copy()
    for (_, _, token), group in baseline.groupby(
            ["cohort", "patient_id", "semantic_token"], sort=False):
        counts = group.set_index("set_name").baseline_pixels
        if (counts.old_core != counts.old_core_under_v3
                or counts.v3_core != counts.old_core + counts.added_core
                or counts.added_core != counts.added_interior + counts.added_interface):
            raise AssertionError(f"fixed baseline set identities failed: token={token}")
    return baseline


def _panel_support(baseline):
    result = []
    for (cohort, set_name, token), group in baseline.groupby(
            ["cohort", "set_name", "semantic_token"], sort=True):
        first = group.iloc[0]
        values = group.baseline_pixels
        row = {"cohort": cohort, "set_name": set_name,
               **{key: first[key] for key in (*SEMANTIC_KEYS, "semantic_label")},
               "panel_patients": int(len(group)),
               "panel_nonzero_patients": int(values.gt(0).sum()),
               "panel_zero_denominator_patients": int(values.eq(0).sum()),
               "panel_missing_patients": int(values.isna().sum()),
               "panel_baseline_pixels": int(values.sum()),
               "panel_baseline_area_mm2": float(values.sum() / 4e6),
               "panel_direct_baseline_evidence": bool(values.gt(0).any()),
               "panel_unmeasured": bool(values.eq(0).all()),
               "panel_nonzero_patient_ids": "|".join(sorted(group.loc[values.gt(0), "patient_id"])),
               "panel_random_sample": False}
        row.update({"panel_baseline_area_mm2_" + name: value
                    for name, value in _distribution(values / 4e6).items()})
        result.append(row)
    return pd.DataFrame(result)


def _patient_equal(frame):
    rows = []
    for identity, group in frame.groupby(
            ["cohort", "kind", "variant", "set_name", "semantic_token"], sort=True):
        if len(group) != 3 or group.patient_id.nunique() != 3:
            raise AssertionError("semantic variant summary must contain three distinct patients")
        first = group.iloc[0]
        row = {**dict(zip(("cohort", "kind", "variant", "set_name", "semantic_token"), identity)),
               **{key: first[key] for key in ("semantic_role", "state_a", "state_b", "semantic_label")},
               "patients": 3,
               "evaluable_patients": int(group.baseline_pixels.gt(0).sum()),
               "zero_denominator_patients": int(group.baseline_pixels.eq(0).sum()),
               "missing_patients": int(group.baseline_pixels.isna().sum()),
               "common_core_evaluable_patients": int(group.retained_core_pixels.gt(0).sum()),
               "common_core_zero_denominator_patients": int(group.retained_core_pixels.eq(0).sum()),
               "patients_with_observed_semantic_loss": int((group.baseline_pixels > group.same_semantic_pixels).sum()),
               "any_observed_loss": bool((group.baseline_pixels > group.same_semantic_pixels).any()),
               "stability_acceptance_threshold": np.nan,
               "stability_accepted": np.nan,
               "random_panel_sample": False}
        for name in dict.fromkeys((*COUNTS, *FATES)):
            row["pooled_" + name] = int(group[name].sum())
        for metric in ("baseline_area_mm2", *RATES):
            for key, value in _distribution(group[metric]).items():
                row[metric + "_" + key] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _full356_scalars():
    """Preserve every delivered old/v3/added support and concentration column."""
    rows, paths = [], []
    for semantic_role, filename in (("interior", "training_state_summary.tsv"),
                                    ("interface", "training_state_pair_summary.tsv")):
        path = OLD_RESULT / filename
        table = pd.read_csv(path, sep="\t")
        if len(table) != (20 if semantic_role == "interior" else 190):
            raise AssertionError(f"incomplete delivered full356 scalar catalog: {path}")
        if not table.patients_denominator.eq(356).all() or not table.complete.eq(356).all():
            raise AssertionError("full356 delivered scalar cohort is incomplete")
        paths.append({"table_path": str(path), "rows": len(table),
                      "source": "delivered_full356_scalar_summary"})
        for original in table.to_dict("records"):
            if semantic_role == "interior":
                a, b = int(original["state_id"]), np.nan
                token = 10 + a
            else:
                a, b = int(original["state_a"]), int(original["state_b"])
                token = 100 + 20 * a + b
            row = {"semantic_token": token, "semantic_role": semantic_role,
                   "state_a": a, "state_b": b, "full356_source_table": str(path)}
            for name, value in original.items():
                if name not in ("state_id", "state_a", "state_b"):
                    row["full356_" + name] = value
            # Unified aliases retain the role-specific originals immediately above.
            for version in ("old", "v3", "added"):
                prefix = version + "_" + semantic_role + "_"
                for name, value in original.items():
                    if name.startswith(prefix):
                        row["full356_" + version + "_" + name.removeprefix(prefix)] = value
            rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame) != 210 or frame.semantic_token.duplicated().any():
        raise AssertionError("full356 scalar semantic keys are not one-to-one")
    frame = frame.merge(semantic_catalog()[["semantic_token", "semantic_label"]],
                        on="semantic_token", validate="one_to_one")
    if set(frame.semantic_token) != set(semantic_catalog().semantic_token):
        raise AssertionError("full356 scalar keys do not cover all 20/190 semantics")
    return frame, paths


def _verify_panel_baseline_scalars(baseline):
    """Match the six panel baselines to existing per-patient delivered scalars."""
    checks, sources = [], []
    for cohort in ("training", "old_reference"):
        part = baseline[baseline.cohort.eq(cohort)]
        panel = set(part.patient_id)
        for semantic_role, suffix in (("interior", "state"), ("interface", "state_pair")):
            path = OLD_RESULT / f"{cohort}_patient_{suffix}_areas.tsv"
            key_columns = ["state_id"] if semantic_role == "interior" else ["state_a", "state_b"]
            value_columns = [version + "_" + semantic_role + "_pixels"
                             for version in ("old", "v3", "added")]
            table = pd.read_csv(path, sep="\t", usecols=["patient_id", *key_columns, *value_columns])
            table = table[table.patient_id.isin(panel)].copy()
            if semantic_role == "interior":
                table["semantic_token"] = table.state_id + 10
            else:
                table["semantic_token"] = 100 + 20 * table.state_a + table.state_b
            original = table.set_index(["patient_id", "semantic_token"])
            if not original.index.is_unique:
                raise AssertionError("delivered patient scalar keys must be unique")
            matched = part[part.semantic_role.eq(semantic_role)]
            for row in matched.to_dict("records"):
                set_name = row["set_name"]
                version = ("old" if set_name.startswith("old_core") else
                           "v3" if set_name == "v3_core" else "added")
                expected = int(original.loc[(row["patient_id"], row["semantic_token"]),
                                            version + "_" + semantic_role + "_pixels"])
                if (set_name == "added_interior" and semantic_role == "interface") or (
                        set_name == "added_interface" and semantic_role == "interior"):
                    expected = 0
                if int(row["baseline_pixels"]) != expected:
                    raise AssertionError(f"new fixed baseline differs from delivered scalar: {row['patient_id']} / {set_name} / {row['semantic_token']}")
            checks.append({"cohort": cohort, "semantic_role": semantic_role,
                           "checked_scalar_equalities": len(matched), "passed": True})
            sources.append({"table_path": str(path), "source": "delivered_patient_scalars",
                            "selected_panel_patients": sorted(panel), "selected_rows": len(table)})
    return checks, sources


def _coverage_gaps(panel, full356):
    added = panel[panel.cohort.eq("training") & panel.set_name.eq("added_core")]
    joined = added.merge(full356.drop(columns=["semantic_role", "state_a", "state_b", "semantic_label"]),
                         on="semantic_token", validate="one_to_one")
    joined["full356_added_supported"] = joined.full356_added_nonzero_patients.gt(0)
    joined["full356_v3_supported"] = joined.full356_v3_nonzero_patients.gt(0)
    joined["full356_added_supported_but_panel_A_zero"] = (
        joined.full356_added_supported & joined.panel_unmeasured)
    joined["full356_v3_supported_but_panel_A_zero"] = (
        joined.full356_v3_supported & joined.panel_unmeasured)
    joined["A_coverage_status"] = np.where(joined.panel_direct_baseline_evidence,
        "panel_has_direct_A_evidence", np.where(joined.full356_added_supported,
        "full356_added_supported_panel_A_unmeasured", "no_full356_added_support"))
    joined["unmeasured_retention_is_NA"] = True
    joined["acceptance_status"] = "not_assessed_no_preregistered_threshold"
    joined["panel_is_representative_of_full356"] = False
    return joined


def _reliability_join(summary, panel, full356):
    training = summary[summary.cohort.eq("training")]
    support_cols = [column for column in panel if column.startswith("panel_")]
    result = training.merge(panel.loc[panel.cohort.eq("training"),
                                      ["set_name", "semantic_token", *support_cols]],
                            on=["set_name", "semantic_token"], validate="many_to_one")
    result = result.merge(full356.drop(columns=["semantic_role", "state_a", "state_b", "semantic_label"]),
                          on="semantic_token", validate="many_to_one")
    result["direct_evidence_status"] = np.where(result.evaluable_patients.eq(0),
        "unmeasured_NA", np.where(result.any_observed_loss,
        "direct_evidence_with_observed_semantic_loss", "direct_evidence_no_observed_semantic_loss"))
    outside_set = ((result.set_name.eq("added_interior") & result.semantic_role.eq("interface"))
                   | (result.set_name.eq("added_interface") & result.semantic_role.eq("interior")))
    result["semantic_applicable_to_set"] = ~outside_set
    result.loc[outside_set, "direct_evidence_status"] = "outside_fixed_set_definition_NA"
    result["observed_loss_is_acceptance_threshold"] = False
    result["no_observed_loss_is_proof_of_stability"] = False
    result["full356_supported_but_panel_set_empty"] = False
    for set_name in SET_NAMES:
        version = ("old" if set_name.startswith("old_core") else
                   "v3" if set_name == "v3_core" else "added")
        mask = result.set_name.eq(set_name)
        applicable = np.ones(len(result), dtype=bool)
        if set_name == "added_interior":
            applicable = result.semantic_role.eq("interior")
        elif set_name == "added_interface":
            applicable = result.semantic_role.eq("interface")
        result.loc[mask, "full356_supported_but_panel_set_empty"] = (
            result.loc[mask, "full356_" + version + "_nonzero_patients"].gt(0)
            & result.loc[mask, "evaluable_patients"].eq(0)
            & np.asarray(applicable)[mask])
    return result


def run():
    """Write cohort-separated scalar summaries after all 30 tasks complete."""
    c.assert_authorized()
    frame, inputs = _load_counts()
    baseline = _patient_baselines(frame)
    panel = _panel_support(baseline)
    summary = _patient_equal(frame)
    full356, scalar_inputs = _full356_scalars()
    baseline_checks, patient_scalar_inputs = _verify_panel_baseline_scalars(baseline)
    gaps = _coverage_gaps(panel, full356)
    joined = _reliability_join(summary, panel, full356)
    for cohort in ("training", "old_reference"):
        for table, filename in ((baseline, "patient_baseline_semantic_support.tsv"),
                                (panel, "panel_semantic_support.tsv"),
                                (summary, "patient_equal_semantic_summary.tsv")):
            c.write_tsv(c.RESULT / f"{cohort}_{filename}", table[table.cohort.eq(cohort)])
    c.write_tsv(c.RESULT / "training_full356_semantic_support_concentration.tsv", full356)
    c.write_tsv(c.RESULT / "training_panel_coverage_gaps.tsv", gaps)
    c.write_tsv(c.RESULT / "training_panel_full356_reliability_join.tsv", joined)
    c.write_tsv(c.RESULT / "summary_scalar_inputs.tsv", [*inputs, *scalar_inputs, *patient_scalar_inputs])
    coverage = {}
    for semantic_role, group in gaps.groupby("semantic_role"):
        unmeasured = group.full356_added_supported_but_panel_A_zero
        total_area = float(group.full356_added_total_area_mm2.sum())
        uncovered_area = float(group.loc[unmeasured, "full356_added_total_area_mm2"].sum())
        coverage[semantic_role] = {
            "semantic_count": len(group),
            "full356_added_supported_semantics": int(group.full356_added_supported.sum()),
            "panel_A_supported_semantics": int(group.panel_direct_baseline_evidence.sum()),
            "full356_added_supported_panel_A_unmeasured_semantics": int(unmeasured.sum()),
            "panel_A_nonzero_patients_distribution": _distribution(group.panel_nonzero_patients),
            "full356_total_added_area_mm2": total_area,
            "full356_added_area_in_panel_A_unmeasured_semantics_mm2": uncovered_area,
            "full356_added_area_fraction_in_panel_A_unmeasured_semantics": uncovered_area / total_area if total_area else None,
            "area_fraction_is_descriptive_not_patient_equal_reliability": True,
            "unmeasured_semantics": group.loc[unmeasured, "semantic_label"].tolist(),
        }
    receipt = {
        "created_UTC": c.now(), "comparisons": 30, "source_scalar_rows": len(frame),
        "panel_patients_by_cohort": {cohort: int(part.patient_id.nunique())
                                    for cohort, part in frame.groupby("cohort")},
        "patient_equal_semantic_rows_by_cohort": {cohort: len(part)
                                                for cohort, part in summary.groupby("cohort")},
        "patient_baseline_scalar_exact_checks": baseline_checks,
        "full356_semantics": len(full356), "training_reliability_join_rows": len(joined),
        "coverage": coverage,
        "all_20_states_and_190_pairs_retained": True,
        "zero_denominator_rates_are_NA": True,
        "patient_equal_means_use_only_nonzero_denominator_patients": True,
        "conditional_core_rates_separately_denominated": True,
        "missing_input_tables": [], "scientific_acceptance_threshold": None,
        "no_observed_loss_does_not_establish_stability": True,
        "full356_inputs_are_existing_delivered_scalars_only": True,
        "training_and_old_reference_strictly_separate": True,
        "no_added_patient_or_perturbation": True,
        "panel_is_nonrandom": True,
    }
    c.write_json(c.RESULT / "semantic_summary_receipt.json", receipt)
    return receipt
