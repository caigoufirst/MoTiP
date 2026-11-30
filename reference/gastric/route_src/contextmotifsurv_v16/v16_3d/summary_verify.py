"""Independent standard-library checks of patient weighting and scalar joins.

This module does not import the summarizer, recompute concentration statistics,
or open any token, raster, WSI, geometry, label, or feature asset.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import math
from pathlib import Path

from . import common as c


SETS = ("old_core", "v3_core", "added_core", "added_interior",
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
NA = {"", "NA", "NaN", "nan", "None", "null"}


def _rows(path):
    with Path(path).open(newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def _integer(value):
    # Counts from the new computation must be integer text, never rounded floats.
    return int(value)


def _number(value):
    if value is None or str(value) in NA:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise AssertionError(f"nonfinite value in delivered scalar output: {value}")
    return result


def _same(actual, expected, label):
    if expected is None:
        if actual is not None and str(actual) not in NA:
            raise AssertionError(f"expected explicit missing scalar {label}: {actual}")
        return
    number = _number(actual)
    if number is None or not math.isclose(number, float(expected), rel_tol=1e-12, abs_tol=1e-15):
        raise AssertionError(f"scalar mismatch {label}: {actual} != {expected}")


def _same_cell(actual, expected, label):
    if expected in NA:
        _same(actual, None, label)
        return
    try:
        number = float(expected)
    except ValueError:
        if actual != expected:
            raise AssertionError(f"linked source text differs {label}: {actual!r} != {expected!r}")
    else:
        _same(actual, number, label)


def _boolean(value):
    if value not in ("True", "False"):
        raise AssertionError(f"expected explicit boolean, got {value!r}")
    return value == "True"


def _token_keys():
    # Independently enumerate the registered fixed G20 keys.
    return ({10 + state: ("interior", state, None) for state in range(20)}
            | {100 + 20 * a + b: ("interface", a, b)
               for a in range(20) for b in range(a + 1, 20)})


def _key(row):
    return (row["kind"], row["variant"], row["set_name"], _integer(row["semantic_token"]))


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _patient_rates(counts):
    baseline, support, core, role, semantic = counts
    return ([_ratio(x, baseline) for x in (support, core, role, semantic,
            baseline - support, support - core, core - role, role - semantic, semantic)]
            + [_ratio(semantic, core)])


def _reduce(values):
    valid = [value for value in values if value is not None]
    return {"n": len(valid), "missing": len(values) - len(valid),
            "mean": math.fsum(valid) / len(valid) if valid else None,
            "min": min(valid) if valid else None,
            "max": max(valid) if valid else None}


def _weighting_counterexamples():
    # Patient 2 has ten times patient 1's area; patient 3 has no baseline A.
    counts = [(10, 8, 6, 5, 4), (100, 80, 60, 50, 0), (0, 0, 0, 0, 0)]
    rates = [_patient_rates(row) for row in counts]
    semantic = _reduce([row[3] for row in rates])
    conditional = _reduce([row[9] for row in rates])
    assert semantic == {"n": 2, "missing": 1, "mean": .2, "min": 0.0, "max": .4}
    assert conditional["n"] == 2 and conditional["missing"] == 1
    assert math.isclose(conditional["mean"], 1 / 3)
    assert not math.isclose(semantic["mean"], 4 / 110)
    assert _patient_rates((10, 8, 6, 5, 4))[3] == .4
    assert not math.isclose(.4, 4 / 8)  # Lost support stays in the denominator.
    no_core = _patient_rates((10, 5, 0, 0, 0))
    assert no_core[3] == 0 and no_core[9] is None
    assert all(value is None for value in _patient_rates((0, 0, 0, 0, 0)))
    return {"passed": True,
            "unequal_patient_areas": [10, 100, 0],
            "patient_equal_semantic_mean": semantic["mean"],
            "area_pooled_semantic_rate_not_used": 4 / 110,
            "evaluable_patients": 2, "NA_patients": 1,
            "conditional_core_patient_equal_mean": conditional["mean"],
            "support_loss_is_failure_in_full_A_denominator": True,
            "empty_core_conditional_rate_is_NA": True}


def _cohort_summary(result, cohort):
    groups = defaultdict(list)
    baselines = {}
    repetitions = defaultdict(int)
    patients = set()
    row_count = 0
    catalog = _token_keys()
    for row in _rows(result / f"{cohort}_patient_semantic_counts.tsv"):
        if row["cohort"] != cohort:
            raise AssertionError("cohort contamination in patient scalar table")
        token = _integer(row["semantic_token"])
        role, state_a, state_b = catalog[token]
        if row["semantic_role"] != role:
            raise AssertionError("semantic role differs from fixed token")
        _same(row["state_a"], state_a, "state_a")
        _same(row["state_b"], state_b, "state_b")
        counts = tuple(_integer(row[name]) for name in COUNTS)
        if any(value < 0 for value in counts) or any(a < b for a, b in zip(counts, counts[1:])):
            raise AssertionError("invalid nested source counts")
        patient = row["patient_id"]
        groups[_key(row)].append((patient, counts))
        patients.add(patient)
        baseline_key = (patient, row["set_name"], token)
        if baseline_key in baselines and baselines[baseline_key] != counts[0]:
            raise AssertionError("baseline changed across perturbations")
        baselines[baseline_key] = counts[0]
        repetitions[baseline_key] += 1
        row_count += 1
    if row_count != 18900 or len(groups) != 6300 or len(patients) != 3:
        raise AssertionError(f"unexpected {cohort} patient/group count")
    if len(baselines) != 3780 or set(repetitions.values()) != {5}:
        raise AssertionError("five perturbations must reduce to one baseline per patient and semantic")
    seen = set()
    reductions = 0
    summary_rows = {}
    for row in _rows(result / f"{cohort}_patient_equal_semantic_summary.tsv"):
        key = _key(row)
        if key in seen or key not in groups or row["cohort"] != cohort:
            raise AssertionError("duplicate, unexpected, or mixed-cohort summary key")
        seen.add(key)
        records = groups[key]
        if len(records) != 3 or len({patient for patient, _ in records}) != 3:
            raise AssertionError("summary group does not contain three independent patients")
        counts = [values for _, values in records]
        rates = [_patient_rates(values) for values in counts]
        _same(row["patients"], 3, f"{key}:patients")
        evaluable = sum(values[0] > 0 for values in counts)
        _same(row["evaluable_patients"], evaluable, f"{key}:evaluable_patients")
        _same(row["zero_denominator_patients"], 3 - evaluable, f"{key}:zero_denominator_patients")
        _same(row["missing_patients"], 0, f"{key}:missing_patients")
        core_n = sum(values[2] > 0 for values in counts)
        _same(row["common_core_evaluable_patients"], core_n, f"{key}:common_core_evaluable_patients")
        _same(row["common_core_zero_denominator_patients"], 3 - core_n, f"{key}:common_core_zero_denominator_patients")
        losses = sum(values[0] > values[4] for values in counts)
        _same(row["patients_with_observed_semantic_loss"], losses, f"{key}:observed_loss_n")
        if _boolean(row["any_observed_loss"]) != bool(losses):
            raise AssertionError("descriptive observed-loss flag differs from integers")
        for column, metric in enumerate(RATES):
            expected = _reduce([patient[column] for patient in rates])
            for suffix, value in expected.items():
                _same(row[metric + "_" + suffix], value, f"{key}:{metric}_{suffix}")
                reductions += 1
        for index, name in enumerate(COUNTS):
            _same(row["pooled_" + name], sum(values[index] for values in counts), f"{key}:pooled_{name}")
        for index, name in enumerate(FATES[:4]):
            _same(row["pooled_" + name], sum(values[index] - values[index + 1]
                                               for values in counts), f"{key}:pooled_{name}")
        if row["stability_acceptance_threshold"] not in NA or row["stability_accepted"] not in NA:
            raise AssertionError("an unregistered stability threshold or acceptance was introduced")
        summary_rows[key] = row
    if seen != set(groups):
        raise AssertionError("summary does not preserve every original set and semantic")
    return ({"cohort": cohort, "source_patient_rows": row_count,
             "patient_semantic_variant_groups": len(groups),
             "independent_rate_reduction_equalities": reductions,
             "patients": sorted(patients), "distinct_baselines": len(baselines),
             "perturbation_repetitions_per_baseline": 5, "passed": True},
            baselines, summary_rows)


def _panel_and_baseline(result, cohort, baselines):
    seen = set()
    for row in _rows(result / f"{cohort}_patient_baseline_semantic_support.tsv"):
        key = (row["patient_id"], row["set_name"], _integer(row["semantic_token"]))
        if key in seen or key not in baselines or row["cohort"] != cohort:
            raise AssertionError("invalid distinct patient baseline output key")
        seen.add(key)
        _same(row["baseline_pixels"], baselines[key], f"{key}:deduplicated_baseline")
        _same(row["baseline_area_mm2"], baselines[key] / 4e6, f"{key}:deduplicated_area")
    if seen != set(baselines):
        raise AssertionError("patient baseline output omitted a fixed semantic")
    expected = defaultdict(list)
    for (patient, set_name, token), count in baselines.items():
        expected[(set_name, token)].append((patient, count))
    panel = {}
    for row in _rows(result / f"{cohort}_panel_semantic_support.tsv"):
        key = (row["set_name"], _integer(row["semantic_token"]))
        if key in panel or key not in expected or row["cohort"] != cohort:
            raise AssertionError("invalid panel semantic support key")
        patients = expected[key]
        nonzero = sum(count > 0 for _, count in patients)
        total = sum(count for _, count in patients)
        for column, value in (("panel_patients", 3), ("panel_nonzero_patients", nonzero),
                              ("panel_zero_denominator_patients", 3 - nonzero),
                              ("panel_missing_patients", 0), ("panel_baseline_pixels", total),
                              ("panel_baseline_area_mm2", total / 4e6)):
            _same(row[column], value, f"{key}:{column}")
        if (_boolean(row["panel_direct_baseline_evidence"]) != bool(nonzero)
                or _boolean(row["panel_unmeasured"]) != (nonzero == 0)):
            raise AssertionError("panel NA/direct-evidence indicator differs from baseline counts")
        patient_ids = "|".join(sorted(patient for patient, count in patients if count > 0))
        if row["panel_nonzero_patient_ids"] != patient_ids:
            raise AssertionError("panel supported patient identities differ")
        panel[key] = row
    if set(panel) != set(expected):
        raise AssertionError("panel support does not preserve all 6 x 210 semantics")
    return panel


def _full356_sources(root, result):
    # Copy and check source scalar cells by key; do not calculate concentration.
    expected = {}
    for role, filename in (("interior", "training_state_summary.tsv"),
                            ("interface", "training_state_pair_summary.tsv")):
        path = root / "results/v16_3c_tissue_role_v3_v1" / filename
        count = 0
        for row in _rows(path):
            if role == "interior":
                a = _integer(row["state_id"])
                token = 10 + a
            else:
                a, b = _integer(row["state_a"]), _integer(row["state_b"])
                token = 100 + 20 * a + b
            if token in expected:
                raise AssertionError("duplicate source semantic key")
            linked = {"full356_" + key: value for key, value in row.items()
                      if key not in ("state_id", "state_a", "state_b")}
            for version in ("old", "v3", "added"):
                prefix = version + "_" + role + "_"
                for key, value in row.items():
                    if key.startswith(prefix):
                        linked["full356_" + version + "_" + key[len(prefix):]] = value
            linked["full356_source_table"] = str(path)
            expected[token] = linked
            count += 1
        if count != (20 if role == "interior" else 190):
            raise AssertionError("source scalar table incomplete")
    if set(expected) != set(_token_keys()):
        raise AssertionError("delivered full356 scalar catalog incomplete")
    actual = {}
    cells = 0
    for row in _rows(result / "training_full356_semantic_support_concentration.tsv"):
        token = _integer(row["semantic_token"])
        if token in actual or token not in expected:
            raise AssertionError("duplicate or extra full356 linked semantic key")
        for column, value in expected[token].items():
            _same_cell(row[column], value, f"{token}:full356:{column}")
            cells += 1
        actual[token] = row
    if set(actual) != set(expected):
        raise AssertionError("full356 linked table omitted a semantic key")
    return actual, cells


def _coverage_and_join(result, panel, full356, summary):
    catalog = _token_keys()
    gap_seen = set()
    gap_counts = defaultdict(lambda: {"all_semantics": 0, "direct_A_semantics": 0,
                                      "full356_added_supported_panel_A_unmeasured": 0})
    cells = 0
    for row in _rows(result / "training_panel_coverage_gaps.tsv"):
        token = _integer(row["semantic_token"])
        if token in gap_seen or token not in catalog:
            raise AssertionError("duplicate or extra coverage gap key")
        gap_seen.add(token)
        support = panel[("added_core", token)]
        for column, value in support.items():
            _same_cell(row[column], value, f"{token}:coverage_panel:{column}")
            cells += 1
        for column, value in full356[token].items():
            _same_cell(row[column], value, f"{token}:coverage_full356:{column}")
            cells += 1
        nonzero = int(float(support["panel_nonzero_patients"]))
        added_support = float(full356[token]["full356_added_nonzero_patients"]) > 0
        v3_support = float(full356[token]["full356_v3_nonzero_patients"]) > 0
        gap = added_support and nonzero == 0
        if (_boolean(row["full356_added_supported_but_panel_A_zero"]) != gap
                or _boolean(row["full356_v3_supported_but_panel_A_zero"]) != (v3_support and nonzero == 0)):
            raise AssertionError("coverage gap flag differs from source support and baseline")
        status = ("panel_has_direct_A_evidence" if nonzero else
                  "full356_added_supported_panel_A_unmeasured" if added_support else
                  "no_full356_added_support")
        if row["A_coverage_status"] != status:
            raise AssertionError("coverage status differs from independent scalar classification")
        role = catalog[token][0]
        gap_counts[role]["all_semantics"] += 1
        gap_counts[role]["direct_A_semantics"] += nonzero > 0
        gap_counts[role]["full356_added_supported_panel_A_unmeasured"] += gap
    if gap_seen != set(catalog):
        raise AssertionError("coverage table omitted fixed semantics")
    seen = set()
    for row in _rows(result / "training_panel_full356_reliability_join.tsv"):
        key = _key(row)
        if key in seen or key not in summary:
            raise AssertionError("duplicate or extra reliability join key")
        seen.add(key)
        token, set_name = key[3], key[2]
        for column, value in summary[key].items():
            _same_cell(row[column], value, f"{key}:joined_summary:{column}")
            cells += 1
        for column, value in full356[token].items():
            _same_cell(row[column], value, f"{key}:joined_full356:{column}")
            cells += 1
        for column, value in panel[(set_name, token)].items():
            if column.startswith("panel_"):
                _same_cell(row[column], value, f"{key}:joined_panel:{column}")
                cells += 1
        role = catalog[token][0]
        outside = (set_name == "added_interior" and role == "interface") or (
            set_name == "added_interface" and role == "interior")
        evaluable = float(row["evaluable_patients"]) > 0
        loss = float(row["patients_with_observed_semantic_loss"]) > 0
        status = ("outside_fixed_set_definition_NA" if outside else
                  "unmeasured_NA" if not evaluable else
                  "direct_evidence_with_observed_semantic_loss" if loss else
                  "direct_evidence_no_observed_semantic_loss")
        if row["direct_evidence_status"] != status:
            raise AssertionError("joined direct evidence status differs")
        version = ("old" if set_name.startswith("old_core") else
                   "v3" if set_name == "v3_core" else "added")
        supported = float(full356[token]["full356_" + version + "_nonzero_patients"]) > 0
        if _boolean(row["full356_supported_but_panel_set_empty"]) != (supported and not evaluable and not outside):
            raise AssertionError("set-specific full356/panel gap differs")
        if _boolean(row["no_observed_loss_is_proof_of_stability"]):
            raise AssertionError("absence of observed loss was converted to proof of stability")
    if seen != set(summary) or len(seen) != 6300:
        raise AssertionError("reliability join did not preserve all 6 x 210 x 5 keys")
    return {"coverage_rows": len(gap_seen), "reliability_join_rows": len(seen),
            "source_cell_equalities": cells, "coverage_by_semantic_role": dict(gap_counts),
            "concentration_recomputed": False, "passed": True}


def verify(root=None):
    root = Path(root) if root is not None else c.ROOT
    result = root / "results" / c.RUN_ID
    fixture = _weighting_counterexamples()
    cohort_receipts = []
    training_panel = training_summary = None
    for cohort in ("training", "old_reference"):
        receipt, baselines, summary = _cohort_summary(result, cohort)
        panel = _panel_and_baseline(result, cohort, baselines)
        receipt["panel_support_rows"] = len(panel)
        cohort_receipts.append(receipt)
        if cohort == "training":
            training_panel, training_summary = panel, summary
    full356, scalar_cells = _full356_sources(root, result)
    joins = _coverage_and_join(result, training_panel, full356, training_summary)
    receipt = {"created_UTC": c.now(), "passed": True,
               "method": "independent standard-library csv/math reduction; no summarizer import",
               "cohorts": cohort_receipts, "bounded_denominator_counterexamples": fixture,
               "full356_source_scalar_cell_equalities": scalar_cells,
               "coverage_and_reliability_join": joins,
               "large_token_geometry_raster_WSI_inputs_read": False,
               "full356_concentration_recomputed": False,
               "threshold_or_scientific_acceptance_added": False}
    c.write_json(result / "verification/independent_summary_reductions.json", receipt)
    return receipt


def run():
    c.assert_authorized()
    return verify()
