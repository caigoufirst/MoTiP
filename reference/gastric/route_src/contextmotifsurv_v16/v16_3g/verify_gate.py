"""Independent scalar-only audit of the registered V16-3G D work limit.

No feature, raster, geometry block, WSI, numpy, or production reducer is read.
Patient sets are rebuilt with Python sets.  Patient-weighted work-limit rates
use exact Fraction arithmetic from integer pixel counts; floating comparison
tolerance below applies only to presentation of the same reported numbers.
"""
from __future__ import annotations

import csv
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path


PANEL = {"TCGA-3M-AB47", "TCGA-BR-7703", "TCGA-CD-8524"}
VARIANTS = ("original", "dx000_dy056", "dx056_dy000", "dx056_dy056")
CONDITION_KEYS = ("B_any_possible_pair", "C_shift_state_and_coverage",
                  "C_small_regions_by_variant", "required_inputs_and_verification_complete")


def _json(path):
    return json.loads(Path(path).read_text())


def _table(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _flag(value):
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise ValueError(f"missing or invalid boolean: {value!r}")


def _count(value):
    if isinstance(value, bool):
        raise ValueError("boolean count")
    result = Fraction(str(value))
    if result.denominator != 1 or result < 0:
        raise ValueError("nonnegative integer pixel/count required")
    return int(result)


def _same_number(actual, exact):
    try:
        return (actual is not None and math.isfinite(float(actual))
                and math.isclose(float(actual), float(exact), rel_tol=1e-14, abs_tol=1e-15))
    except (ValueError, TypeError, OverflowError):
        return False


def _mean(values):
    if len(values) != 3:
        raise ValueError("three distinct patients required for each variant")
    return sum(values, Fraction(0)) / 3


class Audit:
    def __init__(self):
        self.checks = []
        self.missing = []

    def check(self, name, passed, detail=None):
        row = {"check": name, "passed": bool(passed)}
        if detail is not None:
            row["detail"] = detail
        self.checks.append(row)

    def read_json(self, path):
        path = Path(path)
        if not path.is_file():
            self.missing.append(str(path))
            return {}
        return _json(path)


def verify_gate(result_root, output_path=None):
    """Recompute all four prerequisites after ``gate_decision.json`` exists.

    ``gate_decision.json`` must contain exactly four boolean ``conditions``, a
    boolean ``D_authorized``, and ``conditional_geometry_status`` equal to
    ``not_run`` for a failed conjunction or ``pending`` for a passed one.  The
    initial gate remains frozen if an authorized D execution later completes.
    """
    root = Path(result_root)
    route = root.parents[1]
    manifest = route / "manifests" / root.name / "tasks_365.tsv"
    audit = Audit()
    gate = audit.read_json(root / "gate_decision.json")
    tasks = _table(manifest)
    baseline = [row for row in tasks if row["kind"] == "baseline"]
    initial = [row for row in tasks if _flag(row["initial_geometry"])]
    conditional = [row for row in tasks if not _flag(row["initial_geometry"])]
    patients = {row["patient_id"] for row in baseline}
    expected12 = {(patient, variant) for patient in PANEL for variant in VARIANTS}
    audit.check("fixed_365_tasks_356_baselines", len(tasks) == 365 and len({r["task_id"] for r in tasks}) == 365
                and len(baseline) == len(patients) == 356)
    audit.check("exact_3_by_4_initial_panel", len(initial) == 12
                and {(r["patient_id"], r["variant"]) for r in initial} == expected12)
    audit.check("exact_conditional_353_baselines", len(conditional) == 353
                and all(row["kind"] == "baseline" and row["patient_id"] not in PANEL for row in conditional))
    audit.check("development_roles_only", all(row["role"] == "training" for row in tasks))
    identity_complete = all(row["passed"] for row in audit.checks)

    screen = audit.read_json(root / "support_summary/support_screen.json")
    assignment_verify = audit.read_json(root / "verification/assignment_products/assignment_product_verification.json")
    assignment_numeric = audit.read_json(root / "verification/assignment/numeric_verification.json")
    state_rows = _table(root / "support_summary/patient_state_20.tsv")
    state_keys = [(row["patient_id"], _count(row["state_id"])) for row in state_rows]
    state_complete = (len(state_rows) == len(set(state_keys)) == 356*20
                      and set(state_keys) == {(patient, state) for patient in patients for state in range(20)}
                      and all(row["input_status"] == "complete" for row in state_rows))
    audit.check("complete_356_by_20_state_rows", state_complete)
    possible, maxima, individual = {}, {}, {}
    for arm in ("old", "probe"):
        sets = {state: set() for state in range(20)}
        try:
            for row in state_rows:
                state, patient = _count(row["state_id"]), row["patient_id"]
                present = _flag(row[arm + "_present"])
                area = Fraction(row[arm + "_area_um2"])
                if area < 0 or present != (area > 0):
                    raise ValueError("positive-area presence mismatch")
                if present:
                    sets[state].add(patient)
        except (ValueError, KeyError, ZeroDivisionError) as exc:
            state_complete = False
            audit.check(arm + "_presence_complete_finite_positive_area", False, str(exc))
        else:
            audit.check(arm + "_presence_complete_finite_positive_area", True)
        types = [sets[state] for state in range(20)]
        types.extend(sets[a] & sets[b] for a, b in combinations(range(20), 2))
        possible[arm], maxima[arm] = 0, 0
        individual[arm] = sum(len(item) >= 285 for item in types)
        for left, right in combinations(types, 2):
            common = len(left & right)
            maxima[arm] = max(maxima[arm], common)
            possible[arm] += int(len(left) >= 285 and len(right) >= 285 and common >= 250)
        arm_screen = screen.get(arm, {})
        audit.check(arm + "_all_210_types_21945_pairs_and_set_result", len(types) == 210
                    and arm_screen.get("types") == 210 and arm_screen.get("different_type_pairs") == 21945
                    and arm_screen.get("possible_pairs") == possible[arm]
                    and arm_screen.get("max_distinct_type_joint_patients") == maxima[arm]
                    and arm_screen.get("individually_possible_types") == individual[arm]
                    and assignment_verify.get("independent_possible_pairs", {}).get(arm) == possible[arm])
    audit.check("B_fixed_original_thresholds", screen.get("fixed_denominator") == 356
                and screen.get("individual_patient_requirement") == 285
                and screen.get("joint_patient_requirement") == 250)
    support_complete = (state_complete and screen.get("status") == "complete"
                        and screen.get("completed_baselines") == 356 and screen.get("failed_or_missing_baselines") == 0
                        and assignment_verify.get("status") == "passed" and assignment_verify.get("tasks_checked") == 365
                        and assignment_verify.get("fixed_denominator") == 356
                        and assignment_verify.get("independent_Python_set_pair_checks") == 43890
                        and assignment_verify.get("all_payload_rows_and_area_verified") is True
                        and assignment_numeric.get("status") == "passed")
    audit.check("assignment_and_Python_set_verification_complete", support_complete)
    assignments_complete = True
    for task in tasks:
        receipt = audit.read_json(Path(task["assignment_dir"]) / "assignment_summary.json")
        passed = (receipt.get("status") == "complete" and receipt.get("task_id") == task["task_id"]
                  and receipt.get("feature_order_and_exact_area_verified") is True
                  and receipt.get("finite_input_rows_checked") == receipt.get("n_patches")
                  and isinstance(receipt.get("n_patches"), int) and receipt["n_patches"] > 0)
        assignments_complete &= passed
        if not passed:
            audit.check("assignment_payload_receipt", False, task["task_id"])
    audit.check("all_365_assignment_receipts_complete", assignments_complete)

    preflight_names = ("owner_synthetic", "old_label_owner_bounded", "comparison_bounded")
    preflight = {name: audit.read_json(root / "verification" / (name + ".json")) for name in preflight_names}
    preflight_complete = all(value.get("passed") is True for value in preflight.values())
    audit.check("all_required_bounded_engineering_verifications", preflight_complete)
    comparison_verify = audit.read_json(root / "verification/comparison_products.json")
    comparison_checks = comparison_verify.get("tasks", [])
    verified_task_ids = [row.get("task", {}).get("task_id") for row in comparison_checks]
    comparisons_complete = (comparison_verify.get("passed") is True and comparison_verify.get("task_count") == 12
                            and comparison_verify.get("semantic_rows") == 7560
                            and len(set(verified_task_ids)) == 12
                            and set(verified_task_ids) == {row["task_id"] for row in initial}
                            and all(row.get("passed") is True for row in comparison_checks))
    audit.check("all_12_comparison_independent_verifications", comparisons_complete)
    geometry_complete = True
    small_by_variant = {variant: {} for variant in VARIANTS}
    comparison_by_variant = {variant: {} for variant in VARIANTS}
    for task in initial:
        task_id, patient, variant = task["task_id"], task["patient_id"], task["variant"]
        directory = Path(task["geometry_output_dir"])
        receipt = audit.read_json(directory / "attempt.json")
        verified = audit.read_json(directory / "verification.json")
        geometry = audit.read_json(Path(task["probe_geometry_dir"]) / "geometry_summary.json")
        samples = verified.get("samples", [])
        complete = (receipt.get("status") == "complete" and receipt.get("task_id") == task_id
                    and receipt.get("verification_passed") is True and verified.get("passed") is True
                    and verified.get("task_id") == task_id and bool(verified.get("checks"))
                    and all(value is True for value in verified.get("checks", {}).values())
                    and len(samples) == 3 and all(row.get("passed") is True for row in samples)
                    and geometry.get("status") == "complete" and geometry.get("task_id") == task_id
                    and geometry.get("area_conservation_exact") is True and geometry.get("D_changed_pixels") == 0)
        try:
            total, small = _count(geometry["pixel_count"]), _count(geometry["small_region_support_pixels"])
            fraction = Fraction(small, total)
            complete &= small <= total and _same_number(geometry["small_region_area_fraction"], fraction)
            small_by_variant[variant][patient] = fraction
        except (KeyError, ValueError, ZeroDivisionError):
            complete = False
        geometry_complete &= complete
        audit.check("initial_geometry_complete_and_scalar_area", complete, task_id)
        comparison_dir = root / "comparisons" / task_id / "attempt001"
        comp_receipt = audit.read_json(comparison_dir / "attempt.json")
        comp = audit.read_json(comparison_dir / "anchor_comparison.json")
        replay = audit.read_json(comparison_dir / "old_v3_anchor_replay.json")
        complete = (comp_receipt.get("status") == "complete" and comp_receipt.get("task_id") == task_id
                    and comp.get("task", {}).get("task_id") == task_id
                    and comp.get("same_D_coverage_equal") is True and comp.get("old_v3_anchor_replay_passed") is True
                    and replay.get("passed") is True and comp.get("fixed_baseline_denominators") is True
                    and comp.get("anchor_subsampling") is False and comp.get("state_rematching") is False)
        try:
            total = _count(comp["original_anchor_pixels"])
            common = _count(comp["common_anchor_pixels"])
            equal = _count(comp["probe"]["same_state_anchor_pixels"])
            coverage, agreement = Fraction(common, total), Fraction(equal, common)
            complete &= (0 <= equal <= common <= total
                         and comp["old_common_anchor_pixels"] == common == comp["probe_common_anchor_pixels"]
                         and _same_number(comp["coverage"], coverage)
                         and _same_number(comp["old"]["coverage"], coverage)
                         and _same_number(comp["probe"]["coverage"], coverage)
                         and _same_number(comp["probe"]["agreement"], agreement))
            comparison_by_variant[variant][patient] = (agreement, coverage)
        except (KeyError, ValueError, ZeroDivisionError):
            complete = False
        comparisons_complete &= complete
        audit.check("initial_full_anchor_comparison_complete", complete, task_id)
    panel_summary = audit.read_json(root / "comparison/panel_comparison_summary.json")
    geometry_summary = audit.read_json(root / "geometry_summary/initial/geometry_aggregate.json")
    published_shift = {row["variant"]: row for row in panel_summary.get("shifts", [])}
    published_small = {row["variant"]: row for row in geometry_summary.get("initial12_small_region_stops_by_variant", [])}
    shifts, small_regions = [], []
    shift_pass, small_pass, gate_metrics_complete = True, True, True
    for variant in VARIANTS:
        small_rows = small_by_variant[variant]
        if set(small_rows) != PANEL:
            small_pass = gate_metrics_complete = False
        else:
            mean, maximum = _mean(list(small_rows.values())), max(small_rows.values())
            passed = mean <= Fraction(35, 100) and maximum <= Fraction(75, 100)
            small_pass &= passed
            published = published_small.get(variant, {})
            audit.check("variant_small_region_exact_patient_weighting", published.get("fixed_patients") == 3
                        and published.get("completed_patients") == 3 and published.get("status") == "complete"
                        and published.get("mean_required_max") == .35 and published.get("any_patient_required_max") == .75
                        and _same_number(published.get("patient_equal_small_region_area_fraction"), mean)
                        and _same_number(published.get("any_patient_max_small_region_area_fraction"), maximum)
                        and published.get("small_region_stop_pass") is passed, variant)
            small_regions.append({"variant": variant, "patient_fractions": {p: float(small_rows[p]) for p in sorted(PANEL)},
                                  "patient_equal_mean": float(mean), "any_patient_max": float(maximum), "passed": passed})
        if variant == "original":
            continue
        values = comparison_by_variant[variant]
        if set(values) != PANEL:
            shift_pass = gate_metrics_complete = False
            continue
        agreement = _mean([values[patient][0] for patient in sorted(PANEL)])
        coverage = _mean([values[patient][1] for patient in sorted(PANEL)])
        passed = agreement >= Fraction(80, 100) and coverage >= Fraction(90, 100)
        shift_pass &= passed
        published = published_shift.get(variant, {})
        audit.check("shift_exact_patient_weighting_and_original_stoplines", published.get("patients") == 3
                    and _same_number(published.get("agreement_patient_mean"), agreement)
                    and _same_number(published.get("coverage_patient_mean"), coverage)
                    and published.get("agreement_ge_0p80") is (agreement >= Fraction(80, 100))
                    and published.get("coverage_ge_0p90") is (coverage >= Fraction(90, 100)), variant)
        shifts.append({"variant": variant, "patient_equal_agreement": float(agreement),
                       "patient_equal_coverage": float(coverage), "passed": passed})
    audit.check("no_required_gate_metric_NA", gate_metrics_complete)
    audit.check("all_same_D_coverage_equal", panel_summary.get("all_same_D_coverage_equal") is True)
    audit.check("published_shift_and_small_conjunctions", panel_summary.get("state_and_coverage_stoplines_passed") is shift_pass
                and geometry_summary.get("C_all_variant_small_region_stops_pass") is small_pass)
    required_complete = (identity_complete and support_complete and assignments_complete and preflight_complete
                         and geometry_complete and comparisons_complete and gate_metrics_complete and not audit.missing)
    conditions = dict(zip(CONDITION_KEYS, (bool(state_complete and possible["probe"] > 0), bool(shift_pass),
                                           bool(small_pass), bool(required_complete))))
    authorized = all(conditions.values())
    audit.check("exact_four_registered_conditions", gate.get("conditions") == conditions
                and set(gate.get("conditions", {})) == set(CONDITION_KEYS)
                and all(type(value) is bool for value in gate.get("conditions", {}).values()))
    audit.check("D_authorization_is_four_way_conjunction", gate.get("D_authorized") is authorized)
    expected_status = "pending" if authorized else "not_run"
    audit.check("conditional_353_status_follows_gate", gate.get("conditional_geometry_status") == expected_status)
    complete_conditional, started_conditional = [], []
    for task in conditional:
        geometry_path = Path(task["probe_geometry_dir"]) / "geometry_summary.json"
        attempt_path = Path(task["geometry_output_dir"]) / "attempt.json"
        if attempt_path.is_file():
            started_conditional.append(task["task_id"])
        if geometry_path.is_file() and _json(geometry_path).get("status") == "complete":
            complete_conditional.append(task["task_id"])
    audit.check("no_completed_conditional_geometry_after_failed_gate", authorized or not complete_conditional)
    result = {"schema_version": "contextmotifsurv.v16.v16_3g.independent_gate_verify.1",
              "passed": all(row["passed"] for row in audit.checks), "checks": audit.checks,
              "independently_recomputed_conditions": conditions, "D_authorized": authorized,
              "independent_B_possible_pairs": possible, "B_individually_possible_types": individual,
              "B_max_distinct_type_joint_patients": maxima, "shift_stoplines": shifts,
              "small_region_stoplines": small_regions, "missing_inputs": audit.missing,
              "conditional_geometry_complete_count": len(complete_conditional),
              "conditional_geometry_started_count": len(started_conditional),
              "conditional_geometry_complete_task_ids": complete_conditional,
              "fixed_denominator": 356, "repeat_patients": 3, "initial_configurations": 12,
              "ratio_arithmetic": "exact Fraction from integer pixel counts; patient equal means; original exact thresholds",
              "presentation_float_check": "rel_tol=1e-14, abs_tol=1e-15 only to compare displayed scalar means",
              "legitimate_empty_semantic_baseline_NA_not_input_failure": True,
              "feature_or_raster_or_WSI_reads": 0, "new_scientific_thresholds": False,
              "Q100_tested": False, "formal_adoption": False}
    output = Path(output_path or root / "verification/gate_independent.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result
