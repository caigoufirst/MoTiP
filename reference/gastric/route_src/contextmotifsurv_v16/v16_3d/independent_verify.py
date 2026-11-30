"""Independent scalar reduction and bounded fixtures for V16-3D.

The persisted-table checks use Python integers and csv/json, without importing
the production accumulator.  Fixtures may receive that accumulator explicitly
and compare it with a separately written, per-anchor semantic oracle.  No
geometry is generated and no patient raster is opened by this module.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


SET_NAMES = (
    "old_core", "v3_core", "added_core", "added_interior", "added_interface",
    "old_core_under_v3",
)
COUNT_COLUMNS = (
    "baseline_pixels", "supported_pixels", "retained_core_pixels",
    "same_role_pixels", "same_semantic_pixels",
)
DESTINATION_COLUMNS = (
    "lost_support_pixels", "excluded_with_support_pixels",
    "core_role_changed_pixels", "same_role_semantic_changed_pixels",
    "same_semantic_pixels",
)
RETENTION_COLUMNS = (
    "support_retention", "core_retention", "same_role_retention",
    "same_semantic_retention",
)
CONDITIONAL_COLUMN = "common_core_conditional_semantic_agreement"


def semantic_dictionary():
    """Canonical fixed-S meanings; deliberately independent of main lookup."""
    meanings = {10 + state: ("interior", state, None) for state in range(20)}
    for first in range(20):
        for second in range(first + 1, 20):
            meanings[100 + 20 * first + second] = ("interface", first, second)
    return meanings


def decode_semantic(token):
    token = _integer(token)
    if 10 <= token <= 29:
        return "interior", token - 10, None
    left, right = divmod(token - 100, 20)
    if 0 <= left < right < 20:
        return "interface", left, right
    raise ValueError(f"not a fixed G20 Core semantic token: {token}")


def _integer(value):
    """Do not round a floating/string approximation into an anchor count."""
    if isinstance(value, bool):
        raise ValueError("boolean supplied as integer count")
    if isinstance(value, str):
        if re.fullmatch(r"[+-]?\d+", value.strip()) is None:
            raise ValueError(f"non-integer value: {value!r}")
        return int(value)
    converted = int(value)
    if value != converted:
        raise ValueError(f"non-integer value: {value!r}")
    return converted


def _state_integer(value):
    # An optional state_b column is sometimes serialized as 1.0 by pandas.
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+\.0+", value.strip()):
        return int(value.split(".", 1)[0])
    return _integer(value)


def _is_na(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("", "na", "nan", "none", "null")
    try:
        return math.isnan(value)
    except TypeError:
        return False


def _valid_ratio(value, numerator, denominator):
    if denominator == 0:
        return _is_na(value)
    if _is_na(value):
        return False
    try:
        value = float(value)
    except (ValueError, TypeError):
        return False
    return (math.isfinite(value) and 0 <= value <= 1
            and math.isclose(value, numerator / denominator, rel_tol=0, abs_tol=5e-13))


class _Checks:
    def __init__(self):
        self.count = 0
        self.failures = []
        self.failure_count = 0

    def add(self, name, condition, detail=None):
        self.count += 1
        if not condition:
            self.failure_count += 1
            if len(self.failures) < 60:
                self.failures.append({"check": name, "detail": detail})
        return bool(condition)

    def result(self):
        return {"passed": self.failure_count == 0, "checks_evaluated": self.count,
                "failure_count": self.failure_count, "failures": self.failures}


def _read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def verify_task_rows(rows, receipt, task_id=None):
    """Verify all 1,260 rows against one immutable V16-3C comparison receipt."""
    if isinstance(rows, (str, Path)):
        rows = _read_rows(rows)
    if isinstance(receipt, (str, Path)):
        receipt = json.loads(Path(receipt).read_text())
    expected_task = receipt["task"]["task_id"]
    task_id = expected_task if task_id is None else task_id
    checks = _Checks()
    checks.add("task_matches_v16_3c", task_id == expected_task, task_id)
    checks.add("full_original_anchors", receipt.get("anchor_subsampling") is False)
    checks.add("no_state_rematching", receipt.get("state_rematching") is False)
    checks.add("fixed_added_baseline", receipt.get("added_denominator_reselected_after_perturbation") is False)
    checks.add("1260_rows", len(rows) == 6 * 210, len(rows))
    dictionary = semantic_dictionary()
    indexed = {}
    identities = defaultdict(set)
    for number, row in enumerate(rows):
        context = {"row": number, "set_name": row.get("set_name"),
                   "semantic_token": row.get("semantic_token")}
        try:
            token = _integer(row["semantic_token"])
            name = row["set_name"]
            role, state_a, state_b = decode_semantic(token)
            count = tuple(_integer(row[column]) for column in COUNT_COLUMNS)
            destinations = tuple(_integer(row[column]) for column in DESTINATION_COLUMNS)
        except (KeyError, ValueError, TypeError, OverflowError) as error:
            checks.add("parse_valid_fixed_semantic_integer_row", False,
                       {**context, "error": repr(error)})
            continue
        checks.add("known_set", name in SET_NAMES, context)
        key = name, token
        checks.add("unique_set_semantic_key", key not in indexed, context)
        indexed[key] = (row, count, destinations)
        checks.add("semantic_role", row.get("semantic_role") == role, context)
        try:
            state_fields_valid = (_state_integer(row["state_a"]) == state_a
                                  and (_is_na(row["state_b"]) if state_b is None
                                       else _state_integer(row["state_b"]) == state_b))
        except (KeyError, TypeError, ValueError, OverflowError):
            state_fields_valid = False
        checks.add("fixed_state_numbers_and_unordered_pair", state_fields_valid, context)
        for column in ("task_id", "patient_id", "wsi_id", "kind", "variant"):
            expected = task_id if column == "task_id" else receipt["task"][column]
            checks.add("identity_" + column, row.get(column) == expected, context)
            identities[column].add(row.get(column))
        identities["cohort"].add(row.get("cohort"))
        baseline, supported, core, same_role, semantic = count
        checks.add("nested_integer_counts", baseline >= supported >= core >= same_role >= semantic >= 0,
                   context)
        expected_destinations = (baseline - supported, supported - core,
                                 core - same_role, same_role - semantic, semantic)
        checks.add("five_exclusive_destinations", destinations == expected_destinations
                   and all(value >= 0 for value in destinations)
                   and sum(destinations) == baseline, context)
        for column, numerator in zip(RETENTION_COLUMNS, count[1:]):
            checks.add("baseline_denominator_" + column,
                       column in row and _valid_ratio(row[column], numerator, baseline), context)
        for column, numerator in zip(DESTINATION_COLUMNS, destinations):
            rate = column.removesuffix("_pixels") + "_rate"
            checks.add("baseline_denominator_" + rate,
                       rate in row and _valid_ratio(row[rate], numerator, baseline), context)
        checks.add("common_core_conditioned_separately",
                   CONDITIONAL_COLUMN in row and _valid_ratio(row[CONDITIONAL_COLUMN], semantic, core),
                   context)
        if "baseline_area_mm2" in row:
            checks.add("physical_area", math.isclose(float(row["baseline_area_mm2"]),
                       baseline / 4_000_000, rel_tol=0, abs_tol=5e-13), context)
        if "zero_denominator" in row:
            checks.add("zero_denominator_flag", str(row["zero_denominator"]).lower()
                       == str(baseline == 0).lower(), context)
        checks.add("added_role_partition",
                   not ((name == "added_interior" and role == "interface")
                        or (name == "added_interface" and role == "interior"))
                   or not any(count), context)
    checks.add("single_nonempty_cohort", len(identities["cohort"]) == 1
               and None not in identities["cohort"] and "" not in identities["cohort"])
    checks.add("cohort_matches_immutable_original_role",
               identities["cohort"] == {receipt["task"]["role"]},
               {"observed": sorted(identities["cohort"], key=str),
                "expected": receipt["task"]["role"]})
    exact_values = []
    for name in SET_NAMES:
        tokens = {token for set_name, token in indexed if set_name == name}
        checks.add("all_210_semantics_" + name, tokens == set(dictionary), sorted(tokens))
        total = tuple(sum(value[1][column] for (set_name, _), value in indexed.items()
                          if set_name == name) for column in range(5))
        for column, observed in zip(COUNT_COLUMNS, total):
            expected = _integer(receipt["sets"][name][column])
            checks.add("v16_3c_exact_" + name + "_" + column, observed == expected,
                       {"observed": observed, "expected": expected})
            exact_values.append({"set_name": name, "count": column,
                                 "observed": observed, "expected": expected,
                                 "equal": observed == expected})
    for token in dictionary:
        try:
            old_count = indexed["old_core", token][1]
            retained = indexed["old_core_under_v3", token][1]
            v3 = indexed["v3_core", token][1]
            added = indexed["added_core", token][1]
            interior = indexed["added_interior", token][1]
            interface = indexed["added_interface", token][1]
        except KeyError:
            continue
        checks.add("same_original_core_baseline", old_count[0] == retained[0], token)
        checks.add("same_v3_perturbation_partition", v3 == tuple(a + b for a, b in zip(retained, added)), token)
        checks.add("added_interior_plus_interface", added == tuple(a + b for a, b in zip(interior, interface)), token)
    # The original confusion table supplies an additional independent checksum
    # by baseline role; it includes invalid destinations, unlike old common-only
    # confusion summaries from V16-3.
    confusion_map = {"old_core": "old", "v3_core": "v3", "added_core": "added_core",
                     "added_interior": "added_interior", "added_interface": "added_interface"}
    for name, source in confusion_map.items():
        matrix = receipt["role_confusion_counts_including_invalid"][source]
        for role, role_number in (("interior", 3), ("interface", 4)):
            subset = [value for (set_name, token), value in indexed.items()
                      if set_name == name and dictionary[token][0] == role]
            row = tuple(sum(value[1][column] for value in subset) for column in range(4))
            legacy = [_integer(value) for value in matrix[role_number]]
            expected = (sum(legacy), sum(legacy[1:]), sum(legacy[3:]), legacy[role_number])
            checks.add("role_confusion_" + name + "_" + role, row == expected,
                       {"observed": row, "expected": expected})
    return {"task_id": task_id, **checks.result(), "rows": len(rows),
            "semantics_per_set": 210, "sets": 6, "integer_comparisons": exact_values,
            "cohort": next(iter(identities["cohort"]), None),
            "patient_id": receipt["task"]["patient_id"],
            "wsi_id": receipt["task"]["wsi_id"], "variant": receipt["task"]["variant"]}


def _scalar_anchor_oracle(first, second, selected):
    dictionary = semantic_dictionary()
    counts = {token: [0, 0, 0, 0, 0] for token in dictionary}
    for baseline, destination, keep in zip(first, second, selected):
        if not keep:
            continue
        baseline, destination = int(baseline), int(destination)
        baseline_role = decode_semantic(baseline)[0]
        value = counts[baseline]
        value[0] += 1
        if destination == 0:
            continue
        value[1] += 1
        if destination in (1, 2):
            continue
        destination_role = decode_semantic(destination)[0]
        value[2] += 1
        if destination_role != baseline_role:
            continue
        value[3] += 1
        if destination == baseline:
            value[4] += 1
    return list(counts.values())


def bounded_counterexamples(main_accumulator=None):
    """Small synthetic semantics, fixed-denominator and half-open fixtures."""
    import numpy as np
    from types import SimpleNamespace
    from ..v16_3.spatial import GeometryStore, PackedSupport, PX

    checks = _Checks()
    dictionary = semantic_dictionary()
    checks.add("exact_20_plus_190_dictionary", len(dictionary) == 210
               and Counter(value[0] for value in dictionary.values())
               == {"interior": 20, "interface": 190})
    for token, meaning in dictionary.items():
        checks.add("independent_fixed_token_decode", decode_semantic(token) == meaning, token)
        if meaning[0] == "interface":
            _, left, right = meaning
            checks.add("unordered_pair_reversal", 100 + 20 * min(right, left) + max(right, left) == token, token)
    for token in (0, 1, 2, 9, 30, 40, 59, 99, 100, 120, 121, 498, 499, 601, -1):
        try:
            decode_semantic(token)
        except ValueError:
            rejected = True
        else:
            rejected = False
        checks.add("reject_invalid_or_remapped_token", rejected, token)
    first, second = [], []
    for token, (role, state_a, state_b) in dictionary.items():
        if role == "interior":
            changed = 10 + (state_a + 1) % 20
            switched = 101
        else:
            changed = 102 if token == 101 else 101
            switched = 10
        first.extend([token] * 6)
        second.extend([0, 1, 2, switched, changed, token])
    # Unselected noncore and invalid values must not manufacture semantic rows.
    first.extend([0, 1, 2])
    second.extend([10, 101, 0])
    selected = [True] * (210 * 6) + [False] * 3
    expected = _scalar_anchor_oracle(first, second, selected)
    checks.add("all_semantics_all_five_destinations", all(row == [6, 5, 3, 2, 1] for row in expected))
    checks.add("fixed_vs_conditioned_denominator", 1 / 6 != 1 / 3
               and _valid_ratio(1 / 6, 1, 6) and not _valid_ratio(1 / 3, 1, 6))
    checks.add("empty_is_na", _valid_ratio(None, 0, 0) and not _valid_ratio(0, 0, 0))
    checks.add("complete_core_loss_main_zero_conditional_na", _valid_ratio(0, 0, 3)
               and _valid_ratio(None, 0, 0) and not _valid_ratio(None, 0, 3))
    if main_accumulator is not None:
        actual = np.asarray(main_accumulator(np.asarray(first, dtype=np.uint16),
                            np.asarray(second, dtype=np.uint16), np.asarray(selected, dtype=bool)))
        checks.add("production_accumulator_all_semantics", actual.shape == (210, 5)
                   and np.issubdtype(actual.dtype, np.integer)
                   and np.array_equal(actual, np.asarray(expected, dtype=np.int64)))
        empty = np.asarray(main_accumulator(np.asarray(first, dtype=np.uint16),
                           np.asarray(second, dtype=np.uint16), np.zeros(len(first), dtype=bool)))
        checks.add("production_accumulator_empty", empty.shape == (210, 5) and not np.any(empty))
        for token in (30, 40, 59, 99, 100, 120, 121, 498, 499, 601, -1):
            for baseline, destination in ((token, 10), (10, token)):
                try:
                    main_accumulator(np.asarray([baseline], dtype=np.int64),
                                     np.asarray([destination], dtype=np.int64),
                                     np.asarray([True]))
                except (ValueError, AssertionError):
                    rejected = True
                else:
                    rejected = False
                checks.add("production_rejects_nonfixed_semantic_encoding", rejected,
                           {"baseline": baseline, "destination": destination})
    # Original Core and A are fixed before perturbation. Reselecting supported
    # A, common Core A, or perturbation-added A would each change this denominator.
    old = [10, 1, 2, 1, 0, 101]
    baseline_v3 = [10, 10, 101, 10, 0, 101]
    destination_v3 = [11, 0, 101, 1, 10, 10]
    added = [new in dictionary and previous not in dictionary
             for previous, new in zip(old, baseline_v3)]
    value = _scalar_anchor_oracle(baseline_v3, destination_v3, added)
    totals = [sum(row[index] for row in value) for index in range(5)]
    checks.add("fixed_A_loss_counterexample", totals == [3, 2, 1, 1, 1])
    checks.add("fixed_A_naive_support_reselection_rejected", totals[0] != totals[1])
    checks.add("fixed_A_naive_common_core_reselection_rejected", totals[0] != totals[2])
    if main_accumulator is not None:
        actual = main_accumulator(np.asarray(baseline_v3, dtype=np.uint16),
                                 np.asarray(destination_v3, dtype=np.uint16),
                                 np.asarray(added, dtype=bool))
        checks.add("production_accumulator_fixed_A", np.array_equal(actual, value))
    # A four-patch in-memory fixture exercises the existing cache reader at
    # negative, patch-edge, canvas-edge, empty and out-of-bounds half-open spans.
    # No call to geometry100, prepare_support or file-backed cache creation.
    height = width = 2 * PX
    y, x = np.indices((height, width))
    raster = np.where((x + 3 * y) % 7, 10 + ((x // PX + 2 * (y // PX)) % 20), 101).astype(np.uint16)
    raster[5:8, 9:12] = 0
    raster[PX:, :PX] = 0  # A missing patch, as opposed to a zero-valued valid patch.
    packed = PackedSupport(Path("<in-memory-only>"),
                           {"unpacked_shape": [height, width], "origin_um": [0, 0]},
                           np.packbits(raster > 0, axis=1, bitorder="little"))
    fixture = SimpleNamespace(prepared=SimpleNamespace(
        support=packed, lookup=np.asarray([[0, 1], [-1, 2]], dtype=np.int32)))
    locations = [(0, 0), (0, 1), (1, 1)]
    fixture.patch = lambda index: raster[locations[index][0] * PX:(locations[index][0] + 1) * PX,
                                         locations[index][1] * PX:(locations[index][1] + 1) * PX]
    rectangles = [(-2, 3, -3, 4), (PX - 1, PX + 2, PX - 2, PX + 1),
                  (height - 2, height + 3, width - 1, width + 2),
                  (0, 2, PX, PX + 2), (0, 0, 1, 3), (-4, -1, 2, 4),
                  (1, 3, width + 1, width + 4), (PX, PX + 2, 0, 2),
                  (5, 9, 9, 13)]
    for rectangle in rectangles:
        y0, y1, x0, x1 = rectangle
        expected_rectangle = np.asarray([
            [int(raster[yy, xx]) if 0 <= yy < height and 0 <= xx < width else 0
             for xx in range(x0, x1)] for yy in range(y0, y1)
        ], dtype=np.uint16).reshape(y1 - y0, x1 - x0)
        actual = GeometryStore.read(fixture, y0, y1, x0, x1)
        checks.add("cached_token_half_open_read", np.array_equal(actual, expected_rectangle), rectangle)
        checks.add("cached_support_half_open_read", np.array_equal(packed.read(*rectangle), expected_rectangle > 0), rectangle)
    # Original coordinate 111.75 um lies before a perturbed origin 112 um;
    # original 112.25 um maps to its index 0. Python floor division is required.
    shifted_indices = [column - 224 for column in (223, 224, 225)]
    physical_indices = [math.floor(((column + .5) * .5 - 112) / .5)
                        for column in (223, 224, 225)]
    checks.add("physical_anchor_shift_half_open", shifted_indices == physical_indices == [-1, 0, 1])
    return {**checks.result(), "production_accumulator_checked": main_accumulator is not None,
            "synthetic_semantic_anchors": 210 * 6 + 3,
            "synthetic_rectangle_queries": len(rectangles),
            "real_patient_rasters_read": 0, "new_geometry_generated": False}


def verify_outputs(task_specs, output_path=None, main_accumulator=None):
    """Run the independent 30-task reduction with an optional atomic receipt.

    Each spec supplies task_id, table_path and source_receipt. A selected
    complete attempt is the caller's responsibility; input tables remain read-only.
    """
    task_specs = list(task_specs)
    checks = _Checks()
    checks.add("exactly_30_tasks", len(task_specs) == 30, len(task_specs))
    task_results = []
    task_ids = set()
    patients = defaultdict(set)
    patient_variants = defaultdict(set)
    baseline_counts = defaultdict(set)
    for spec in task_specs:
        task_id = spec["task_id"]
        checks.add("unique_task", task_id not in task_ids, task_id)
        task_ids.add(task_id)
        rows = _read_rows(spec["table_path"])
        receipt = json.loads(Path(spec["source_receipt"]).read_text())
        result = verify_task_rows(rows, receipt, task_id)
        result.update(table_path=str(spec["table_path"]), source_receipt=str(spec["source_receipt"]))
        task_results.append(result)
        checks.add("task_passed", result["passed"], task_id)
        patients[result["cohort"]].add(result["patient_id"])
        patient_variants[result["patient_id"]].add((receipt["task"]["kind"], result["variant"]))
        for row in rows:
            key = (row["patient_id"], row["wsi_id"], row["set_name"], _integer(row["semantic_token"]))
            baseline_counts[key].add(_integer(row["baseline_pixels"]))
    checks.add("two_separate_three_patient_cohorts", len(patients) == 2
               and sorted(len(value) for value in patients.values()) == [3, 3],
               {key: sorted(value) for key, value in patients.items()})
    all_patients = set().union(*patients.values()) if patients else set()
    checks.add("six_unique_patients", len(all_patients) == 6)
    expected_variants = {("local_seed", "seed023"), ("local_seed", "seed037"),
                         ("shift", "dx056_dy000"), ("shift", "dx000_dy056"),
                         ("shift", "dx056_dy056")}
    for patient, variants in patient_variants.items():
        checks.add("five_original_variants_per_patient", variants == expected_variants, patient)
    checks.add("all_baseline_semantic_sets_fixed_across_perturbations",
               len(baseline_counts) == 6 * 6 * 210 and all(len(value) == 1 for value in baseline_counts.values()),
               {"keys": len(baseline_counts), "varying": sum(len(value) != 1 for value in baseline_counts.values())})
    fixtures = bounded_counterexamples(main_accumulator)
    checks.add("bounded_counterexamples_passed", fixtures["passed"])
    result = {"schema_version": "contextmotifsurv.v16.v16_3d.independent_verify.1",
              "completed_UTC": datetime.now(timezone.utc).isoformat(), **checks.result(),
              "scope": "standard-library persisted integer reduction plus bounded synthetic semantic and half-open fixtures",
              "task_count": len(task_results), "table_row_count": sum(item["rows"] for item in task_results),
              "exact_v16_3c_integer_comparisons": sum(len(item["integer_comparisons"]) for item in task_results),
              "exact_v16_3c_integer_mismatches": sum(not check["equal"] for item in task_results for check in item["integer_comparisons"]),
              "patient_level_baseline_semantic_sets": len(baseline_counts),
              "real_patient_rasters_read_by_verifier": 0,
              "new_geometry_generated": False, "old_results_modified": False,
              "bounded_fixtures": fixtures, "tasks": task_results}
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(target)
    return result
