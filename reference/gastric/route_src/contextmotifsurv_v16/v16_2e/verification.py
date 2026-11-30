"""Final reporting and independent product reconstruction for V16-2E."""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import yaml
from PIL import Image
from sklearn.metrics import adjusted_rand_score

from contextmotifsurv_v16.v16_1_single_patch import engineering as base
from contextmotifsurv_v16.v16_2e import common as c
from contextmotifsurv_v16.v16_2e import comparison
from contextmotifsurv_v16.v16_2e.cohort import COHORT_REGISTRATION
from contextmotifsurv_v16.v16_2e.frontend import ENCODER_REGISTRATION, LOCAL_REGISTRATION
from contextmotifsurv_v16.v16_2e.panel import PANEL_REGISTRATION, STRATA


REPORTS = {
    "cohort": c.ROOT / "reports/V16_2E_COHORT_AND_CACHE_REPORT.md",
    "comparison": c.ROOT / "reports/V16_2E_PCA_EXPANSION_REPORT.md",
    "panel": c.ROOT / "reports/V16_2E_PATHOLOGY_PANEL_REPORT.md",
    "resource": c.ROOT / "reports/V16_2E_RESOURCE_REPORT.md",
    "handoff": c.ROOT / "reports/V16_2E_HANDOFF.md",
}


def _write_text_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text.rstrip() + "\n")


def _resource_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [c.load_json(path) for path in sorted(c.LOG.glob("resource_*_attempt*.json"))]
    latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["phase"]), str(row["subject"]))
        if key not in latest_by_key or int(row["attempt"]) > int(latest_by_key[key]["attempt"]):
            latest_by_key[key] = row
    latest_rows = list(latest_by_key.values())
    successful = [row for row in rows if row.get("status") == "complete"]
    failed = [row for row in rows if row.get("status") == "failed"]
    starts = [float(row["started_unix_seconds"]) for row in rows]
    finishes = [float(row["finished_unix_seconds"]) for row in rows]
    phase_sum = math.fsum(float(row["resource"]["phase_wall_seconds"]) for row in rows)
    cpu_lower = math.fsum(float(row["resource"].get("observed_process_tree_cpu_seconds_lower_bound", 0.0)) for row in rows)
    gpu_sample = math.fsum(float(row["resource"].get("owned_gpu_active_sample_seconds", 0.0)) for row in rows)
    pid_rows = [item for row in rows for item in row["resource"].get("per_pid_evidence", [])]
    cpu_peaks = [float(item["cpu_percent_peak"]) for item in pid_rows if item.get("cpu_percent_peak") is not None]
    value = {
        "attempt_count": len(rows), "complete_attempts": len(successful), "failed_attempts": len(failed),
        "end_to_end_observed_seconds": max(finishes) - min(starts) if starts else None,
        "parallel_phase_wall_sum_seconds": phase_sum,
        "observed_process_tree_cpu_seconds_lower_bound": cpu_lower,
        "owned_gpu_active_sample_seconds": gpu_sample,
        "maximum_compute_pid_cpu_percent": max(cpu_peaks) if cpu_peaks else None,
        "peak_process_tree_rss_bytes": max((int(row["resource"].get("peak_process_tree_rss_bytes") or 0) for row in rows), default=0),
        "peak_owned_gpu_bytes": max((int(row["resource"].get("peak_owned_gpu_bytes") or 0) for row in rows), default=0),
        "maximum_namespace_apparent_bytes": max((int(row["resource"].get("peak_namespace_apparent_bytes") or 0) for row in rows), default=0),
        "gpu_uuids": sorted({str(row["gpu_uuid"]) for row in rows if row.get("gpu_uuid")}),
        "monitor_error_count": sum(len(row["resource"].get("monitor_errors", [])) for row in latest_rows),
        "historical_monitor_error_count": sum(len(row["resource"].get("monitor_errors", [])) for row in rows),
        "cpu200_violation_count": sum(len(row["resource"].get("cpu200_violations", [])) for row in rows),
        "time_accounting": "CPU seconds are a sampled lower bound; GPU seconds are sampled owned-process active wall time, not kernel time.",
    }
    return rows, value


def _namespace_bytes() -> int:
    total = 0
    for root in c.ROOTS:
        if root.exists():
            total += sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    return total


def _summaries() -> dict[str, Any]:
    frontend = c.load_json(c.RESULT / "frontend_summary.json")
    panel = c.load_json(c.RESULT / "pathology_panel/panel_summary.json")
    evaluation_path = c.RESULT / "comparison/evaluation_summary.json"
    evaluation = c.load_json(evaluation_path) if evaluation_path.exists() else None
    variance_path = c.RESULT / "comparison/variance_summary.json"
    variance = c.load_json(variance_path) if variance_path.exists() else None
    curves_path = c.RESULT / "comparison/learning_curve_summary.json"
    curves = c.load_json(curves_path) if curves_path.exists() else None
    ledger_path = c.RESULT / "comparison/global_fit_ledger_270.tsv"
    fit_ledger = pd.read_csv(ledger_path, sep="\t") if ledger_path.exists() else pd.DataFrame()
    legal_complete = int((fit_ledger.status == "complete").sum()) if len(fit_ledger) else 0
    engineering_blockers = int((fit_ledger.status == "engineering_blocked").sum()) if len(fit_ledger) else 250
    evaluation_complete = bool(evaluation and evaluation.get("evaluated_G_cells") == 50)
    comparison_complete = bool(evaluation_complete and variance and curves and len(fit_ledger) == 270)
    comparison_all_legal = bool(comparison_complete and legal_complete == 250 and engineering_blockers == 0)
    eligible = {} if not evaluation else evaluation.get("eligible_G_by_cell", {})
    eligible_count = sum(len(values) for values in eligible.values())
    scientific = (
        "comparison_not_fully_computable" if not comparison_complete else
        "eligible_cell_specific_development_suggestions_present" if eligible_count else
        "no_eligible_G_under_preregistered_rules"
    )
    frontend_blockers = []
    task_ledger = pd.read_csv(c.MANIFEST / "frontend_task_ledger.tsv", sep="\t")
    for row in task_ledger.loc[~task_ledger.frontend_status.isin(
        ["reused_accepted_read_only", "new_production_complete"]
    )].itertuples(index=False):
        frontend_blockers.append(f"frontend:{row.wsi_id}:{row.frontend_status}:{row.failure_reason}")
    unresolved = frontend_blockers
    if engineering_blockers:
        unresolved.append(f"comparison:{engineering_blockers}_legal_fit_slots_engineering_blocked")
    if panel.get("manual_review_status") != "complete":
        unresolved.append("manual_pathology_review:pending_external_review")
    return {
        "frontend": frontend, "panel": panel, "evaluation": evaluation,
        "variance": variance, "curves": curves, "fit_ledger": fit_ledger,
        "task_ledger": task_ledger, "comparison_execution_complete": comparison_complete,
        "comparison_all_legal_cells_successful": comparison_all_legal,
        "eligible_count": eligible_count, "scientific_candidate_status": scientific,
        "unresolved_blockers": unresolved,
    }


def _report_products(values: dict[str, Any]) -> None:
    cohort = c.load_yaml(COHORT_REGISTRATION)
    nested = pd.read_csv(c.MANIFEST / "development_patient_order.tsv", sep="\t")
    screening = pd.read_csv(c.MANIFEST / "cohort_slide_screening.tsv", sep="\t")
    frontend = values["frontend"]; task = values["task_ledger"]
    failures = task.loc[~task.frontend_status.isin(["reused_accepted_read_only", "new_production_complete"])]
    _write_text_once(REPORTS["cohort"], f"""# V16-2E cohort and cache report

Status: `{'complete_all_inputs_successful' if not len(failures) else 'complete_with_fixed_denominator_blockers'}`.

The outcome-blind screen started from {cohort['metadata_rows']} metadata slides / {cohort['metadata_patients']} patients. It retained {cohort['eligible_development_patients']} development patients after metadata and real header checks, selected exactly one WSI per patient, excluded all six old-reference patients from development membership, and kept all six confirmation patients' WSI headers and pixels sealed. The complete ordered patient/WSI record is `manifests/{c.RUN_ID}/development_patient_order.tsv`; every selected input content SHA is in `frozen_frontend_inputs.tsv`.

The first 20 patients are the unchanged historical training cohort. The frozen 20/60/100 manifests are exact prefixes with sizes {len(nested.iloc[:20])}/{len(nested.iloc[:60])}/{len(nested.iloc[:100])}; TSS balancing and stable hashes only determined additions. The {len(nested) - 100} patients after P100 have `shared_fit_authorized=false` and produced only their own frontend cache.

Frontend denominator: {frontend['fixed_denominator_WSI']} WSI ({frontend['reused_accepted_WSI']} accepted read-only assets, {frontend['new_successful_WSI']} new successful assets, {frontend['blocked_WSI']} blockers). Cache-only tail: {frontend['development_cache_only_successful']}/{frontend['development_cache_only_denominator']} successful. Total successful nominal/valid positions: {frontend['total_nominal_positions_successful']}/{frontend['total_valid_positions_successful']}. No 5000-patch threshold was used; K50 computability remained the minimum 50 distinct valid-vector condition.

Screening retains {len(screening)} rows, including every exclusion and failure. Frontend blockers are {len(failures)} and remain in `frontend_task_ledger.tsv`; none were removed from the denominator.
""")

    evaluation = values["evaluation"]
    if evaluation:
        eval_table = pd.read_csv(c.RESULT / "comparison/evaluation/G_evaluation_all_cells.tsv", sep="\t")
        eligible_lines = [
            f"- P={P}, PCA={dimension}: " + (
                ", ".join(map(str, evaluation["eligible_G_by_cell"][f"P{P}_PCA{dimension}"])) or "none"
            )
            for P in c.TRAINING_SIZES for dimension in c.PCA_DIMENSIONS
        ]
        evaluated = eval_table.loc[eval_table.status == "evaluated"]
        ranges = (
            float(evaluated.A_seed_mean_pairwise_ARI.min()), float(evaluated.A_seed_mean_pairwise_ARI.max()),
            float(evaluated.C_ref.min()), float(evaluated.C_ref.max()),
        )
        comparison_text = f"""# V16-2E PCA expansion report

Comparison execution: `{'complete' if values['comparison_execution_complete'] else 'incomplete'}`; all legal slots successful: `{str(values['comparison_all_legal_cells_successful']).lower()}`. The registered design has 270 slots: 250 legal, 35 accepted P20/PCA32 fits reused read-only, 215 new legal fits, and 20 P20/G150-200 capacity skips. Observed complete legal slots: {evaluation['complete_legal_slots']}.

For each P=20/60/100, one patient-equal population scaler and one weighted full SVD supplied exact nested PCA32/PCA128 bases without whitening. Patient-support minima were 4/12/20; K50, G, seeds, support/ARI thresholds and the fixed 52,896-position six-patient reference denominator were unchanged. Mean pairwise reference ARI ranged {ranges[0]:.6g}–{ranges[1]:.6g}; medoid reference coverage C_ref ranged {ranges[2]:.6g}–{ranges[3]:.6g}.

Eligible G by development-comparison cell:

{chr(10).join(eligible_lines)}

These are cell-specific development suggestions only. `selected_G` remains null, no formal/downstream analysis is authorized, and no V16-3 work was run. Variance tables explicitly preserve T=B+W and mean/std projection 2Cov; learning curves compare common G10–100 and report G150/200 separately. Scientific status: `{values['scientific_candidate_status']}`.
"""
    else:
        comparison_text = "# V16-2E PCA expansion report\n\nComparison was not computable because one or more frozen training100 frontend assets were blocked. The registered denominator was not reduced and no partial design is presented as complete.\n"
    _write_text_once(REPORTS["comparison"], comparison_text)

    panel = values["panel"]
    _write_text_once(REPORTS["panel"], f"""# V16-2E pathology panel report

The panel selection was locked before new comparison outputs and before reading panel pixels. It contains exactly 72 slots across the fixed six WSI (12 each; three per preregistered stratum). {panel['real_HE_image_count']} slots contain real 112-um H&E cores and {panel['empty_slot_count']} are explicit unavailable placeholders; no empty slot was replaced.

The blinded package is `artifacts/{c.RUN_ID}/pathology_blind_review_package/` and includes neutral IDs, individual PNGs, a mosaic, HTML, instructions, and a blank scoring table. The separately stored unblinding key is `results/{c.RUN_ID}/pathology_panel/panel_unblinding_key.tsv`. Selection never used appearance, outcome, or a new comparison result.

Manual review status: `{panel['manual_review_status']}`. Pathology validation complete: `{str(panel['pathology_validation_complete']).lower()}`. No reviewer conclusion was synthesized and no external message was sent. Use `scripts/v16_2e_pathology_review.py` to validate/import a genuine locked scoring table and deblind it later.
""")

    resource_rows, accounting = _resource_rows()
    failed_lines = [
        f"- {row['phase']} / {row['subject']} attempt {row['attempt']}: {row.get('failure', {}).get('type')} — {row.get('failure', {}).get('message')}"
        for row in resource_rows if row.get("status") == "failed"
    ] or ["- none"]
    _write_text_once(REPORTS["resource"], f"""# V16-2E resource report

Recorded attempts at report sealing: {accounting['attempt_count']} ({accounting['complete_attempts']} complete, {accounting['failed_attempts']} failed). Observed end-to-end interval: {accounting['end_to_end_observed_seconds']} s; parallel phase-wall sum: {accounting['parallel_phase_wall_sum_seconds']:.6f} s. Sampled process-tree CPU time lower bound: {accounting['observed_process_tree_cpu_seconds_lower_bound']:.6f} s. Sampled owned-GPU active wall time: {accounting['owned_gpu_active_sample_seconds']:.6f} s. GPU kernel time is unavailable and is not imputed.

GPU UUIDs: {accounting['gpu_uuids']}; at most two were registered after a real idle snapshot. Encoder OS cmdline and raw GPU process name were required to be exactly `python`. The registered shared decode-worker budget is 32 (16 per GPU when two are available); acquisition handles at most two WSI, and local/global CPU work at most 32 root workers. Every compute PID is limited to at most two logical CPUs and checked against 200% CPU. Observed maximum: {accounting['maximum_compute_pid_cpu_percent']}%; recorded CPU200 violations: {accounting['cpu200_violation_count']}; monitor errors: {accounting['monitor_error_count']}.

Peak process-tree RSS: {accounting['peak_process_tree_rss_bytes']} bytes; peak owned GPU memory: {accounting['peak_owned_gpu_bytes']} bytes; maximum observed namespace apparent size: {accounting['maximum_namespace_apparent_bytes']} bytes. No 5000-patch, fixed time/RAM/disk, 90%, or 1.3x gate was restored.

Failed attempts retained:

{chr(10).join(failed_lines)}

The E5 sealing record and independent-verifier wall time are necessarily written after this report is sealed; their own receipt/resource record is retained separately rather than back-editing this immutable report.
""")


def _update_yaml(path: Path, update: Any) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    update(data)
    temp = path.with_suffix(path.suffix + ".v16_2e_tmp")
    temp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(temp, path)


def _update_navigation(values: dict[str, Any]) -> None:
    status_text = f"""

## V16-2E execution result · {c.now()[:10]}

V16-2E E0–E5 automatic work and the fixed blinded panel were executed under `{c.RUN_ID}`. Frontend all-input success is `{str(values['frontend']['frontend_all_inputs_successful']).lower()}`; comparison all-legal success is `{str(values['comparison_all_legal_cells_successful']).lower()}`; pathology review is `{values['panel']['manual_review_status']}`. The independent receipt is `logs/{c.RUN_ID}/independent_verification.json`. The historical V16-2 negative result is unchanged; selected_G remains null, confirmation remains sealed, and V16-3/downstream analysis remains unauthorized.
"""
    project = c.ROOT / "PROJECT_STATUS.md"
    if "## V16-2E execution result" not in project.read_text(encoding="utf-8"):
        with project.open("a", encoding="utf-8") as handle: handle.write(status_text)
    for relative in ("ROADMAP.md", "DECISIONS.md", "protocol/GATES.md", "protocol/H0_CHECKLIST.md", "protocol/CHANGELOG.md"):
        path = c.ROOT / relative
        marker = "V16-2E execution complete"
        if marker not in path.read_text(encoding="utf-8"):
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"\n\n## {marker} · {c.now()[:10]}\n\n{status_text.split(chr(10), 3)[-1].strip()}\n")

    def status_update(data: dict[str, Any]) -> None:
        data["updated_on"] = c.now()[:10]
        data["current_stage"] = "V16-2"
        data["selected_G"] = None; data["analysis_authorized"] = False
        data["confirmation_access_authorized"] = False
        data["next_stage"] = None
        data["v16_2e_execution"] = {
            "run_id": c.RUN_ID, "status": "automatic_tasks_and_panel_preparation_complete",
            "frontend_all_inputs_successful": values["frontend"]["frontend_all_inputs_successful"],
            "comparison_all_legal_cells_successful": values["comparison_all_legal_cells_successful"],
            "manual_review_status": values["panel"]["manual_review_status"],
            "scientific_candidate_status": values["scientific_candidate_status"],
            "result": f"results/{c.RUN_ID}/run_summary.json",
            "handoff": "reports/V16_2E_HANDOFF.md",
            "independent_verification": f"logs/{c.RUN_ID}/independent_verification.json",
            "V16_3_authorized": False,
        }
        data["next_action"] = "controller_review_V16_2E_then_explicitly_decide_any_future_stage"
    _update_yaml(c.ROOT / "protocol/STATUS.yaml", status_update)

    def active_update(data: dict[str, Any]) -> None:
        data["status"] = "completed_automatic_tasks_panel_pending_external_review_returned_to_controller"
        data["execution_registration"] = "protocol/registrations/v16_2e_cohort_frontend_v1.yaml"
        data["execution_registration_status"] = "locked_and_executed"
        data["controller_started_real_execution"] = False
        data["result"] = f"results/{c.RUN_ID}/run_summary.json"
        data["independent_verification"] = f"logs/{c.RUN_ID}/independent_verification.json"
        data["auto_promote_to_V16_3"] = False; data["analysis_authorized"] = False
    _update_yaml(c.ROOT / "protocol/ACTIVE_WORK_ORDER.yaml", active_update)

    def open_update(data: dict[str, Any]) -> None:
        for item in data["items"]:
            if item.get("id") == "OI-V16-2E-EXPANSION-PCA-PANEL":
                item["status"] = "automatic_execution_complete_manual_pathology_pending_external_review"
                item["resolution"] = (
                    f"E0-E5 automatic products under {c.RUN_ID}; frontend_all="
                    f"{values['frontend']['frontend_all_inputs_successful']}, comparison_all_legal="
                    f"{values['comparison_all_legal_cells_successful']}, manual=pending_external_review; "
                    "confirmation sealed and no V16-3 promotion"
                )
                item["report"] = "reports/V16_2E_HANDOFF.md"
                break
    _update_yaml(c.ROOT / "protocol/OPEN_ITEMS.yaml", open_update)
    ledger = c.ROOT / "protocol/RUN_LEDGER.tsv"
    line = f"{c.RUN_ID}_final\tV16-2E\tautomatic_tasks_complete_manual_pathology_pending_external_review\tprotocol/registrations/v16_2e_cohort_frontend_v1.yaml\treports/V16_2E_HANDOFF.md\n"
    if f"{c.RUN_ID}_final\t" not in ledger.read_text(encoding="utf-8"):
        with ledger.open("a", encoding="utf-8") as handle: handle.write(line)


def finalize_and_report() -> dict[str, Any]:
    """Write factual reports/navigation and seal a summary; never claim manual review."""
    values = _summaries()
    _report_products(values)
    _update_navigation(values)
    _write_text_once(REPORTS["handoff"], f"""# V16-2E handoff

All automatically executable V16-2E tasks and the fixed real-H&E blinded panel preparation have been processed. Frontend execution complete: `{str(values['frontend']['frontend_execution_complete']).lower()}`; all frozen frontend inputs successful/reused: `{str(values['frontend']['frontend_all_inputs_successful']).lower()}`. Comparison execution complete: `{str(values['comparison_execution_complete']).lower()}`; all 250 legal fit slots successful/reused: `{str(values['comparison_all_legal_cells_successful']).lower()}`. Scientific status: `{values['scientific_candidate_status']}`.

Manual pathology review is `{values['panel']['manual_review_status']}`. This is the only expected external-review item and is not represented as a pathology validation pass. Unresolved items are recorded in the run summary and fixed-denominator ledgers.

The six confirmation patients' complete WSI scope remained sealed. Patients after the frozen P100 prefix supplied only per-WSI caches and never entered a shared scaler/PCA/global fit. Historical V16-2 products and its negative conclusion were not rewritten. `selected_G=null`; no V16-3, bootstrap, shift, cell, motif, survival, or other downstream analysis was launched.

Read-only product recheck:

```bash
V16_2E_VERIFY_MODE=readonly bash scripts/run_python.sh < scripts/v16_2e_stdin_bootstrap.py
```

Resume the same frozen task graph after an engineering interruption with:

```bash
bash scripts/run_python.sh < scripts/v16_2e_stdin_bootstrap.py
```

That resume skips immutable completion markers, preserves failed attempt records, and does not change scientific configuration.
""")
    result = {
        "schema_version": "contextmotifsurv.v16.V16_2E.run_summary.1.0.0",
        "run_id": c.RUN_ID, "status": "automatic_tasks_and_panel_preparation_complete",
        "frontend_execution_complete": bool(values["frontend"]["frontend_execution_complete"]),
        "frontend_all_inputs_successful": bool(values["frontend"]["frontend_all_inputs_successful"]),
        "comparison_execution_complete": bool(values["comparison_execution_complete"]),
        "comparison_all_legal_cells_successful": bool(values["comparison_all_legal_cells_successful"]),
        "panel_preparation_complete": bool(values["panel"]["panel_preparation_complete"]),
        "manual_review_status": str(values["panel"]["manual_review_status"]),
        "independent_verification_status": "pending_separate_process",
        "scientific_candidate_status": values["scientific_candidate_status"],
        "unresolved_blockers": values["unresolved_blockers"],
        "formal_selected_G": None, "analysis_authorized": False, "V16_3_authorized": False,
        "confirmation_access_authorized": False,
        "namespace_apparent_bytes_before_summary": _namespace_bytes(),
        "reports": {key: str(path.relative_to(c.ROOT)) for key, path in REPORTS.items()},
    }
    c.write_json_new(c.RESULT / "finalization_payload.json", result)
    return result


def _latest_attempts() -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(c.LOG.glob("resource_*_attempt*.json")):
        row = c.load_json(path); key = (str(row["phase"]), str(row["subject"]))
        if key not in by_key or int(row["attempt"]) > int(by_key[key]["attempt"]): by_key[key] = row
    return list(by_key.values())


def verify_products(*, readonly: bool = False) -> dict[str, Any]:
    """Reconstruct denominators, model assignments, support, ARI, identities and resources."""
    checks: list[dict[str, Any]] = []
    def check(name: str, condition: Any, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(condition), "detail": c.json_ready(detail)})

    payload_path = c.RESULT / "finalization_payload.json"
    run_summary_path = c.RESULT / "run_summary.json"
    run_summary = c.load_json(run_summary_path if run_summary_path.exists() else payload_path)
    registrations = [COHORT_REGISTRATION, PANEL_REGISTRATION, ENCODER_REGISTRATION, LOCAL_REGISTRATION]
    if comparison.COMPARISON_REGISTRATION.exists(): registrations.append(comparison.COMPARISON_REGISTRATION)
    for path in registrations:
        value = c.load_yaml(path)
        check(f"registration_run:{path.name}", value.get("run_id") == c.RUN_ID)
        for relative, expected in value.get("code_sha256", {}).items():
            current_matches = c.sha256_file(c.ROOT / relative) == expected
            superseded_verifier = relative == "src/contextmotifsurv_v16/v16_2e/verification.py"
            repaired_comparison = relative == "src/contextmotifsurv_v16/v16_2e/comparison.py"
            snapshot_v1 = c.PROVENANCE / "code_snapshot_v1" / relative
            snapshot_v6 = c.PROVENANCE / "technical_revision_v6/verification_before_v6.py"
            approved_snapshots = []
            if (c.ROOT / "protocol/registrations/v16_2e_technical_revision_v2.yaml").exists():
                approved_snapshots.append(snapshot_v1)
            if (c.ROOT / "protocol/registrations/v16_2e_technical_revision_v6.yaml").exists():
                approved_snapshots.append(snapshot_v6)
            if repaired_comparison and (c.ROOT / "protocol/registrations/v16_2e_technical_revision_v7.yaml").exists():
                approved_snapshots.append(snapshot_v1)
            locked_snapshot_matches = superseded_verifier and any(
                snapshot.exists() and c.sha256_file(snapshot) == expected for snapshot in approved_snapshots
            )
            if repaired_comparison:
                locked_snapshot_matches = any(
                    snapshot.exists() and c.sha256_file(snapshot) == expected for snapshot in approved_snapshots
                )
            check(f"code_identity:{path.name}:{relative}", current_matches or locked_snapshot_matches)
    dispatch = c.load_json(c.ROOT / "provenance/controller_dispatch_v16_2e_v1/dispatch.json")
    dispatch_verification = dispatch.get("preparation_verification") or {}
    check("dispatch_373_of_373", dispatch_verification.get("failed_count") == 0 and dispatch_verification.get("check_count") == 373)
    revision = c.load_yaml(c.ROOT / "protocol/registrations/v16_2e_technical_revision_v2.yaml")
    revision_snapshot = c.ROOT / revision["original_code_snapshot"]
    check("technical_revision_v2_science_unchanged", revision.get("scientific_configuration_changed") is False and revision.get("production_outputs_changed") is False and c.sha256_file(revision_snapshot) == revision["original_sha256"])
    revision_v6 = c.load_yaml(c.ROOT / "protocol/registrations/v16_2e_technical_revision_v6.yaml")
    verifier_snapshot_v6 = c.ROOT / revision_v6["original_verifier_snapshot"]
    check("technical_revision_v6_science_unchanged", revision_v6.get("scientific_configuration_changed") is False and c.sha256_file(verifier_snapshot_v6) == revision_v6["original_verifier_sha256"])
    repair_receipt = c.load_json(c.PROVENANCE / "technical_revision_v3/repair_receipt.json")
    check("technical_identity_repair_v3_passed", repair_receipt.get("status") == "passed" and repair_receipt.get("parquet_files_repaired") == 220 and repair_receipt.get("identity_cells_repaired") == 284726 and repair_receipt.get("fixed_reference_model_joins_validated") == 250 and repair_receipt.get("numeric_arrays_changed") == 0)
    check("technical_identity_repair_program_registered", c.sha256_file(c.ROOT / revision_v6["identity_repair_program"]["path"]) == revision_v6["identity_repair_program"]["sha256"])
    revision_v7 = c.load_yaml(c.ROOT / "protocol/registrations/v16_2e_technical_revision_v7.yaml")
    check("technical_revision_v7_science_unchanged", revision_v7.get("scientific_configuration_changed") is False and c.sha256_file(c.ROOT / revision_v7["original_comparison_snapshot"]) == revision_v7["original_comparison_sha256"] and c.sha256_file(c.ROOT / revision_v7["original_verifier_snapshot"]) == revision_v7["original_verifier_sha256"])
    revision_v8 = c.load_yaml(c.ROOT / "protocol/registrations/v16_2e_technical_revision_v8.yaml")
    check("technical_revision_v8_science_unchanged", revision_v8.get("scientific_configuration_changed") is False and c.sha256_file(c.ROOT / revision_v8["original_verifier_snapshot"]) == revision_v8["original_verifier_sha256"])
    revision_v9 = c.load_yaml(c.ROOT / "protocol/registrations/v16_2e_technical_revision_v9.yaml")
    check("technical_revision_v9_science_unchanged", revision_v9.get("scientific_configuration_changed") is False and c.sha256_file(c.ROOT / revision_v9["original_verifier_snapshot"]) == revision_v9["original_verifier_sha256"])

    cohort = c.load_yaml(COHORT_REGISTRATION)
    nested = pd.read_csv(c.MANIFEST / "development_patient_order.tsv", sep="\t")
    frozen = pd.read_csv(c.MANIFEST / "frozen_frontend_inputs.tsv", sep="\t")
    screening = pd.read_csv(c.MANIFEST / "cohort_slide_screening.tsv", sep="\t")
    check("eligible_development_denominator", len(nested) == int(cohort["eligible_development_patients"]) and nested.patient_id.nunique() == len(nested))
    check("one_selected_WSI_per_development_patient", nested.wsi_id.nunique() == len(nested))
    for P in c.TRAINING_SIZES:
        member = pd.read_csv(c.MANIFEST / f"training_{P}_ordered.tsv", sep="\t")
        check(f"nested_P{P}_exact_prefix", len(member) == P and member.patient_id.astype(str).tolist() == nested.iloc[:P].patient_id.astype(str).tolist())
    original = [str(row["patient_id"]) for row in c.load_yaml(c.TRAINING_SOURCE)["records"]]
    check("original20_order_unchanged", nested.iloc[:20].patient_id.astype(str).tolist() == original)
    confirmation = {str(row["patient_id"]) for row in c.load_yaml(c.CONFIRMATION_SOURCE)["records"]}
    reference = {str(row["patient_id"]) for row in c.load_yaml(c.REFERENCE_SOURCE)["records"]}
    check("reference_and_confirmation_excluded_from_development", not (set(nested.patient_id.astype(str)) & (confirmation | reference)))
    confirmation_rows = screening.loc[screening.patient_id.astype(str).isin(confirmation)]
    check("confirmation_all_WSI_headers_pixels_sealed", len(confirmation_rows) > 0 and not c.boolean_series(confirmation_rows.header_checked).any() and int(cohort["confirmation_pixels_or_headers_read"]) == 0)
    check("outside_P100_cache_only", (nested.iloc[100:].membership == "development_cache_only").all() and not c.boolean_series(nested.iloc[100:].shared_fit_authorized).any())
    check("frozen_inputs_development_plus_reference", len(frozen) == len(nested) + 6 and frozen.wsi_id.nunique() == len(frozen))
    for row in frozen.itertuples(index=False):
        path = Path(row.wsi_path); stat = path.stat()
        check(f"frozen_input_stat:{row.wsi_id}", stat.st_size == int(row.size_bytes) and stat.st_mtime_ns == int(row.mtime_ns_at_freeze))
        check(f"frozen_input_content:{row.wsi_id}", c.sha256_file(path) == str(row.wsi_content_sha256))

    reuse = c.load_json(c.MANIFEST / "reused_26_asset_audit.json")
    check("reused_26_full_audit", reuse.get("accepted_asset_count") == 26 and reuse.get("status") == "passed" and reuse.get("recomputed_file_hash_count") == 130)
    assets = pd.read_parquet(c.MANIFEST / "local_asset_manifest.parquet")
    task = pd.read_csv(c.MANIFEST / "frontend_task_ledger.tsv", sep="\t")
    check("frontend_asset_WSI_identity_complete", len(assets) == 362 and not assets.wsi_id.isna().any() and assets.wsi_id.astype(str).str.lower().ne("nan").all() and assets.wsi_id.nunique() == len(assets))
    check("frontend_fixed_denominator_retained", len(task) == len(frozen) and task.wsi_id.nunique() == len(task))
    check("frontend_asset_rows_match_success", len(assets) == int(task.frontend_status.isin(["reused_accepted_read_only", "new_production_complete"]).sum()))
    reused_assets = assets.loc[assets.frontend_status.astype(str) == "reused_accepted_read_only"]
    reused_audit = pd.read_csv(c.MANIFEST / "reused_26_asset_audit.tsv", sep="\t")
    check(
        "accepted26_not_recomputed",
        len(reused_assets) == 26
        and set(reused_assets.wsi_id.astype(str)) == set(reused_audit.wsi_id.astype(str))
        and reused_assets.source_run_id.astype(str).ne(c.RUN_ID).all(),
    )
    for asset in assets.itertuples(index=False):
        paths = {
            "acquisition_manifest": Path(asset.acquisition_manifest_path),
            "feature_mapping": Path(asset.feature_mapping_path), "descriptor": Path(asset.descriptor_path),
            "cluster_summary": Path(asset.cluster_summary_path), "patch_local_mapping": Path(asset.patch_local_mapping_path),
        }
        for key, path in paths.items():
            check(f"asset_hash:{asset.wsi_id}:{key}", c.sha256_file(path) == str(getattr(asset, f"{key}_sha256")))
        descriptor = np.load(paths["descriptor"], mmap_mode="r", allow_pickle=False)
        mapping = pd.read_parquet(paths["patch_local_mapping"])
        clusters = pd.read_csv(paths["cluster_summary"], sep="\t")
        check(f"asset_K50_shape_nonempty:{asset.wsi_id}", descriptor.shape == (50, 3072) and len(clusters) == 50 and mapping.local_id.nunique() == 50)
        check(f"asset_area_conserved:{asset.wsi_id}", math.isclose(math.fsum(mapping.effective_valid_tissue_area_um2), math.fsum(clusters.effective_area_um2), rel_tol=1e-12, abs_tol=1e-12))
        if str(asset.source_run_id) == c.RUN_ID:
            encoder = c.load_json(c.RESULT / f"features/{asset.wsi_id}/encoder_summary.json")
            main = c.load_json(c.RESULT / f"local_fit/{asset.wsi_id}/main/local_fit_summary.json")
            replay = c.load_json(c.RESULT / f"local_fit/{asset.wsi_id}/replay/local_fit_summary.json")
            check(f"new_encoder_replay:{asset.wsi_id}", encoder.get("status") == "complete_replay_passed" and (encoder.get("replay") or {}).get("rtol_atol_1e_12"))
            identity = encoder.get("process_identity") or {}
            check(f"new_encoder_exact_python:{asset.wsi_id}", identity.get("os_cmdline_nonempty_tokens") == ["python"] and identity.get("nvitop_command_exact") == "python")
            check(f"new_local_main_replay:{asset.wsi_id}", main.get("status") == "passed" and (replay.get("replay") or {}).get("status") == "passed")

    panel_registration = c.load_yaml(PANEL_REGISTRATION)
    selection = pd.read_csv(c.MANIFEST / "panel_selection_manifest.tsv", sep="\t")
    render = pd.read_csv(c.RESULT / "pathology_panel/panel_render_manifest.tsv", sep="\t")
    check("panel_exact_72_slots", len(selection) == 72 and selection.panel_id.nunique() == 72)
    check("panel_six_by_four_by_three", selection.wsi_id.nunique() == 6 and selection.groupby(["wsi_id", "stratum"]).size().eq(3).all() and set(selection.stratum) == set(STRATA))
    check("panel_locked_before_comparison", panel_registration.get("comparison_outputs_existing_at_lock") == [] and panel_registration.get("panel_pixels_read_before_lock") == 0)
    blind = pd.read_csv(c.ARTIFACT / "pathology_blind_review_package/blind_manifest.tsv", sep="\t")
    check("blind_manifest_neutral_columns", blind.columns.tolist() == ["panel_id", "image_available", "blind_image_path", "blind_image_sha256"])
    html_text = (c.ARTIFACT / "pathology_blind_review_package/index.html").read_text(encoding="utf-8")
    check("blind_HTML_contains_no_unblinded_identity", not any(token in html_text for token in ["TCGA-", "global_state", "local_key", "old_supported_state"]))
    for row in render.itertuples(index=False):
        image_path = c.ROOT / row.blind_image_path
        with Image.open(image_path) as image_value: shape = image_value.size
        check(f"panel_image:{row.panel_id}", shape == (224, 224) and c.sha256_file(image_path) == str(row.blind_image_sha256))
    panel_summary = c.load_json(c.RESULT / "pathology_panel/panel_summary.json")
    check("manual_review_not_fabricated", panel_summary.get("manual_review_status") == "pending_external_review" and panel_summary.get("pathology_validation_complete") is False and panel_summary.get("reviewer_count") == 0)

    if comparison.COMPARISON_REGISTRATION.exists():
        design = pd.read_csv(c.MANIFEST / "comparison_design_270_slots.tsv", sep="\t")
        ledger = pd.read_csv(c.RESULT / "comparison/global_fit_ledger_270.tsv", sep="\t")
        check("comparison_design_270_250_35_215_20", len(design) == 270 and int(c.boolean_series(design.capacity_sufficient).sum()) == 250 and int((design.registered_source == "reuse_accepted_V16_2_main_fit").sum()) == 35 and int((design.registered_source == "new_V16_2E_main_fit").sum()) == 215 and int((design.registered_source == "capacity_insufficient_registered_skip").sum()) == 20)
        check("fit_ledger_all_slots", len(ledger) == 270 and int((ledger.status == "complete").sum()) == 250 and int((ledger.status == "capacity_insufficient").sum()) == 20)
        for P in c.TRAINING_SIZES:
            shared = c.RESULT / f"comparison/P{P:03d}/shared"
            summary = c.load_json(shared / "shared_summary.json")
            frame = pd.read_parquet(shared / "local_cluster_inputs.parquet")
            basis = np.load(next(shared.glob("pca_basis_*x3072.float64.npy")), allow_pickle=False)
            check(f"PCA_rank_and_prefix:P{P}", int(summary["rank"]) >= 128 and basis.shape[0] >= 128 and np.array_equal(basis[:32], basis[:128][:32]))
            weights = frame.loc[frame.role == "training_candidate"].groupby("patient_id").fit_weight.sum().to_numpy()
            check(f"patient_equal_weights:P{P}", len(weights) == P and np.allclose(weights, 1 / P, rtol=1e-12, atol=1e-12))
            check(f"reference_weight_zero:P{P}", frame.loc[frame.role == "old_reference", "fit_weight"].eq(0).all())
            if P == 20: check("P20_historical_PCA32_numeric_equivalence", summary["historical_P20_PCA32_check"]["all_numeric_equivalent"] is True)
        for row in ledger.loc[ledger.status == "complete"].itertuples(index=False):
            P, dimension, G, seed = int(row.P), int(row.pca_dimension), int(row.G), int(row.seed)
            path = comparison.model_dir(P, dimension, G, seed)
            shared = c.RESULT / f"comparison/P{P:03d}/shared"
            frame = pd.read_parquet(shared / "local_cluster_inputs.parquet")
            scores = np.load(next(shared.glob("all_scores_*x*.float64.npy")), mmap_mode="r", allow_pickle=False)
            mask = (frame.role == "training_candidate").to_numpy(dtype=bool)
            centers = np.load(path / f"global_centers_PCA{dimension}.float64.npy", allow_pickle=False)
            labels = np.load(path / "training_labels.int32.npy", allow_pickle=False)
            recomputed, _ = base.nearest_centers(np.asarray(scores[mask, :dimension]), centers)
            check(f"global_reload:{P}:{dimension}:{G}:{seed}", centers.shape == (G, dimension) and np.array_equal(recomputed, labels) and len(np.unique(labels)) == G)
            support, _ = comparison._support_table(frame.loc[mask].reset_index(drop=True), labels, frame.loc[mask, "fit_weight"].to_numpy(dtype=float), G, P)
            stored = pd.read_csv(path / "training_state_support.tsv", sep="\t")
            support_identity = np.array_equal(support.global_state_id.to_numpy(dtype=int), stored.global_state_id.to_numpy(dtype=int)) and np.array_equal(support.distinct_local_clusters.to_numpy(dtype=int), stored.distinct_local_clusters.to_numpy(dtype=int)) and np.array_equal(support.distinct_patients.to_numpy(dtype=int), stored.distinct_patients.to_numpy(dtype=int)) and np.array_equal(c.boolean_series(support.supported).to_numpy(), c.boolean_series(stored.supported).to_numpy())
            check(f"global_support:{P}:{dimension}:{G}:{seed}", support_identity and np.allclose(support.patient_balanced_area_weight, stored.patient_balanced_area_weight, rtol=1e-12, atol=1e-12))
        reference_positions = pd.read_csv(c.HISTORICAL_MANIFEST / "fixed_reference_positions.tsv", sep="\t")
        pair_table = pd.read_csv(c.RESULT / "comparison/evaluation/pairwise_reference_ARI.tsv", sep="\t")
        evaluation = pd.read_csv(c.RESULT / "comparison/evaluation/G_evaluation_all_cells.tsv", sep="\t")
        check("fixed_reference_52896_six", len(reference_positions) == 52896 and reference_positions.patient_id.nunique() == 6)
        check("evaluation_50_cells_500_pairs", int((evaluation.status == "evaluated").sum()) == 50 and len(pair_table) == 500)
        for item in evaluation.loc[evaluation.status == "evaluated"].itertuples(index=False):
            subset = pair_table.loc[(pair_table.P == item.P) & (pair_table.pca_dimension == item.pca_dimension) & (pair_table.G == item.G)]
            arrays = {seed: comparison._reference_labels(int(item.P), int(item.pca_dimension), int(item.G), seed, reference_positions)[0] for seed in c.SEEDS}
            aris = [float(adjusted_rand_score(arrays[left], arrays[right])) for index, left in enumerate(c.SEEDS) for right in c.SEEDS[index + 1:]]
            check(f"ARI_recompute:{item.P}:{item.pca_dimension}:{item.G}", len(subset) == 10 and np.allclose(sorted(aris), sorted(subset.ordinary_unweighted_ARI), rtol=1e-12, atol=1e-12) and math.isclose(float(item.A_seed_mean_pairwise_ARI), math.fsum(aris) / 10, rel_tol=1e-12, abs_tol=1e-12))
            score = 0.5 * float(item.A_seed_mean_pairwise_ARI) + 0.3 * (float(item.silhouette) + 1) / 2 + 0.2 * float(item.C_ref)
            check(f"Score_pre:{item.P}:{item.pca_dimension}:{item.G}", math.isclose(float(item.Score_pre), score, rel_tol=1e-12, abs_tol=1e-12))
        variance = pd.read_csv(c.RESULT / "comparison/variance/pca_variance_decomposition.tsv", sep="\t")
        check("variance_T_equals_B_plus_W", float(variance.T_minus_B_plus_W.abs().max()) < 1e-10)
        check("variance_2Cov_identity", np.allclose(variance["T"], variance.T_mean + variance.T_std + variance.T_2Cov, rtol=1e-12, atol=1e-12) and np.allclose(variance["B"], variance.B_mean + variance.B_std + variance.B_2Cov, rtol=1e-12, atol=1e-12) and np.allclose(variance["W"], variance.W_mean + variance.W_std + variance.W_2Cov, rtol=1e-12, atol=1e-12))
        figures = pd.read_csv(c.FIGURE / "figure_manifest.tsv", sep="\t")
        check("figure_png_pdf_pairs", len(figures) == 6 and figures.groupby("figure_id").format.apply(lambda values: set(values) == {"png", "pdf"}).all())
        for row in figures.itertuples(index=False): check(f"figure_hash:{row.figure_id}:{row.format}", c.sha256_file(c.ROOT / row.path) == str(row.sha256))

    resource_rows, accounting = _resource_rows()
    latest = _latest_attempts()
    check("latest_attempt_each_phase_success", all(row.get("status") == "complete" for row in latest), [(row["phase"], row["subject"], row["status"]) for row in latest if row.get("status") != "complete"])
    check("resource_monitor_errors_zero", accounting["monitor_error_count"] == 0)
    check("resource_CPU200_violations_zero", accounting["cpu200_violation_count"] == 0)
    pid_rows = [item for row in resource_rows for item in row["resource"].get("per_pid_evidence", []) if "python" in item.get("comm_values", [])]
    check("compute_comm_exact_python", bool(pid_rows) and all(item["comm_values"] == ["python"] for item in pid_rows))
    check("compute_affinity_at_most_two", all(all(len(value.split(",")) <= 2 for value in item.get("affinity_values", []) if value) for item in pid_rows))
    check("compute_PID_CPU_at_most_200", all(item.get("cpu_percent_peak") is None or float(item["cpu_percent_peak"]) <= 200.0 for item in pid_rows))
    gpu_rows = [item for row in resource_rows for item in row["resource"].get("gpu_process_evidence", []) if item.get("gpu_uuid") == row.get("gpu_uuid")]
    check("GPU_raw_name_python_and_at_most_two_UUID", bool(gpu_rows) and all(item.get("raw_process_name") == "python" for item in gpu_rows) and len(accounting["gpu_uuids"]) <= 2)
    encoder_registration = c.load_yaml(ENCODER_REGISTRATION)
    check("shared_CPU_worker_budget_32", encoder_registration["shared_independent_worker_limit"] == 32 and sum({str(plan["gpu_uuid"]): int(plan["independent_decode_workers"]) for plan in encoder_registration["assignment"].values()}.values()) <= 32)
    locks_free = True
    for path in (c.WORK / "gpu_reservations").glob("*.lock"):
        with path.open("a+", encoding="utf-8") as handle:
            try: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except BlockingIOError: locks_free = False
    check("route_GPU_reservations_released", locks_free)
    ancestors = {item.pid for item in psutil.Process().parents()}; ancestors.add(os.getpid())
    background = []
    for process in psutil.process_iter(["pid", "name", "cwd"]):
        try:
            if process.pid not in ancestors and process.info.get("name") == "python" and process.info.get("cwd") == str(c.ROOT): background.append(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    check("no_background_route_python", not background, background)
    check("formal_boundaries_preserved", run_summary.get("formal_selected_G") is None and run_summary.get("analysis_authorized") is False and run_summary.get("V16_3_authorized") is False and run_summary.get("confirmation_access_authorized") is False)
    check("all_required_reports_exist", all(path.exists() and path.stat().st_size > 0 for path in REPORTS.values()))

    failed = [row for row in checks if not row["ok"]]
    receipt = {
        "schema_version": "contextmotifsurv.v16.V16_2E.independent_verification.1.0.0",
        "run_id": c.RUN_ID, "verified_at": c.now(), "mode": "readonly" if readonly else "write_once",
        "status": "passed" if not failed else "failed", "check_count": len(checks),
        "passed_count": len(checks) - len(failed), "failed_count": len(failed),
        "checks": checks, "failed_checks": failed,
        "preverification_summary_sha256": c.sha256_file(payload_path),
        "namespace_apparent_bytes_at_verification": _namespace_bytes(),
    }
    output = c.LOG / "independent_verification.json"
    if not readonly:
        if failed:
            attempt = len(list(c.LOG.glob("independent_verification_attempt*.json"))) + 1
            c.write_json_new(c.LOG / f"independent_verification_attempt{attempt:03d}.json", receipt)
        else:
            c.write_json_new(output, receipt)
            final = dict(run_summary)
            final["independent_verification_status"] = receipt["status"]
            final["independent_verification"] = str(output.relative_to(c.ROOT))
            final["independent_verification_sha256"] = c.sha256_file(output)
            final["independent_check_count"] = len(checks)
            final["independent_failure_count"] = len(failed)
            c.write_json_new(run_summary_path, final)
    else:
        stored = c.load_json(output)
        receipt["stored_receipt_status"] = stored.get("status")
        receipt["stored_receipt_sha256"] = c.sha256_file(output)
    return receipt
