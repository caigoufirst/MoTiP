"""Read-only audit of V16-3D resource streams and task attempt metadata.

This final snapshot deliberately runs without Monitor. Its own computation and
publication are disclosed as unsampled; adding a fabricated closing stream would
make the coverage claim stronger than the available evidence.
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN_ID = "v16_3d_state_stratified_reliability_v1"
RESOURCE_DIR = ROOT / "logs" / RUN_ID / "resources"
TASK_DIR = ROOT / "results" / RUN_ID / "tasks"
OUTPUT_DIR = ROOT / "results" / RUN_ID / "verification"
PANEL = (
    "TCGA-3M-AB47-01Z-00-DX1", "TCGA-BR-7703-01Z-00-DX1",
    "TCGA-CD-8524-01Z-00-DX1", "TCGA-BR-A4PE-01Z-00-DX1",
    "TCGA-CD-A4MG-01Z-00-DX1", "TCGA-FP-8210-01Z-00-DX1",
)
VARIANTS = ("local_seed/seed023", "local_seed/seed037", "shift/dx056_dy000",
            "shift/dx000_dy056", "shift/dx056_dy056")


def _stamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("resource timestamp has no timezone")
    return result.astimezone(timezone.utc)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _max(values):
    return max((value for value in values if value is not None), default=None)


def _affinity_ok(value):
    return (isinstance(value, list) and 1 <= len(value) <= 2
            and all(isinstance(cpu, int) and cpu >= 0 for cpu in value)
            and len(value) == len(set(value)))


def _write_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_tsv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                             else value for key, value in row.items()})
    temporary.replace(path)


def _streams():
    paths = {path.name.removesuffix(".jsonl") for path in RESOURCE_DIR.glob("*.jsonl")}
    paths.update(path.name.removesuffix(".summary.json") for path in RESOURCE_DIR.glob("*.summary.json"))
    result, errors, violations = [], [], []
    for stream_id in sorted(paths):
        samples_path = RESOURCE_DIR / (stream_id + ".jsonl")
        summary_path = RESOURCE_DIR / (stream_id + ".summary.json")
        records, stamps, summary = [], [], None
        local_errors = []
        if samples_path.exists():
            with samples_path.open() as source:
                for line_number, line in enumerate(source, 1):
                    try:
                        record = json.loads(line)
                        when = _stamp(record["UTC"])
                        for key in ("task", "pid", "comm", "cmdline", "CPU_percent", "cpu_seconds",
                                    "threads", "affinity", "rss_bytes"):
                            if key not in record:
                                raise ValueError("missing " + key)
                        records.append(record)
                        stamps.append(when)
                    except (ValueError, TypeError, KeyError) as error:
                        local_errors.append({"line": line_number, "error": repr(error)})
        else:
            local_errors.append({"error": "summary exists without sample file"})
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text())
                if not isinstance(summary, dict):
                    raise ValueError("summary is not an object")
            except (ValueError, TypeError) as error:
                summary = None
                local_errors.append({"error": "summary parse: " + repr(error)})
        if not records:
            local_errors.append({"error": "no readable resource samples"})
        first = records[0] if records else {}
        task, pid = first.get("task"), first.get("pid")
        identities_ok = bool(records) and all(row["comm"] == "python" and row["cmdline"] == ["python"]
                                              for row in records)
        affinities_ok = bool(records) and all(_affinity_ok(row["affinity"]) for row in records)
        stream_identity_ok = bool(records) and all(row["pid"] == pid and row["task"] == task for row in records)
        utc_order_ok = all(left <= right for left, right in zip(stamps, stamps[1:]))
        cpu_values = [row["CPU_percent"] for row in records if row["CPU_percent"] is not None]
        cpu_ok = all(_finite(value) and 0 <= value <= 200 for value in cpu_values)
        cumulative_cpu_ok = all(_finite(row["cpu_seconds"]) and row["cpu_seconds"] >= 0 for row in records)
        cumulative_cpu_ok = cumulative_cpu_ok and all(left["cpu_seconds"] <= right["cpu_seconds"]
                                                      for left, right in zip(records, records[1:]))
        for name, good in (("raw_identity", identities_ok), ("affinity", affinities_ok),
                           ("stream_task_pid_consistent", stream_identity_ok), ("utc_order", utc_order_ok),
                           ("interval_CPU", cpu_ok), ("cumulative_CPU", cumulative_cpu_ok)):
            if not good:
                violations.append({"stream_id": stream_id, "check": name})
        finite_cpus = [value for value in cpu_values if _finite(value)]
        peak_cpu = _max(finite_cpus)
        peak_rss = _max(row["rss_bytes"] for row in records if _finite(row["rss_bytes"]))
        peak_threads = _max(row["threads"] for row in records if _finite(row["threads"]))
        summary_consistent = None
        library_verified = None
        pool_count = None
        if isinstance(summary, dict):
            pools = summary.get("library_pools")
            pool_count = len(pools) if isinstance(pools, list) else None
            library_verified = (isinstance(pools, list)
                                and all(isinstance(pool, dict) and pool.get("num_threads") == 1 for pool in pools)
                                and summary.get("all_library_threads_one") is True)
            summary_consistent = (
                summary.get("task") == task and summary.get("pid") == pid
                and summary.get("samples") == len(records)
                and summary.get("peak_CPU_percent") == peak_cpu
                and summary.get("peak_rss_bytes") == peak_rss
                and summary.get("peak_threads") == peak_threads
                and bool(records) and summary.get("cpu_seconds") == records[-1]["cpu_seconds"]
                and summary.get("raw_identity_verified") is True
                and _affinity_ok(summary.get("affinity"))
                and _finite(summary.get("wall_seconds")) and summary["wall_seconds"] >= 0
            )
            if summary.get("violation") is not None:
                violations.append({"stream_id": stream_id, "check": "runtime_recorded_violation",
                                   "detail": summary["violation"]})
            if not library_verified:
                violations.append({"stream_id": stream_id, "check": "closed_library_pool_evidence"})
            if not summary_consistent:
                local_errors.append({"error": "summary differs from samples or required closure evidence"})
        gaps = [(right - left).total_seconds() for left, right in zip(stamps, stamps[1:])]
        row = {
            "stream_id": stream_id, "task": task, "pid": pid,
            "samples_path": str(samples_path), "summary_path": str(summary_path) if summary_path.exists() else None,
            "closed_monitor_stream": summary is not None,
            "readable_samples": len(records), "first_sample_UTC": records[0]["UTC"] if records else None,
            "last_sample_UTC": records[-1]["UTC"] if records else None,
            "sampled_span_seconds": (stamps[-1] - stamps[0]).total_seconds() if records else None,
            "largest_sample_gap_seconds": _max(gaps), "rate_samples": len(cpu_values),
            "CPU_rate_NA_samples": sum(row["CPU_percent"] is None for row in records),
            "peak_CPU_percent": peak_cpu, "peak_rss_bytes": peak_rss, "peak_threads": peak_threads,
            "sampled_cpu_seconds_delta": records[-1]["cpu_seconds"] - records[0]["cpu_seconds"]
                if records and cumulative_cpu_ok else None,
            "raw_identity_python_only": identities_ok, "affinity_at_most_two": affinities_ok,
            "stream_task_pid_consistent": stream_identity_ok, "UTC_order_valid": utc_order_ok,
            "CPU_intervals_at_most_200_percent": cpu_ok, "cumulative_CPU_valid": cumulative_cpu_ok,
            "summary_consistent": summary_consistent, "library_pools_count": pool_count,
            "closed_library_pools_one": library_verified,
            "parse_or_summary_errors": local_errors,
        }
        result.append(row)
        errors.extend({"stream_id": stream_id, **error} for error in local_errors)
    return result, errors, violations


def _concurrency(streams, snapshot, extend_unclosed=False):
    """Count overlapping [first,last] sample spans by stream, never by PID."""
    events = defaultdict(lambda: {"start": [], "end": []})
    for row in streams:
        if row["first_sample_UTC"] is None or not row["UTC_order_valid"]:
            continue
        begin, end = _stamp(row["first_sample_UTC"]), _stamp(row["last_sample_UTC"])
        if extend_unclosed and not row["closed_monitor_stream"]:
            end = max(end, snapshot)
        events[begin]["start"].append(row["stream_id"])
        events[end]["end"].append(row["stream_id"])
    current, peak, when, at_peak = set(), 0, None, []
    for timepoint in sorted(events):
        current.update(events[timepoint]["start"])
        if len(current) > peak:
            peak, when, at_peak = len(current), timepoint.isoformat(), sorted(current)
        current.difference_update(events[timepoint]["end"])
    return {"peak": peak, "first_peak_UTC": when, "streams_at_first_peak": at_peak,
            "endpoint_convention": "closed first-to-last sample spans; ties count conservatively",
            "PID_numbers_merged": False}


def _attempts(streams):
    rows, errors = [], []
    for path in sorted(TASK_DIR.glob("**/attempt.json")):
        try:
            value = json.loads(path.read_text())
            inferred_task = str(path.parent.parent.relative_to(TASK_DIR))
            task, pid = value["task_id"], value["pid"]
            start = _stamp(value["started_UTC"])
            end = _stamp(value["finished_UTC"]) if value.get("finished_UTC") else None
            if task != inferred_task:
                raise ValueError("attempt path/task mismatch")
            timestamp_order = end is None or start <= end
            matching = [row for row in streams if row["task"] == task.replace("/", "__")
                        and row["pid"] == pid and row["first_sample_UTC"] is not None]
            overlapping = [row["stream_id"] for row in matching
                           if _stamp(row["first_sample_UTC"]) <= (end or start)
                           and start <= _stamp(row["last_sample_UTC"])]
            covering = [row["stream_id"] for row in matching if end is not None
                        and _stamp(row["first_sample_UTC"]) <= start
                        and end <= _stamp(row["last_sample_UTC"])]
            rows.append({"task_id": task, "attempt": value["attempt"], "status": value["status"],
                         "pid": pid, "started_UTC": value["started_UTC"],
                         "finished_UTC": value.get("finished_UTC"), "wall_seconds": value.get("wall_seconds"),
                         "scientific_configuration_unchanged": value.get("scientific_configuration_unchanged"),
                         "timestamp_order_valid": timestamp_order, "error": value.get("error"),
                         "path": str(path), "resource_streams_matching_task_PID_time": overlapping,
                         "resource_streams_covering_entire_recorded_attempt": covering,
                         "resource_samples_cover_recorded_attempt": bool(covering) if end else None})
        except (ValueError, KeyError, TypeError) as error:
            errors.append({"path": str(path), "error": repr(error)})
    return rows, errors


def run():
    """Publish the final read-only metadata snapshot; call outside Monitor."""
    started = datetime.now(timezone.utc)
    streams, stream_errors, violations = _streams()
    attempts, attempt_errors = _attempts(streams)
    snapshot = datetime.now(timezone.utc)
    expected = {variant + "/" + wsi for variant in VARIANTS for wsi in PANEL}
    observed = {row["task_id"] for row in attempts}
    completed = {row["task_id"] for row in attempts if row["status"] == "complete"}
    by_task = defaultdict(list)
    for row in attempts:
        by_task[row["task_id"]].append(row)
    recoveries, duplicate_successes, overlaps = [], [], []
    for task, rows in by_task.items():
        rows.sort(key=lambda row: (row["started_UTC"], row["attempt"]))
        if len(rows) > 1:
            recoveries.append({"task_id": task, "attempt_count": len(rows),
                               "statuses_in_start_order": [row["status"] for row in rows],
                               "all_same_configuration_declared": all(row["scientific_configuration_unchanged"] is True for row in rows),
                               "later_complete": any(row["status"] == "complete" for row in rows[1:]),
                               "input_bytes_independently_compared": False})
        successes = [row for row in rows if row["status"] == "complete"]
        if len(successes) > 1:
            duplicate_successes.append({"task_id": task, "successful_attempts": [row["attempt"] for row in successes]})
        for index, first in enumerate(rows):
            for second in rows[index + 1:]:
                if first["finished_UTC"] and _stamp(second["started_UTC"]) < _stamp(first["finished_UTC"]):
                    overlaps.append({"task_id": task, "attempts": [first["attempt"], second["attempt"]]})
    concurrency = _concurrency(streams, snapshot)
    worker_streams = [row for row in streams if row["task"] in {task.replace("/", "__") for task in expected}]
    worker_concurrency = _concurrency(worker_streams, snapshot)
    possible_concurrency = _concurrency(streams, snapshot, extend_unclosed=True)
    numeric_pids = defaultdict(list)
    for row in streams:
        numeric_pids[row["pid"]].append(row)
    pid_collisions = [{"pid": pid, "stream_count": len(rows),
                       "overlap": _concurrency(rows, snapshot)}
                      for pid, rows in numeric_pids.items() if len(rows) > 1]
    unclosed = [row["stream_id"] for row in streams if not row["closed_monitor_stream"]]
    library_unknown = [row["stream_id"] for row in streams if row["closed_library_pools_one"] is None]
    cpu_rate_unknown = [row["stream_id"] for row in streams if row["rate_samples"] == 0]
    no_stream = [row["path"] for row in attempts if not row["resource_streams_matching_task_PID_time"]]
    no_full_coverage = [row["path"] for row in attempts if row["finished_UTC"]
                        and not row["resource_samples_cover_recorded_attempt"]]
    no_end = [row["path"] for row in attempts if row["finished_UTC"] is None]
    checks = {
        "resource_samples_present": bool(streams),
        "observed_all_stream_overlap_at_most_32": concurrency["peak"] <= 32,
        "observed_calculation_worker_stream_overlap_at_most_32": worker_concurrency["peak"] <= 32,
        "all_recorded_CPU_intervals_at_most_200_percent": all(row["CPU_intervals_at_most_200_percent"] for row in streams),
        "all_recorded_raw_identities_python_only": all(row["raw_identity_python_only"] for row in streams),
        "all_recorded_affinities_at_most_two": all(row["affinity_at_most_two"] for row in streams),
        "all_closed_stream_library_pools_one": all(row["closed_library_pools_one"] is True for row in streams if row["closed_monitor_stream"]),
        "recorded_stream_metadata_and_summaries_consistent": not stream_errors and not violations,
        "attempt_metadata_parses": not attempt_errors,
        "all_attempt_timestamps_valid": all(row["timestamp_order_valid"] for row in attempts),
        "all_attempts_same_configuration_declared": all(row["scientific_configuration_unchanged"] is True for row in attempts),
        "no_known_overlapping_attempts_same_task": not overlaps,
        "exact_original_30_tasks_observed": observed == expected,
        "all_original_30_tasks_have_complete_attempt": expected <= completed,
    }
    result = {
        "schema_version": "contextmotifsurv.v16.v16_3d.resource_recovery_audit.1",
        "run_id": RUN_ID, "audit_started_UTC": started.isoformat(), "created_UTC": snapshot.isoformat(),
        "observed_checks_passed": all(checks.values()), "checks": checks,
        "closed_resource_evidence_complete": not unclosed and not library_unknown and not stream_errors,
        "delivery_tasks_complete": observed == expected and expected <= completed and not no_end,
        "full_stage_zero_omissions_claimed": False,
        "limits": {"total_concurrent_CPU_workers": 32, "per_PID_all_threads_CPU_percent": 200,
                   "library_threads": 1, "logical_CPU_affinity_max": 2,
                   "raw_comm": "python", "raw_cmdline": ["python"], "GPU_authorized": False},
        "actual_peak_sampled_PID_CPU_percent": _max(row["peak_CPU_percent"] for row in streams),
        "actual_peak_sampled_PID_rss_bytes": _max(row["peak_rss_bytes"] for row in streams),
        "actual_peak_sampled_PID_threads": _max(row["peak_threads"] for row in streams),
        "observed_stream_interval_concurrency": concurrency,
        "observed_calculation_worker_interval_concurrency": worker_concurrency,
        "possible_concurrency_if_all_unclosed_tails_continued_until_audit": possible_concurrency,
        "same_numeric_PID_streams_kept_separate": pid_collisions,
        "resource_stream_count": len(streams), "closed_stream_count": len(streams) - len(unclosed),
        "unclosed_streams": unclosed, "library_threads_unverified_streams": library_unknown,
        "CPU_rate_unverified_streams": cpu_rate_unknown,
        "recorded_CPU_rate_samples": sum(row["rate_samples"] for row in streams),
        "recorded_CPU_rate_NA_samples": sum(row["CPU_rate_NA_samples"] for row in streams),
        "largest_recorded_sample_gap_seconds": _max(row["largest_sample_gap_seconds"] for row in streams),
        "stream_parse_or_summary_errors": stream_errors, "violations": violations,
        "expected_comparison_tasks": 30, "observed_unique_tasks": len(observed),
        "complete_unique_tasks": len(expected & completed), "missing_tasks": sorted(expected - observed),
        "missing_complete_tasks": sorted(expected - completed), "unexpected_tasks": sorted(observed - expected),
        "attempt_count": len(attempts), "attempt_status_counts": dict(Counter(row["status"] for row in attempts)),
        "failed_attempts": [row["path"] for row in attempts if row["status"] == "failed"],
        "recoveries": recoveries, "duplicate_successful_attempts": duplicate_successes,
        "known_overlapping_attempts_same_task": overlaps, "attempt_parse_errors": attempt_errors,
        "attempts_without_exact_resource_stream_match": no_stream,
        "finished_attempts_not_fully_covered_by_resource_samples": no_full_coverage,
        "attempts_without_recorded_end": no_end,
        "recovery_evidence_scope": "attempt metadata status/time/PID and same-configuration declarations; no input byte comparison or historical hash replay",
        "declared_unmonitored_operations": [
            {"operation": "pre-registration exploration, source creation/review and documentation editing",
             "monitor_present": False, "peak_CPU_percent": None, "started_UTC": None, "finished_UTC": None,
             "scope": "tool-mediated text and small metadata operations; no retained resource stream for the whole group"},
            {"operation": "process launch, Python imports and runtime.configure before each Monitor first sample",
             "monitor_present": False, "peak_CPU_percent": None, "started_UTC": None, "finished_UTC": None,
             "scope": "launcher constraints are not interval sampling evidence"},
            {"operation": "code/document writes, shell status probes and ad hoc result/navigation inspections between monitored jobs",
             "monitor_present": False, "peak_CPU_percent": None, "started_UTC": None, "finished_UTC": None,
             "scope": "not comprehensively sampled or reconstructed from process status"},
            {"operation": "resource audit calculation and JSON/TSV publication outside Monitor",
             "monitor_present": False, "peak_CPU_percent": None, "started_UTC": started.isoformat(),
             "finished_UTC": None, "scope": "this run() invocation; its archive writes occur after this snapshot"},
            {"operation": "after-last-sample cleanup and final report, navigation and handoff publication",
             "monitor_present": False, "peak_CPU_percent": None, "started_UTC": None, "finished_UTC": None,
             "scope": "not covered by the final monitored sample; later streams would require a new snapshot"},
        ],
        "historical_v16_3c_monitoring_gaps_preserved": {
            "prior_audit": "results/v16_3c_tissue_role_v3_v1/verification/resource_recovery_audit.json",
            "prior_engineering_record": "results/v16_3c_tissue_role_v3_v1/verification/controller_finalize_engineering_review_20260915.json",
            "reread_or_recomputed_by_this_audit": False,
            "statement": "V16-3C declared unmonitored code-generation, engineering/document operations and pre/post sampling gaps remain unchanged; this V16-3D audit does not erase or retrospectively cover them."},
        "monitoring_limits": [
            "CPU percentages are observed interval averages over all threads of one PID, not instantaneous maxima.",
            "First CPU rates and rate intervals below 250 ms remain NA; NA is neither a zero rate nor verified compliance.",
            "Each log stream is independent. Equal numeric PIDs from separate sandboxes are never merged.",
            "Concurrent stream counts use first-to-last sample spans, including controller and verification streams; they do not count unmonitored work.",
            "A summary closes Monitor, not the process. An unclosed stream's last sample does not establish process exit.",
            "Threadpool evidence is enumerated at closed Monitor exit and is not continuous measurement of every library thread setting.",
            "Sample timestamps and log files are read once for this bounded snapshot; edits or additional streams after the snapshot are outside coverage.",
            "No GPU telemetry is present in these resource inputs; CPU-only launch configuration must be stated separately from sampled GPU evidence.",
            "Observed compliance cannot establish full-stage zero omissions; the declared unsampled operations retain unknown peaks.",
        ],
        "input_scope": [str(RESOURCE_DIR / "*.jsonl"), str(RESOURCE_DIR / "*.summary.json"), str(TASK_DIR / "**/attempt.json")],
        "outputs": {"resource_streams": str(OUTPUT_DIR / "resource_streams.tsv"),
                    "task_attempts": str(OUTPUT_DIR / "task_attempts.tsv")},
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_tsv(OUTPUT_DIR / "resource_streams.tsv", streams)
    _write_tsv(OUTPUT_DIR / "task_attempts.tsv", attempts)
    _write_json(OUTPUT_DIR / "resource_recovery_audit.json", result)
    return result
