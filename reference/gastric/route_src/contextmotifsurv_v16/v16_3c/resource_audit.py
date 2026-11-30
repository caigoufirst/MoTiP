"""Read-only resource/recovery audit of the V16-3C namespace.

Resource identities are *streams*, not bare PIDs: independent stdin launches
can run in different PID namespaces and each report PID 12.  UTC intervals are
therefore compared without merging equal PIDs.  An unfinished stream's last
sample is never fabricated into an exit timestamp.

Only small JSON/JSONL/TSV metadata is read.  This module imports no scientific
package, loads no geometry arrays, and never examines a WSI or historical hash.
"""
from __future__ import annotations

import csv
import io
import os
import stat
import tempfile
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def instant(value):
    """Require timezone-aware recorded timestamps; do not infer a local zone."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("resource timestamp has no timezone: " + value)
    return parsed.timestamp()


def maximum(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def _json(path):
    return json.loads(path.read_text())


def read_stream(path):
    rows, errors = [], []
    with path.open() as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                row["_timestamp"] = instant(row["UTC"])
                rows.append(row)
            except (ValueError, KeyError, TypeError) as error:
                errors.append({"line": line_number, "error": repr(error)})
    summary_path = path.with_suffix(".summary.json")
    summary = None
    if summary_path.is_file():
        try:
            summary = _json(summary_path)
        except (ValueError, OSError) as error:
            errors.append({"summary": str(summary_path), "error": repr(error)})
    measured = [r.get("CPU_percent") for r in rows
                if isinstance(r.get("CPU_percent"), (int, float))
                and math.isfinite(r["CPU_percent"])]
    first, last = (rows[0], rows[-1]) if rows else ({}, {})
    intervals = [b["_timestamp"] - a["_timestamp"] for a, b in zip(rows, rows[1:])]
    null_intervals = [{"from_UTC": a["UTC"], "to_UTC": b["UTC"],
                       "seconds": b["_timestamp"] - a["_timestamp"],
                       "cpu_seconds_delta": b.get("cpu_seconds", 0) - a.get("cpu_seconds", 0)}
                      for a, b in zip(rows, rows[1:]) if b.get("CPU_percent") is None]
    violations = []
    for row in rows:
        failures = []
        if row.get("comm") != "python" or row.get("cmdline") != ["python"]:
            failures.append("raw_identity")
        if not row.get("affinity") or len(row["affinity"]) > 2:
            failures.append("affinity")
        if row.get("CPU_percent") is not None and row["CPU_percent"] > 200:
            failures.append("CPU_over_200_percent")
        if failures:
            violations.append({k: v for k, v in row.items() if k != "_timestamp"} | {"failures": failures})
    summary_checks = {}
    if summary is not None:
        summary_checks = {
            "sample_count": summary.get("samples") == len(rows),
            "PID_and_task": summary.get("pid") == first.get("pid") and summary.get("task") == first.get("task"),
            "actual_peak_CPU": summary.get("peak_CPU_percent") == maximum(measured),
            "actual_peak_RSS": summary.get("peak_rss_bytes") == maximum([r.get("rss_bytes") for r in rows]),
            "actual_peak_threads": summary.get("peak_threads") == maximum([r.get("threads") for r in rows]),
        }
        pools = summary.get("library_pools")
        library_one = (isinstance(pools, list) and summary.get("all_library_threads_one") is True
                       and all(p.get("num_threads") == 1 for p in pools))
        if not library_one:
            violations.append({"failures": ["library_threads_not_verified_one"], "summary": str(summary_path)})
        if summary.get("violation") is not None:
            violations.append({"failures": ["monitor_reported_violation"], "detail": summary["violation"]})
    else:
        library_one = None
    tasks = sorted({str(r.get("task")) for r in rows})
    pids = sorted({r.get("pid") for r in rows}, key=str)
    if len(tasks) > 1 or len(pids) > 1:
        errors.append({"error": "stream contains different task/PID identities", "tasks": tasks, "pids": pids})
    if any(value < 0 for value in intervals):
        errors.append({"error": "UTC timestamps moved backwards within this stream"})
    return {
        "stream": path.stem, "path": str(path), "task": first.get("task"), "pid": first.get("pid"),
        "first_sample_UTC": first.get("UTC"), "last_sample_UTC": last.get("UTC"),
        "observed_interval_seconds": (last.get("_timestamp", 0) - first.get("_timestamp", 0)) if rows else None,
        "samples": len(rows), "numeric_CPU_samples": len(measured),
        "actual_peak_CPU_percent": maximum(measured),
        "actual_peak_rss_bytes": maximum([r.get("rss_bytes") for r in rows]),
        "actual_peak_threads": maximum([r.get("threads") for r in rows]),
        "affinities_observed": sorted({tuple(r.get("affinity", [])) for r in rows}),
        "raw_identity_all_samples_python_only": bool(rows) and all(r.get("comm") == "python" and r.get("cmdline") == ["python"] for r in rows),
        "affinity_all_samples_at_most_two": bool(rows) and all(0 < len(r.get("affinity", [])) <= 2 for r in rows),
        "all_library_threads_one_at_close": library_one,
        "library_pools_at_close": summary.get("library_pools") if summary else None,
        "summary_present": summary is not None,
        "summary_checks": summary_checks,
        "summary_wall_seconds": summary.get("wall_seconds") if summary else None,
        "maximum_CPU_observation_interval_seconds": maximum(intervals),
        "CPU_rate_unreported_intervals": null_intervals,
        "unclosed_tail_after_UTC": last.get("UTC") if rows and summary is None else None,
        "violations": violations, "parse_or_identity_errors": errors,
    }


def overlap(intervals):
    """Peak half-open UTC interval overlap, with every stream a separate unit."""
    events = defaultdict(lambda: {"begin": set(), "end": set()})
    for name, start, stop in intervals:
        if stop <= start:
            continue
        events[start]["begin"].add(name)
        events[stop]["end"].add(name)
    active, peak, peak_time, peak_streams = set(), 0, None, []
    for stamp in sorted(events):
        active.difference_update(events[stamp]["end"])
        active.update(events[stamp]["begin"])
        if len(active) > peak:
            peak, peak_time, peak_streams = len(active), stamp, sorted(active)
    return {"peak": peak,
            "first_peak_UTC": datetime.fromtimestamp(peak_time, timezone.utc).isoformat() if peak_time is not None else None,
            "streams_at_first_peak": peak_streams}


def _attempts(result, streams):
    all_rows = []
    for subtree in ("tasks", "stability"):
        for path in sorted((result / subtree).rglob("attempt.json")):
            try:
                meta = _json(path)
                task_id = meta.get("task_id", str(path.parent.parent.relative_to(result / subtree)))
                start = instant(meta["started_UTC"])
                finish = instant(meta["finished_UTC"]) if meta.get("finished_UTC") else None
                exact_names = {task_id.replace("/", "__")}
                if subtree == "stability":
                    exact_names = {("stability/" + task_id).replace("/", "__")}
                candidates = []
                covered_finish = []
                for stream in streams:
                    if not stream["first_sample_UTC"] or stream["pid"] != meta.get("pid"):
                        continue
                    # A tiny UTC/monotonic bookkeeping difference at entry is
                    # immaterial: attempt start must actually lie in samples.
                    if not instant(stream["first_sample_UTC"]) <= start <= instant(stream["last_sample_UTC"]):
                        continue
                    exact = stream["task"] in exact_names
                    controller = subtree == "stability" and str(stream["task"]).startswith("stability")
                    if exact or controller:
                        candidates.append(stream["stream"])
                        if finish is not None and finish <= instant(stream["last_sample_UTC"]):
                            covered_finish.append(stream["stream"])
                inputs_path = path.parent / "inputs.json"
                inputs = _json(inputs_path) if inputs_path.is_file() else None
                all_rows.append({"subtree": subtree, "task_id": task_id,
                    "attempt": meta.get("attempt"), "status": meta.get("status"), "pid": meta.get("pid"),
                    "started_UTC": meta["started_UTC"], "finished_UTC": meta.get("finished_UTC"),
                    "wall_seconds": meta.get("wall_seconds"), "path": str(path),
                    "scientific_configuration_unchanged": meta.get("scientific_configuration_unchanged"),
                    "error": meta.get("error"), "resource_streams": candidates,
                    "resource_streams_covering_finished_attempt": covered_finish,
                    "input_metadata": inputs,
                    "timestamp_order_valid": finish is None or finish >= start})
            except (ValueError, KeyError, OSError, TypeError) as error:
                all_rows.append({"subtree": subtree, "path": str(path), "metadata_error": repr(error)})
    return all_rows


def capture(root):
    """Take a single metadata snapshot; also safe while authorized jobs run."""
    root = Path(root)
    run_id = "v16_3c_tissue_role_v3_v1"
    log, result = root / "logs" / run_id, root / "results" / run_id
    streams = [read_stream(path) for path in sorted((log / "resources").glob("*.jsonl"))]
    with (root / "manifests" / run_id / "tasks_392.tsv").open() as source:
        manifest = list(csv.DictReader(source, delimiter="\t"))
    failure_records = []
    for path in sorted((log / "failures").rglob("*.json")):
        failure_records.append({"path": str(path), **_json(path)})
    receipt_records = []
    for path in sorted(log.glob("pool_receipts*.json")):
        for receipt in _json(path):
            receipt_records.append({"receipt_file": str(path), **receipt})
    stop = _json(log / "pool_stopped.json") if (log / "pool_stopped.json").is_file() else None
    gap_path = log / "resource_monitoring_gaps.json"
    declared_gaps = _json(gap_path) if gap_path.is_file() else []
    return {"captured_UTC": utc_now(), "root": str(root), "run_id": run_id,
            "streams": streams, "manifest": manifest, "attempts": _attempts(result, streams),
            "failure_records": failure_records, "pool_receipts": receipt_records, "pool_stopped": stop,
            "declared_unmonitored_operations": declared_gaps}


def refresh_audit_stream(snapshot):
    """Read only this auditor's now-closed stream after its monitor exits."""
    for index, stream in enumerate(snapshot["streams"]):
        if stream["task"] == "resource_audit" and not stream["summary_present"]:
            snapshot["streams"][index] = read_stream(Path(stream["path"]))
    snapshot["captured_UTC"] = utc_now()
    return snapshot


def summarize(snapshot):
    streams, attempts, manifest = snapshot["streams"], snapshot["attempts"], snapshot["manifest"]
    stamp = instant(snapshot["captured_UTC"])
    observed, unresolved = [], []
    for stream in streams:
        if stream["first_sample_UTC"] and stream["last_sample_UTC"]:
            start, stop = instant(stream["first_sample_UTC"]), instant(stream["last_sample_UTC"])
            observed.append((stream["stream"], start, stop))
            unresolved.append((stream["stream"], start, stop if stream["summary_present"] else stamp))
    observed_peak, unresolved_peak = overlap(observed), overlap(unresolved)
    by_task = defaultdict(list)
    for row in attempts:
        if "metadata_error" not in row:
            by_task[row["subtree"], row["task_id"]].append(row)
    expected = {"tasks": {r["task_id"] for r in manifest},
                "stability": {r["task_id"] for r in manifest if r["kind"] != "baseline"}}
    completion, recoveries, duplicate_successes, overlapping_attempts = {}, [], [], []
    for subtree, task_ids in expected.items():
        complete = {task for task in task_ids if any(x["status"] == "complete" for x in by_task[subtree, task])}
        completion[subtree] = {"expected": len(task_ids), "complete": len(complete),
                               "missing_complete": sorted(task_ids - complete)}
    for (subtree, task), rows in sorted(by_task.items()):
        rows = sorted(rows, key=lambda r: r.get("attempt") or 0)
        successes = [r for r in rows if r["status"] == "complete"]
        if len(rows) > 1:
            recoveries.append({"subtree": subtree, "task_id": task,
                "attempts": [{k: r.get(k) for k in ("attempt", "status", "started_UTC", "finished_UTC", "error", "path", "scientific_configuration_unchanged")} for r in rows],
                "recovered_to_complete": bool(successes),
                "same_configuration_declared_all_attempts": all(r["scientific_configuration_unchanged"] is True for r in rows),
                "input_metadata_present_all_attempts": all(r["input_metadata"] is not None for r in rows),
                "input_metadata_equal_across_attempts": all(r["input_metadata"] == rows[0]["input_metadata"] for r in rows)})
        if len(successes) > 1:
            duplicate_successes.append({"subtree": subtree, "task_id": task, "attempts": [r["attempt"] for r in successes]})
        for index, first in enumerate(rows):
            if not first.get("finished_UTC"):
                continue
            for second in rows[index + 1:]:
                if second.get("finished_UTC") and max(instant(first["started_UTC"]), instant(second["started_UTC"])) < min(instant(first["finished_UTC"]), instant(second["finished_UTC"])):
                    overlapping_attempts.append({"subtree": subtree, "task_id": task,
                                                  "attempts": [first["attempt"], second["attempt"]]})
    unclosed = [s["stream"] for s in streams if not s["summary_present"]]
    stream_errors = [s["stream"] for s in streams if s["parse_or_identity_errors"] or not all(s["summary_checks"].values())]
    violations = [{"stream": s["stream"], **v} for s in streams for v in s["violations"]]
    unknown_library = [s["stream"] for s in streams if s["all_library_threads_one_at_close"] is None]
    exact_same_pid_overlaps = []
    grouped = defaultdict(list)
    for stream in streams:
        if stream["first_sample_UTC"] and stream["last_sample_UTC"]:
            grouped[stream["pid"]].append((stream["stream"], instant(stream["first_sample_UTC"]), instant(stream["last_sample_UTC"])))
    for pid, intervals in grouped.items():
        peak = overlap(intervals)
        if peak["peak"] > 1:
            exact_same_pid_overlaps.append({"pid": pid, **peak})
    checks = {
        "observed_stream_overlap_at_most_32": observed_peak["peak"] <= 32,
        "all_recorded_CPU_intervals_at_most_200_percent": not any("CPU_over_200_percent" in v["failures"] for v in violations),
        "all_recorded_raw_identities_python_only": bool(streams) and all(s["raw_identity_all_samples_python_only"] for s in streams),
        "all_recorded_affinities_at_most_two": bool(streams) and all(s["affinity_all_samples_at_most_two"] for s in streams),
        "all_closed_stream_library_pools_one": all(s["all_library_threads_one_at_close"] is not False for s in streams),
        "recorded_stream_summaries_consistent": not stream_errors,
        "no_known_overlapping_attempts_same_task": not overlapping_attempts,
        "all_attempts_same_configuration_declared": all(r.get("scientific_configuration_unchanged") is True for r in attempts),
        "recovery_inputs_unchanged_where_present": all(r["input_metadata_present_all_attempts"] and r["input_metadata_equal_across_attempts"] for r in recoveries),
    }
    return {
        "schema_version": "contextmotifsurv.v16.v16_3c.resource_recovery_audit.1",
        "created_UTC": snapshot["captured_UTC"], "run_id": snapshot["run_id"],
        "observed_checks_passed": all(checks.values()) and not violations,
        "closed_resource_evidence_complete": not unclosed and not stream_errors,
        "delivery_tasks_complete": all(not v["missing_complete"] for v in completion.values()),
        "checks": checks, "limits": {"total_concurrent_computing_PIDs": 32, "per_PID_total_CPU_percent": 200,
                                     "library_threads": 1, "logical_CPU_affinity": 2, "comm": "python", "cmdline": ["python"]},
        "actual_peak_sampled_PID_CPU_percent": maximum([s["actual_peak_CPU_percent"] for s in streams]),
        "actual_peak_PID_rss_bytes": maximum([s["actual_peak_rss_bytes"] for s in streams]),
        "actual_peak_PID_threads": maximum([s["actual_peak_threads"] for s in streams]),
        "observed_stream_interval_concurrency": observed_peak,
        "possible_concurrency_if_all_unclosed_tails_continued_until_audit": unresolved_peak,
        "same_numeric_PID_overlaps_kept_separate": exact_same_pid_overlaps,
        "resource_stream_count": len(streams), "closed_stream_count": len(streams) - len(unclosed),
        "unclosed_streams": unclosed, "library_threads_unverified_streams": unknown_library,
        "stream_parse_or_summary_errors": stream_errors, "violations": violations,
        "geometry_manifest_unique_tasks": len(expected["tasks"]),
        "manifest_kind_counts": dict(Counter(r["kind"] for r in manifest)),
        "completion": completion,
        "attempt_count": len(attempts), "attempt_status_counts": dict(Counter(r.get("status", "metadata_error") for r in attempts)),
        "recoveries": recoveries, "duplicate_successful_attempts": duplicate_successes,
        "known_overlapping_attempts_same_task": overlapping_attempts,
        "attempts_without_exact_resource_stream_match": [r for r in attempts if not r.get("resource_streams")],
        "finished_attempts_not_fully_covered_by_resource_samples": [r for r in attempts if r.get("finished_UTC") and not r.get("resource_streams_covering_finished_attempt")],
        "attempts_without_recorded_end": [r for r in attempts if not r.get("finished_UTC")],
        "declared_unmonitored_operations": snapshot["declared_unmonitored_operations"],
        "failure_record_count": len(snapshot["failure_records"]), "failure_records": snapshot["failure_records"],
        "pool_receipt_count": len(snapshot["pool_receipts"]),
        "nonzero_pool_receipts": [r for r in snapshot["pool_receipts"] if r.get("returncode") != 0],
        "last_pool_stopped_record": snapshot["pool_stopped"],
        "monitoring_limits": [
            "Peak CPU is the actual maximum recorded interval-average CPU of all threads in one PID; it is not an instantaneous peak.",
            "Concurrency uses one distinct resource stream per invocation and UTC first/last sample intervals; equal PIDs in different invocations are not collapsed.",
            "For a closed stream the last sample closes only the monitor interval, not the operating-system process lifetime.",
            "Startup/imports before the first monitor sample and interpreter shutdown after its last sample have no complete resource time series; this audit does not fabricate their endpoints or zero CPU.",
            "Unclosed tails remain unknown. The possible-concurrency calculation extends them to the audit time only as an upper-bound scenario, not an assertion that those processes stayed alive.",
            "A null first CPU sample has no rate; short endpoint intervals with null CPU rates are listed per stream, never converted to zero.",
            "Library pools are measured at monitor close; runtime.configure sets registered thread environments and loaded pools to one before work. No GPU is requested.",
            "The audit's own resource stream is refreshed after closing its monitor; final JSON/TSV materialization is outside that monitor interval.",
        ],
        "streams": streams, "attempts": attempts,
    }


def atomic_write_text(path, payload):
    """Replace one small document without modifying shared archive inodes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='') as target:
            target.write(payload)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_report(report, root):
    out = Path(root) / "results" / report["run_id"] / "verification"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "resource_recovery_audit.json"
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    snapshots = out / "resource_audit_snapshots"
    snapshots.mkdir(exist_ok=True)
    timestamp = datetime.fromisoformat(report["created_UTC"]).strftime("%Y%m%dT%H%M%S.%fZ")
    atomic_write_text(snapshots / (timestamp + ".json"), payload)
    atomic_write_text(path, payload)
    fields = ["stream", "task", "pid", "first_sample_UTC", "last_sample_UTC", "samples", "numeric_CPU_samples",
              "summary_present", "actual_peak_CPU_percent", "actual_peak_rss_bytes", "actual_peak_threads",
              "raw_identity_all_samples_python_only", "affinity_all_samples_at_most_two", "all_library_threads_one_at_close",
              "unclosed_tail_after_UTC"]
    target = io.StringIO(newline='')
    writer = csv.DictWriter(target, fields, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(report["streams"])
    atomic_write_text(out / "resource_streams.tsv", target.getvalue())
    fields = ["subtree", "task_id", "attempt", "status", "pid", "started_UTC", "finished_UTC",
              "scientific_configuration_unchanged", "error", "path"]
    target = io.StringIO(newline='')
    writer = csv.DictWriter(target, fields, delimiter="\t", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(report["attempts"])
    atomic_write_text(out / "task_attempts.tsv", target.getvalue())
    return path


def fixture():
    """Focused UTC/PID regression: same PID streams must count separately."""
    a = instant("2026-09-15T00:00:00+00:00")
    result = overlap([("container_a_pid12", a, a + 10), ("container_b_pid12", a + 2, a + 8),
                      ("successive_pid12", a + 10, a + 11)])
    assert result["peak"] == 2
    assert result["streams_at_first_peak"] == ["container_a_pid12", "container_b_pid12"]
    assert instant("2026-09-15T08:00:00+08:00") == a
    assert maximum([None]) is None
    return {"passed": True, "cases": ["same_PID_different_streams", "half_open_successive_intervals", "UTC_zone_normalization", "missing_peak_is_null"]}
