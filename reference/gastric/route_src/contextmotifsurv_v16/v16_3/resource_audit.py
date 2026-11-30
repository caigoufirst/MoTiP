"""Read-only resource/attempt evidence audit, including controllers and failures.

Resource files are process identities together with their UTC intervals, never
bare PIDs: separate sandbox namespaces reuse the same numeric PID. This audit
does not query hardware, launch workers, reset cards or modify old receipts.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import common as c


def _time(value: str) -> float:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _iso(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonlines(path: Path, unknowns: list) -> list[dict]:
    result = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            unknowns.append({"type": "incomplete_or_invalid_jsonl_line", "file": str(path), "line": line_number})
    return result


def _apps(raw: str) -> list[dict]:
    result = []
    for fields in csv.reader(str(raw).splitlines()):
        fields = [item.strip() for item in fields]
        if len(fields) < 3:
            continue
        try:
            pid = int(fields[1])
        except ValueError:
            continue
        memory = None
        if len(fields) > 3:
            try:
                memory = float(fields[3].split()[0])
            except ValueError:
                pass
        result.append({"UUID": fields[0], "PID": pid, "Command": fields[2], "memory_MiB": memory})
    return result


def _gpus(raw: str) -> dict[str, dict]:
    result = {}
    for fields in csv.reader(str(raw).splitlines()):
        fields = [item.strip() for item in fields]
        if len(fields) < 6:
            continue
        try:
            result[fields[1]] = {"index": int(fields[0]), "name": fields[2],
                                 "memory_used_MiB": float(fields[-3].split()[0]),
                                 "memory_total_MiB": float(fields[-2].split()[0]),
                                 "utilization_percent": float(fields[-1].split()[0])}
        except ValueError:
            continue
    return result


def _concurrency(intervals: list[dict]) -> dict:
    events = []
    for item in intervals:
        events.extend([(item["start"], 1, item["identity"]), (item["end"], -1, item["identity"])])
    active, maximum, at, identities = set(), 0, None, []
    # Closed intervals are conservative at an exact coincident endpoint.
    for instant, delta, identity in sorted(events, key=lambda value: (value[0], -value[1])):
        if delta > 0:
            active.add(identity)
        else:
            active.discard(identity)
        if len(active) > maximum:
            maximum, at, identities = len(active), instant, sorted(active)
    return {"peak": maximum, "UTC": _iso(at) if at is not None else None,
            "identities_at_peak": identities, "endpoint_convention": "closed; start counted before simultaneous end"}


def _process_evidence(audit_time: float, unknowns: list, violations: list) -> tuple[list, list]:
    processes, intervals = [], []
    for source in sorted((c.LOG / "resources").glob("*.jsonl")):
        rows = _jsonlines(source, unknowns)
        if not rows:
            unknowns.append({"type": "empty_resource_file", "file": str(source)})
            continue
        groups, current = [], []
        for row in rows:
            if current and (row.get("pid") != current[-1].get("pid")
                            or row.get("task") != current[-1].get("task")
                            or _time(row["UTC"]) < _time(current[-1]["UTC"])
                            or float(row.get("cpu_seconds", 0)) < float(current[-1].get("cpu_seconds", 0))):
                groups.append(current)
                current = []
            current.append(row)
        groups.append(current)
        summary_file = source.with_suffix(".summary.json")
        summary = _read(summary_file) if summary_file.exists() else None
        for group_index, observed in enumerate(groups):
            first, last = observed[0], observed[-1]
            identity = str(source.relative_to(c.ROOT))+f"#segment{group_index+1}@{first['UTC']}"
            this_summary = summary if group_index == len(groups)-1 else None
            complete = this_summary is not None
            start, end_observed = _time(first["UTC"]), _time(last["UTC"])
            end = end_observed if complete else audit_time
            intervals.append({"identity": identity, "start": start, "end": end})
            valid_rates, reported_valid_rates, short_finite = [], [], []
            missing_rates = 0
            for i, row in enumerate(observed):
                dt = None if i == 0 else _time(row["UTC"])-_time(observed[i-1]["UTC"])
                dcpu = None if i == 0 else float(row["cpu_seconds"])-float(observed[i-1]["cpu_seconds"])
                rate = None if dt is None or dt < .25 else dcpu/dt*100
                if rate is not None:
                    valid_rates.append(rate)
                    if row.get("CPU_percent") is not None:
                        reported_valid_rates.append(float(row["CPU_percent"]))
                elif row.get("CPU_percent") is not None:
                    short_finite.append({"UTC": row["UTC"], "interval_seconds": dt,
                                         "historical_reported_percent": row["CPU_percent"],
                                         "audited_percent": None})
                else:
                    missing_rates += 1
                if row.get("comm") != "python" or row.get("cmdline") != ["python"]:
                    violations.append({"type": "raw_CPU_process_identity", "identity": identity, "sample": row})
                if not isinstance(row.get("affinity"), list) or not row["affinity"]:
                    unknowns.append({"type": "missing_affinity", "identity": identity, "UTC": row["UTC"]})
                elif len(row["affinity"]) > 2:
                    violations.append({"type": "CPU_affinity_above2", "identity": identity, "sample": row})
                if rate is not None and rate > 200:
                    violations.append({"type": "reconstructed_PID_CPU_above200", "identity": identity, "UTC": row["UTC"], "CPU_percent": rate})
                if row.get("CPU_percent") is not None and dt is not None and dt >= .25 and row["CPU_percent"] > 200:
                    violations.append({"type": "recorded_PID_CPU_above200", "identity": identity, "sample": row})
            pools = None if this_summary is None else this_summary.get("library_pools")
            library_ok = None if pools is None else all(pool.get("num_threads") == 1 for pool in pools)
            if library_ok is False:
                violations.append({"type": "library_threads_above1", "identity": identity, "pools": pools})
            if pools is None:
                unknowns.append({"type": "library_thread_final_summary_unavailable", "identity": identity,
                                 "explanation": "still running or historical segment summary overwritten"})
            if this_summary and this_summary.get("violation"):
                violations.append({"type": "monitor_recorded_violation", "identity": identity, "value": this_summary["violation"]})
            if len(groups) > 1:
                unknowns.append({"type": "resource_basename_reused", "identity": identity,
                                 "summary_applies_only_to_last_segment": True})
            delta_cpu = float(last["cpu_seconds"])-float(first["cpu_seconds"])
            processes.append({"identity": identity, "resource_file": str(source.relative_to(c.ROOT)),
                              "task": first.get("task"), "namespace_PID": first.get("pid"),
                              "start_UTC": first["UTC"], "last_observed_UTC": last["UTC"],
                              "conservative_end_UTC": _iso(end), "finished_summary_available": complete,
                              "controller_included": "controller" in str(first.get("task", "")).lower(),
                              "samples": len(observed), "CPU_percent_peak_reconstructed_valid_intervals": max(valid_rates) if valid_rates else None,
                              "CPU_percent_peak_reported_valid_intervals": max(reported_valid_rates) if reported_valid_rates else None,
                              "CPU_rate_null_initial_or_short_samples": missing_rates,
                              "historical_short_interval_rates_invalidated": short_finite,
                              "cpu_seconds_measured_interval_delta": delta_cpu,
                              "cpu_seconds_process_counter_at_last_observation": float(last["cpu_seconds"]),
                              "cpu_seconds_before_monitor": float(first["cpu_seconds"]),
                              "wall_seconds_observed": end_observed-start,
                              "peak_rss_bytes": max(row.get("rss_bytes", 0) for row in observed),
                              "peak_OS_threads": max(row.get("threads", 0) for row in observed),
                              "max_affinity_count": max(len(row.get("affinity", [])) for row in observed),
                              "comm_and_cmdline_all_python": all(row.get("comm") == "python" and row.get("cmdline") == ["python"] for row in observed),
                              "library_threads_one_final_observation": library_ok})
    for source in sorted((c.LOG / "resources").glob("*.violation.json")):
        violations.append({"type": "preserved_monitor_violation_file", "file": str(source.relative_to(c.ROOT)), "value": _read(source)})
    return processes, intervals


def _attempt_evidence(processes: list, unknowns: list) -> tuple[list, dict]:
    receipts = []
    for path in sorted(c.RESULT.rglob("attempt.json")):
        value = _read(path)
        pixels, pixel_source = value.get("new_pixel_reads"), "attempt_receipt"
        if pixels is None and value.get("task") == "bounded_compatibility":
            positions, qc = path.parent/"positions.tsv", path.parent/"pixel_qc.json"
            if positions.exists() and qc.exists():
                positions = pd.read_csv(positions, sep="\t")
                qcs = _read(qc)
                if isinstance(qcs, list) and len(qcs) == len(positions) and {x["patch_id"] for x in qcs} == set(positions.patch_id):
                    pixels, pixel_source = len(positions), "recovered_actual_pixel_QC_and_positions_receipts; historical_attempt_unchanged"
                else:
                    unknowns.append({"type": "bounded_pixel_count_unresolved", "attempt": str(path)})
        start = value.get("started_UTC")
        end = value.get("finished_UTC")
        matched = []
        if start:
            for process in processes:
                if process["namespace_PID"] != value.get("pid"):
                    continue
                if _time(process["start_UTC"])-2 <= _time(start) <= _time(process["conservative_end_UTC"])+2:
                    matched.append(process["identity"])
        if not matched and value.get("pid") is not None:
            unknowns.append({"type": "attempt_not_linked_to_resource_interval", "attempt": str(path.relative_to(c.ROOT)),
                             "PID": value["pid"], "task": value.get("task")})
        receipt = {"receipt": str(path.relative_to(c.ROOT)), "task": value.get("task"), "attempt": value.get("attempt"),
                   "status": value.get("status"), "PID": value.get("pid"), "start_UTC": start, "end_UTC": end,
                   "wall_seconds": value.get("wall_seconds"), "cpu_seconds": value.get("cpu_seconds"),
                   "new_pixel_reads": pixels, "new_pixel_reads_evidence": pixel_source if pixels is not None else "not_applicable_or_not_recorded",
                   "encoded_positions": value.get("encoded_positions"), "replay_positions": value.get("replay_positions"),
                   "inference_calls": value.get("inference_calls"), "GPU_UUID": value.get("GPU_UUID"),
                   "positions": value.get("positions"), "matched_resource_identities": matched,
                   "error": value.get("error"), "scientific_configuration_unchanged": value.get("scientific_configuration_unchanged")}
        receipts.append(receipt)
    logged_failures = []
    for path in sorted((c.LOG / "failures").glob("*.json")):
        value = _read(path)
        logged_failures.append({"source": str(path.relative_to(c.ROOT)), "task": value.get("task"),
                                "UTC": value.get("UTC"), "error": value.get("error"),
                                "same_configuration_recovery_only": value.get("same_configuration_recovery_only")})
    failures = [value for value in receipts if value["status"] == "failed"]
    # CPU for attempts can be nested inside a monitor/controller; never add it
    # again to the process total. It is a separate cost attribution ledger.
    counts = {"attempt_receipts": len(receipts), "failed_attempt_count": len(failures),
              "failed_attempt_cpu_seconds_attributed_not_added_to_PID_total": math.fsum(float(value["cpu_seconds"]) for value in failures if value["cpu_seconds"] is not None),
              "failed_attempt_wall_seconds_sum_not_elapsed_wall": math.fsum(float(value["wall_seconds"]) for value in failures if value["wall_seconds"] is not None),
              "actual_new_pixel_reads_including_failures": sum(int(value["new_pixel_reads"]) for value in receipts if value["new_pixel_reads"] is not None),
              "failed_attempt_new_pixel_reads": sum(int(value["new_pixel_reads"]) for value in failures if value["new_pixel_reads"] is not None),
              "bounded_compatibility_actual_pixel_reads": sum(int(value["new_pixel_reads"] or 0) for value in receipts if value["task"] == "bounded_compatibility"),
              "encoded_production_positions": sum(int(value["encoded_positions"] or 0) for value in receipts),
              "encoder_replay_positions": sum(int(value["replay_positions"] or 0) for value in receipts),
              "failed_attempts_without_CPU_cost": [value["receipt"] for value in failures if value["cpu_seconds"] is None],
              "failed_attempts": failures, "preserved_runtime_failure_logs": logged_failures,
              "runtime_failure_log_count": len(logged_failures)}
    return receipts, counts


def _gpu_evidence(processes: list, audit_time: float, unknowns: list, violations: list) -> dict:
    snapshots, idle_checks = [], []
    for path in sorted(c.LOG.glob("gpu*.json")):
        value = _read(path)
        if not isinstance(value, dict) or "gpus_raw" not in value or "processes_raw" not in value:
            continue
        value = {**value, "source": str(path.relative_to(c.ROOT))}
        snapshots.append(value)
        selected = value.get("UUIDs", [value["selected_UUID"]] if value.get("selected_UUID") else [])
        cards, busy = _gpus(value["gpus_raw"]), {app["UUID"] for app in _apps(value["processes_raw"])}
        for uuid in selected:
            passed = uuid in cards and cards[uuid]["utilization_percent"] == 0 and uuid not in busy
            idle_checks.append({"UTC": value["UTC"], "UUID": uuid, "idle_no_compute_process": passed, "source": value["source"]})
            if not passed:
                violations.append({"type": "selected_GPU_not_idle", "value": idle_checks[-1]})
    production_path = c.LOG/"gpu_production_monitor.jsonl"
    production = _jsonlines(production_path, unknowns) if production_path.exists() else []
    allocation_path = c.LOG/"gpu_production_allocation.json"
    allocation = _read(allocation_path) if allocation_path.exists() else {}
    selected_production = allocation.get("UUIDs", [])
    own_pids, observed_commands, own_peak_mem, own_peak_devices = set(), [], {}, 0
    allocation_mem, allocation_util = {}, {}
    perlaunch = []
    seen_workers = set()
    previous = None
    for snapshot in production:
        own = snapshot.get("owned", [])
        own_pids.update(int(item["PID"]) for item in own)
        own_peak_devices = max(own_peak_devices, len({item["UUID"] for item in own}))
        if len({item["UUID"] for item in own}) > 2:
            violations.append({"type": "more_than2_simultaneous_owned_GPU", "UTC": snapshot["UTC"], "owned": own})
        cards = _gpus(snapshot.get("gpus_raw", ""))
        for uuid in selected_production:
            if uuid in cards:
                allocation_mem[uuid] = max(allocation_mem.get(uuid, 0), cards[uuid]["memory_used_MiB"])
                allocation_util[uuid] = max(allocation_util.get(uuid, 0), cards[uuid]["utilization_percent"])
        apps = _apps(snapshot.get("processes_raw", ""))
        for item in own:
            identity = (int(item["PID"]), item["UUID"])
            for app in apps:
                if app["PID"] == identity[0] and app["UUID"] == identity[1]:
                    observed_commands.append({"UTC": snapshot["UTC"], **app, "task": item.get("task")})
                    if app["Command"] != "python":
                        violations.append({"type": "raw_GPU_Command_not_python", "value": observed_commands[-1]})
                    if app["memory_MiB"] is not None:
                        own_peak_mem[identity[1]] = max(own_peak_mem.get(identity[1], 0), app["memory_MiB"])
            if identity not in seen_workers:
                seen_workers.add(identity)
                if previous is None:
                    unknowns.append({"type": "GPU_worker_prelaunch_observation_missing", "PID": identity[0], "UUID": identity[1]})
                else:
                    prior_cards = _gpus(previous.get("gpus_raw", ""))
                    prior_apps = _apps(previous.get("processes_raw", ""))
                    available = identity[1] in prior_cards and prior_cards[identity[1]]["utilization_percent"] == 0 and not any(app["UUID"] == identity[1] for app in prior_apps)
                    perlaunch.append({"PID": identity[0], "UUID": identity[1], "first_owned_UTC": snapshot["UTC"],
                                      "prelaunch_UTC": previous["UTC"], "then_idle": available,
                                      "seconds_before_first_owned_observation": _time(snapshot["UTC"])-_time(previous["UTC"])})
                    if not available:
                        unknowns.append({"type": "GPU_worker_latest_observation_not_idle", "value": perlaunch[-1],
                                         "explanation": "need inspect scheduling transition; this observation alone is not proof of launch while busy"})
        previous = snapshot
    # Include bounded GPU compatibility and the engineering probe, even failed
    # H2D operations, in the concurrent-device timeline.
    gpu_intervals, engineering_pids = [], set()
    launch_by_pid = {}
    for snapshot in snapshots:
        name = Path(snapshot["source"]).name
        if snapshot.get("selected_UUID"):
            if name.startswith("gpu_prelaunch_"):
                try:
                    launch_by_pid[int(name.split("_")[-1].split(".")[0])] = snapshot["selected_UUID"]
                except ValueError:
                    pass
            elif name == "gpu_frontend_prelaunch.json":
                for process in processes:
                    if process["task"] == "frontend_bounded" and 0 <= _time(process["start_UTC"])-_time(snapshot["UTC"]) < 10:
                        launch_by_pid[process["namespace_PID"]] = snapshot["selected_UUID"]
    probe_file = c.LOG/"GPU_engineering_probe.json"
    if probe_file.exists():
        probe = _read(probe_file)
        launch_by_pid[int(probe["identity"]["pid"])] = probe["GPU_UUID"]
    for snapshot in production:
        for item in snapshot.get("owned", []):
            launch_by_pid[int(item["PID"])] = item["UUID"]
    for process in processes:
        pid = process["namespace_PID"]
        if pid not in launch_by_pid:
            continue
        engineering_pids.add(pid)
        gpu_intervals.append({"identity": process["identity"], "start": _time(process["start_UTC"]),
                              "end": _time(process["conservative_end_UTC"]), "UUID": launch_by_pid[pid]})
    own_pids |= engineering_pids
    allocated_memory_peaks, GPU_summary_identities = {}, []
    frontend_summaries = list((c.RESULT/"frontend").rglob("encoder_summary.json")) + list((c.RESULT/"frontend").rglob("bounded_frontend_summary.json"))
    for path in sorted(frontend_summaries):
        value = _read(path)
        uuid = value.get("GPU_UUID")
        identity = value.get("process_identity", {})
        if uuid and value.get("peak_allocated_GPU_bytes") is not None:
            allocated_memory_peaks[uuid] = max(allocated_memory_peaks.get(uuid, 0), int(value["peak_allocated_GPU_bytes"]))
        if identity:
            valid = identity.get("comm") == "python" and identity.get("raw_process_name") == "python" and identity.get("argv0") == "python"
            GPU_summary_identities.append({"source": str(path.relative_to(c.ROOT)), "PID": identity.get("pid"),
                                           "UUID": uuid, "all_raw_fields_python": valid})
            if not valid:
                violations.append({"type": "GPU_frontend_summary_identity_not_python", "value": GPU_summary_identities[-1]})
    events = []
    for interval in gpu_intervals:
        events.extend([(interval["start"], 1, interval["identity"], interval["UUID"]),
                       (interval["end"], -1, interval["identity"], interval["UUID"])])
    active, peak_uuid, peak_process = {}, 0, 0
    for _, delta, identity, uuid in sorted(events, key=lambda x: (x[0], -x[1])):
        if delta > 0:
            active[identity] = uuid
        else:
            active.pop(identity, None)
        peak_uuid = max(peak_uuid, len(set(active.values())))
        peak_process = max(peak_process, len(active))
    if peak_uuid > 2:
        violations.append({"type": "GPU_intervals_exceed2_devices_including_engineering", "peak": peak_uuid})
    progress_path = c.LOG/"gpu_production_progress.json"
    progress = _read(progress_path) if progress_path.exists() else {}
    production_complete = progress.get("complete") == 18 and progress.get("pending") == 0 and not progress.get("active")
    final_candidates = [value for value in snapshots if "final" in Path(value["source"]).name or "release" in Path(value["source"]).name]
    final = max(final_candidates, key=lambda value: _time(value["UTC"])) if final_candidates else None
    released, live_own = None, []
    if final:
        live_own = [app for app in _apps(final["processes_raw"]) if app["PID"] in own_pids]
        if production_complete and (not production or _time(final["UTC"]) >= _time(production[-1]["UTC"])):
            released = not live_own
    if released is None:
        unknowns.append({"type": "final_owned_GPU_release_unverified", "production_complete": production_complete,
                         "final_host_snapshot_present": final is not None})
    if not observed_commands:
        unknowns.append({"type": "production_GPU_Command_observations_missing"})
    return {"production_allocation_UUIDs": selected_production,
            "all_used_UUIDs_including_failed_engineering": sorted(set(launch_by_pid.values())),
            "failed_GPU_excluded_from_production": allocation.get("excluded_after_failed_H2D", []),
            "real_time_idle_allocation_checks": idle_checks, "per_production_worker_prelaunch_checks": perlaunch,
            "production_monitor_samples": len(production), "production_peak_owned_devices_observed": own_peak_devices,
            "peak_concurrent_UUIDs_including_engineering_intervals": peak_uuid,
            "peak_concurrent_GPU_processes_including_engineering": peak_process,
            "owned_GPU_raw_Command_samples": len(observed_commands),
            "all_observed_owned_GPU_Commands_python": bool(observed_commands) and all(x["Command"] == "python" for x in observed_commands),
            "peak_owned_process_memory_MiB_by_UUID": own_peak_mem,
            "peak_torch_allocated_GPU_bytes_by_UUID": allocated_memory_peaks,
            "GPU_summary_identity_checks": GPU_summary_identities,
            "peak_allocated_card_total_memory_MiB_by_UUID": allocation_mem,
            "peak_allocated_card_utilization_percent_by_UUID": allocation_util,
            "production_complete": production_complete, "latest_progress": progress,
            "final_host_release_snapshot": final["source"] if final else None,
            "final_owned_GPU_processes_released": released, "live_owned_processes_in_final_snapshot": live_own,
            "owned_PIDs": sorted(own_pids),
            "GPU_total_memory_for_bounded_failed_attempts": "not sampled by GPU production monitor; CPU/RSS/time costs retained",
            "non_owned_processes_excluded_from_usage": True}


def audit_resources() -> dict[str, Any]:
    audit_UTC = c.now()
    audit_time = _time(audit_UTC)
    unknowns, violations = [], []
    processes, intervals = _process_evidence(audit_time, unknowns, violations)
    concurrency = _concurrency(intervals)
    if concurrency["peak"] > 32:
        violations.append({"type": "total_CPU_process_concurrency_above32_including_controllers", "value": concurrency})
    attempts, attempt_counts = _attempt_evidence(processes, unknowns)
    gpu = _gpu_evidence(processes, audit_time, unknowns, violations)
    finite_peak = [x["CPU_percent_peak_reconstructed_valid_intervals"] for x in processes if x["CPU_percent_peak_reconstructed_valid_intervals"] is not None]
    short_corrected = sum(len(x["historical_short_interval_rates_invalidated"]) for x in processes)
    measured_cpu = math.fsum(x["cpu_seconds_measured_interval_delta"] for x in processes)
    counter_sum = math.fsum(x["cpu_seconds_process_counter_at_last_observation"] for x in processes)
    resource_json = c.RESULT/"verification/resource_audit.json"
    running = [p for p in processes if not p["finished_summary_available"]]
    non_audit_running = [p for p in running if not ("resource" in str(p["task"]).lower() and "audit" in str(p["task"]).lower())]
    result = {"audit_UTC": audit_UTC, "status": "interim" if non_audit_running or not gpu["production_complete"] else "complete_except_current_auditor_endpoint",
              "identity_rule": "resource file + CPU-reset-separated UTC interval; never merge equal PID numbers across namespaces",
              "resource_identities": len(processes), "controllers_included": sum(x["controller_included"] for x in processes),
              "CPU_concurrency_including_controllers_conservative": concurrency,
              "peak_PID_CPU_percent_valid_intervals": max(finite_peak) if finite_peak else None,
              "peak_PID_RSS_bytes": max((x["peak_rss_bytes"] for x in processes), default=None),
              "max_PID_affinity_count": max((x["max_affinity_count"] for x in processes), default=None),
              "all_observed_CPU_comm_and_cmdline_python": all(x["comm_and_cmdline_all_python"] for x in processes),
              "all_available_final_library_pools_threads1": all(x["library_threads_one_final_observation"] is not False for x in processes),
              "library_thread_status_unknown_identities": [x["identity"] for x in processes if x["library_threads_one_final_observation"] is None],
              "CPU_seconds_measured_monitor_intervals": measured_cpu,
              "CPU_hours_measured_monitor_intervals": measured_cpu/3600,
              "CPU_seconds_sum_process_counters_including_pre_monitor_upper_account": counter_sum,
              "CPU_counter_upper_account_caveat": "may include pre-monitor startup and repeated process counter attribution; monitor interval deltas are the nonduplicated measured cost",
              "attempt_CPU_seconds_not_added_again": True,
              "short_endpoint_rate_policy": "dt<0.25s and first sample are null; never zero or finite rate in audited peaks",
              "historical_short_rates_reclassified_null_without_editing_sources": short_corrected,
              "GPU": gpu, "attempt_costs_including_failures": attempt_counts,
              "actual_violations": violations, "no_observed_actual_resource_violation": not violations,
              "unknowns": unknowns,
              "ongoing_or_unclosed_resource_intervals": [x["identity"] for x in processes if not x["finished_summary_available"]],
              "self_audit_note": "an audit invoked inside runtime.execute sees its own still-open monitor; final auditor must read this audit's resulting summary on its next call",
              "no_old_attempts_or_resource_logs_modified": True}
    c.write_json(resource_json, result)
    c.write_tsv(c.RESULT/"verification/resource_process_intervals.tsv", pd.DataFrame(processes))
    c.write_tsv(c.RESULT/"verification/resource_attempt_costs.tsv", pd.DataFrame(attempts))
    stamp = audit_UTC.replace(":", "").replace("+", "_").replace(".", "_")
    c.write_json(c.RESULT/"verification/resource_audit_history"/f"{stamp}.json", result)
    return result
