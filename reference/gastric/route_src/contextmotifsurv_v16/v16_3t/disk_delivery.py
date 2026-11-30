"""User-revised delivery: numerical gates required, actual image review optional.

This module never runs inference, summary construction, verification or cleanup.
Progress publication never writes stop_receipt. Final completion requires the
fixed-356 independent closure, not the existence of output files alone.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
import time

from .budget import NS, BoundedFile, now
from .disk_available_budget import POLICY as CAPACITY_POLICY
from .storage_context import TaskContext, read_policy
from .replay import BR, file_hash
from .setup import json_artifact

REPORT_NAMES = ("V16_3T_2TB_DEVELOPMENT_CELL_GRAPH_REPORT.md", "V16_3T_2TB_HANDOFF.md")
FAILURE_STATES = {"storage_budget_block", "output_directory_permission", "token_replay_mismatch",
                  "RGB_replay_mismatch", "gpu_resource_unavailable", "runtime_unavailable",
                  "engineering_failure", "input_integrity_failure"}


class SummarySnapshotUnavailable(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def binding(path):
    path = Path(path)
    return {"path": str(path), "sha256": file_hash(path)}


def _read_bound(path):
    payload = Path(path).read_bytes()
    return json.loads(payload), {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}


def audited_snapshot(ctx):
    """Read a self-consistent immutable summary generation; no scientific work."""
    base = ctx.results_dir
    progress_path, audit_path = base / "progress_summary.json", base / "summary_verification.json"
    try:
        progress, progress_binding = _read_bound(progress_path)
        audit, audit_binding = _read_bound(audit_path)
        if audit.get("passed") is not True or audit.get("status") != "complete":
            raise SummarySnapshotUnavailable("independent summary not passed")
        if (progress.get('completion_policy') != 'v16_3t_optional_technical_visual_review.1'
                or audit.get('completion_policy') != 'v16_3t_optional_technical_visual_review.1'
                or progress.get('actual_image_review_required_for_final_completion') is not False
                or audit.get('final_completion_requires_356_actual_image_reviews') is not False):
            raise SummarySnapshotUnavailable('summary has not adopted the explicit optional-review policy')
        if audit["progress_summary_sha256"] != progress_binding["sha256"]:
            raise SummarySnapshotUnavailable("summary generation changed before independent audit")
        for name, expected in audit["summary_input_sha256"].items():
            if file_hash(base / name) != expected:
                raise SummarySnapshotUnavailable("summary table and independent audit generations differ")
        if (audit["fixed_patients"] != 356 or audit["fixed_baseline_WSIs"] != 356 or
                audit["source_G_patches"] != 4_769_793 or audit["Q_rows"] != 21_360):
            raise ValueError("audited summary scope differs from fixed task")
        if audit["measured_complete_WSIs"] != progress["measured_complete_WSIs"]:
            raise SummarySnapshotUnavailable("summary count generation differs")
        compact_path = base / "verification" / BR / "compact_complete.json"
        replay_path = base / "verification" / BR / "replay_evidence.json"
        compact, compact_binding = _read_bound(compact_path)
        replay, replay_binding = _read_bound(replay_path)
        if not compact.get("passed") or not replay.get("passed"):
            raise ValueError("BR prerequisite no longer passes")
        gpu = replay["GPU_reports"]
        if len(gpu) != 4 or len({g["GPU_UUID"] for g in gpu}) != 4 or any(g["tiles"] != 7 for g in gpu):
            raise ValueError("BR full four GPU seven-tile evidence incomplete")
        if any(not g["all_bit_comparisons_zero_difference"] or file_hash(g["path"]) != g["sha256"] for g in gpu):
            raise ValueError("BR exact replay receipt changed")
        registered = read(ctx.data_root / "manifests" / NS / "registration.json")
        if registered["native20x_count_from_existing_headers"] != 38:
            raise ValueError("frozen native20x cohort count changed")
        return {"progress": progress, "independent": audit, "BR_compact": compact, "BR_replay": replay,
                "registration": registered,
                "bindings": {"progress": progress_binding, "summary_verification": audit_binding,
                             "BR_compact": compact_binding, "BR_replay": replay_binding}}
    except FileNotFoundError as error:
        raise SummarySnapshotUnavailable("audited summary files not yet available") from error


def _engineering(ctx):
    base = ctx.results_dir / "verification" / BR
    paths = {"BR_storage_and_resource_measurements": base / "engineering_measurements.json",
             "BR_visual_review": ctx.result_dir / "atlas/author_visual_review.json",
             "BR_atlas_numeric_review": base / "atlas_numeric_review.json",
             "query_independent_incidence": base / "public_query_independent_incidence.json",
             "query_regression": base / "public_query_regression.json",
             "feature_restore_independent_review": base / "generic_replay_restore_review.json"}
    paths["BR_visual_review"] = ctx.results_dir / "wsis" / BR / "atlas/author_visual_review.json"
    engineering = ctx.provenance_dir / "engineering"
    paths.update({"postprocess_monitor_label_repair": engineering / "postprocess_monitor_label_repair.json",
                  "budget_seal_policy_adoption": engineering / "seal_policy_adoption.json",
                  "budget_seal_independent_review": engineering / "independent_seal_policy_review.json"})
    continuation = engineering / "continuation_20260917"
    performance = engineering / "performance_20260917"
    # Dated engineering evidence remains descriptive: its presence never grants
    # scientific completion or proves that a proposed runner is active now.
    paths.update({"failed_result_inventory_cutover": continuation / "failed_inventory_cutover.json",
                  "failed_result_inventory_independent_review": continuation / "failed_inventory_independent_review.json",
                  "strict_graph_failure_independent_review": continuation / "failure_isolation_independent_review.json",
                  "early_strict_gate_source_revision": continuation / "early_gate_source_revision.json",
                  "single_pass_budget_cutover": performance / "single_pass_cutover.json",
                  "parallel_runner_source_revision": performance / "parallel_source_revision.json",
                  "parallel_runner_activation_stop": performance / "parallel_activation_stop.json",
                  "fixture_isolation_failure_recovery": performance / "fixture_isolation_failure_recovery.json",
                  "tile_batch_final_revision": performance / "tile_batch_final_revision.json",
                  "cpu_graph_parallel_source_revision": engineering / "cpu_graph_parallel_20260917/source_revision.json",
                  "performance_runtime_snapshot": performance / "latest_running_snapshot.json"})
    probes = sorted((engineering / "budget_seal_fixture_v1").glob("active_cost_*.json"))
    if probes:
        paths["budget_active_cost_probe"] = probes[-1]
    result = {}
    for name, path in paths.items():
        if path.exists():
            record, reference = _read_bound(path)
            result[name] = {**reference, "record": record}
    return result


def storage_contract(ctx, *, required=False):
    """Bind delivered small schema files, without rechecking historical code hashes."""
    base = ctx.data_root / "manifests" / NS
    try:
        publication, publication_binding = _read_bound(base / "schema.complete.json")
        if (publication.get("schema") != "v16_3t_schema_publication.1"
                or publication.get("namespace") != NS or publication.get("status") != "complete"
                or set(publication.get("files", {})) != {"schema.json", "schema.md", "retention.json"}):
            raise ValueError("machine schema publication identity or file set differs")
        files, documents = {}, {}
        for name, reference in publication["files"].items():
            path = base / name
            payload = path.read_bytes()
            observed = {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
            if path.is_symlink() or observed != reference:
                raise ValueError("published schema/retention file changed: " + name)
            files[name] = observed
            if name.endswith(".json"):
                documents[name] = json.loads(payload)
        schema, retention = documents["schema.json"], documents["retention.json"]
        if (schema.get("schema") != "v16_3t_machine_storage_schema_manifest.1"
                or retention.get("schema") != "v16_3t_2tb_retention_manifest.1"
                or schema.get("namespace") != NS or retention.get("namespace") != NS
                or schema.get("retention_manifest") != {key: files["retention.json"][key] for key in ("path", "sha256")}):
            raise ValueError("schema/retention namespace or cross-binding differs")
        audit, audit_binding = _read_bound(base / "schema.independent_verification.json")
        if (audit.get("passed") is not True or audit.get("namespace") != NS
                or audit.get("schema_publication") != publication_binding or audit.get("files") != files):
            raise ValueError("independent schema review does not bind the delivered files")
        return {"status": "complete", "passed": True, "publication": publication_binding,
                "files": files, "independent_review": audit_binding,
                "source_entrypoints_are_historical_publication_snapshot": True,
                "current_source_equals_snapshot_required": False}
    except (OSError, ValueError, KeyError, TypeError) as error:
        if required:
            raise ValueError("valid independently reviewed machine schema/retention required: " + str(error)) from error
        return {"status": "missing_or_invalid", "passed": False, "reason": str(error),
                "publication_path": str(base / "schema.complete.json")}


def _failures(ctx):
    """Small explicit failure records only; do not scan/re-hash raw science trees."""
    result = []
    paths = set((ctx.results_dir / "wsis").glob("*/failure_*.json"))
    task_path = ctx.data_root / 'manifests' / NS / 'tasks_356.tsv'
    if task_path.exists():
        with task_path.open() as stream:
            for task in csv.DictReader(stream, delimiter='\t'):
                directory = TaskContext(task, ctx.data_root, ctx.source_root).result_dir
                paths.update(directory.glob('failure_*.json'))
    paths.update((ctx.data_root / "manifests" / NS / "wsis").glob("*/failures/failure_*.json"))
    for path in sorted(paths):
        row = read(path)
        result.append({**binding(path), "wsi_id": row.get("wsi_id"), "status": row.get("status"),
                       "UTC": row.get("UTC"), "error": row.get("error")})
    br_failure = ctx.results_dir / "verification" / BR / "compact_failure.json"
    if br_failure.exists():
        row = read(br_failure)
        result.append({**binding(br_failure), "wsi_id": BR, "status": "historical_BR_regression_attempt_failure",
                       "error": row.get("error"), "later_complete_regression_retained": True})
    return result


def storage_layout(ctx):
    """Descriptive routing/space evidence; global control remains on primary."""
    policy_path = ctx.data_root / 'manifests' / NS / 'storage_policy_v2.json'
    roots, policy = {'primary': str(ctx.data_root)}, None
    if policy_path.exists():
        record, reference = _read_bound(policy_path)
        if record != read_policy(ctx.data_root):
            raise ValueError('storage policy changed while reading delivery layout')
        policy = {**reference, 'record': record}
        roots['overflow'] = record['overflow_root']
    filesystems = {}
    for root_id, name in roots.items():
        path = Path(name)
        if path.exists():
            stat, usage = path.stat(), os.statvfs(path)
            filesystems[root_id] = {'root': str(path), 'device': stat.st_dev,
                'available_bytes': usage.f_bavail * usage.f_frsize,
                'available_bytes_are_not_user_quota': True}
        else:
            filesystems[root_id] = {'root': str(path), 'exists': False}
    return {'primary_control_root': str(ctx.data_root), 'bulk_roots': roots,
            'policy': policy, 'filesystem_observations': filesystems,
            'observed_UTC': now(), 'placement_frozen_per_WSI': True,
            'old_assets_moved_by_report': False,
            'hard_limit_is_shared_across_all_roots': True}


def _complete_gate(snapshot):
    p, a = snapshot["progress"], snapshot["independent"]
    checks = {"summary_all_complete": p.get("all_complete") is True,
              "independent_fully_delivered_356": a.get("fully_delivered_WSIs") == 356,
              "measured_356": p.get("measured_complete_WSIs") == a.get("measured_complete_WSIs") == 356,
              "atlas_356": p.get("atlas_complete_WSIs") == 356,
              "independent_delivery_356": p.get("independent_delivery_complete_WSIs") == 356,
              "optional_review_policy_explicit":
                    p.get('completion_policy') == a.get('completion_policy') == 'v16_3t_optional_technical_visual_review.1'
                    and p.get('actual_image_review_required_for_final_completion') is False
                    and a.get('final_completion_requires_356_actual_image_reviews') is False,
              "computation_delivery_356": p.get('computation_delivery_complete_WSIs') ==
                    a.get('computation_delivery_complete_WSIs') == 356,
              "Q_21360_all_known": a.get("Q_rows") == a.get("known_Q_rows") == 21_360 and a.get("null_Q_rows") == 0,
              "all_closures_complete": len(a.get("independent_completion_closures", {})) == 356 and
                    all(c.get("fully_delivered") is True for c in a.get("independent_completion_closures", {}).values()),
              "fixed_denominators": a.get("all_coverage_denominators") == 356,
              "O_F_all_null": a.get("O_F_all_null") is True,
              "BR_old_Q_unchanged": a.get("BR_state_Q_all_values_equal_old_S") is True}
    return checks


def _decision(ctx, snapshot, ledger, status, reason):
    if ledger['usage'].get('measurement') != CAPACITY_POLICY:
        raise ValueError('delivery requires explicit actual-capacity snapshot')
    p, a = snapshot["progress"], snapshot["independent"]
    controller_path = ctx.results_dir / "controller_checkpoint.json"
    controller = read(controller_path) if controller_path.exists() else None
    contract = storage_contract(ctx)
    engineering = _engineering(ctx)
    seal_adoption = engineering.get("budget_seal_policy_adoption", {}).get("record", {})
    seal_policy = ledger.get("seal_policy", {})
    return {"schema": "v16_3t_delivery_decisions.1", "UTC": now(), "namespace": NS,
            "status": status, "reason": reason, "snapshot_UTC": p["UTC"],
            "scope": {"fixed_patients": 356, "fixed_baseline_WSIs": 356, "BR_reused": True,
                      "new_WSIs_authorized": 355, "source_G_patches": 4_769_793, "native20x_WSIs": 38},
            "measured_complete_WSIs": a["measured_complete_WSIs"],
            "fully_delivered_WSIs": a["fully_delivered_WSIs"],
            "atlas_complete_WSIs": p["atlas_complete_WSIs"],
            "visual_review_complete_WSIs": a.get("visual_review_complete_WSIs", 0),
            "completion_policy": 'v16_3t_optional_technical_visual_review.1',
            "actual_image_review_required_for_final_completion": False,
            "source_status_counts": a["source_status_counts"],
            "Q_rows": 21_360, "known_Q_rows": a["known_Q_rows"], "null_Q_rows": a["null_Q_rows"],
            "all_complete": status == "complete", "scientific_summary_all_complete": p["all_complete"],
            "completion_gate_checks": {**_complete_gate(snapshot), "machine_schema_retention_validated": contract["passed"]},
            "bindings": snapshot["bindings"], "machine_storage_contract": contract,
            "BR_regression": snapshot["BR_compact"], "BR_real_replay": snapshot["BR_replay"],
            "engineering_evidence": engineering, "historical_failures_retained": _failures(ctx),
            "budget": {"hard_limit_bytes": None, "permanent_target_bytes": None,
                       "scratch_envelope_bytes": None, "headroom_bytes": None,
                       "effective_capacity_policy": CAPACITY_POLICY,
                       "project_quota_enforced": False, "project_usage_measured": False,
                       "legacy_storage_route_policy_is_identity_only": True,
                       "data_root": str(ctx.data_root), "usage": ledger["usage"],
                       "storage_layout": storage_layout(ctx),
                       "usage_UTC": ledger.get("UTC"), "peak_total_bytes": ledger.get("peak_total_bytes"),
                       "ledger_path": str(ctx.budget.ledger_path),
                       "sealed_completed_WSI_policy": {"adopted": seal_adoption.get("status") == "complete" and bool(seal_policy),
                           "schema": seal_policy.get("schema"), "boundary_full_audit_required": seal_policy.get("boundary_full_audit_required"),
                           "directory_blocks_accounted": seal_policy.get("directory_blocks_accounted"),
                           "sealed_WSI_count_at_snapshot": len(ledger.get("sealed_wsi_inventory", {})),
                           "active_unsealed_trees_still_scanned": False},
                       "actual_available_is_only_capacity_constraint": True},
            "live_controller_separate_from_summary_snapshot": controller,
            "retention": {"raw_masks_geometry": "permanent_lossless", "nodes_graph_all_instances": "permanent_compact",
                          "raw_token_retention": "replay_source_digest_bounded_witnesses",
                          "raw_token_full_cohort_permanent": False, "RGB": "original_WSI_full_tile_recipe_digest",
                          "qualified_token_archive_policy": "v16_3t_qualified_token_bounded_precision_archive.1",
                          "qualified_token_dimensions": 1280,
                          "qualified_token_precision": "float16; per-cell relative L2 <=0.0005; whole-block float32 fallback",
                          "bounded_witnesses": True, "old_BR_token_RGB_cache_retained": True,
                          "lossy_feature_quantization": False, "cross_hardware_bitwise_guarantee": False},
            "limits": {"isolated_sorting_and_atomic_commit_peak_separately_measured": False,
                       "early_BR_continuous_read_write_peak_measured": False,
                       "original_production_per_call_budget_timing_complete": False,
                       "budget_cost_probe_is_continuous_original_run_telemetry": False,
                       "pathology_semantics_verified": False, "Q_is_independent_sample_size": False,
                       "80_70_percent_filters_used_for_construction": False},
            "boundaries": {"K_paused": True, "confirmation_all_WSIs_sealed": True,
                           "old_reference6_not_added": True, "same_patient_extra_WSIs_not_added": True,
                           "formal_adoption": False, "selected_G": None,
                           "O": None, "F": None, "O_F_reason": "cell_dictionary_not_frozen",
                           "dictionary_PCA_Null_OS_Freeze_A_B_run": False},
            "entrypoints": {"resume": "version-bound scripts/v16_3t_disk_space_supervise.py; verify host identity and one-shot launch specification first",
                            "query": "scripts/v16_3t_query.py", "feature_replay": "scripts/v16_3t_replay_wsi.py",
                            "usage": "reports/V16_3T_2TB_QUERY_AND_REPLAY_USAGE.md"},
            "process_stop_audit_owned_by_controller": True}


def _reports(ctx, d):
    total, measured = d["fully_delivered_WSIs"], d["measured_complete_WSIs"]
    terminal = d["status"] == "complete"
    title = "全356开发基线交付完成" if terminal else "全356任务进度；尚未全量完成"
    state = "进行中" if d["status"] == "in_progress" else d["status"]
    budget = d["budget"]["usage"]
    evidence = d["engineering_evidence"]
    measurement = evidence.get("BR_storage_and_resource_measurements", {}).get("record", {})
    visual = evidence.get("BR_visual_review", {}).get("record", {})
    visual_status = visual.get("technical_visual_review_passed")
    contract = d["machine_storage_contract"]
    schema_root = ctx.data_root / "manifests" / NS
    seal = d["budget"]["sealed_completed_WSI_policy"]
    layout = d['budget'].get('storage_layout', {'primary_control_root': str(ctx.data_root),
        'bulk_roots': {'primary': str(ctx.data_root)}, 'filesystem_observations': {}})
    bulk_roots = '、'.join('`' + str(path) + '`' for path in layout['bulk_roots'].values())
    filesystem_text = '；'.join(root_id + '=' + str(item.get('available_bytes', '根目录尚未创建')) + ' B'
        for root_id, item in layout['filesystem_observations'].items()) or '以共享预算账的逐盘快照为准'
    label_repair = evidence.get("postprocess_monitor_label_repair", {}).get("record", {})
    repair_text = ("后处理监控预算标签修复已通过四个真实Monitor预留入口，原故障回执保留，冻结推理未改。"
                   if label_repair.get("passed") is True else "后处理监控标签修复状态以原工程回执为准。")
    failures = d["historical_failures_retained"]
    failure_text = "已保留" + str(len(failures)) + "份显式历史失败记录" if failures else "当前没有显式失败记录"
    failure_lines = "\n".join("- `" + str(f["wsi_id"]) + "` " + str(f["status"]) + "：[回执](" + f["path"] + ")" for f in failures)
    resume_text = ("本工作单已完成，按工作单停止；不自动推进细胞字典、PCA、Null、OS或Freeze A/B。"
                   if terminal else "继续同一工作单须使用已核验的版本绑定实际磁盘容量入口及一次性launch配置；先核对宿主进程身份，禁止并行启动旧配额allocator。")
    br = d["BR_regression"]
    report = f"""# V16-3T：{title}

报告生成：{d['UTC']}；独立汇总快照：{d['snapshot_UTC']}。当前状态：**{state}**。已完成细胞/图/Q测量 **{measured}/356**，图册实际图像审读 **{d['visual_review_complete_WSIs']}/356**；独立汇总登记的完整交付 **{total}/356**。本快照不是当前在途tile计数。用户已取消逐片强制审图；完整交付仍须全部科学计算、独立数字核验、图册核验、清理和封存通过。未审图保持未审图，不自动填审阅通过；病理语义未验证。

固定范围为356名开发患者各1张既定baseline、4,769,793个原patch，BR只读复用，其余355按既定开发顺序执行。先开发序2，再序17 `TCGA-HU-8249-01Z-00-DX1`，随后原顺序；38张原生约20x单列，插值不称原生40x。当前来源状态：`{json.dumps(d['source_status_counts'], ensure_ascii=False)}`。

21,360行患者×20S×3拓扑Q已经按固定分母建账：实测非null {d['known_Q_rows']}行，未测null {d['null_Q_rows']}行。未处理/部分/失败不能填0；完整实测0才是真实零。组织缺席与组织存在但无该拓扑分列。60行逐S覆盖与570行S对×拓扑联合覆盖均用356分母；Q不是独立样本量，80%/70%不筛构建。

## BR完整回归和真实重放

BR原1075个tile、385,056个raw核及全部精确mask已完整回归，合格细胞{br['nodes']:,}，有效边{br['edges']:,}，全部无色实例{br['instances']:,}。归属Q（dyad/open_path/triangle）={br['assigned_Q']}；D外{br['invalid_support']:,}，unknown {br['input_unknown']}。ID、原float64几何、mask孔洞、去重、图资格、实例成员/角色、锚点/patch/S与Q均已独立核验。

原首对与固定ordinal `[0,214,429,644,859,1074]`去重为7个tile，每卡1737 raw，四张健康生产GPU均完成完整原WSI tile RGB及原model forward重放。RGB、float32 token和token_map全部0字节差异；按原token_grid_bbox取ROI，无新后处理。S cu124 runtime、batch1/eval/autocast保持，故障GPU继续隔离。原同token_map均值误差界没有用于两次forward放行。未来跨硬件/库不承诺无条件逐位复现。

BR紧凑成果实际逻辑字节{measurement.get('compact_total_logical_bytes','未记录')}；独立核验进程峰RSS {measurement.get('verification_process_max_RSS_bytes','未记录')} B。实际查询和原格式比较见[工程测量]({ctx.results_dir / 'verification' / BR / 'engineering_measurements.json'})。排序/原子提交的独立峰值未单独测量；早期BR读写连续峰值及部分编辑/工具资源覆盖存在记录缺口，不能把进程RSS当作独立排序峰值。

## 数据保留与实际磁盘容量

用户已取消项目2TB总上限、1.5TB永久目标和200GB暂存配额。控制目录、manifest、日志及全局汇总保持`{layout['primary_control_root']}`；已登记大资产根为{bulk_roots}，逐WSI结果和暂存按原storage_route定位。空间准入只看实际目标文件系统可用量，扣除同设备活跃写入预留，保留主盘50GB磁盘余量。旧路由文件中的容量字段仅作历史身份绑定，不再执行项目配额。

项目累计占用不再逐次扫描，当前值明确为未统计。逐根文件系统可用量独立观测：{filesystem_text}。活跃writer预留见[共享空间预留账]({ctx.budget.ledger_path})；布局与逐盘观测写入decisions的budget.storage_layout。数值为记录时刻，不是未来容量保证。

永久保存精确raw核/二值mask、代表索引、完整全片图、全部最小实例成员/拓扑/中心角色、Q及原来源。当前合格细胞特征继续保存1280维，按既定float16/相对L2误差0.05%门及整块float32回退归档；不拟合PCA。原raw暂存仍按核验及登记路径清理，RGB按原WSI重建，旧P/S/BR缓存保持。旧完成片是否具备新增特征须查逐片归档回执，不声称全队列已经离线就绪。

机器存储合同状态：{contract['status']}。[schema说明]({schema_root / 'schema.md'})、[精确字段/dtype清单]({schema_root / 'schema.json'})和[保留/清理/重放合同]({schema_root / 'retention.json'})由[schema.complete.json]({schema_root / 'schema.complete.json'})统一SHA绑定，并有[独立schema核验]({schema_root / 'schema.independent_verification.json'})。最终交付要求清单存在且SHA、schema与namespace有效；源代码SHA表示发布时快照，不要求后续工程文件始终等于旧快照。

已完成WSI完整性封存策略 adopted={seal['adopted']}，本快照封存{seal['sealed_WSI_count_at_snapshot']}张；采用事实见[工程回执]({ctx.provenance_dir / 'engineering/seal_policy_adoption.json'})。当前在途目录不再为项目累计用量而扫描；每WSI边界保留已封存结果/控制元数据的完整性核验。保留的历史库存用于检测成果变动，不用来执行项目配额；局部扫描减少不是整片提速实测。

## 查询、图像及工程记录

可调用cell/raw核、实例ID/成员及全部关联实例查询和token重放入口见[操作说明]({ctx.source_root / 'reports/V16_3T_2TB_QUERY_AND_REPLAY_USAGE.md'})。BR原token暂存缺失后恢复已与原数值/摘要及NPY SHA256逐位核验；零核完整token_map即时重放与CPU合成对照分开记录。

图册数字核验、实际渲染图像审读、病理语义是不同层级。BR图像审读记录 technical_visual_review_passed={visual_status}；其余逐WSI以各自独立交付回执为准。精确mask/RGB/结构图核验不代表完成病理语义验证，当前病理语义未验证。

{failure_text}；失败后同工作单恢复，不覆盖旧证据。工程曾处理空核schema、并发临时文件rename预算竞态及预算history增长；具体已修/仍在途状态以原失败回执、controller checkpoint和独立总结为准。

{repair_text}见[postprocess修复回执]({ctx.provenance_dir / 'engineering/postprocess_monitor_label_repair.json'})。封存加速的预算核算合同已实际采用；未采用的在途目录增量缓存建议不能写成当前实现。

恢复、失败隔离与CPU调度的后续工程事实见[性能与续跑记录]({ctx.source_root / 'reports/V16_3T_2TB_PERFORMANCE_CONTINUATION.md'})；其中带时间的回执与本次独立汇总快照分别解读，当前生产进度仍以活态断点为准。

{failure_lines}

K继续暂停、确认6全部WSI封存，旧reference6及同患者额外WSI未加入。formal_adoption=false，selected_G=null，O/F=null（cell_dictionary_not_frozen）。本单不训练细胞字典/PCA，不运行Null/OS/Freeze A/B。

机器状态：[decisions.json]({ctx.results_dir / 'decisions.json'})；独立快照：[summary_verification.json]({ctx.results_dir / 'summary_verification.json'})；逐WSI断点：`{ctx.data_root / 'manifests' / NS / 'wsis'}`。
"""
    handoff = f"""# V16-3T交接：{state}

截至独立快照{d['snapshot_UTC']}：实测 {measured}/356，完整交付 {total}/356，已知Q {d['known_Q_rows']}/21,360行。{'所有固定基线及独立交付门均完成。' if terminal else '尚未全量完成；不能把BR通过或在途tile计作完整患者交付。'}

控制/汇总根`{layout['primary_control_root']}`；已登记大资产根{bulk_roots}，逐WSI结果与暂存遵循primary manifest内不可变storage_route，旧数据不因报告更新搬移。项目总量和分类配额均已取消，只按实际目标盘可用空间、并发写入预留及主盘50GB余量准入。BR完整回归与4GPU×7tile真实逐位重放通过，可只读复用；既定355保持原开发序2→17→其余顺序，不按Q换片。

{resume_text}

恢复前读取`controller_checkpoint.json`、`manifests/{NS}/wsis/<WSI>/checkpoint.json`及共享预算账。只跳过验证有效的分片；不得重新检测已清token的完成核，不得删除未知/旧路径。已完成WSI查询不需token；后续授权阶段需要原高维输入时用`scripts/v16_3t_replay_wsi.py`按原bbox和摘要恢复，原token摘要不可覆盖。

查询入口`scripts/v16_3t_query.py`，参数由JSON环境变量/请求文件提供，Python仍无参数stdin。mask孔洞、float64几何、path中心、D外实例均保留；详见[查询/重放说明]({ctx.source_root / 'reports/V16_3T_2TB_QUERY_AND_REPLAY_USAGE.md'})。

机器schema与保留合同：[{schema_root / 'schema.complete.json'}]({schema_root / 'schema.complete.json'})，三份文件当前验证状态{contract['status']}；阅读[schema.md]({schema_root / 'schema.md'})和[retention.json]({schema_root / 'retention.json'})。预算封存 adopted={seal['adopted']}；postprocess监控标签修复passed={label_repair.get('passed')}。原运行预算耗时连续测量缺口保留。

后续恢复、失败隔离与CPU调度证据见[性能与续跑记录]({ctx.source_root / 'reports/V16_3T_2TB_PERFORMANCE_CONTINUATION.md'})；工程回执的记录时间不代表当前控制器仍存活，恢复前须核对PID及create_time。

本报告为{'终点交付' if terminal else '进度/恢复交接'}，{'终止回执另绑定控制器进程审计。' if d['status'] != 'in_progress' else '没有写入stop_receipt，也不声称生产已停止。'} reason={d['reason']!r}。工程失败证据完整保留，未测/部分/失败正式Q为null。原先38张native20x记录保持；O/F仍null，K暂停、确认6及Null/OS/Freeze A/B边界保持。

[完整报告]({ctx.source_root / 'reports' / REPORT_NAMES[0]}) · [机器决定]({ctx.results_dir / 'decisions.json'}) · [独立汇总]({ctx.results_dir / 'summary_verification.json'})
"""
    return {REPORT_NAMES[0]: report, REPORT_NAMES[1]: handoff}


def _write_reports(ctx, reports):
    """Exact two-file source allowlist plus budgeted data01 report mirrors."""
    allowed = {ctx.source_root / "reports" / name for name in REPORT_NAMES}
    source = {}
    for name, text in reports.items():
        path = ctx.source_root / "reports" / name
        if path not in allowed or path.is_symlink() or path.parent.is_symlink() or path.resolve() != path:
            raise ValueError("source report path outside fixed allowlist")
        payload = text.encode("utf-8")
        mirror = ctx.results_dir / "reports" / name
        with ctx.budget.artifact(mirror, len(payload) + 4096) as stream:
            stream.write(payload)
        source[path] = payload
    maximum = sum(len(content) + 8192 for content in source.values())
    with ctx.budget.reserve("T_delivery_source_report_mirrors", maximum):
        for path, payload in source.items():
            tmp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
            if tmp.is_symlink():
                raise ValueError("unsafe source report temporary")
            with BoundedFile(tmp, len(payload) + 4096) as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(path)


def _publish(ctx, snapshot, *, status="in_progress", reason=None):
    ledger = ctx.budget.snapshot()
    decision = _decision(ctx, snapshot, ledger, status, reason)
    reports = _reports(ctx, decision)
    _write_reports(ctx, reports)
    json_artifact(ctx, ctx.results_dir / "decisions.json", decision)
    return decision


def generate_progress(ctx=None):
    """Update two small reports and decisions only; never stops computation."""
    ctx = ctx or TaskContext.from_wsi(BR)
    try:
        terminal = ctx.results_dir / "stop_receipt.json"
        if terminal.exists():
            return {"status": "terminal_publication_unchanged", "stop_receipt": str(terminal),
                    "stop_receipt_written": False}
        snapshot = audited_snapshot(ctx)
        decision = _publish(ctx, snapshot)
    except Exception as error:
        # Reporting must not turn a recoverable publication/budget race into a
        # production stop. The controller records this explicit deferred result;
        # terminal publication intentionally retains strict exception behavior.
        return {"status": "progress_publication_deferred", "reason": str(error),
                "error_type": type(error).__name__,
                "production_must_continue": True, "stop_receipt_written": False}
    return {"status": "in_progress", "fully_delivered_WSIs": decision["fully_delivered_WSIs"],
            "decisions": str(ctx.results_dir / "decisions.json"), "stop_receipt_written": False}


def _validate_stop_process_record(record):
    """Re-observe exact process identities; a stale passed JSON is insufficient."""
    import psutil
    pid, creation = record.get("controller_pid"), record.get("controller_create_time")
    if (record.get("passed") is not True or record.get("own_workers_stopped") is not True
            or type(pid) is not int or pid <= 0
            or type(creation) not in (int, float) or not math.isfinite(creation)
            or record.get("live_owned_worker_processes") != []
            or not isinstance(record.get("tracked_workers"), list)):
        raise ValueError("stop audit lacks passed exact-owned-process shutdown evidence")
    try:
        audit_time = datetime.fromisoformat(record["UTC"])
        age = (datetime.now(timezone.utc) - audit_time).total_seconds()
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("stop audit needs an aware UTC timestamp") from error
    if not -5 <= age <= 300:
        raise ValueError("stop audit is stale or future-dated; observe owned processes again")
    live = []
    for item in record["tracked_workers"]:
        if type(item.get("pid")) is not int or type(item.get("create_time")) not in (int, float):
            raise ValueError("tracked worker lacks exact PID/create_time identity")
        try:
            worker = psutil.Process(item["pid"])
            if worker.create_time() == item["create_time"]:
                live.append({"pid": worker.pid, "create_time": worker.create_time()})
        except psutil.NoSuchProcess:
            pass
    controller_alive = False
    try:
        controller = psutil.Process(pid)
        controller_alive = controller.create_time() == creation
        if controller_alive:
            live.extend({"pid": p.pid, "create_time": p.create_time()}
                        for p in controller.children(recursive=True))
    except psutil.NoSuchProcess:
        pass
    if live:
        raise ValueError("owned workers are still alive at publication: " + json.dumps(live))
    return {"UTC": now(), "passed": True, "audit_age_seconds": age,
            "tracked_worker_count": len(record["tracked_workers"]),
            "controller_alive_during_publication": controller_alive,
            "live_owned_worker_processes": []}


def _require_final_seals(ctx, tasks, snapshot):
    """Bind the terminal delivery to all exact seals and a fresh full audit.

    Only the complete branch calls this. It checks small closure receipts, then
    asks the adopted allocator to audit descendant file stats; it never rehashes
    historical raw science trees or recreates missing closures/seals.
    """
    if len(tasks) != 356 or len({row['wsi_id'] for row in tasks}) != 356:
        raise ValueError("final seal scope differs from 356 fixed baselines")
    budget = ctx.budget
    if not budget.seal_policy_enabled():
        raise ValueError("final completion requires the adopted WSI seal policy")
    seals, roots = {}, set()
    audited = snapshot["independent"]["independent_completion_closures"]
    for row in tasks:
        task = TaskContext(row, ctx.data_root, ctx.source_root)
        root = str(task.result_dir)
        roots.add(root)
        checkpoint = read(task.manifest_dir / "checkpoint.json")
        if checkpoint.get("status") != "complete" or checkpoint.get("formal_Q") != "measured":
            raise ValueError("final seal has a noncomplete current checkpoint: " + task.wsi_id)
        closure_path = task.manifest_dir / "delivery_closure.json"
        closure, closure_binding = _read_bound(closure_path)
        saved = budget.sealed_wsi(task.result_dir)
        if (closure.get("schema") != "v16_3t_wsi_seal_closure.1"
                or closure.get("status") != "complete" or closure.get("wsi_id") != task.wsi_id
                or saved is None or saved.get("closure_receipt") != str(closure_path)
                or saved.get("closure_receipt_sha256") != closure_binding["sha256"]):
            raise ValueError("final WSI seal/closure missing or inconsistent: " + task.wsi_id)
        for key, path in {
                "complete_sha256": task.result_dir / "complete.json",
                "metadata_sha256": task.result_dir / "compact/metadata.json",
                "atlas_complete_sha256": task.result_dir / "atlas/complete.json",
                "delivery_complete_sha256": task.result_dir / "verification/delivery_complete.json"}.items():
            if closure.get(key) != file_hash(path):
                raise ValueError("final WSI closure content binding changed: " + task.wsi_id + ":" + key)
        computation = closure.get("independent_closure", {})
        current = audited.get(task.wsi_id, {})
        if (computation.get("fully_delivered") is not True or current.get("fully_delivered") is not True
                or current.get("computation_delivery_complete") is not True
                or any(computation.get(key) is not True or current.get(key) is not True
                       for key in ("atlas_complete", "delivery_complete", "cleanup_complete"))
                or computation.get("bindings") != current.get("bindings")):
            raise ValueError("final seal differs from independent delivery closure: " + task.wsi_id)
        seals[task.wsi_id] = {"closure": closure_binding, "result_directory": root,
            "stat_digest": saved["stat_digest"], "charged_bytes": saved["charged_bytes"]}
    ledger = budget.full_audit_wsi_boundary("final_complete_356")
    if set(ledger.get("sealed_wsi_inventory", {})) != roots:
        raise ValueError("final audited sealed inventory differs from the 356 fixed baselines")
    events = [event for event in ledger.get("history", [])
              if event.get("event") == "full_WSI_boundary_audit"
              and event.get("immutable_integrity_checked") is True
              and event.get("project_quota_audit") is False
              and event.get("wsi_id") == "final_complete_356" and event.get("sealed_roots") == 356]
    if not events:
        raise ValueError("final full WSI-boundary audit did not publish its exact-scope event")
    evidence = {"schema": "v16_3t_final_seal_audit.1", "status": "complete", "passed": True,
        "UTC": now(), "fixed_baseline_WSIs": 356, "sealed_WSIs": seals,
        "full_boundary_audit_event": events[-1], "usage_at_boundary": ledger["usage"],
        "seal_policy": ledger["seal_policy"], "content_rehash_of_historical_trees_performed": False}
    path = ctx.provenance_dir / "final_delivery" / ("seal_audit_" + str(time.time_ns()) + ".json")
    json_artifact(ctx, path, evidence)
    return {"passed": True, "sealed_WSI_count": 356, "full_boundary_audit_passed": True,
            "receipt": binding(path)}


def finalize(ctx, status, *, reason=None, stop_audit_path=None, stop_audit_factory=None):
    """Explicit terminal publication; callers own worker stop/process auditing."""
    if status != "complete" and (status not in FAILURE_STATES or not isinstance(reason, str) or not reason.strip()):
        raise ValueError("terminal failure needs an explicit supported status and concrete reason")
    snapshot = audited_snapshot(ctx)
    storage = storage_contract(ctx, required=True)
    checks = {**_complete_gate(snapshot), "machine_schema_retention_validated": storage["passed"]}
    if status == "complete" and not all(checks.values()):
        raise ValueError("cannot finalize complete: " + json.dumps(checks, sort_keys=True))
    actual_visual_receipts = visual_review_observations = final_seal_audit = None
    if status == "complete":
        # Re-observe optional evidence without inventing inspection. Every
        # scientific completion/seal/stop gate below remains mandatory.
        import pandas as pd
        from .visual_review import visual_review_status
        tasks = pd.read_csv(ctx.source_root / "manifests/v16_3g_frozen_prototype_patch_assignment_v1/tasks_365.tsv",
                            sep="\t", keep_default_na=False)
        tasks = tasks[tasks.kind.eq("baseline")]
        if len(tasks) != 356 or tasks.wsi_id.nunique() != 356:
            raise ValueError("final visual review scope differs from 356 fixed baselines")
        visual_review_observations = {
            row['wsi_id']: visual_review_status(TaskContext(row, ctx.data_root, ctx.source_root))
            for row in tasks.to_dict('records')}
        actual_visual_receipts = {wsi: value for wsi, value in visual_review_observations.items()
                                  if value.get('passed') is True}
        final_seal_audit = _require_final_seals(ctx, tasks.to_dict("records"), snapshot)
        checks.update(all_356_WSI_closures_sealed=True, final_full_boundary_audit_passed=True)
    if stop_audit_factory is not None:
        if stop_audit_path is not None:
            raise ValueError('provide either a stop audit path or a fresh controller audit factory')
        stop_audit_path = stop_audit_factory()
    if stop_audit_path is None:
        raise ValueError("controller-owned stop audit required before terminal receipt")
    audit_path = Path(stop_audit_path).resolve()
    if not audit_path.is_relative_to(ctx.data_root.resolve()):
        raise ValueError("stop audit must be stored in this data root")
    audit = {**binding(audit_path), "record": read(audit_path)}
    process_record = audit["record"]
    publication_process_check = _validate_stop_process_record(process_record)
    existing = ctx.results_dir / "stop_receipt.json"
    if existing.exists():
        raise ValueError("terminal stop receipt exists; archive explicitly before a new terminal publication")
    decision = _publish(ctx, snapshot, status=status, reason=reason)
    receipt = {"schema": "v16_3t_stop_receipt.1", "UTC": now(), "status": status, "reason": reason,
               "objective_complete": status == "complete", "fully_delivered_WSIs": decision["fully_delivered_WSIs"],
               "summary_verification_sha256": snapshot["bindings"]["summary_verification"]["sha256"],
               "decisions_sha256": file_hash(ctx.results_dir / "decisions.json"),
               "completion_gate_checks": checks, "process_stop_audit": audit,
               "machine_storage_contract": storage,
               "actual_visual_review_receipts": actual_visual_receipts,
               "optional_visual_review_observations": visual_review_observations,
               "completion_policy": 'v16_3t_optional_technical_visual_review.1',
               "actual_image_review_required_for_final_completion": False,
               "final_seal_audit": final_seal_audit,
               "process_stop_audit_status": "controller_audited_owned_workers_stopped",
               "own_workers_stopped": True,
               "publication_process_recheck": publication_process_check,
               "controller_alive_during_publication": publication_process_check["controller_alive_during_publication"],
               "controller_final_exit_requires_followup_audit": True,
               "old_assets_deleted": False, "O": None, "F": None,
               "K_paused": True, "confirmation_all_WSIs_sealed": True}
    json_artifact(ctx, existing, receipt)
    return receipt
