"""Final selection summaries and explicit retirement of resource-blocked notices."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import shutil

from . import selections as s


def summarize_real_selection_delivery():
    q_receipt = json.loads((s.OUT / "q_complete.json").read_text())
    atlas_receipt = json.loads((s.RESULT / "atlas/complete.json").read_text())
    assert q_receipt["status"] == "complete" and atlas_receipt["status"] == "complete"
    frame = s.pd.read_parquet(s.OUT / "selection_type_q.parquet")
    ledger = s.pd.read_parquet(s.OUT / "selection_q_ledger.parquet")
    loci = s.pd.read_parquet(s.OUT / "selection_locus_q.parquet")
    assert len(frame[frame.selection_family.eq("single_type")]) == 7693 * 3
    assert frame.O.isna().all() and frame.F.isna().all()
    summaries = []
    groups = []
    for topology in s.TOPOLOGIES:
        single = frame[frame.selection_family.eq("single_type") & frame.cell_topology.eq(topology)]
        present = single[single.background_status.eq("present")]
        summaries.append({"cell_topology": topology, "catalogue_type_count": len(single),
            "BR_present_types": len(present), "BR_absent_types": len(single) - len(present),
            "Q_positive_types": int((single.Q > 0).sum()), "Q_at_least_100_types": int((single.Q >= 100).sum()),
            "positive_area_no_opportunity_types": int(single.Q_status.eq("positive_area_no_opportunities").sum()),
            "only_ambiguous_opportunity_types": int(single.Q_status.eq("only_ambiguous_opportunities").sum()),
            "single_type_Q_status_counts": dict(Counter(single.Q_status)),
            "sum_across_single_type_Q_is_disjoint_total": False})
        for view in s.VIEWS:
            for order in (2, 3):
                sid = f"P_group__{view}__{order}"
                group = frame[frame.selection_id.eq(sid) & frame.cell_topology.eq(topology)]
                row = ledger[ledger.selection_id.eq(sid) & ledger.cell_topology.eq(topology)].iloc[0]
                typed_base = single[single.view.eq(view) & single.node_count.eq(order)]
                joined = group[["type_numeric", "Q"]].merge(typed_base[["type_numeric", "Q"]], on="type_numeric", suffixes=("_group", "_single"), validate="one_to_one")
                assert (joined.Q_group <= joined.Q_single).all()
                groups.append({"selection_id": sid, "view": view, "node_count": order, "cell_topology": topology,
                    "BR_present_types": int(group.background_status.eq("present").sum()),
                    "Q_positive_types_group": int((group.Q > 0).sum()),
                    "Q_at_least_100_types_group": int((group.Q >= 100).sum()),
                    "Q_positive_types_single_selection": int((typed_base.Q > 0).sum()),
                    "Q_at_least_100_types_single_selection": int((typed_base.Q >= 100).sum()),
                    "types_losing_all_positive_single_Q_under_group": int(((joined.Q_single > 0) & joined.Q_group.eq(0)).sum()),
                    "types_losing_single_Q100_under_group": int(((joined.Q_single >= 100) & (joined.Q_group < 100)).sum()),
                    "none_opportunities": int(row.none_opportunities), "single_opportunities": int(row.single_opportunities),
                    "same_type_only_multi_opportunities": int(row.same_type_only_multi_opportunities),
                    "cross_type_multi_opportunities": int(row.cross_type_multi_opportunities),
                    "same_type_multiple_loci_opportunities_overlapping_subledger": int(row.same_type_multiple_loci_opportunities),
                    "invalid_support_opportunities": int(row.invalid_support_opportunities),
                    "input_unknown_opportunities": int(row.unknown_opportunities)})
    pair = frame[frame.selection_family.eq("pair")]
    pair_rows = []
    for row in pair.itertuples(index=False):
        pair_rows.append({"selection_id": row.selection_id, "type_key": row.type_key,
            "type_numeric": int(row.type_numeric), "view": row.view, "node_count": int(row.node_count),
            "cell_topology": row.cell_topology, "Q": int(row.Q) if s.pd.notna(row.Q) else None,
            "Q_status": row.Q_status, "single_type_unique_opportunities": int(row.single_type_unique_opportunities),
            "same_type_ambiguous_opportunities": int(row.same_type_ambiguous_opportunities),
            "cross_type_conflict_opportunities": int(row.cross_type_conflict_opportunities),
            "unique_Q_lost_to_coselection": int(row.unique_Q_lost_to_coselection)})
    source = s.pd.read_parquet(s.OUT / "source_356_status.parquet")
    assert len(source) == 356 and source.P_cell_measurement_status.eq("complete").sum() == 1
    assert source.P_cell_measurement_status.eq("not_processed").sum() == 355
    # The earlier resource-blocked branch is immutable provenance, not an active
    # indication that the now-complete Q or figures are still pending.
    history = s.PROVENANCE / "resource_blocked_history_before_Xorg_authorized_resume/retired_active_files"
    prior_findings = s.OUT / "selection_findings.json"
    retired = json.loads(prior_findings.read_text()).get("historical_resource_blocked_files_retired_without_deletion", []) if prior_findings.exists() else []
    for path in (s.OUT / "selection_type_Q_pending.parquet", s.OUT / "resource_blocked_delivery.json",
                 s.RESULT / "atlas/not_available.json", s.RESULT / "atlas/example_selection_pending.json"):
        if path.exists():
            dest = history / path.relative_to(s.RESULT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise RuntimeError("Historical retirement destination already exists; do not overwrite")
            original_hash = s.sha256(path)
            shutil.move(str(path), str(dest))
            assert s.sha256(dest) == original_hash
            retired.append({"former_path": str(path), "historical_path": str(dest), "sha256": original_hash})
    findings = {"status": "complete", "UTC": s.now(), "graph_version": q_receipt["input_binding"]["graph_version"],
        "selection_manifest_sha256": q_receipt["input_binding"]["selection_manifest_sha256"],
        "opportunity_totals": q_receipt["opportunity_totals"], "single_type_summary": summaries,
        "group_comparisons": groups, "fixed_pair_type_Q": pair_rows,
        "selection_type_rows": len(frame), "selection_locus_rows": len(loci),
        "source_patients": 356, "measured_single_WSI_patients": 1, "not_processed_patients": 355,
        "atlas_present_slots": atlas_receipt["present"], "atlas_absent_slots": atlas_receipt["absent"],
        "historical_resource_blocked_files_retired_without_deletion": retired,
        "same_type_multiple_actual_loci_remain_ambiguous": True, "Q_threshold": 100,
        "Q_is_independent_effective_sample_size": False, "O": None, "F": None,
        "O_F_reason": "cell_dictionary_not_frozen", "formal_adoption": False,
        "primary_context_frozen": False, "patient_all_WSI_measured": False, "cohort_80_70_evaluated": False}
    s.write_json(s.OUT / "selection_findings.json", findings)
    s.write_table(s.OUT / "group_single_type_comparisons.parquet", groups)
    lines = ["# P真实选择Q与工程图册交付", "", "全部选择使用真实细胞推理前冻结的7705份manifest；同type多个实际locus继续算歧义，六固定pair未按Q更换。", "",
             "| 无色拓扑 | 全部机会 | 有效atom | 重心D外 | 单type Q>0类型 | 单type Q≥100类型 |", "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        total = q_receipt["opportunity_totals"][row["cell_topology"]]
        lines.append(f"| {row['cell_topology']} | {total['total']} | {total['valid_atom']} | {total['invalid_support']} | {row['Q_positive_types']} | {row['Q_at_least_100_types']} |")
    lines += ["", "单type数字覆盖全部7693类型，包括5600个BR组织背景不存在类型；每个类型是不同selection，不能把各type Q相加当互斥全片总机会。主账中none、single、same_type_only_multi、cross_type_multi、unknown与D外互斥；same_type_multiple_loci是可与cross_type_multi重叠的子账。", "",
              "完整分组比较在group_single_type_comparisons.parquet；六固定pair逐type/拓扑结果在fixed_pair_type_q.tsv；逐locus在selection_locus_q.parquet。每个Q绑定selection、carrier、catalogue、graph、WSI、具体type和细胞拓扑。", "",
              f"工程图册12槽已完成：{atlas_receipt['present']}有实例，{len(atlas_receipt['absent'])}缺例；按事前稳定ID规则选取，仅用本次存档RGB，完整坐标/IDs/来源在../atlas/*.json。", "",
              "356来源仅BR指定1片完成，其余355 not_processed。不能推出患者全部WSI完整测量、全队列80/70或生物有效性。Q≥100保留原计数线，重叠机会不等于独立样本量。真实O/F为null（cell_dictionary_not_frozen），主context未冻结、formal_adoption=false。", "",
              "历史resource_blocked产物已原样保存在provenance；本次同配置恢复只采用用户明确“忽略常驻XORG”的资源例外，没有改科学参数、选择或面积。"]
    (s.OUT / "SELECTION_Q_DELIVERY.md").write_text("\n".join(lines) + "\n")
    return findings
