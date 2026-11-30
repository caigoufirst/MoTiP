"""Render the final V16-3B delivery from completed, independently checked tables.

Importing this module performs no calculation and writes nothing. ``generate``
only reads delivered scalar tables/receipts and writes the two new reports; it
does not inspect support rasters, fitted models, WSI or confirmation contents.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c


def _load(path):
    return json.loads(Path(path).read_text())


def _table(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def _number(value, digits=6):
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def _pct(value, digits=4):
    return "NA" if value is None or pd.isna(value) else f"{100 * float(value):.{digits}f}%"


def _int(value):
    return "NA" if value is None or pd.isna(value) else str(int(value))


def _ratio(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else None


def _mean_ratio(frame, numerator, denominator):
    value = frame[numerator] / frame[denominator].replace(0, np.nan)
    return float(value.mean()) if value.notna().any() else None


def _md_table(headers, rows):
    clean = lambda value: str(value).replace("|", " / ").replace("\n", " ")
    lines = ["| " + " | ".join(map(clean, headers)) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(clean, row)) + " |" for row in rows)
    return "\n".join(lines)


def _result_link(name, label=None):
    return f"[{label or name}](../results/{c.RUN_ID}/{name})"


def _source_intersection(frame, role, predicate):
    """Sum mutually exclusive precomputed bit bins, with absent bins known zero."""
    prefix = "source_" + ("" if role == "all_support" else role + "_") + "boundary_intersection_bits_"
    values = np.zeros(len(frame), dtype=np.float64)
    for bits in range(128):
        column = prefix + f"{bits:03d}_pixels"
        if predicate(bits) and column in frame:
            values += frame[column].to_numpy(float)
    denominator = frame.pixel_count if role == "all_support" else frame[role + "_pixels"]
    rates = values / denominator.replace(0, np.nan).to_numpy(float)
    return float(np.nanmean(rates)) if np.isfinite(rates).any() else None, float(values.sum()) / 4e6


def _verified_inputs():
    """Use meaningful completion evidence; no historical hashes or check quotas."""
    summary = _load(c.RESULT / "census_summary.json")
    if summary.get("total_tasks") != 392 or summary.get("complete_tasks") != 392:
        raise RuntimeError("final report requires all 392 authorized tasks complete")
    required = ("all392_tables.json", "new356_replay_oracle.json", "summary_reductions.json",
                "old36_patch_oracle.json", "synthetic.json", "source_primitives.json",
                "source_compact_topology.json", "perturbation_reductions.json")
    receipts = {name: _load(c.RESULT / "verification" / name) for name in required}
    if any(value.get("passed") is not True for value in receipts.values()):
        failed = [name for name, value in receipts.items() if value.get("passed") is not True]
        raise RuntimeError("independent verification incomplete or failed: " + ", ".join(failed))
    if receipts["all392_tables.json"].get("completed") != 392:
        raise RuntimeError("independent table verification does not cover all 392 tasks")
    replay = receipts["new356_replay_oracle.json"]
    if replay.get("completed") != replay.get("expected_tasks") or replay.get("missing") != 0:
        raise RuntimeError("independent new-baseline replay is incomplete")
    resource = _load(c.RESULT / "verification/resource_audit.json")
    if resource.get("passed_within_monitored_scope") is not True:
        raise RuntimeError("resource audit has unresolved violations")
    patients, states, pairs, joint = {}, {}, {}, {}
    for role, n in (("training", 356), ("old_reference", 6)):
        patients[role] = _table(c.RESULT / f"{role}_patient_measurability.tsv")
        states[role] = _table(c.RESULT / f"{role}_state_summary.tsv")
        pairs[role] = _table(c.RESULT / f"{role}_state_pair_summary.tsv")
        joint[role] = _table(c.RESULT / f"{role}_nonzero_area_joint_support.tsv")
        if len(patients[role]) != n or not patients[role].status.eq("complete").all():
            raise RuntimeError("patient table is incomplete: " + role)
    return summary, receipts, resource, patients, states, pairs, joint


def generate(next_prompt="handoff/V16_3C_NEW_WINDOW_PROMPT.md", decision_text=None):
    """Write the final report and handoff after completion, with reviewable prose.

    The default recommendation is a single contract-revision development step.
    A controller may supply ``decision_text`` after reviewing the completed
    census; no numerical acceptance threshold is inferred by this renderer.
    """
    summary, verification, resource, patients, states, pairs, joint = _verified_inputs()
    all_tasks = _table(c.RESULT / "all_task_measurability.tsv")
    panel = _table(c.RESULT / "original_panel_distribution_positions.tsv")
    perturb = _table(c.RESULT / "perturbation_patient_equal_summary.tsv")
    transfers = _table(c.RESULT / "perturbation_transfer_summary.tsv")
    bootstrap = _load(c.ROOT / "results/controller_v163_review_v1/bootstrap_review.json")
    registration = _load(c.RESULT / "registration_receipt.json")
    gaps = _table(c.MANIFEST / "input_gaps.tsv")
    training = patients["training"]
    role_names = {"training": "开发356", "old_reference": "旧参考6"}
    training_dist = summary["training"]["patient_equal"]
    interior_dist = training_dist["interior_fraction"]
    upper_dist = training_dist["support_clearance_upper_fraction"]
    fragment_dist = training_dist["multi_same_region_pair_fraction"]
    default_decision = (
        "当前定义下内部面积普遍不足、状态支持集中且原Core在偏移中大量流失，尚不足以支持原研究所需的广泛内部／界面比较。"
        "首选下一步是单独登记组织角色合同 v3 的一个开发修订版本，并在现有开发缓存及已有扰动上验证；"
        "本轮停止于提案，不进入 V16-4。修订需同时明确同 region 对片段的 host 语义与哪些观测支持边界要求组织角色退让。"
        "有效观测支持、真实面积、物理图不可跨域和原 region 实例保持其各自职责。"
        "不恢复表示/PCA/G/seed 搜索，不增加 bootstrap，也不将本轮描述统计作为原条件的豁免或通过。"
    )
    chosen_decision = decision_text or default_decision
    lines = ["# V16-3B 固定候选空间可测性诊断报告", "",
             f"生成时间：{c.now()}。本轮 392/392 任务完成，覆盖原开发 356 患者、单列旧参考 6 患者的既定 362 张 WSI，"
             "以及原 12 份局部 seed／18 份真实平移产物。既有六张基线复用。独立数值核验通过；这是事后机制诊断与全开发普查，"
             "不是新增独立患者验证，不宣告 V16-3 正式通过。", "",
             f"开发患者等权 interior 为 {_pct(interior_dist['mean'])}，support 内部上限为 {_pct(upper_dist['mean'])}；"
             f"同一 region 对碎片造成的 multi 占有效面积均值 {_pct(fragment_dist['mean'])}。"
             f"interior 为零者 {interior_dist['zero']}/356，上限为零者 {upper_dist['zero']}/356。"
             "下文分别给出绝对面积、患者分布、来源交集及空间重现性，避免用单一总 Core 百分比代替可测性判断。", "",
             chosen_decision, "",
             "## 范围、合同与历史结果", "",
             "唯一候选保持 mean-only1536 / within-WSI PCA32 / G20 / P356 / full seed11。原 local 分配和冻结全局标签经主键对齐传播，"
             "没有重新拟合 scaler/PCA/KMeans、重抽 bootstrap、提取 WSI/header/像素、推理 UNI 或生成新偏移。"
             "362 张均为既定缓存，不扩展到患者其他 WSI。确认 6 患者全部 WSI 持续封存；"
             "V16-4、细胞、motif、O/Q/F、null、OS、Freeze A/B 均未执行。", "",
             f"本轮真实登记时间 {registration['registered_UTC']}，登记输入缺口 {len(registration['input_gaps'])}，"
             f"当前缺口清单 {len(gaps)} 项，确认患者角色重叠 {registration['confirmation_overlap']}。"
             "核对角色元数据仅用于排除，未打开确认文件内容；缺口表见 [input_gaps.tsv](../manifests/v16_3b_measurability_v1/input_gaps.tsv)。", "",
             "距离保持 100 µm，支持格点 0.5 µm，每个真实有效像素中心面积 0.25 µm²，物理查询使用半开区间。"
             "region 仍是原同状态、正长度实际支持接触的四邻接 patch 连通分量。每段原界面均保留其 region 对及片段实例；"
             "本轮未合并生产 host、填孔、平滑或改变半径。面积计数遍历全部有效位置，没有随机抽像素或用完整 patch 面积替代。", "",
             "原 V16-3 的 ARI 中位 0.634416、72 患者支持 0/100、合法匹配 36/100，以及三方向偏移 agreement 未达条件全部保持。"
             "原 P10、覆盖和小区域条件的判断也不改写。100 µm Core 从未登记验收百分比，本轮不补造门槛。"
             "两项原执行顺序偏差保留，详见 [原偏差报告](V16_3_EXECUTION_SEQUENCE_DEVIATIONS.md)。", "",
             "## 支持门校准解释的范围", ""]
    sensitivity = {(r["label_kind"], r["regime"]): r for r in bootstrap["support_sensitivity"]}
    support_rows = []
    for name, regime in (("原登记72名不同患者", "registered_72"), ("事后ceil(.20×实际不同患者)", "posthoc_ceil_0p2_unique")):
        support_rows.append([name,
                             str(sensitivity[("fixed_seed11_no_refit", regime)]["dictionary_pass_slots"]) + "/100",
                             str(sensitivity[("actual_bootstrap_refit", regime)]["dictionary_pass_slots"]) + "/100"])
    lines += [f"复用总窗口已完成的反事实结果：每 bootstrap 槽平均仅 {bootstrap['patient_sampling']['unique_patients']['mean']:.2f} 名不同患者。"
              "即使字典完全固定，原72门也使全部槽失败，因此支持0/100不能单独证明字典整体不可用。",
              "", _md_table(["支持口径", "完全固定seed11标签", "原重拟合标签"], support_rows), "",
              "这只解释抽样占位与支持判据的行为，不能解释独立存在的 ARI、合法匹配、S14 拆合和物理位置角色漂移。"
              "事后支持口径不替换原登记，不追选阈值；本轮未再扫描支持门。100槽不是100名新增患者，追加槽数不增加队列独立信息。"
              "原 bootstrap 同时改变重数和预定优化 seed，现有结果不能完全分离两者因果作用。"
              "来源：[总窗口支持诊断](../results/controller_v163_review_v1/bootstrap_review.json)。", "",
              f"原状态差异仍明显：S14在100槽合法匹配 {next(r['actual_legal_match_slots'] for r in bootstrap['baseline_state_specific'] if r['baseline_state_id'] == 14)} 次；"
              f"原固定E内未匹配中重叠不足 {bootstrap['actual_match_reason_counts_fixed_E']['overlap_insufficient']} 次、参考支持不足 "
              f"{bootstrap['actual_match_reason_counts_fixed_E']['support_insufficient']} 次。参考支持≥100位置且≥2患者与训练72门不同。"
              f"即使事后取消合法匹配限制，最佳一一面积对齐agreement均值也仅 "
              f"{_pct(bootstrap['actual_bootstrap']['posthoc_unconstrained_best_one_to_one_area_agreement']['mean'])}；这也是诊断上限，不是正式通过。", "",
              "## 全队列实际面积与内部上限", "",
              "每位患者只有既定一张 WSI，因此逐 WSI 实际面积即患者面积；患者率先单独计算再等权汇总。"
              "P10/中位/P90 按线性分位数计算。四类互斥且精确守恒；上限是忽略所有状态边界、仅距原有效 support 边界严格大于100 µm的面积。", "",
              "![开发356患者空间可测性分布](../results/v16_3b_measurability_v1/figures/v16_3b_development_measurability.png)", "",
              "图1：开发356患者的内部与原support上限经验分布、四类生产角色、multi两类来源和非互斥边界来源邻域。"
              "每点一患者；箱体为四分位区间，中线为中位数，须为P10–P90，全部患者点均保留。"
              "内部／上限CDF保留零值，菱形标注原训练面板三人。旧参考6未混入此图。边界来源可相互重叠，不能相加。"
              "这是事后开发普查，不是新增独立验证，图中不添加置信区间或验收线。"
              f"可导出矢量图：{_result_link('figures/v16_3b_development_measurability.svg', 'SVG')}。", ""]
    coverage_rows = []
    for role in role_names:
        frame = patients[role]
        for metric, label in (("interior", "interior"), ("interface", "interface"), ("exclusion_multi", "multi排除"),
                              ("exclusion_outer_other", "outer/other排除"), ("support_clearance_upper", "support内部上限"),
                              ("interior_gap_below_support_upper", "上限到实际内部差额")):
            dist = summary[role]["patient_equal"][metric + "_fraction"]
            coverage_rows.append([role_names[role], label, _number(frame[metric + "_pixels"].sum() / 4e6),
                                  _pct(dist["mean"]), _pct(dist["p10"]), _pct(dist["median"]), _pct(dist["p90"]), str(dist["zero"])])
    lines += [_md_table(["队列", "类别", "总mm²", "患者等权均值", "P10", "中位", "P90", "零面积人数"], coverage_rows), "",
              f"开发总有效面积 {_number(summary['training']['total_area_mm2'])} mm²，旧参考总有效面积 {_number(summary['old_reference']['total_area_mm2'])} mm²。"
              f"开发实际 interior 已占其总 support 上限的 {_pct(_ratio(training.interior_pixels.sum(), training.support_clearance_upper_pixels.sum()))}；"
              f"support 距离条件先从内部候选中排除的面积占患者等权均值 {_pct(training_dist['support_limit_fraction']['mean'])}，"
              f"状态界面在此上追加的内部损失为 {_pct(training_dist['interior_gap_below_support_upper_fraction']['mean'])}。"
              "两者分母均为原有效面积；support距离条件只限制interior，interface/multi仍按界面命中优先判定。改变 G、seed 或只合并界面 host 无法增加原 support 上限。", "",
              "原六张的内部现象现在有完整开发分布可对照；患者等权分位数和零值人数界定其普遍程度，"
              "不能由数十亿相关像素产生患者置信区间，也不把已有开发暴露的 P100 外256人称为独立验证。", "",
              f"完整表：{_result_link('training_patient_measurability.tsv', '开发逐患者')}、"
              f"{_result_link('old_reference_patient_measurability.tsv', '旧参考逐患者')}、"
              f"{_result_link('training_support_upper_bound.tsv', '开发support上限')}。", "",
              "## support 边界来源", "",
              "只把真实有效／无效交界的暴露单位边作为距离目标；埋在其他无效区域后的来源像素不会被误记为边界。"
              "无效闭方格按八连通分为画布外连部分与封闭内孔。它们是拓扑类别，不能据此声称已经识别生物组织外缘或内腔。"
              "合格 patch 内 background 的生物身份和QC因果无法由现有缓存可靠确定，保留为来源解释未决。", ""]
    source_names = (("exterior_connected", "拓扑外连边界"), ("closed_hole", "拓扑封闭内孔"),
                    ("qualified_patch_background_unresolved", "合格patch内background，生物来源未决"),
                    ("whole_patch_qc_exclusion", "整patch QC排除"), ("missing_image", "显式缺图"),
                    ("roi_or_canvas_truncation", "ROI或画布截断"), ("source_unresolved", "元数据来源未决"))
    source_rows = []
    for role in role_names:
        frame = patients[role]
        for source, label in source_names:
            all_col = "source_boundary_near_" + source + "_pixels"
            outer_col = "source_exclusion_outer_other_boundary_near_" + source + "_pixels"
            source_rows.append([role_names[role], label, _pct(_mean_ratio(frame, all_col, "pixel_count")),
                                _pct(_mean_ratio(frame, outer_col, "exclusion_outer_other_pixels")),
                                _number(frame[all_col].sum() / 4e6)])
    lines += [_md_table(["队列", "100µm邻域来源", "占有效面积患者均值", "占outer/other患者均值", "邻域总mm²"], source_rows), "",
              "上表是有重叠的边际面积，不能相加。下表从完整互斥 bit 交集精确求和，明确外连／内孔以及background／QC的重叠。"
              "每项拓扑分解内部互斥；不同分解体系之间仍有重叠。", ""]
    intersection_rows = []
    predicates = (("仅外连，无内孔", lambda b: bool(b & 1) and not bool(b & 2)),
                  ("仅内孔，无外连", lambda b: bool(b & 2) and not bool(b & 1)),
                  ("外连与内孔同时邻近", lambda b: bool(b & 1) and bool(b & 2)),
                  ("background与QC同时邻近", lambda b: bool(b & 4) and bool(b & 8)),
                  ("仅封闭孔＋合格patch背景（bit006）", lambda b: b == 6))
    for role in role_names:
        for label, predicate in predicates:
            rate, area = _source_intersection(patients[role], "all_support", predicate)
            outer_rate, _ = _source_intersection(patients[role], "exclusion_outer_other", predicate)
            intersection_rows.append([role_names[role], label, _pct(rate), _pct(outer_rate), _number(area)])
    lines += [_md_table(["队列", "交集／互斥子集", "占有效面积患者均值", "占outer/other患者均值", "总mm²"], intersection_rows), "",
              "bit006表示该位置100µm内仅邻近封闭孔与合格patch背景来源边，未邻近其余登记来源；"
              "它是原合同下的位置邻域证据，不是v3新增内部面积。不能把一般hole/background邻域位交集当成同一实际边的联合来源。", "",
              f"逐患者来源见 {_result_link('training_boundary_sources.tsv', '开发边界来源')} 与 "
              f"{_result_link('old_reference_boundary_sources.tsv', '旧参考边界来源')}；每任务另存 all_support及四角色×128个完整交集，"
              "不存在的组合显式为0。未读取新 WSI 来补判不明来源。", "",
              "## multi 的 region 对与片段机制", "",
              "新分解枚举全部候选 region 对并保留两侧 region 裁切。每对内计算一个或多个不同片段的精确命中，"
              "避免原全局最近两个片段优化遗漏仍在100 µm内的第三个异对片段。主要两类互斥，和严格等于原multi。", ""]
    multi_rows = []
    for role in role_names:
        frame = patients[role]
        for metric, label in (("multi_same_region_pair", "仅同region对多片段"), ("multi_different_region_pairs", "不同region对"),
                              ("multi_same_state_pair", "全部命中同state对，含同region对"), ("multi_different_state_pairs", "不同state对"),
                              ("different_pairs_any_pair_fragmented", "异region对中至少1对自身多片段"),
                              ("different_pairs_multiple_pairs_fragmented", "异region对中至少2对自身多片段")):
            multi_rows.append([role_names[role], label, _pct(_mean_ratio(frame, metric + "_pixels", "pixel_count")),
                               _pct(_mean_ratio(frame, metric + "_pixels", "exclusion_multi_pixels")),
                               _number(frame[metric + "_pixels"].sum() / 4e6)])
    lines += [_md_table(["队列", "分解或附加描述", "占有效面积患者均值", "占原multi患者均值", "总mm²"], multi_rows), "",
              f"占原multi比例的患者等权均值仅在multi非零的开发 {int(training.exclusion_multi_pixels.gt(0).sum())}/356 人计算；"
              "零分母为NA，不把没有multi的患者记作0比例。", "",
              f"仅把同一 region 对片段视作一个host，可重新归属的原multi诊断性上限为开发患者等权 {_pct(fragment_dist['mean'])}；"
              f"与现Core相加为 {_pct(float(training.core_coverage.mean() + training.multi_same_region_pair_fraction.mean()))}。"
              "此处只对已算面积做加法，不输出替代host，也未证明新增区域稳定或可研究。"
              "同state对不能替代同region对；最后两行是可重叠的附加描述，不能加回主要面积。", ""]
    deep = all_tasks[all_tasks.geometry_reused.astype(bool)]
    deep_rows = []
    for (kind, variant, role), group in deep.groupby(["kind", "variant", "role"], sort=True):
        deep_rows.append([kind, variant, "原面板开发3" if role == "training" else "原面板旧参考3", len(group), _pct(group.multi_same_region_pair_fraction.mean()),
                          _pct(group.multi_different_region_pairs_fraction.mean()), _pct(group.interior_fraction.mean())])
    lines += [_md_table(["原几何类型", "变体", "队列", "人数", "同region对multi", "异region对multi", "interior"], deep_rows), "",
              f"旧36份完整分解见 {_result_link('existing36_geometry_sources.tsv')}；两槽旧全局诊断仅作原报告旁证，未增加fit或重复诊断。", "",
              "## 全部状态、状态对和患者支持", "",
              "下表保留全部20状态，未按不稳定性或面积删除。患者支持指真实组织角色面积严格大于零；这只是必要几何条件，"
              "不等于足够细胞、motif机会Q或OS效能。最大患者份额和HHI以各患者绝对面积构成计算；"
              "完整表同时给出按患者有效面积归一化后的集中度。零总面积的集中度为NA。", ""]
    state_rows = []
    for row in states["training"].sort_values("state_id").itertuples(index=False):
        state_rows.append(["S" + str(int(row.state_id)), _number(row.tissue_total_area_mm2, 3), _int(row.tissue_nonzero_patients),
                           _number(row.interior_total_area_mm2), _int(row.interior_nonzero_patients),
                           _pct(row.interior_max_patient_share), _number(row.interior_HHI, 4)])
    lines += [_md_table(["状态", "组织总mm²", "组织支持人数", "内部总mm²", "内部支持人数", "内部最大患者份额", "内部HHI"], state_rows), ""]
    state_training = states["training"]
    interior_total = state_training.interior_total_area_mm2.sum()
    lines += [f"20状态中 {int(state_training.interior_area_mm2_median.eq(0).sum())} 个状态的患者内部面积中位数为0；"
              f"各状态内部面积top5患者贡献份额中位数为 {_pct(state_training.interior_top5_patient_share.median())}。"
              f"S19占总内部面积 {_pct(_ratio(state_training.loc[state_training.state_id.eq(19), 'interior_total_area_mm2'].sum(), interior_total))}，"
              f"S13与S19合计 {_pct(_ratio(state_training.loc[state_training.state_id.isin([13, 19]), 'interior_total_area_mm2'].sum(), interior_total))}；"
              f"190界面对中 {int(pairs['training'].interface_area_mm2_median.eq(0).sum())} 对的患者界面面积中位数为0。"
              "这些集中现象进一步限制内部／界面比较的可测范围，但不据此删除状态或状态对。", ""]
    combination_rows = []
    for role in role_names:
        for label, frame, prefix, n in (("内部状态", states[role], "interior", 20), ("界面状态对", pairs[role], "interface", 190)):
            support = frame[prefix + "_nonzero_patients"]
            shares = frame[prefix + "_max_patient_share"]
            combination_rows.append([role_names[role], label, n, int((support == 0).sum()), int((support > 0).sum()),
                                     _int(support.min()), _number(support.median(), 1), _int(support.max()),
                                     _pct(shares.median()), _pct(shares.max())])
    lines += [_md_table(["队列", "组合", "全部数", "零支持组合", "非零组合", "人数最小", "人数中位", "人数最大", "最大份额中位", "最大份额最大"], combination_rows), ""]
    pair_rows = []
    for row in pairs["training"].sort_values(["interface_total_area_mm2", "state_a", "state_b"], ascending=[False, True, True]).head(10).itertuples(index=False):
        pair_rows.append([f"S{int(row.state_a)}–S{int(row.state_b)}", _number(row.interface_total_area_mm2),
                          _int(row.interface_nonzero_patients), _pct(row.interface_max_patient_share), _number(row.interface_HHI, 4)])
    lines += ["以下仅以总面积排序展示前10对，方便检查主要界面是否集中；这不是筛选研究状态对，全部190对含零值保留。", "",
              _md_table(["状态对", "界面总mm²", "非零支持人数", "最大患者份额", "HHI"], pair_rows), ""]
    for role in role_names:
        values = joint[role].nonzero_both_patients
        lines += [f"{role_names[role]}的20内部状态×190界面状态对共3800种几何联合支持中，"
                  f"{int((values == 0).sum())}种无人同时具备非零面积，支持人数P10/中位/P90分别为 "
                  f"{_number(np.quantile(values, .1), 1)}/{_number(np.median(values), 1)}/{_number(np.quantile(values, .9), 1)}。"
                  "该上限仍不包含细胞motif Q或结局信息。", ""]
    lines += [f"完整20状态：{_result_link('training_state_summary.tsv', '开发')}、{_result_link('old_reference_state_summary.tsv', '旧参考')}；"
              f"完整190对：{_result_link('training_state_pair_summary.tsv', '开发')}、{_result_link('old_reference_state_pair_summary.tsv', '旧参考')}；"
              f"逐患者和联合非零支持表均在 {_result_link('', '结果目录')}。", "",
              "## 原固定面板在分布中的位置", "",
              "百分位为同角色队列的经验中秩百分位，训练三张只对照开发356；旧参考三张只对照旧参考6。"
              "原面板不是概率抽样，完成普查不追认其代表性。", ""]
    panel_rows = []
    for (patient, role), group in panel.groupby(["patient_id", "role"], sort=True):
        index = group.set_index("metric")
        cell = lambda metric: _pct(index.loc[metric, "value"], 6) + " / P" + _number(index.loc[metric, "midrank_percentile"], 1)
        panel_rows.append([patient, role_names[role], cell("interior_fraction"), cell("support_clearance_upper_fraction"),
                           cell("core_coverage"), cell("multi_same_region_pair_fraction")])
    lines += [_md_table(["原面板患者", "对照队列", "内部 / 百分位", "support上限 / 百分位", "Core / 百分位", "同region对multi / 百分位"], panel_rows), ""]
    original_ids = set(panel.patient_id)
    reference_rows = [[row.patient_id, "原固定面板" if row.patient_id in original_ids else "其余旧参考",
                       _pct(row.interior_fraction), _pct(row.support_clearance_upper_fraction), _pct(row.core_coverage)]
                      for row in patients["old_reference"].sort_values("patient_id").itertuples(index=False)]
    lines += [_md_table(["旧参考患者", "面板关系", "内部", "support上限", "Core"], reference_rows), "",
              "## 既存扰动与角色转移", "",
              "复用原完整物理锚点比较和互斥角色混淆表。共同支持覆盖的分母为原有效支持，标签／角色agreement分母为共同有效支持；"
              "Core保留和原Core同host分母为原Core；条件共同Core-host agreement分母仅为双方均Core。"
              "后三者必须并列，不能用保留下来的小交集掩盖可测集合丢失。固定S语义未重新匹配。", ""]
    perturb_rows = []
    metrics = ("agreement", "coverage", "role_agreement", "core_retention", "same_host_original_core_fraction", "common_core_host_agreement")
    for (kind, variant, role), group in perturb.groupby(["kind", "variant", "role"], sort=True):
        index = group.set_index("metric")
        label = "原固定六张" if role == "all_fixed_six" else "原面板开发3" if role == "training" else "原面板旧参考3"
        perturb_rows.append([kind, variant, label] + [_pct(index.loc[metric, "mean"]) for metric in metrics])
    lines += [_md_table(["类型", "变体", "集合", "标签agreement", "共同支持覆盖", "角色agreement", "原Core保留", "原Core同host", "共同Core条件host"], perturb_rows), "",
              "内部／界面到无效、outer、multi、内部、界面的转移完整保存；基线某角色为零时该比率为NA，"
              "患者等权均值仅使用有效分母，并显式给出缺失人数。下表展示原固定六张，各角色分层表另存。", ""]
    transfer_rows = []
    for (kind, variant, origin), group in transfers[transfers.role.eq("all_fixed_six")].groupby(["kind", "variant", "from_role"], sort=True):
        index = group.set_index("to_role")
        transfer_rows.append([kind, variant, origin, _int(index.iloc[0]["n"]), _int(index.iloc[0]["missing"])] +
                             [_pct(index.loc[dest, "mean"]) for dest in ("invalid", "outer_other", "multi", "interior", "interface")])
    lines += [_md_table(["类型", "变体", "原角色", "有效分母人数", "零分母人数", "至无效", "至outer", "至multi", "至内部", "至界面"], transfer_rows), "",
              f"来源：{_result_link('perturbation_patient_metrics.tsv', '逐患者指标')}、{_result_link('perturbation_role_transfers.tsv', '逐患者转移')}、"
              f"{_result_link('perturbation_transfer_summary.tsv', '角色分层汇总')}。"
              "这些仍是原六张扰动，不是全356的新平移验证；三种偏移的原未达条件继续保留。", "",
              "## 核验、资源与恢复", ""]
    replay = verification["new356_replay_oracle.json"]
    old = verification["old36_patch_oracle.json"]
    old_actual = all_tasks[all_tasks.geometry_reused.astype(bool)]
    lines += [f"独立核验包括：392任务主键/角色/状态链、四类与两种multi分解整数守恒、内部≤support上限、20/190组合及零/NA、"
              f"逐region/interface与患者汇总一致；原36份全量生产token比较差异 "
              f"{_int(old_actual.old_production_token_differences.sum())}。"
              f"独立闭线段／闭方格oracle检查原{old['tasks']}份的{old['oracle_patches']}个固定patch，以及"
              f"全部{replay['completed']}份新增基线（353开发＋3旧参考）的{replay['oracle_patches']}个固定patch。"
              "有界合成覆盖同对断裂、异对交汇、第三片段、100µm临界、孔洞／外缘、半开查询与跨patch拓扑。"
              "独立源边界oracle只枚举暴露边，不复用主距离实现。", "",
              f"资源采样峰值并发 {resource['sampled_concurrency_peak']} 个进程流；单PID CPU最高 "
              f"{_number(resource['peak_single_PID_CPU_percent'], 2)}%，单PID RSS最高 "
              f"{_number(resource['peak_single_PID_rss_bytes'] / 1024**3, 3)} GiB。监控范围内违规 "
              f"{len(resource['violations'])}；库线程1、affinity≤2逻辑核，原始进程名与Command为python，GPU使用0。"
              "并发按真实资源流时间段计算，不跨sandbox重复PID去重。", "",
              f"已知中断资源流 {resource.get('known_interrupted_count', 0)} 条；终点缺失流仅报告最后实际采样前的峰值和耗时，"
              "不外推到恢复完成。早期元数据/登记探索、初始有界检查、200patch工程benchmark、轻量JSON/标量表读取及首次监控前绘图失败与依赖探查未另记完整资源监控，其峰值及耗时范围为NA，不能称全阶段零遗漏。"
              f"资源审计时仍缺终点或运行中的流 {len(resource.get('completed_resource_summary_missing_or_currently_running', []))} 条，详见 "
              f"{_result_link('verification/resource_audit.json', '资源审计')}。", ""]
    interruptions = sorted(c.RESULT.glob("execution_interruption_*.json"))
    if interruptions:
        interruption_rows = []
        for path in interruptions:
            event = _load(path)
            interruption_rows.append([event.get("recorded_UTC", "NA"), len(event.get("interrupted_tasks", [])),
                                      len(event.get("unfinished_resource_streams", [])), _result_link(path.name)])
        lines += ["发生的进程／会话中断及同配置恢复均保留attempt；完成结果不抹去未完成历史。", "",
                  _md_table(["记录UTC", "中断几何任务", "未完成资源流", "原回执"], interruption_rows), ""]
    attempts = [_load(path) for path in (c.RESULT / "tasks").glob("**/attempt.json")]
    attempt_counts = pd.Series([row.get("status", "unknown") for row in attempts]).value_counts().to_dict()
    lines += ["任务attempt现状：" + "；".join(f"{key}={value}" for key, value in sorted(attempt_counts.items())) + "。"
              "失败／中断未换模型、患者或科学参数救回；未重扫大缓存哈希链。"
              "出图依赖恢复单列记录，见 [执行说明](V16_3B_EXECUTION_NOTES.md) 与 "
              f"{_result_link('figure_render_recovery.json', '绘图恢复记录')}；只对完成的标量表出图，不重新计算几何。"
              f"中断／失败和恢复清单：{_result_link('execution_failures_and_recovery.tsv')}。", "",
              f"核验入口：{_result_link('verification/all392_tables.json', '全任务表核验')}、"
              f"{_result_link('verification/new356_replay_oracle.json', '新增基线独立重放')}、"
              f"{_result_link('verification/summary_reductions.json', '最终汇总核验')}。"
              "精确重放依赖每任务的patch统计、region/interface明细、分块索引和固定首中末patch；不堆积全画布浮点数组。", "",
              "## 对原研究问题的判断与唯一首选下一步", "",
              "原研究要比较同一种细胞空间motif在组织状态内部与界面的机会归一化丰度及OS关联。"
              "本轮测得的只是组织几何面积、患者支持和已存扰动下的位置重现性；面积不是motif Q，非零支持也不等于可估计OS效应。"
              "现证据支持先处理组织角色的测量含义与可测范围，不能仅凭支持门校准或Core面积相加就进入封存确认。", "",
              chosen_decision, "",
              "候选合同应明确：D仍为实际有效观测域，无效位置不新增面积；未来物理细胞图仍不得跨D的无效区域；"
              "组织角色边界独立说明哪些边缘有100µm退让意义。一个无需核／孔径／半径扫描的开发方向是："
              "同实际region对的原界面片段并集作为一个host；仅拓扑封闭且来源为合格patch内background的边界可在组织角色层解除退让，"
              "外连、QC、缺图、ROI／画布截断及来源未决边界保留。重叠处任一保留边界仍约束内部。"
              "拓扑封闭与qualified-background必须同时属于同一条实际暴露边，不能把一个查询位置的两个来源邻域bit同时命中解释成同一边属性。"
              "该方向尚未应用，需另行版本化登记与授权；不会修改观测支持、物理图、region/RAG或100µm尺度。", "",
              "大生物内腔与微小mask孔可能同属拓扑封闭background，现缓存不足以证明两者的病理区别。"
              "若目标坚持距所有真实生物腔缘退让，则需明确这项语义证据缺口；不能把拓扑规则称为病理验证。"
              "若采纳新的状态背景内部定义，其support上限也应使用新版本名称，不能声称突破原数学上限。", "",
              "开发验证仅对照这一个已明确的合同版本：保留356/旧6分层、全部20状态和190状态对、原完整锚点；"
              "比较覆盖、患者支持、集中度及角色／同host保留，保持原生产结果并列，不重新匹配S，不恢复参数搜索。"
              "覆盖增长不自动等于通过；原ARI/匹配/偏移未达条件须单独保留并由后续登记明确处理。", "",
              f"版本明确提案：[tissue_role_contract_v3](../protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_PROPOSAL.md)；"
              f"设计审阅：[V16_3B_CONTRACT_DESIGN_REVIEW.md](V16_3B_CONTRACT_DESIGN_REVIEW.md)。"
              f"对应可执行提示词：[{Path(next_prompt).name}](../{next_prompt})。", "",
              "最终状态：development_candidate.selected=true；selected_G=null仍指最终组织验收未完成；"
              "确认6患者全部WSI持续封存，Freeze A/B=false，细胞/motif/OS未授权。", ""]
    report_text = "\n".join(lines)
    handoff = ["# V16-3B 交付", "", f"交付时间：{c.now()}。392/392任务与针对性独立核验完成。", "",
               "唯一候选 mean-only / within-WSI PCA32 / G20 / full seed11 保持；原356开发和旧参考6严格分表，确认6患者全部WSI封存。", "",
               f"开发患者等权内部 {_pct(interior_dist['mean'])}，support内部上限 {_pct(upper_dist['mean'])}；"
               f"内部零面积 {interior_dist['zero']}/356，同region对片段multi {_pct(fragment_dist['mean'])}。"
               "上述均为事后描述，不替代原V16-3登记条件。", "", chosen_decision, "",
               "## 交付入口", "",
               "- [完整可测性报告](V16_3B_MEASURABILITY_REPORT.md)。",
               "- [工作单](../protocol/V16_3B_EXECUTION_WORK_ORDER.md)、[真实登记](../protocol/registrations/v16_3b_measurability_v1.yaml)。",
               f"- {_result_link('census_summary.json', '队列汇总')}、{_result_link('all_task_measurability.tsv', '392任务结果')}。",
               f"- {_result_link('figures/v16_3b_development_measurability.svg', '科学图SVG')}、{_result_link('figures/v16_3b_development_measurability.png', 'PNG')}；356开发患者，旧参考6单列。",
               f"- {_result_link('training_patient_measurability.tsv', '开发逐患者')}、{_result_link('old_reference_patient_measurability.tsv', '旧参考逐患者')}。",
               f"- {_result_link('training_state_summary.tsv', '20状态')}、{_result_link('training_state_pair_summary.tsv', '190状态对')}；旧参考同名独立分表。",
               f"- {_result_link('training_boundary_sources.tsv', '边界来源')}、{_result_link('training_multi_sources.tsv', 'multi来源')}、{_result_link('perturbation_role_transfers.tsv', '既存扰动转移')}。",
               f"- {_result_link('verification/all392_tables.json', '全部表核验')}、{_result_link('verification/new356_replay_oracle.json', '新增基线oracle')}、{_result_link('verification/summary_reductions.json', '汇总核验')}、{_result_link('verification/resource_audit.json', '资源审计')}。",
               "- 新模块 `src/contextmotifsurv_v16/v16_3b/`；独立核验 `scripts/v16_3b_verify.py`；源缓存和重放索引均位于新namespace。", "",
               "原登记、报告、回执、数组及生产几何保持只读。原支持72门、ARI、匹配与偏移未达条件保持；"
               "支持校准结果和本轮几何分解不是正式通过。资源中断attempt及早期未完整监控范围如实保留。", "",
               "## 首选后续与停止边界", "",
               f"[{Path(next_prompt).name}](../{next_prompt}) 给出唯一首选合同修订开发验证任务。当前仅提案，未生成或启用替代host。"
               "同region对片段合并只解除一类multi，不能解决原support内孔导致的内部上限。必须分清观测域、物理图不可跨域与组织角色边界。", "",
               "不进入V16-4、细胞、motif、O/Q/F、null、OS或Freeze A/B；最终组织验收仍未完成。", ""]
    prompt_path = c.ROOT / next_prompt
    if not prompt_path.is_file():
        raise FileNotFoundError("final delivery needs its concrete next-step prompt: " + str(prompt_path))
    report_path = c.ROOT / "reports/V16_3B_MEASURABILITY_REPORT.md"
    handoff_path = c.ROOT / "reports/V16_3B_HANDOFF.md"
    report_path.write_text(report_text)
    handoff_path.write_text("\n".join(handoff))
    return {"report": str(report_path), "handoff": str(handoff_path), "written_UTC": c.now(),
            "tasks": 392, "production_geometry_modified": False, "next_step_executed": False}
