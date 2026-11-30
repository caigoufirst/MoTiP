"""Render fixed diagnostic tables and a complete report; no scientific fitting."""
from diagnose import *
sys.path.append('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922/vendor')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DISPLAY = ROOT / 'results/diagnosis_20261009'
JOINT = ['T_PTE_JOINT', 'CT_PTE_JOINT']
COLORS = {'T': '#246b8e', 'CT': '#c26936'}
EV = {'development': '患者', 'source': '来源'}

def read_table(name):
    return pd.read_csv(OUT/(name+'.tsv'), sep='\t')

def table(headers, rows):
    return '\n| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str, row))+' |\n' for row in rows)+'\n'

def fmt(x, digits=6, signed=False):
    if not np.isfinite(x):
        return 'NA'
    return format(x, ('+' if signed else '')+'.'+str(digits)+'f')

def link(label, name):
    return f'[{label}]({DISPLAY/name})'

def emit(fig, stem, bottom=.07):
    fig.tight_layout(rect=(0, bottom, 1, .96))
    for suffix in ['pdf', 'svg', 'png']:
        fig.savefig(OUT/(stem+'.'+suffix), dpi=160, bbox_inches='tight')
    plt.close(fig)

def main():
    verification = jread(OUT/'verification.json')
    assert verification['status'] == 'passed' and verification['new_model_fits'] == 0
    a = read_table('all_procedure_summary')
    s = read_table('selection_transfer_by_fold')
    b = read_table('block_information_summary')
    bf = read_table('block_information_by_fold')
    cf = read_table('fusion_coefficients_by_fold')
    cs = read_table('fusion_coefficient_summary')
    groups = read_table('group_errors')
    pairs = read_table('source_pair_decomposition')
    repeats = read_table('recomputed_repeat_metrics')
    cov = read_table('patient_coverage_groups')
    perf = tsv(ROOT/'results/performance.tsv')
    cumulative = tsv(ROOT/'results/cumulative_cindex.tsv')
    registration = tsv(ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv').fillna('')
    save('original_cindex_89', cumulative)
    save('original_paired_deltas', tsv(ROOT/'results/paired_deltas.tsv'))
    save('original_performance_89', perf)
    aggregate = []
    for (branch, ev, mode), q in s.groupby(['branch', 'evaluation', 'mode'], sort=True):
        pos = q.inner_delta_C > 1e-10
        on = q.selected != 'OFF'
        aggregate.append(dict(branch=branch, evaluation=ev, mode=mode, fits=len(q), OFF=int((~on).sum()),
            selected_10=int((q.selected == '10.0').sum()), inner_mean=q.inner_delta_C.mean(),
            outer_fold_mean=q.outer_delta_C.mean(), inner_positive=int(pos.sum()),
            inner_positive_outer_nonpositive=int((pos & (q.outer_delta_C <= 1e-10)).sum()),
            ON_correction_ratio_median=q.loc[on, 'correction_vs_backbone_sd'].median()))
    agg = save('transfer_by_branch_and_mode', aggregate)

    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    stage_colors = {'PT1': '#287a94', 'PT2': '#ae6542', 'PT3': '#74609b'}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    for row, ev in enumerate(['development', 'source']):
        for col, branch in enumerate(['T', 'CT']):
            ax = axes[row, col]
            q = a[(a.branch == branch) & (a.evaluation == ev)]
            for stage in ['PT1', 'PT2', 'PT3']:
                for mode, marker in [('OFF_OR_ON', 'o'), ('ON', '^')]:
                    x = q[(q.stage == stage) & (q.selection_mode == mode)]
                    ax.scatter(x.inner_gain_mean, x.outer_fold_gain_mean, s=28, marker=marker,
                               color=stage_colors[stage], alpha=.75, edgecolor='white', linewidth=.3)
            for suffix, offset in [('', (6, -15)), ('_ON', (6, 8))]:
                r = q[q.model == branch+'_PTE_JOINT'+suffix].iloc[0]
                ax.annotate('JOINT'+(' ON' if suffix else ''), (r.inner_gain_mean, r.outer_fold_gain_mean),
                            xytext=offset, textcoords='offset points', fontsize=8,
                            arrowprops={'arrowstyle': '-', 'color': '#888', 'lw': .5})
            ax.axhline(0, color='#555', lw=.8)
            ax.axvline(0, color='#bbb', lw=.7)
            ax.set_title(('Patient' if row == 0 else 'Source')+' | '+branch+' | 42 procedures')
            ax.set_xlabel('Selected inner mean C gain vs OFF')
            ax.set_ylabel('Held-out fold mean C gain')
            ax.grid(alpha=.13)
    handles = [Patch(color=c, label=k) for k, c in stage_colors.items()]
    handles += [Line2D([], [], ls='', marker=m, color='#555', label=k) for k, m in [('MAIN (OFF allowed)', 'o'), ('ON only', '^')]]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .036), ncol=5, frameon=False)
    fig.suptitle('Inner-to-outer transfer: all 84 registered procedures', fontsize=13)
    fig.text(.02, .006, 'Post-hoc descriptive. Points and folds are dependent. Fold means are not the primary pooled C estimates.', fontsize=8)
    emit(fig, 'inner_outer_transfer', bottom=.1)

    block_order = list(dict.fromkeys(b.block))
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 11.5))
    for ax, ev in zip(axes, ['development', 'source']):
        values = []
        for block in block_order:
            line = []
            for branch in ['T', 'CT']:
                r = b[(b.branch == branch) & (b.evaluation == ev) & (b.block == block)].iloc[0]
                line += [r.train_backbone_Spearman_median, r.outer_backbone_Spearman_median]
            values.append(line)
        values = np.asarray(values)
        cmap = plt.get_cmap('RdBu_r').copy()
        cmap.set_bad('#dddddd')
        im = ax.imshow(np.ma.masked_invalid(values), aspect='auto', vmin=-1, vmax=1, cmap=cmap)
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, f'{v:.2f}' if np.isfinite(v) else 'NA', ha='center', va='center', fontsize=7,
                    color='white' if abs(v) > .7 else '#222')
        ax.set_yticks(range(len(block_order)), block_order, fontsize=8)
        ax.set_xticks(range(4), ['T train\nOOF', 'T outer', 'CT train\nOOF', 'CT outer'], fontsize=8)
        ax.set_title('Patient folds' if ev == 'development' else 'Source folds')
    fig.suptitle('Tissue-block risk versus the original backbone', fontsize=13)
    fig.text(.02, .012, 'Training risks are legal child OOF. Outer risks are held out. Constant risks remain NA; native ECOTYPE indicators are retained.', fontsize=8)
    # Explicit spacing avoids tight_layout interfering with the shared color bar.
    fig.subplots_adjust(left=.18, right=.98, top=.93, bottom=.19, wspace=.78)
    color_axis = fig.add_axes([.30, .085, .48, .022])
    fig.colorbar(im, cax=color_axis, orientation='horizontal', label='Median signed Spearman correlation')
    for suffix in ['pdf', 'svg', 'png']:
        fig.savefig(OUT/('block_backbone_correlation.'+suffix), dpi=160, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.8), sharey=True)
    for row, ev in enumerate(['development', 'source']):
        for col, (field, title) in enumerate([('D_area_mm2', 'Actual D area'), ('windows', 'Nonempty windows'), ('coverage_q50', 'Median window coverage')]):
            ax = axes[row, col]
            for k, model in enumerate(JOINT):
                q = groups[(groups.model == model) & (groups.evaluation == ev) & (groups.dimension == field)].set_index('group').loc[['Q1', 'Q2', 'Q3', 'Q4']]
                ax.bar(np.arange(4)+(k-.5)*.34, q.pooled_delta_C_contribution, width=.32, color=COLORS[model.split('_')[0]])
            ax.set_xticks(range(4), ['Q1\nn=87', 'Q2\nn=86', 'Q3\nn=86', 'Q4\nn=86'])
            ax.axhline(0, color='#555', lw=.8)
            ax.set_title(('Patient' if row == 0 else 'Source')+' | '+title)
            ax.grid(axis='y', alpha=.15)
            if col == 0:
                ax.set_ylabel('Contribution to pooled C gain')
    fig.suptitle('Fixed JOINT: contributions across outcome-blind coverage quartiles', fontsize=13)
    fig.legend(handles=[Patch(color=COLORS[b], label=b+' JOINT') for b in ['T', 'CT']], loc='lower center', bbox_to_anchor=(.5, .047), ncol=2, frameon=False)
    fig.text(.02, .005, 'Pairs are assigned by the earlier event patient. Q1-Q4 contributions sum to the primary pooled gain.\nPost-hoc descriptive; contribution involves both patients in a pair and is not a causal group effect. No patients were removed.', fontsize=8)
    emit(fig, 'joint_coverage_contributions', bottom=.12)

    source_info = groups[(groups.model == JOINT[0]) & (groups.evaluation == 'source') & (groups.dimension == 'source_id')].sort_values('group')
    labels = [f'{r.group}  n={int(r.patients)}, e={int(r.events)}' for r in source_info.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 8.8), sharey=True)
    for ax, ev in zip(axes, ['development', 'source']):
        for k, model in enumerate(JOINT):
            q = groups[(groups.model == model) & (groups.evaluation == ev) & (groups.dimension == 'source_id')].set_index('group').loc[source_info.group]
            ax.barh(np.arange(len(q))+(k-.5)*.34, q.pooled_delta_C_contribution, height=.32, color=COLORS[model.split('_')[0]])
        ax.axvline(0, color='#555', lw=.8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_xlabel('Event-origin contribution to pooled C gain')
        ax.set_title('Patient repeats: mean' if ev == 'development' else 'Source-held-out OOF')
        ax.grid(axis='x', alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle('Fixed JOINT: all 21 sources retained', fontsize=13)
    fig.legend(handles=[Patch(color=COLORS[b], label=b+' JOINT') for b in ['T', 'CT']], loc='lower center', bbox_to_anchor=(.5, .044), ncol=2, frameon=False)
    fig.text(.02, .005, 'e = all OS events. Sources with no comparable earlier event have zero assigned C contribution, not necessarily zero prediction error.\nBars include comparisons with other sources. They do not measure a causal source effect.', fontsize=8)
    emit(fig, 'joint_source_contributions', bottom=.11)

    order = ['CTRL', 'H', 'G', 'ROLE_MT_R', 'ROLE_MT_D', 'ROLE_MT_SPACE']
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.5), sharey=True)
    for row, ev in enumerate(['development', 'source']):
        for col, branch in enumerate(['T', 'CT']):
            ax = axes[row, col]
            q = cf[(cf.model == branch+'_PTE_JOINT') & (cf.evaluation == ev) & (cf.selected != 'OFF')]
            for j, block in enumerate(order):
                values = q[q.block == block].sort_values('slot').coefficient.to_numpy()
                ax.scatter(values, j+np.linspace(-.15, .15, len(values)), s=24, color=COLORS[branch], alpha=.75)
            ar = a[(a.model == branch+'_PTE_JOINT') & (a.evaluation == ev)].iloc[0]
            ax.axvline(0, color='#555', lw=.8)
            ax.set_yticks(range(len(order)), order, fontsize=8)
            ax.set_xlabel('Coefficient per training OOF SD')
            ax.set_title(f"{branch} | {'Patient' if row == 0 else 'Source'} | OFF {int(ar.OFF_count)}/{int(ar.folds)}")
            ax.grid(axis='x', alpha=.15)
    axes[0, 0].invert_yaxis()
    fig.suptitle('Fixed JOINT: coefficients in folds selecting ON', fontsize=13)
    fig.text(.02, .015, 'Each point is one originally selected fold; OFF zero coefficients are omitted and counted in titles.\nSigns refer to conditional generated-risk corrections, not biological effects or aligned PCA/module axes.', fontsize=8)
    emit(fig, 'joint_fusion_coefficients', bottom=.095)

    lines = [
        '**PT0–PT3 固定范围诊断交付｜2026-10-09**\n',
        '诊断已完成。现有证据支持继续保留 M0_REG_ON / M1_AREA_LOCAL_ON 作为组织-only / 临床＋组织基座，同时保留两个历史高点；没有一个新增流程达到原稳定增益标准。以提高 C-index 为目的，目前不建议直接投入完整 PT4，也不继续扩大 PT1–PT3 搜索。\n',
        '本次在原结果已知后登记并执行，仅为描述性诊断：345 名患者、134 个 OS 事件、原 25 个患者折和 5 个来源折、84 个新流程及 5 个参照全部保留。没有重新训练、修改候选、改变患者或划分，也没有访问细胞资产。数据存于 data1 的本轮独立目录。\n',
        '登记见 '+f'[固定诊断范围]({ROOT/"protocol/diagnosis_20261009.md"})'+'；原 PT0–PT3 报告、FINAL_STATUS、代码和缓存均保持不变。\n',
        '**原性能与判断口径。** 患者 C 是五次重复中各自 pooled Uno C 的均值；来源 C 是全部来源 OOF 的一次 pooled Uno C，均为 730 日。下面的固定锚点未依据本次外层成绩重选。\n'
    ]
    anchor_names = ['M0_REG_ON', 'T_A_D500', 'M1_AREA_LOCAL_ON', 'CT_WEAK_LOCAL_ON', 'P0', 'T_PTE_JOINT', 'T_PTE_JOINT_ON', 'CT_PTE_JOINT', 'CT_PTE_JOINT_ON']
    anchor_rows = []
    for model in anchor_names:
        q = perf[perf.model == model].set_index('evaluation')
        anchor_rows.append([model, fmt(q.loc['development', 'C']), fmt(q.loc['source', 'C'])])
    lines.append(table(['固定锚点', '患者 C', '来源 C'], anchor_rows))
    joint_summary = a[a.model.isin(JOINT)]
    jr = []
    for model in JOINT:
        for ev in ['development', 'source']:
            q = joint_summary[(joint_summary.model == model) & (joint_summary.evaluation == ev)].iloc[0]
            err = repeats[(repeats.model == model) & (repeats.evaluation == ev)]
            jr.append([model, EV[ev], fmt(q.paired_pooled_delta_C, signed=True),
                f'[{fmt(q.paired_CI_low)}, {fmt(q.paired_CI_high)}]',
                f'{int(q.positive_repeats)}/5' if ev == 'development' else '单次来源评价',
                fmt(err.delta_Brier_730.mean(), signed=True), fmt(err.delta_IBS.mean(), signed=True), '否'])
    lines.append(table(['JOINT', '评价', '配对 ΔC', '原 95% CI', '正增益重复', 'ΔBrier730', 'ΔIBS', '稳定增益'], jr))
    lines.append('ΔC 为新流程减原基座，越大越好；ΔBrier/ΔIBS 越小越好。稳定性仍要求患者与来源的配对区间下界均大于 0、患者至少 4/5 重复改善、两类评价 Brier/IBS 均可测且不劣。84 个新流程相对对应基座的患者和来源比较，区间下界均未大于 0，联合稳定增益为 0/84。原配对 bootstrap 区间未作诊断多重比较校正，不能用点估计排序替代这些门槛。\n')

    lines.append('**内层收益未稳定传到外层。** 下表 MAIN 包含 OFF 选择，ON 为原登记的强制新增分支版本。计数覆盖所有登记流程，MAIN 与 ON 共用拟合、不同流程共用折，不能视为独立试验。内层选择本身带有优势，下面的均值差也受训练样本量、测试组成和评分汇总方法影响，不能直接称为纯过拟合量。\n')
    rows = []
    for q in agg.itertuples():
        rows.append([q.branch, EV[q.evaluation], q.mode.upper(), q.fits, f'{q.OFF}/{q.fits}',
                     fmt(q.inner_mean, signed=True), fmt(q.outer_fold_mean, signed=True),
                     f'{q.inner_positive_outer_nonpositive}/{q.inner_positive}'])
    lines.append(table(['分支', '评价', '版本', '流程×折', 'OFF', '内层平均 ΔC', '外层折内平均 ΔC', '内层正而外层不正'], rows))
    lines.append('组织-only MAIN 的患者诊断中，306 个内层正增益选择有 169 个未转成外层正增益；临床＋组织为 270 个中 169 个。来源诊断分别为 63 个中 47 个、78 个中 52 个。这些是重复使用既定折的描述计数，不是新的显著性检验。\n')
    lines.append('CT JOINT 是汇总口径的重要例子：来源内层平均 ΔC 为 +0.004051，外层折内平均为 +0.001609，但原定 pooled ΔC 为 −0.003381。折内 C 的均值不包含相同的一组跨折比较对，且权重不同；不能据折均值宣称来源验证改善。图见 '+link('全部流程内外层转移', 'inner_outer_transfer.pdf')+'。\n')

    lines.append('**新增信号多为弱或不稳定，不能一概归因于基座冗余。** 以下是六个固定 JOINT 块的诊断；生成器独立外层 C 为折内 C 的中位数，仅评价该已拟合块的风险，不是新模型候选，也不等于增量价值。\n')
    rows = []
    for block in order:
        q = b[(b.block == block) & (b.evaluation == 'development')].set_index('branch')
        z = b[(b.block == block) & (b.evaluation == 'source')].set_index('branch')
        rows.append([block, fmt(q.loc['T', 'train_backbone_Spearman_median'], 3), fmt(q.loc['CT', 'train_backbone_Spearman_median'], 3),
                     fmt(q.loc['T', 'generator_inner_C_median'], 3), fmt(q.loc['T', 'generator_outer_C_median'], 3),
                     fmt(z.loc['T', 'generator_inner_C_median'], 3), fmt(z.loc['T', 'generator_outer_C_median'], 3)])
    lines.append(table(['块', '患者训练 OOF ρ/T基座', 'ρ/CT基座', '患者内层 C', '患者外折 C', '来源内层 C', '来源外折 C'], rows))
    lines.append('26 种块的“逐块训练 OOF Spearman 中位数”范围：患者 T 为 0.053～0.469、CT 为 −0.008～0.241；来源 T 为 0.053～0.477、CT 为 −0.068～0.108。新增风险并非普遍高度复制基座。块间仍存在重叠，例如患者训练 OOF 的 CTRL–G 中位相关为 0.728，ROLE_MT_R–ROLE_MT_SPACE 为 0.693，但不足以单独解释全部负结果。\n')
    lines.append('密度块的独立外层表现普遍接近随机排序；ROLE_MT_D 的患者折中位 C 为 0.490、来源为 0.502。ROLE_MT_SPACE 在患者/来源内层为 0.559/0.554，外层为 0.526/0.511，显示内外层落差。弱独立信号不排除条件增量，但与最终没有稳定增益一致。'+link('全部块相关性图', 'block_backbone_correlation.pdf')+'与'+link('全部逐块信息', 'block_information_summary.tsv')+'均保留 Null 和退化项。\n')
    unique = bf.drop_duplicates(['slot', 'block'])
    assert len(unique) == 780 and int(unique.degenerate.sum()) == 12
    assert not unique[unique.block.str.endswith('_D')].degenerate.any()
    lines.append('表示检查未发现密度块因支持不足而全部退化。780 个外层块生成器中有 12 个完全退化，均为既有 Null 的 R/SPACE；D 块退化为 0。30 个 ECOTYPE one-hot 生成器是规定的指示编码，不能混算成缺失测量退化。固定支持筛选与最多 4 维 PCA 保持原样；本诊断无法判断未压缩信息是否更有用。\n')

    lines.append('**融合依赖折，尤其临床＋组织经常关闭或强收缩。** JOINT 在患者 25 折中，T 选择 OFF 11 次，CT 15 次；其 ON 版本选择最强惩罚 10 的次数分别为 18/25、20/25。在 MAIN 选 ON 的折里，新增修正的训练 OOF 标准差相对基座的中位比例为 T 18.6%、CT 2.65%。这描述原算法的选择，不能把它解释为放松惩罚就会提高 C。\n')
    lines.append('患者 CT JOINT 的 10 个 ON 折里，H 系数为 5 正/5 负，R 为 5 正/5 负，SPACE 为 4 正/6 负；T 的 14 个 ON 折里，SPACE 为 6 正/8 负。另有稳定负号，例如 T 的 CTRL 为 0 正/14 负。系数是已有基座条件下每单位生成器 OOF SD 的修正，不能据此解释组织成分的生物学正负作用；也没有跨折对齐 PCA 轴。见 '+link('固定 JOINT 系数图', 'joint_fusion_coefficients.pdf')+'及'+link('全部系数摘要', 'fusion_coefficient_summary.tsv')+'。\n')

    lines.append('**来源与覆盖条件下的错误不是一个可直接删样本修复的问题。** 来源共有 21 个 TSS；最大两组 BR/VQ 为 107/65 人，小组中存在只有 1 人或无可比事件者。组内 C 无比较对时保留 NA，不合并、不剔除。原 pooled C 的患者比较权重约 81.17% 来自跨 TSS 对，来源评价约 80.89%。\n')
    rows = []
    for model in JOINT:
        for ev in ['development', 'source']:
            q = pairs[(pairs.model == model) & (pairs.evaluation == ev)].set_index('pair_type')
            rows.append([model, EV[ev], fmt(q.loc['within_TSS', 'pooled_delta_C_contribution'], signed=True),
                         fmt(q.loc['cross_TSS', 'pooled_delta_C_contribution'], signed=True)])
    lines.append(table(['流程', '评价', '同 TSS 对 ΔC 贡献', '跨 TSS 对 ΔC 贡献'], rows))
    lines.append('CT JOINT 的来源损失中，同 TSS 对贡献 −0.002461，跨 TSS 对贡献 −0.000920，不能全部归于跨来源排序或校准。按较早事件所在来源归属，BR/CG 的 ΔC 贡献为 −0.012433/−0.009989，CD/D7 为 +0.007806/+0.007362，存在明显抵消。这里的贡献同时依赖比较对的两名患者，甚至某组自身预测未改变时也可能非零；它不是来源的因果效应。'+link('全部来源图', 'joint_source_contributions.pdf')+'保留所有 21 组。\n')
    bins = jread(OUT/'coverage_bins.json')
    lines.append(table(['覆盖维度', 'Q1/Q2 分界', 'Q2/Q3 分界', 'Q3/Q4 分界'],
                       [[q['field'], *[fmt(x, 6) for x in q['cuts']]] for q in bins]))
    lines.append('分位点只使用既有组织测量，未查看结局；等于分界值归较低组，四组人数为 87/86/86/86。D_area 是真实 D 面积，coverage_q50 是患者非空 448 μm 窗内真实 D 面积占整窗面积比例的中位数；未更换比例或密度分母，未去除低覆盖窗。\n')
    rows = []
    for model in JOINT:
        for ev in ['development', 'source']:
            q = groups[(groups.model == model) & (groups.evaluation == ev) & (groups.dimension == 'D_area_mm2')].set_index('group')
            rows.append([model, EV[ev], *[fmt(q.loc['Q'+str(k), 'delta_Brier_730'], signed=True) for k in range(1, 5)]])
    lines.append(table(['流程', '评价', 'D面积Q1 ΔBrier', 'Q2', 'Q3', 'Q4'], rows))
    lines.append('CT JOINT 的来源 Brier 恶化在最小 D 面积组更明显（+0.011099），但中位窗口覆盖的最低组是 −0.000344，第二组反而 +0.009353，未呈一致的低覆盖梯度。T JOINT 的患者 C 损失按事件来源归属主要落在 coverage_q50 最高组（−0.005684），也不支持直接删除低覆盖患者。所有来源和覆盖维度的 C、Brier、IBS 及贡献均见 '+link('完整分组误差表', 'group_errors.tsv')+'；'+link('固定 JOINT 覆盖贡献图', 'joint_coverage_contributions.pdf')+'用于查看方向抵消。面积、来源及事件组成相互关联，本分析未估计独立因果效应。\n')

    lines.append('**后续处置。** 本轮诊断到此封存，保留所有负结果和两个历史高点，不新增 lambda、模块数、覆盖阈值、分组删样本或外层导向候选。当前以提升 C-index 为目标，没有足够依据直接投入完整 PT4。若研究目标明确转向严格训练范围内的表示验证，可另行规划 PT4 的合法单节点正确性核验与固定五折资源测量，再评估成本；固定比较仍为原基座对原 JOINT。这不构成预期性能改善，也未启动该计算。\n')
    lines.append('诊断不能证明生态表示无生物学价值，也不能排除其他未测试原因。共享历史组织表示的限制仍在；当前结果属于原队列的开发验证，不能代替严格表示重建或独立外部验证。\n')

    lines.append('**完整性与可复核产物。** 184230 行 OOF、89 个流程的 534 组重复级指标全部复现，最大数值差为 '+f"{verification['max_absolute_errors']['original_primary_metrics_reproduced']:.2e}"+'。1260 个完整融合过程、2520 条 MAIN/ON 折选择、780 个外层生成器均已核验；子折 OOF 重建误差为 0，全部原选定生存预测与 OOF 完全相同。原参照 OFF 回放误差上界为 2.11×10⁻¹⁵。所有分组 ΔC 贡献求和复现 pooled 差，9,176 个被核对输入身份保持。拟合调用 0、PT4 启动 0。\n')
    lines.append('相关性分析仅使用合法子折 OOF 及外层预测；训练基座 logH 从已存 training_eta−Z·gamma 还原，并跨全部惩罚核对一致。诊断全程单进程绑定 CPU 32、库线程 1、THP 关闭、GPU 0，未干预其他窗口。见 '+link('核验回执', 'verification.json')+'及'+link('输入身份清单', 'input_identity_manifest.json')+'。\n')
    products = [
        ('全部 84 流程诊断摘要', 'all_procedure_summary.tsv'), ('89 流程原始累计 C', 'original_cindex_89.tsv'),
        ('原全部配对差与稳定性', 'original_paired_deltas.tsv'), ('每个原外折选参及收益转移', 'selection_transfer_by_fold.tsv'),
        ('逐块支持、PCA 秩、OOF 相关与漂移', 'block_information_by_fold.tsv'), ('全部块间风险相关', 'interblock_risk_correlations.tsv'),
        ('逐折融合系数', 'fusion_coefficients_by_fold.tsv'), ('全部来源/覆盖分组误差', 'group_errors.tsv'),
        ('同/跨来源对分解', 'source_pair_decomposition.tsv'), ('固定患者覆盖组', 'patient_coverage_groups.tsv'),
        ('列含义及计算口径', 'DATA_DICTIONARY.md')]
    lines.append('\n'+''.join('- '+link(label, name)+'\n' for label, name in products)+'\n')
    lines.append('**全部 84 个新流程，保留负结果。** 下表按原登记顺序列出。Δ 为相对对应 T/CT 基座；括号内是原配对 95% CI；所有稳定性结论均为“否”。Brier/IBS 门槛及原所有预定参照比较见上方全量表。\n')
    full_rows = []
    for r in registration[registration.role == 'new_procedure'].itertuples():
        q = a[a.model == r.model_id].set_index('evaluation')
        d, z = q.loc['development'], q.loc['source']
        interval = lambda v: f'{v.paired_pooled_delta_C:+.5f} [{v.paired_CI_low:+.5f}, {v.paired_CI_high:+.5f}]'
        full_rows.append([r.model_id, r.stage, fmt(d.patient_or_source_pooled_C, 5), interval(d),
                          fmt(z.patient_or_source_pooled_C, 5), interval(z), f'{int(d.positive_repeats)}/5', '否'])
    lines.append(table(['流程', '批次', '患者C', '配对Δ [CI]', '来源C', '配对Δ [CI]', '患者正增益重复', '稳定'], full_rows))
    (OUT/'DIAGNOSIS_REPORT.md').write_text('\n'.join(lines))
    dictionary = '''**诊断数据字典**

本目录是原外层结果已知后执行的固定范围描述性分析，不是新验证。所有诊断表的 development 指原患者 5×5 划分，source 指原 5 个来源组折构成的一次 pooled 评价。T 为组织-only，CT 为临床＋组织。每个原完整过程同时产生 MAIN（允许 OFF）与 ON 两个登记流程；不能将二者当独立实验。

- `original_*`：原交付表的副本，未修改原文件。`original_paired_deltas` 包含全部预定参照，非仅基座。
- `all_procedure_summary`：84×2 行。`patient_or_source_pooled_C`、`paired_pooled_delta_C`、CI、正增益重复、误差门槛和 stable_gain 为原主结果。`outer_fold_gain_mean` 是折内 C 差的均值，口径不同，不用于取代 pooled C。`inner_outer_gain_Spearman` 只描述既定折，不提供独立样本显著性。
- `selection_transfer_by_fold`：2520 行；每条是原模型、原外折、原选择。`inner_delta_C` 是原选定候选的三内折均值减 OFF；`ON_best_inner_delta_C` 是原 ON 选择的均值减 OFF，没有看外层后重选。`outer_delta_*` 来自原 OOF。`correction_vs_backbone_sd` 是 std(Z gamma) / std(基座训练 OOF logH)；OFF 修正为零。
- `block_information_by_fold`：1560 行，26 个块×30 外折×2 基座分支。生成器本身跨分支复用，共 780 个；与基座的相关性因分支不同。`train_*` 只使用已保存并独立重建的合法子折 OOF。`outer_*` 只使用外层 held-out 行。`generator_inner_C` 为原生成器选参均值，`generator_outer_C` 为其已选生成器的外层折内 C，仅作诊断。`rank` 是原 PCA 实际秩，`support_deleted_columns` 记录原训练支持过滤，`retained_columns` 是原 PCA 前保留列数。`validation_z_*` 使用原训练 OOF 均值和 SD，无外层重标准化。绝对 z>3 只描述尾部，未据此排除样本。
- `measurement_only` 为原通用字段。`native_indicator_block` 区分方案规定的 ECOTYPE one-hot；`measurement_indicator_only` 排除此原生指示块。全部退化保留，常数向量相关性为 NA；NA 不等于零相关。
- `interblock_risk_correlations`：仅原流程中共同存在的块对，按外折去重，训练 OOF 与外层相关分别记录。跨分支不重复计数；未生成新的块组合。
- `fusion_coefficients_*`：每单位该块训练 OOF 风险 SD 的原系数。OFF 或退化块系数为零。符号计数仅对选 ON 且活跃的块；绝对值≤1e−10记零。`minority_sign_fraction` 为两种非零符号中较少者所占比例。不能解释为原始组织特征或模块的生物学效应。
- `group_errors_by_repeat`：每个原重复、模型、固定来源/覆盖组的指标。`group_errors` 是患者五重复的等权均值，来源只有一个重复；不先平均预测再评分。P0 在分组诊断中相对 M1，两个基座各相对自身，其余按分支相对原基座。
- `C_within_group` 仅在组内比较；没有可比对权重时为 NA。它不是主来源 C。`within_group_comparable_weight` 是组内 Uno 权重和，`event_origin_comparable_weight` 是较早事件在本组、较晚比较患者可在任一组的权重和。
- `pooled_delta_C_contribution` = sum((A_new−A_ref)[较早事件患者属于本组, 所有比较患者]) / sum(B_all)。对一个分组维度所有组求和必须等于原 pooled ΔC。它涉及两个端点，不能等同本组患者独立获益；无可比早事件时贡献为零，即使该组患者预测或 Brier 有变化。
- `source_pair_decomposition`：固定同 TSS / 跨 TSS 比较对。贡献用全体分母，可加和；此处的 C/reference_C 各自用该类比较对分母。患者均值是逐重复计算后平均，不能用平均权重和平均条件 C 重新相乘来要求完全一致。
- Brier730 为原患者 IPCW 项的等权平均，IBS 是原 12 时间点梯形积分后除时间范围。组内不重拟合删失模型、不修改权重、不删除早删失患者；ΔBrier/ΔIBS 为新减参照，负值更好。
- `patient_coverage_groups` / `coverage_bins.json`：345 人的纯组织测量及固定四分位组，分界等值归较低组。仅为全队列描述性分层，不是训练步骤或新的质量筛选阈值。

图均同时交付 PDF、SVG、PNG。完整程序、输入哈希、检查计数及误差上界记录在 run_registration.json、verification.json 和 delivery_manifest.json。原 source、models、predictions、protocol、FINAL_STATUS 及历史窗口资产未改动；PT4 未启动。
'''
    (OUT/'DATA_DICTIONARY.md').write_text(dictionary)
    assert not FIT_CALLS
    write(OUT/'report_receipt.json', dict(status='rendered', figures=5, image_formats=['pdf', 'svg', 'png'],
        report=str(DISPLAY/'DIAGNOSIS_REPORT.md'), models_reported=84, reference_models_retained=5,
        code_sha256=sha(CODE/'make_report.py'), new_fits=0, PT4_started=False,
        report_sha256=sha(OUT/'DIAGNOSIS_REPORT.md')))
    stamp('REPORT_AND_FIGURES_RENDERED', rows=len(full_rows), figures=5)

if __name__ == '__main__':
    main()
