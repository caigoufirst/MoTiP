"""Z5 self-contained scientific report, data manifest and reproducible entry."""
from common4 import *
from html import escape
def fmt(v,d=4):
    try:return 'NA' if not np.isfinite(float(v)) else f'{float(v):.{d}f}'
    except (TypeError,ValueError):return str(v)
def ci(r,d=4):return fmt(r['estimate'],d)+' ['+fmt(r['lower'],d)+', '+fmt(r['upper'],d)+']'
def metric_ci(r,d=4):return fmt(r['value'],d)+' ['+fmt(r['lower'],d)+', '+fmt(r['upper'],d)+']'
def html_table(headers,values):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in values)+'</tbody></table></div>'
def main():
    from finish_derived import main as derived
    from build_summaries import main as summaries
    from plot_ext5 import main as plots,GROUPS
    from validate_structure_and_package import main as validate,REQUIRED
    derived();summary=summaries();plots();result=validate();models=['CT/CLOSURE_FULL111/slot25','CT/EXT16/slot25','T/CLOSURE_FULL111/slot25','T/EXT16/slot25'];short=['CT/FULL（原主支撑）','CT/EXT16（C02/C03支撑）','T/FULL（敏感性）','T/EXT16（敏感性）'];B=summary['B'];four=summary['four_state'];M1=summary['M1'];m2=summary['M2'];ranges=summary['ranges'];allend={x['endpoint']:x for x in summary['CT_endpoints']};os0=summary['OS_O0'];osall=os0+summary['OS_sensitivity'];lookup={(r.get('scenario','O0'),r['model_identity'],r['metric']):r for r in osall}
    primary=lookup['O0',models[0],'Uno_C730'];brier=lookup['O0',models[0],'Brier730'];calbias=lookup['O0',models[0],'calibration_difference'];harrell=lookup['O0',models[0],'Harrell_C'];biaspp=100*float(calbias['value'])
    proposal=[dict(target='External perturbation validation',status='proposal_only',evidence_identity='table_mapped_CT',proposal=f'Add CT table-mapped B: n=239, D_B={B["estimate"]:.6f}, 97.5% CI [{B["lower"]:.6f},{B["upper"]:.6f}]; preserve two-primary family and tool-comparison scope',source=str(RUN/'results/B_PRIMARY_ESTIMATE.json')),dict(target='CT motif/structure interpretation',status='proposal_only',evidence_identity='clinical_offset_invariant',proposal=f'Add clinical-offset-invariant CT four-state response, n=243, mean I_eta={four["mean_I"]:.9f}, complete CT M1/M2 accounting',source=str(RUN/'CT_FOUR_STATE.tsv')),dict(target='External prediction support',status='proposal_only',evidence_identity='table_recorded_survival',proposal=f'Add all four frozen-model O0/O1/O2/O3 estimates; primary CT/FULL Uno C730={float(primary["value"]):.6f}, Brier={float(brier["value"]):.6f}; retain calibration overprediction {biaspp:.2f} pp',source=str(RUN/'OS_METRICS_O0.tsv')),dict(target='Methods and limits',status='proposal_only',evidence_identity='transparent_EXT5_addendum',proposal='Disclose prior A/T/table access, age-years/stage/month conventions, unknown origin/all-cause definitions, fixed all-alive exclusions, empty common marginal-range subset and absent hospital IDs; do not label source-confirmed validation',source=str(RUN/'TABLE_EVIDENCE_ADMISSION.json'))]
    table(RUN/'PAPER_UPDATE_PROPOSAL.tsv',proposal)
    pending='''EXT5_registered_computations_complete：本轮S/B/O三分支按方案计算并独立验收完成；在Z5停止。
source_semantics_confirmed=false；all_cause_definition_confirmed=false。EXT4严格source-confirmed门的历史pending记录未回改。EXT5在明确的表格映射和记录结局约定下完成，不能冒称这些未知医学定义已核实。
范围外依赖：年龄测量时点、分期体系/版本/c-p-yp、统一随访起点和截止、全因死亡核验、医院ID、医生核验。上述未知不阻塞本轮已完成的患者级计算，不再重复索要字典，不自动新增研究。
实际计算缺失/技术失败见results/CT_TECHNICAL_FAILURES.tsv与results/CT_M1_FAILURES.tsv。完整边际范围共同子集为空，其效应保留NA；不是0效应。
验证累计48/48已用完。后续默认只读复核、复用本次保存预测和账本；新目录不重置额度。不要再次运行探针、零编辑或独立forward脚本。
恢复入口为code/resume_from_table_mapping.py，只读取真实table_mapping准入及检查点，不调用旧resume_from_confirmed_mapping.py，不制造source_confirmed。
'''
    (RUN/'CONTINUE_PENDING.txt').write_text(pending)
    readme=f'''EXT5 table-based continuation; final registered computations at Z5. {now()}
Run: {RUN}
Evidence: S=clinical_offset_invariant; B=table_mapped_CT; O=table_recorded_survival.
No provider-confirmed age timing, AJCC edition/c-p-yp, all-cause adjudication or uniform origin is asserted.

Read-only reproduction/check (no model calls):
V16_CPU_AFFINITY=19 bash {LAUNCHER} <<'PY'
import sys
sys.path.insert(0,{str(RUN/'code')!r})
from check_delivery import main
main()
PY

Checkpoint continuation uses the same launcher and imports resume_from_table_mapping.main. It skips finished stages; new empty run directories cannot reset cumulative budgets. Do not call resume_from_confirmed_mapping.py: this is the distinct transparent EXT5 table-convention addendum.
Full code order: admit_table.py; validate_ct_invariance.py; run_ct_saved.py; analyze_sb.py and os_scenarios.py; independent_check.py; verify_statistics.py; deliver_ext5.py; maintain_ext5_findings.py; seal_ext5.py.
S/B scientific calls are shared, 600 CT originals plus 4865 new nonzero inputs, covering 4866 nonzero logical rows. One nonzero input equals its original. Algebraic tissue exports are explicitly counted separately from predictor queries.
Validation cumulative cap48 = EXT4 inherited16 + engineering clinical probes12 + zero-edit6 + independently saved forward14. All48 now used. Retries0; never rerun validation scripts for a routine package check.
Mapping and O0/O1/O2/O3 patient/time conventions were locked before new CT effects and recorded-patient performance. O0 295 / O1 297; all scenarios127 recorded deaths. Time_days=(recorded_months + fixed shift)*30.4375; shifts0,0,.5,1. O0/O2/O3 use the same people and sampling indices. O1 uses its fixed297 people. No scenario chosen by performance.
Original predictions only for survival metrics. Four frozen slot25 models; tau730, risk730 Uno ordering, S730 Brier input, external censoring KM reestimated each bootstrap; 10000, seed2026102601,95%. B seed2026102202,10000,97.5%, two-primary family; A read only. M1/M2/structural95% descriptive.
CT transforms, scales, PCA, AP coefficients and baselines remain frozen. Finite independent replay and complete scalar ledgers are in results/INDEPENDENT_FORWARD_ACCEPTANCE.json; statistics readback in results/INDEPENDENT_STATISTICS_ACCEPTANCE.json.
Resource: scientific CT8 workers (CPUs24-31); mechanism8 workers (CPUs32-39); OS8 workers (CPUs40-47), at most16 concurrent workers in this execution; each numerical thread1; GPU0. Model runtime launcher unchanged. Reference-only scikit-survival0.28.0 copied from EXT4 vendor_reference; no package install or environment upgrade.
features.pkl.gz, original states, immutable query locks and model paths are reused by hash. datasets/predictions saves all unique full CT responses and per-coordinate ledgers/ranges. datasets/M1 saves all243 CT coordinate/precursor ledgers; four_views are read-only references, not new graph states. datasets/OS saves indices/draws, including NA if undefined, for all16 groups. SOURCE_HASHES.json binds original inputs and protected files; approved findings maintenance is linked to its verified backup and receipt.
No WSI read/encoding, graph rebuild, new mask, new patient, representation/predictor/auxiliary fit or recalibration. The original embedding numeric test failed and its explicit user admission remains in the parent source receipts; no relabeling of that failure as a pass.
RESULTS.html links all tables, sources, four figure groups (PNG/SVG/PDF), audit receipts and the paper update proposal. Manuscript and final paper figures were not edited.
'''
    (RUN/'README_REPRODUCE.txt').write_text(readme)
    script=f'''#!/usr/bin/env bash
set -euo pipefail
V16_CPU_AFFINITY=19 bash {LAUNCHER} <<'PY'
import sys
sys.path.insert(0,{str(RUN/'code')!r})
from resume_from_table_mapping import main
main()
PY
''';(RUN/'RUN_EXT5.sh').write_text(script);(RUN/'RUN_EXT5.sh').chmod(0o755)
    risklabel='在原表临床映射约定下，CT面积效率差达到预定判据。' if B['support'] else '在原表临床映射约定下，CT面积效率差未达到预定判据。'
    strows=[]
    for label,endpoint in [('C02输入转移 Δη','CP02_BC_delta_eta'),('C03输入转移 Δη','CP03_BC_delta_eta'),('同65人同k：C02−C03','C02_minus_C03_common_k_delta_eta'),('C02母图目标 Δη','G_C02_BC_CP/target_delta_eta'),('C02目标−匹配边','C02_target_minus_matched_delta_eta'),('PCC开边 Δη','G_TRI_PCC_OPEN_delta_eta'),('PCP开边 Δη','G_TRI_PCP_OPEN_delta_eta'),('PPP开边 Δη','G_TRI_PPP_OPEN_delta_eta'),('四状态 Iη','four_state_I_eta')]:
        r=allend[endpoint];strows.append([label,int(float(r['n'])),ci(r,6),'低支持描述' if int(float(r['n']))<20 else '95%患者区间，结构次终点'])
    ostable=[]
    for model,label in zip(models,short):ostable.append([label,295,127,metric_ci(lookup['O0',model,'Uno_C730']),metric_ci(lookup['O0',model,'Brier730']),metric_ci(lookup['O0',model,'Harrell_C']),metric_ci(lookup['O0',model,'calibration_difference'])])
    sensitivity=[]
    for scenario in ['O0','O1','O2','O3']:
        for model,label in zip(models,short):
            r=lookup[scenario,model,'Uno_C730'];sensitivity.append([scenario,label,int(float(r['n'])),metric_ci(r),metric_ci(lookup[scenario,model,'Brier730']),metric_ci(lookup[scenario,model,'Harrell_C']),metric_ci(lookup[scenario,model,'calibration_difference'])])
    m1rows=[[{'a':'原始结构非加和','b':'分母/支持','c':'变换','d':'混合成员/计量','z':'加和或数值近零'}.get(k,k),fmt(v,9)] for k,v in sorted(M1['mean_mechanism_I'].items())];m2rows=[[k,int(v['n']),fmt(v['mean_K']),fmt(v['directed_disagreement_patient_sum'],0)] for k,v in m2.items()]
    # Freeze public artifact index after tables are final; metric interpretation is explicit below.
    artifacts=REQUIRED+['PAPER_UPDATE_PROPOSAL.tsv','CLINICAL_MAPPING_VALIDATED.tsv','results/CT_C02_C03_SOURCE_RECEIVER.tsv','results/CT_M2_PATIENT_METRICS.tsv','results/CT_T_SAME_INPUT_COMPARISON.tsv','results/CT_ENDPOINT_ESTIMATES.tsv','results/CT_EFFICIENCY_PATHS.tsv']
    manifest=[]
    for name in artifacts:
        p=RUN/name;d=frame(p);manifest.append(dict(path=name,rows=len(d),columns=list(d.columns),sha256=sha(p),bytes=p.stat().st_size))
    js(RUN/'DATASET_MANIFEST.json',dict(at=now(),tables=manifest,source_feature_assets_reused=10487,physical_graph_states_reused=10057,new_graph_states=0,source_semantics_confirmed=False))
    figure_titles=['CT结构、四状态与M1/M2','CT面积效率、达标与适用分母','原始预测的记录结局排序、Brier与校准','表格映射、异常与固定时间敏感性'];figs=''.join(f'<figure><h3>{label}</h3><a href="figures/{g}.png"><img src="figures/{g}.png" alt="{label}"></a><figcaption><a href="figures/{g}.pdf">PDF</a> · <a href="figures/{g}.svg">SVG</a> · 各面板源数据见<a href="figures/FIGURE_SOURCE_MANIFEST.json">图件源清单</a></figcaption></figure>' for g,label in zip(GROUPS,figure_titles))
    links=''.join(f'<li><a href="{n}">{escape(n)}</a></li>' for n in artifacts+['VALIDATION_COMPLETE.json','BRANCH_STATUS.json','CALL_ACCOUNTING.json','TABLE_EVIDENCE_ADMISSION.json','ANALYSIS_LOCK.json','MAPPING_LOCK.json','CLINICAL_OFFSET_INVARIANCE.json','DATASET_MANIFEST.json','SOURCE_HASHES.json','README_REPRODUCE.txt','CONTINUE_PENDING.txt','results/INDEPENDENT_FORWARD_ACCEPTANCE.json','results/INDEPENDENT_STATISTICS_ACCEPTANCE.json','results/CT_M1_COORDINATE_READBACK_ACCEPTANCE.json'])
    top=f'''<h1>EXT5：CT结构、CT风险与表格记录结局评价</h1><p>{now()} · 原300人、四冻结slot25模型、原查询和统计定义 · 在Z5停止</p><div class="highlight"><strong>三条注册分支均完成并通过独立验收。</strong>{risklabel}D_B_CT_table={ci(B)}（97.5%，n=239）。原主支撑CT/FULL的记录结局C730={metric_ci(primary)}、Brier730={metric_ci(brier)}；平均预测风险比记录KM风险高{biaspp:.2f}个百分点，不能把排序信息等同良好校准。<br>证据身份为clinical_offset_invariant / table_mapped_CT / table_recorded_survival；source_semantics_confirmed与all_cause_definition_confirmed均为false。</div>'''
    body=f'''<h2>完成范围与补录身份</h2><p>此轮是按现有表格明确解析约定执行的EXT5补录。它在已看到原A/T结果和临床表内一致性之后、尚未计算本轮CT效应和记录患者性能之前锁定。没有宣称整个外部研究完全未见数据，也没有回改EXT2/EXT3/EXT4的旧锁、旧pending或原图数值失败记录。</p>{html_table(['分支','实际完成','证据范围'],[['S','临床抵消12探针、CT组织Δη、243人四状态、完整M1/M2','临床固定项消去后的冻结CT结构响应'],['B','600原始＋4,866非零CT逻辑槽、239人M19/W主比较','在原表临床映射约定下的虚拟扰动风险响应'],['O','四模型×四固定时间场景；O0 295人、O1 297人，均127记录死亡','记录结局＋月单位/起点约定下的预测评价'],['Z5','14保存输入独立CT重放、全量账本、统计重采样复核、保护文件hash','技术完成和科学结论分别判断']])}<h2>表格约定、异常与人群</h2><p>CT-M0沿用Sheet1：age按岁输入，1男/2女映射male，I/II/III亚分期折叠至原模型粗分期。300人无CT字段插补。3处Sheet1/Sheet2亚分期文本冲突在粗分期层一致，保留Sheet1，不删CT病例，也不新增分期替换预测。</p><p>O0预先排除3例时长列冲突和2例完整日期跨度冲突，保留295人；O1保留后2人按原表36月记录，保留297人；5名O0排除者均记录存活。O2/O3与O0同患者、同事件，分别在记录月数上加0.5/1后乘30.4375；O0/O1直接月数×30.4375。这些是固定敏感性，全部同时报告，不按结果择优，不是真实日期补齐或效应数学界限。没有把36月截断时间与完整死亡状态混配。</p><p>表内21组完整日期中19组与按月记录相差不足1个月，支持月单位与术后起点的推断；年龄测量时点、分期体系/版本/c/p/yp、全队列统一起点与截止、死亡原因及医院ID仍未知。记录时间Harrell C不称成统一完整全随访或已核实全因OS。日期XML序号与openpyxl字符串保留各自表示，按同一源单元格核对。</p><p><a href="TABLE_BASED_MAPPING.tsv">300人映射与四场景</a> · <a href="TABLE_CONFLICTS.tsv">固定异常名单</a> · <a href="OS_COHORT_FLOW.tsv">逐患者样本流</a> · <a href="results/SOURCE_CELL_SERIALIZATION_CHECK.tsv">日期序列化核对</a></p><h2>S：CT结构解释及完整通路</h2><p>冻结实现审计与两组工程临床探针确认eta_CT(x,c)=g_CT(x)+h_CT(c)+常数。g_CT使用CT自己的组织基座缩放和AP增量，直接组织项差与完整CT Δη在1e-10内一致；患者内clinical_fixed差为0。探针不是患者真实资料，不进入风险表。风险绝对变化幅度不随临床基线消去，仍按B映射报告。没有用T的Δη替代CT。</p>{html_table(['结构任务','患者数','均值 [95%区间]','解释'],strows)}<p>四状态按同一物理实例00=PCC、10=0CC、01=PCP、11=0CP，E_CC=eta10−eta00、E_CP=eta11−eta01、Iη=E_CP−E_CC；{four['negative_I']}/{four['n']}名患者Iη为负。C02−C03使用同65人同k的bc:C→P输入转移；C02目标−匹配边仅13人，保留低支持描述，不因区间方向升级为充分控制证据。不同持有者组的边际均值不代替同患者对比。</p><p>C03转移的源C03与接收EDGE_16及各自贡献单列在源表；旧other_AP账本标签沿用，不表示没有目标结构作用。三角目标块仍是冻结S02/S02/S19相关坐标，不能写成一个PCC motif独立贡献。</p>{html_table(['M1来源','平均Iη分量'],m1rows)}<p>M1核对{M1['coordinate_rows']:,}行CT坐标，完整账本最大误差{M1['full_ledger_max_error']:.3g}，局部原始分箱重建最大误差{M1['local_precursor_max_error']:.3g}。这是按原算法次序的计算来源分解，不是唯一生物学机制分配。</p>{html_table(['M2任务','患者数','平均抵消K','目标/总响应方向相反'],m2rows)}<h2>B：原表映射下的风险面积效率</h2><p>原239人适用池不按O0的排除名单过滤。固定绝对风险变化≥0.1个百分点，原五面积上限和S02分母；a*取实际执行查询中最小达阈值面积，E=1−a*/0.025，未达标0、合法无动作保留、技术缺失NA。M19先平均患者内三个种子，再与W配对。10,000次患者bootstrap，种子2026102202，97.5%区间，主家族仍为D_A和D_B共2项；A只读引用。</p>{html_table(['指标','M19','W/差值'],[['平均面积效率E',fmt(summary['B_patient_means']['E_M_seed_mean']),fmt(summary['B_patient_means']['E_W'])],['达标率（M先平均种子）',fmt(100*summary['B_paths']['M19']['patient_mean_hit_rate'],2)+'%',fmt(100*summary['B_paths']['W']['patient_mean_hit_rate'],2)+'%'],['配对差D_B_CT_table','n=239',ci(B)+'（97.5%）']])}<p>M/W是完整工具比较，包含选址和标签规则的操作差异；此差不能单独归因于纯motif选址，也不是临床获益或总计算成本效率。不同CT/T模型的同输入方向和幅度仅作描述，不把CT−T全部归为临床因素。</p><p>600条CT原始模型记录中{ranges['original_rows_outside']}条至少有一个实际消费坐标超出训练边际范围；涉及{ranges['original_patients_outside']}名患者。4,866条编辑逻辑记录中{ranges['edited_rows_newly_outside']}条出现新增越界。完整范围共同子集n={summary['B_patient_means']['common_marginal_range_n']}，效应保持NA；全体结果解释为外推条件下冻结模型的计算响应，边际范围也不等于联合分布支持。</p><h2>O0：未编辑原图的记录结局预测支撑</h2><p>仅使用原始预测；CT/FULL始终为主要预测支撑模型，CT/EXT16用于C02/C03支撑，两个T为敏感性，不按表现重新命名主模型。Uno C730沿用risk730排序，IPCW Brier以S730输入；删失KM在对应外部评价人群估计并在每次患者bootstrap重估。10,000次，种子2026102601，95%区间，模型配对使用相同患者及索引。权重不截断，早删失者不直接当作730天存活。</p>{html_table(['模型','n','记录死亡','C730 [95%区间]','Brier730 [95%区间]','记录时间Harrell C','平均风险−记录KM风险'],ostable)}<p>主要CT/FULL的平均预测风险−记录KM风险={metric_ci(calbias)}，显示总体过预测。以上性能仅支持在本次记录结局约定下的排序/评分描述，不确认死亡原因、统一起点或医院间可迁移性，也不与历史不同配置OOF C-index作独立样本增益竞赛。模型没有重训或再校准。</p><h2>O1—O3：固定敏感性全部结果</h2>{html_table(['场景','冻结模型','n','C730 [95%区间]','Brier730 [95%区间]','记录时间Harrell C','总体校准差'],sensitivity)}<p>O0/O2/O3同295人、同重采样索引；O1固定297人独立生成索引。O0另存六组模型配对差和原始风险分位校准。各指标可估计性、G730、在险数、有效样本量、最大权重及未定义重复数见源表；NA不填0，不改组以生成曲线。</p><h2>四组图与面板源数据</h2>{figs}<h2>独立验收、资源与保护边界</h2><p>验证累计48/48：EXT4继承16、本轮临床探针12、零编辑6、保存输入独立CT重放14。科学输入为600原始＋4,865新非零唯一输入，覆盖4,866个非零逻辑槽；1项复用原始输入。S/B共用计算，重试0。独立统计实现复现B的239人配对均值和区间，并核对16组各4个保存bootstrap样本的C/Brier/Harrell。完整CT和M1账本均通过误差1e-10检查。</p><p>最多16个worker同时计算，数值线程1，无GPU。新WSI读取/编码、图重建、掩膜、患者、模型或辅助拟合、再校准均0。原图embedding数值门槛失败及用户放行均保留，未改判数值通过。论文、定稿图、原方案、模型与历史验收只读。成果五件套仅在此新验收通过后备份追加本轮结果，原段落和阴性/NA保留。</p><h2>源数据、锁与复跑代码</h2><ul>{links}</ul><p><a href="code/resume_from_table_mapping.py">真实表格准入的续跑入口</a> · <a href="RUN_EXT5.sh">参数固定运行脚本</a> · <a href="{PLAN}/EXT5_EXECUTION_PLAN.txt">EXT5执行方案</a> · <a href="{SOURCE}/RESULTS.html">EXT3只读报告</a> · <a href="{EXT4}/RESULTS.html">EXT4只读准备报告</a></p><p>EXT5_registered_computations_complete只表示本轮注册计算已完成。source_semantics_confirmed=false、all_cause_definition_confirmed=false持续保留；医院和医生属于范围外依赖。本轮在Z5停止，不自动新增研究。</p>'''
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EXT5 CT and recorded survival results</title><style>body{font:16px/1.7 system-ui;margin:36px auto;max-width:1220px;padding:0 24px;color:#253b49}h1,h2,h3{color:#125d71}.highlight{background:#edf5f6;border-left:5px solid #147d8c;padding:18px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d5e0e5;padding:8px;text-align:left}th{background:#edf3f5}img{max-width:100%;height:auto}a{color:#136b88}li{overflow-wrap:anywhere}figure{margin:24px 0}figcaption{font-size:14px;color:#456}</style><main>'+top+body+'</main></html>'
    (RUN/'RESULTS.html').write_text(html)
    js(RUN/'results/EXT5_REGISTERED_COMPUTATIONS_COMPLETE.json',dict(at=now(),EXT5_registered_computations_complete=True,stop='Z5',source_semantics_confirmed=False,all_cause_definition_confirmed=False,S='clinical_offset_invariant',B='table_mapped_CT',O='table_recorded_survival'))
    return result
if __name__=='__main__':main()
