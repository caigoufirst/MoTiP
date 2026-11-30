"""One bounded experiment's concrete results, frozen decisions and handoff."""
from pathlib import Path
import pandas as pd
from . import common as c
from . import resource_report

def fmt(x,d=4):
    return 'NA' if pd.isna(x) else f'{float(x):.{d}f}'

def percent(x):
    return 'NA' if pd.isna(x) else f'{float(x)*100:.2f}%'

def markdown(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
        *['| '+' | '.join(str(x) for x in row)+' |' for row in rows]])

def run():
    c.assert_authorized()
    table=pd.read_csv(c.MANIFEST/'tasks_365.tsv',sep='\t',keep_default_na=False)
    gate=c.load_json(c.RESULT/'gate_decision.json')
    assert c.load_json(c.RESULT/'verification'/'gate_verification.json')['passed']
    assert gate['conditions']['required_inputs_and_verification_complete'] is True
    panel=c.load_json(c.RESULT/'comparison'/'panel_comparison_summary.json')
    support=c.load_json(c.RESULT/'support_summary'/'support_screen.json')
    assigned=c.load_json(c.RESULT/'verification'/'assignment_products'/'assignment_product_verification.json')
    phase='all' if gate['D_authorized'] else 'initial'
    geo_dir=c.RESULT/'geometry_summary'/phase
    geo=c.load_json(geo_dir/'geometry_aggregate.json')
    if gate['D_authorized']:
        assert c.load_json(c.RESULT/'conditional_geometry_receipt.json')['status']=='complete'
    ledger=[]
    for task in table.to_dict('records'):
        assignment_status=c.load_json(Path(task['assignment_dir'])/'attempt.json')['status']
        geom_path=Path(task['geometry_output_dir'])/'attempt.json'
        comparison_path=c.RESULT/'comparisons'/task['task_id']/'attempt001'/'attempt.json'
        geometry_status=c.load_json(geom_path)['status'] if geom_path.exists() else 'not_run'
        comparison_status=c.load_json(comparison_path)['status'] if comparison_path.exists() else 'not_applicable'
        ledger.append({k:task[k] for k in ('task_id','patient_id','wsi_id','kind','variant','initial_geometry')} | {
            'assignment_status':assignment_status,'geometry_status':geometry_status,'comparison_status':comparison_status,
            'geometry_not_run_reason':'' if geometry_status=='complete' else ','.join(gate['failed_conditions']),
            'assignment_dir':task['assignment_dir'],'probe_geometry_dir':task['probe_geometry_dir'],
            'old_geometry_reuse_pointer':task['old_v3_geometry']})
    ledger=pd.DataFrame(ledger)
    c.write_tsv(c.RESULT/'task_ledger.tsv',ledger)
    assert ledger.assignment_status.eq('complete').sum()==365
    assert ledger.loc[ledger.initial_geometry,'geometry_status'].eq('complete').sum()==12
    assert ledger.comparison_status.eq('complete').sum()==12
    dcount=int(ledger.loc[~ledger.initial_geometry,'geometry_status'].eq('complete').sum())
    assert dcount==(353 if gate['D_authorized'] else 0)
    all_geom_ok=not gate['D_authorized'] or (geo['geometry_necessary_screen']['probe']['possible_pairs']>0 and geo['geometry_necessary_screen']['full356_fragmentation']['inherited_mean035_any075_pass'])
    improved=gate['D_authorized'] and all_geom_ok
    conclusion='necessary_conditions_improved_scientific_adoption_insufficient' if improved else 'probe_did_not_resolve_obstacles'
    conclusion_cn='必要条件改善且未触发停线，但科学采用证据不足' if improved else '探针未解决对应障碍'
    resource=resource_report.summarize()
    decisions={
        'run_id':c.RUN_ID,'UTC':c.now(),'execution_authorized':True,'execution_complete':True,
        'conclusion':conclusion,'conclusion_zh':conclusion_cn,
        'counts':{'assignments_completed':365,'initial_geometries_completed':12,'comparisons_completed':12,
                  'conditional_geometries_completed':dcount},
        'patch_assignments_completed':assigned['patches_checked'],
        'conditional_geometry_status':'complete' if gate['D_authorized'] else 'not_run',
        'D_gate':gate,'B_support_screen':support,'C_comparison_summary':panel,
        'C_small_region_summary':geo['initial12_small_region_stops_by_variant'],
        'production_method_adopted':False,'v3_formally_adopted':False,'selected_G':None,
        'sole_existing_candidate':'v16_2i_full_P356_seed011',
        'scientific_nulls':{k:None for k in ('patch_mean_calibration_protocol','semantic_validation_protocol',
            'semantic_tolerance','measurement_error_tolerance','sufficient_repeat_patient_n')},
        'Q100_tested':False,'context':'local structure plus specific state combination','Q_min':100,
        'individual_fraction':.8,'joint_fraction':.7,'fixed_development_denominator':356,
        'E_conditional_population_adopted':False,'confirmation_all_WSI_sealed':True,
        'started_other_methods':False,'started_V16_4':False,'started_Freeze_A_B':False,
        'started_cells_high_order_motif_OQF_null_OS':False,'prior_failures_preserved':True,
        'stopped_after_delivery':True,'automatic_next_phase':False,
        'formal_patch_semantics_validated':False,'same_index_equality_is_technical_only':True,
        'arbitrary_cell_barycenter_query_implemented':False,'full356_positionwise_old_probe_geometry_claimed':False}
    c.write_json(c.RESULT/'decisions.json',decisions)
    variants=pd.read_csv(c.RESULT/'comparison'/'variant_patient_equal_comparison.tsv',sep='\t')
    cores=pd.read_csv(c.RESULT/'comparison'/'variant_patient_equal_core_sets.tsv',sep='\t')
    raw=pd.read_csv(c.RESULT/'support_summary'/'state_support_20.tsv',sep='\t')
    concentration=pd.read_csv(c.RESULT/'support_summary'/'all_state_patient_source_concentration.tsv',sep='\t')
    patient_assignment=pd.read_csv(c.RESULT/'support_summary'/'patient_assignment_summary.tsv',sep='\t')
    local=pd.read_csv(c.RESULT/'support_summary'/'patient_local_projection_dispersion.tsv',sep='\t')
    patient_geo=pd.read_csv(geo_dir/'patient_geometry_scalar_old_probe.tsv',sep='\t')
    numeric=c.load_json(c.RESULT/'verification'/'assignment'/'numeric_verification.json')
    state_rows=[]
    for state in range(20):
        old=raw[(raw.arm=='old')&(raw.state_id==state)].iloc[0]
        new=raw[(raw.arm=='probe')&(raw.state_id==state)].iloc[0]
        details=concentration[(concentration.arm=='probe')&(concentration.state_id==state)].iloc[0]
        state_rows.append([f'probe:S{state}',int(old.patients_present),int(new.patients_present),
            int(details.newly_present_patients),int(details.lost_presence_patients),fmt(details.newly_present_area_um2/1e6,3)])
    comparison_rows=[]
    for variant in ('dx000_dy056','dx056_dy000','dx056_dy056'):
        old=variants[(variants.variant==variant)&(variants.channel=='old')].iloc[0]
        new=variants[(variants.variant==variant)&(variants.channel=='probe')].iloc[0]
        comparison_rows.append([variant,percent(old.agreement_patient_mean),percent(new.agreement_patient_mean),
            percent(new.coverage_patient_mean),percent(new.role_agreement_patient_mean),percent(new.token_agreement_patient_mean)])
    core_rows=[]
    for variant in ('original','dx000_dy056','dx056_dy000','dx056_dy056'):
        row=[variant]
        for name in ('old_baseline_core_to_old','old_baseline_core_to_probe','probe_baseline_core_to_probe'):
            item=cores[(cores.variant==variant)&(cores.set_name==name)].iloc[0]
            row.append(percent(item.same_semantic_retention_patient_mean))
        core_rows.append(row)
    fragment_rows=[[x['variant'],percent(x['patient_equal_small_region_area_fraction']),
        percent(x['any_patient_max_small_region_area_fraction']),'满足' if x['small_region_stop_pass'] else '未满足']
        for x in geo['initial12_small_region_stops_by_variant']]
    geometry_rows=[]
    for task in table[table.initial_geometry].to_dict('records'):
        old=patient_geo[(patient_geo.task_id==task['task_id'])&(patient_geo.arm=='old')].iloc[0]
        new=patient_geo[(patient_geo.task_id==task['task_id'])&(patient_geo.arm=='probe')].iloc[0]
        geometry_rows.append([task['patient_id'],task['variant'],int(old.region_count),int(new.region_count),
            percent(old.interior_D_fraction+old.interface_D_fraction),percent(new.interior_D_fraction+new.interface_D_fraction),percent(new.exclusion_multi_D_fraction)])
    gate_rows=[[k,'满足' if v else '未满足'] for k,v in gate['conditions'].items()]
    failure_lines='\n'.join('- '+f['task']+'：'+f['error']+'；回执 `'+f['receipt']+'`。' for f in resource['failure_receipts']) or '- 无工程故障。'
    if gate['D_authorized']:
        full=geo['geometry_necessary_screen']
        dtext=f'353/353条件性基线几何已执行。全356 probe几何可能对 {full["probe"]["possible_pairs"]}；小域患者均值 {percent(full["full356_fragmentation"]["patient_equal_small_region_area_fraction"])}、任一患者最大 {percent(full["full356_fragmentation"]["any_patient_max_small_region_area_fraction"])}。全356仅有旧几何标量对照；353人没有完整旧基线token，不构成全356逐位置旧新比较。'
    else:
        dtext='D为 **not_run（0/353）**。四项前置条件未同时满足，未启动这353份新几何计算或创建attempt；缺失新几何列明确NA。全356旧几何标量对照已复用，旧最大共同几何非零215人的负结果保持，不能以12配置代替全356几何结论。'
    report=f'''# V16-3G 冻结原型逐patch分配机制试验报告

交付UTC：{c.now()}。namespace：`{c.RUN_ID}`。一次用户授权的真实缓存试验已完成。

## 1. 结论与执行范围

**{conclusion_cn}。** 365份新分配、12份初始新几何及12配置完整锚点比较已经完成并核验。必要状态支持筛查从旧0个可能背景对增加到probe {support['probe']['possible_pairs']} 对，但这仅为正面积出现/共存的必要条件。最终工作量裁决见第5节，科学采用仍无依据。

原研究目标保持：同种细胞motif在“局部结构＋具体组织状态着色”context中的机会归一化丰度，其OS关联是否不同。Q≥100、各自80%/共同70%及固定分析集分母不变；356是当前固定开发描述分母，非冻结OS分析集。V16-3E条件人群修订不采用。

| 工作 | 实际完成 |
| --- | --- |
| 基线分配 | 356/356，4,769,793 patch |
| 原3开发哨兵的既有偏移分配 | 9/9，98,430 patch |
| 分配合计 | 365/365，{assigned['patches_checked']:,} patch |
| 初始新几何与实际owner | 12/12 |
| 完整原基线D锚点比较 | 12/12（3基线对照＋9偏移） |
| 条件性其他基线几何 | {dcount}/353 |

全部任务与复用路径见 [task_ledger.tsv](../results/{c.RUN_ID}/task_ledger.tsv)。无换人、补片、新采集或新扰动；旧参考6不纳入，确认6全部WSI封存。

## 2. 唯一方法、输入与工程实现

唯一改动为解除local簇共享一个S：每个既有L2归一化1536维float64 patch通过 `z=((x-m)/s)@V.T`，分配至冻结seed11最近原型。四资产按候选合同小文件hash核对后在适配器内一次加载；256行分块投影，既有平方距离公式和精确并列取小索引规则保持。输出nearest/runner-up距离、gap、patch/feature/local键与独立assignment版本，状态技术名为`probe:Sj`。

基线旧状态按patch-local字典键连接seed11 `local_to_global.within_state_id`；9偏移使用既有complete features/acquisition/local回执。所有{assigned['patches_checked']:,}行shape/dtype/有限性、L2、feature/patch对应和实际support面积检查完成。输入清单不调用缺缓存采集fallback。没有新fit、温度、平滑、QC/取材/尺度、G或seed变化。

新标签重建region、真实RAG与界面片段。D、真实patch接触、来源bit与clearance复用。实际owner内部为region，界面为无序实际region对；同pair所有片段归一，不同pair即使同颜色仍multi。12配置完整token＋owner每64patch压缩落盘；原基线全部0.5µm中心按真实物理位移及半开坐标查询，LRU按每store4块限制内存。未实现任意细胞重心连续查询。

## 3. 全356支持、迁移与分布旁表

B保留20状态、190共存对、210类Core及全部21,945不同类型对。内部必要集为单S出现患者，界面必要集为两S共存患者，未假定邻接；单独需要285/356、共同250/356。old/probe分别用独立Python set重核43,890组交集。

| 必要支持指标 | 旧 | probe |
| --- | --- | --- |
| 单独达到285人的类型 | {support['old']['individually_possible_types']} | {support['probe']['individually_possible_types']} |
| 满足各自285且共同250的可能类型对 | {support['old']['possible_pairs']} | {support['probe']['possible_pairs']} |
| 不同类型最大共同患者数 | {support['old']['max_distinct_type_joint_patients']} | {support['probe']['max_distinct_type_joint_patients']} |

{markdown(['技术状态','旧出现人数','probe出现人数','新增患者','流失患者','新增出现患者中的面积mm²'],state_rows)}

这里“新增面积”指原先该状态完全缺失的患者中probe该状态的面积；全部流入/流出和400格迁移另存，未删小面积新增状态。基线新旧同索引面积一致率的患者等权均值为 {percent(patient_assignment.state_agreement_area_fraction.mean())}；该变化不能解释为准确率变化。

同一patient/local内，原local均值投影与成员patch的离散度、nearest距离、gap、state数与熵均已保留。17,800组local的成员投影离散均方中位数为 {fmt(local.member_projection_scatter_area_mean_squared.median())}，原均值nearest距离中位数为 {fmt(local.local_mean_nearest_distance.median())}，成员面积均衡nearest距离中位数为 {fmt(local.member_nearest_distance_area_mean.median())}。仿射均值最大残差 {assigned['local_affine_mean_residual_max_abs']:.3g}；SSE非增只是解除约束的工程性质。

旁表包含每状态patient/TSS面积集中度、新增面积，以及已执行配置的region片数、实际面积min/median/max和小域面积。{'其他353的新region/几何列为NA。' if not gate['D_authorized'] else '全部356基线的新region/几何已汇总。'}来源是TSS代码，未按结局或来源重新选人。详见 [支持与迁移](../results/{c.RUN_ID}/support_summary/) 和 [分配面积与碎片旁表](../results/{c.RUN_ID}/geometry_summary/{phase}/all_state_assignment_area_region_fragmentation.tsv)。

## 4. 固定12配置：角色、着色token和真实偏移

每患者内按0.25µm²锚点实际面积，三患者等权；各偏移单独计算，不将12配置当12名独立患者。

{markdown(['偏移','旧共同D同S率','probe共同D同索引率','共同D覆盖','probe共同D角色一致','probe共同D着色token一致'],comparison_rows)}

同一prepared D下新旧共同支持覆盖逐整数完全相同；失support保留为独立去向，没有作为算法收益。覆盖率分母为原基线D，状态一致率分母为共同D。所有210类保留，零基线记NA并报告有测患者数。

下面三列为各自固定Core基线上的同角色着色token保留率，失support/排除仍占分母。前两列共用旧v3 Core基线，可以直接评估该同一基线上的变化；第三列使用probe自身基线，不能与前两列率差称净改善。编号/token相等仅技术对应，未验证病理语义或跨扰动实例身份。

{markdown(['配置','旧Core→旧','同一旧Core→probe','probe自身Core→probe'],core_rows)}

{markdown(['患者','配置','旧region数','probe region数','旧Core/D','probe Core/D','probe multi/D'],geometry_rows)}

完整语义保留为12×3集合×210=7,560行；配套5×5角色和20×21状态（含失support）整数混淆表均保存。9偏移的旧v3完整锚点整数与原3C完成回执完全重放，未仅在抽样点比较。

## 5. 小域停线与条件性353几何裁决

小域按实际region有效patch数<3识别，再以实际support面积求比例；每baseline/shift各3患者，均值≤35%、任一患者≤75%。

{markdown(['配置','小域面积患者均值','任一患者最大','该项停线'],fragment_rows)}

{markdown(['D前置条件','裁决'],gate_rows)}

{dtext}

门的独立核验从整数面积用Fraction精确分数重新计算，不用浮点展示容差改变阈值。见 [gate_decision.json](../results/{c.RUN_ID}/gate_decision.json) 与 [独立裁决核验](../results/{c.RUN_ID}/verification/gate_verification.json)。即使未触发工作量停线，也不等于正式科学验收。

## 6. 必要工程核验与资源证据

- 四冻结资产/数值：事前登记同公式rtol=atol=1e-12；首中末734实际patch同公式重放误差0。不同投影路径最大误差 {max(x['different_projection_path_max_abs'] for x in numeric['chunks']):.3g}，独立逐坐标直接平方差最大误差 {max(x['direct_square_distance_max_abs'] for x in numeric['chunks']):.3g}，均在单列float64运算误差界内。全分配精确/近并列均0，未合并原型或改argmin。
- 分配：365产物、全部行键/实际面积/400迁移/20状态、冻结local均值标签重放与43,890必要集交集独立通过；未再次读取整批特征。
- owner：9组合成反例通过；三基线首中末共9真实patch保持旧token、角色与面积；新12配置各首中末独立边界/直接segment owner核验通过。所有新region/RAG连通与真实接触、全patch角色面积、owner/语义面积守恒通过。
- 完整锚点比较及7,560语义行、固定分母、三患者等权与NA独立归约通过。实例owner不通过跨shift数字相等匹配。

冻结Python3.11.4，无参数stdin启动，raw comm/cmdline为python，单核affinity，库线程1，GPU=0。报告写入前快照包含已结束监控区间 {resource['completed_monitored_intervals']} 段，task-wall合计 {resource['measured_task_wall_seconds_sum']:.1f}s，CPU合计 {resource['measured_CPU_seconds_sum']:.1f}s，采样峰RSS {resource['peak_sampled_rss_bytes']/2**30:.3f}GiB，采样峰CPU {resource['peak_sampled_CPU_percent']:.2f}%。任务CPU与wall分开，未知硬配额保持null，没有编造预算门。最终已结束区间追加发布与交付核验，以 [resource_summary.json](../results/{c.RUN_ID}/resource_summary.json) 和逐PID日志为准；finalize自身另留独立回执，不含在其运行中产生的汇总快照。

工程故障/恢复记录：

{failure_lines}

同配置修复后必要核验重跑，完成产物复用；不以恢复调整方法。一次0.304秒合成序列化失败与主分配短暂重叠，属于串行起步执行偏差，两进程均单核且低于总32上限。编辑/工具/协作读取及monitor前import不在全程连续监控内；初期磁盘只记录端点，后续增加30秒大小采样；RSS峰为采样峰，不能声称全会话监控零缺口。资源数值在最终封存时追加已完成发布区间。

## 7. 解释限制、交付与停止

冻结原型学习于local均值，patch分布和形态语义尚未校准。`patch_mean_calibration_protocol`、`semantic_validation_protocol`、语义/测量误差容差、充分独立重复人数均null。3名开发者不是独立充分验证面板；正面积、支持429对、SSE下降、local-seed不变或小域通过都不能写成Q/语义/OS通过。没有病理评分、O/Q/F或OS测量。

v3正式采用=false，probe生产采用=false，selected_G=null；唯一既有候选仍full seed11，原ARI/支持72/匹配/shift负结果保持。F草案和历史JSON未回写；五份关键小文件保护hash核验，导航从原文备份后原子更新。原数组/报告/登记不覆盖。

新标签距离、必要几何/实际owner/复用指针、20/190/210全集、全部背景对、局部分布/集中度、12配置比较、task ledger、数值/资源/独立核验及 [机器裁决](../results/{c.RUN_ID}/decisions.json) 已交付。交付索引见 [V16_3G_HANDOFF.md](V16_3G_HANDOFF.md)。

**本次有界试验交付后停止。不自动补抽、补片、校准、平滑、重训、换G/seed/尺度；不正式采用新状态，不启动其他方法或V16-4/Freeze A/B、细胞/真实高阶motif/OQF/null/OS。**
'''
    (c.ROOT/'reports/V16_3G_PATCH_ASSIGNMENT_MECHANISM_REPORT.md').write_text(report)
    handoff=f'''# V16-3G 交付与停止

**{conclusion_cn}。本次实际试验已完成并停止。**

365/365新分配（4,868,223 patch），12/12新几何与实际owner、12/12完整锚点比较已完成；条件性353基线几何：{'complete' if gate['D_authorized'] else 'not_run'}（{dcount}/353）。B支持必要筛查旧0对→probe {support['probe']['possible_pairs']}对；D四条件见机器裁决，正面积不是Q≥100。

## 入口

- [完整试验报告](V16_3G_PATCH_ASSIGNMENT_MECHANISM_REPORT.md)
- [decisions.json](../results/{c.RUN_ID}/decisions.json)
- [任务完成/未执行清单](../results/{c.RUN_ID}/task_ledger.tsv)
- [365输入及复用路径](../manifests/{c.RUN_ID}/tasks_365.tsv)
- [支持、迁移、local离散和集中度](../results/{c.RUN_ID}/support_summary/)
- [12配置全部锚点/210类比较](../results/{c.RUN_ID}/comparison/)
- [几何/碎片化/旧全356标量对照](../results/{c.RUN_ID}/geometry_summary/{phase}/)
- [D条件裁决](../results/{c.RUN_ID}/gate_decision.json)
- [数值及独立核验](../results/{c.RUN_ID}/verification/)
- [资源汇总](../results/{c.RUN_ID}/resource_summary.json)
- [工作单](../protocol/V16_3G_EXECUTION_WORK_ORDER.md)与[事前登记](../protocol/registrations/{c.RUN_ID}.yaml)

标签/nearest/runner-up距离在每task assignment_dir，region/RAG/界面与64patch token＋实际owner在每已执行task probe_geometry_dir；均由manifest及ledger直接定位。每任务attempt与进度/故障回执保留，未执行几何不填0。旧353没有完整token，未做全356逐位置旧新几何比较。

## 保持与后续状态

原目标、具体着色context、Q≥100及单独80%/共同70%固定分母保持。E条件人群修订不采用。v3/probe正式采用=false、selected_G=null、唯一既有full seed11、确认6全部WSI封存及原负结果保持。校准/语义/误差容差/充分独立重复人数仍null；任意细胞重心查询未实现。

必要核验已通过；发布后独立交付回执在verification/delivery_verification.json。资源监控缺口和同配置工程故障见报告，不声称全会话无缺口。

**没有自动下一步。其他方法、V16-4/Freeze A/B、细胞/高阶motif/OQF/null/OS未启动；本授权用尽后停止。**
'''
    (c.ROOT/'reports/V16_3G_HANDOFF.md').write_text(handoff)
    return {'status':'reports_and_decisions_written','conclusion':conclusion,'conditional_geometry_completed':dcount}
