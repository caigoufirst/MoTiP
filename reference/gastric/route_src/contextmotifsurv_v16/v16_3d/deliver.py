"""Scalar-only report, complete semantic heatmap, and one development decision."""
import html
from pathlib import Path
import pandas as pd
from . import common as c

VARIANTS=('seed023','seed037','dx000_dy056','dx056_dy000','dx056_dy056')

def text_atomic(path,body):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.v16_3d.tmp');temp.write_text(body);temp.replace(path)

def pct(value):
    return 'NA' if pd.isna(value) else f'{100*value:.2f}%'

def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|',
                      *['|'+'|'.join(map(str,row))+'|' for row in rows]])+'\n'

def heatmap(summaries):
    """All 20 diagonal S and 190 upper-triangle S pairs; no selected subset."""
    cell=31; width=1460; height=855
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#172b3a}.cell{font-size:9px;text-anchor:middle}.axis{font-size:10px;text-anchor:middle}</style>',
        '<text x="30" y="30" font-size="22">V16-3D: fixed baseline A, diagonal shift (56,56) um</text>',
        '<text x="30" y="56" font-size="14">Color: patient-equal same-semantic retention. Text: percent / evaluable patients. Grey: A=0, NA.</text>',
        '<text x="30" y="78" font-size="14">Diagonal: interior S. Upper triangle: interface unordered S pair. All 210 backgrounds retained.</text>']
    inputs=[]
    for number,cohort in enumerate(('training','old_reference')):
        x0=55+number*710;y0=153
        selected=summaries[cohort].query("set_name == 'added_core' and variant == 'dx056_dy056'")
        parts.append(f'<text x="{x0}" y="116" font-size="18">{cohort}: original 3 patients</text>')
        for state in range(20):
            parts.extend([f'<text x="{x0+state*cell+cell/2}" y="{y0-9}" class="axis">S{state}</text>',
                          f'<text x="{x0-22}" y="{y0+state*cell+19}" class="axis">S{state}</text>'])
        for row in selected.to_dict('records'):
            a=int(row['state_a']); b=a if row['semantic_role']=='interior' else int(row['state_b'])
            rate=row['same_semantic_retention_mean']; n=int(row['evaluable_patients'])
            rgb=(231,234,238) if pd.isna(rate) else tuple(round(u+(v-u)*rate) for u,v in zip((252,242,216),(37,116,160)))
            fill='#'+''.join(f'{value:02x}' for value in rgb)
            if pd.isna(rate): label='NA/0'
            elif 0<rate<.01: label=f'&lt;1/{n}'
            elif .99<rate<1: label=f'&gt;99/{n}'
            else: label=f'{rate*100:.0f}/{n}'
            detail=f"{cohort} {row['semantic_label']}: {pct(rate)}, n={n}; range {pct(row['same_semantic_retention_min'])} to {pct(row['same_semantic_retention_max'])}"
            x=x0+b*cell;y=y0+a*cell
            text_color='white' if pd.notna(rate) and rate>.65 else '#172b3a'
            parts.append(f'<g><title>{html.escape(detail)}</title><rect x="{x}" y="{y}" width="{cell-1}" height="{cell-1}" fill="{fill}"/><text x="{x+15}" y="{y+18}" class="cell" style="fill:{text_color}">{label}</text></g>')
            inputs.append({'cohort':cohort,'semantic_token':row['semantic_token'],'semantic_label':row['semantic_label'],
                           'same_semantic_retention_mean':rate,'evaluable_patients':n})
    parts.extend(['<text x="30" y="806" font-size="14">0% = observed complete loss; NA = no baseline A evidence. Neither grey nor absence of observed loss establishes stability.</text>',
                  '<text x="30" y="830" font-size="14">No acceptance threshold, confidence interval, patient pooling across cohorts, or pixel-level biological replication.</text>','</svg>'])
    text_atomic(c.RESULT/'figures/diagonal_shift_all_backgrounds.svg','\n'.join(parts))
    c.write_json(c.RESULT/'figures/figure_inputs.json',{'UTC':c.now(),'source':'patient_equal_semantic_summary.tsv',
        'variant':'dx056_dy056','set_name':'added_core','all_backgrounds':210,'rows':inputs,'new_scientific_metric':False})

def build_report():
    c.assert_authorized()
    iv=c.load_json(c.RESULT/'verification/independent_integer_verification.json')
    sv=c.load_json(c.RESULT/'verification/independent_summary_reductions.json')
    assert iv['passed'] and sv['passed']
    summaries={cohort:pd.read_csv(c.RESULT/f'{cohort}_patient_equal_semantic_summary.tsv',sep='\t') for cohort in ('training','old_reference')}
    patients={cohort:pd.read_csv(c.RESULT/f'{cohort}_patient_semantic_counts.tsv',sep='\t') for cohort in summaries}
    gaps=pd.read_csv(c.RESULT/'training_panel_coverage_gaps.tsv',sep='\t')
    summary=c.load_json(c.RESULT/'semantic_summary_receipt.json')
    registration=c.load_json(c.RESULT/'registration_receipt.json')
    heatmap(summaries)
    counts=[]
    for path in (c.RESULT/'tasks').glob('**/integer_replay.json'):
        value=c.load_json(path); assert value['passed']; counts.append(value['original_anchor_pixels'])
    assert len(counts)==30
    recommendation=('唯一必要补证建议：由总指挥另行事前登记一项仅开发组的背景覆盖可靠性补证，'
        '面向S8/S10/S17、120个未测状态对及55个仅1人有证据的界面，补独立患者层的重复证据；'
        '先给出由主要背景比较可容忍测量误差推导、独立于本次结果的最低可靠性和可评价人数依据，'
        '核对既有开发缓存能否达到该覆盖，并明确历史ARI/支持72/匹配/shift负结果的处置、NA/失败及一次性停止规则。'
        '目前这些依据缺失，不能任意指定人数或从本次保留率倒推阈值；不可覆盖时按事前停止规则暂缓，不能删除或合并背景。'
        '这是一项未授权建议，本轮不实施、不自动新增诊断，也不以确认组补过开发负结果。')
    decision={'UTC':c.now(),'decision':'retain_v3_as_development_definition_defer_V16_4',
        'v3_retained_for_development':True,'v3_formally_adopted':False,'sufficient_for_confirmation_preparation':False,
        'V16_4_execution_authorized':False,'V16_4_preregistration_draft_created':False,
        'confirmation_all_WSI_remain_sealed':True,'selected_G':None,'freeze_A_B':False,
        'reasons':['development panel misses 3 of 20 interior and 120 of 190 interface A backgrounds',
                   '55 of 70 measured interfaces have only one evaluable development patient',
                   'fixed semantic retention losses under real offsets remain; conditionally retained Core is not the fixed denominator',
                   'independent scientific acceptance threshold and required patient-count basis absent',
                   'historical ARI/support72/matching/shift failures not resolved by this diagnostic'],
        'new_scientific_threshold':None,'full356_reliability_validated':False,
        'all_backgrounds_retained':True,'coverage':summary['coverage'],
        'unique_necessary_supplement_recommendation':recommendation,
        'recommendation_execution_authorized':False,'bounded_task_complete_stop_after_delivery':True}
    c.write_json(c.RESULT/'development_decision.json',decision)
    p='../results/'+c.RUN_ID+'/'
    report=f'''# V16-3D 固定背景分层可靠性报告

生成UTC：{c.now()}。实际登记UTC：{registration['registered_at_UTC']}。

## 一次开发裁决

**保留v3作为开发定义，正式采用=false；当前证据不足以进入确认准备，继续暂缓V16-4与最终组织验收。** 本次已完成授权的单次缓存诊断：30/30扰动、37,800逐患者/集合/语义行、两队列各6300分层汇总行以及全356支持/集中度连接。全部900项旧整数回归一致，独立患者等权与连接核验通过。

开发面板新增A仅测到内部17/20、界面70/190；其中55个界面仅1名患者可评价。未测不等于稳定，已测背景仍有真实偏移语义流失。没有独立的可靠性阈值及最低可评价人数依据，不能从本次结果追设通过门，也不能用面积增长改判原验证通过。

[机器可读裁决]({p}development_decision.json)。确认6患者全部WSI继续封存；V16-4事前登记草案未生成，执行授权仍为false。

## 1. 授权、缓存与固定边界

[真实登记](../protocol/registrations/{c.RUN_ID}.yaml)、[执行工作单](../protocol/V16_3D_EXECUTION_WORK_ORDER.md)依照[原准备计划](../protocol/V16_3D_STATE_STRATIFIED_RELIABILITY_PLAN.md)执行；原计划和V16-3C旧产物保持只读，计划中的“未执行”是派工前状态。本次输入缺口0，[36份缓存清单](../manifests/{c.RUN_ID}/geometry_cache_36.tsv)与[30比较清单](../manifests/{c.RUN_ID}/tasks_30.tsv)保存实际complete attempt指针。

仅用原六张：开发TCGA-3M-AB47、TCGA-BR-7703、TCGA-CD-8524；旧参考TCGA-BR-A4PE、TCGA-CD-A4MG、TCGA-FP-8210。每张原基线及seed23/37、(0,56)/(56,0)/(56,56)µm三偏移，共36份既有几何配置的新旧token。完整枚举{sum(counts):,}个原有效中心实例（同一基线在5次扰动中重复，不是独立样本），每中心0.25µm²。没有抽像素或重算几何；读取原0.5µm support/token缓存不等于读取新WSI。

唯一mean-only / within-WSI PCA32 / G20 / P356 / full seed11不变。分配使用冻结全局中心化，不逐WSI输出中心化；D、真实面积、region/RAG、100µm及[已登记v3合同](../protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_REGISTERED.md)保持。原Core基线语义逐点与v3一致。未重跑V16-3C 392几何/30总体比较或392 oracle，没有新fit/bootstrap、UNI/K50、WSI/header/图像像素、参数搜索、人工评分、细胞/motif/OS或GPU。全356只复用已交付支持/集中度标量。

## 2. 固定分母与语义

每患者固定A=基线Core_v3−基线Core_old；按基线内部S（20）及界面无序S对（190）分层。token10+S；界面100+20×min(S,T)+max(S,T)，S/T固定0…19。无新S匹配，不比较跨网格region实例ID。

五个嵌套整数为N（基线）、U（仍有support）、C（仍Core）、R（同角色）、M（同固定语义）。互斥去向为N−U、U−C、C−R、R−M、M，即失support、有support被排除、Core角色切换、同角色语义改变、同语义保留。所有主率除以N；失support/排除计失败。条件率M/C单列。N=0时全部计数0且主率NA；C=0时条件率NA。不是只在双方保留的A上算率。

每任务显式保存6集合×210语义=1260行：old_core、old_core_under_v3、v3_core、added_core、added_interior、added_interface。后两集合定义外语义保留零计数/NA，开发连接表标为不适用，不冒充未测背景。所有实际背景保留，不删除/合并低保留项。

患者内先算率，同一变体、集合与语义再对有定义患者等权，报告n、NA数、范围及分位数；条件率有独立n。空A属于不可评价，不是输入缺失。5扰动不当5个新患者，数十亿中心不当独立生物学样本；原面板非随机代表样本。汇总表pooled计数只供守恒与审计，主率不是面积加权总比。

## 3. 开发面板与全356支持/集中度

'''
    coverage_rows=[]
    for role in ('interior','interface'):
        value=summary['coverage'][role]
        distribution=gaps[gaps.semantic_role.eq(role)].panel_nonzero_patients.value_counts()
        coverage_rows.append([role,value['semantic_count'],value['panel_A_supported_semantics'],value['full356_added_supported_panel_A_unmeasured_semantics'],
            '/'.join(str(distribution.get(n,0)) for n in range(4)),f"{value['full356_added_area_in_panel_A_unmeasured_semantics_mm2']:.3f}",pct(value['full356_added_area_fraction_in_panel_A_unmeasured_semantics'])])
    report+=table(['基线A语义','全背景','有测','全356有支持但未测','n=0/1/2/3背景数','未测背景全356新增mm²','占该类新增面积'],coverage_rows)
    report+='''
面积份额仅描述未测背景在全队列的量，不是患者等权可靠性，也不是通过门。未测内部为S8、S10、S17，在全356分别有124、91、114名患者新增内部支持；这些背景的面板稳定率全部NA。全35620内部/190界面均有新增支持，不代表全队列已做扰动稳定性验证。

'''
    report+=f'[完整210背景覆盖缺口]({p}training_panel_coverage_gaps.tsv)、[全356原支持及max/top5/HHI集中度与患者面积归一集中度]({p}training_full356_semantic_support_concentration.tsv)、[逐变体/集合/背景可靠性连接表]({p}training_panel_full356_reliability_join.tsv)。连接完整保留原old/v3/added列，没有重算集中度；支持不等于motif机会或OS功效。\n\n'
    for measured in (True,False):
        subset=gaps[gaps.semantic_role.eq('interface') & gaps.panel_direct_baseline_evidence.eq(measured)].sort_values('full356_added_total_area_mm2',ascending=False).head(5)
        diag=summaries['training'].query("set_name == 'added_core' and variant == 'dx056_dy056'").set_index('semantic_token')
        report+='### '+('已测' if measured else '未测')+'界面：按全356新增面积降序展示前5\n\n'
        rows=[]
        for row in subset.to_dict('records'):
            observed=diag.loc[row['semantic_token']]
            rows.append([row['semantic_label'],int(row['full356_added_nonzero_patients']),f"{row['full356_added_total_area_mm2']:.3f}",pct(row['full356_added_top5_patient_share']),
                         int(observed.evaluable_patients),pct(observed.same_semantic_retention_mean)])
        report+=table(['固定界面','全356新增支持人','新增mm²','top5面积份额','面板n','对角同语义主率'],rows)+'\n'
    report+='上述排序仅用于描述，全部190对仍在表与图中；没有把展示项改成新的主分析子集。\n\n'
    report+='## 4. 全部20内部状态的固定A同S保留\n\n每格为患者等权同S主率，n列为各变体共同的非零基线人数；n=0列始终NA，患者范围和条件n见完整汇总表。\n\n'
    for cohort in ('training','old_reference'):
        report+=f'### {cohort}（原3人，单独汇总）\n\n'
        sub=summaries[cohort].query("set_name == 'added_core' and semantic_role == 'interior'")
        rows=[]
        for state in range(20):
            view=sub[sub.state_a.eq(state)].set_index('variant')
            rows.append([f'S{state}',int(view.iloc[0].evaluable_patients),*[pct(view.loc[v].same_semantic_retention_mean) for v in VARIANTS]])
        report+=table(['S','n','seed23','seed37','(0,56)','(56,0)','(56,56)'],rows)+'\n'
    report+='开发S18在两局部seed同S率均100%，对角偏移仅14.54%（n=1）；局部结果不能证明跨真实偏移可靠。S3开发对角16.00%也仅n=1；全356该状态新增内部top5面积份额67.71%，单个面板观测不能消除集中度问题。旧参考仅15/20内部有测，不能并入开发人数补支持。\n\n'
    report+='## 5. 界面分层、五类去向与分母反例\n\n'
    rows=[]
    for cohort in ('training','old_reference'):
        sub=summaries[cohort].query("set_name == 'added_core' and semantic_role == 'interface'")
        for variant in VARIANTS:
            view=sub[sub.variant.eq(variant)]; measured=view[view.evaluable_patients.gt(0)]
            rows.append([cohort,variant,len(measured),int(view.evaluable_patients.eq(0).sum()),int(measured.same_semantic_retention_mean.eq(0).sum()),int(measured.any_observed_loss.sum())])
    report+=table(['面板','变体','有测背景数','未测NA','有测且同语义率恰0','有整数语义损失背景数'],rows)
    report+='\n恰0与任何整数损失是原计数的描述，不是新增低稳定门；“未观察到损失”同样不证明稳定。开发界面有测70对中n=1/2/3为55/13/2；旧参考有测65对，n=1/2/3为55/8/2，未测125对。两队列没有合并估计。\n\n'
    sub=summaries['training'].query("set_name == 'added_core' and variant == 'dx056_dy056'")
    # Display every measured development interior and every interface with all
    # three patients evaluable; all backgrounds remain in the persisted tables.
    sel=sub[sub.semantic_role.eq('interior') | (sub.semantic_role.eq('interface') & sub.evaluable_patients.eq(3))]
    report+='### 开发对角偏移：全部内部及两个人数完整界面的五类去向\n\n'
    rows=[]
    for row in sel.to_dict('records'):
        rows.append([row['semantic_label'],int(row['evaluable_patients']),*[pct(row[k+'_mean']) for k in
                     ('lost_support_rate','excluded_with_support_rate','core_role_changed_rate','same_role_semantic_changed_rate','same_semantic_rate')]])
    report+=table(['背景','n','失support','有support被排除','Core角色切换','同角色语义改变','同固定语义'],rows)+'\n'
    report+='两个人数完整界面S2–S14、S2–S16对角同语义率分别4.33%（范围0–12.98%）和20.63%（0–33.75%）。去向只描述观测结果，不能单独归因于mask拓扑、聚类、边界或真实病理内腔。\n\n'
    examples=[('TCGA-3M-AB47','dx056_dy000',100+20*7+16),('TCGA-BR-7703','dx056_dy056',10+18)]
    rows=[]
    for patient,variant,token in examples:
        row=patients['training'].query("set_name == 'added_core' and patient_id == @patient and variant == @variant and semantic_token == @token").iloc[0]
        label=f'S{int(row.state_a)}' if row.semantic_role=='interior' else f'S{int(row.state_a)}–S{int(row.state_b)}'
        rows.append([patient,label,variant,*[int(row[k]) for k in ('baseline_pixels','supported_pixels','retained_core_pixels','same_role_pixels','same_semantic_pixels')],pct(row.same_semantic_retention),pct(row.common_core_conditional_semantic_agreement)])
    report+=table(['患者','背景','扰动','N','U','C','R','M','M/N主率','M/C条件率'],rows)
    report+='\n另一个不能只比均值的例子：开发S2–S4对角主率18.91%、n=2，条件率58.92%、n=1。条件集合不仅改变锚点分母，还可能改变可评价患者构成；相关n均已单列。\n\n'
    report+='## 6. 原Core与v3 Core对照\n\n以下先对每位患者各固定集合按210语义整数求和，再算同语义率并患者等权。old_core与old_core_under_v3使用同一原Core基线集合，才是可比的扰动合同对照；v3_core使用较大的基线集合，不能将其率差解释为规则净效果。逐语义所有控制结果保持完整。\n\n'
    rows=[]
    for cohort,frame in patients.items():
        pooled=frame.groupby(['patient_id','variant','set_name'])[['baseline_pixels','same_semantic_pixels']].sum().reset_index()
        pooled['rate']=pooled.same_semantic_pixels.div(pooled.baseline_pixels.where(pooled.baseline_pixels.gt(0)))
        for variant in VARIANTS:
            values=[]
            for name in ('old_core','old_core_under_v3','v3_core'):
                selected=pooled.query('variant == @variant and set_name == @name').rate
                values.append(f'{pct(selected.mean())} (n={selected.notna().sum()})')
            rows.append([cohort,variant,*values])
    report+=table(['面板','扰动','原Core→old扰动','原Core→v3扰动','v3 Core→v3扰动'],rows)+'\n'
    report+=f'''## 7. 完整产物、必要核验与运行

| 内容 | 开发3人 | 旧参考3人 |
|---|---|---|
| 18,900行逐患者五整数/去向/率 | [计数]({p}training_patient_semantic_counts.tsv) | [计数]({p}old_reference_patient_semantic_counts.tsv) |
| 6300行患者等权分层汇总 | [汇总]({p}training_patient_equal_semantic_summary.tsv) | [汇总]({p}old_reference_patient_equal_semantic_summary.tsv) |
| 去重基线支持与1260面板语义支持 | [基线]({p}training_patient_baseline_semantic_support.tsv) / [支持]({p}training_panel_semantic_support.tsv) | [基线]({p}old_reference_patient_baseline_semantic_support.tsv) / [支持]({p}old_reference_panel_semantic_support.tsv) |

全部20/190语义、六集合、五扰动均保留。TSV空率单元格表示NA；不是0或100%。`zero_denominator`、`evaluable_patients`及每率`_n/_missing`可机器区分NA、输入缺失和实测0。完整来源在[标量输入清单]({p}summary_scalar_inputs.tsv)。

![全部固定背景对角偏移可靠性矩阵]({p}figures/diagonal_shift_all_backgrounds.svg)

图只呈现已有标量：对角为20内部，三角区为190界面，灰色为NA，文本为百分比/n。两队列分面，不做推断置信区间、不设通过线。[独立可导出SVG]({p}figures/diagonal_shift_all_backgrounds.svg)。

- [独立整数核验]({p}verification/independent_integer_verification.json)：30×6×5=900项旧整数回归0差异；37,800行五去向、计数单调、NA/率、语义与队列身份；7560个患者/集合/语义基线键跨5扰动不变；额外按角色对旧混淆计数。独立实现用标准库CSV/Python整数，无真实raster第二次全扫描。
- 同回执有界fixture：1263合成锚点、9半开矩形，覆盖20/190解码、非法/旧重匹配编码拒绝、invalid、角色切换、空A及共同Core空值。直接对照生产accumulate。独立几何oracle和哈希链没有重做。
- [独立汇总核验]({p}verification/independent_summary_reductions.json)：按患者直接重算两队列全部率的mean/n/NA/min/max；210背景和6300连接的原来源列逐值一致，集中度原样复用。另在汇总时与旧逐患者标量核对7560项基线整数一致，回执见[汇总运行记录](../results/v16_3d_state_stratified_reliability_v1/semantic_summary_receipt.json)；该旧患者标量对照不冒称为第二独立实现。
- 分母反例：面积10/100/0、同语义4/0/0时患者等权主率0.2、n=2、NA=1，不能用面积合并4/110=0.03636替代；条件率独立。各任务主归约3个不相交/同分母集合后精确派生v3_core与新增内部/界面，派生恒等式是工程核验，不是新增生物证据。

执行入口为`bash scripts/run_python_v16_3c.sh < scripts/v16_3d_run.py`；这是已有通用无参数stdin启动器，实际导入v16_3d代码、新namespace写入，未启动V16-3C运行函数。迁移Python3.11.4，CPU单核affinity、库线程1；先2worker后6worker。预检与独立反例通过后运行；普通工程故障若发生须同配置留attempt，本轮任务恢复情况见下方回执。

<!-- RESOURCE_SECTION -->

## 8. 历史负结果与唯一补证建议

原V16-3 ARI中位0.634416、原72患者支持门0/100、合法匹配36/100及三种shift标签条件未达继续保留。原支持门校准问题是历史诊断，不回写为通过；分层计数、可测面积增长及同region对host合并都没有修复字典重采样拆合/标签漂移。v3内部只表示可观测位置上的估计状态内部，不保证距所有真实生物内腔100µm；缓存无法判定封闭背景的病理身份。

{recommendation}

没有生成V16-4登记草案：当前未达到继续准备的证据条件，科学阈值/最少患者数依据及历史负结果处置均未完成。development_candidate.selected=true，selected_G=null；v3正式采用=false。确认6患者全部WSI持续封存；V16-4、Freeze A/B、细胞/motif/O/Q/F/null/OS均未启动。**本次有界交付后停止。**
'''
    text_atomic(c.ROOT/'reports/V16_3D_STATE_STRATIFIED_RELIABILITY_REPORT.md',report)
    c.write_json(c.RESULT/'report_build_receipt.json',{'UTC':c.now(),'report_built':True,'anchors_repeated_across_perturbations':sum(counts),
        'unique_comparisons':len(counts),'resource_section_pending_final_audit':True,'scientific_decision':decision['decision']})
    return {'report_built':True,'comparison_anchors':sum(counts)}

def publish(resource):
    """After resource snapshot and closed science monitors; publish last."""
    assert resource['observed_checks_passed'] and resource['delivery_tasks_complete']
    assert resource['closed_resource_evidence_complete']
    report=c.ROOT/'reports/V16_3D_STATE_STRATIFIED_RELIABILITY_REPORT.md'
    section=(f"资源快照UTC：{resource['created_UTC']}。30任务全部complete；失败attempt {len(resource['failed_attempts'])}，多attempt恢复{len(resource['recoveries'])}。"
        f"{resource['resource_stream_count']}条资源流均已闭合，未闭合{len(resource['unclosed_streams'])}；观测任务worker峰{resource['observed_calculation_worker_interval_concurrency']['peak']}，"
        f"含控制/核验的观测流并发峰{resource['observed_stream_interval_concurrency']['peak']}，单PID全部线程区间平均CPU峰{resource['actual_peak_sampled_PID_CPU_percent']:.2f}%。"
        "观测comm/Command仅python、affinity≤2及关闭时库线程1检查通过，实际启动配置为单核。CPU-only启动、CUDA_VISIBLE_DEVICES为空，无GPU使用；没有GPU遥测记录，不宣称有GPU采样核验。\n\n"
        "首CPU样本、<250ms区间率为NA；启动/import前、采样结束后、代码/文档生成与status探查、最终资源审计和发布写入未完整采样。"
        "这次快照只覆盖新日志，V16-3C历史未监控操作及缺口原样保留，不能宣称全阶段零遗漏。"
        f"已结束但完整起止不在资源样本内的任务attempt数{len(resource['finished_attempts_not_fully_covered_by_resource_samples'])}。"
        f"完整记录：[资源/恢复回执](../results/{c.RUN_ID}/verification/resource_recovery_audit.json)、[逐流](../results/{c.RUN_ID}/verification/resource_streams.tsv)、[逐attempt](../results/{c.RUN_ID}/verification/task_attempts.tsv)。")
    text_atomic(report,report.read_text().replace('<!-- RESOURCE_SECTION -->',section))
    handoff=f'''# V16-3D 已交付并停止

交付UTC：{c.now()}。原六张36份既有新旧token、30扰动分层完成；900项旧整数回归全部一致，37,800行逐患者/语义表及独立患者等权/连接核验通过。

**一次裁决：保留v3为开发定义，正式采用=false；继续暂缓V16-4。** 开发面板新增A内部17/20、界面70/190有测，S8/S10/S17和120状态对未测；55个已测界面仅1人。未测背景对应全356新增内部面积11.91%、界面37.43%；不是已稳定。两个人数完整界面对角保留4.33%和20.63%。无独立验收阈值依据；不从结果追设门。

- [完整报告](V16_3D_STATE_STRATIFIED_RELIABILITY_REPORT.md)
- [开发裁决](../results/{c.RUN_ID}/development_decision.json)
- [210背景覆盖缺口](../results/{c.RUN_ID}/training_panel_coverage_gaps.tsv)
- [开发逐患者计数](../results/{c.RUN_ID}/training_patient_semantic_counts.tsv) / [旧参考计数](../results/{c.RUN_ID}/old_reference_patient_semantic_counts.tsv)
- [完整可靠性/全356连接](../results/{c.RUN_ID}/training_panel_full356_reliability_join.tsv)
- [整数核验](../results/{c.RUN_ID}/verification/independent_integer_verification.json) / [汇总连接核验](../results/{c.RUN_ID}/verification/independent_summary_reductions.json) / [资源恢复](../results/{c.RUN_ID}/verification/resource_recovery_audit.json)
- [真实工作单](../protocol/V16_3D_EXECUTION_WORK_ORDER.md)

唯一必要建议及缺失的阈值/人数依据详见报告第8节；建议未执行、未授权。原ARI/支持72/匹配/shift负结果保持。没有新增几何/fit/bootstrap/WSI访问，全部20/190背景保留。确认6患者全部WSI持续封存；V16-4草案未生成，Freeze A/B、细胞/motif/OS未启动。本次交付后停止。
'''
    text_atomic(c.ROOT/'reports/V16_3D_HANDOFF.md',handoff)
    navigation=f'''# V16-3D 已完成固定背景分层可靠性交付

{c.now()} 原六张36份新旧token、30扰动分层完成；900旧整数回归一致，37,800语义行与独立患者等权/全356连接核验通过。[完整报告](reports/V16_3D_STATE_STRATIFIED_RELIABILITY_REPORT.md)、[交付](reports/V16_3D_HANDOFF.md)，结果 `results/{c.RUN_ID}/`。

一次开发裁决：保留v3为开发定义，正式采用=false；证据不足以进入确认准备，V16-4继续暂缓。开发新增A内部17/20、界面70/190有测；S8/S10/S17与120对未测，55有测界面仅1人。未测为NA，全部背景保留。原ARI/支持72/匹配/shift负结果不改判。

唯一必要补证建议在报告第8节，未执行、未授权；独立验收阈值/人数依据缺失，不追设门。唯一full seed11固定；确认6患者全部WSI封存，selected_G=null，Freeze A/B/细胞/motif/OS未启动。V16-3C未重跑，本次有界交付完成后停止。资源结论仅覆盖已监控区间，历史与本次缺口保留。

以下为按时间保留的历史导航；先前“3D仅准备/已登记”是当时状态，不覆盖本段。修改前原文见 `provenance/{c.RUN_ID}/before/`；导航均备份后原子替换。

'''
    for name in ('AGENTS.md','PROJECT_STATUS.md'):
        path=c.ROOT/name;text_atomic(path,navigation+path.read_text())
    text_atomic(c.ROOT/'README.md',f'''# ContextMotifSurv v1.6

2026-09-15：V16-3D固定背景分层可靠性诊断已完整交付并停止。30原扰动、900旧整数回归通过。

唯一候选：**mean-only / within-WSI PCA32 / G20 / P356 / full seed11**。v3保留为开发定义，正式采用=false；V16-4继续暂缓。确认6患者全部WSI持续封存。

- [V16-3D完整报告](reports/V16_3D_STATE_STRATIFIED_RELIABILITY_REPORT.md) · [交付索引](reports/V16_3D_HANDOFF.md)
- [当前状态](PROJECT_STATUS.md) · [阶段路线](ROADMAP.md)
- [210背景覆盖与全356连接](results/{c.RUN_ID}/training_panel_coverage_gaps.tsv)
- [V16-3C原交付](reports/V16_3C_ROLE_CONTRACT_REPORT.md) · [总指挥历史审计](reports/CONTROLLER_COMPLETION_AUDIT_20260915.md)
- [固定候选](protocol/DEVELOPMENT_CANDIDATE.yaml) · [V16-3D真实登记](protocol/registrations/{c.RUN_ID}.yaml)

开发面板新增A只覆盖内部17/20、界面70/190，55个已测界面仅1人；NA不视为稳定。原ARI/支持72/匹配/shift负结果保持，不追设通过阈值。唯一必要补证建议见报告第8节，尚未执行或授权。

迁移环境：`/data/yixuandai/project/envs/contextmotifsurv-migrated-v1/bin/python`；沿用无参数stdin启动器，CPU单核/库线程1。监控范围和遗漏见本次资源回执，不宣称全阶段零遗漏。V16-4/细胞/motif/OS及Freeze A/B未启动。
''')
    text_atomic(c.ROOT/'ROADMAP.md',f'''# 阶段路线

更新：2026-09-15。最新[完整报告](reports/V16_3D_STATE_STRATIFIED_RELIABILITY_REPORT.md)。

| 阶段 | 当前状态 |
|---|---|
| V16-0/1 | 资产/角色审计与单patch工程完成 |
| V16-2A–2I | 362WSI前端及全356开发/诊断完成；唯一within-WSI PCA32/G20/seed11固定 |
| 迁移 | 已完成并核验 |
| V16-3 | 验证完成；原ARI/支持72/匹配/shift负结果保持 |
| V16-3B | 392可测性任务完成 |
| V16-3C | 392几何/30扰动及汇总交付完成；本次未重跑 |
| V16-3D | 30缓存扰动按全部20/190背景分层、独立整数/汇总核验及交付完成；停止 |
| V16-4 | 继续暂缓；6确认患者全部WSI封存 |
| 细胞/motif/OS、Freeze A/B | 未启动/未完成 |

v3只保留开发定义，正式采用=false；未测/单患者背景和真实偏移流失仍限制可靠性判断。唯一必要补证建议与独立阈值/人数依据缺口见报告第8节；不自动执行，不新增诊断循环或确认访问。
''')
    # Check final artifacts exist and navigation/archive hard links are separated.
    before=c.ROOT/'provenance'/c.RUN_ID/'before'
    archives=[]
    for name in ('AGENTS.md','PROJECT_STATUS.md','README.md','ROADMAP.md'):
        archives.append({'file':name,'backup_exists':(before/name).is_file(),
                         'active_inode_distinct_from_backup':(c.ROOT/name).stat().st_ino!=(before/name).stat().st_ino})
    assert all(row['backup_exists'] and row['active_inode_distinct_from_backup'] for row in archives)
    c.write_json(c.RESULT/'delivery_receipt.json',{'UTC':c.now(),'status':'complete','comparisons_complete':30,
        'patient_semantic_rows':37800,'exact_legacy_integer_comparisons':900,'mismatches':0,
        'report':str(report),'handoff':'reports/V16_3D_HANDOFF.md','navigation_updated':True,'archive_protection':archives,
        'resource_observed_checks_passed':True,'resource_snapshot_UTC':resource['created_UTC'],
        'final_publish_outside_monitor':True,'decision':'retain_development_v3_defer_V16_4',
        'execution_stopped_after_bounded_delivery':True,'confirmation_all_WSI_remain_sealed':True})
