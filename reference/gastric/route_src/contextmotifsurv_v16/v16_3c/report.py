"""Deliver continuous evidence without inventing scientific pass thresholds."""
import pandas as pd
import numpy as np
from . import common as c
from .resource_audit import atomic_write_text

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def num(x,d=6):return 'NA' if x is None or pd.isna(x) else f'{float(x):.{d}f}'
def pct(x,d=3):return 'NA' if x is None or pd.isna(x) else f'{100*float(x):.{d}f}%'
def mean_n(values):return pct(values.mean())+f' (n={int(values.notna().sum())})'
def link(name,label):return f'[{label}](../results/{c.RUN_ID}/{name})'
def read(name):return pd.read_csv(c.RESULT/name,sep='\t')

def resource_paragraphs(resource):
    """Use the same audited evidence for draft and final report resources."""
    return [
        f"资源审计快照UTC：{resource['created_UTC']}。监控区间并发峰值{resource['observed_stream_interval_concurrency']['peak']}，单PID实际采样区间平均CPU峰{num(resource['actual_peak_sampled_PID_CPU_percent'],2)}%；记录流{resource['resource_stream_count']}条，已闭合{resource['closed_stream_count']}条，未闭合{len(resource['unclosed_streams'])}条。已观测资源检查状态：{resource['observed_checks_passed']}；comm/Command仅python检查={resource['checks']['all_recorded_raw_identities_python_only']}，affinity≤2检查={resource['checks']['all_recorded_affinities_at_most_two']}，已关闭流库线程证据为1的检查={resource['checks']['all_closed_stream_library_pools_one']}。库线程证据未确认流{len(resource['library_threads_unverified_streams'])}条，未确认不等于违规或已验证。启动器按stdin、单核和库线程环境1执行，无GPU。系统绘图进程的库线程记录基于环境和单核约束，未枚举线程池。完成及恢复按真实attempt和独立UTC进程流保留；不同sandbox相同PID不合并。", '',
        f"审计记录失败{resource['failure_record_count']}项、发生多attempt的任务{len(resource['recoveries'])}项，未结束attempt {len(resource['attempts_without_recorded_end'])}项；有结束时间但未被完整资源样本覆盖的attempt {len(resource['finished_attempts_not_fully_covered_by_resource_samples'])}项。未闭合流最后样本不视为进程退出；snapshot之后的新增流也不由该快照自动覆盖。", '',
        f"另登记未单独资源采样的操作组{len(resource['declared_unmonitored_operations'])}项，包括历史纯代码生成及本轮有界工程检查/文档操作；其未测峰值为NA，详见审计declared_unmonitored_operations和"+link('verification/controller_finalize_engineering_review_20260915.json','工程核验记录')+'。首CPU样本及不足250ms的速率区间保留NA。进程启动/import前、关闭后的采样外区间未完整覆盖，资源审计自身关闭监控后的JSON/TSV归档、资源段落及最终导航和交付回执写入不含在其采样尾内。不得据“监控范围无违规”声称全阶段零遗漏。最终资源与attempt状态以'+link('verification/resource_recovery_audit.json','资源恢复审计')+'和'+link('verification/task_attempts.tsv','逐attempt账本')+'为准。', '',
    ]

def generate():
    census=c.load_json(c.RESULT/'census_summary.json')
    stability=c.load_json(c.RESULT/'perturbation_summary.json')
    oracle=c.load_json(c.RESULT/'verification/replay_oracle.json')
    synthetic=c.load_json(c.RESULT/'verification/synthetic.json')
    topology=c.load_json(c.RESULT/'verification/compact_topology.json')
    denominator_fixture=c.load_json(c.RESULT/'verification/stability_denominator_fixture.json')
    reductions=c.load_json(c.RESULT/'verification/summary_reductions.json')
    resource=c.load_json(c.RESULT/'verification/resource_recovery_audit.json')
    decision=c.load_json(c.RESULT/'development_decision.json')
    assert census['complete_tasks']==392 and stability['comparisons_complete']==30
    assert oracle['passed'] and reductions['passed']
    assert synthetic['passed'] and topology['passed'] and denominator_fixture['passed']
    registration=c.load_json(c.RESULT/'registration_receipt.json')
    names={'training':'开发356','old_reference':'旧参考6'}
    paragraphs=[
        '# V16-3C 单一组织角色合同v3开发检验报告','',
        f"交付生成UTC：{c.now()}。392/392独特几何与30/30既有扰动全锚点比较完成；原356开发患者和6名旧参考严格分表。唯一候选mean-only1536 / within-WSI PCA32 / G20 / P356 / full seed11保持。",'',
        decision['conclusion'],'',decision['rationale'],'',
        '## 登记、执行与解释范围','',
        f"真实登记UTC：{registration['registered_at_UTC']}；工作单 [V16_3C_EXECUTION_WORK_ORDER.md](../protocol/V16_3C_EXECUTION_WORK_ORDER.md)，[版本明确合同](../protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_REGISTERED.md)，[登记配置](../protocol/registrations/{c.RUN_ID}.yaml)。362基线包含原六，不重复追加；另12既有局部seed和18既有真实偏移，总392。必要输入缺口0。",'',
        '全部输入为原缓存、冻结标签和区域。没有新scaler/PCA/KMeans拟合、bootstrap、WSI header或图像像素读取、UNI提取/K50拟合、偏移前端、参数搜索、人工评分或GPU计算；既有0.5µm支持栅格按合同完整读取计算。PCA仍仅在训练WSI残差学习方向，分配使用冻结全局训练均值/标准差投影，无逐WSI输出中心化。旧报告、登记、数组、原D和生产几何保留。v3仅写入本开发namespace；未写下游生产角色路径。', '',
        'v3 interior的含义是“可观测位置上的估计组织状态内部”。它不保证距所有真实生物内腔或组织边缘超过100µm。封闭合格patch背景可能包含大内腔，8邻接也可因对角缺口发生全局外连/封闭转换；本次不能识别其病理成因，也不称mask错误修复。若研究必须对所有真实内腔退让，当前缓存不能支持该区分。', '',
        'D的0.5µm真实support、每中心0.25µm²、112µm网格、半开物理变换、同状态region/RAG和100µm不变；未来物理图仍不得穿过D补集。host仅按同一WSI/版本内实际无序region实例对合并其原闭线段，并保持两侧region裁切，不增加接触、不填孔、不全片合并同S区域。B只排除无效侧同一实际边同时为封闭8邻接分量及合格patch背景的边，其余边保留；B只约束没有任何host缓冲命中的interior，interface/multi优先。', '',
        '原source缓存每条实际边含一个拓扑及一个互斥来源标签，仅6=2|4免退让；保留边必含1|8|16|32|64之一。因此旧来源邻域OR位集与121相交非空，严格等价于存在一条100µm内保留边。此处对保留类别取并集；没有使用“近hole且近background”的两个边际位交集。独立oracle直接重建同边联合属性检验该等价。', '',
        '## 全患者四类角色与两个变化来源','',
        '每患者一张既定WSI，真实面积先逐患者归约再等权。分位数用线性插值，零面积保留；缺失和零分母为NA。角色互斥且和为原D。原support上限保持原名；v3另名v3_retained_boundary_clearance_upper，不声称突破同一个数学上限。','']
    rows=[]
    for role in names:
        p=read(role+'_patient_roles.tsv');ds=census[role]['patient_equal']
        for version in ('old','v3'):
            for key,label in [('interior','内部'),('interface','界面'),('exclusion_multi','multi'),('exclusion_outer_other','outer/other')]:
                prefix=version+'_'+key;d=ds[prefix+'_fraction']
                rows.append([names[role],version,label,num(p[prefix+'_area_mm2'].sum()),pct(d['mean']),pct(d['p10']),pct(d['median']),pct(d['p90']),d['zero']])
    paragraphs += [table(['队列','合同','角色','总mm²','等权均值','P10','中位','P90','零面积人数'],rows),'']
    rows=[]
    for role in names:
        ds=census[role]['patient_equal']
        for version in ('old','v3'):
            for key,label in [('interior','内部'),('interface','界面'),('exclusion_multi','multi'),('exclusion_outer_other','outer/other')]:
                d=ds[version+'_'+key+'_area_mm2']
                rows.append([names[role],version,label,*[num(d[k]) for k in ('mean','p10','median','p90')]])
    paragraphs += ['下表为每患者绝对面积分布（单位mm²），与上表比例分布分别给出。','',
        table(['队列','合同','角色','等权均值mm²','P10 mm²','中位mm²','P90 mm²'],rows),'',
        link('census_summary.json','完整患者等权分布、面积及集中度汇总')+'。','']
    rows=[]
    for role in names:
        p=read(role+'_patient_roles.tsv');ds=census[role]['patient_equal']
        for key,label in [('added_interior','封闭背景边豁免→新增内部'),('added_interface','同region对host合并→新增界面'),('support_clearance_upper','原support上限'),('v3_retained_boundary_clearance_upper','v3保留边上限')]:
            d=ds[key+'_fraction'];rows.append([names[role],label,num(p[key+'_area_mm2'].sum()),pct(d['mean']),pct(d['median']),d['zero']])
    paragraphs += [table(['队列','量','总mm²','患者等权均值','中位','零面积人数'],rows),'',
        '同region对multi转为interface是定义决定的变化。开发界面均值的解析预测为7.506798%+25.739387%=33.246185%，实算与原整数分解一致；这项恒等不构成科学成功。真正需要判断的是新增内部支持和新增Core稳定性。有效观测面积没有增加。','']
    for role in names:
        p=read(role+'_patient_roles.tsv');part=census[role]
        paragraphs += [f"{names[role]}原有效总面积 {num(part['total_observed_area_mm2'])} mm²。新增内部非零患者 {part['added_interior_nonzero_patients']}；原内部为零而v3非零患者 {part['newly_nonzero_interior_patients']}。"+' '+link(role+'_patient_roles.tsv','逐患者角色及mm²')+'；'+link(role+'_deterministic_change_sources.tsv','逐患者变化来源')+'。','']
    paragraphs += ['## 新增内部的患者支持与面积集中度','',
        '全部20状态和190无序状态对保留；非零患者支持仅说明存在几何区域，不能代替细胞motif机会Q或OS统计功效。集中度按各患者绝对面积份额计算；最大份额、top5和HHI完整保存，另给按各患者D面积归一后的集中度，便于判断组织面积大小的影响。全队列面积为零的状态/状态对集中度为NA，中位集中度只用有定义项，不能把NA当零集中度。','']
    rows=[]
    for role in names:
        cs=census[role]
        for version in ('old','v3','added'):
            s=read(role+'_state_summary.tsv');pr=version+'_interior'
            rows.append([names[role],version,int(s[pr+'_nonzero_patients'].min()),num(s[pr+'_nonzero_patients'].median(),1),int(s[pr+'_nonzero_patients'].max()),pct(s[pr+'_max_patient_share'].median()),pct(s[pr+'_top5_patient_share'].median()),num(s[pr+'_HHI'].median(),4)])
    paragraphs += [table(['队列','内部合同/新增','支持人数最小','中位','最大','最大患者份额中位','top5份额中位','HHI中位'],rows),'']
    s=read('training_state_summary.tsv');rows=[]
    for r in s.to_dict('records'):
        rows.append(['S'+str(int(r['state_id'])),r['old_interior_nonzero_patients'],r['v3_interior_nonzero_patients'],r['added_interior_nonzero_patients'],num(r['added_interior_total_area_mm2'],3),pct(r['added_interior_max_patient_share']),pct(r['added_interior_top5_patient_share']),num(r['added_interior_HHI'],4)])
    paragraphs += [table(['状态','原内部支持','v3内部支持','新增内部支持','新增mm²','新增最大患者份额','新增top5份额','新增HHI'],rows),'']
    rows=[]
    for role in names:
        part=census[role]
        for label in ('old_interior','v3_interior','added_interior'):
            con=part['area_concentration'][label]
            rows.append([names[role],label,pct(con['absolute_area']['max_patient_share']),pct(con['absolute_area']['top5_patient_share']),num(con['absolute_area']['HHI'],4),pct(con['patient_support_normalized']['max_patient_share']),num(con['patient_support_normalized']['HHI'],4)])
    paragraphs += [table(['队列','量','绝对面积最大份额','top5','HHI','患者D归一最大份额','患者D归一HHI'],rows),'']
    rows=[]
    for role in names:
        pairs=read(role+'_state_pair_summary.tsv')
        for version in ('old','v3','added'):
            pr=version+'_interface';z=pairs[pr+'_nonzero_patients']
            rows.append([names[role],version,int(z.eq(0).sum()),int(z.min()),num(z.median(),1),int(z.max()),pct(pairs[pr+'_max_patient_share'].median()),pct(pairs[pr+'_top5_patient_share'].median())])
    paragraphs += [table(['队列','界面合同/新增','190对中零支持','支持人数最小','中位','最大','最大份额中位','top5中位'],rows),'']
    for role in names:
        paragraphs += [names[role]+'：'+link(role+'_state_summary.tsv','全部20状态')+'；'+link(role+'_state_pair_summary.tsv','全部190状态对')+'；'+link(role+'_patient_state_areas.tsv','逐患者状态面积')+'；'+link(role+'_patient_state_pair_areas.tsv','逐患者状态对面积')+'。','']
    paragraphs += ['## 原面板在分布中的位置','',
        '经验中秩百分位只对各自队列：训练面板三人对开发356；旧参考面板三人对旧参考6。原面板不是概率抽样，不追认其代表性。','']
    rows=[]
    for role in names:
        panel=read(role+'_original_panel_distribution_positions.tsv')
        for patient,g in panel.groupby('patient_id'):
            dd=g.set_index('metric')
            rows.append([patient,names[role],*[pct(dd.loc[x,'value'])+' / P'+num(dd.loc[x,'midrank_percentile'],1) for x in ('v3_interior_fraction','added_interior_fraction','v3_core_fraction')]])
    paragraphs += [table(['患者','对照','v3内部/百分位','新增内部/百分位','v3 Core/百分位'],rows),'',
        '## 原30项扰动：固定基线Core与新增Core的稳定性','',
        '全部原真实物理锚点均参与，0.5µm查询和实际面积保持。共同support覆盖分母为基线D，标签agreement分母为共同support；与原结果逐整数一致。单图host为region实例对，跨扰动同语义指内部同固定S、界面同无序S对，未重新匹配S，也不声称region实例身份稳定。','',
        '**新增Core固定A=基线Core_v3−基线Core_old。** 下表保留率和同语义率分母始终为各基线集合全部面积；扰动后invalid及outer/multi均非成功。共同Core条件同语义率独立单列。A为空为NA；各均值只纳入有定义的患者，并逐格注明n，未定义患者仍保留在原清单和逐患者表中。空间证据仅来自原六人（开发3、旧参考3），不能写成356患者全部空间稳定性验证。','']
    for role in names:
        f=read(role+'_perturbation_patient_metrics.tsv');rows=[]
        for (kind,variant),g in f.groupby(['kind','variant'],sort=True):
            rows.append([variant,len(g),*[mean_n(g[key]) for key in ('coverage','agreement','old_core_core_retention','old_core_same_semantic_retention','v3_core_core_retention','v3_core_same_semantic_retention','added_core_core_retention','added_core_same_semantic_retention','added_core_common_core_conditional_semantic_agreement')]])
        paragraphs += [f'原面板{role}（每变体3人等权）','',table(['变体','n','共同support','标签一致','原Core保留','原Core同语义','v3 Core保留','v3同语义','新增A保留','新增A同语义','A共同Core条件率'],rows),'']
    rows=[]
    for role in names:
        f=read(role+'_perturbation_patient_metrics.tsv')
        for variant,g in f.groupby('variant',sort=True):
            rows.append([role,variant,mean_n(g.added_interior_same_semantic_retention),mean_n(g.added_interface_same_semantic_retention),pct(g.added_core_same_semantic_retention.min()),pct(g.added_core_same_semantic_retention.max())])
    paragraphs += [table(['面板队列','变体','新增内部同S','新增界面同S对','新增Core同语义患者最小','最大'],rows),'']
    rows=[]
    for role in names:
        f=read(role+'_perturbation_patient_metrics.tsv')
        for variant,g in f.groupby('variant',sort=True):
            supported=g.added_core_support_retention
            core=g.added_core_core_retention
            same_role=g.added_core_same_role_retention
            semantic=g.added_core_same_semantic_retention
            rows.append([role,variant,*[mean_n(x) for x in (1-supported,supported-core,core-same_role,same_role-semantic,semantic)]])
    paragraphs += [table(['面板队列','变体','A失去support','A有support但被排除','A仍Core但角色改变','A同角色但S/S对改变','A同语义成功'],rows),'',
        '上表五类是新增A固定分母下的互斥去向。未保留Core包括失去support和仍可观测但变outer/multi；未保留同语义还包括interior/interface角色改变与同角色内S/S对改变。因此“1−同语义保留率”不能统称标签变化，也不能把失support位置从主要分母删除。五类患者内总和为1；它们描述可观测去向，不识别拓扑、标签或边界变化的因果贡献。','']
    rows=[]
    for role in names:
        f=read(role+'_perturbation_patient_metrics.tsv')
        for variant,g in f.groupby('variant',sort=True):
            rows.append([role,variant,*[mean_n(g[k+'_common_core_conditional_semantic_agreement']) for k in ('old_core','v3_core','added_core')]])
    paragraphs += [table(['面板队列','变体','原Core共同Core条件率','v3 Core共同Core条件率','新增A共同Core条件率'],rows),'',
        '这些条件率的分母只包含仍为Core的位置，与前表各基线全体分母不同；不能用条件率替换无条件同语义保留率。','']
    for role in names:
        paragraphs += [role+'：'+link(role+'_perturbation_patient_metrics.tsv','逐患者全部指标')+'；'+link(role+'_perturbation_baseline_set_metrics.tsv','基线固定分母面积/计数')+'；'+link(role+'_perturbation_role_transfers.tsv','内部/界面→invalid及全部角色转移')+'；'+link(role+'_perturbation_transfer_summary.tsv','转移分层汇总')+'。旧Core在v3扰动下的结果也在表中单列为old_core_under_v3。','']
    paragraphs += ['![v3支持、集中度与新增Core稳定性](../results/'+c.RUN_ID+'/figures/v16_3c_evidence.png)','',
        '图：开发356内部CDF、20状态新增内部支持及top5集中度；原六图新增Core无条件同语义率（实心）与共同Core条件率（空心），以及新增内部和新增界面的分解。开发和旧参考分别标色，未增加置信区间或事后通过线。'+link('figures/v16_3c_evidence.svg','可导出SVG')+'。','',
        '## 核验、资源及工程恢复','',
        f"主流式遍历全部{oracle['all_patch_integer_rows_checked']:,}个patch任务实例、{oracle['all_stream_support_pixels']:,}个有效中心实例（含同患者扰动，不能称独立样本）；逐patch原角色计数复现，同一几何中新合同对原Core语义的保持及仅允许的两种变更在全部中心强制核查。原36份（原六基线+30扰动）另与原生产token全量逐点对照；其余356份基线（353开发+3旧参考，不是开发356队列的同义词）的旧角色由冻结输入全量重放并与旧逐patch标量一致，再于固定首/中/末patch对照独立算法。所有region/RAG、D和真实面积沿用原对象，物理图未生成。",'',
        f"独立第二算法覆盖392份各固定首/中/末，共{oracle['oracle_patches']}个完整patch、{oracle['oracle_centres']:,}个中心位置（包含有效和无效中心）；逐闭线段和实际单位源边比较0差异。这是有界选取的patch核验，不是全部真实画布的第二次全点计算。旧全域拓扑缓存复用，另在含跨patch混合孔洞与对角外连的{topology['compared_canvas_cells']:,}格合成画布，用完整BFS对照压缩拓扑，0差异。全部任务逐patch整数与20/190状态键、原计数及面积归约另外核查；不同算式的标量复核覆盖患者面积/支持/集中度、固定分母、零/NA。30项全锚点比较中的原support与labels整数结果另与原回执一致。",'',
        link('verification/replay_oracle.json','392任务独立核验')+'；'+link('verification/synthetic.json','针对性合成oracle')+'；'+link('verification/compact_topology.json','跨patch拓扑')+'；'+link('verification/stability_denominator_fixture.json','新增Core分母反例')+'；'+link('verification/summary_reductions.json','独立标量归约')+'。','',
        *resource_paragraphs(resource),
        '## 原未达条件与当前裁决范围','',
        '原V16-3 ARI中位0.634416、支持72患者门0/100、合法匹配36/100和三种shift标签agreement条件未达全部保持。事后支持校准不算正式通过；v3改变角色可测性，没有修复字典重采样拆合或状态标签漂移，也不以面积单调增长抵消这些负证据。', '',
        '本阶段交付实际结果及是否建议保留v3的开发判断；本轮总指挥另行交付下一步方案和提示词，不自动启动下一科学阶段。', '',
        '**确认6患者全部WSI持续封存。** development_candidate.selected=true；selected_G=null继续表示最终组织验收未完成。v3正式采用=false；V16-4、细胞、motif、O/Q/F、null、OS以及Freeze A/B均未启动。','']
    atomic_write_text(c.ROOT/'reports/V16_3C_ROLE_CONTRACT_REPORT.md','\n'.join(paragraphs))
    return {'report':'reports/V16_3C_ROLE_CONTRACT_REPORT.md'}
