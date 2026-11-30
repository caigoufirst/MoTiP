"""Deliver existing ecology evidence; no fitting, outcomes, or source mutation."""
from evidence import *
import re

def tab(name):
    return pd.read_csv(track(OUT/(name+'.tsv')), sep='\t')

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |',
                      '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

def kcounts(x, col='modules'):
    return '；'.join(f'{int(k)} 类：{int(n)} 折' for k,n in x[col].value_counts().sort_index().items())

def main():
    assert shutil.disk_usage(DATA_ROOT).free > 75*1024**3
    ver=jread(OUT/'verification.json');figver=jread(OUT/'figure_receipt.json')
    assert ver['status']=='passed' and figver['status']=='complete'
    assert ver['code_sha256']==sha(CODE/'evidence.py')
    assert figver['code_sha256']==sha(CODE/'figures.py')
    info=jread(OUT/'atlas_dictionary_evidence.json');he=jread(OUT/'HE_cache_evidence.json')
    coverage=tab('atlas_module_coverage');members=tab('atlas_module_members')
    roles=tab('atlas_role_stability');geom=tab('atlas_role_geometry')
    dic=tab('outer_dictionary_stability');matches=tab('fold_module_matching')
    pairs=tab('pairwise_fold_ARI_summary');pairpatient=tab('pairwise_fold_patient_ARI')
    ecok=tab('outer_ecotype_counts');spatial=tab('patient_module_measurements')
    signed=tab('atlas_within_module_pair_summary');allpairs=tab('atlas_member_pair_evidence')
    source=tab('atlas_module_coverage_by_source');agreement=tab('atlas_fold_map_agreement')
    regions=jread(OUT/'representative_regions.json');receipts=jread(OUT/'representative_region_receipts.json')
    maps=jread(OUT/'fold_map_index.json')
    cohort=pd.read_csv(track(ROOT/'inputs/cohort.tsv'),sep='\t',usecols=['patient_id','row_index','source_id']).sort_values('row_index')
    assert len(members)==41 and len(coverage)==4 and len(dic)==120
    assert np.isclose(coverage.hard_area_mm2.sum(),info['total_area_mm2'])
    assert np.isclose(coverage.member_area_mm2.sum(),info['total_area_mm2'])
    alignment=[]
    for spec in maps:
        slot=spec['slot'] if 'slot' in spec else maps.index(spec)
        q=matches[matches.slot==slot];mapped=set(q.loc[q.matched,'atlas_module'])
        missing=sorted(set(['M01','M02','M03'])-mapped)
        alignment.append(dict(slot=slot,evaluation=spec['evaluation'],modules=spec['k'],
            missing_atlas_modules=','.join(missing) or 'NONE',extra_fold_modules=int((~q.matched).sum()),
            heldout_source_ids=','.join(sorted(set(cohort.iloc[spec['test']].source_id))),
            matched_on_training_only=True,atlas_reference_not_independent=True))
    aligned=save('fold_module_alignment_summary',alignment)
    missing=aligned[aligned.missing_atlas_modules!='NONE']
    assert len(missing)==1 and missing.iloc[0]['slot']==26 and missing.iloc[0].missing_atlas_modules=='M02'
    assert aligned.extra_fold_modules.sum()==0
    stabrows=[]
    for ev in ['development','source']:
        for dataset in ['train','test']:
            q=pairs[(pairs.evaluation_a==ev)&(pairs.evaluation_b==ev)&(pairs.dataset==dataset)]
            stabrows.append(dict(evaluation=ev,dataset=dataset,fold_pairs=len(q),
                min_pair_patient_mean_ARI=q['mean'].min(),median_pair_patient_mean_ARI=q['mean'].median(),
                max_pair_patient_mean_ARI=q['mean'].max(),min_shared_patients=q['count'].min(),max_shared_patients=q['count'].max(),
                reason_if_missing='source heldout patient sets are disjoint' if len(q)==0 else ''))
    stability=save('crossfold_stability_summary',stabrows)
    eco=pd.read_csv(track(ROOT/'results/atlas/patient_ecotypes_and_module_R.tsv'),sep='\t')
    assert len(eco)==345 and len(eco.columns)==7
    eco=eco.rename(columns=dict(zip(eco.columns[3:],['M01','M02','M03','OTHER'])))
    erows=[]
    for name,q in eco.groupby('ecotype'):
        erows.append(dict(ecotype=name,patients=len(q),**{m:q[m].mean() for m in ['M01','M02','M03','OTHER']}))
    ecosum=save('patient_ecotype_summary',erows)
    held=agreement[agreement.dataset=='heldout']
    jrows=[]
    for (ev,m),q in held.groupby(['evaluation','module']):
        jrows.append(dict(evaluation=ev,module=m,patient_instances=len(q),measurable_instances=int(q.area_Jaccard.notna().sum()),
            mean_area_Jaccard=q.area_Jaccard.mean(),reference_is_full_atlas=True,independent_validation=False))
    jacc=save('atlas_alignment_descriptive_summary',jrows)

    covrows=[]
    for r in coverage.iloc[:3].itertuples():
        covrows.append([r.module,r.hard_present_patients,r.hard_R_ge_0p001_patients,r.member_R_ge_0p001_patients,
            f'{r.hard_area_mm2:,.1f}（{r.hard_pooled_area_fraction:.2%}）',
            f'{r.member_area_mm2:,.1f}（{r.member_pooled_area_fraction:.2%}）',r.sources_with_hard_presence])
    covtable=table(['模块','硬分配域 > 0 患者','硬域 R ≥ 0.1% 患者','成员自身面积 ≥ 0.1% D 患者','硬分配域 mm²（汇总占比）','成员自身 mm²（汇总占比）','出现来源 / 21'],covrows)
    pairtable=table(['模块','成员对总数','正相关','负相关','不可测','相关系数中位数'],[
        [r.module,r.pairs,r.positive_spatial_pairs,r.negative_spatial_pairs,r.unmeasurable_pairs,f'{r.spatial_correlation_median:.4f}']
        for r in signed.itertuples()])
    moran=spatial.groupby('module').Moran_I.agg(['count','median'])
    morantable=table(['模块','可测患者 / 345','模块分数 Moran I 中位数'],[
        [m,int(moran.loc[m,'count']),f'{moran.loc[m,"median"]:.3f}'] for m in ['M01','M02','M03']])
    ktable=table(['已有表示方式','患者重分折：25 折','来源留出：5 折'],[
        [m,kcounts(dic[(dic['mode']==m)&(dic.evaluation=='development')]),kcounts(dic[(dic['mode']==m)&(dic.evaluation=='source')])]
        for m in ['MEM0','ROLE_M','ROLE_T','ROLE_MT']])
    sttable=table(['比较','有共同患者的折对','每折对共同患者','折对内逐患者等权平均 ARI：最小 / 中位 / 最大'],[
        [('患者折' if r.evaluation=='development' else '来源折')+('：共同训练患者' if r.dataset=='train' else '：共同留出患者'),
         r.fold_pairs, 'NA' if r.fold_pairs==0 else f'{int(r.min_shared_patients)}–{int(r.max_shared_patients)}',
         'NA：留出患者互不重叠' if r.fold_pairs==0 else f'{r.min_pair_patient_mean_ARI:.4f} / {r.median_pair_patient_mean_ARI:.4f} / {r.max_pair_patient_mean_ARI:.4f}']
        for r in stability.itertuples()])
    etable=table(['患者生态型','患者数','平均 M01 R','平均 M02 R','平均 M03 R'],[
        [r.ecotype,r.patients,f'{r.M01:.2%}',f'{r.M02:.2%}',f'{r.M03:.2%}'] for r in ecosum.itertuples()])
    s02=geom[geom.leaf.str.startswith('S02:')]
    roletable=table(['S02 角色','所属模块','局部 parent 占所在窗 D 的均值','归一化接触 C 度','归一化近邻 P 度'],[
        [r.leaf,members.set_index('leaf').loc[r.leaf,'module'],f'{r.local_window_D_fraction:.3f}',f'{r.C_degree_normalized:.3f}',f'{r.P_degree_normalized:.3f}']
        for r in s02.itertuples()])
    pp=pairpatient[(pairpatient.evaluation_a=='development')&(pairpatient.evaluation_b=='development')&(pairpatient.dataset=='test')]
    illustrative=allpairs[(allpairs.leaf_a=='S05:R00')&(allpairs.leaf_b=='S05:R01')].iloc[0]
    b=info['selected_candidate'];areas=coverage.set_index('module')
    sourcecounts=source[source.module=='M01'];nsmall=int((sourcecounts.patients<5).sum())
    recs={r['module']:r for r in receipts}
    regtable=table(['模块 / 患者','窗口','中心 448 μm 方窗 D 覆盖','原图 C 接触 / P 近邻边','实测接触示例'],[
        [f"{r['module']} / {r['patient_id']}",r['window_id'],f"{r['coverage']:.2%}",
         f"{recs[r['module']]['C_edges']} / {recs[r['module']]['P_edges']}",sample]
        for r,sample in zip(regions,['S04:R01–S13:R01：218.5 μm','S02:R02–S08:R01：202.5 μm','S07:R00–S11:R01：109.5 μm'])])
    jt=table(['折类型','M01 平均面积 IoU','M02 平均面积 IoU','M03 平均面积 IoU'],[
        [label]+[f'{jacc[(jacc.evaluation==ev)&(jacc.module==m)].iloc[0].mean_area_Jaccard:.4f}' for m in ['M01','M02','M03']]
        for ev,label in [('development','患者留出'),('source','来源留出')]])
    report=f'''组织生态证据复核｜2026-10-09

**目前已得到患者重分折下高度可重复的三个组织空间统计模块；尚不能把它们统称为三个已跨来源稳定、经病理确认的组织生态环境。** M01 更应视为广泛的空间相关模式分组，M02、M03 的成员之间有较一致的正向邻接关联，但是否对应特定组织学生态仍待确认。下面的判定完全不依赖预后、C-index 或显著性。

本次只读现有 345 患者、21 个 TCGA 来源代码的组织数据、全开发图册，以及原 25 个患者外折和 5 个来源外折共 120 份表示字典。没有重新拟合、补充搜索或启动 PT4。全图册仅用于描述和固定命名；跨折复现证据另列，不能混为一谈。预先固定的复核规则见 [本轮协议]({ROOT}/protocol/ecology_evidence_20261009.md)。

**1. 得到了哪些局部模块，各自含哪些状态和角色？**

固定全图册 `ROLE_MT` 的 20 个 S 状态产生 41 个 S×role 叶节点，组成 3 个模块。S 是冻结的 UNI 组织状态；R 是在同一 S 内根据形态/UNI 与空间拓扑联合划分的角色，尚无病理命名。

| 模块 | 精确成员 | 角色数 |
| --- | --- | --- |
| M01 | S00、S01、S03、S04、S06、S09、S10、S12、S13、S14、S15、S16、S18，各含 R00 与 R01 | 26 |
| M02 | S02:R00、S02:R02；S08:R00/R01；S19:R00/R01 | 6 |
| M03 | S02:R01；S05、S07、S11、S17，各含 R00 与 R01 | 9 |

`OTHER` 是预留未分离通道，本图册成员与面积均为 0，不是第四个模块。除 S02 跨 M02/M03 外，同一 S 的全部角色都在同一个模块中，因此当前宏观分组主要体现 S 状态组合，不能称作 41 种独立生态环境。详见 [全部成员与面积](atlas_module_members.tsv)。

R00/R01/R02 是该字典内的标识，不能直接解释成“边界/中心/桥接”，也不能按编号跨折合并。可以依据实际测量描述角色。例如 S02 三个角色的几何拓扑概要如下：

{roletable}

这些均值先在患者内按角色观察面积加权，再对可测患者等权；局部 parent 指同一 S 的模型组织区域在该窗内的部分。S02:R02 在图册中对应较高局部面积占比和 C 接触度、较低 P 近邻度的组合，而不是已确认的组织学类别。完整 41 角色的形状、面积和拓扑量见 [角色测量表](atlas_role_geometry.tsv)。跨折角色数变化仍明显：S02 的三角色结构只在 4/25 患者折、1/5 来源折出现，其余为两角色；所以 S02:R01 单独进入 M03 的细分证据弱于三大模块的患者折复现证据。

**2. 在切片上是否形成有规律的组织组合？共定位与相关模式相似必须分开。**

当前模块算法对“各成员与所有其他成员的有符号空间相关行向量”进行 Ward 聚类。相关量来自相邻、非重叠的 448 μm 窗口，在每位患者内计算后患者等权汇总。它不是只对正相关边聚类。因此，同模块表示相关模式相似，不保证两个成员在同窗出现、彼此接触，甚至不保证两者之间的相关系数为正。

本轮逐一保留所有成员对，模块内部结果如下。正/负是点估计符号，没有进行新的显著性检验或根据符号筛选模块。

{pairtable}

M01 中 185/325 对为负值，不能称为“26 种角色一致共定位”的环境。M02 的 15/15 对为正；M03 的 36 对中 34 正、1 负、1 不可测，因此 M02/M03 更支持成组邻接关联候选。正相关强度也并非都大：M02 最低仅 0.0010。负值可能受组织组成的闭合约束影响，不能直接解释为生物排斥；不可测值保留为 NA，不能当成零相关或反证。

![成员间有符号空间相关，按模块排列](member_spatial_correlation.png)

图中显示范围为 ±0.25，超过范围的值仅在颜色上截断，完整数值见 [全部 820 个成员对](atlas_member_pair_evidence.tsv)。对角线自身空间相关不作为跨成员共定位证据。

模块的窗口面积分数在切片上有明显空间连续性：

{morantable}

Moran I 描述的是模块总分的空间自相关，并非模块内部每对成员的同窗混合。恒定分数或不可测患者保留为 NA。另一个描述量是相邻窗同模块比例减去固定标签计数下随机排列的期望，其患者中位数为 {spatial.drop_duplicates('patient_id').adjacency_excess.median():.3f}，最小值为 {spatial.adjacency_excess.min():.3f}；负结果同样保留于 [逐患者表](patient_module_measurements.tsv)。这些是空间结构描述，不是新的假设检验。

证据层次具体分为：

1. **实际区域中的共现/接触**：在同一个真实 448 μm 支持域 D 内看到多个当前状态或角色，是该尺度的同窗共现；原始 parent 图的 C 边表示两块模型组织区域存在正长度的实际公共边界，P 边表示不接触但距离不超过 112 μm。P 不能算作 C 接触。这些是可定位的几何事实，尚不等于特定细胞或病理组织类型的互作。
2. **跨相邻窗的统计空间关联**：相邻窗口一侧的成员多时，另一侧的另一成员也多，不要求两者在同窗。例：M03 的 S05:R00–S05:R01 邻接相关为 +{illustrative.W_spatial_correlation:.3f}（{int(illustrative.measurable_patients)} 位可测患者）；两者同时出现的窗口 D 面积占比对全部 345 患者等权平均仅 {illustrative.same_window_positive_area_fraction_mean:.4%}。两项统计的可测人群/分母不同，但已足以说明不能把邻接相关当成同窗混合。
3. **相关模式相似**：与其他成员的关联方向相似，即可分在同模块，即使两者彼此相关为负。例如 M01 的 S04:R01–S13:R01 全局邻接相关约 −0.064，却在下面实例中真实接触 218.5 μm。这也说明总体负相关不代表任何局部都不接触。

组织状态在一个组织位置上的标签互斥，所以“同像素重叠”不是这里适用的共定位定义。同窗共现采用成员面积 > 0，同时保留两成员各占窗 D 至少 1% 的固定描述口径；未进行丰度校正的共现零模型检验，不能声称已证明富集或相互作用。

**代表性区域图**

![三个固定模块的真实区域、角色与模块分布](representative_module_regions.png)

每行依次为：1.344 mm × 1.344 mm 邻域的 S 状态图；中心 448 μm 方窗的角色图及原图 C 接触边界（黑线）；相同邻域的模块硬分配域。白色是 D 外，不是一个组织状态。S 分辨率为 112 μm，D 几何支持分辨率为 0.5 μm；细密支持边界不意味着进行了细胞级分割。

{regtable}

例如 M02 的 S02:R02–S02:R00 在该窗口距离为 112 μm，只是 P 近邻，没有 C 边；M03 的 S07:R00–S11:R00 也是这一情况。全部原始边、边界长度和来源见 [区域接触表](representative_region_contacts.tsv)，坐标和 WSI 身份见 [区域回执](representative_region_receipts.json)。

代表窗在查看结果前已固定选择规则：在该模块硬分配窗口中，取最接近患者等权平均角色组成的真实窗口，采用平方根组成距离；并列按 D 面积、患者键、窗口号。没有按结局、图是否漂亮或病理印象筛图。三处恰好都来自 BR，因此这些图**不能单独证明跨来源可重复**。M01 范围广、异质性强，单一代表区只展示其中若干成员，不表示 26 个成员通常同处一窗。所有患者和窗口仍保留在统计中。

这些代表区是实测状态/角色地图；对应原始 WSI 路径当前不可用，无法在本轮给出这些同位置区域的 H&E 底图。没有用合成图或别处小图替代。

**3. 覆盖患者、组织面积，以及跨训练折和来源的稳定性。**

345 患者的总实际 D 面积为 {info['total_area_mm2']:,.1f} mm²。先明确两种面积：成员自身面积是该模块所有叶节点的实际 D 面积总和；硬分配域则把每个非重叠 448 μm 窗的全部实际 D 交给总成员面积分数最高的模块，平分按固定键顺序。后者可含其他模块的少量成员。

{covtable}

患者可以同时包含多个模块，所以各模块患者数不能相加作为独立患者总数。硬域 > 0 是任意覆盖口径，R ≥ 0.1% 另列，避免把很小残余当成有充分覆盖。硬域面积和成员面积各自加总都严格等于总 D。表中面积占比按全队列面积汇总；患者等权平均硬域 R 则为 M01 {areas.loc['M01','hard_equal_patient_mean_R']:.2%}、M02 {areas.loc['M02','hard_equal_patient_mean_R']:.2%}、M03 {areas.loc['M03','hard_equal_patient_mean_R']:.2%}，二者不能混用。详见 [模块覆盖](atlas_module_coverage.tsv)。

![21 个来源的实际 D 面积模块组成](module_area_by_source.png)

图是冻结全图册的描述性来源分布，不是来源留出的独立结果。“在来源中出现”也不等于各来源比例相同或结构已独立复现。21 个来源中 {nsmall} 个不足 5 人，有多个来源仅 1 人；各来源成员相关仍要求至少 max(5, ceil(0.1×来源人数)) 位可测患者，因此小来源往往无法估计。完整 [来源覆盖](atlas_module_coverage_by_source.tsv)、[来源成员对及可测支持](atlas_pair_evidence_by_source.tsv) 均保留，无小来源删除或补零。来源是 TCGA 的来源代码，不代表已完成外部独立队列验证。

全图册的 3 模块选择 silhouette 为 {b['silhouette']:.3f}；20/20 次患者 bootstrap 有效，ARI 中位数为 {b['median_ARI']:.3f}，19 次为 1，另一次为 {min(b['bootstrap_ARI']):.3f}。**此模块 bootstrap 固定既有角色字典和活跃成员集，只重算患者相关矩阵和模块聚类，不能当作从 UNI 到角色再到模块的全链重建。** 角色层另有既存 10 次患者 bootstrap，会重估角色变换和聚类；全图册各 S 所选角色的中位 ARI 范围为 {roles.bootstrap_ARI_median.min():.3f}–{roles.bootstrap_ARI_median.max():.3f}。内部 bootstrap 稳定与跨折恢复相同分组是两个问题。

本次同时保留各既定表示方案的结果，不能只挑最稳定的一套来声称与表示方法无关：

{ktable}

MEM0 是 S 状态级模块，ROLE_M 为形态/UNI 角色，ROLE_T 为拓扑角色，ROLE_MT 为两者联合。ROLE_MT 在 25/25 患者折均为三模块，折内 bootstrap 中位 ARI 的范围为 0.855–1.000；ROLE_M 的模块数变化到 2–8，MEM0 多为四模块。故“三模块”是当前 ROLE_MT/ROLE_T 下可重复的结构，并非所有表示定义下唯一的生物分类。详见 [120 字典完整结果](outer_dictionary_stability.tsv) 和 [逐状态角色稳定性](outer_role_stability.tsv)。

进一步直接比较各 ROLE_MT 折字典对**同一患者、同一物理窗口**的分区，用标签置换不变的 ARI，不以 R00/M01 字面编号对齐。先逐患者算窗口 ARI，再在每个折对内患者等权：

{sttable}

共同留出的 250 个患者折对来自不同重复；每对只有 6–22 个共同患者，同一患者和相互重叠的训练集会重复出现，因此不是 250 次独立外部验证。上述最小 0.9826 是“折对内患者平均”，不是所有患者均超过它；单个患者/折对的最小 ARI 为 {pp.window_ARI.min():.4f}。主证据是患者重分折下空间分区高度可重复，且这一结论以共享冻结 S/UNI 为条件。

来源留出中 4/5 折为三模块，但**排除 BR 的 107 位患者，只用其余 238 位训练时，得到两模块：M01 与 M02 的主体合并，另一模块保留 M03 的 S05/S07/S11/S17 主体。** 此时 S02 为两角色并归入合并组；不是 M03 的精细成员完全不变。该折内部 bootstrap 中位 ARI 仍为 1，显示“稳定地得到两类”不等于“稳定恢复全图册三类”。五来源折留出患者互不重叠，没有可直接比较的共同来源留出患者 ARI，明确保留 NA。见 [缺失/额外模块表](fold_module_alignment_summary.tsv)：该折显式缺失独立 M02，未强迫拆成三类。

另以每一折的训练患者面积重叠进行一对一匹配，用全图册作为可读坐标系，得到以下留出患者面积 IoU：

{jt}

**此表只用于描述差异，不能当作独立留出验证**：匹配使用训练患者，但作为参考的全图册曾使用全部开发患者。缺失模块保留为缺失；并集面积为零时 IoU 为 NA。完整折内匹配和逐患者原值见 [模块匹配](fold_module_matching.tsv)、[图册一致性](atlas_fold_map_agreement.tsv)。真正的跨折分区比较是前面的共同留出窗口 ARI，仍受共享冻结表示和重叠训练集限制。PT4 全表示重建尚未启动。

**4. 目前有哪些组织学解释依据，哪些仍需病理医生确认？**

目前可靠的依据是：冻结组织 patch 特征定义的 S 状态、真实 D 内的状态/角色位置、原 parent 图的接触或近邻关系、逐患者几何拓扑测量，以及已有真实 H&E 小图。它们足以支持“组织空间模式可观察、宏观分区在患者折下重复”，尚不足以把整个模块命名为“肿瘤生态、免疫生态、间质生态”。

现有病理图板共 72 个槽位、69 张真实 H&E；在本轮 345 患者队列内能重新定位的仅 24 张，来自 BR-7703 与 CD-8524 两位患者。按当前 patch_id → 当前 parent/S → 冻结角色重新映射后，M01 为 17 张、M02 为 2 张、M03 为 5 张。旧图板的 global_state_id 来自旧字典，本次没有将其当作当前 S00–S19。

![当前身份重新映射的真实缓存 H&E 示例](cached_HE_examples.png)

每模块按固定中性 panel_id 顺序展示最前两张，每张真实核心宽 112 μm，图中标尺 20 μm。这些是可追溯缓存示例，不是上面三处代表区的同位置 H&E，也不是覆盖所有状态的病理抽样。M01 两例均为 S12:R00，M02 两例为 S19 的两个角色，M03 两例分别为 S11:R01 与 S07:R01；这些少量图像不能代表整个模块的所有成员。见 [24 张身份映射](mapped_cached_HE.tsv) 和 [H&E 来源、SHA 与审阅状态](HE_cache_evidence.json)。

可访问的原图板记录为 `pending_external_review`、审阅者 0、`pathology_validation_complete=false`，评分表为空。本轮没有获得病理医生对当前 20 个 S、41 个角色或 3 模块的命名确认，也没有审阅者一致性或跨来源同位置 H&E 核验结果。该结论限于当前可访问的审阅资产，不能替代正式病理审阅。

后续若要将统计模块提升为组织学生态环境，缺口主要在于：固定当前定义后取得多来源同位置区域 H&E，盲法确认 S/角色的组织学含义及实际组合，记录阴性例与审阅者一致性；随后在独立来源检验这些固定定义。此处记录的是证据缺口，本轮未追加病理命名、扩大 K 搜索或开启新表示重建。是否有预后关联是另一个问题，不能作为模块存在或不存在的判据。

**患者生态型另列：它不是切片局部生态模块。**

局部 M01–M03 指组织区域的组成模式，一位患者可同时拥有多个模块。患者 E01–E04 则由该患者的整张组织模块 R 向量取平方根后聚类得到，一位患者在本图册中只分到一个 E 型；两层不能互换。

{etable}

这些是全开发图册的描述性分型，例如 E04 的平均组织面积几乎都是 M01，E02 更混合。现有患者外折生态型数为 {kcounts(ecok[ecok.evaluation=='development'],'k')}；来源外折为 {kcounts(ecok[ecok.evaluation=='source'],'k')}。因此**四个患者生态型尚不能称为稳定分类**，也不能把各折同名 E01 当作同一生物型。这与局部 ROLE_MT 三模块的高患者折重复性并不矛盾。见 [患者生态型汇总](patient_ecotype_summary.tsv)、[各折型数](outer_ecotype_counts.tsv)。本轮未用生存、风险系数、临床显著性为患者型赋予“高低危”意义。

**交付与核验**

全部新产物保存在本轮新根，实际数据位于 `/data1/yixuandai/pure_tissue_ecology_20261008/ecology_evidence_20261009`；所有负相关、不可测、小来源、缺失模块和不稳定分型均保留。组织比例、成员面积、原有实例密度与空间块定义不改；本次没有重算或修改原密度/空间块。原 30 外层训练范围、模型与历史对照保持不变。没有接入 CellViT 或细胞特征。

345 患者的冻结图册赋值、硬域面积守恒、成员面积守恒均通过；原空间相关矩阵逐值复现；20 次 ARI 与库实现交叉核对通过。3 个代表区的实际 D 面积和角色组成复现，15 条 C 边的绘制长度与原图一致。首次测量核验 532 份输入身份未变，绘图核验 58 份输入身份未变；本次交付再次检查测量清单的路径、大小、mtime、inode 身份及脚本 SHA。身份核对不冒充对全部历史大文件的重新逐字节哈希。

可复用的数字表说明见 [数据字典](DATA_DICTIONARY.md)，完整性回执见 [COMPLETE.json](COMPLETE.json)。四图均同时提供 PNG、PDF 与 SVG；例如 [代表区 PDF](representative_module_regions.pdf)、[H&E PDF](cached_HE_examples.pdf)。
'''
    (OUT/'ECOLOGY_REPORT.md').write_text(report,encoding='utf-8')
    data='''本轮表格口径｜2026-10-09

所有 TSV 的空数值表示 NA，不是零。面积 mm²，接触长度/近邻距离 μm，比例为 0–1。患者平均和面积汇总不可互换。每个文件均保留全部固定分析对象，不按结局或显著性筛选。

| 文件 | 行单位与主要口径 |
| --- | --- |
| atlas_module_members.tsv | 当前图册的一个 S×role 叶节点；实际成员面积与出现患者。R 编号仅限本字典。 |
| atlas_module_coverage.tsv | 一个模块；hard 是最高总成员分数窗口的全部 D，member 是成员自身面积；0.001 是患者 D 的 0.1%。OTHER 单列。 |
| atlas_module_coverage_by_source.tsv | 来源×模块；pooled_area_fraction 按来源 D 汇总，equal_patient_mean_R 患者等权。 |
| patient_module_measurements.tsv | 患者×模块；Moran 为模块总分空间自相关。same_module_edge_fraction 和 adjacency_excess 是患者级量，在模块行中重复，聚合时需先去重患者。 |
| atlas_member_pair_evidence.tsv | 41 叶节点中无序不同成员对，共 820 对。W_spatial_correlation 为可测患者等权，至少 35 位可测才有总体值。same_window_positive_area_fraction_mean 为两成员均 > 0 的窗口 D 面积比例，再对全部 345 患者等权；each_ge1pct 为两者各占窗 D 至少 1%。这些分母不同。 |
| atlas_within_module_pair_summary.tsv | 模块内无序成员对的正/负/零/NA 计数。没有显著性检验；负值不是组织学排斥。 |
| atlas_pair_evidence_by_source.tsv | 来源×成员对；保留可测患者数与预设最低支持。支持不足时 NA。 |
| atlas_role_geometry.tsv | 叶节点×实测几何拓扑描述；每位患者内按 observation 面积加权，再在可测患者间等权。parent_area 是全 parent 面积，local_window_D_fraction 是该 parent 的窗内面积 / 所在窗 D，不是整模块 R。 |
| atlas_role_stability.tsv | 全图册每个 S 的所选角色数、既存 bootstrap 结果与 silhouette。 |
| outer_dictionary_stability.tsv | 4 表示模式×30 外层范围，共 120 行；module_members 为该折自身成员列表，不能按标签字面与其他折对齐。 |
| outer_role_stability.tsv | 外折×角色模式×S 状态；保留角色数变化及未分离情况。 |
| pairwise_fold_patient_ARI.tsv | 折对×共同患者×train/test；ARI 比较同一物理窗口的原分区，不需匹配。每窗等权，后续患者等权。不是 250 份独立验证队列。 |
| pairwise_fold_ARI_summary.tsv | 折对×train/test；mean/median/min/count 汇总逐患者 ARI。 |
| crossfold_stability_summary.tsv | 同类型折之间的折对均值分布。来源折没有共同留出患者，显式保留 NA 与原因。 |
| fold_module_matching.tsv | 折模块→全图册模块的训练患者等权面积重叠一对一匹配；OTHER 固定映射，额外模块为 UNMATCHED。全图册不是独立参考。 |
| fold_module_alignment_summary.tsv | 每折缺失图册模块、额外模块与留出来源，显式列出 BR 留出折缺失 M02。 |
| atlas_fold_map_agreement.tsv | 折×患者×图册模块；dataset 使用 train/heldout。面积 IoU 的并集为 0 时 NA。area_agreement/window_ARI 为患者级量，在各模块行中重复。 |
| atlas_alignment_descriptive_summary.tsv | 以上表 heldout 行的可测数和平均面积 IoU，仅作全图册参考下的描述。 |
| source_heldout_module_coverage.tsv | 来源留出的患者×图册匹配模块；匹配未接触留出患者，参考图册仍是全开发，因此不能冒充完全独立验证。 |
| representative_regions.json | 固定组成距离规则选出的实际窗、角色组成、D 面积与覆盖。 |
| representative_region_receipts.json | 原 WSI 身份、中心/邻域绝对 μm 边界、C/P 边数。 |
| representative_region_contacts.tsv | 原 parent 图每条 C 接触或 P 近邻边；P 没有接触长度。不代表细胞接触。 |
| mapped_cached_HE.tsv | 24 张队列内真实 H&E 缓存的当前 patch/S/角色/模块对应与 SHA。unmapped_cached_HE.tsv 为空表示本轮这 24 张均成功对应，不表示全部旧图板都属于当前队列。 |
| patient_ecotype_summary.tsv | 全开发患者生态型人数与患者等权平均模块 R。E 与 M 是不同层次，生态型未跨折对齐。 |
| outer_ecotype_counts.tsv | 30 外折的既存患者生态型 K；空 status 表示原对象未储存该字段，不作为成功或失败判定。 |

atlas_fixed_assignments.pkl 与 frozen_outer_module_maps.pkl 保存既存模型的应用结果，便于按物理窗口复查；未重新学习任何字典。input_identity_manifest.json 是测量阶段读入路径的身份清单，原身份字段不含内容 SHA。delivery_manifest.json 对本轮交付文件另做 SHA256。图的原始构建代码在 audit/ecology_evidence_20261009/figures.py，数据复核代码在同目录 evidence.py；report.py 只汇总既有结果。
'''
    (OUT/'DATA_DICTIONARY.md').write_text(data,encoding='utf-8')
    original=jread(OUT/'input_identity_manifest.json')
    for path,old in original.items():assert identity(path)==old,path
    for r in he['selected']:
        assert sha(track(r['image_path']))==r['source_image_sha256']
    # Check deliverable links and actual figure files; images were visually reviewed.
    links=re.findall(r'\]\(([^)]+)\)',report)
    for link in links:
        if link=='COMPLETE.json':continue
        assert (OUT/link).resolve().is_file(),link
    from PIL import Image
    for name in ['representative_module_regions','cached_HE_examples','member_spatial_correlation','module_area_by_source']:
        with Image.open(OUT/(name+'.png')) as im:im.verify()
        assert (OUT/(name+'.pdf')).read_bytes().startswith(b'%PDF')
        assert '<svg ' in (OUT/(name+'.svg')).read_text()[:1500]
    for path,old in INPUTS.items():assert identity(path)==old,path
    delivery={p.name:dict(size=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.iterdir())
              if p.is_file() and p.suffix!='.log' and p.name not in ('COMPLETE.json','delivery_manifest.json')}
    write(OUT/'delivery_manifest.json',dict(files=delivery,
        code_sha256={p:sha(CODE/p) for p in ['evidence.py','figures.py','report.py']},
        protocol_sha256=sha(ROOT/'protocol/ecology_evidence_20261009.md')))
    write(OUT/'COMPLETE.json',dict(status='complete',utc=datetime.now(timezone.utc).isoformat(),
        report='ECOLOGY_REPORT.md',patients=345,source_codes=21,atlas_roles=41,atlas_modules=3,outer_dictionaries=120,
        source_fold_missing_module=dict(slot=26,heldout_source='BR',missing_independent_atlas_module='M02'),
        patient_ecotypes=4,patient_ecotypes_crossfold_stable=False,
        pathology_validation_complete=False,representative_regions_have_HE=False,
        new_fits=0,outcome_used=False,cell_features_used=False,PT4_started=False,
        original_measurement_inputs_identity_unchanged=len(original),selected_HE_sha256_verified=len(he['selected']),
        figures=4,figure_formats=['png','pdf','svg'],figures_visually_reviewed=True,
        report_links_checked=len(links),delivery_files_hashed=len(delivery),
        input_write_guard='new evidence output only; original inputs read-only',
        storage_root=str(OUT),data1_free_GiB=shutil.disk_usage(DATA_ROOT).free/1024**3,
        delivery_manifest_sha256=sha(OUT/'delivery_manifest.json')))
    stamp('ECOLOGY_REPORT_COMPLETE',report=str(OUT/'ECOLOGY_REPORT.md'),files=len(delivery),links=len(links))

if __name__=='__main__':main()
