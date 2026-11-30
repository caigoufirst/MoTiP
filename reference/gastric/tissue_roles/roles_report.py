"""J4/J5: structure first, patient-equal summaries and six prespecified figure groups."""
from common import *
import html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODELS=['CT/CLOSURE_FULL111/slot25','CT/OLD9/slot25','T/CLOSURE_FULL111/slot25','T/OLD9/slot25']
BLOCKS=['delta_eta_target_block','delta_eta_other_AP_or_composition','delta_eta_coarse_global','delta_eta_coarse_local_and_flags']
ARM_COLORS={'M':'#a44250','L':'#397bb2','R':'#439581'}
STRATA=[('Q_PCPC',1),('Q_PCPC',4),('Q_PCC',1)]
FIGS=[]
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':140})

def figsave(fig,name,caption):
    fig.tight_layout();fig.savefig(RUN/'figures'/(name+'.png'),bbox_inches='tight');fig.savefig(RUN/'figures'/(name+'.pdf'),bbox_inches='tight');plt.close(fig);FIGS.append(dict(name=name,caption=caption))

def markdown_table(d):
    if d.empty:return 'NA：没有满足预定条件的患者。\n'
    values=[]
    for row in d.itertuples(index=False,name=None):values.append('| '+' | '.join('NA' if pd.isna(v) else format(v,'.6g') if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join(values)+'\n'

def main():
    assert read(OUT/'J3_COMPLETE.json')['passed']
    rule=read(OUT/'RULE_LOCK.json');labels=frame(OUT/'edit_masks.tsv');seed=frame(OUT/'label_state_responses.tsv');patient=frame(OUT/'patient_results.tsv');paired=frame(OUT/'patient_paired_summary.tsv');reg=frame(OUT/'registered_type_changes.tsv');support=frame(OUT/'common_support.tsv');units=frame(OUT/'original_unit_covariates.parquet');cases=frame(RUN/'protocol/NODE_ROLE_CASES.tsv');members=frame(OUT/'unit_role_memberships.parquet');lock=read(OUT/'MASK_LOCK.json')
    complete=paired[paired.complete_all5];summary=[];source_summary=[]
    for keys,g in complete.groupby(['question_id','k','model_identity','contrast'],sort=False):
        summary.append(dict(zip(['question_id','k','model_identity','contrast'],keys),patients=len(g),sources=g.source_id.nunique(),mean_delta_eta=float(g.mean_delta_eta_contrast.mean()),median_delta_eta=float(g.mean_delta_eta_contrast.median()),mean_delta_risk_pp=float(g.mean_delta_risk_pp_contrast.mean()),positive=int(g.mean_delta_eta_contrast.gt(.001).sum()),negative=int(g.mean_delta_eta_contrast.lt(-.001).sum()),near_zero=int(g.mean_delta_eta_contrast.abs().le(.001).sum()),three_arm_all5_patients=int(g.three_arm_all5.sum())))
        for source,h in g.groupby('source_id'):source_summary.append(dict(zip(['question_id','k','model_identity','contrast'],keys),source_id=source,patients=len(h),mean_delta_eta=float(h.mean_delta_eta_contrast.mean()),mean_delta_risk_pp=float(h.mean_delta_risk_pp_contrast.mean())))
    summary=pd.DataFrame(summary);save('paired_comparison_summary.tsv',summary);save('source_comparison_summary.tsv',source_summary)
    # Type and structure descriptions retain all seed labels and first aggregate within patients.
    success=labels[labels.status.eq('executable')];typelabel=success.merge(reg,on=['mask_id','patient_id'],validate='many_to_many')
    typepatient=typelabel.groupby(['patient_id','question_id','k','arm','type_key'],dropna=False).agg(delta_count=('delta_count','mean'),original_count=('original_count','mean'),edited_count=('edited_count','mean'),registered_total_before=('registered_total_before','mean'),registered_total_after=('registered_total_after','mean'),original_allocation=('original_allocation','mean'),edited_allocation=('edited_allocation','mean'),seeds=('seed','nunique')).reset_index();typepatient=typepatient[typepatient.seeds.eq(5)]
    typepatient['delta_allocation']=typepatient.edited_allocation-typepatient.original_allocation
    typesummary=typepatient.groupby(['question_id','k','arm','type_key']).agg(patients=('patient_id','nunique'),mean_delta_count=('delta_count','mean'),mean_original_count=('original_count','mean'),mean_edited_count=('edited_count','mean'),mean_registered_total_before=('registered_total_before','mean'),mean_registered_total_after=('registered_total_after','mean'),mean_original_allocation=('original_allocation','mean'),mean_edited_allocation=('edited_allocation','mean'),mean_delta_allocation=('delta_allocation','mean')).reset_index();save('registered_type_patient_summary.tsv',typepatient);save('registered_type_summary.tsv',typesummary)
    mainpatients=patient[patient.model_identity.eq(MODELS[0])&patient.complete_all5];struct=[]
    for keys,g in mainpatients.groupby(['question_id','k','arm']):
        struct.append(dict(zip(['question_id','k','arm'],keys),patients=len(g),mean_split_old_parents=float(g.split_old_parents.mean()),mean_merged_new_parents=float(g.merged_new_parents.mean()),mean_parent_delta=float(g.parent_delta.mean()),mean_fragmented_original_S02_parents=float(g.fragmented_original_S02_parents.mean()),mean_emptied_original_S02_parents=float(g.emptied_original_S02_parents.mean()),mean_delta_eta=float(g.delta_eta.mean()),mean_delta_risk_pp=float(g.delta_risk730_pp.mean()),mean_target_block=float(g.delta_eta_target_block.mean()),mean_other_AP_composition=float(g.delta_eta_other_AP_or_composition.mean()),mean_coarse_global=float(g.delta_eta_coarse_global.mean()),mean_coarse_local_flags=float(g.delta_eta_coarse_local_and_flags.mean()),newly_outside_patients=int(g.any_new_outside.sum())))
    structure=pd.DataFrame(struct);save('structural_summary.tsv',structure)
    range_patient=seed.groupby(['patient_id','question_id','k','arm','model_identity']).agg(seed_count=('seed','nunique'),any_original_outside=('before_any_outside','any'),any_after_outside=('after_any_outside','any'),any_new_outside=('newly_any_outside','any'),mean_newly_outside_coordinates=('newly_outside_coordinates','mean'),mean_newly_outside_signed_eta=('newly_outside_signed_delta_eta','mean'),mean_newly_outside_absolute_share=('newly_outside_absolute_contribution_share','mean'),mean_input_delta_L1=('input_delta_L1','mean'),mean_input_delta_L2=('input_delta_L2','mean'),max_input_delta_Linf=('input_delta_Linf','max')).reset_index()
    range_patient=range_patient[range_patient.seed_count.eq(5)];save('input_range_patient_summary.tsv',range_patient)
    range_summary=range_patient.groupby(['question_id','k','arm','model_identity']).agg(patients=('patient_id','nunique'),patients_originally_outside=('any_original_outside','sum'),patients_with_new_outside=('any_new_outside','sum'),patients_all5_full_input_inside=('any_after_outside',lambda x:int((~x).sum())),mean_newly_outside_coordinates=('mean_newly_outside_coordinates','mean'),mean_newly_outside_signed_eta=('mean_newly_outside_signed_eta','mean'),mean_newly_outside_absolute_share=('mean_newly_outside_absolute_share','mean'),mean_input_delta_L1=('mean_input_delta_L1','mean'),mean_input_delta_L2=('mean_input_delta_L2','mean'),max_input_delta_Linf=('max_input_delta_Linf','max')).reset_index();save('input_range_summary.tsv',range_summary)
    main_range=range_summary[range_summary.model_identity.eq(MODELS[0])].drop(columns=['model_identity','mean_input_delta_L1','mean_input_delta_L2','max_input_delta_Linf'])
    primary=summary[summary.question_id.eq('Q_PCPC')&summary.k.eq(4)&summary.model_identity.eq(MODELS[0])&summary.contrast.eq('M-L')].iloc[0]
    primary_prose=f'预定主比较 Q_PCPC、k=4、CT/CLOSURE_FULL111 的完整五种子配对覆盖 {int(primary.patients)} 人、{int(primary.sources)} 个来源。患者等权的 Δη_M−Δη_L 均值为 {primary.mean_delta_eta:+.6g}，风险变化之差为 {primary.mean_delta_risk_pp:+.6g} 个百分点；以 |差值|≤0.001 作近零描述，正差 {int(primary.positive)} 人、负差 {int(primary.negative)} 人、近零 {int(primary.near_zero)} 人。这些是固定训练池内的响应差异，方向和幅度本身不定义选址更优。'
    representative_prose=representative_paths(cases,labels,reg,members)
    explanations=['# V1.15：motif 角色、实际结构转化与冻结预测响应','',f'执行对象为原固定 25 位训练候选、4 个来源、slot25 四模型；实际完成 {len(lock["masks"])} 个唯一非零物理掩膜及 {4*len(lock["masks"])} 个模型状态。全部可行 M/L/R 掩膜先锁定，随后从原始标签独立编辑并完整重建。',
        '','S02→S19 是计算标签替换；物理观测域、位置、临床及非编辑标签保持。M 指原 U-locus 的目标规范角色在该 parent 中的实际支持 patch；L 来自不承担该角色的 parent，并保留相同 C–S19、P–S02 低阶关系及规定卡钳；R 只使用组织和预算约束，允许自然触及目标角色。每臂每原 parent 至多一个 patch，实际面积≤原 S02 的2.5%，M/L、M/R 面积差≤1%。',
        '','本轮先回答实际改了什么、哪些结构保留/转化/消失/新生，以及完整输入如何产生响应。辅助规则解释的是同一冻结模型的 Δη，不能代替这些结构证据。角色足迹内的编辑不保证破坏原 locus：未被删除的 S02 残部、与原 S19 合并、S02 拆分和新结构形成都可能改变实例身份及计数。',
        '','## 1. 原角色、实际选址和共同支持',markdown_table(support[['patient_id','question_id','target_role_parents','target_footprint_units','matched_parent_pairs','status']]),
        '','## 2. 各题、剂量和三臂的实际结构与响应',
        '以下均先在同一患者内对规定五 seed 平均，仅包括该题/剂量/臂五 seed 齐全的患者。不同臂可能有不同覆盖；这里的边际均值不作为配对差。主视图为 CT/CLOSURE_FULL111。',markdown_table(structure),
        '','六种注册类型包含闭合和预定开放类型。其总量 N_R 与各类分配共同进入模型，不能把某个分配坐标解释为一个 PCP 节点的独立系数。',markdown_table(typesummary),
        '','完整 parent 账本按实际支持像素追踪拆分/合并；一个旧 parent 分出被替换的 S19 支持也算谱系拆分，因此另列原 S02 残余接触图真正碎裂与完全清空的数量，不把两者混为一谈。实例账本涵盖 C/P/U 二、三节点 locus 及全部枚举 AP4–6 实例，按精确身份优先、相同物理足迹次之识别一对一、歧义多对多、消失和新生。每条实例记录支持 patch、编辑暴露、parent 谱系、规范类型及对应身份。未表示类型仍测量并保留，不能将“无独立坐标”写成“无作用”。',
        '','## 3. 患者内选址比较与五种子分布',
        '主要比较固定 Q_PCPC、k=4、同患者/seed 的 Δη_M−Δη_L。k=1、M−R 和 PCC k=1 属补充；主要剂量缺失不填零、不用 k=1 替代。表中先对患者内五个差值平均，再按患者等权描述；三臂直接比较另使用三臂五 seed 共同成功集。',primary_prose,markdown_table(summary),
        '','来源分层完整保存在 source_comparison_summary.tsv；部分 seed 仅保留在探索表，不混入主要全集。重复实际掩膜只重建一次，标签权重保持预定等权，不增加独立患者。',
        '三臂五种子共同成功集的直接比较如下；与上面的分别配对覆盖分列，不混用成功集。',markdown_table(frame(OUT/'three_arm_common_summary.tsv')),
        '','## 4. 四块 Δη 与范围诊断',
        'target_block 是整个 S02/S02/S19 注册组成的量与分配；其余 AP/组成、coarse 全局、coarse 局部/标记是互斥的另三块。各状态的逐坐标贡献精确加回完整 Δη；临床变化为零。OLD9 无此独立精确三角表示，目标块记 NA，其完整响应仍可来自其余表示。风险百分点通过冻结生存函数非线性映射，不作分块相加。',markdown_table(frame(OUT/'range_complete_subset.tsv')),
        '主 CT 视图的范围与贡献如下：先在患者内对五种子取平均，再患者等权。新增越界带符号贡献只累加新增越界坐标；绝对贡献占比以所有坐标的绝对贡献总和为分母。其余三模型及实际消耗坐标的 L1/L2/L∞ 变化规模见 input_range_summary.tsv 和逐患者表。',markdown_table(main_range),
        '','所有新增边际越界保留；无新增越界不等于全部范围内，边际范围内也不证明联合组织真实性。绝对贡献份额以绝对逐坐标贡献总和为分母，避免净 Δη 抵消造成伪高份额。',
        '','## 5. 预先锁定的辅助规则与证据边界',f'Q_PCPC 主要剂量三臂五 seed 齐全者为 {rule["support"]["eligible_primary_patient_count"]} 人、{rule["support"]["eligible_sources"]} 个来源。规则状态：{rule["status"]}；内层拟合 {rule["actual_inner_fits"]} 次，最终辅助拟合 {rule["actual_final_fits"]} 次。PCC 仅结构补充，不拟合辅助规则。',
        'R0 使用原组织/预算，R1 加原图一般空间量，R2 仅增加已锁定六项原 U-locus×规范角色 parent 足迹暴露。所有规则特征来自原图与预定掩膜；不输入臂标签、编辑后 Δx、转化账本或编辑后风险。缺失处理、标准化及常量列判定只在各训练分区拟合。',
        '若达到支持门槛，3 折来源分组开发仅用于选 λ 和冻结规则；若未达到，按 not_estimable 结案，不放宽门槛。内层误差属于开发诊断，不是新的独立泛化或 motif 优势证据。',
        '','## 6. 固定代表性结构转化',
        '代表图严格按问题顺序、原 selection_rank 第一例、第一种子、k=1/4 展示。遇到 NA 明示，不按响应大小替换病例。图示只节选实际编辑 parent 的完整谱系，完整图和全量实例账本另存；没有预期目标损失及反向结果同样保留。',
        representative_prose,
        '','本轮到 J5 停止。原候选池曾按 motif 支持富集，六例已有组织响应暴露，另有关系响应历史；不外推到全部训练患者。外层留出组织编辑与 RULE01 留出评价均未启动，不能宣称 motif 更优或建立生物学因果。']
    (OUT/'structural_explanations.md').write_text('\n\n'.join(explanations)+'\n')
    claims=[dict(claim='full_structure_edit_and_prediction_chain',status='supported_computationally',scope='all locked feasible training masks and four frozen models',evidence='J3_COMPLETE.json; parent_transition_ledger.parquet; motif_transitions.parquet; input_ledger.parquet'),dict(claim='matched_role_response_difference',status='training_descriptive_only',scope='same patient/seed/operator/area; complete five-seed pairs',evidence='node_paired_contrasts.tsv; paired_comparison_summary.tsv'),dict(claim='incremental_motif_response_explanation',status='not_established_without_outer_heldout',scope=rule['status'],evidence='RULE_LOCK.json; rule_cv_diagnostics.tsv'),dict(claim='biological_causal_or_pathological_convertibility',status='not_established',scope='computational S02_to_S19 substitution',evidence='NODE_ROLE_PLAN.md')];save('claims.tsv',claims)
    make_figures(cases,labels,seed,patient,paired,reg,support,units,members,rule)
    save('figure_manifest.tsv',FIGS)
    make_html(explanations,summary,structure,typesummary,rule,lock)
    make_addendum(summary,structure,rule,lock)
    nxt='''# J5 已停止；后续接口尚未执行\n\n保持 NODE01_complete=false、RULE01_complete=false、heldout_tissue_edit_started=false、layer3_complete=false。\n\n后续若另获执行授权，只能沿用本轮 S02→S19、两题、规范角色、匹配卡钳、k、五种子、冻结模型及规则接口，先在 slot25 原外层留出范围核对适用性。不能根据留出响应换人、换题、换模型或重新选择特征。本轮没有启动这些编辑或评价。\n\n留出主指标：Q_PCPC k=4、CT/CLOSURE_FULL111 的患者等权 MAE(R1)−MAE(R2)。如本轮规则不可估计，先如实保留该结案，不能自动在留出响应上补训。其余未来重抽样、近零带与家族口径见 RULE_LOCK.json。\n'''
    (RUN/'NEXT_EXECUTION.md').write_text(nxt);(OUT/'NEXT_EXECUTION.md').write_text(nxt)
    js(OUT/'J4_COMPLETE.json',dict(passed=True,at=now(),structural_explanations_complete=True,patient_equal_comparisons_complete=True,full_range_contributions_reported=True,fixed_representative_instance_figures=True,figure_groups=6,figure_panels=len(FIGS),rule_status=rule['status'],auxiliary_inner_fits=rule['actual_inner_fits'],auxiliary_final_fits=rule['actual_final_fits'],rule_support_gate_applied=True,new_survival_fits=0,heldout_evaluation_performed=False,layer3_complete=False))
    say('REPORTS_CREATED',figures=len(FIGS))

def make_figures(cases,labels,seed,patient,paired,reg,support,units,members,rule):
    first=cases.sort_values('selection_rank').iloc[0];p=first.patient_id;ss=20261015
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    xy=np.array([[0,0],[1,0],[.5,.85]])
    for ax,edges,title,targets in [(axs[0],'PCP','PCP: S02 contacting S19 is role a',[0]),(axs[1],'PCC','PCC: both S02 vertices share one role',[0,1])]:
        for (a,b),edge in zip(PAIRS,edges):ax.plot(xy[[a,b],0],xy[[a,b],1],'-' if edge=='C' else '--',color='#526579');ax.text(*((xy[a]+xy[b])/2),edge,bbox=dict(facecolor='white',edgecolor='none'),ha='center')
        ax.scatter(xy[:,0],xy[:,1],s=800,c=['#ac4552' if i in targets else '#dca4ab' if i<2 else '#397bb2' for i in range(3)],zorder=3)
        for i,t in enumerate(['a:S02','b:S02','c:S19']):ax.text(*xy[i],t,ha='center',va='center',color='white',fontsize=10)
        ax.set_title(title);ax.set_xlim(-.3,1.3);ax.set_ylim(-.25,1.15);ax.axis('off')
    figsave(fig,'01a_canonical_roles','规范角色：PCP 的接触 S19 的 S02 与另一个 S02 不等价；PCC 两个 S02 对称等价。C 实线，P 虚线。')
    task=read(first.task_path);physical=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet')
    with np.load(RUN/'cache'/p/'source_array_identity.npz') as f:states=f['labels']
    edit=frame(OUT/'edit_units.parquet');fig,axs=plt.subplots(3,3,figsize=(13,13))
    for i,(q,k) in enumerate(STRATA):
        for j,arm in enumerate(['M','L','R']):
            ax=axs[i,j];row=labels[labels.patient_id.eq(p)&labels.question_id.eq(q)&labels.k.eq(k)&labels.seed.eq(ss)&labels.arm.eq(arm)].iloc[0];colors=np.where(states==2,'#d38f98',np.where(states==19,'#397bb2','#dfe2e5'));ax.scatter(physical.global_grid_column,-physical.global_grid_row,c=colors,s=1.3,marker='s',linewidths=0,rasterized=True)
            selected=edit[edit.mask_id.eq(row.mask_id)] if pd.notna(row.mask_id) else edit.iloc[:0]
            if len(selected):chosen=physical.iloc[selected.patch_index];ax.scatter(chosen.global_grid_column,-chosen.global_grid_row,s=65,facecolors='none',edgecolors='#e48223',linewidths=1.4)
            ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'{q} k={k} {arm}: {row.status}\nA={row.edited_area_um2:.2f} um2; q={row.q_global:.5g}')
    fig.suptitle(p+'; first prespecified seed 20261015; orange circles = edited patches',y=1.005)
    figsave(fig,'01b_original_roles_actual_masks','固定首例/第一种子。S02 粉色、S19 蓝色；橙圈是实际编辑 patch，NA 不替换展示对象。')
    support_figure(labels,support)
    fig,axs=plt.subplots(3,3,figsize=(16,12))
    for i,(q,k) in enumerate(STRATA):
        for j,arm in enumerate(['M','L','R']):
            ax=axs[i,j];row=labels[labels.patient_id.eq(p)&labels.question_id.eq(q)&labels.k.eq(k)&labels.seed.eq(ss)&labels.arm.eq(arm)].iloc[0]
            if pd.isna(row.mask_id):ax.text(.5,.5,row.status,ha='center');ax.axis('off');continue
            d=frame(RUN/'cache/states'/row.mask_id/'parent_transitions.parquet');old=set(d.loc[d.edited_units.gt(0),'old_parent']);new=set(d.loc[d.old_parent.isin(old),'new_parent']);sub=d[d.new_parent.isin(new)];old=sorted(sub.old_parent.unique());new=sorted(sub.new_parent.unique());yl=dict(zip(old,np.linspace(0,1,len(old))));yr=dict(zip(new,np.linspace(0,1,len(new))))
            for r in sub.itertuples():ax.plot([0,1],[yl[r.old_parent],yr[r.new_parent]],lw=.5+7*r.overlap_pixels/sub.overlap_pixels.sum(),color='#6c8aa0',alpha=.65)
            for field,ids,yy,x in [('old_parent',old,yl,0),('new_parent',new,yr,1)]:
                for n in ids:
                    r=sub[sub[field].eq(n)].iloc[0];state=r.old_state if x==0 else r.new_state;ax.scatter([x],[yy[n]],s=30,c='#a44250' if state==2 else '#397bb2' if state==19 else '#888');ax.text(x+(-.04 if x==0 else .04),yy[n],f'{n}:S{int(state):02d}',ha='right' if x==0 else 'left',fontsize=5)
            count=reg[reg.mask_id.eq(row.mask_id)];changes='; '.join(r.type_key.split('|')[-1]+':'+str(int(r.delta_count)) for r in count.itertuples());ax.set_title(f'{q} k={k} {arm}\n'+changes,fontsize=7);ax.set_xlim(-.5,1.6);ax.set_ylim(-.15,1.15);ax.axis('off')
    fig.suptitle(p+' / seed 20261015: actual edited-parent lineage; six registered count changes',y=1.005);figsave(fig,'03_fixed_patient_parent_motif_transitions','固定首例与第一种子的实际 parent 谱系和六类计数变化；保留无效应、反向及 NA。每条线宽按真实支持像素。')
    motif_instance_figure(p,labels,ss)
    fig,axs=plt.subplots(3,4,figsize=(18,12),sharex=True)
    for i,(q,k) in enumerate(STRATA):
        for j,model in enumerate(MODELS):
            ax=axs[i,j]
            for offset,arm in zip([-.18,0,.18],['M','L','R']):
                d=patient[patient.question_id.eq(q)&patient.k.eq(k)&patient.model_identity.eq(model)&patient.arm.eq(arm)&patient.complete_all5].sort_values('selection_rank');ax.vlines(d.selection_rank+offset,d.risk_pp_seed_min,d.risk_pp_seed_max,color=ARM_COLORS[arm],alpha=.3,lw=.6);ax.scatter(d.selection_rank+offset,d.delta_risk730_pp,color=ARM_COLORS[arm],s=10,label=arm)
            ax.axhline(0,color='#777',lw=.7);ax.set_title(f'{q} k={k}\n{model}',fontsize=8);ax.grid(alpha=.15)
            if j==0:ax.set_ylabel('Delta risk730 (percentage points)')
            if i==2:ax.set_xlabel('Fixed patient selection rank')
    axs[0,0].legend(ncol=3);figsave(fig,'04a_patient_three_arm_responses','逐患者三臂风险变化：点为五 seed 均值，线为范围；仅五 seed 齐全者进入主描述，完整部分 seed 仍保存在原表。')
    fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for i,(q,k) in enumerate(STRATA):
        for j,contrast in enumerate(['M-L','M-R']):
            d=paired[paired.question_id.eq(q)&paired.k.eq(k)&paired.model_identity.eq(MODELS[0])&paired.contrast.eq(contrast)&paired.complete_all5].sort_values('selection_rank');ax=axs[i,j];ax.vlines(d.selection_rank,d.seed_min,d.seed_max,color='#526d87',alpha=.5);ax.scatter(d.selection_rank,d.mean_delta_eta_contrast,s=17,c=np.where(d.mean_delta_eta_contrast>0,'#b05b66','#397bb2'));ax.axhline(0,color='#777',lw=.7);ax.set_title(f'{q} k={k}: {contrast} (n={len(d)})');ax.set_ylabel('Within-patient delta eta difference')
    figsave(fig,'04b_patient_paired_contrasts','主 CT 视图的患者内配对差；先逐 seed 相减再平均，正负方向均展示。')
    eta_contribution_figure(seed,patient)
    fig,axs=plt.subplots(1,2,figsize=(13,5));n=rule['support']['eligible_primary_patient_count'];axs[0].bar(['Complete primary patients','Locked minimum'],[n,20],color=['#4b8a9c','#b7c2cb']);axs[0].set_ylabel('Patients');axs[0].set_title('Q_PCPC k4: all arms and five seeds')
    if rule['status']=='trained_frozen':
        cv=frame(OUT/'rule_cv_diagnostics.tsv');d=cv[cv.model_identity.eq(MODELS[0])]
        for k,color in [(1,'#4b8a9c'),(4,'#a44250')]:
            h=d[d.k.eq(k)].set_index('rule').loc[['R0','R1','R2']];axs[1].plot(['R0','R1','R2'],h.patient_equal_MAE,'o-',label=f'k={k}',color=color)
        axs[1].set_ylabel('Inner grouped-CV patient-equal MAE');axs[1].legend();axs[1].set_title('Development diagnostics; no outer heldout evaluation')
    else:axs[1].text(.5,.55,'Rules not estimable under locked support threshold',ha='center',wrap=True);axs[1].text(.5,.35,'All feasible structural experiments remain included',ha='center');axs[1].axis('off')
    figsave(fig,'06_rule_support_and_development_diagnostics','规则支持与开发诊断。未达门槛时明确不可估计；达到门槛的内层误差也不作为独立优势证据。')
    motif_exposure_figure(seed)

def support_figure(labels,support):
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    for q,color in [('Q_PCPC','#a44250'),('Q_PCC','#397bb2')]:
        d=support[support.question_id.eq(q)].sort_values('selection_rank');axs[0,0].plot(d.selection_rank,d.matched_parent_pairs,'o-',ms=3,label=q,color=color)
    axs[0,0].axhline(4,color='#555',ls='--');axs[0,0].set(title='Original-only common matched parent capacity',xlabel='Fixed patient selection rank',ylabel='Matched parent pairs');axs[0,0].legend()
    bal=frame(OUT/'matching_balance.tsv');b=bal.groupby('feature')[['standardized_mean_difference','before_standardized_mean_difference']].agg(lambda x:abs(x).mean()).sort_index();axs[0,1].plot(b.standardized_mean_difference,np.arange(len(b)),'o',ms=3,label='After');axs[0,1].plot(b.before_standardized_mean_difference,np.arange(len(b)),'x',ms=3,label='Before');axs[0,1].set_yticks(np.arange(len(b)),b.index,fontsize=5);axs[0,1].set_xlabel('Mean absolute standardized difference (patient x question)');axs[0,1].legend()
    errs=[]
    for keys,d in labels.groupby(['patient_id','question_id','k','seed']):
        ok=d[d.status.eq('executable')].set_index('arm')
        if 'M' not in ok.index:continue
        for arm in ['L','R']:
            if arm not in ok.index:continue
            am=ok.loc['M','edited_area_um2'];ac=ok.loc[arm,'edited_area_um2'];axs[1,0].scatter(am,ac,s=7,color=ARM_COLORS[arm],alpha=.35);errs.append(abs(am-ac)/am)
    axs[1,0].legend(handles=[Line2D([0],[0],marker='o',ls='',color=ARM_COLORS[arm],label=arm) for arm in ['L','R']],title='Control arm')
    lim=axs[1,0].get_xlim();axs[1,0].plot(lim,lim,'--',color='#777');axs[1,0].set(xlabel='M actual edited area (um2)',ylabel='Control actual edited area (um2)',title='Same count and actual-area budget')
    axs[1,1].hist(np.array(errs)*100,bins=20,color='#587d99');axs[1,1].axvline(1,color='#a44250',ls='--');axs[1,1].set(xlabel='Relative actual-area difference (%)',ylabel='Prespecified labeled comparisons',title='Locked maximum = 1%')
    figsave(fig,'02_support_matching_actual_area','原图共同支持、匹配前后平衡与实际面积。卡钳通过不表示所有混杂已排除。')

def eta_contribution_figure(seed,patient):
    display=dict(zip(BLOCKS,['Registered S02/S02/S19','Other AP/composition','Coarse global','Coarse local/flags']))
    fig,axs=plt.subplots(3,2,figsize=(14,11))
    for i,(q,k) in enumerate(STRATA):
        d=patient[patient.question_id.eq(q)&patient.k.eq(k)&patient.model_identity.eq(MODELS[0])&patient.complete_all5];ax=axs[i,0]
        for offset,arm in zip([-.24,0,.24],['M','L','R']):
            h=d[d.arm.eq(arm)].sort_values('selection_rank');positive=np.zeros(len(h));negative=np.zeros(len(h))
            for block,color in zip(BLOCKS,['#bc5863','#d6a44d','#4c86b2','#4b9a87']):
                vals=h[block].fillna(0).to_numpy();bottom=np.where(vals>=0,positive,negative);ax.bar(h.selection_rank+offset,vals,bottom=bottom,width=.22,color=color,label=display[block] if arm=='M' else None);positive+=np.maximum(vals,0);negative+=np.minimum(vals,0)
        ax.axhline(0,color='#777',lw=.7);ax.set_title(f'{q} k={k}: four additive eta blocks');ax.set_ylabel('Delta eta');ax.set_xlabel('Patient rank; bars left=M, center=L, right=R')
        if i==0:ax.legend(fontsize=6,ncol=2)
        h=seed[seed.question_id.eq(q)&seed.k.eq(k)&seed.model_identity.eq(MODELS[0])];axs[i,1].scatter(h.delta_eta,h.newly_outside_coordinates,s=9,c=h.arm.map(ARM_COLORS),alpha=.45);axs[i,1].set(xlabel='Full delta eta',ylabel='Newly outside coordinates',title='All feasible states retained; marginal ranges')
    axs[0,1].legend(handles=[Line2D([0],[0],marker='o',ls='',color=ARM_COLORS[arm],label=arm) for arm in ['M','L','R']],title='Arm')
    fig.suptitle('CT/CLOSURE_FULL111/slot25: bars are five-seed patient means; points are all feasible seed labels',y=1.005)
    figsave(fig,'05_eta_contributions_and_input_ranges','四块 η 贡献及新增边际越界；风险百分点不分块相加，越界状态全部保留。')

def motif_exposure_figure(seed):
    feat=frame(OUT/'planned_rule_features.tsv');h=seed[seed.question_id.eq('Q_PCPC')&seed.model_identity.eq(MODELS[0])].merge(feat[['mask_id','question_id','log1p_E_PCPC','F_target']],on=['mask_id','question_id'],validate='many_to_one')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for k,marker in [(1,'o'),(4,'^')]:
        d=h[h.k.eq(k)]
        for ax,feature in zip(axs,['log1p_E_PCPC','F_target']):ax.scatter(d[feature],d.delta_eta,s=11,marker=marker,c=d.arm.map(ARM_COLORS),alpha=.35,label=f'k={k}');ax.axhline(0,color='#777',lw=.6);ax.set(xlabel=feature,ylabel='Realized full delta eta')
    axs[0].set_title('Original canonical-role footprint exposure');axs[1].set_title('Planned coverage of original target-role support');fig.suptitle('Each point is a prescribed label state; repeated states do not add patients')
    axs[0].legend(handles=[Line2D([0],[0],marker='o',ls='',color=ARM_COLORS[arm],label=arm) for arm in ['M','L','R']],title='Arm')
    axs[1].legend(handles=[Line2D([0],[0],marker=marker,ls='',color='#69798a',label='k='+str(k)) for k,marker in [(1,'o'),(4,'^')]],title='Dose')
    figsave(fig,'06b_original_motif_exposure_and_structure_response','原图角色足迹暴露/覆盖与实际完整响应，补充所解释的结构条件；这张描述图不代替转化账本或留出增量评价。')


def motif_instance_figure(patient,labels,seed):
    """Draw actual instances; never invent a unique successor after split/merge."""
    original=RUN/'cache'/patient/'zero'
    before_loci=frame(original/'loci.parquet').set_index('locus_id')
    with np.load(original/'full_inputs.npz') as f:before_states=f['parent_states'].copy()
    fig,axs=plt.subplots(3,3,figsize=(17,12));records=[]
    for i,(q,k) in enumerate(STRATA):
        target=2323216 if q=='Q_PCPC' else 2323215
        for j,arm in enumerate(['M','L','R']):
            ax=axs[i,j];ax.axis('off');ax.set_xlim(-.2,3.5);ax.set_ylim(-.5,1.6)
            row=labels[labels.patient_id.eq(patient)&labels.question_id.eq(q)&labels.k.eq(k)&labels.seed.eq(seed)&labels.arm.eq(arm)].iloc[0]
            if pd.isna(row.mask_id):ax.text(.5,.5,row.status,ha='center');continue
            folder=RUN/'cache/states'/row.mask_id
            d=frame(folder/'motif_transitions.parquet',filters=[('kind','=','coarse23'),('view','=','U')])
            touched=d[d.side.eq('before')&d.edited_unit_count.gt(0)].copy()
            touched['_ordinal']=touched.instance_id.str.removeprefix('locus_').astype(int)
            target_touched=touched[touched.type_numeric.eq(target)]
            if len(target_touched):pool=target_touched;selection='first_original_target_instance_touched'
            else:
                pool=touched[touched.instance_id.map(lambda x:int(before_loci.loc[int(x[6:]),'c'])>=0)]
                if pool.empty:pool=touched
                selection='no_target_instance_touched_first_original_U_instance'
            if pool.empty:ax.text(.5,.5,'No original U locus touched',ha='center');continue
            old=pool.sort_values('_ordinal').iloc[0];old_id=int(old.instance_id[6:]);old_locus=before_loci.loc[old_id]
            draw_actual_locus(ax,old_locus,before_states,0)
            linked=list(old.matched_instance_ids);status=old.transition
            ax.text(1.55,.5,'→',ha='center',fontsize=22)
            after_id=None;after_type=None
            if len(linked)==1 and status in ['identity_retained','one_to_one_transformation']:
                after_id=int(linked[0][6:]);after_loci=frame(folder/'loci.parquet').set_index('locus_id')
                with np.load(folder/'full_inputs.npz') as f:after_states=f['parent_states'].copy()
                draw_actual_locus(ax,after_loci.loc[after_id],after_states,2.0)
                after_type=d[d.side.eq('after')&d.instance_id.eq(linked[0])].type_key.iloc[0]
                ax.text(2.5,-.3,str(after_type),ha='center',fontsize=6)
            else:
                ax.text(2.5,.55,'No unique successor\n'+status.replace('_',' ')+'\nlinked instances: '+str(len(linked)),ha='center',va='center',fontsize=7,wrap=True)
            ax.text(.5,-.3,str(old.type_key),ha='center',fontsize=6)
            ax.set_title(f'{q} k={k} {arm}\n{old.instance_id}: {status}',fontsize=8)
            ax.text(1.55,1.45,'Target type instance touched' if len(target_touched) else 'No target type instance touched',ha='center',fontsize=7)
            records.append(dict(patient_id=patient,question_id=q,k=k,arm=arm,seed=seed,mask_id=row.mask_id,selection_rule=selection,before_instance_id=old.instance_id,before_type=old.type_key,after_instance_id=after_id,after_type=after_type,transition=status,matched_instance_ids=json.dumps(linked),edited_support_pixels=int(old.edited_support_pixels)))
    fig.suptitle(patient+f' / seed {seed}: actual U-locus instances; C solid, P dashed',y=1.005)
    figsave(fig,'03b_actual_motif_instance_correspondence','固定首例、第一种子、各题/剂量/臂。优先展示按原枚举顺序首个被编辑支持触及的目标类型 U-locus；未触及该类型时展示首个被触及的其他三节点 U-locus。触及某类型实例不等于触及该实例的指定角色，规范角色暴露另见原足迹表。选择只依赖原图及锁定掩膜。仅有唯一对应时绘制编辑后实例；消失或多对多不伪造唯一后继。节点为真实 parent，标注状态；C 实线，P 虚线。')
    save('representative_motif_instance_paths.tsv',records)

def draw_actual_locus(ax,locus,states,xoffset):
    nodes=[int(locus.a),int(locus.b)]+([int(locus.c)] if int(locus.c)>=0 else [])
    xy=np.array([[0,0],[1,0],[.5,.9]])[:len(nodes)];xy[:,0]+=xoffset
    code=int(locus.relation_code)
    for (a,b),edge in zip(PAIRS,[code%3,code//3%3,code//9%3]):
        if b>=len(nodes) or edge==0:continue
        ax.plot(xy[[a,b],0],xy[[a,b],1],'-' if edge==1 else '--',color='#526579',lw=1.5,zorder=1)
        ax.text(*((xy[a]+xy[b])/2),'C' if edge==1 else 'P',ha='center',fontsize=6,bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    for n,point in zip(nodes,xy):
        state=int(states[n]);ax.scatter(*point,s=470,c='#a44250' if state==2 else '#397bb2' if state==19 else '#6b7985',zorder=2)
        ax.text(*point,f'{n}\nS{state:02d}',ha='center',va='center',color='white',fontsize=6,zorder=3)

def representative_paths(cases,labels,reg,members):
    p=cases.sort_values('selection_rank').patient_id.iloc[0];rows=[];prose=[]
    for q,k in STRATA:
        role='PCP_C_S02' if q=='Q_PCPC' else 'PCC_S02';num=2323216 if q=='Q_PCPC' else 2323215
        for arm in ['M','L','R']:
            label=labels[labels.patient_id.eq(p)&labels.question_id.eq(q)&labels.k.eq(k)&labels.seed.eq(20261015)&labels.arm.eq(arm)].iloc[0]
            if pd.isna(label.mask_id):
                prose.append(f'{p}，{q}，k={k}，{arm}：{label.status}，不填零或另挑病例。');continue
            mid=label.mask_id;dest=RUN/'cache/states'/mid;response=frame(dest/'responses.tsv');response=response[response.model_identity.eq(MODELS[0])].iloc[0];edit=frame(OUT/'edit_units.parquet');edit=edit[edit.mask_id.eq(mid)];hit=members[members.patient_id.eq(p)&members.role_id.eq(role)&members.patch_index.isin(edit.patch_index)]
            changes=reg[reg.mask_id.eq(mid)&reg.type_numeric.eq(num)].iloc[0]
            transitions=frame(dest/'motif_transitions.parquet',filters=[('kind','=','coarse23'),('view','=','U'),('type_numeric','=',num)],columns=['side','transition','edited_unit_count','parent_split_merge_context'])
            old=transitions[transitions.side.eq('before')];new=transitions[transitions.side.eq('after')];oldret=int(old.transition.eq('identity_retained').sum());newborn=int(new.transition.eq('born_no_unique_predecessor').sum());oldgone=int(old.transition.eq('disappeared_no_unique_successor').sum())
            row=dict(patient_id=p,question_id=q,k=k,arm=arm,seed=20261015,mask_id=mid,patch_indices=','.join(map(str,edit.patch_index)),original_role_footprints_hit=hit.footprint_id.nunique(),edited_area_um2=label.edited_area_um2,original_target_count=changes.original_count,edited_target_count=changes.edited_count,target_identity_retained=oldret,target_disappeared_without_unique_successor=oldgone,target_born_without_unique_predecessor=newborn,split_old_parents=response.split_old_parents,merged_new_parents=response.merged_new_parents,fragmented_original_S02_parents=response.fragmented_original_S02_parents,emptied_original_S02_parents=response.emptied_original_S02_parents,delta_eta_target_block=response.delta_eta_target_block,delta_eta_other_AP_or_composition=response.delta_eta_other_AP_or_composition,delta_eta_coarse_global=response.delta_eta_coarse_global,delta_eta_coarse_local_and_flags=response.delta_eta_coarse_local_and_flags,delta_eta=response.delta_eta,delta_risk730_pp=response.delta_risk730_pp,newly_outside_coordinates=response.newly_outside_coordinates);rows.append(row)
            prose.append(f'{p}，{q}，k={k}，{arm}，第一种子：实际将原 patch {row["patch_indices"]} 的 {label.edited_area_um2:.2f} µm² 从 S02 改为 S19，触及 {row["original_role_footprints_hit"]} 个原目标角色足迹。原 parent 有 {int(response.split_old_parents)} 个拆分，新 parent 有 {int(response.merged_new_parents)} 个合并，其中原 S02 残余组织真正形成多块接触分量的 parent 为 {int(response.fragmented_original_S02_parents)} 个，完全失去 S02 的 parent 为 {int(response.emptied_original_S02_parents)} 个；目标类型计数 {int(changes.original_count)}→{int(changes.edited_count)}，其中精确身份保留 {oldret} 个，失去唯一后继 {oldgone} 个，新生且无唯一前驱 {newborn} 个。注册组成量/分配块贡献 {response.delta_eta_target_block:+.6g}，其余 AP/组成 {response.delta_eta_other_AP_or_composition:+.6g}、coarse 全局 {response.delta_eta_coarse_global:+.6g}、局部/标记 {response.delta_eta_coarse_local_and_flags:+.6g}，共同形成完整 Δη={response.delta_eta:+.6g} 和 Δrisk={response.delta_risk730_pp:+.6g} 个百分点；新增越界 {int(response.newly_outside_coordinates)} 个坐标。'+('原目标类型的总数没有下降；实例身份变化和新结构形成必须一起解释，不能将角色编辑等同于目标结构删除。' if changes.edited_count>=changes.original_count else '目标类型减少只是实际变化之一；完整响应同时包含其他类型、分母和局部通路，不能全归为目标类型减少的独立作用。'))
    save('representative_structural_paths.tsv',rows);return '\n\n'.join(prose)

def make_html(explanations,summary,structure,typesummary,rule,lock):
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>V1.15 motif roles J0–J5</title><style>body{font:16px/1.7 system-ui;margin:40px auto;max-width:1350px;padding:0 22px;color:#243346}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}th,td{border:1px solid #d6dee7;padding:6px}img{max-width:100%}a{color:#236f9c}.note{background:#edf4f8;padding:20px}</style><body><h1>V1.15：motif 角色指导的训练组织编辑</h1>']
    body.append(f'<p class="note">J0–J5 实际执行：25 位原训练候选、4 个来源、四个旧冻结模型；{len(lock["masks"])} 个唯一非零掩膜、{4*len(lock["masks"])} 个模型状态。规则：{rule["status"]}。本轮未启动外层留出组织编辑或规则评价；不宣称 motif 更优。</p>')
    for title,d in [('实际结构、四块贡献与响应',structure),('患者内五种子配对比较',summary),('六种注册类型的实际变化',typesummary)]:body.append('<h2>'+title+'</h2>'+d.to_html(index=False,float_format=lambda x:f'{x:.6g}'))
    rd=frame(OUT/'input_range_summary.tsv');body.append('<h2>主 CT 视图的输入范围和新增越界贡献</h2>'+rd[rd.model_identity.eq(MODELS[0])].to_html(index=False,float_format=lambda x:f'{x:.6g}'))
    for f in FIGS:body.append(f'<figure><img src="../figures/{f["name"]}.png"><figcaption>{html.escape(f["caption"])}</figcaption><a href="../figures/{f["name"]}.pdf">PDF</a></figure>')
    body.append('<h2>完整结构解释与验收文件</h2><ul>')
    for name in ['structural_explanations.md','patient_results.tsv','patient_paired_summary.tsv','node_paired_contrasts.tsv','source_comparison_summary.tsv','common_support.tsv','matching_balance.tsv','matching_candidates.parquet','matching_pairs.tsv','parent_transition_ledger.parquet','motif_transitions.parquet','registered_type_changes.tsv','input_ledger.parquet','input_support.parquet','support_contribution_summary.tsv','range_complete_subset.tsv','DESIGN_LOCK.json','MASK_LOCK.json','RULE_LOCK.json','rule_feature_manifest.tsv','rule_fit_manifest.tsv','rule_cv_predictions.tsv','zero_sham_validation.tsv','restore_validation.tsv','VALIDATION_COMPLETE.json','FINAL_ARTIFACT_VERIFICATION.json','claims.tsv','NEXT_EXECUTION.md','STORAGE_LAYOUT.json']:
        body.append(f'<li><a href="{name}">{name}</a></li>')
    for name in ['registered_type_patient_summary.tsv','registered_type_summary.tsv','input_range_patient_summary.tsv','input_range_summary.tsv','representative_motif_instance_paths.tsv','motif_transition_summary.tsv','LEDGER_READING.md','motif_transitions_DATASET.json','input_ledger_DATASET.json','input_support_DATASET.json']:
        body.append(f'<li><a href="{name}">{name}</a></li>')
    body.append('</ul><p>全部输入、几何与逐实例账本均已保存。motif_transitions、input_ledger、input_support 为标准 Parquet 分片数据集目录，逐片完整性和读取示例见 LEDGER_READING.md 与各 DATASET 清单。大体量文件经本目录链接到独立 /tmp 运行存储，源数据及旧模型未改。完整浮点精度以 TSV/Parquet 为准。</p></body></html>')
    (OUT/'RESULTS.html').write_text('\n'.join(body));(RUN/'RESULTS.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="0; url=results/RESULTS.html"><a href="results/RESULTS.html">V1.15 RESULTS</a>')

def make_addendum(summary,structure,rule,lock):
    primary=summary[summary.model_identity.eq(MODELS[0])]
    text=f'''## 9. V1.15：motif 角色选址、实际结构转化与训练侧规则（2026-10-17）\n\nJ0–J5 已实际执行。固定原25位训练候选、4来源、S02→S19 与 slot25 四个旧冻结模型。Q_PCPC 是 PCP 中接触 S19 的 S02 角色，执行 k=1/4；Q_PCC 两个 S02 对称等价，仅执行 k=1 结构补充。先完成原图实际角色足迹、规定一般空间匹配及全部掩膜锁定，再执行 {len(lock['masks'])} 个唯一非零掩膜和 {4*len(lock['masks'])} 个模型状态。\n\n每臂每原 parent 最多一个 patch；同算子、同单位数，实际面积不超过原S02的2.5%，M/L及M/R误差≤1%。所有 NA 保留，没有放宽卡钳、换患者、换题或按响应选种子。R允许自然触及目标角色。\n\n原始角色并不等于编辑后该类型必然消失。完整重建记录 parent 拆并、C/P、两套窗口、locus、全部 AP/coarse 输入；全部 C/P/U 二三节点 locus 和 AP4–6 实例的身份、转化、消失、新生及多对多歧义保存到逐实例账本，六种注册类型计数和分配单列。完整响应由整个注册组成块、其余AP/组成、coarse全局与局部/标记四块 Δη 加和解释；OLD9无独立精确三角块，不能将完整响应全归给 PCP。\n\n主 CT/CLOSURE_FULL111 的患者内比较如下：先对同患者/seed相减，再取患者五种子平均；仅五seed齐全者进入此表。k=4仍为主要剂量，缺失不由k=1替代。\n\n'''+markdown_table(primary)+'''\n各题/臂的结构与预测来源如下，均先按患者内五种子汇总；不同臂边际均值不作为配对差。\n\n'''+markdown_table(structure)+f'''\nQ_PCPC 主要剂量三臂五seed齐全者 {rule['support']['eligible_primary_patient_count']} 人、{rule['support']['eligible_sources']} 来源；辅助规则状态 `{rule['status']}`，实际内层拟合 {rule['actual_inner_fits']} 次，最终辅助拟合 {rule['actual_final_fits']} 次，新增生存/表示拟合为0。规则只使用原图与锁定掩膜；R1包含一般空间变量，R2仅加预定六项motif暴露。支持不足不扩病例或放宽门槛。开发误差不是独立泛化证据。\n\n25例独立零编辑与同标签假编辑、全部实际标签恢复、规定去重后的独立完整恢复、全部输入/贡献及源哈希通过核验。新增边际越界完整保留，不截断、校准或重训。范围内补充分析要求患者/剂量保留全部seed及配对臂，空集记NA。\n\n原25人是历史富集训练候选池，六人有先前组织响应暴露；本轮不外推到286人训练总体，不声称病理可转化、生物因果或motif选址更优。`NODE01_training_complete=true`；`RULE01_training_complete={str(rule['status']=='trained_frozen').lower()}`，`RULE01_training_not_estimable={str(rule['status']=='not_estimable').lower()}`。保持 `NODE01_complete=false`、`RULE01_complete=false`、`heldout_tissue_edit_started=false`、`layer3_complete=false`。J5停止。\n\n[完整报告](../../{RUN.name}/results/RESULTS.html) · [结构解释](../../{RUN.name}/results/structural_explanations.md) · [验收](../../{RUN.name}/results/VALIDATION_COMPLETE.json) · [规则锁](../../{RUN.name}/results/RULE_LOCK.json)\n'''
    (OUT/'MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md').write_text(text)

if __name__=='__main__':main()
