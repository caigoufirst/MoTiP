from common import *
import html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})
COLORS=['#9147ab','#3575b7','#e07926','#299879']
BLOCKS=['delta_eta_target_block','delta_eta_other_AP_or_composition','delta_eta_coarse_global','delta_eta_coarse_local_and_flags']
MODELS=['CT/CLOSURE_FULL111/slot25','CT/OLD9/slot25','T/CLOSURE_FULL111/slot25','T/OLD9/slot25']
FIGURES=[]

def figure(fig,name,caption):
    fig.savefig(RUN/'figures'/(name+'.png'),bbox_inches='tight');fig.savefig(RUN/'figures'/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    FIGURES.append(dict(figure=name,path='figures/'+name+'.png',caption=caption))

def main():
    validation=read(OUT/'VALIDATION_COMPLETE.json');assert validation['passed']
    response=frame(OUT/'tissue_state_responses.tsv');seed=frame(OUT/'tissue_seed_responses.tsv');average=frame(OUT/'patient_dose_summary.tsv')
    cases=frame(RUN/'protocol/TISSUE_PILOT_CASES.tsv').sort_values('selection_rank');patients=cases.patient_id.tolist()
    support=frame(OUT/'support_state_category_summary.tsv');models=sorted(support.model_identity.unique())
    cats=['unchanged_preexisting_outside','changed_both_inside','changed_newly_outside','changed_outside_to_inside','changed_both_outside']
    names=['Unchanged, previously outside','Changed, both inside','Changed, newly outside','Changed, outside to inside','Changed, both outside']
    fig,axs=plt.subplots(5,1,figsize=(15,14),sharex=True)
    for ax,cat,name in zip(axs,cats,names):
        series=[support[(support.model_identity==m)&(support.support_category==cat)].absolute_share.dropna().to_numpy()*100 for m in models]
        ax.boxplot(series,showfliers=True,widths=.55,flierprops={'marker':'.','markersize':2,'alpha':.25});ax.set_ylabel('Absolute share (%)');ax.set_title(name,loc='left');ax.set_ylim(-2,102);ax.grid(axis='y',alpha=.2)
    axs[-1].set_xticks(range(1,len(models)+1),models,rotation=55,ha='right')
    fig.suptitle('V1.13: unique graph/model states; marginal-support contribution diagnostics\nShares use sum of absolute coordinate terms, never near-zero net delta eta',y=.995)
    fig.tight_layout();figure(fig,'01_existing_support_contributions','I0：原 V1.13 全部唯一状态的五类支持贡献分布；箱线图不把多个操作标签当成独立状态。')
    units=frame(OUT/'original_unit_manifest.tsv');edits=frame(OUT/'tissue_edit_units.parquet');labels=frame(OUT/'tissue_edit_masks.tsv')
    fig,axs=plt.subplots(6,3,figsize=(15,24))
    for i,patient in enumerate(patients):
        u=units[units.patient_id.eq(patient)].sort_values('patch_index');chosen=labels[(labels.patient_id==patient)&(labels.q_nominal==.5)&(labels.seed==2026101701)].iloc[0]
        selected=set(edits[edits.mask_id.eq(chosen.mask_id)].patch_index)
        base=u.original_state.to_numpy();mask=u.patch_index.isin(selected).to_numpy()
        for j in range(3):
            colors=np.where(base==2,'#c64d4d',np.where(base==19,'#287a9e','#d9dcdf'))
            if j==1:colors=np.where(mask,'#e79724',colors)
            if j==2:colors=np.where(base==2,'#e79724',colors)
            axs[i,j].scatter(u.global_grid_column,-u.global_grid_row,c=colors,s=2,marker='s',linewidths=0,rasterized=True);axs[i,j].set_aspect('equal');axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
            axs[i,j].set_title(patient+'\n'+(['Original S02 red / S19 blue','q=.5 seed 2026101701; actual %.5f'%chosen.q_actual,'q=1; every original S02 replaced'][j]))
    fig.tight_layout();figure(fig,'02_labels_masks_actual_dose','六例按固定 selection_rank 展示原始标签及编辑掩膜。橙色为实际改标签的原 S02 单元，背景支持像素和位置不变。')
    unique=seed.drop_duplicates(['mask_id','patient_id']);cols=[]
    for patient in patients:
        row=[]
        for q in [.1,.5,1]:
            g=unique[(unique.patient_id==patient)&(unique.q_nominal==q)]
            row.extend([g.split_old_parents.mean(),g.merged_new_parents.mean()])
        cols.append(row)
    fig,ax=plt.subplots(figsize=(10,5));arr=np.asarray(cols);im=ax.imshow(arr,cmap='Blues',aspect='auto')
    for i in range(6):
        for j in range(6):ax.text(j,i,'%.1f'%arr[i,j],ha='center',va='center',color='black')
    ax.set_xticks(range(6),['q=.1 split','q=.1 merge','q=.5 split','q=.5 merge','q=1 split','q=1 merge'],rotation=25,ha='right');ax.set_yticks(range(6),patients)
    ax.set_title('Actual parent splits and merges; seeds averaged within patient');fig.colorbar(im,ax=ax,label='parents');fig.tight_layout();figure(fig,'03a_parent_split_merge','真实剂量下的 parent 拆并。中间剂量先在患者内汇总三个种子，q=1 只执行一次。')
    transitions=frame(OUT/'motif_transition_summary.tsv');q1ids=set(response[response.q_nominal.eq(1)].mask_id)
    tt=transitions[transitions.mask_id.isin(q1ids)&transitions.kind.eq('coarse23')]
    categories=['identity_retained','one_to_one_transformation','many_to_many_ambiguous_same_support','disappeared_no_unique_successor','born_no_unique_predecessor']
    fig,axs=plt.subplots(2,1,figsize=(14,10),sharex=True)
    for ax,side in zip(axs,['before','after']):
        x=np.arange(6);bottom=np.zeros(6)
        for cat,color in zip(categories,['#41968b','#447abd','#a584ba','#d26b5b','#e7ae43']):
            values=[tt[(tt.patient_id==p)&(tt.side==side)&(tt.transition==cat)].instances.sum() for p in patients]
            ax.bar(x,values,bottom=bottom,label=cat,color=color);bottom+=values
        ax.set_title(side+' instances at q=1');ax.set_ylabel('all coarse C/P/U loci');ax.legend(fontsize=7,ncol=2)
    axs[-1].set_xticks(range(6),patients,rotation=20);fig.tight_layout();figure(fig,'03b_motif_identity_transitions','完整实例转化账本：先匹配精确身份，再识别物理足迹唯一的一对一转化；同足迹歧义、消失、新生及拆并背景均保留。原始实例与新实例分别计数。')
    representative=labels[(labels.patient_id==patients[0])&labels.q_nominal.eq(.5)&labels.seed.eq(2026101701)].iloc[0]
    parent=frame(RUN/'cache/states'/representative.mask_id/'parent_transitions.parquet')
    candidate=parent[parent.transition.eq('split_and_merge')].sort_values(['old_parent','new_parent'])
    if candidate.empty:candidate=parent[parent.transition.isin(['split','merge'])].sort_values(['old_parent','new_parent'])
    if not candidate.empty:
        selected_old=int(candidate.old_parent.iloc[0]);newids=sorted(parent[parent.old_parent.eq(selected_old)].new_parent.unique());sub=parent[parent.new_parent.isin(newids)];oldids=sorted(sub.old_parent.unique())
        fig,ax=plt.subplots(figsize=(12,max(5,.28*max(len(oldids),len(newids)))));yl={p:y for p,y in zip(oldids,np.linspace(0,1,len(oldids)))};yr={p:y for p,y in zip(newids,np.linspace(0,1,len(newids)))}
        total=sub.overlap_pixels.sum()
        for r in sub.itertuples():ax.plot([0,1],[yl[r.old_parent],yr[r.new_parent]],color='#577a95',alpha=.5,lw=.6+8*r.overlap_pixels/total)
        for side,ids,yy,field,x in [('original',oldids,yl,'old_parent',0),('edited',newids,yr,'new_parent',1)]:
            for p in ids:
                row=sub[sub[field].eq(p)].iloc[0];state=int(row['old_state' if x==0 else 'new_state']);ax.scatter([x],[yy[p]],s=50,color='#c64d4d' if state==2 else '#287a9e' if state==19 else '#80858b',zorder=3);ax.text(x+(-.025 if x==0 else .025),yy[p],'%s %d / S%02d'%(side,p,state),ha='right' if x==0 else 'left',va='center',fontsize=7)
        ax.set_xlim(-.45,1.5);ax.set_ylim(-.08,1.08);ax.axis('off');ax.set_title(patients[0]+' q=.5 seed 2026101701\nFirst old parent with compound split/merge; edge width = actual support overlap')
        fig.tight_layout();figure(fig,'03c_representative_parent_lineage','按固定首例、q=.5 第一种子及最小发生拆并的原 parent ID 选择局部谱系示例；图中保留其全部邻接映射，完整全图账本另存。选图未使用风险响应。')
    for metric,title,ylabel in [('delta_risk730_pp','Risk730 response','Delta risk730 (percentage points)'),('delta_eta','Linear predictor response','Delta eta')]:
        fig,axs=plt.subplots(6,4,figsize=(17,19),sharex=True,sharey='row')
        for i,patient in enumerate(patients):
            for j,model in enumerate(MODELS):
                ax=axs[i,j];g=average[(average.patient_id==patient)&(average.model_identity==model)].sort_values('q_nominal')
                for sd in [2026101701,2026101702,2026101703]:
                    h=seed[(seed.patient_id==patient)&(seed.model_identity==model)&(seed.seed.eq(sd)|seed.q_nominal.isin([0,1]))].sort_values('q_nominal')
                    ax.plot(h.q_actual,h[metric],color=COLORS[j],alpha=.3,lw=.8)
                ax.plot(g.q_actual,g[metric],'-o',color=COLORS[j],ms=3,lw=1.5);ax.axhline(0,color='#777',lw=.7);ax.grid(alpha=.2)
                if i==0:ax.set_title(model.replace('/slot25',''))
                if j==0:ax.set_ylabel(patient+'\n'+ylabel)
                if i==5:ax.set_xlabel('Actual edited S02 support-area fraction')
        fig.suptitle(title+'; six training engineering patients, no significance selection',y=.997);fig.tight_layout();figure(fig,'04_'+metric,'逐患者四个冻结模型的实际面积剂量曲线。细线保留种子差异，粗线先在患者内汇总，q=1 为单次完整替换。')
    q1=response[response.q_nominal.eq(1)].set_index(['patient_id','model_identity']).loc[[(p,m) for p in patients for m in MODELS]].reset_index()
    firstmask=read(OUT/'MASK_LOCK.json')['masks'];firstmask=next(m['mask_id'] for m in firstmask if m['edited_units']>0)
    coordinate_schema=frame(RUN/'cache/states'/firstmask/'input_ledger.parquet',columns=['model_identity','block'])
    coordinate_counts=coordinate_schema.groupby(['model_identity','block']).size().to_dict();block_names=[b.removeprefix('delta_eta_') for b in BLOCKS]
    save('input_block_representation.tsv',[dict(model_identity=model,block=block,retained_coordinates=int(coordinate_counts.get((model,block),0)),represented=coordinate_counts.get((model,block),0)>0) for model in MODELS for block in block_names])
    values=q1[BLOCKS].to_numpy(float)
    for i,r in enumerate(q1.itertuples()):
        for j,block in enumerate(block_names):
            if not coordinate_counts.get((r.model_identity,block),0):values[i,j]=np.nan
    bound=max(float(np.nanmax(abs(values))),1e-8)
    fig,ax=plt.subplots(figsize=(12,14));masked=np.ma.masked_invalid(values);cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#d3d3d3')
    im=ax.imshow(masked,cmap=cmap,norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect='auto')
    for i,row in enumerate(values):
        for j,v in enumerate(row):ax.text(j,i,'No representation' if not np.isfinite(v) else '%.4f'%v,ha='center',va='center',fontsize=7)
    ax.set_xticks(range(4),['S02/S02/S19 registered\namount + allocation','Other AP / registered\ncompositions','Coarse global','Coarse local + flags'])
    ax.set_yticks(range(len(q1)),[r.patient_id+' '+r.background+'/'+r.representation+' | new outside='+str(r.newly_outside_coordinates) for r in q1.itertuples()],fontsize=7)
    ax.set_title('q=1 complete linear-input ledger; signed represented terms add to delta eta\nGrey = no coordinate in this model; risk probabilities are not additive');fig.colorbar(im,ax=ax,label='Delta eta');fig.tight_layout();figure(fig,'05_input_ledger_representation_support','四块输入贡献与范围限制。灰色为无该模型坐标：OLD9 的独立精确三角块、T 的局部/标记块。空块的数值加和为 0，不解释为已测量的零生物作用；逐坐标数目另表保存。')
    save('figure_manifest.tsv',FIGURES)
    target=frame(OUT/'motif_type_count_changes.parquet');registered_target=set(frame(OUT/'tissue_target_catalog.tsv').type_numeric.astype(int));target=target[target.type_numeric.isin(registered_target)&target.family.eq('type_counts')]
    target=target.merge(labels[labels.kind.eq('SEM01')][['mask_id','q_actual']],on='mask_id',validate='many_to_many');save('target_registered_count_changes.tsv',target)
    pooled=support.groupby('support_category').agg(signed_sum=('signed_delta_eta','sum'),absolute_sum=('absolute_delta_eta','sum'),coordinates=('coordinate_count','sum'),median_unique_state_absolute_share=('absolute_share','median')).reset_index();pooled['pooled_coordinate_absolute_share']=pooled.absolute_sum/pooled.absolute_sum.sum();save('support_pooled_diagnostic.tsv',pooled)
    # The table is a convenience view; every patient's low and opposite response stays visible.
    table=q1[['patient_id','model_identity','edited_area_um2','delta_eta','delta_risk730_pp','newly_outside_coordinates','split_old_parents','merged_new_parents']]
    mdlines=['| '+' | '.join(table.columns)+' |','| '+' | '.join(['---']*len(table.columns))+' |']
    for row in table.itertuples(index=False,name=None):
        values=[]
        for column,value in zip(table.columns,row):
            values.append('NA' if pd.isna(value) else f'{value:.2f}' if column=='edited_area_um2' else f'{value:.6g}' if isinstance(value,(float,np.floating)) else str(value))
        mdlines.append('| '+' | '.join(values)+' |')
    markdown_table='\n'.join(mdlines)
    intro=f'<p>已完成 V1.14 I0–I5：6 位训练工程患者、4 个既有冻结模型、{validation["unique_nonzero_masks"]} 个唯一非零组织掩膜、{validation["unique_nonzero_model_states"]} 个非零图×模型状态。全部锁定可行剂量已执行。没有新训练、留出组织编辑、NODE01 或 RULE01。</p>'
    limits='<p>这是固定 S02→S19 计算标签替换的条件模型响应。原 H&amp;E 像素、观测域和临床变量不变；原型距离不证明病理接近或真实可转化。六位患者均为模型训练病例，不能从本试点推断留出泛化、预后因果或 motif 指导选址优势。q=1 为极端输入；所有越界原样保留，没有截断、重拟合或校准。含 S02 的类型在 q=1 消失是定义后果。</p>'
    limits+='<p>范围审计沿用冻结的 AP/coarse 动态输入边际 min/max，固定临床记录单独保存；边际范围不代表联合支持。P 距离恰为 224 px 时保留原 parent 游程与空间库候选筛选口径，本轮没有改阈值或校正历史边界数值行为。此前已见过关系扰动响应的回顾性暴露保留在设计锁中。</p>'
    links=['support_coordinate_mapping.tsv','support_contribution_ledger.parquet','support_contribution_summary.tsv','support_subset_coverage.tsv','support_response_sensitivity_summary.tsv','original_unit_manifest.tsv','original_unit_target_memberships.parquet','tissue_edit_masks.tsv','tissue_edit_units.parquet','parent_transition_ledger.parquet','tissue_motif_transitions.parquet','target_registered_count_changes.tsv','motif_type_count_changes.parquet','tissue_type_representation.parquet','input_block_representation.tsv','all_changed_inputs.parquet','tissue_state_responses.tsv','tissue_input_ledger.parquet','tissue_input_support.parquet','restore_validation.tsv','VALIDATION_COMPLETE.json','DESIGN_LOCK.json','MASK_LOCK.json','representation_audit.tsv','claims.tsv']
    gallery=''.join('<section><h2>'+html.escape(f['caption'])+'</h2><a href="../figures/'+f['figure']+'.pdf"><img src="../'+f['path']+'" alt="'+html.escape(f['caption'],quote=True)+'"></a></section>' for f in FIGURES)
    code='<pre>'+html.escape(json.dumps(validation,ensure_ascii=False,indent=2))+'</pre>'
    body='<h1>V1.14：既有支持贡献审计与 S02→S19 训练组织试点</h1>'+intro+limits+'<h2>q=1：逐患者完整替换</h2>'+table.to_html(index=False,float_format=lambda x:f'{x:.6g}',formatters={'edited_area_um2':lambda x:f'{x:,.2f}'},na_rep='NA')+gallery+'<h2>验收与范围</h2>'+code+'<h2>完整账本</h2><ul>'+''.join('<li><a href="'+x+'">'+x+'</a></li>' for x in links)+'</ul><p><a href="../NEXT_EXECUTION.md">下一阶段接口与停止状态</a> · <a href="../inputs_manifest.json">源输入身份</a> · <a href="../outputs_manifest.json">输出清单</a> · <a href="../code/reproduce.py">复跑入口</a></p>'
    css='body{font:16px/1.65 system-ui,sans-serif;color:#253041;max-width:1400px;margin:35px auto;padding:0 24px;background:#fafbfc}h1,h2{line-height:1.35}section{margin:40px 0;background:white;padding:18px;border:1px solid #dde3ea}img{max-width:100%;height:auto}table{border-collapse:collapse;font-size:13px;width:100%;background:white}th,td{padding:7px;border:1px solid #dce1e7;text-align:right}th{background:#eaf0f6}pre{white-space:pre-wrap;background:#edf1f5;padding:20px}a{color:#195e9c}'
    doc='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V1.14 tissue pilot</title><style>'+css+'</style><body>'+body+'</body></html>'
    (OUT/'RESULTS.html').write_text(doc)
    (RUN/'RESULTS.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=results/RESULTS.html"><a href="results/RESULTS.html">V1.14 RESULTS</a>')
    claims=[dict(claim_id='engineering_full_rebuild',claim='Six training patients passed full parent/C/P/window/locus/input rebuild, zero/sham and restoration gates',status='supported_for_registered_engineering_scope',model_scope='slot25 four frozen models'),
        dict(claim_id='all_locked_doses_executed',claim='Every feasible locked S02 to S19 dose was actually executed',status='supported_for_six_training_cases',model_scope='same four frozen models across masks'),
        dict(claim_id='conditional_response',claim='Measured delta eta and delta risk730 are conditional responses of these frozen models to the complete tissue edit',status='supported_descriptive',model_scope='no isolated PCP or biological effect interpretation'),
        dict(claim_id='causality',claim='S02 tissue causes prognosis changes',status='not_established',model_scope='not tested'),
        dict(claim_id='guidance_superiority',claim='Motif guided placement is superior to general tissue editing',status='not_tested',model_scope='NODE01 and heldout incremental explanation evaluation deferred')]
    save('claims.tsv',claims)
    next_text='# V1.14 I5 后停止\n\n本轮已完成全部锁定训练试点。保留 `layer3_complete=false`、`heldout_tissue_edit_started=false`、`NODE01_complete=false`、`RULE01_started=false`。\n\n后续只提供接口：下一轮另行登记相同组织算子下随机、一般空间和 motif 选址；使用共同实际面积预算；规则特征与训练/留出分工预先锁定。优势须由留出响应预测误差的增量解释评价检验，不能以更大 Δrisk 替代。本轮不自动执行。\n\n复用本轮稳定 patch 单位、真实支持面积、parent/实例账本和同模型完整前向接口；新类型的缺失/粗表示继续显式保留。\n'
    (RUN/'NEXT_EXECUTION.md').write_text(next_text)
    (OUT/'NEXT_EXECUTION.md').write_text(next_text)
    addendum=['\n## 8. V1.14：既有范围贡献审计与训练组织替换试点（2026-10-17）\n',
        f'本节为 V1.13 之后的追加结果。第1–7节中未启动组织编辑的表述对应当时阶段，本节给出最新状态。I0–I5 已实际完成：固定六位训练患者，S02→S19，slot25 四个既有冻结模型；{validation["sem01_nonzero_masks"]} 个 SEM01 非零剂量掩膜和 {validation["real_sentinel_nonzero_masks"]} 个真实哨兵唯一掩膜，共 {validation["unique_nonzero_model_states"]} 个非零图×模型状态。q=0 为原始参考，中间剂量保留三个规定种子，q=1 每例只执行一次。',
        'I0 按实际唯一状态重新对齐 AP 与 coarse 坐标。五类支持贡献加和重现 V1.13 全部 11,484 个状态的完整 Δη，最大误差 3.70×10⁻¹⁵。不变的既有越界坐标直接 Δη 为 0，仍可参与原始风险水平并影响 Δη 到 Δrisk 的非线性映射；完整输入范围子集仍为空，原 NA 不变。“没有新增越界”补充子集保留全部规定种子，R1 同时要求两臂满足，它不等同于全部输入范围内。',
        '每次组织编辑从唯一原始 patch 的真实支持像素重建同状态接触 parent、C/P、两套窗口口径、locus 与全部模型输入，允许 parent 拆分和合并。六例真零编辑及 S02→S02 假编辑、合成拆并、真实哨兵和规定独立完整恢复均通过。组织面积守恒，未编辑标签、几何观测域和临床输入不变。',
        '\n逐患者 q=1 结果（风险单位为百分点，实际面积单位为 µm²）：\n',markdown_table,
        '完整剂量曲线、实际面积、motif 转化、四块输入及逐坐标账本均保留。OLD9 没有独立精确三角块；注册组成的量与分配坐标共同解释，不把一条 Helmert 坐标命名为 PCP 的独立作用。概率和块中位数不可直接相加。',
        f'η 账本最大误差 {validation["max_eta_ledger_error"]:.3g}，风险映射最大误差 {validation["max_risk_mapping_error"]:.3g}；{validation["independent_full_restore_masks"]} 份掩膜独立完整重建恢复，其余恢复明确使用精确标签与独立零/假编辑输入哈希证据。编辑后有 {validation["edited_states_with_new_outside"]}/{validation["unique_nonzero_model_states"]} 个图×模型状态出现新增边际越界，未截断、校准或重拟合。',
        '这些结果只支持六位训练工程病例的计算标签替换和同一冻结模型的条件响应。S19 最近原型不证明病理接近或真实组织可转化；q=1 含 S02 类型消失是定义后果，不能当作预后因果证据。未做显著性筛选、六人 C-index、留出组织编辑、NODE01 或 RULE01，也未检验 motif 选址优势。',
        '`tissue_edit_started=true`、`tissue_pilot_complete=true`。保留 `triangle_L1_complete=true` 与 `graph_validation_complete=true`；`heldout_tissue_edit_started=false`、`NODE01_complete=false`、`RULE01_started=false`、`layer3_complete=false`。执行到 I5 停止。',
        f'[完整报告](../../{RUN.name}/results/RESULTS.html) · [验收](../../{RUN.name}/results/VALIDATION_COMPLETE.json) · [下一阶段接口](../../{RUN.name}/NEXT_EXECUTION.md)\n']
    (OUT/'MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md').write_text('\n\n'.join(addendum)+'\n')
    say('REPORT_COMPLETE',figures=len(FIGURES),draft_addendum=True)

if __name__=='__main__':main()
