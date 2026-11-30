"""Every registered procedure, negative result, paired comparator and incomplete cell is retained."""
from runtime import *
from evaluate import metrics,REFS,e,np,pd

def table():return pd.read_csv(ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv',sep='\t').fillna('')
def comparisons():
    pairs=[]
    for r in table().itertuples():
        if r.role!='new_procedure':continue
        for ref in [r.backbone_id,*r.direct_references.split('|'),r.peak_reference]:
            if ref and r.model_id!=ref:pairs.append((r.model_id,ref))
        if r.representation_id.startswith('MEM0_NULL'):
            real=r.branch+'_PTE_MEM0_RDS'+('_ON' if r.selection=='ON' else '')
            pairs.append((real,r.model_id))
    return list(dict.fromkeys(pairs))

def cumulative(perf):
    rows=[]
    for item in table().to_dict('records'):
        row={k:item[k] for k in ['model_id','stage','branch','role','backbone_id','representation_id','selection']}
        for ev,prefix in [('development','patient'),('source','source')]:
            q=perf[(perf.model==item['model_id'])&(perf.evaluation==ev)]
            values=q.iloc[0] if len(q) else None
            for key in ['C','CI_low','CI_high','Brier_730','IBS','complete_repeats']:
                row[prefix+'_'+key]=values[key] if values is not None else None
            row[prefix+'_status']=values.status if values is not None else 'not_computed'
        row['representation_status']='developmental_shared_tissue_representation';rows.append(row)
    frame=pd.DataFrame(rows);frame.to_csv(ROOT/'results/cumulative_cindex.tsv',sep='\t',index=False)
    write(ROOT/'results/cumulative_cindex.json',rows)
    return frame

def collect_predictions():
    frames=[pd.read_parquet(ROOT/'predictions/references.parquet')]
    for stage in ['PT1','PT2','PT3']:
        for path in sorted((ROOT/'predictions'/stage).glob('*/predictions.parquet')):frames.append(pd.read_parquet(path))
    frame=pd.concat(frames,ignore_index=True)
    keys=['evaluation','repeat','fold','row_index','model'];assert not frame.duplicated(keys).any()
    frame.to_parquet(ROOT/'predictions/OOF_predictions.parquet',index=False)
    return frame

def fmt(x):return 'null' if x is None or pd.isna(x) else f'{float(x):.6f}'

def diagnostics(d,stage):
    selections=[];scopes=set();models=[]
    for path in sorted((ROOT/'models/procedures'/stage).glob('*/*/selection.json')):
        q=read(path);scopes.add(q['representation_scope'])
        for label in ['main','on']:
            selections.append(dict(fold=path.parent.parent.name,branch=path.parent.name.split('_')[0],
                representation=path.parent.name.split('_',1)[1],selection=label,
                candidate=q[label]['candidate'],degenerate=q['degenerate'],active_blocks='|'.join(q['active_blocks'])))
        for g in q['generators']:
            models.append(dict(fold=path.parent.parent.name,branch=path.parent.name.split('_')[0],block=g['block'],
                scope=q['scope'],degenerate=g['degenerate'],measurement_only=g['measurement_only'],OOF_sd=g['scale']))
    module_rows=[];role_rows=[];source_rows=[];null_rows=[]
    manifest=read(ROOT/'features/raw_measurement_manifest.json')
    areas=np.array([r['D_area_um2'] for r in manifest['receipts']])
    for scope in sorted(scopes):
        for path in sorted((ROOT/'representations'/scope).glob('*/dictionary.json')):
            q=read(path);v=q['modules'];tr=np.array(q['training_rows'],int)
            other=np.array(q['patient_OTHER_area_um2'])/areas
            module_rows.append(dict(scope=scope,mode=q['mode'],training_patients=len(tr),k=v['selected_k'],status=v['status'],
                active_leaves=len(v['active']),OTHER_mean=float(np.mean(other)),OTHER_max=float(np.max(other)),
                tie_area_um2=float(sum(q['patient_tie_area_um2'])),
                qualified_candidates=sum(bool(c['qualified']) for c in v['candidates'])))
            for s in q['role_status'] or []:
                candidate=next((c for c in s['candidates'] if c['k']==s['k'] and c['qualified']),{})
                role_rows.append(dict(scope=scope,mode=q['mode'],state=s['state'],k=s['k'],status=s['status'],
                    median_ARI=candidate.get('median_ARI'),silhouette=candidate.get('silhouette'),
                    min_patient_support=min(candidate.get('patient_support',[0])) if candidate else None))
            for source in np.unique(d.sites):
                rows=np.flatnonzero(d.sites==source)
                source_rows.append(dict(scope=scope,mode=q['mode'],source=source,patients=len(rows),OTHER_mean=float(other[rows].mean())))
            if q['null_statistics']:
                for label,rows in [('training',tr),('outer_validation',np.setdiff1d(np.arange(len(d.y)),tr))]:
                    stats=[q['null_statistics'][i] for i in rows];edges=sum(s['edges'] for s in stats)
                    fraction=sum(s['edges']*s['exchangeable_edge_fraction'] for s in stats)/edges if edges else 0.
                    null_rows.append(dict(scope=scope,mode=q['mode'],range=label,edges=edges,exchangeable_edge_fraction=fraction,
                        partial_null=fraction<.5,patients_with_partial_null=sum(bool(s['partial_null']) for s in stats)))
    dest=ROOT/'results'/stage;dest.mkdir(exist_ok=True)
    for name,rows in [('selection_diagnostics',selections),('block_diagnostics',models),('module_diagnostics',module_rows),
                      ('role_diagnostics',role_rows),('source_representation_diagnostics',source_rows),('null_diagnostics',null_rows)]:
        write(dest/(name+'.json'),rows)
        if rows:pd.DataFrame(rows).to_csv(dest/(name+'.tsv'),sep='\t',index=False)
    main=[r for r in selections if r['selection']=='main']
    return dict(main_selections=len(main),OFF=sum(q['candidate']=='OFF' for q in main),
        degenerate=sum(q['degenerate'] for q in main),measurement_only_blocks=sum(q['measurement_only'] for q in models),
        modules=len(module_rows),roles=len(role_rows),partial_null_ranges=sum(q['partial_null'] for q in null_rows))

def stage_report(d,stage,interim=False):
    pred=collect_predictions();perf,reps,deltas=metrics(d,pred,comparisons(),ROOT/'results')
    cum=cumulative(perf);selected=cum[cum.stage==stage]
    complete=all((r.patient_status=='complete' and r.source_status=='complete') for r in selected.itertuples())
    suffix='REPORT' if complete or not interim else 'INTERIM'
    lines=[f'# {stage} 纯组织生态分析', '',f'状态：{"完整登记范围已计算" if complete else "尚未完成；null不是零"}。345名原组织OS开发患者，134个事件。',
        '全部结果均为 developmental_shared_tissue_representation；未执行PT4，也未正式替换历史模型。','',
        '患者C为完整五折合并后按已完成重复平均；最终要求5次重复。来源C为原TSS五折合并一次。配对差只使用双方已完成的共同重复，对照在同一范围重算；范围见paired_repeats。区间条件于保存OOF，使用共同2000次配对重采样。','',
        '| 模型 | 患者 C730 | 来源 C730 | 完成患者重复 | 来源状态 |', '|---|---:|---:|---:|---|']
    for r in selected.itertuples():lines.append(f'| {r.model_id} | {fmt(r.patient_C)} | {fmt(r.source_C)} | {fmt(r.patient_complete_repeats)} | {r.source_status} |')
    lines+=['','## 预定配对差与稳定性','', '| 模型 − 对照 | 患者 ΔC [95%区间] | 来源 ΔC [95%区间] | 稳定增益 |', '|---|---|---|---|']
    for model,ref in comparisons():
        if model not in set(selected.model_id) and ref not in set(selected.model_id):continue
        entries=[];stable=False
        for ev in ['development','source']:
            q=deltas[(deltas.model==model)&(deltas.reference==ref)&(deltas.evaluation==ev)] if len(deltas) else pd.DataFrame()
            if len(q):
                v=q.iloc[0];entries.append(f'{fmt(v.delta_C)} [{fmt(v.CI_low)}, {fmt(v.CI_high)}]');stable=bool(v.stable_gain)
            else:entries.append('null')
        lines.append(f'| {model} − {ref} | {entries[0]} | {entries[1]} | {"通过" if stable else "未通过／未完成"} |')
    lines+=['','稳定增益逐对照判断：患者和来源ΔC区间下限均>0，至少4/5患者重复改善，患者及来源Brier730/IBS均可计算且不劣。未达到者仅作开发探索；不依据外层排序扩大候选。',
        '', '所有ON流程复用同一候选拟合。零秩、measurement_only、OFF选择及系数见逐折选择文件；原始A/N/D及OTHER见每scope的字典和测量缓存。',
        '', '各重复C、Brier、IBS见 repeat_cindex.tsv；来源结果见 source_performance.tsv。所有负结果保留。']
    diag=diagnostics(d,stage)
    lines += ['',f'已完成主流程选择 {diag["main_selections"]} 次，其中OFF {diag["OFF"]} 次、全部新增块退化 {diag["degenerate"]} 次。已保存外层表示诊断：模块字典 {diag["modules"]} 份、S内角色记录 {diag["roles"]} 条。',
        f'测量指示单独构成的块记录 {diag["measurement_only_blocks"]} 条（按模型调用计数）。Null训练／留出范围中有 {diag["partial_null_ranges"]} 项交换边比例不足50%；这些只作描述。',
        f'完整选择、各块退化、模块数／OTHER、角色数／支持／ARI、来源分布和Null交换性见 {stage}/ 下的 *_diagnostics.tsv/json。']
    failures=[]
    for p in (ROOT/'logs/fit_failures'/stage).glob('*.json'):failures.append(dict(path=str(p),**read(p)))
    if failures:
        lines+=['','## 尚未完成项','']+[f'- {q["path"]}: {q.get("error", "").splitlines()[-1]}' for q in failures]
    else:lines+=['','当前没有登记为失败的本批模型。' if complete else '剩余范围继续执行；未完成预测不进入正式汇总。']
    (ROOT/'results'/f'{stage}_{suffix}.md').write_text('\n'.join(lines)+'\n')
    if complete:
        target=ROOT/'results'/stage;target.mkdir(exist_ok=True)
        for name in ['cumulative_cindex.tsv','paired_deltas.tsv','repeat_cindex.tsv','source_performance.tsv']:
            shutil.copy2(ROOT/'results'/name,target/name)
        write(target/'complete.json',dict(stage=stage,status='complete',models=selected.model_id.tolist(),patient_folds=25,source_folds=5,formal_adoption=False))
    write(ROOT/'results/progress.json',dict(stage=stage,stage_complete=complete,
        models=clean(selected.to_dict('records')),failed_items=len(failures),updated_unix=time.time()))
    print('DELIVERY',stage,'complete' if complete else 'interim',flush=True)
    print(selected[['model_id','patient_C','source_C','patient_status','source_status']].to_string(index=False),flush=True)
    return complete

def pt0_report():
    verify=[read(ROOT/'results'/name) for name in ['PT0_reference_verification.json','PT0_backbone_verification.json','PT0_measurement_verification.json','scientific_verification.json']]
    assert all(v['status']=='passed' for v in verify)
    manifest=read(ROOT/'features/raw_measurement_manifest.json');assert manifest['status']=='complete'
    assert len(manifest['receipts'])==345
    from measure import H_KEYS,G_KEYS
    H_units=['um2','um','dimensionless','dimensionless','area_fraction','count','area_fraction']
    schema=dict(state_identity='S00 through S19 map exactly to original integer states 0 through 19 (S1 through S20 in prose)',
        H=[dict(key=k,unit=u,measurement_transform='sqrt' if i in (4,6) else 'log1p',role_additional_transform='none') for i,(k,u) in enumerate(zip(H_KEYS,H_units))],
        G=[dict(key=k,unit='fraction_or_normalized_score' if i<49 else 'binary_indicator',measurement_transform='identity',
            role_additional_transform='sqrt_once' if 7<=i<49 else 'none') for i,k in enumerate(G_KEYS)],
        UNI32=dict(unit='frozen_signed_component',measurement_transform='original_frozen_scaler_and_PCA32',role_additional_transform='none'),
        R=dict(unit='D_area_fraction',transform='sqrt'),D=dict(unit='locus_equivalents_per_mm2',transform='log2(1+D)'),
        SPACE=dict(transform='identity',missing_reasons='no_W_edges or constant_score_on_nonisolated_windows'),
        source_state_components_preserved=True)
    write(ROOT/'features/measurement_schema.json',schema)
    perf=pd.read_csv(ROOT/'results/PT0_references/performance.tsv',sep='\t');cum=cumulative(perf)
    rows=cum[cum.stage=='PT0'];lines=['# PT0 接入复现报告','',
        'PT0通过。原纯组织OS队列345人／134事件；全345人原始量已完成，原11名OS缺失或非正者沿原登记排除。只使用UNI、S20、精确D、parent、C/P及组织locus。',
        '', '| 参考模型 | 患者C730 | 来源C730 |','|---|---:|---:|']
    for r in rows.itertuples():lines.append(f'| {r.model_id} | {fmt(r.patient_C)} | {fmt(r.source_C)} |')
    lines+=['', '四组历史C重算误差为0。两个基座在一个患者及一个来源训练节点完成原2/16候选重选及合法训练OOF，回放误差≤1e-8；留出结局扰动不改变同路径预测。',
        '', '固定三片及全队列检查了448μm非重叠覆盖、atom归属、真实D邻接、locus footprint分摊和九组计数守恒。三片另做原C/P完整几何重放。真实零、无模块、未知拒绝、训练范围隔离、Null度/连通性及不可交换负例有针对性核验。',
        '', '初次工程检查保留两类失败：PCA数组存储方向适配；冷算与缓存预测路径约1e-16的浮点差被错误要求逐位相同。修复没有改变科学候选、分母、数据范围或误差门。全部旧日志和初版源码保存在logs。',
        '', '数据写/data1/yixuandai/pure_tissue_ecology_20261008，通过方案新根链接访问。data1起始约379GiB，满足用户75G优先门槛；实际保留50GiB。先双worker实测并扩到8个；用户追加授权48 CPU后，保留232例完成产物，同算法续跑扩到36个单核worker。后续上限47个worker加1个协调核，按峰值内存×1.5及32GiB余量限流；GPU=0、库线程1。资源修订见protocol/resource_amendment_48.json。',
        '', 'PT1–PT3共84个登记新流程尚未计算的C均为null。现在自动继续PT1；PT4不启动。开发共享组织表示限制保持。']
    (ROOT/'results/PT0_REPORT.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'results/PT0_complete.json',dict(status='complete',patients=345,events=134,reference_models=5,new_models_computed=0))

def indexes():
    dictionaries=[]
    for path in sorted((ROOT/'representations').glob('*/*/dictionary.json')):
        dictionaries.append(dict(scope=path.parent.parent.name,mode=path.parent.name,path=str(path),features=str(path.parent/'features.pkl')))
    write(ROOT/'representations/dictionary_index.json',dict(dictionaries=dictionaries,atlas_prediction_use=False))
    model_files=[str(p) for p in (ROOT/'models/procedures').glob('*/*/*/selection.json')]
    write(ROOT/'models/model_index.json',dict(procedures=model_files,backbone_selections=[str(p) for p in (ROOT/'models/backbones').glob('*/selection.json')],
        new_generator_selections=[str(p) for p in (ROOT/'models/generators').glob('*/*/selection.json')],
        legal_cache_receipts=[str(p) for p in (ROOT/'models/backbones').glob('**/reused/*.json')],
        original_candidate_counts={'T':2,'CT':16},OFF_ON_shared_candidates=True))

def final_delivery():
    cum=pd.read_csv(ROOT/'results/cumulative_cindex.tsv',sep='\t');complete=bool((cum.patient_status=='complete').all() and (cum.source_status=='complete').all() and (ROOT/'results/atlas/complete.json').exists())
    indexes();deltas=pd.read_csv(ROOT/'results/paired_deltas.tsv',sep='\t')
    stable=deltas[deltas.stable_gain].loc[:,['model','reference']].drop_duplicates().to_dict('records')
    lines=['# PT0–PT3交付','',f'状态：{"全部89个参考／新流程完成" if complete else "存在未完成项，不能视为全部完成"}。84个新流程；345人、134事件；原25患者外折和5来源外折。','',
        '图像端只使用纯组织资产；历史资产保持，未进行CellViT或细胞特征接入。PT4未启动。全部结果为共享历史组织字典条件下的开发分析。','',
        '| 预定JOINT与基座 | 患者C730 | 来源C730 |','|---|---:|---:|']
    for name in ['M0_REG_ON','T_PTE_JOINT','T_A_D500','M1_AREA_LOCAL_ON','CT_PTE_JOINT','CT_WEAK_LOCAL_ON']:
        r=cum[cum.model_id==name].iloc[0];lines.append(f'| {name} | {fmt(r.patient_C)} | {fmt(r.source_C)} |')
    lines+=['','通过原稳定性门槛的逐对照增益：']
    lines+=['- '+v['model']+' − '+v['reference'] for v in stable] or ['- 无。']
    lines+=['','其余最高点或正点估计均仅作探索；不自动采用，也不覆盖原基座。所有零增益和负结果均在累计表中。',
        '', '交付索引：PT0_REPORT.md–PT3_REPORT.md、cumulative_cindex.tsv、paired_deltas.tsv、repeat_cindex.tsv、source_performance.tsv；模型、字典及合法缓存分别由models/model_index.json和representations/dictionary_index.json追踪。']
    (ROOT/'results/DELIVERY.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'FINAL_STATUS.json',dict(status='complete' if complete else 'incomplete_with_recorded_failures',PT4_started=False,
        formal_adoption=False,strict_validation=False,representation_status='developmental_shared_tissue_representation',
        stable_comparisons=stable,models=clean(cum.to_dict('records')),delivery=str(ROOT/'results/DELIVERY.md')))
