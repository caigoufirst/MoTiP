"""Scientific report, figure source tables and lightweight reproducibility handoff."""
from pathlib import Path
import html,json,tarfile
import numpy as np
import pandas as pd
from common import read,write,sha,now,tsv,log

def table(frame,columns=None):
    if columns:frame=frame[[k for k in columns if k in frame]]
    return '<div class="table">'+frame.to_html(index=False,escape=True,na_rep='NA',float_format=lambda x:f'{x:.6g}')+'</div>'

def absolute_summaries(c):
    root=Path(c['work_root']);data=pd.read_parquet(root/'results/AREA_ENDPOINTS_BY_PATIENT.parquet');arms=[]
    for key,group in data.groupby(['model','field','threshold']):
        for location in ['motif','global']:
            for recipient in ['fixed','next']:
                prefix=location+'_'+recipient
                arms.append(dict(model=key[0],field=key[1],threshold=key[2],location=location,recipient=recipient,
                    n_patients=int(group[prefix+'_E'].notna().sum()),mean_E=group[prefix+'_E'].mean(),
                    mean_patient_attainment=group[prefix+'_attainment'].mean()))
    arms=pd.DataFrame(arms);arms.to_csv(root/'results/AREA_ARM_SUMMARY.tsv',sep='\t',index=False)
    path=root/'results/IDENTIFICATION_BY_PATIENT.parquet';identity=pd.DataFrame()
    if path.exists():
        data=pd.read_parquet(path);identity=data.groupby(['method','prefix','sigma','factor'],as_index=False).agg(
            n_patients=('patient_id','nunique'),accuracy=('accuracy','mean'),determined_coverage=('determined_coverage','mean'),
            false_structure_claim_rate=('false_structure_claim_rate','mean'),uncertain_fraction=('uncertain_fraction','mean'),nonidentifiable_fraction=('nonidentifiable_fraction','mean'))
        identity.to_csv(root/'results/IDENTIFICATION_SUMMARY.tsv',sep='\t',index=False)
    return arms,identity

def figures(c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(c['work_root']);folder=root/'figures';folder.mkdir(exist_ok=True)
    ci=pd.read_csv(root/'results/CONFIDENCE_INTERVALS.tsv',sep='\t');coverage=pd.read_csv(root/'results/COVERAGE.tsv',sep='\t');outputs=[]
    def save(fig,name):
        fig.tight_layout()
        for suffix in ['svg','pdf','png']:fig.savefig(folder/(name+'.'+suffix),dpi=180,bbox_inches='tight')
        plt.close(fig);outputs.append(name)
    primary=ci[(ci.task=='area')&(ci.role=='primary')&(ci.metric=='E_difference')]
    primary.to_csv(folder/'F1_location_efficiency_source.tsv',sep='\t',index=False)
    fig,ax=plt.subplots(figsize=(7,3.7));names=['fixed_motif_minus_global','next_motif_minus_global'];colors=['#166b88','#c77922']
    for j,(name,color) in enumerate(zip(names,colors)):
        rows=primary[primary.contrast==name]
        for _,r in rows.iterrows():
            if pd.notna(r.estimate):
                ax.plot([r.lower,r.upper],[j,j],color=color,lw=4 if np.isclose(r.confidence,.975) else 1.5,alpha=.9)
                ax.plot(r.estimate,j,'o',color=color,ms=7)
        if not rows.estimate.notna().any():ax.text(.02,j,'Not estimable',va='center')
    ax.axvline(0,color='.4',lw=1);ax.set_yticks([0,1],['Fixed recipient','Original runner-up']);ax.set_xlabel('Mean patient E(motif) - E(global)');ax.set_title('Primary location contrasts: 97.5% and 98.75% intervals');save(fig,'F1_location_efficiency')
    counts={'Included':len(coverage),'Training candidate':int(coverage.training_candidate.sum()),'Motif operable':int(coverage.motif_operable.sum()),'L control supported':int(coverage.L_supported.sum()),'Same PCC instance':int(coverage.same_instance_available.sum())}
    pd.DataFrame(list(counts.items()),columns=['population','patients']).to_csv(folder/'F2_coverage_source.tsv',sep='\t',index=False)
    fig,ax=plt.subplots(figsize=(7,3.7));ax.barh(list(counts),list(counts.values()),color='#236d82');ax.invert_yaxis();ax.set_xlabel('Patients');ax.set_title('Prespecified coverage, including unavailable patients');save(fig,'F2_coverage')
    path=root/'results/IDENTIFICATION_BY_PATIENT.parquet'
    if path.exists():
        data=pd.read_parquet(path);data=data[(data.prefix==5)&(data.factor=='T')&(data.sigma>0)];source=[];fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,methods,title in zip(axes,[['M-ID','W-ID','R-edge'],['M-ID','L-edge']],['Common M/W/R population','Common M/L supported population']):
            sets=[set(data[data.method==m].patient_id) for m in methods];common=set.intersection(*sets)
            for method in methods:
                d=data[(data.method==method)&data.patient_id.isin(common)]
                g=d.groupby('sigma').accuracy.mean();ax.semilogx(g.index,g.values,'o-',label=method)
                source += [dict(population=title,method=method,sigma=float(s),T_accuracy=float(v),n_patients=len(common)) for s,v in g.items()]
            ax.set_ylim(0,1);ax.set_xlabel('Noise SD');ax.set_ylabel('Family-weighted T accuracy');ax.set_title(title);ax.legend()
        tsv(folder/'F3_noise_source.tsv',source);save(fig,'F3_noise')
    same=pd.read_parquet(root/'results/SAME_INSTANCE_PATIENTS.parquet')
    if len(same):
        terms=[k for k in ['target_amount','target_allocation','other_AP_and_compositions','coarse_global','coarse_local_and_flags'] if k in same]
        source=same.groupby('model')[terms+['Q_eta']].mean().reset_index();source.to_csv(folder/'F4_same_instance_source.tsv',sep='\t',index=False)
        fig,axes=plt.subplots(1,len(source),figsize=(9,4),squeeze=False)
        for ax,(_,row) in zip(axes[0],source.iterrows()):
            values=row[terms].to_numpy(float);ax.barh(terms,values,color=np.where(values>=0,'#236d82','#bd5b45'));ax.axvline(0,color='.5',lw=1);ax.set_title(str(row['model'])+' same-instance mean Q');ax.set_xlabel('Additive eta contribution')
        save(fig,'F4_same_instance')
    write(folder/'FIGURE_MANIFEST.json',dict(at=now(),figures=outputs,files={f.name:sha(f) for f in folder.iterdir() if f.is_file() and f.name!='FIGURE_MANIFEST.json'}));return outputs

def run(c):
    root=Path(c['work_root']);accept=read(root/'FINAL_ACCEPTANCE.json');assert accept['passed'];stats=read(root/'audit/STATISTICS_COMPLETE.json');lock=read(root/'locks/ANALYSIS_LOCK.json')
    ci=pd.read_csv(root/'results/CONFIDENCE_INTERVALS.tsv',sep='\t');coverage=pd.read_csv(root/'results/COVERAGE.tsv',sep='\t');perf=pd.read_csv(root/'results/SURVIVAL_PERFORMANCE_BY_FOLD.tsv',sep='\t')
    for name in ['sigma','factor','model','role']:
        if name not in ci:ci[name]=np.nan
    included=pd.read_csv(root/'audit/PATIENTS_FINAL.tsv',sep='\t');allpatients=pd.read_csv(root/'audit/PATIENTS_ALL_WITH_EXCLUSIONS.tsv',sep='\t');models=read(root/'locks/MODEL_LOCK.json')['models']
    primary=ci[(ci.task=='area')&(ci.role=='primary')&(ci.metric=='E_difference')];headlines=[];arms,identity=absolute_summaries(c)
    for contrast,label in [('fixed_motif_minus_global','固定受体'),('next_motif_minus_global','原 patch 次优受体')]:
        row=primary[(primary.contrast==contrast)&np.isclose(primary.confidence,.975)].iloc[0]
        if pd.isna(row.estimate):text=f'{label}主比较不可估计；覆盖和不可用原因见患者表。'
        else:
            direction='区间完全大于零' if row.lower>0 else '区间完全小于零' if row.upper<0 else '区间包含零'
            text=f'{label}：motif−global 的平均效率差为 {row.estimate:.6g}，97.5% 区间 [{row.lower:.6g}, {row.upper:.6g}]，n={int(row.n_patients)}；{direction}。'
        headlines.append(text)
    candidate_rows=[]
    for m in models:
        if m['model']!='CT':continue
        p=m['candidates']['triangles']['primary'];candidate_rows.append(dict(fold=m['fold'],status=m['candidates']['triangles']['primary_status'],source_state=p['source_state'] if p else None,
            recipient_state=p['recipient_state'] if p else None,selected_compositions=len(m['candidates']['triangles']['selected']),selected_AP=len(m['candidates']['ap']['keys']),AP_lambda=m['AP_lambda']))
    tsv(root/'results/CANDIDATES_BY_FOLD.tsv',candidate_rows);figs=figures(c)
    failures=[]
    for path in sorted((root/'logs').glob('*.log')):
        # Preserve every development failure, while distinguishing later repairs
        # from formal fitted-candidate diagnostic failures.
        text=path.read_text(errors='replace')
        if 'Traceback (most recent call last)' in text:failures.append(dict(path=str(path.relative_to(root)),sha256=sha(path),tracebacks=text.count('Traceback (most recent call last)'),status='preserved_log; see final passed receipts for resolved engineering checks'))
    for path in sorted((root/'models').rglob('*_ATTEMPTS.json')):
        value=read(path);failed=[r for r in value['attempts'] if r['status']!='success']
        if failed:failures.append(dict(path=str(path.relative_to(root)),sha256=sha(path),failed_candidates=len(failed),status='formal_prespecified_candidate_attempts_retained'))
    write(root/'results/FAILURES_AND_UNAVAILABLE.json',dict(at=now(),logs=failures,
        pixel_and_clinical_exclusions=allpatients[allpatients.exclusion_reasons.notna()].to_dict('records'),
        nonoperable=coverage[~coverage.motif_operable].to_dict('records'),risk_support=perf[['fold','model','n_risk730_valid','C730_status','Brier730_status']].to_dict('records')))
    sections=[]
    label='合成数据报告生成测试；不属于队列结果或正式验收' if accept.get('synthetic_fixture') else 'C0–C6 实际执行与独立验收完成'
    sections.append(f'<h1>{html.escape(c["cohort"])} 方法迁移验证</h1><p>{html.escape(now())} · {label}</p><div class="result">'+''.join('<p>'+html.escape(s)+'</p>' for s in headlines)+'</div>')
    sections.append(f'<h2>队列与评价范围</h2><p>最终纳入 {len(included)} 位患者，事件 {int(included.event.sum())} 例。每人按预先锁定的 SHA256 顺序选第一张通过像素 QC 的诊断原发肿瘤切片；同一患者不跨训练与测试。5 个外层折、3 个内层折、1 次外层重复，每位患者仅用未拟合该患者的外层模型评价。</p>')
    sections.append('<p>本结果属于该 TCGA 项目内的 OOF 方法验证。临床事件码和天数字段的来源核验见原始审计；提供的表格未确认的时间起点仍为未确认。来源注释完整保留，未把队列称为病理复核后的纯导管癌群体。不同折、不同癌种的同一状态编号不表示相同组织学含义。</p>')
    if c.get('protocol',{}).get('validation',{}).get('exploratory_after_V1_inspection'):
        sections.append('<p>本轮为查看 V1 结果后的探索性修订。主队列按来源注释逐例筛查；明确不符合来源方案、诊断或来源存疑、来源注明既往治疗分别记录。原 182 例结果完整保留。主目标从训练侧可操作候选中按冻结的贡献及覆盖规则选择；测试患者的响应不用于选目标或调参。各折重新训练全部跨患者字典和模型。本轮 OOF 结果不能称为未经开发查看的全新独立队列验证。</p>')
    sections.append(table(pd.DataFrame([dict(n_included=len(coverage),n_training_candidate=int(coverage.training_candidate.sum()),n_motif_operable=int(coverage.motif_operable.sum()),n_L_supported=int(coverage.L_supported.sum()),n_same_instance=int(coverage.same_instance_available.sum()))])))
    sections.append('<h2>训练、候选与未编辑预测</h2><p>CT 主模型使用 CT_WEAK_LOCAL_ON 骨干；T 为 M0_REG_ON 预定敏感性。字典、候选、变换、超参数及内部交叉拟合均限制在相应训练范围。Age/Gender/Stage 的训练编码与缺失处理已保存；Stage 为分类变量。</p>'+table(pd.DataFrame(candidate_rows))+table(perf))
    sections.append('<h2>位置 × 受体四臂面积效率</h2><p>两种位置为 motif 角色位置和 global 完整距离平台；受体为训练侧固定状态和原 patch 次优状态。同一位置的两种受体共用掩膜。motif 每原父区域至多 1 个 patch；global 允许同父区域多个 patch，以保留完整平台。预算为源状态原有效面积的 0.1%、0.25%、0.5%、1%、2.5%。</p><p>主阈值为 |Δrisk730| ≥ 0.001，即 0.1 个百分点。E = 1 − 最小已观察达标实际面积 / 0.025；完整未达标为 0，技术缺失和不可操作均明确分列，不插值。种子先在患者内聚合，患者等权。</p>'+table(primary,['contrast','estimate','lower','upper','confidence','n_patients']))
    sections.append('<p>固定受体和次优受体是两项主比较。每项同时保留 97.5% 和 98.75% 区间；当前仅报告本癌种，未据此宣称 PAAD/COAD 四项比较全部成立。条件面积差只在双方达标路径上计算，交互为描述性结果。</p>')
    sections.append('<p>各臂有效患者数、平均效率和患者内种子平均达标率如下；配对比较仅使用双方均有效的患者。</p>'+table(arms[(arms.model=='CT')&(arms.field=='risk730')&np.isclose(arms.threshold,.001)]))
    secondary=ci[(ci.task=='area')&((ci.metric!='E_difference')|(ci.role!='primary'))];sections.append('<details><summary>面积敏感性、达标率、条件面积和交互的全部区间</summary>'+table(secondary)+'</details>')
    sections.append('<h2>已知规则辨识、同权限对照与噪声</h2><p>固定 15 条规则、5 次逻辑查询；规则按 5 个家族等权，控制种子先在患者内取平均。M-ID/W-ID 与同算子随机 R-edge、训练尺度匹配 L-edge 分列。缺少目标、无动作、不可辨识、噪声弃权及 L 匹配失败均保留。模拟真值只用于生成响应和评分，共同解码器只接收数值设计与响应。</p><p>噪声按唯一物理状态复用；共享基线导致协方差 I+11ᵀ。每个噪声强度 512 次模拟，零噪声保留原 SVD 解码；正噪声使用 GLS 与固定置信判据。完整 1–5 查询前缀、规则表、患者表及 Monte Carlo 误差均保存。</p>'+table(ci[(ci.task=='identification')&(ci.sigma==0)&ci.factor.isin(['ALL','T'])]))
    sections.append('<details><summary>全部噪声和匹配结果</summary>'+table(ci[ci.task.isin(['identification','noise_integrated'])])+table(pd.read_csv(root/'results/MATCH_BALANCE_BY_FOLD.tsv',sep='\t'))+'</details>')
    if len(identity):sections.append('<p>零噪声、5 查询的患者平均辨识结果如下。ALL 为三个因子的等权平均，T 为结构因子；不同方法的有效人数明确列出，方法间区间始终使用共同患者。</p>'+table(identity[(identity.prefix==5)&(identity.sigma==0)&identity.factor.isin(['ALL','T'])]))
    sections.append('<h2>同实例结构变化和完整响应</h2><p>固定原始 PCC 实例及物理边，独立从原图生成 PCC、0CC、PCP、0CP 四状态。Q = η00 − η10 − η01 + η11。目标家族数量/分配、其他 AP/组成、粗结构全局及局部/标志均进入完整账本，临床输入固定。η 可以相加；风险百分点不按块直接相加。</p>'+table(ci[ci.task=='same_instance']))
    sections.append('<h2>条件输入探针</h2><p>在训练锁定的已表示家族中执行数量、固定总量分配、供体损失/受体增加、指定关系与方形恒等式探针。连续软控制和整数计数分别标记，实际剂量保留。主表包含全部有效状态；训练边际范围内结果单列为敏感性。这些条件输入探针与物理图编辑分开，不将它们解释为组织干预的可实现性或生物因果效应。</p><details><summary>预定半量探针的全部描述性区间</summary>'+table(ci[ci.task=='conditional_probe'])+'</details>')
    sections.append('<h2>统计和独立验收</h2><p>全部比较共用 10,000 次按外层折分层的患者配对 bootstrap 索引。区间条件于已保存的外层训练结果，不包含重新训练的不确定性。规则、种子、结构和切片不增加患者 n。各折方向和有效人数均单列。</p>'+table(pd.read_csv(root/'results/FOLD_DIRECTIONS.tsv',sep='\t').query("task == 'area' and role == 'primary'")))
    sections.append(f'<p>独立验收覆盖 {accept["patients"]} 位测试患者、{accept["independently_checked_states"]} 个实际保存状态和 {accept["training_scopes"]} 个训练范围。最大 η 前向绝对误差 {accept["independent_eta_max_abs_error"]:.6g}，统计区间最大绝对误差 {accept["independent_statistics_max_abs_error"]:.6g}。原始 WSI 内容、像素掩膜引用、真实恢复、模型输入、预测和账本均有可复算回执。</p>')
    sections.append('<h2>图表与文件</h2>'+''.join(f'<figure><img src="figures/{name}.png" alt="{name}"><figcaption>{name}；同目录提供 SVG、PDF 和源表。</figcaption></figure>' for name in figs))
    links=['FINAL_ACCEPTANCE.json','README_REPRODUCE.txt','locks/ANALYSIS_LOCK.json','locks/MODEL_LOCK.json','results/CONFIDENCE_INTERVALS.tsv','results/COVERAGE.tsv','results/CANDIDATES_BY_FOLD.tsv','results/FAILURES_AND_UNAVAILABLE.json','handoff/SHARED_IMPLEMENTATION_RELEASE.tar.gz','handoff/SHARED_IMPLEMENTATION_RELEASE.tar.gz.sha256']
    sections.append('<ul>'+''.join(f'<li><a href="{p}">{p}</a></li>' for p in links)+'</ul>')
    css='body{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 22px;line-height:1.65;color:#263746}h1,h2{color:#15546d}.result{background:#edf5f6;padding:16px;border-left:4px solid #166b88}.table{overflow:auto;max-height:650px}table{border-collapse:collapse;font-size:13px;width:100%}th,td{border-bottom:1px solid #ddd;padding:6px;text-align:left}th{background:#eef4f6}img{max-width:100%}details{margin:16px 0}code{background:#eef3f6;padding:2px}'
    (root/'RESULTS.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(c['cohort'])+' 方法验证</title><style>'+css+'</style><body>'+''.join(sections)+'</body></html>')
    reproduce=f'''{c['cohort']} C0–C6 reproducibility
Run directory: {root}
Large assets: {c['output_root']}
Shared release SHA256: {accept['shared_implementation_release_sha256']}
Clinical/image/fold identities: locks/ANALYSIS_LOCK.json and audit/.
Actual Python/dependencies: environment/ACTUAL_ENVIRONMENT.json.
Scientific settings: config/SCIENCE_CONFIG.json and config/SHARED_PROTOCOL.json.

Use the configured environment through:
python3 code/launch.py config/{c['cohort']}.json --stage STAGE
Order after the three-case engineering gate and shared release:
cohort-qc -> cohort-encode -> geometry -> local -> analysis-lock -> dictionaries ->
measurements -> train -> perturb -> statistics -> accept -> report.
Each complete artifact is hash-verified before reuse. Resume with the failed
stage after reviewing its audit/*_PROGRESS.json and logs; never count a failed
state as zero. Do not change scientific files under an existing release.

To revalidate saved results: run statistics, then accept, then report.
To perform a fresh rerun, use NEW work/output roots and the same release,
source inputs, environment and scientific settings. Do not overwrite this run.
Raw slides, original transfer bundle, historical runs and manuscript are read-only.

Model assets are under models/{lock['shared_implementation_code_sha256'][:16]}/.
All nested dictionaries/measurements are under output_root/training_scopes/.
Physical edit deltas, rebuilt features, real-restore receipts, per-coordinate
ledgers and canonical-state noise are under output_root/perturbations/.
Heavy assets remain on this server. The lightweight handoff contains reports,
locks, compact patient/statistical tables, figure sources and shared code.
Results are conditional on saved outer fits; no claim of an independent hospital
cohort, clinical intervention or state-label equivalence across folds/cancers.
Only {c['cohort']} is evaluated here; no other cohort is pooled. Computation stops after report.
'''
    (root/'README_REPRODUCE.txt').write_text(reproduce)
    files=[root/'RESULTS.html',root/'FINAL_ACCEPTANCE.json',root/'README_REPRODUCE.txt']
    for sub in ['locks','config','environment','figures','results','handoff']:
        for p in (root/sub).rglob('*'):
            if not p.is_file() or 'venv' in p.parts or 'native' in p.parts or p.name.startswith('RESULTS_HANDOFF'):continue
            if p.stat().st_size<=60*2**20:files.append(p)
    for name in ['PATIENTS_FINAL.tsv','PATIENTS_ALL_WITH_EXCLUSIONS.tsv','SLIDE_MAPPING.tsv','CLINICAL_SEMANTICS.json','STATISTICS_COMPLETE.json','C0_METADATA_SUMMARY.json']:
        files.append(root/'audit'/name)
    files=sorted(set(files));manifest={str(p.relative_to(root)):sha(p) for p in files};write(root/'handoff/RESULTS_HANDOFF_MANIFEST.json',dict(at=now(),files=manifest,large_assets_stay_local=True))
    archive=root/'handoff/RESULTS_HANDOFF.tar.gz';temp=archive.with_suffix('.pending.tar.gz')
    with tarfile.open(temp,'w:gz',compresslevel=6) as tar:
        for p in files:tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
        tar.add(root/'handoff/RESULTS_HANDOFF_MANIFEST.json',arcname='handoff/RESULTS_HANDOFF_MANIFEST.json',recursive=False)
    temp.replace(archive);digest=sha(archive);(root/'handoff/RESULTS_HANDOFF.tar.gz.sha256').write_text(digest+'  '+archive.name+'\n')
    write(root/'DELIVERY_COMPLETE.json',dict(at=now(),passed=True,RESULTS_sha256=sha(root/'RESULTS.html'),FINAL_ACCEPTANCE_sha256=sha(root/'FINAL_ACCEPTANCE.json'),handoff_sha256=digest,
        handoff_bytes=archive.stat().st_size,stopped_after_required_tasks=True));log('DELIVERY_COMPLETE',handoff_sha256=digest,bytes=archive.stat().st_size)
