"""Standalone scientific figures and a Chinese audit report."""
from common import *
from analyze import BLOCKS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import html

NAMES={'G_C02_BC_CP':'C02 C→P','G_TRI_PCP_OPEN':'PCP P→0','G_TRI_PCC_OPEN':'PCC P→0','G_TRI_PPP_OPEN':'PPP P→0'}
OPS=list(NAMES)
COLORS=['#2563a6','#d68a28','#358378','#ab557d']

def build_report(validation):
    agg=frame(OUT/'patient_seed_aggregates.tsv');paired=frame(OUT/'paired_patient_seed_aggregates.tsv')
    common=frame(OUT/'common_capacity4_dose_responses.tsv');bg=frame(OUT/'background_patient_seed_aggregates.tsv')
    labels=frame(OUT/'edit_mask_labels.tsv');source=frame(OUT/'registered_source_composition.tsv')
    desc=frame(OUT/'descriptive_responses.tsv');support=frame(OUT/'input_range_summary.parquet')
    manifest=[];plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'medium'})
    def done(fig,name,caption):
        fig.tight_layout();p=RUN/'figures'/(name+'.png');fig.savefig(p,dpi=170,bbox_inches='tight');plt.close(fig)
        manifest.append(dict(figure=name,path=str(p.relative_to(RUN)),caption=caption,evaluation_role='original_source_heldout',independent_unit='patient_after_seed_average'))
    def primary(df,op,slot):
        rep='EXT16' if op==OPS[0] else 'CLOSURE_FULL111'
        return df[(df.operation_id==op)&(df.slot==slot)&(df.background=='CT')&(df.representation==rep)]
    fig,axes=plt.subplots(1,2,figsize=(14,4.4))
    for ax,slot in zip(axes,[25,28]):
        x=np.arange(4);offset=0
        for exp,arm,k in [('T','T',1),('T','T',2),('T','T',4),('R1','M',1),('R0','M',1)]:
            q=labels[(labels.slot==slot)&(labels.experiment==exp)&(labels.arm==arm)&(labels.k==k)&(labels.status=='executable')]
            n=[q[q.operation_id==op].patient_id.nunique() for op in OPS]
            bars=ax.bar(x+(offset-2)*.15,n,width=.14,label=exp+' k='+str(k))
            ax.bar_label(bars,fontsize=7,padding=2);offset+=1
        ax.set_xticks(x,[NAMES[o] for o in OPS]);ax.set_ylabel('Independent patients');ax.set_title('Source-heldout capacity | slot %d | model-independent'%slot);ax.legend(fontsize=8,ncol=3)
    done(fig,'01_capacity','病例与匹配容量：T 不受对照不足阻断；每柱为患者数，非模型状态数。')
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for i,slot in enumerate([25,28]):
        for j,op in enumerate(OPS):
            ax=axes[i,j];q=primary(common,op,slot);q=q[(q.experiment=='T')&(q.arm=='T')]
            full=primary(agg,op,slot);full=full[(full.experiment=='T')&(full.arm=='T')]
            for h,style,label in [(full,'--','All feasible at each k'),(q,'-','Same patients, capacity ≥4')]:
                means=h.groupby('k').delta_risk730_pp.mean();ax.plot(means.index,means.values,style,marker='o',label=label)
            ns=[full[full.k==k].patient_id.nunique() for k in [1,2,4]]
            ax.axhline(0,color='#999',lw=.7);ax.set_xticks([1,2,4]);ax.set_xlabel('Actual physical edges k');ax.set_ylabel('Δrisk730 (percentage points)')
            ax.set_title('%s | slot %d | CT\ncommon n=%d; all n=%s'%(NAMES[op],slot,q.patient_id.nunique(),'/'.join(map(str,ns))),fontsize=9)
            if i==0 and j==0:ax.legend(fontsize=7)
    done(fig,'02_same_patient_dose','来源留出，同人整数剂量：实线为原容量≥4的同一患者子集；虚线为各 k 全部可实施者。CT 主模型：C02 用 EXT16，三角用 FULL111；单位为风险百分点。')
    fig,axes=plt.subplots(2,4,figsize=(16,6.8))
    for i,slot in enumerate([25,28]):
        for j,op in enumerate(OPS):
            ax=axes[i,j];q=primary(paired,op,slot);q=q[q.k==1];tick=[]
            for y,tier in enumerate(['R1','R0']):
                h=q[q.experiment==tier];v=h.delta_eta.to_numpy();tick.append('%s (n=%d)'%(tier,h.patient_id.nunique()))
                if len(v):ax.scatter(v,y+np.linspace(-.12,.12,len(v)),s=12,alpha=.6,color=COLORS[y]);ax.plot([np.median(v)],[y],'D',color='black',ms=4)
                else:ax.text(.5,y,'NA',transform=ax.get_yaxis_transform(),va='center',ha='center')
            ax.axvline(0,color='#999',lw=.8);ax.set_yticks([0,1],tick);ax.set_ylim(-.4,1.4);ax.set_xlabel('Δη(M) − Δη(L)');ax.set_title('%s | slot %d | CT | k=1'%(NAMES[op],slot),fontsize=9)
    done(fig,'03_matched_responses','来源留出，CT 主模型：C02 用 EXT16，三角用 FULL111。同患者、同算子、同实际 k、同种子的 M−L，先配对后在患者内平均。R0 独立匹配，NA 不填零。')
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for i,slot in enumerate([25,28]):
        for j,op in enumerate(OPS):
            ax=axes[i,j];q=primary(agg,op,slot);q=q[(q.experiment=='T')&(q.arm=='T')&(q.k==1)]
            vals=[q['delta_eta_'+b].mean() for b in BLOCKS];ax.barh(np.arange(4),vals,color=COLORS)
            ax.set_yticks(np.arange(4),['Target block','Other AP / composition','Coarse global','Coarse local / flags']);ax.axvline(0,color='#777',lw=.7)
            ax.set_title('%s | slot %d | CT | k=1\nn=%d; full mean Δη=%+.3g'%(NAMES[op],slot,q.patient_id.nunique(),q.delta_eta.mean()),fontsize=9);ax.set_xlabel('Signed mean contribution to Δη')
    done(fig,'04_four_component_ledger','来源留出，CT 主模型：C02 用 EXT16，三角用 FULL111。四分量在 η 尺度相加；保留正负与抵消。FULL111 目标块是完整注册组成块，OLD9 的 C02 仅归入实际已有的 C02 A/P，缺失的 EDGE08 与独立三角坐标不补造。')
    fig,axes=plt.subplots(2,3,figsize=(15,7))
    for i,slot in enumerate([25,28]):
        for j,op in enumerate(OPS[1:]):
            ax=axes[i,j];q=primary(bg,op,slot);q=q[(q.experiment=='T')&(q.arm=='T')&(q.k==1)]
            categories=['single_PCP','single_PCC','single_PPP','mixed'];ticks=[]
            for x,c in enumerate(categories):
                h=q[q.background_class==c];v=h.delta_eta.to_numpy();ticks.append(c.replace('single_','')+'\nn='+str(h.patient_id.nunique()))
                if len(v):ax.scatter(x+np.linspace(-.12,.12,len(v)),v,s=10,alpha=.6);ax.plot([x],[np.median(v)],'D',color='black',ms=4)
            ax.axhline(0,color='#999',lw=.7);ax.set_xticks(range(4),ticks);ax.set_ylabel('Δη');ax.set_title('%s | slot %d | FULL111 CT | k=1'%(NAMES[op],slot),fontsize=9)
    done(fig,'05_triangle_shared_background','已锁掩膜的原始 PCC/PCP/PPP 暴露背景；类别间人群不同，种子可能跨类，不能据此推断背景独立致效。实际结构转化另列账本。')
    fig,axes=plt.subplots(2,4,figsize=(16,7.4))
    for i,slot in enumerate([25,28]):
        for j,op in enumerate(OPS):
            ax=axes[i,j];q=agg[(agg.operation_id==op)&(agg.slot==slot)&(agg.experiment=='T')&(agg.arm=='T')&(agg.k==1)]
            rep='EXT16' if op==OPS[0] else 'CLOSURE_FULL111';ticks=[]
            for x,(bb,rr) in enumerate([('CT',rep),('T',rep),('CT','OLD9'),('T','OLD9')]):
                h=q[(q.background==bb)&(q.representation==rr)];inside=h[h.both_before_after_within_range]
                ticks.append(bb+' '+('EXT16' if rr=='EXT16' else 'FULL111' if rr!='OLD9' else 'OLD9')+'\nn=%d/%d'%(h.patient_id.nunique(),inside.patient_id.nunique()))
                if len(h):ax.scatter([x-.1],[h.delta_risk730_pp.mean()],color=COLORS[0],label='All' if x==0 else None)
                if len(inside):ax.scatter([x+.1],[inside.delta_risk730_pp.mean()],marker='s',color=COLORS[1],label='Before & after within range' if x==0 else None)
                else:ax.text(x+.1,0,'NA',fontsize=6,rotation=90,va='bottom')
            ax.axhline(0,color='#999',lw=.7);ax.set_xticks(range(4),ticks,fontsize=7);ax.set_ylabel('Mean Δrisk730 (pp)');ax.set_title('%s | slot %d | k=1'%(NAMES[op],slot),fontsize=9)
            if i==0 and j==0:ax.legend(fontsize=6)
    done(fig,'06_model_input_support','CT/T、扩展模型/OLD9 分列；全状态与编辑前后均在边际训练范围内的敏感性分列。NA 是支持不足。来源构成见下表。')
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    for i,slot in enumerate([25,28]):
        for j,op in enumerate(OPS):
            ax=axes[i,j];q=primary(agg,op,slot);q=q[(q.experiment=='T')&(q.arm=='T')&(q.k==1)]
            h=q.groupby('source_id').agg(mean=('delta_risk730_pp','mean'),n=('patient_id','nunique'))
            y=np.arange(len(h));ax.scatter(h['mean'],y,color=COLORS[j],s=32)
            ax.set_yticks(y,[str(s)+' (n=%d)'%row.n for s,row in h.iterrows()]);ax.axvline(0,color='#999',lw=.7)
            ax.set_xlabel('Mean Δrisk730 (percentage points)');rep='EXT16' if op==OPS[0] else 'FULL111'
            ax.set_title('%s | slot %d | %s CT | k=1\nsource-heldout, total n=%d'%(NAMES[op],slot,rep,q.patient_id.nunique()),fontsize=9)
    done(fig,'07_sources','来源分层的患者种子均值，CT 主模型、实际 k=1；每个来源标签标患者 n。大来源主导的总体方向不代表跨来源普遍成立。')
    save('figure_manifest.tsv',manifest)
    main=desc[(desc.background=='CT')&(desc.experiment=='T')&(desc.arm=='T')&(desc.k==1)]
    main=main[((main.operation_id==OPS[0])&(main.representation=='EXT16'))|((main.operation_id!=OPS[0])&(main.representation=='CLOSURE_FULL111'))]
    cols=['slot','operation_id','representation','n_patients','n_sources','delta_eta_mean','delta_eta_median','delta_risk730_pp_mean','delta_risk730_pp_median','delta_eta_negative_fraction']
    match=desc[(desc.background=='CT')&(desc.arm=='M_minus_L')&(desc.k==1)]
    match=match[((match.operation_id==OPS[0])&(match.representation=='EXT16'))|((match.operation_id!=OPS[0])&(match.representation=='CLOSURE_FULL111'))]
    def table(df):return df.to_html(index=False,border=0,float_format=lambda x:'%.5g'%x,na_rep='NA',escape=True,classes='data')
    figures=''.join('<figure><img src="%s" alt="%s"><figcaption>%s</figcaption></figure>'%(r['path'],r['figure'],html.escape(r['caption'])) for r in manifest)
    tsummary=frame(OUT/'triangle_actual_transformation_summary.tsv')
    trans_top=tsummary[tsummary.before_type.str.endswith(tuple(['|PCP','|PCC','|PPP']))]
    statuses=labels.groupby(['experiment','status']).size().unstack(fill_value=0).reset_index()
    documents=[('VALIDATION_COMPLETE.json','工程验收'),('FINAL_ARTIFACT_VERIFICATION.json','最终文件与资产核验'),('GRAPH_VALIDATION_CLOSEOUT.json','专项结案'),
        ('analysis_coverage.tsv','按操作、来源与实际 k 的覆盖'),('dose_feasibility.tsv','完整剂量可行性与 NA'),('patient_responses.parquet','逐患者全部种子/模型风险'),('paired_responses.tsv','同患者同 k 配对差'),
        ('OLD9_LEDGER_POLICY_AUDIT.json','OLD9 已有 C02 坐标归类审计'),('block_response_ledger.tsv','四分量与抵消'),('input_block_ledger.parquet','逐输入坐标账本'),('motif_transition_ledger.parquet','真实窗口结构转化'),
        ('locus_reorganization_ledger.parquet','locus 新生、消失、足迹与重组'),('training_input_range_audit.parquet','完整前后范围审计（稀疏无损表示）'),
        ('matching_balance_diagnostics.tsv','四项 TV、标量与逐状态比例不平衡'),('matching_balance_executed_pairs.tsv','实际进入掩膜的配对协变量'),('source_stratified_responses.tsv','逐来源结果'),('response_intervals.tsv','2000 次来源簇区间及不可估计状态'),
        ('nonestimable_items.tsv','所有锁定设计 NA'),('analysis_nonestimable_items.tsv','区间不可估计明细'),('implementation_failure_history.json','已修复工程尝试'),('technical_failures.tsv','未解决技术失败表')]
    links=''.join('<li><a href="results/%s">%s</a></li>'%(a,b) for a,b in documents)
    text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V1.13 母图关系专项验证</title><style>
body{font-family:system-ui,"Noto Sans CJK SC",sans-serif;color:#243044;background:#f3f5f8;margin:0;line-height:1.7}main{max-width:1440px;margin:auto;background:white;padding:42px}h1{line-height:1.25;color:#163e65}h2{margin-top:38px;border-bottom:1px solid #dae1e9;padding-bottom:8px}.lead{font-size:18px}.badge{display:inline-block;padding:7px 15px;background:#e6f2ef;color:#246452;border-radius:6px;margin:4px}.note{background:#eef3fa;border-left:4px solid #346b9d;padding:18px}table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}td,th{padding:7px 10px;border-bottom:1px solid #dce3eb;white-space:nowrap;text-align:right}th{background:#edf2f7}figure{margin:28px 0}img{width:100%%;height:auto}figcaption{font-size:14px;color:#53647a}a{color:#1d61a0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px}code{background:#edf2f7;padding:2px 5px}li{margin:4px 0}footer{margin-top:40px;color:#5c687a;font-size:13px}</style><main>
<p>独立专项 · V1.13 · H0–H5 · 来源留出母图关系计算干预</p><h1>整数边剂量、分级匹配与完整模型响应</h1>
<p class="lead">规定可行实验已全部执行并验收。结果描述目标关系响应，以及可匹配子集的 motif 角色和伴随上下文差异。</p>
<div class="badge">工程验收通过</div><div class="badge">规定实验完成</div><div class="badge">H5 后停止</div>
<p>登记 132 位来源留出患者，其中原计数 101 位持有至少一种目标。实际执行 <b>%(patients)d 位患者、%(masks)d 个去重物理掩膜、%(models)d 个图×模型非零状态</b>。每个状态仅用患者自己的原外层 slot。多个模型、种子、共享操作标签不增加独立患者数。</p>
<div class="note">既有队列的 L1 响应和部分候选此前已被研究；prior_L1_response_exposure=true。本轮不是全新独立、外部或前瞻性验证。R1 控制已注册的基本空间属性，完整邻域组织比例仍有不平衡；M−L 不能解释为排除所有邻域差异后的 motif 独立作用。关系覆盖不声称生成可实现的新组织几何。</div>
<h2>CT 主分析：目标剂量 k=1</h2>%(main)s
<p>Δη=η编辑后−η原图；Δrisk730=100×(risk编辑后−risk原图)，单位为百分点。先在患者内平均三个固定种子，再汇总患者。OLD9、T、slot25/28 均分列；不跨模型混合 η 绝对值，不用 C02 与三角风险大小作重要性排名。</p>
<h2>可实施性与精确配对</h2>%(status)s%(coverage)s<p>容量不足为 NA；未缩小剂量，未按响应换边、换规则或补病例。T 不依赖 L 容量。真正零编辑另存于 heldout_zero_predictions.tsv。</p>%(match)s
<h2>六组预定图</h2>%(figures)s
<h2>三角实际结构转化</h2>%(trans)s<p>表中为窗口实例转化，不能当作三角唯一 locus 数。多边状态记录真实终点；完整账本同时覆盖 C/P/U、AP 四至六节点及 locus 足迹并集重组。</p>
<h2>来源构成与输入支持范围</h2>%(source)s
<p>全部可行状态进入主描述。输入范围取同一冻结模型原训练患者：AP 注册输入及 coarse 全局/局部标准化坐标。完整检查每个实际消费坐标；未变但原已越界也计入。%(outside)d 个图×模型状态基线已有越界，%(newoutside)d 个状态产生新的越界坐标。范围是边际支持诊断，不是联合分布支持或组织可实现性；不裁剪、不重训、不按越界改选边。</p>%(support_note)s
<p>来源簇 bootstrap 固定 2000 次，同一 slot 的所有模型、剂量、M/L 和账本共用来源权重；只有患者≥10、来源≥3且有效次数≥1900才给探索性 95%% 区间。空子集不填零、不补抽，来源簇少的局限保留。</p>
<h2>验收与可复跑交付</h2><p>12 模型原预测、101 人完整原图重测、零/sham/恢复、两算子真实多边全范围等价、全部锁定状态、独立计数与分母、四块账本和历史资产哈希均已核验。新增生存拟合、规则拟合、表示训练和组织标签编辑均为 0。</p>
<ul class="grid">%(links)s</ul><p><a href="code/reproduce.py">可复跑入口</a> · <a href="code/verify_artifacts.py">独立文件验证</a> · <a href="inputs_manifest.json">历史输入哈希</a> · <a href="ARTIFACT_SCHEMA.txt">字段与缓存合同</a> · <a href="NEXT_EXECUTION.md">停止与下一步说明</a></p>
<div class="note">graph_validation_complete=true 仅代表本专项注册范围完成；科学上的 motif 选址优势仍未获独立验证。triangle_L1_complete=true；layer3_complete=false；tissue_edit_started=false。已在 H5 停止，未启动组织替换、NODE01、SEM01、RULE01、额外来源折或新训练。</div><footer>生成于 %(time)s。历史结果、原图和总方案只读。独立运行目录：%(run)s。</footer></main></html>'''%dict(patients=validation['patient_count'],masks=validation['unique_graph_masks'],models=validation['unique_graph_model_states'],
        main=table(main[cols]),status=table(statuses),coverage=table(frame(OUT/'analysis_coverage.tsv')),match=table(match[[c for c in ['slot','operation_id','experiment','representation','n_patients','n_sources','delta_eta_mean','delta_risk730_pp_mean'] if c in match]]),
        figures=figures,trans=table(trans_top),source=table(source),outside=int(support.before_any_outside.sum()),newoutside=int(support.newly_any_outside.sum()),support_note=('<p>本轮“编辑前后均在全部消费输入边际范围内”的敏感性无可纳入患者，逐模型/操作/剂量记 NA；全部可行状态仍进入主描述。</p>' if not support.both_before_after_within_range.any() else ''),links=links,time=now(),run=html.escape(str(RUN)))
    (RUN/'RESULTS.html').write_text(text)
    (RUN/'NEXT_EXECUTION.md').write_text('# V1.13 已在 H5 停止\n\n注册的全部可行掩膜已执行；设计支持不足保留 NA，技术验收与科学支持分开。\n\ntriangle_L1_complete=true；graph_validation_complete=true；layer3_complete=false；tissue_edit_started=false。\n\n未开始组织标签替换、NODE01、SEM01、RULE01、额外来源折或任何新训练。后续具体范围应以此次逐患者响应、R1 不平衡、来源集中和输入越界诊断为依据，需另行明确指令。不得据本轮更大的风险变化宣称 motif 扰动优于一般组织扰动。\n\n复跑：使用已登记的 Python，运行 `code/reproduce.py --new-output <不存在的新时间戳目录>`。只验证交付可运行 `code/verify_artifacts.py`。\n')
    (RUN/'ARTIFACT_SCHEMA.txt').write_text('''V1.13 registered H0-H5 artifact contract
All tables are under results/ unless explicitly at run root. Missing nonzero doses are NA, never zero.
STAGE_DESIGN_LOCK.json: training-only rules; ENGINE_FREEZE.json: passed real multi-edge gate; HELDOUT_MASK_LOCK.json: complete feasibility and actual masks, before heldout nonzero risk.
edit_masks.tsv: one physical mask, unique patient/slide/operator/edge set/measurement identity. edit_mask_labels.tsv and dose_feasibility.tsv: full 15312 planned labels, including NA. mask_sampling_orders.tsv: complete original sorted/shuffled streams and nested prefixes.
patient_responses.parquet: feasible label x four own-slot models, risk730 probabilities, delta_risk730_pp in percentage points, full eta and four signed components. mask_responses.parquet: deduplicated mask/operation/model. Multiple seeds/models/operations do not add patients.
paired_responses.tsv: same patient, operator, actual k and seed, M-L; seeds averaged afterwards in paired_patient_seed_aggregates.tsv. T and matched M populations are separate.
block_response_ledger.tsv: seed-averaged four-block eta ledger; no unstable contribution percentages. input_block_ledger.parquet: all changed raw AP and standardized coarse coordinates, coefficients, delta_eta. Clinical delta is zero. OLD9 C02 uses its existing C02 A/P only; absent EDGE08 and independent triangle coordinates are not fabricated. target-only is an input diagnostic of the same real measured edit.
window_relation_overrides.parquet: every selected pair in every coobserved original window, including unchanged original P/C/none observations. No unknown-to-none conversion or original-none edge birth.
motif_transition_ledger.parquet: window induced 2-3 and AP 4-6 true final structures. locus_reorganization_ledger.parquet: removed/formed loci with window lists and exact atom support union. These units are distinct.
all_changed_features.parquet: every changed model-independent feature, including denominators, local validity/empty, all AP and 2-3 types. Unregistered types remain in original opportunity/root denominator contracts without adding columns.
frozen_training_input_ranges.parquet: every original coordinate's marginal training min/max and consumption flag. training_input_range_audit.parquet: lossless sparse per-state audit, retaining ALL changed coordinates and ALL before/after out-of-range coordinates, including unchanged baseline outside coordinates; every omitted coordinate is proven unchanged and inside. input_range_summary.parquet exhaustively counts all consumed coordinates. No clipping or refitting.
Complete model inputs: cache/patient_results/<patient>/complete_original_model_inputs.npz plus exhaustive input_block_ledger.parquet changed-coordinate values; coordinate identities/indices and frozen transforms map the arrays. Model-independent complete edited measurements are gzip pickles in cache/states/<mask>.pkl.gz. Caches are rebuildable and not part of output artifact checksums.
matching_balance.tsv: exact stored endpoint permutation, eight signed standardized scalar differences, four TV values, all 4x20 state proportion differences, and two relative area differences. R05 is diagnostic only. R0/R1 maximum matchings are independent and checked by unweighted bipartite matching.
source_bootstrap_slot*.npz in inputs/: synchronized 2000 source multiplicity weights from ALL original sources of that slot. Empty subset resamples invalid; no refill; at least 1900 valid for intervals. response_intervals.tsv: exploratory means, medians, interval validity and NA reasons.
inputs_manifest.json at root: every actually read historical scientific asset's initial SHA256 and size. code/, protocol/, environment, model registry, locks and final artifact verification preserve reproducibility. Read-only historical SQLite connections are immutable URIs; runtime guard rejects outside-run writes and new fitting compatibility APIs.
''')
