"""Offline report, complete acceptance, manifests and executable handoff."""
from abl_utils import *
import html,re,zipfile

LABELS={'risk730_abs_0.1pp':'0.1 pp（主终点）','risk730_abs_0.05pp':'0.05 pp','risk730_abs_0.2pp':'0.2 pp','eta_abs_0.005':'|Δη| ≥ 0.005'}
CN={'D_location_S19':'位置差异：固定 S19','D_location_next':'位置差异：固定次优状态','D_recipient_M':'替换目标差异：motif 位置',
    'D_recipient_W':'替换目标差异：W 位置','I_location_recipient':'位置 × 替换目标交互','D_strategy':'原策略差异 M19 − W'}

def fmt(x):return 'NA' if pd.isna(x) else f'{x:.4f}'
def ci_text(row):return f'{row.estimate:.4f} [{row.lower:.4f}, {row.upper:.4f}]'

def protection():
    start=frame(OUT/'PROTECTED_INPUTS_START.tsv');end=[]
    for i,r in enumerate(start.itertuples()):
        p=Path(r.path);actual=sha(p);same=p.stat().st_size==r.bytes and actual==r.sha256
        assert same,('protected input changed',r.path)
        end.append(dict(path=r.path,bytes=p.stat().st_size,sha256=actual,unchanged=same))
        if i%2000==0:say('K5_PROTECTION_PROGRESS',checked=i,total=len(start))
    save('PROTECTED_INPUTS_END.tsv',end)
    return dict(passed=True,files=len(end),all_content_unchanged=True)

def budget():
    calls={}
    for p in sorted((RUN/'logs').glob('forwards_*.jsonl')):
        for line in p.read_text().splitlines():
            r=json.loads(line);calls.setdefault(r['call_id'],[]).append(r)
    counts=Counter();prod=Counter();failed=[];incomplete=[]
    for call,events in calls.items():
        first=events[0];last=events[-1];category=first['category'];counts[category+'__attempted']+=1
        counts[category+'__'+last['status']]+=1
        if category=='production_new_state':prod[first['state_id']]+=1
        if last['status']=='failed':failed.append(last)
        if last['status']=='started':incomplete.append(last)
    assert len(prod)==266 and not incomplete
    result=dict(at=now(),new_fits=0,scientific_new_unique_states=266,production_unique_states=len(prod),
      production_initial_calls=len(prod),production_attempts=sum(prod.values()),production_retry_attempts=sum(v-1 for v in prod.values()),
      complete_forward_call_categories=dict(counts),failed_attempts=failed,incomplete_attempts=incomplete,
      K0_engineering_backbone_only_replays=1,historical_reuse_logical_aliases=914,new_logical_aliases_reusing_history=164,
      models_predicted=['CT/CLOSURE_FULL111/slot25'],AP_key_scope='All AP counts; independent Python canonicalization of fixed first three instances/order/state; native kernel frozen.')
    js(OUT/'COMPUTATION_BUDGET.json',result);return result

def figures(arms,intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    ep='risk730_abs_0.1pp';order=['M19','Mnext','W19','W'];means=arms[arms.endpoint.eq(ep)].groupby('arm').E.mean().reindex(order)
    source=pd.DataFrame(dict(arm=order,mean_E=means.to_numpy()));save('FIG_CROSS_ARM_SOURCE.tsv',source)
    source.to_csv(RUN/'figures/cross_arm_source.tsv',sep='\t',index=False)
    eff=intervals[intervals.endpoint.eq(ep)&intervals.contrast.isin(['D_location_S19','D_location_next'])].copy()
    eff.to_csv(RUN/'figures/location_contrast_source.tsv',sep='\t',index=False)
    colors=['#245e8b','#5799bc','#bc6d37','#d9a774'];fig,ax=plt.subplots(1,2,figsize=(9,3.25),gridspec_kw={'width_ratios':[1,1.35]})
    ax[0].bar(order,means,color=colors,width=.67);ax[0].set_ylim(0,1);ax[0].set_ylabel('Area-efficiency score E');ax[0].set_title('Four fixed cells',loc='left')
    for j,v in enumerate(means):ax[0].text(j,v+.025,f'{v:.3f}',ha='center',fontsize=9)
    for j,name in enumerate(['D_location_S19','D_location_next']):
        for offset,label,color in [(.10,'paired_patient','#245e8b'),(-.10,'paired_source_cluster','#a65d2b')]:
            r=eff[eff.contrast.eq(name)&eff.bootstrap.eq(label)].iloc[0];y=1-j+offset
            ax[1].plot([r.lower,r.upper],[y,y],color=color,lw=2,label='Patient' if j==0 and label=='paired_patient' else 'Source cluster' if j==0 else None)
            ax[1].scatter(r.estimate,y,c=color,s=24,zorder=3)
    ax[1].axvline(0,color='#888',ls='--',lw=.8);ax[1].set_yticks([1,0],['Fixed S19','Fixed runner-up']);ax[1].set_xlabel('Motif location − W location (E)')
    ax[1].set_ylim(-.45,1.5);ax[1].legend(frameon=False,fontsize=8,loc='upper left');ax[1].set_title('Co-primary location contrasts, 97.5% CI',loc='left')
    fig.suptitle('Location × recipient ablation | 30 internal evaluation patients | |Δrisk730| ≥ 0.1 pp',fontsize=10,y=1.02)
    fig.tight_layout()
    for suffix in ['png','pdf','svg']:fig.savefig(RUN/'figures'/('cross_ablation.'+suffix),dpi=200,bbox_inches='tight')
    plt.close(fig)
    table=[]
    for e in PLAN['endpoints']:
        ep=e['id'];row=[ep.replace('risk730_abs_','').replace('eta_abs_','eta ')]
        row += [f'{arms[arms.endpoint.eq(ep)&arms.arm.eq(a)].E.mean():.3f}' for a in order]
        for name in ['D_location_S19','D_location_next']:
            for boot in ['paired_patient','paired_source_cluster']:
                r=intervals[intervals.endpoint.eq(ep)&intervals.contrast.eq(name)&intervals.bootstrap.eq(boot)].iloc[0];row.append(f'{r.estimate:.3f}\n[{r.lower:.3f}, {r.upper:.3f}]')
        table.append(row)
    columns=['Endpoint',*order,'S19: patient','S19: source','Next: patient','Next: source']
    pd.DataFrame(table,columns=columns).to_csv(RUN/'figures/result_table_source.tsv',sep='\t',index=False)
    fig,axis=plt.subplots(figsize=(12,2.9));axis.axis('off');tab=axis.table(cellText=table,colLabels=columns,loc='center',cellLoc='center',colWidths=[.16]+[.07]*4+[.14]*4)
    tab.auto_set_font_size(False);tab.set_fontsize(7.5);tab.scale(1,2.6)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('#d5dce1')
        if i==0:cell.set_facecolor('#e8eef3');cell.set_text_props(weight='bold')
    axis.set_title('Four endpoints: mean E and location contrasts with 97.5% intervals',fontsize=11,pad=16)
    for suffix in ['png','pdf','svg']:fig.savefig(RUN/'figures'/('result_table.'+suffix),dpi=200,bbox_inches='tight')
    plt.close(fig)

def tables_for_paper(arms,ci,hit):
    rows=[]
    for e in PLAN['endpoints']:
        ep=e['id'];row=dict(endpoint=ep,primary=e['primary'])
        for arm in ['M19','Mnext','W','W19']:
            row[arm+'_mean_E']=arms[arms.endpoint.eq(ep)&arms.arm.eq(arm)].E.mean()
            h=hit[hit.endpoint.eq(ep)&hit.arm.eq(arm)].iloc[0];row[arm+'_any_point_hit_proportion']=h.any_point_hit_proportion;row[arm+'_max_q_hit_proportion']=h.max_q_hit_proportion
        for name in PLAN['contrasts']['definitions']:
            for boot in ['paired_patient','paired_source_cluster']:
                r=ci[ci.endpoint.eq(ep)&ci.contrast.eq(name)&ci.bootstrap.eq(boot)].iloc[0]
                row[name+'__'+boot]=ci_text(r)
        rows.append(row)
    save('PAPER_READY_TABLE.tsv',rows)
    c=read(OUT/'CLAIM_MATRIX.json');sentences=[]
    for target,name in [('S19','D_location_S19'),('original runner-up state','D_location_next')]:
        g=ci[ci.endpoint.eq('risk730_abs_0.1pp')&ci.contrast.eq(name)];p=g[g.bootstrap.eq('paired_patient')].iloc[0];s=g[g.bootstrap.eq('paired_source_cluster')].iloc[0]
        sentences.append(f'With the recipient fixed to {target}, the motif-minus-W mean efficiency difference was {p.estimate:.4f} (97.5% patient interval {p.lower:.4f} to {p.upper:.4f}; source-cluster interval {s.lower:.4f} to {s.upper:.4f}).')
    r=ci[ci.endpoint.eq('risk730_abs_0.1pp')&ci.contrast.eq('I_location_recipient')]
    p=r[r.bootstrap.eq('paired_patient')].iloc[0];s=r[r.bootstrap.eq('paired_source_cluster')].iloc[0]
    text='Methods\nWe crossed the original motif and W location rules with two fixed recipient rules (S19 and the original patch-specific runner-up state) in the same frozen clinical-plus-tissue predictor, using the 30 previously included internal evaluation patients (FP 7, HJ 1, HU 11, RD 11). The original S02-pixel budgets (0.001, 0.0025, 0.005, 0.01, 0.025) and three motif seeds were retained. W19 is a constructed crossed-ablation arm using the fixed W mask. This additional analysis plan was fixed before calculating the new responses; the previous V1.21 results had already been examined.\n\nAt each response threshold, a* was the minimum measured edited area divided by the original S02 area among the five observed points reaching the threshold. E=1−a*/0.025 for a hit and E=0 otherwise. Scores were calculated separately for each motif seed and averaged within patient, followed by equal patient weighting. Patient and source-cluster paired bootstraps used 10,000 draws; source resampling retained all patients from each sampled source, including repetitions. Two-sided 97.5% intervals for the two co-primary location contrasts at |Δrisk730|≥0.1 percentage points followed the prespecified Bonferroni rule. Support required positive lower bounds under both bootstrap schemes. Other contrasts and thresholds were descriptive.\n\nResults\n'+' '.join(sentences)+f' The interaction estimate on the E scale was {p.estimate:.4f} (patient interval {p.lower:.4f} to {p.upper:.4f}; source interval {s.lower:.4f} to {s.upper:.4f}).'
    text+='\n\nTable notes\nThe unit is the patient, not a seed, budget or patch. M19 and Mnext have three equally weighted seed paths per patient; W and W19 are deterministic. Hit proportions include all 30 patients with motif seed weights of 1/3. Conditional a* summaries divide by the hit weight and give the number of patients represented. Identical masks and areas are preserved when changing the recipient at a fixed location rule; equal nominal budgets across location rules do not guarantee equal realized areas. Exact nonzero area overlaps, when present, are descriptive only. An increase in absolute model response does not imply a reduction in predicted risk or clinical benefit. Conclusions are confined to this frozen predictor, internal population, two recipient rules and measured budget paths; no external confirmation or strict equal-area redesign is claimed.\n'
    (OUT/'PAPER_READY_TEXT.txt').write_text(text)

def report(acceptance):
    arms=frame(OUT/'PATIENT_ARM_ENDPOINTS.tsv');ci=frame(OUT/'BOOTSTRAP_INTERVALS.tsv');hit=frame(OUT/'HIT_AND_AREA.tsv');claims=read(OUT/'CLAIM_MATRIX.json')
    figures(arms,ci);tables_for_paper(arms,ci,hit)
    primary='risk730_abs_0.1pp';curves=frame(OUT/'QUERY_CURVES.parquet');signed=[]
    for arm,g in curves[curves.q.eq(.025)].groupby('arm'):
        weights=np.full(len(g),1/3 if arm.startswith('M') else 1.)
        signed.append(dict(arm=arm,n_patients=30,patient_weight=float(weights.sum()),mean_delta_eta=float(np.average(g.delta_eta,weights=weights)),
          mean_delta_risk730_pp=float(np.average(g.delta_risk730_pp,weights=weights)),increase_proportion=float(np.average(g.delta_risk730.gt(0),weights=weights)),
          decrease_proportion=float(np.average(g.delta_risk730.lt(0),weights=weights)),zero_proportion=float(np.average(g.delta_risk730.eq(0),weights=weights))))
    signed=save('SIGNED_RESPONSES.tsv',signed)
    armrows=[]
    for arm in ['M19','Mnext','W','W19']:
        h=hit[hit.endpoint.eq(primary)&hit.arm.eq(arm)].iloc[0]
        armrows.append({'臂':arm,'位置':'motif' if arm.startswith('M') else 'W','替换目标':'S19' if arm in ['M19','W19'] else '原始逐 patch 次优状态',
          '平均 E':h.mean_E,'任一点达标比例':h.any_point_hit_proportion,'最大 q 点达标比例':h.max_q_hit_proportion,'命中权重':h.hit_weight,'命中患者数':h.hit_patients,'命中条件平均 a*':h.conditional_mean_a_star})
    main=ci[ci.endpoint.eq(primary)&ci.contrast.isin(['D_location_S19','D_location_next'])]
    explain=ci[ci.endpoint.eq(primary)&~ci.contrast.isin(['D_location_S19','D_location_next'])]
    exact=read(OUT/'EXACT_AREA_OVERLAP_SUMMARY.json')
    def table(df):return df.to_html(index=False,border=0,classes='data',float_format=lambda x:f'{x:.6g}',na_rep='NA',escape=True)
    def collapse(title,df):return '<details><summary>'+html.escape(title)+'</summary><div class="scroll">'+table(df)+'</div></details>'
    def link(path,label=None):return '<a href="'+html.escape(path)+'">'+html.escape(label or path)+'</a>'
    supported=[]
    if claims['location_advantage_S19_supported']:supported.append('S19')
    if claims['location_advantage_next_supported']:supported.append('原始次优状态')
    conclusion='两种固定替换目标下均满足预定的位置优势支持条件。' if len(supported)==2 else ('仅在 '+supported[0]+' 替换目标下满足预定支持条件。' if supported else '两种固定替换目标均未满足预定的位置优势支持条件。')
    scope='同一冻结 CT/CLOSURE_FULL111/slot25；30 名既有内部评价患者（FP 7、HJ 1、HU 11、RD 11），均为原模型 test=True、training=False。'
    body=f'<h1>位置选择 × 替换目标：ABL266 统一结果</h1><p class="lead">{scope}</p><p>主终点：|Δrisk730| ≥ 0.001（0.1 个百分点）。{conclusion}</p>'
    body+='<h2>四臂与两个主位置比较</h2>'+table(pd.DataFrame(armrows))+table(main)
    body+='<p>M19 = motif → S19；Mnext = motif → 原始次优状态；W = 原 W 位置 → 原始次优状态；W19 = 固定 W 掩膜 → S19。W19 是本研究构造的交叉消融臂。M 臂逐种子评分后在患者内等权平均，W 臂每患者一次。</p>'
    body+='<img class="figure" src="figures/cross_ablation.svg" alt="Four arm E and both location contrasts with 97.5 percent intervals"><p>图：四臂患者等权平均 E；两个固定替换目标下的位置差异及患者、来源簇 97.5% 区间。正值表示 motif 位置的 E 较高。</p>'
    body+='<h2>替换目标与交互</h2>'+table(explain)+'<p>直接查看交互 I 的估计与区间；一个位置比较获支持、另一个未获支持，本身不构成交互证据。此处是 E 评分尺度的差值分解，不能换算为生物学因果贡献比例。</p>'
    body+='<p>D_location_S19 = M19 − W19；D_location_next = Mnext − W；D_recipient_M = M19 − Mnext；D_recipient_W = W19 − W；I = D_location_S19 − D_location_next = D_recipient_M − D_recipient_W；D_strategy = M19 − W。所有恒等式均经独立验收。</p>'
    body+='<h2>四个响应终点、命中与实际面积</h2><p>a* 取五个已测点中所有达标点的最小实际编辑面积 / 原始 S02 面积；不假设单调、不插值。命中时 E=1−a*/0.025，未达标时 E=0 且 a*=NA。上限命中的 hit=True 即使 E=0，仍与未命中分开保存。</p>'
    body+='<img class="figure" src="figures/result_table.svg" alt="All four endpoints and primary location effects">'+table(hit)
    body+='<p>任一点达标比例与最大 q 点达标比例均保留。命中条件面积以命中权重为分母，另列实际涉及患者数；M 每种子权重 1/3、W 每路径权重 1。条件分母不等于全体 30 人。</p>'
    body+=collapse('全部 24 个对比点估计',frame(OUT/'CONTRASTS.tsv'))+collapse('全部 48 条 97.5% 区间',ci)
    body+=collapse('固定替换目标的配对命中类别与 both_hit 条件面积差',frame(OUT/'PAIRED_HIT_CATEGORIES.tsv'))
    body+='<p>both_hit、M_only、W_only、neither_hit 每患者种子权重均为 1/3，每个比较四类权重总和为 30；both_hit 的 a* 差仅描述两侧均命中的路径。</p>'
    body+='<h2>面积账本与精确等面积覆盖</h2><p>相同位置下改变替换目标，物理掩膜和 changed_pixels 完全相同。跨位置保留相同预算上限，但实际面积可能不同；本轮未设计严格等实际面积新掩膜。</p>'
    body+=f'<p>同 q、两侧均非零且 changed_pixels 精确相等的种子配对共 {exact["nonzero_exact_pairs"]} 条，两个替换目标共 {exact["target_specific_rows"]} 条描述记录。'+('零配对；相应响应差为 NA。' if not exact['nonzero_exact_pairs'] else '全部这样的配对均列出；零编辑相等不纳入。')+'</p>'
    body+=collapse('全部 450 条 M/W 实际面积配对',frame(OUT/'AREA_BALANCE.tsv'))+collapse('全部精确非零等面积描述',frame(OUT/'EXACT_AREA_OVERLAP.tsv'))
    body+='<h2>风险方向、来源与留一来源</h2><p>下表为最大 q 点的有符号响应。绝对响应增大不等同风险降低，也不代表患者临床获益。</p>'+table(signed)
    body+=collapse('四个来源分别报告',frame(OUT/'SOURCE_RESULTS.tsv'))+collapse('留一来源结果',frame(OUT/'LEAVE_ONE_SOURCE_OUT.tsv'))
    body+='<h2>分析解释与完整数据</h2><p>本方案在新增响应计算前固定；原 V1.21 结果此前已被查看，因此属于既往结果后的追加交叉消融。两个主位置比较各用 97.5% 区间，按两个预定比较的 Bonferroni 规则控制名义多重性；支持条件为患者与来源簇区间下界均大于零。其他终点与对比同级区间仅作描述。</p>'
    body+='<p>患者与来源簇 bootstrap 各 10,000 次，seed=2026101921，linear 分位点 0.0125/0.9875。来源簇抽取四个来源、保留各来源全部患者，来源重复次数作为患者权重；并非四个来源均值等权。种子、预算、patch 不作为独立患者。</p>'
    body+=collapse('全部 960 条路径 × 终点记录',frame(OUT/'PATH_ENDPOINTS.tsv'))+collapse('全部 480 条患者 × 臂 × 终点记录',arms)
    body+='<h2>完成与独立验收</h2>'+table(pd.DataFrame([acceptance]))
    body+='<p>106 个 W19 与 160 个 Mnext 新状态均完成全图重建、全部输入测量和主 CT 前向。全部 266 个新状态独立复核 parent、窗口、全部物理关系、低阶诱导枚举与空间聚合、全局和局部组织输入、AP 全计数及机会数、主 CT 预测、η 账本与恢复。AP 独立 Python 规范键范围为每状态每阶固定前三个实例，native kernel 身份冻结；不声称全部 AP 实例均独立重枚举。</p>'
    body+='<p>30 人基线、零编辑和同标签 sham 均通过。历史 M19/W 四终点及第一种子 Mnext 完整复现。历史资产保护清单复核未变。未新增拟合、患者、模型或关系编辑；论文未自动修改。K5 后停止。</p>'
    files=['results/FINAL_ACCEPTANCE.json','results/K5_STATISTICS_ACCEPTANCE.json','results/HISTORICAL_REPRODUCTION.json','results/COMPUTATION_BUDGET.json',
      'results/ALIAS_LOCK.tsv','results/RISK_RESPONSES.parquet','results/PATH_ENDPOINTS.tsv','results/BOOTSTRAP_INTERVALS.tsv','results/AREA_BALANCE.tsv',
      'results/EXACT_AREA_OVERLAP.tsv','results/PAPER_READY_TABLE.tsv','results/PAPER_READY_TEXT.txt','results/DATASET_MANIFEST.json','EXTERNAL_DEPENDENCIES.json','README_REPRODUCE.txt','NEXT_EXECUTION.txt']
    body+='<ul>'+''.join('<li>'+link(x)+'</li>' for x in files)+'</ul>'
    css='body{font:15px/1.6 system-ui,sans-serif;color:#20303d;max-width:1300px;margin:30px auto;padding:0 22px}h1{font-size:28px}h2{margin-top:38px;border-bottom:1px solid #d4dde4}.lead{color:#426075}.data{border-collapse:collapse;font-size:12px;display:block;overflow:auto;max-width:100%}.data th,.data td{padding:8px;border-bottom:1px solid #d9e1e7;white-space:nowrap;text-align:right}.data th{background:#edf2f6}.data td:first-child{text-align:left}.figure{width:100%;max-width:1150px;margin:18px 0}details{padding:12px 0;border-bottom:1px solid #d9e1e7}summary{cursor:pointer;color:#245e8b}.scroll{max-height:620px;overflow:auto}a{color:#245e8b}@media print{details{display:block}table{font-size:8px}.scroll{max-height:none}}'
    (RUN/'RESULTS.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABL266 位置 × 替换目标</title><style>'+css+'</style><body>'+body+'</body></html>')

def reproduce_files():
    py=PLAN['python'];entry=RUN/'code/run_abl266.py';new=str(RUN.parent/'paper_internal_location_recipient_ABL266_run_REPRODUCE')
    text=f'''ABL266 executable handoff (K0--K5 complete; stop after K5)

Current persistent RUN:
{RUN}
Python:
{py}

Resume / verify completed states, re-run aggregation, independent audit and report:
{py} -B {entry} --resume

Fresh complete reproduction in a new, non-existing directory:
{py} -B {entry} --fresh-run {new}

Single-stage entry (K0/K1/K2/K3/K4/K5):
{py} -B {entry} --stage K5

The entry never calls the historical reproduce.py. K0/K1/K2 receipts are checked;
K3 skips a state only after its locked identity and all receipt artifact hashes pass.
K5 performs independent masks, full new-state audits and independent statistics.
Interrupted states lack COMPLETE.json and are rebuilt. No technical failure is scored zero.
Full new state files remain under datasets/states/. Historical datasets are read-only
references, not copied into this handoff. Fresh reproduction requires the immutable
external paths in EXTERNAL_DEPENDENCIES.json and PATH_MAPPING.tsv to be present.
Path mapping is documented as an identity mapping of current absolute roots;
this entry does not promise automatic relocation of legacy nested pickle paths.

Dependencies and exact versions: results/ENVIRONMENT.json.
Frozen sole predictor: results/MODEL_LOCK.json.
Scientific code and prespecified definitions: results/CODE_LOCK.json,
results/EVALUATION_LOCK.json and plan/EXECUTION_PLAN.txt.
Bootstrap matrices: inputs/bootstrap_draws.npz (original order and RNG replay verified).
Workers: first two cases at 2; RAM admission then <=8; numeric library threads=1.
Memory: <=80% available, reserve >=32 GiB. Storage: 20% margin plus 20 GB reserve.

Independent validation scope: complete parent/window/physical relation audits,
all low-order induced enumeration and spatial aggregation, global/local input
recalculation, all AP counts and opportunities, fixed first three AP keys per
order/state in independent Python, independent frozen predictor and all statistics.
No new fitting, patients, models, relation edits, strict equal-area redesign,
external cohort confirmation, manuscript changes or automatic further experiments.

Dataset manifest excludes itself, its verification receipt, the handoff ZIP,
runtime logs/locks and dynamic inputs_manifest.json (listed in the manifest).
External dependencies have absolute source and identity-relative paths, bytes,
SHA256 and read_only=true. All listed protected historical inputs were rehashed.
'''
    (RUN/'README_REPRODUCE.txt').write_text(text)
    roots=['/data1/yixuandai','/data/yixuandai'];pd.DataFrame([dict(original_prefix=x,current_prefix=x,mode='immutable_read_only_identity_mapping') for x in roots]).to_csv(RUN/'PATH_MAPPING.tsv',sep='\t',index=False)
    (RUN/'NEXT_EXECUTION.txt').write_text('K0—K5 已全部完成。无需自动追加实验；不自动修改论文。\n复核或断点续跑：\n'+py+' -B '+str(entry)+' --resume\n停止点：K5。\n')

def manifests():
    exclusions=['results/DATASET_MANIFEST.json','results/MANIFEST_VERIFICATION.json','ABL266_HANDOFF.zip','inputs_manifest.json']
    outputs=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file():continue
        rel=str(p.relative_to(RUN))
        if rel in exclusions or rel.startswith('logs/') or p.name.endswith(('.lock','.pending')):continue
        outputs.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    protected=frame(OUT/'PROTECTED_INPUTS_START.tsv');external=[]
    registry=json.loads((RUN/'inputs_manifest.json').read_text())['inputs']
    for x in protected.itertuples():
        if not Path(x.path).is_relative_to(RUN):registry[x.path]=dict(size=x.bytes,sha256=x.sha256)
    for path,x in sorted(registry.items()):
        p=Path(path)
        if p.is_relative_to(RUN):continue
        # Already rehashed protected files; hash any additional runtime read now.
        h=sha(p);assert h==x['sha256']
        prefix='/data1/yixuandai' if str(p).startswith('/data1/yixuandai/') else '/data/yixuandai' if str(p).startswith('/data/yixuandai/') else '/'
        external.append(dict(path=str(p),root_prefix=prefix,relative_path=str(p.relative_to(prefix)),bytes=p.stat().st_size,sha256=h,read_only=True))
    js(RUN/'EXTERNAL_DEPENDENCIES.json',dict(at=now(),files=external,path_mapping='PATH_MAPPING.tsv',all_read_only=True))
    js(OUT/'EXTERNAL_DEPENDENCIES.json',dict(at=now(),manifest='../EXTERNAL_DEPENDENCIES.json',sha256=sha(RUN/'EXTERNAL_DEPENDENCIES.json'),files=len(external)))
    # Add the final external manifests after writing them.
    outputs=[x for x in outputs if x['path'] not in ['EXTERNAL_DEPENDENCIES.json','results/EXTERNAL_DEPENDENCIES.json']]
    for rel in ['EXTERNAL_DEPENDENCIES.json','results/EXTERNAL_DEPENDENCIES.json']:
        p=RUN/rel;outputs.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    js(OUT/'DATASET_MANIFEST.json',dict(at=now(),format='ABL266_relative_artifact_manifest',root_at_execution=str(RUN),outputs=outputs,
      exclusions=exclusions+['logs/**','**/*.lock','**/*.pending'],self_reference_excluded=True,external_manifest='EXTERNAL_DEPENDENCIES.json'))
    for x in outputs:
        p=RUN/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],x['path']
    js(OUT/'MANIFEST_VERIFICATION.json',dict(passed=True,at=now(),output_files=len(outputs),external_files=len(external),
      all_output_hashes_verified=True,all_external_hashes_verified=True,manifest_sha256=sha(OUT/'DATASET_MANIFEST.json')))
    with zipfile.ZipFile(RUN/'ABL266_HANDOFF.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(RUN.rglob('*')):
            if not p.is_file():continue
            rel=str(p.relative_to(RUN))
            if rel.startswith(('code/','protocol/','plan/','results/','figures/','inputs/')) or rel in ['RESULTS.html','README_REPRODUCE.txt','NEXT_EXECUTION.txt','EXTERNAL_DEPENDENCIES.json','PATH_MAPPING.tsv']:
                if not p.name.endswith(('.pending','.lock')):z.write(p,rel)

def main():
    verify_lock();stats=read(OUT/'K5_STATISTICS_ACCEPTANCE.json');assert stats['passed']
    cases=[read(OUT/'K5_CASES'/(p+'.json')) for p in PATIENTS];assert len(cases)==30 and all(x['passed'] for x in cases)
    assert sum(len(x['states']) for x in cases)==266 and sum(x['mask_checks']['logical_aliases'] for x in cases)==1200
    new=frame(OUT/'NEW_STATES.tsv');assert Counter(new.arm)=={'W19':106,'Mnext':160}
    assert read(OUT/'HISTORICAL_REPRODUCTION.json')['passed']
    for x in read(OUT/'MASK_LOCK.json')['new_unique_states']:verify_receipt(RUN/'datasets/states'/x['state_id'])
    protected=protection();calls=budget();claims=read(OUT/'CLAIM_MATRIX.json')
    acceptance=dict(execution_complete=True,independent_validation_passed=True,historical_controls_reproduced=True,
      **{k:claims[k] for k in ['location_advantage_S19_supported','location_advantage_next_supported','location_advantage_across_both_recipients_supported']},
      strict_equal_area_design=False,independent_external_confirmation=False,new_fits=0,scientific_new_unique_states=266,
      W19_new_unique_states=106,Mnext_new_unique_states=160,patients=30,models=1,logical_queries=1200,paths=240,path_endpoint_rows=960,
      patient_arm_endpoint_rows=480,contrast_estimates=24,bootstrap_interval_rows=48,protected_history_unchanged=True,
      protected_files=protected['files'],all_new_state_independent_audits=266,technical_failures_unresolved=0,
      AP_canonical_key_scope='all counts exact; first three instances/order/state independent Python; native kernel frozen',
      report='RESULTS.html',reproduce='README_REPRODUCE.txt',stopped_after='K5',at=now())
    js(OUT/'FINAL_ACCEPTANCE.json',acceptance);report(acceptance);reproduce_files()
    # Check all local report links before claiming delivery complete.
    links=re.findall(r'(?:href|src)="([^"]+)"',(RUN/'RESULTS.html').read_text());pending=['results/DATASET_MANIFEST.json','EXTERNAL_DEPENDENCIES.json']
    for x in links:
        if x not in pending:assert (RUN/x).is_file(),x
    js(OUT/'REPORT_LINK_ACCEPTANCE.json',dict(passed=True,links=len(links),offline=True,expected_final_manifest_links=pending))
    js(OUT/'K5_COMPLETE.json',dict(passed=True,at=now(),stop_after='K5'));manifests()
    for x in links:assert (RUN/x).is_file(),x
    say('ABL266_COMPLETE',run=str(RUN),acceptance=acceptance)

if __name__=='__main__':main()
