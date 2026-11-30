"""Four scientific figure groups and standalone offline Chinese report."""
from core import *
import html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS={'M-ID':'#087f8c','R-edge':'#dd8452','L-edge':'#8172b3','W-ID':'#8b969e'}

def tbl(d,cols=None):
    if cols is not None:d=d[cols]
    return d.to_html(index=False,border=0,na_rep='NA',float_format=lambda x:f'{x:.6g}',escape=True,classes='data')
def figure(fig,name):
    fig.savefig(RUN/'figures'/(name+'.svg'),bbox_inches='tight');fig.savefig(RUN/'figures'/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
def main():
    assert read(OUT/'R5_NUMERICAL_COMPLETE.json')['passed'];check_locks('R5')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    op=table(OUT/'FIG01_OPERATION_SOURCE.tsv');methods=['M-ID','R-edge','L-edge','W-ID']
    fig,ax=plt.subplots(figsize=(12,4));ax.set_xlim(.5,5.5);ax.set_ylim(-.6,3.6)
    for i,method in enumerate(methods):
        d=op[op.method.eq(method)]
        for r in d.itertuples():
            empty=pd.isna(r.mask_id);rect=plt.Rectangle((r.slot-.43,3-i-.3),.86,.6,color=COLORS[method],alpha=.25 if empty else .8)
            ax.add_patch(rect)
            text='empty' if empty else 'global' if method=='W-ID' else 'tissue' if r.slot<=2 else 'P -> 0'
            if not empty and r.slot>=3 and method!='W-ID' and pd.notna(r.a):text+=f'\n{int(r.a)}-{int(r.b)}'
            if r.status=='no_action_within_budget':text+='\nzero action'
            ax.text(r.slot,3-i,text,ha='center',va='center',fontsize=9)
    ax.set_yticks([3,2,1,0],methods);ax.set_xticks(range(1,6),[f'Query {i}' for i in range(1,6)]);ax.set_title(f'Fixed operations: {op.patient_id.iloc[0]} / first registered seed')
    ax.spines[['left','bottom']].set_visible(False);ax.tick_params(length=0)
    figure(fig,'FIG01_OPERATIONS')
    source=table(OUT/'FIG02_ACCURACY_COVERAGE_FPR_SOURCE.tsv')
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharey=True)
    for row,pop in enumerate(['all30_MR','locked_L_support']):
        d=source[source.population.eq(pop)];ms=['M-ID','R-edge','W-ID'] if row==0 else ['M-ID','L-edge']
        for col,metric in enumerate(['S_A','structure_answer_coverage','false_structure_claim_rate']):
            ax=axes[row,col];vals=[d[d.method.eq(m)&d.metric.eq(metric)].value.iloc[0] for m in ms]
            ax.bar(ms,vals,color=[COLORS[m] for m in ms]);ax.set_ylim(0,1.07);ax.set_title(['T correctness','T answer coverage','False structure claims'][col])
            for j,v in enumerate(vals):
                if np.isfinite(v):ax.text(j,v+.025,f'{v:.3f}',ha='center',fontsize=9)
            ax.set_ylabel(f'{pop} / n={int(d.n_patients.max()) if len(d) else 0}')
    fig.suptitle('Seed means within patient; equal patient weight. W-ID is historical whole-tool reference.');fig.tight_layout();figure(fig,'FIG02_ENDPOINTS')
    prefixes=table(OUT/'FIG03_PREFIX_SOURCE.tsv');solvers=table(OUT/'FIG03_RANK_CONDITION_SOURCE.tsv')
    fig,axes=plt.subplots(4,2,figsize=(13,15))
    supported_ids=read(OUT/'ANALYSIS_LOCK.json')['L_supported']
    for col,(pop,pop_methods) in enumerate([('all30_MR',['M-ID','R-edge','W-ID']),('locked_L_support',['M-ID','L-edge'])]):
        label='All 30 original patients' if col==0 else f'Locked L support / n={len(supported_ids)}'
        for method in pop_methods:
            d=prefixes[prefixes.population.eq(pop)&prefixes.method.eq(method)]
            for row,metric in [(0,'S_A'),(1,'structure_answer_coverage')]:
                dd=d[d.metric.eq(metric)];axes[row,col].plot(dd.prefix,dd.value,'o-',label=method,color=COLORS[method])
            ss=solvers[solvers.method.eq(method)&solvers.design_supported]
            if col==1:ss=ss[ss.patient_id.isin(supported_ids)]
            rr=ss.groupby(['patient_id','prefix']).agg(rank=('rank','mean'),cond=('retained_spectrum_condition_number','mean')).reset_index()
            dd=rr.groupby('prefix')['rank'].mean();axes[2,col].plot(dd.index,dd.values,'o-',label=method,color=COLORS[method])
            finite=rr[np.isfinite(rr.cond)&(rr.cond>0)].copy();finite['logcond']=np.log10(finite.cond);dd=finite.groupby('prefix').logcond.mean()
            axes[3,col].plot(dd.index,dd.values,'o-',label=method,color=COLORS[method])
        for row,title in enumerate(['T correctness','T answer coverage','Mean retained rank','Mean log10 retained spectrum condition']):
            ax=axes[row,col];ax.set_title(label+'\n'+title);ax.set_xticks(range(1,6));ax.set_xlabel('Fixed query prefix');ax.legend(fontsize=8)
        axes[0,col].set_ylim(-.03,1.03);axes[1,col].set_ylim(-.03,1.03)
    fig.tight_layout();figure(fig,'FIG03_PREFIX_RANK')
    support=table(OUT/'L_SUPPORT_LOCK.tsv');bal=table(OUT/'MATCHING_BALANCE.tsv');dist=table(OUT/'MATCH_DISTANCE_DISTRIBUTION.tsv')
    fig,axes=plt.subplots(1,3,figsize=(15,7),gridspec_kw={'width_ratios':[1,2,1]})
    n=int(support.L_supported_all_five_seeds.sum());axes[0].bar(['L supported','L excluded'],[n,30-n],color=['#087f8c','#dd8452']);axes[0].set_ylim(0,31);axes[0].set_ylabel('Original patients');axes[0].set_title('Locked matching support')
    if len(bal):
        axes[1].scatter(bal.paired_standardized_mean_difference,range(len(bal)),s=14,color='#8172b3');axes[1].set_yticks(range(len(bal)),bal.covariate,fontsize=5)
        axes[1].axvline(-.2,ls='--',color='#dd8452');axes[1].axvline(.2,ls='--',color='#dd8452');axes[1].axvline(0,color='#ccc');axes[1].set_title('Patient equal paired SMD / dev SD')
    if len(dist):
        axes[2].hist(dist.geometry_max_abs_standardized_difference,bins=np.linspace(0,1,16),color='#8172b3');axes[2].axvline(1,ls='--',color='#dd8452')
    axes[2].set_title('Maximum geometry caliper distance');axes[2].set_xlabel('Absolute standardized difference');fig.tight_layout();figure(fig,'FIG04_MATCHING')
    r0=read(OUT/'R0_COMPLETE.json');r1=read(OUT/'R1_COMPLETE.json');r2=read(OUT/'R2_COMPLETE.json');r3=read(OUT/'R3_COMPLETE.json');r4=read(OUT/'R4_COMPLETE.json');r5=read(OUT/'R5_NUMERICAL_COMPLETE.json')
    estimates=table(OUT/'PRIMARY_ESTIMATES.tsv');gates=table(OUT/'SCIENTIFIC_GAIN_GATES.tsv');final=table(OUT/'FIG02_ACCURACY_COVERAGE_FPR_SOURCE.tsv')
    statements=[]
    for row in gates.itertuples():
        est=estimates[estimates.comparison.eq(row.comparison)&estimates.metric.eq('S_A')].iloc[0]
        direction='持平' if np.isclose(est.estimate,0,rtol=0,atol=1e-15) else '正向' if est.estimate>0 else '反向'
        statements.append(f'{row.comparison}：{direction}点估计 {est.estimate:.6g}；登记增益门槛'+('通过' if row.registered_gain_supported else '未通过')+f'（{row.n_patients} 人，{row.n_sources} 来源）。')
    conclusion=' '.join(statements)
    matching_max=float(r4['matching_max_abs_paired_SMD']) if r4['matching_max_abs_paired_SMD'] is not None else float('nan')
    matching_scale=read(OUT/'MATCH_SCALE_LOCK.json');dev_nonempty=matching_scale['development_with_candidates'];dev_total=matching_scale['development_registered']
    design_note='<a href="results/PRE_RESPONSE_DESIGN_ACCEPTANCE.json">响应前身份、几何和空候选池记录</a>完整保留。' if (OUT/'PRE_RESPONSE_DESIGN_ACCEPTANCE.json').exists() else ''
    engineering_note='首个哨兵的只读工作数组错误在任何新响应之前修复，原设计锁保持；见<a href="results/CODE_AMENDMENTS.json">技术代码修订</a>与<a href="results/ENGINEERING_FIXES.tsv">修复账本</a>。' if (OUT/'CODE_AMENDMENTS.json').exists() else ''
    claims=table(OUT/'CLAIM_MATRIX.tsv');fail=table(OUT/'FAILURES.tsv');resources=table(OUT/'RESOURCE_LEDGER.tsv')
    figs=''.join(f'<figure><img src="figures/{n}.svg" alt="{title}"><figcaption>{title}</figcaption></figure>' for n,title in [
        ('FIG01_OPERATIONS','图组1：同一病例的固定查询槽与操作权限。W 是历史整体工具参照。'),
        ('FIG02_ENDPOINTS','图组2：患者等权的 T 正确率、覆盖与非结构家族误报；全30人与L支持子集分别展示。'),
        ('FIG03_PREFIX_RANK',f'图组3：左列全30人M/R/W；右列锁定{len(r1["L_supported"])}人M/L。固定前缀1–5的辨识、覆盖、秩与保留谱条件数分别展示，完整条件数与无穷值保存在源表。'),
        ('FIG04_MATCHING','图组4：响应前匹配支持、49个协变量的患者等权平衡与几何尾部距离。')])
    links=['PATIENT_LOCK.tsv','CANDIDATE_EDGE_POOL.parquet','MATCH_COVARIATES.parquet','MATCH_SCALE_LOCK.json','MATCHING_BALANCE.tsv','L_SUPPORT_LOCK.tsv',
        'QUERY_LOCK.json','MASK_LOCK.json','CODE_LOCK.json','ANALYSIS_LOCK.json','STATE_INDEX.tsv','LOGICAL_QUERY_ALIASES.tsv','SIX_TYPE_COUNTS.tsv',
        'MULTI_BACKGROUND_EXPOSURE.tsv','MANIPULATION_AUDIT.tsv','RESTORE_LEDGER.tsv','FACTOR_RESPONSES.parquet','IDENTIFICATION_RESULTS.parquet','PATIENT_SEED_SUMMARY.tsv',
        'PRIMARY_ESTIMATES.tsv','SOURCE_SENSITIVITY.tsv','LEAVE_ONE_SOURCE_OUT.tsv','CLAIM_MATRIX.tsv','SOURCE_MANIFEST_START.tsv','SOURCE_MANIFEST_END.tsv',
        'R5_INDEPENDENT_FULL_COUNTS.tsv','R5_INDEPENDENT_SCORE_AUDIT.tsv','R5_INDEPENDENT_INTERVALS.tsv','COMPUTATION_BUDGET.json','VALIDATION_COMPLETE.json','DATASET_MANIFEST.json','MIGRATION_MANIFEST.tsv']
    artifacts='<ul>'+''.join(f'<li><a href="results/{p}">{p}</a></li>' for p in links)+'</ul>'
    document=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V1.23 R0–R5 同操作权限归因报告</title><style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1350px;margin:32px auto;padding:0 24px;color:#19324a}}h1,h2{{line-height:1.4}}h2{{margin-top:38px;border-bottom:2px solid #087f8c;padding-bottom:8px}}.note{{padding:18px;background:#edf7f8;border-left:5px solid #087f8c}}table{{border-collapse:collapse;font-size:13px;display:block;overflow:auto}}td,th{{padding:8px;border:1px solid #dce5eb;white-space:nowrap}}th{{background:#edf7f8}}img{{width:100%;height:auto}}figure{{margin:25px 0}}code{{overflow-wrap:anywhere}}a{{color:#08658d}}@media print{{body{{font-size:11pt}}figure{{break-inside:avoid}}}}</style>
<h1>V1.23：A 的同操作权限查询设计归因</h1><p>{now()} · 技术执行 R0–R5 · 仅 P01 · 历史评价患者上的方法归因</p>
<div class="note"><strong>{html.escape(conclusion)}</strong><p>技术验收通过与科学优势分开记录。原 M/W 的逐患者答案和总分精确重放：29/30 与 21/30。它们保留原整体工具比较的含义；新增 R-edge/L-edge 是本轮归因对照。</p></div>
<h2>登记任务与分母</h2><p>复用原59人筛查与30人适用名单、原M前两次组织查询（q=0.005、0.025，种子20261015）、原M后三个关系槽、原W五查询、开发侧三因素尺度、15个无噪声规则与原SVD恢复器。新增R/L各五种子2026102301–2026102305，后三槽每次从原图独立编辑一条S02–S02物理边的全部P窗口，保留C窗口。R不按motif过滤；L按一般原图协变量匹配同WSI的另一条边，允许其他motif边。没有换人、改剂量、放宽卡尺或选择最佳种子。</p>
<p>M–R 分母为原30人；M–L 分母为响应前锁定的{len(r1['L_supported'])}人，要求所有原活动M槽在全部五种子都有匹配。未支持是设计适用性失败，记NA；T坐标不在查询行空间时计未正确回答并单列覆盖。旧样本不是新的独立患者验证。</p>
<p>匹配尺度检查全部{dev_total}个开发原图；其中{dev_total-dev_nonempty}人没有合法S02–S02/P候选边，没有边协变量观测，使用其余{dev_nonempty}人的非空候选分布按患者等权计算经验尺度；没有填充、补换或生成开发非零状态。{design_note}{engineering_note}</p>
{tbl(gates)}<h2>主要估计</h2><p>患者内先对五种子平均，规则按五家族等权，再患者等权。下表为M减对照的点估计与登记97.5%双侧区间；患者配对与来源簇bootstrap各10,000次，种子2026101923。来源簇数少，逐来源与留一来源结果均保留。至少20人、3来源是最低支持门槛，不是功效保证。误报非劣界为0.05。</p>
{tbl(estimates[estimates.metric.isin(['S_A','structure_answer_coverage','false_structure_claim_rate'])])}
<p>L最大绝对患者等权配对标准化均差为{matching_max:.6g}；登记平衡门槛≤0.2，结果为{'通过' if r4['matching_balance_pass'] else '未通过'}。该诊断不能证明交换性或独立因果。</p>
<h2>四组图与源数据</h2>{figs}<p>图表源表：<a href="results/FIG01_OPERATION_SOURCE.tsv">操作</a>、<a href="results/FIG02_ACCURACY_COVERAGE_FPR_SOURCE.tsv">终点</a>、<a href="results/FIG03_PREFIX_SOURCE.tsv">前缀</a>、<a href="results/FIG03_RANK_CONDITION_SOURCE.tsv">奇异值/秩/条件数</a>、<a href="results/FIG04_SUPPORT_SOURCE.tsv">支持</a>、<a href="results/FIG04_BALANCE_SOURCE.tsv">平衡</a>、<a href="results/FIG04_DISTANCE_SOURCE.tsv">距离</a>。另有每种子、每规则、A/L/T全部因素及所有逻辑别名。</p>
<h2>测量、恢复与预算</h2><p>A为S02面积比例，L为去重S02–S02/P物理对数除固定面积，T=(N_PCP−N_PCC)/(1+六类总数)。新状态按全部受影响窗口重新枚举S19中心楔形，并按原节点/边语义与四邻窗口重新聚合locus，包含新生开放结构。独立计数器采用全窗口无序三元组穷举与并查集，未调用生产增量函数。验证范围是A/L/T与六类计数，没有宣称重建全部生存输入。</p>
<p>去重前候选关系状态{r1['candidate_relation_states_before_dedup']}/900；唯一关系状态{r2['unique_states']}；技术哨兵包含在这些状态内。原图不存在对应开放组的新状态locus记录合计{r2['new_open_loci_counted']}（跨状态总和，不是独立样本；所有开放组的增删、合并与延展均在完整六类计数及locus转移中重数）。新组织掩膜、OS前向、模型训练、辅助响应预测器拟合均为0。R3盲SVD恢复{r3['blind_SVD_recovery_calls']}次，另有2次无物理状态的接口夹具；R0旧结果重放和R5独立复算分别记账。</p>
<p>生产与独立实现均完成30个零编辑全窗口核验，并在每个有合法状态的患者×新臂取至少1个固定状态做全窗口六类计数及恢复核验；无合法状态的臂明确记NA。全部{r2['unique_states']}状态的物理边P数恰减1、A不变、原标签/parent/面积/窗口保持、恢复关系哈希精确一致。独立评分复核{r5['independent_scoring_design_prefixes']}个设计前缀；整数精确，连续容差atol=1e−10、rtol=1e−12。历史保护资产{r5['historical_assets_unchanged']}个前后哈希及修改时间不变。</p>
<p>运行使用1个患者worker、BLAS单线程。首患者实际内存与输出见<a href="results/TECHNICAL_SENTINEL.json">哨兵</a>，所有资源记录见<a href="results/RESOURCE_LEDGER.tsv">资源账本</a>。完整原状态以只读原图元数据+独立单边掩膜重建，避免复制整套历史大文件。</p>
<h2>失败、来源与结论边界</h2>{tbl(fail) if len(fail) else '<p>没有登记范围内的支持失败或T不可辨识记录。</p>'}
<p><a href="results/SOURCE_SENSITIVITY.tsv">逐来源结果</a>与<a href="results/LEAVE_ONE_SOURCE_OUT.tsv">留一来源敏感性</a>完整交付。前缀诊断不是自适应最优查询或运行时间优势；覆盖条件下的准确率不能替换主评分。L是依赖原M目标的一般空间匹配归因设计，不是文献方法。无噪声模拟响应不是risk730、OS真实机制或生物干预的因果证据。本轮不含噪声/非线性、其他motif族、新患者、外部队列、医生核验、B桥接或C线。</p>
{tbl(claims)}<h2>复跑、交付与停止</h2><p><a href="README.txt">运行及迁移说明</a>；<a href="code/reproduce.py">复跑入口</a>；<a href="results/MIGRATION_MANIFEST.tsv">可迁移数据清单</a>。本报告对应图2/3/4与表2/3/4的P01补充，未宣布七图四表整体完成。已严格在R5停止；后续若开展噪声、B桥接或其他任务，需要另轮登记。本轮不为阳性结果追加实验，也不修改历史结论或原待办表。</p>{artifacts}
</html>'''
    (RUN/'RESULTS.html').write_text(document)
    js(OUT/'FIGURE_MANIFEST.json',dict(figures=[dict(svg='figures/'+n+'.svg',png='figures/'+n+'.png') for n in ['FIG01_OPERATIONS','FIG02_ENDPOINTS','FIG03_PREFIX_RANK','FIG04_MATCHING']],
        source_tables=sorted(p.name for p in OUT.glob('FIG*_SOURCE.tsv')),standalone_report='RESULTS.html'))
    log('REPORT_COMPLETE',conclusion=conclusion)

if __name__=='__main__':main()
