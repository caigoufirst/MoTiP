"""Registered four figure groups, their source tables, and a self-contained HTML report."""
from common import *
import html

def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':180,'svg.fonttype':'none','pdf.fonttype':42})
    colors={'M-ID':'#087f8c','W-ID':'#cf7138','R-edge':'#536fba','L-edge':'#9a619d'}
    figdir=RUN/'figures';manifest=[]
    def savefig(fig,name,source):
        fig.savefig(figdir/(name+'.png'),bbox_inches='tight');fig.savefig(figdir/(name+'.svg'),bbox_inches='tight');fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
        manifest.append(dict(group=name,source_tables=source,artifacts=[f'figures/{name}.{ext}' for ext in ['png','svg','pdf']]))
    curves=table(OUT/'NOISE_CURVES_ALL_FACTORS.tsv');solvers=table(OUT/'GLS_SOLVERS.tsv');obs=table(OUT/'OBSERVATION_LOCK.tsv')
    ledger=table(OUT/'SIMULATION_LEDGER.tsv');alias=table(OUT/'SHARED_STATE_ALIAS_LOCK.tsv')
    save('FIG01_QUERY_SOURCE.tsv',obs);save('FIG01_STATE_SOURCE.tsv',alias)
    fig,ax=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1.4,1]})
    ax[0].set_axis_off()
    boxes=[(.05,.69,.24,.19,'Fixed original\n30 patients; L:25'),(.42,.69,.23,.19,'Physical states\nlabels + all P windows'),(.1,.19,.26,.22,'Shared baseline z0\nper patient/rule/repeat'),(.56,.19,.33,.22,'y = X beta + sigma(zs-z0)\nC = I + 11T\ncommon GLS + fixed CI rules')]
    for x,y,w,h,label in boxes:
        ax[0].add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.015',edgecolor='#087f8c',facecolor='#edf7f8',transform=ax[0].transAxes))
        ax[0].text(x+w/2,y+h/2,label,ha='center',va='center',transform=ax[0].transAxes)
    for start,end in [((.29,.78),(.41,.78)),((.54,.68),(.70,.43)),((.37,.30),(.54,.30))]:ax[0].annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'#19324a'})
    ax[0].text(.05,.04,'Same state across methods / seeds / prefixes = the same draw.\n512 fixed repeats; seven positive noise levels; no new patient.',transform=ax[0].transAxes,fontsize=10)
    ax[0].set_title('A  Locked experiment and correlated difference noise',loc='left')
    ops=pd.DataFrame([dict(method=m,patients=30 if m!='L-edge' else 25,full_designs=30 if m in ['M-ID','W-ID'] else (150 if m=='R-edge' else 125)) for m in METHODS])
    save('FIG01_BUDGET_SOURCE.tsv',ops)
    ax[1].barh(ops.method,ops.full_designs,color=[colors[m] for m in ops.method]);ax[1].set_xlabel('Original fixed full designs (five prefixes each)')
    for i,r in enumerate(ops.itertuples()):ax[1].text(r.full_designs+2,i,f'{r.full_designs} / n={r.patients}',va='center')
    ax[1].set_xlim(0,200);ax[1].set_title('B  Query seeds do not increase patient n',loc='left')
    fig.suptitle('V1.24 | Fixed-query Gaussian response-noise benchmark');fig.tight_layout()
    savefig(fig,'FIG01_DESIGN',['results/FIG01_QUERY_SOURCE.tsv','results/FIG01_STATE_SOURCE.tsv','results/FIG01_BUDGET_SOURCE.tsv'])
    source=curves[(curves.prefix==5)&(curves.factor=='T')];save('FIG02_NOISE_CURVE_SOURCE.tsv',source)
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True)
    metrics=[('accuracy','T correct / all locked patients'),('determined_coverage','Determined T answer coverage'),('false_structure_claim_rate','Nonstructural-family false positive'),
             ('conditional_accuracy','Correct / determined answers'),('true_zero_identification','Near-zero answer / true-zero rules'),('uncertain_fraction','Estimable but uncertain')]
    for ax,(metric,label) in zip(axes.flat,metrics):
        for method in METHODS:
            d=source[(source.method==method)&(source.sigma>0)].sort_values('sigma')
            ax.plot(d.sigma,d[metric],marker='o',ms=3,lw=1.7,label=method,color=colors[method],ls='--' if method=='L-edge' else '-')
        ax.set_xscale('log');ax.set_ylim(-.025,1.025);ax.set_title(label,loc='left');ax.grid(alpha=.18)
        if metric=='false_structure_claim_rate':ax.set_ylim(-.002,.06)
    axes[0,0].legend(ncol=2,fontsize=9);axes[1,0].set_xlabel('sigma (absolute simulated response units)');axes[1,1].set_xlabel('sigma');axes[1,2].set_xlabel('sigma')
    fig.suptitle('Full five-query designs | patients equal; rules equal within five equal families\nZero-noise anchors are retained in source tables; L is descriptive on its locked 25 patients',fontsize=12);fig.tight_layout()
    savefig(fig,'FIG02_NOISE_CURVES',['results/FIG02_NOISE_CURVE_SOURCE.tsv','results/NOISE_CURVES_ALL_FACTORS.tsv'])
    source=curves[curves.factor=='T'];save('FIG03_PREFIX_SOURCE.tsv',source);save('FIG03_CONDITION_SOURCE.tsv',solvers)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,method in zip(axes.flat[:4],METHODS):
        d=source[(source.method==method)&(source.sigma>0)];mat=d.pivot(index='prefix',columns='sigma',values='accuracy').loc[range(1,6),SIGMAS[1:]]
        im=ax.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap='viridis',origin='lower');ax.set_title(method,loc='left')
        ax.set_yticks(range(5),range(1,6));ax.set_ylabel('Logical query prefix');ax.set_xticks(range(7),[f'{x:.0e}' for x in SIGMAS[1:]],rotation=35,ha='right')
    ax=axes.flat[4]
    cond=[]
    for method in METHODS:
        d=solvers[(solvers.method==method)&(solvers.prefix==5)];valid=d.condition_number[np.isfinite(d.condition_number)]
        cond.append(np.log10(valid.to_numpy()))
    ax.boxplot(cond,tick_labels=METHODS,showfliers=True);ax.set_ylabel('log10 condition number (rank 3 only)');ax.set_title('Retained design conditioning',loc='left')
    ax=axes.flat[5];d=source[(source.prefix==5)&(source.sigma==.001)].set_index('method').loc[METHODS]
    bottom=np.zeros(4)
    for key,label,color in [('determined_coverage','determined','#087f8c'),('uncertain_fraction','uncertain','#dba755'),('nonidentifiable_fraction','not identifiable','#a5afba')]:
        ax.bar(METHODS,d[key],bottom=bottom,label=label,color=color);bottom+=d[key].to_numpy()
    ax.set_ylim(0,1.02);ax.set_title('Answer states\npre-fixed sigma = 1e-3',loc='left',fontsize=10);ax.legend(fontsize=8)
    fig.suptitle('Prefixes, conditioning and failure types | all five logical slots retained');fig.subplots_adjust(top=.91,wspace=.35,hspace=.43,right=.86)
    colorbar_axis=fig.add_axes([.925,.20,.012,.60]);fig.colorbar(im,cax=colorbar_axis,label='T accuracy')
    savefig(fig,'FIG03_PREFIX_CONDITION_FAILURE',['results/FIG03_PREFIX_SOURCE.tsv','results/FIG03_CONDITION_SOURCE.tsv'])
    primary=table(OUT/'PRIMARY_ESTIMATES.tsv');p=primary[primary.metric=='T_accuracy'];src=table(OUT/'SOURCE_DIFFERENCES.tsv');src=src[(src.metric=='T_accuracy')&src.integrated_difference.notna()]
    support=table(OUT/'L_ORIGINAL_SUPPORT_AUDIT.tsv');imb=table(OUT/'L_IMBALANCE_REPLAY.tsv')
    save('FIG04_PRIMARY_SOURCE.tsv',p);save('FIG04_SOURCE_HETEROGENEITY.tsv',src);save('FIG04_L_SUPPORT_SOURCE.tsv',support)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    ax=axes[0,0]
    for i,comp in enumerate(['M-W','M-R','M-L']):
        for off,kind,color in [(-.10,'paired_patient','#087f8c'),(.10,'paired_source_cluster','#cf7138')]:
            r=p[(p.comparison==comp)&(p.bootstrap==kind)].iloc[0];ax.errorbar(r.estimate,i+off,xerr=[[r.estimate-r.lower],[r.upper-r.estimate]],fmt='o',color=color,label=kind if i==0 else None,capsize=3)
    ax.axvline(0,color='grey',lw=1);ax.set_yticks(range(3),['M-W (co-primary)','M-R (co-primary)','M-L (descriptive)']);ax.set_xlabel('Integrated T accuracy difference (M - control)');ax.legend(fontsize=8);ax.set_title('97.5% paired bootstrap intervals',loc='left')
    ax=axes[0,1];sources=sorted(src.source_id.unique());x=np.arange(len(sources))
    for off,comp in zip([-.23,0,.23],['M-W','M-R','M-L']):
        d=src[src.comparison==comp].set_index('source_id').loc[sources];ax.bar(x+off,d.integrated_difference,width=.22,label=comp)
    ax.set_xticks(x,sources);ax.axhline(0,color='grey',lw=1);ax.legend();ax.set_title('Four historical source clusters',loc='left');ax.set_ylabel('Integrated difference')
    ax=axes[1,0];ss=support.groupby('caliper').agg(feasible=('all_active_slots_feasible','sum'),total=('patient_id','size')).reset_index();save('FIG04_L_COVERAGE_SOURCE.tsv',ss)
    ax.bar(ss.caliper.astype(str),ss.feasible,color='#9a619d');ax.set_ylim(0,30);ax.set_xlabel('Joint extra S19 / S11 caliper (development SD)');ax.set_ylabel('Patients with all active slots feasible / 30')
    for i,r in enumerate(ss.itertuples()):ax.text(i,r.feasible+.4,str(r.feasible),ha='center')
    ax.set_title('Original-graph support only; no control executed',loc='left')
    ax=axes[1,1];names=CFG['L_metadata_audit']['additional_covariates'];d=imb.set_index('covariate').loc[names];ax.barh([n.replace('neighbor_','') for n in names],d.paired_SMD,color='#9a619d')
    ax.axvline(.2,color='grey',ls='--');ax.axvline(-.2,color='grey',ls='--');ax.set_xlabel('Original V1.23 paired SMD (unchanged)');ax.set_title('L imbalance remains',loc='left')
    fig.suptitle('Integrated primary endpoints, source variation and descriptive L support');fig.tight_layout()
    savefig(fig,'FIG04_PRIMARY_SOURCE_L_SUPPORT',['results/FIG04_PRIMARY_SOURCE.tsv','results/FIG04_SOURCE_HETEROGENEITY.tsv','results/FIG04_L_SUPPORT_SOURCE.tsv','results/FIG04_L_COVERAGE_SOURCE.tsv','results/L_IMBALANCE_REPLAY.tsv'])
    js(OUT/'FIGURE_MANIFEST.json',manifest)

def tablehtml(d):return d.to_html(index=False,border=0,float_format=lambda x:f'{x:.6g}',na_rep='NA',escape=True)
def main():
    check_locks();assert read(OUT/'S5_NUMERICAL_COMPLETE.json')['passed'];figures()
    primary=table(OUT/'PRIMARY_ESTIMATES.tsv');primary=primary[primary.metric=='T_accuracy']
    gates=table(OUT/'SCIENTIFIC_GAIN_GATES.tsv');curves=table(OUT/'NOISE_CURVES_ALL_FACTORS.tsv');support=table(OUT/'L_ORIGINAL_SUPPORT_AUDIT.tsv')
    mc=table(OUT/'MONTE_CARLO_DIAGNOSTICS.tsv');mc=mc[(mc.prefix==5)&(mc.metric=='T_accuracy')&(mc.endpoint=='normalized_log_sigma_integral')]
    sl=read(OUT/'S1_COMPLETE.json');sim=read(OUT/'S3_COMPLETE.json');audit=read(OUT/'S5_NUMERICAL_COMPLETE.json')
    claims=[dict(claim='V1.23 两项登记增益未确立',status='保留',evidence='inputs/historical/VALIDATION_COMPLETE.json',scope='不追溯改写'),
            dict(claim='P02 固定设计线性高斯响应噪声范围',status='技术完成',evidence='results/VALIDATION_COMPLETE.json',scope='仅原30人、已知sigma和固定X'),
            dict(claim='L 独立motif选边优势',status='不可认证；描述性',evidence='results/L_IMBALANCE_REPLAY.tsv',scope='原锁定25人，不平衡保留'),
            dict(claim='真实组织干预、未知噪声或外部泛化',status='未验证',evidence='protocol/CONFIG.json',scope='不外推')]
    for r in gates.itertuples():claims.append(dict(claim=f'V1.24 {r.comparison} 综合登记增益',status='达到预设门槛' if r.registered_gain_supported else '未确立',evidence='results/SCIENTIFIC_GAIN_GATES.tsv',scope='两种97.5%区间与全部正sigma误报门槛'))
    save('CLAIM_MATRIX.tsv',claims)
    selected=curves[(curves.prefix==5)&(curves.factor=='T')][['method','sigma','n_patients','accuracy','algebraic_identifiability','determined_coverage','conditional_accuracy','true_zero_identification','false_structure_claim_rate','sign_confusion','uncertain_fraction','nonidentifiable_fraction']]
    allfactor=curves[(curves.prefix==5)&(curves.sigma.isin([0,1e-6,.001]))][['method','sigma','factor','accuracy','coefficient_RMSE','coefficient_CI_coverage','RMSE_estimable_patients','RMSE_estimable_query_seeds','RMSE_coefficient_vectors']]
    source=table(OUT/'SOURCE_DIFFERENCES.tsv');source=source[(source.metric=='T_accuracy')&source.integrated_difference.notna()]
    loco=table(OUT/'LEAVE_ONE_SOURCE_OUT.tsv');loco=loco[loco.metric=='T_accuracy']
    supports=support.groupby('caliper').agg(n_patients=('patient_id','size'),feasible_patients=('all_active_slots_feasible','sum')).reset_index()
    source_support=table(OUT/'L_ORIGINAL_SUPPORT_SOURCE_SUMMARY.tsv')
    final='；'.join(f'{r.comparison}：'+('达到本轮预设增益门槛' if r.registered_gain_supported else '登记增益未确立') for r in gates.itertuples())
    htmltext=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V1.24 固定查询高斯响应噪声结果</title><style>body{{font:16px/1.75 system-ui,sans-serif;color:#19324a;max-width:1280px;margin:32px auto;padding:0 24px}}h1{{font-size:30px}}h2{{margin-top:34px;border-bottom:2px solid #087f8c}}table{{border-collapse:collapse;font-size:12px;display:block;overflow:auto;max-width:100%}}td,th{{border:1px solid #dce5eb;padding:7px;white-space:nowrap}}th{{background:#edf7f8}}.note{{padding:18px;background:#edf7f8;border-left:5px solid #087f8c}}img{{width:100%;height:auto}}code{{overflow-wrap:anywhere}}a{{color:#08658d}}details{{margin:20px 0}}</style></head><body>
<p>{now()} · V1.24 · S0–S5 · 严格停止于 S5</p><h1>固定查询设计的线性高斯响应噪声稳健性</h1>
<div class="note"><strong>{final}。</strong>技术验收与科学增益分开判定。V1.23 的 M–R、M–L“登记增益未确立”结论保持原样；本轮不追溯修改。L 保持原锁定25人且只作描述，不进行优势认证。</div>
<h2>共同主终点</h2><p>原30位患者、4个历史来源；M–W 与 M–R 两项共同主比较。每患者先对512个噪声重复、各家族规则及查询种子平均，五家族等权；七个正 sigma 在 log10 坐标上梯形积分并归一化，患者等权。sigma=0只作锚点。两种配对 bootstrap 各10,000次，seed=2026101925，双侧97.5%区间。模拟重复与规则均不是新增患者。L 的 M–L 仅在原25人上描述。</p>
{tablehtml(primary[['comparison','role','bootstrap','estimate','lower','upper','n_patients','n_sources']])}
<p>综合差单位为正确率比例；乘100为百分点。正值表示M较高。不得用某个有利强度替代此综合终点。</p>{tablehtml(gates)}
<p>登记增益还要求每个正sigma下，非结构家族误报差的患者及来源簇区间上界均≤0.05；支持至少20人、3来源仅是最低支持要求，不代表功效充足。<a href="results/SIGMA_AND_PREFIX_ESTIMATES.tsv">全部强度、前缀及误报区间</a>。</p>
<h2>固定设计、状态共享与误差模型</h2><p>复用原M/W/R/L五个逻辑槽、空槽、缺失背景、五个R/L种子2026102301–2026102305、A/L/T开发尺度及15条规则。335个完整设计、1675个前缀，不重新选病例、边、剂量或规则。噪声sigma固定为0、1e−6、3e−6、1e−5、3e−5、1e−4、3e−4、1e−3；master_seed=2026101924。beta=0.01×原规则系数。</p>
<p>y=X beta+sigma(z_state−z_baseline)。每患者/teacher/重复仅一个baseline误差，同一物理状态跨方法、种子、前缀共享误差；不同sigma复用标准正态数。关系状态按原图、WSI和全部P窗口编辑识别，组织状态逐项核对保存标签、patch ID和面积。没有仅依mask_id或因素向量归并。精确baseline及重复状态不增加观测；物理非baseline且ΔX为零的唯一状态保留。此类状态数为 <strong>{read(OUT/'OBSERVATION_LOCK.json')['nonbaseline_zero_factor_states']}</strong>。</p>
<p>正噪声各方法使用同一已知协方差GLS：C=I+11ᵀ，Cholesky白化后SVD，秩阈值1e−8×最大奇异值、坐标投影残差≤1e−8；Cov(beta_hat)=sigma²HCHᵀ，不乘残差估计方差。解码器只接收数值X/y、已知sigma/协方差及固定阈值。95%系数区间完全高于+0.001判正、完全低于−0.001判负、完整位于[−0.001,+0.001]判近零，其余可估计项判不确定；不在行空间者判不可辨识。区间包含零不等于近零。<a href="results/S2_FIXTURE_ACCEPTANCE.json">数值夹具与覆盖验收</a>。</p>
<a href="figures/FIG01_DESIGN.pdf"><img src="figures/FIG01_DESIGN.png" alt="固定查询、物理状态和共享baseline误差示意"></a>
<h2>噪声曲线与全部因素</h2><p>正确率将不确定与不可辨识都计为未正确回答，同时分别列示。确定覆盖只计正/负/近零；回答后正确率按确定回答条件化。误报指abundance、low_order和null三个非结构家族中确定宣称T正或负，三家族等权。方向混淆在真非零规则内按家族权重归一化。A/L/T完整源表均保留。</p>
<a href="figures/FIG02_NOISE_CURVES.pdf"><img src="figures/FIG02_NOISE_CURVES.png" alt="全设计噪声曲线"></a><details><summary>全强度T读数</summary>{tablehtml(selected)}</details>
<p>系数RMSE和95%区间覆盖只在可估计坐标中定义，不能替代完整患者正确率。下表列出零、最低及最高强度用于展示；<a href="results/NOISE_CURVES_ALL_FACTORS.tsv">全部因素、强度与前缀数据</a>含其余强度以及可估计患者/种子/系数向量分母。真系数0或±0.01。区间覆盖是单次系数回答覆盖，与主比较97.5%区间不同。</p>{tablehtml(allfactor)}
<p>各方法使用相同绝对响应噪声，未按方法响应方差归一化。<a href="results/SIGNAL_NOISE_DIAGNOSTIC.tsv">实际信噪比诊断</a>给出|X beta|/(√2 sigma)，包括零响应。</p>
<h2>查询前缀、数值条件和失败类型</h2><p>每个设计保留原五逻辑槽，重复物理状态、精确baseline或空槽均不新增信息。下面的失败类型截面预先固定为最大强度1e−3；所有强度仍在源表中。秩亏时整体条件数为无穷，保留谱条件数另列；不可估计项不解释系数。</p>
<a href="figures/FIG03_PREFIX_CONDITION_FAILURE.pdf"><img src="figures/FIG03_PREFIX_CONDITION_FAILURE.png" alt="查询前缀条件数与失败"></a>
<h2>Monte Carlo、来源及查询种子</h2><p>MC标准误在每个共同噪声重复内先作患者配对差和患者等权平均，再取512个配对差的标准差/√512；不是患者抽样标准误，不用于扩张n。下表为综合主读数。未依据精度或显著性增加重复。</p>{tablehtml(mc[['comparison','n_patients','estimate','MC_SE','repeats']])}
<p>仅4个小来源，来源簇区间离散且不能代表外部泛化；逐来源、留一来源及五查询种子均为描述性诊断。</p>{tablehtml(source[['comparison','source_id','n_patients','integrated_difference']])}{tablehtml(loco[['comparison','omitted_source','n_patients','integrated_difference']])}
<p><a href="results/MONTE_CARLO_DIAGNOSTICS.tsv">全部Monte Carlo误差</a> · <a href="results/QUERY_SEED_DISTRIBUTION.tsv">查询种子分布</a> · <a href="results/SOURCE_DIFFERENCES.tsv">逐来源各强度</a></p>
<h2>L 原图可匹配性与保留的不平衡</h2><p>沿用原25人、不重新匹配。原配对最大绝对SMD={sl['max_L_imbalance']:.10f}，原0.2门槛未通过。仅以原图候选协变量及开发SD，在原几何/度数/间隙≤1SD等合法条件下，分别给三项S19/S11变量同时施加0.2、0.5、1.0SD门槛，排除本槽目标边，保留空槽，允许其他motif边。候选仅供计数，二分图最大匹配只判断互不重复替代边是否存在，没有选择或执行任何新控制状态。存在候选不能证明整体平衡。</p>
{tablehtml(supports)}{tablehtml(source_support)}
<a href="figures/FIG04_PRIMARY_SOURCE_L_SUPPORT.pdf"><img src="figures/FIG04_PRIMARY_SOURCE_L_SUPPORT.png" alt="综合区间来源与L支持诊断"></a>
<h2>技术验收、账本与复现</h2><p>S0精确重放1800个历史前缀支持状态、1740个有效历史NPZ的X/y/beta/answers/奇异值及原区间。S1物理别名和增补零行重放通过，所有设计、统计与科学代码先于本轮噪声响应锁定。S2全秩、秩亏、零行、重复/相同X不同状态、共享baseline协方差、已知sigma覆盖及近零/不确定区分通过。S5使用对称白化与独立lstsq重算全部1675个GLS映射和全部回答，独立重算评分、积分、患者/来源bootstrap及MC误差，并用Hall条件独立复核L最大匹配。独立答案严格一致；数值默认atol=1e−10、rtol=1e−12，病态例外仅按锁定舍入误差界单列，未静默放宽。例外数={audit['explicit_conditioned_tolerance_exceptions']}。</p>
<p>独立验收曾在秩亏设计的单位噪声协方差交叉项触发约1e−8的数值差异；原失败、代码和高精度旁证均保留。实际系数协方差为sigma²V，最大登记sigma下该差异约1e−14；最终使用同一atol/rtol核验实际系数单位的协方差及噪声系数，同时严格检查单位方差对角项，并保留全部原单位交叉项差异。未改变阈值、解码、统计、查询或模拟响应。<a href="results/S5_AUDIT_FINDING.json">定位记录</a> · <a href="results/CODE_AMENDMENTS.json">明确登记的独立验收工程修正</a> · <a href="results/HIGH_PRECISION_COVARIANCE_AUDIT.json">高精度核验</a>。</p>
<p>新增物理掩膜、图重建、组织编辑、OS前向、生存/表示训练及辅助响应预测器训练全部为0。新增正噪声唯一状态差分响应值={sim['new_positive_noise_delta_response_values']:,}；GLS映射SVD求解={sim['GLS_mapping_SVD_solves']:,}；正噪声系数向量恢复={sim['positive_noise_coefficient_vectors']:,}，因素回答={sim['positive_noise_factor_answers']:,}。通过的全量独立GLS映射={audit['independent_GLS_mappings']:,}、独立lstsq求解={audit['independent_lstsq_solves']:,}；失败尝试与定位核验额外计数见账本。重放、夹具和独立检查均不是训练预测器或新增患者。</p>
<p><a href="results/VALIDATION_COMPLETE.json">最终验收</a> · <a href="results/RESOURCE_LEDGER.json">完整计算计数</a> · <a href="results/SIMULATION_LEDGER.tsv">逐患者模拟账本</a> · <a href="results/MIGRATION_INPUTS.tsv">输入迁移与来源哈希</a> · <a href="results/MIGRATION_MANIFEST.tsv">完整迁移清单</a> · <a href="results/DATASET_MANIFEST.json">成果哈希</a> · <a href="README.txt">复跑说明</a> · <a href="code/reproduce.py">复跑代码</a>。</p>
<p>任一回答可从患者STATE_NOISE.npz、RECOVERY.npz、物理状态与观测锁、固定sigma/阈值和代码恢复；每患者RULE_SUMMARY.parquet保留种子/规则汇总，未输出数千万行宽TSV。</p>
<h2>边界与停止</h2><p>本轮只完成P02中固定查询、已知线性规则、固定X、已知高斯响应噪声的范围。预设强度是压力测试，未经过真实测量误差标定。噪声是标量模拟响应误差，不声称Cox输出随机，也不等同真实组织干预误差。未验证未知噪声估计、重尾噪声、组织识别错误、非线性或外部患者。持平、反向、不可估计与地板/天花板均如实保留。未启动P03、B扩展、C线、外部验证或其他待办实验，严格停在S5。</p>
{tablehtml(pd.DataFrame(claims))}<p><a href="protocol/PLAN.html">本轮原方案</a> · <a href="protocol/CONFIG.json">原配置</a></p></body></html>'''
    (RUN/'RESULTS.html').write_text(htmltext)
    log('REPORT_FIGURES_COMPLETE',groups=4)
if __name__=='__main__':main()
