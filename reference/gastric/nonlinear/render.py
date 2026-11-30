#!/usr/bin/env python3
"""Render existing results only. No new scientific comparisons or model inference."""
from pathlib import Path
import shutil,json,csv,hashlib,html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from bench import ROOT,rows,table,save,sha,read,check_sources,now

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
 'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
 'svg.fonttype':'none','savefig.facecolor':'white','axes.titlelocation':'left'})
colors={'M-ID':'#007F83','W-ID':'#E58B38','R-edge':'#527EAC','L-edge':'#9583A8'}
names={'M-ID':'M: motif','W-ID':'W: global channel','R-edge':'R: random + edge','L-edge':'L: matched + edge (n=25)'}
def figsave(fig,dest):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(str(dest)+'.'+ext,dpi=220,bbox_inches='tight')
    plt.close(fig)
def tabhtml(data,cols):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(t)+'</th>' for k,t in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k,t in cols)+'</tr>' for r in data)+'</tbody></table>'
def main():
    check_sources();done=read(ROOT/'results/SCIENTIFIC_COMPLETE.json');assert done['technical_acceptance']
    curves=rows(ROOT/'results/NOISE_CURVES.tsv');est=rows(ROOT/'results/PRIMARY_ESTIMATES.tsv')
    fig,axs=plt.subplots(2,2,figsize=(11,7.2),sharex=True)
    for j,form in enumerate(['SAT','INT']):
        for method in colors:
            rr=[r for r in curves if r['map']==form and r['method']==method and float(r['sigma'])>0]
            x=[float(r['sigma']) for r in rr]
            for i,metric in enumerate(['accuracy','uncertain']):
                axs[i,j].plot(x,[float(r[metric]) for r in rr],color=colors[method],
                    marker='o',ms=4,lw=1.8,ls='--' if method=='L-edge' else '-',label=names[method])
        axs[0,j].set_title(('a   Saturation: tanh basis' if j==0 else 'b   Abundance-modulated structure'))
        for i in range(2):
            axs[i,j].set_xscale('log');axs[i,j].set_ylim(-.02,1.03);axs[i,j].grid(alpha=.17)
        axs[1,j].set_xlabel('Gaussian response noise, sigma')
    axs[0,0].set_ylabel('Structure-sign correctness');axs[1,0].set_ylabel('Uncertain-answer fraction')
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,bbox_to_anchor=(.51,.01),frameon=False)
    fig.suptitle('Known nonlinear maps on fixed, reused queries',x=.07,ha='left',fontsize=16,fontweight='bold')
    fig.subplots_adjust(top=.87,bottom=.22,hspace=.18,wspace=.18)
    fig.text(.07,.12,'30 historical patients, 4 sources; L: locked 25. Same 512 shared draws and 5 query slots.\nFunction form and noise covariance are known to all decoders. No new survival-model response.',fontsize=9,color='#526274')
    figsave(fig,ROOT/'figures/FIG01_NONLINEAR_NOISE')
    fig,axs=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[1.3,1]})
    ax=axs[0]
    labels=[]
    for j,comp in enumerate(['M-W','M-R','M-L']):
        r=next(r for r in est if r['comparison']==comp and r['scope']=='combined')
        for off,pre,col,mark in [(-.11,'patient','#007F83','o'),(.11,'source','#283E56','s')]:
            x=float(r['difference'])*100;lo=float(r[pre+'_lo'])*100;hi=float(r[pre+'_hi'])*100
            ax.errorbar(x,j+off,xerr=[[x-lo],[hi-x]],fmt=mark,color=col,capsize=4,lw=1.6,
                       label=('Paired patient 97.5% CI' if pre=='patient' else 'Source-cluster 97.5% CI') if j==0 else None)
        labels.append(comp+('\nDescriptive only; n=25' if comp=='M-L' else '\nn=30'))
    ax.axvline(0,color='#999999',lw=1,ls=':');ax.set_yticks(range(3),labels);ax.invert_yaxis()
    ax.set_xlabel('Integrated correctness difference (percentage points)');ax.set_title('a   Two-map composite (prespecified)')
    ax.legend(frameon=False,loc='lower right',fontsize=8);ax.grid(axis='x',alpha=.16)
    ax=axs[1]
    for j,scope in enumerate(['SAT','INT']):
        for k,comp in enumerate(['M-W','M-R']):
            rr=next(r for r in est if r['comparison']==comp and r['scope']==scope)
            ax.bar(j+(k-.5)*.3,float(rr['difference'])*100,width=.28,color=['#E58B38','#527EAC'][k],
                   label=comp if j==0 else None)
            ax.text(j+(k-.5)*.3,float(rr['difference'])*100+.5,f"{100*float(rr['difference']):.2f}",ha='center',fontsize=9)
    ax.set_xticks([0,1],['Saturation','Interaction']);ax.set_ylim(0,30);ax.set_ylabel('Difference (percentage points)')
    ax.set_title('b   Per-map estimates: descriptive');ax.legend(frameon=False);ax.grid(axis='y',alpha=.16)
    fig.suptitle('A bounded sensitivity check, not independent validation',x=.07,ha='left',fontsize=15,fontweight='bold')
    fig.subplots_adjust(top=.82,bottom=.23,wspace=.4)
    fig.text(.07,.04,'M-W meets the composite gain gate. M-R does not: its source-cluster interval includes zero.\nAll per-map/per-noise false-positive difference upper bounds are within the registered 0.05 margin.\nThis evaluates known nonlinear basis coefficient recovery; it does not discover arbitrary nonlinear rules.',fontsize=9,color='#526274')
    figsave(fig,ROOT/'figures/FIG02_NONLINEAR_CONTRASTS')
    # Paper figure 3: only historical, accepted result tables, copied with hashes.
    draft=ROOT/'paper_draft';(draft/'sources').mkdir(parents=True,exist_ok=True)
    old121=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333')
    old122=Path('/data1/yixuandai/baseline_motif_ab_interpretation_v1_22_20261019_092148')
    old123=Path('/data/yixuandai/baseline_motif_same_permission_v1_23_20261019_170231')
    mapping={'V121_PRIMARY.tsv':old121/'results/PRIMARY_ESTIMATES.tsv',
      'V122_ALL30.tsv':old122/'datasets/figure_sources/FIG02_ALL30.tsv',
      'V122_METHOD_SUMMARY.tsv':old122/'results/A_METHOD_SUMMARY.tsv',
      'V123_PRIMARY.tsv':old123/'results/PRIMARY_ESTIMATES.tsv',
      'TEACHERS.tsv':ROOT/'inputs/inputs/historical/TEACHERS.tsv',
      'V121_EVALUATION_LOCK.json':old121/'results/EVALUATION_LOCK.json'}
    manifest=[]
    for name,p in mapping.items():
        out=draft/'sources'/name;shutil.copy2(p,out);manifest.append(dict(source=str(p),local=str(out.relative_to(draft)),sha256=sha(p)))
    table(draft/'SOURCES.tsv',manifest)
    tt=rows(draft/'sources/TEACHERS.tsv');all30=rows(draft/'sources/V122_ALL30.tsv');meth=rows(draft/'sources/V122_METHOD_SUMMARY.tsv')
    primary=rows(draft/'sources/V123_PRIMARY.tsv')
    matrix=np.array([[float(t[f]) for f in ['bA','bL','bT']] for t in tt])
    fig=plt.figure(figsize=(12,10))
    gs=fig.add_gridspec(2,2,height_ratios=[1.25,1],left=.12,right=.96,top=.81,bottom=.23,wspace=.38,hspace=.7)
    ax=fig.add_subplot(gs[0,0]);ax.imshow(matrix,cmap=ListedColormap(['#315B87','#F1F4F6','#E69A42']),vmin=-1,vmax=1,aspect='auto')
    ax.set_xticks([0,1,2],['Abundance A','Pair density L','Motif contrast T']);ax.xaxis.tick_top()
    ax.set_yticks(range(15),[t['teacher_id'] for t in tt],fontsize=8)
    for i in range(15):
        for j in range(3):ax.text(j,i,('+' if matrix[i,j]>0 else '−' if matrix[i,j]<0 else '0'),ha='center',va='center',fontsize=9)
    ax.set_title('a   Fifteen registered linear rules',pad=30)
    ax=fig.add_subplot(gs[0,1])
    scores=[np.mean([float(r[k]) for r in all30]) for k in ['M_correctness','W_correctness']]
    assert np.allclose(scores,[29/30,.7])
    ax.bar([0,1],np.array(scores)*100,color=[colors['M-ID'],colors['W-ID']],width=.55)
    for i,v in enumerate(scores):ax.text(i,v*100+2,f'{v*100:.1f}%',ha='center',fontweight='bold')
    ax.set_xticks([0,1],['M: motif queries','W: channel queries']);ax.set_ylim(0,113);ax.set_ylabel('Structure-sign correctness (%)')
    ax.set_title('b   Overall tool comparison (n=30)')
    ax.text(.5,-.22,'Conditional accuracy: 100% for both; false claims: 0.\nThe gain is primarily identifiable coverage.',ha='center',va='top',transform=ax.transAxes,fontsize=9,color='#007F83')
    ax=fig.add_subplot(gs[1,0])
    ordered=sorted(all30,key=lambda r:int(r['original_order']))
    cov=np.array([[float(r[k]) for r in ordered] for k in ['M_correctness','W_correctness']])
    ax.imshow(cov,cmap=ListedColormap(['#E5EAEE','#007F83']),vmin=0,vmax=1,aspect='auto',interpolation='nearest',extent=[.5,30.5,1.5,-.5])
    ax.set_yticks([0,1],['M','W']);ax.set_xticks([1,5,10,15,20,25,30]);ax.set_xlabel('Patient index (fixed original order)')
    ax.set_title('c   All patients retained')
    ax.text(.0,-.38,'Both identifiable: 21  |  M only: 8  |  Neither: 1\nGrey: no identifiable T answer; not evidence of no structure effect.',
           transform=ax.transAxes,fontsize=8.5,color='#526274')
    ax=fig.add_subplot(gs[1,1])
    for j,comp in enumerate(['M-R','M-L']):
        for off,boot,col,mark in [(-.10,'paired_patient','#007F83','o'),(.10,'paired_source_cluster','#283E56','s')]:
            rr=next(r for r in primary if r['comparison']==comp and r['metric']=='S_A' and r['bootstrap']==boot)
            x=float(rr['estimate'])*100;lo=float(rr['lower'])*100;hi=float(rr['upper'])*100
            ax.errorbar(x,j+off,xerr=[[x-lo],[hi-x]],color=col,fmt=mark,capsize=3,lw=1.6,
                label='Patient' if boot=='paired_patient' and j==0 else 'Source cluster' if j==0 else None)
    ax.axvline(0,lw=1,ls=':',color='#999999');ax.set_ylim(1.6,-.6)
    ax.set_yticks([0,1],['M-R (n=30)','M-L (n=25)'])
    ax.set_xlabel('Correctness difference (percentage points)');ax.set_title('d   Same operation permissions')
    ax.legend(frameon=False,fontsize=8,loc='lower right');ax.grid(axis='x',alpha=.15)
    fig.suptitle('Identifying structure dependence with limited queries',x=.055,ha='left',fontsize=18,fontweight='bold')
    fig.text(.055,.915,'Figure 3 • publication draft | Historical noiseless benchmark; 30 patients, 4 sources',fontsize=10,color='#526274')
    fig.text(.055,.055,'Known linear rule recovery on recorded physical states; five logical query slots. W is a literature-inspired global-channel adaptation.\nM/W compares complete tools with different operation permissions. Same-permission M/R/L gains are not established (97.5% intervals).\nL retains spatial matching imbalance. This is computational identification, not validation of biological causality.',fontsize=9,color='#526274')
    figsave(fig,draft/'FIGURE3_KNOWN_RULES')
    (draft/'FIGURE3_CAPTION.txt').write_text('''图3｜有限查询下对已知结构作用的辨识（论文草稿）。
a，15条已登记线性规则；每格为系数符号，幅度0.01。A为S02支持面积占比；
L为唯一S02–S02近邻物理对的单位面积数量；
T=(N_PCP−N_PCC)/(1+N_PCP+N_PCC+N_PPP+N_0CP+N_0CC+N_0PP)。
因子按原48名开发患者IQR缩放；每条规则形式及解码任务一致。
b，原30名适用患者中M/W结构辨识正确率96.7%/70.0%；可辨识条件下两者正确率均100%，误报均0，
主要收益来自辨识覆盖率。原M/W差的患者97.5%区间[10.0,46.67]pp，来源簇区间[2.94,70.0]pp。
c，固定原顺序显示全部30人，包括21人两者可辨识、8人仅M可辨识及1人两者均不可辨识。
d，同操作权限比较M-R：+10.67pp；M-L：+6.40pp；患者/来源簇97.5%区间均跨0。
L的锁定25人仍有邻域匹配不平衡，不可宣告纯motif选址增益。
这是旧结果的论文排版，不含新模型预测或统计检验。失败实例机制详见V1.22病例卡。
V1.24噪声放主图4；V1.25两种已知非线性映射放补充图，主图数量不增加。
''')
    # A later clinician module, no cases selected or experts contacted now.
    (ROOT/'clinician_review').mkdir(exist_ok=True)
    clinician='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>可选医生盲法组织学核验</title>
<style>body{max-width:1000px;margin:40px auto;font:17px/1.8 sans-serif;color:#17314b}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:9px}</style>
<h1>医生盲法组织学核验：保留方案，尚未启动</h1>
<p>用途：为图7增加“组织学可读性与表示真实性”证据；核验真实图像、S状态与局部结构的一致性。
不把专家判断作为真实治疗效果、生物因果或预测风险变化正确性的验证。</p>
<h2>在阅片前一次锁定</h2>
<p>先确认能访问可追溯的原始H&E、物理尺度和区域/图叠加。建议总计24名患者、每人1个主视野；
两类预先指定motif各12人（候选为C02/C03家族与S02/S02/S19三角），不是按显著性继续扩充。
这只是可行性样本量，不是统计功效保证。优先来自已冻结的外部队列；不足时如实缩减，并分列历史与外部病例。
不得按图像漂亮或风险下降大挑选病例。</p>
<p>建议每家族按既有响应状态预先分层抽样：较大响应、接近零、反向/异质及无法实施各3人，
在每层中按固定随机种子抽样并保存完整候选分母。层缺额记录NA，不用另一层阳性病例补满。
分层只用于覆盖不同结果类型，不把医生评分加权当作全队列患病率估计。</p>
<h2>盲评分两步</h2>
<ol><li>先提供匿名原始视野、尺度与上下文，医生自由描述可见组织，不提示S代码的拟定语义。</li>
<li>再提供同一真实视野的区域/关系叠加和目标motif位置，评价区域边界、组织一致性、C/P关系表达、
motif典型程度、可解释程度与不确定原因。隐藏risk/η、方法组、优势方向、成功/失败分层。
不生成或展示伪装成真实图像的“编辑后H&E”。</li></ol>
<h2>最小评分与分析</h2>
<p>每项用1–5分及“无法判断”；先写客观组织描述，再记录一致性/典型性。必要时可多选混合组织。
单名医生只做描述性核验，不计算“医生间一致性”。有两名医生时先独立评分，再单独记录共识；
报告原始分歧和一致性，不用共识覆盖原始记录。以患者为分析单位，多视野不可冒充更多患者。</p>
<p>记录无法判断、映射不符、边界/邻近关系不可信的例子，并在图7/补充展示。病例标识映射另存，不给盲评医生。
医生反馈若要求改S语义或结构定义，作为下一版开发，不追溯修改冻结验证结果或只保留认可例。</p>
<p>停止条件：完成锁定病例清单的一轮阅片或资源截止；不因评分不理想反复增加病例。
医生未获得时图7保留外部方法复核，不声称已完成组织学验证。</p>
<p><a href="BLIND_RATING_TEMPLATE.tsv">下载空白评分表</a> · <a href="CASE_SELECTION_LOCK_TEMPLATE.json">病例抽样锁定模板</a></p>
</html>'''
    (ROOT/'clinician_review/PLAN.html').write_text(clinician)
    fields=['anonymous_case_id','reviewer_id','review_date','magnification_or_mpp','original_tissue_description',
      'mixed_tissue_description','region_tissue_consistency_1to5_or_NA','boundary_fidelity_1to5_or_NA',
      'contact_relation_fidelity_1to5_or_NA','proximity_relation_fidelity_1to5_or_NA',
      'motif_representativeness_1to5_or_NA','interpretability_1to5_or_NA','confidence_1to5_or_NA',
      'unable_to_judge_reason','disagreement_notes','blinding_breach','comments']
    (ROOT/'clinician_review/BLIND_RATING_TEMPLATE.tsv').write_text('\t'.join(fields)+'\n')
    save(ROOT/'clinician_review/CASE_SELECTION_LOCK_TEMPLATE.json',dict(status='not_started',patients_target=24,
       family_targets={'C02_C03':12,'S02_S02_S19':12},stratum_targets_per_family={'larger_response':3,'near_zero':3,'reverse_heterogeneous':3,'infeasible':3},
       review_is_descriptive_not_power_claim=True,selection_seed=2026101925,eligible_cases=[],
       response_stratum_definitions_to_lock_before_sampling=None,reviewers=None,blind_case_mapping_kept_separate=True,
       no_case_selected=True,no_doctor_contacted=True))
    reportrows=[]
    for r in est:
        if r['scope']=='combined':
            reportrows.append(dict(comparison=r['comparison'],score=f"{float(r['M_score']):.4f} / {float(r['comparator_score']):.4f}",
                 difference=f"{float(r['difference']):+.4f}",patient=f"[{float(r['patient_lo']):.4f}, {float(r['patient_hi']):.4f}]",
                 source=f"[{float(r['source_lo']):.4f}, {float(r['source_hi']):.4f}]",
                 status='达到本轮门槛' if r['comparison']=='M-W' else '增益未确立' if r['comparison']=='M-R' else '只作描述，L匹配不平衡'))
    css='body{max-width:1150px;margin:40px auto;padding:0 24px;font:17px/1.75 system-ui;color:#17314b}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}img{width:100%}a{color:#007f83}h1{line-height:1.25}.note{background:#eef5f8;padding:18px;border-left:4px solid #007f83}'
    out=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>V1.25有限非线性补充与论文成图</title><style>{css}</style><h1>一轮有限非线性补充，随后回到论文制作</h1>'
    out+='<p class="note">两种已知函数形式的固定查询敏感性检查已完成。M–W达到登记综合门槛；M–R仍未建立优势。本轮到此停止，不启动B、C或更多规则。</p>'
    out+='<h2>补了什么、回答什么</h2><p>复用原30人、335个完整查询设计。新增“效应饱和”与“丰度调节结构效应”两种模拟响应，判断已知结构作用的辨识结果是否只出现在线性设定中。两种函数形式对所有方法已知，未知的是三个系数；这不是任意非线性机制发现，也没有新增真实患者的生存风险响应。</p>'
    out+=tabhtml(reportrows,[('comparison','比较'),('score','M / 对照得分'),('difference','综合差'),('patient','患者97.5%区间'),('source','来源簇97.5%区间'),('status','结论')])
    out+='<p>分数是七个正噪声强度下正确率的归一化log剂量积分，再对两种映射等权平均；差0.214相当于综合正确率尺度的21.4个百分点，不是Δrisk。主检验还要求两种映射全部正噪声层的误报差区间上限≤0.05，均通过。仅4个历史来源，重复噪声不是新增患者；外部验证仍待数据。</p>'
    out+='<h2>两个固定映射</h2><p>SAT：Φ(z)=(tanh A,tanh L,tanh T)。INT：Φ(z)=(A,L,T·(1+0.5 tanh A))。z为绝对因子水平除以原开发IQR；模拟响应为[Φ(z编辑后)−Φ(z原始)]·β。不得把tanh直接作用于差值。函数均保留结构坐标的符号真值，但会改变信号强度；未按方法重新调整信噪比。</p>'
    for name in ['FIG01_NONLINEAR_NOISE','FIG02_NONLINEAR_CONTRASTS']:
        out+=f'<figure><img src="figures/{name}.png"><figcaption><a href="figures/{name}.pdf">PDF</a> · <a href="figures/{name}.svg">SVG</a></figcaption></figure>'
    out+='<h2>已完成的图3论文草稿</h2><p>用旧A结果与同权限对照统一排版，不新增科学结果；主图数量仍为七张。本次两组非线性结果安排补充图，摘要不扩大为一般非线性发现。</p><img src="paper_draft/FIGURE3_KNOWN_RULES.png"><p><a href="paper_draft/FIGURE3_KNOWN_RULES.pdf">图3 PDF</a> · <a href="paper_draft/FIGURE3_KNOWN_RULES.svg">图3 SVG</a> · <a href="paper_draft/FIGURE3_CAPTION.txt">图注与因子定义</a> · <a href="paper_draft/SOURCES.tsv">图3来源</a></p>'
    out+='<h2>医生核验保留</h2><p>已准备<a href="clinician_review/PLAN.html">一轮盲法组织学核验方案</a>与空白评分表。核验原始图像和组织图的对应、结构典型性与可读性；不能用医生认可证明扰动的生物因果效果。目前没有联系医生或挑选病例。</p>'
    out+='<h2>实现、验收与停点</h2><p>670个唯一非线性GLS设计、5360个剂量解码，共41,164,800个标量结构答案；670是模拟系数解码，不是生存模型训练。新增患者、掩膜、图重建、OS模型前向和生存/表示/辅助预测器训练均为0。</p><p>两次工程尝试的失败记录及部分文件保留：原二进制浮点解法的数值差异、随后高精度中间矩阵过严的逐位相等检查。最终全秩设计使用两种独立80位算法；原系数容差、分类阈值和严格答案一致性要求不变。包含失败尝试共881个矩阵准备，211个是技术重复，不能计作新实验或新增样本。</p>'
    out+='<ul>'
    for name,label in [('protocol/PLAN.html','计算前锁定的方案'),('protocol/LOCK.json','原始锁定'),('protocol/ENGINEERING_LOCK.json','工程更正记录'),('results/PRIMARY_ESTIMATES.tsv','全部主/描述估计'),('results/FPR_GATES.tsv','全部误报门槛'),('results/SCIENTIFIC_COMPLETE.json','计算与结论账本'),('results/VALIDATION_COMPLETE.json','最终验收'),('results/DATASET_MANIFEST.tsv','文件清单'),('README.txt','复跑说明')]:
        out+=f'<li><a href="{name}">{label}</a></li>'
    out+='</ul><p>后续只整理图表并准备一次外部验证。B的越界限制、V1.23同权限增益未确立、旧局部响应预测支持不足均保留，不由本轮模拟补充覆盖。</p></html>'
    (ROOT/'RESULTS.html').write_text(out)
    (ROOT/'README.txt').write_text('''V1.25-mini：固定查询的两种已知非线性映射
入口 RESULTS.html。只有模拟响应算术、GLS系数解码及统计，不调用任何病理生存模型。
原预登记 protocol/CONFIG.json、LOCK.json 完整保留；工程更正 ENGINEERING_LOCK.json 和 audit/attempt1、attempt2 保留。

复跑：将 code、protocol、inputs 复制到一个新的空目录（相同层级），使用带numpy/matplotlib/mpmath的Python。
执行 python code/bench_v2.py run。不得把旧 results/START.json 复制到新目录；脚本拒绝覆盖已运行的结果。
所有模拟所需输入包含在 inputs 内。历史原路径存在时额外核对，不存在不影响核心计算。
python code/render.py 重画本轮图表；第一次生成主图3还需文中历史路径，或者沿用已交付 paper_draft/sources。
两个矩阵实现使用不同的高精度解法；rank/identifiability沿用原SVD决策。
code/validate.py 独立重聚合所有结构答案并复核门槛，不增加模型前向。
code/prepare 只用于首次锁定源输入，复跑不得重新执行或重锁科学方案。

主要表 results/PRIMARY_ESTIMATES.tsv 中 combined 为预登记合并主终点；
SAT/INT 单项为描述。M-L只描述，不能宣布匹配条件下优势。
datasets/<patient>/RECOVERY.npz 含答案、H/V、已知映射变化、均值/单位噪声系数及原始基线。
results/SIGNAL_DIAGNOSTICS.tsv保留信号量级。datasets/REPLICATE_METRICS.npz含种子内汇总后的逐噪声重复指标。
零噪声为本轮非线性检查点，不冒充旧线性锚点。
结果不等于真实风险变化、不等于未知函数学习或外部独立验证；不自动继续扩展。
''')
    save(ROOT/'results/FIGURE_MANIFEST.json',dict(at=now(),new_supplement_groups=2,paper_draft_groups=1,
        sources=['results/NOISE_CURVES.tsv','results/PRIMARY_ESTIMATES.tsv','paper_draft/SOURCES.tsv'],
        independent_external_or_histological_results=0))
    print('Figures, report, and unstarted clinician module written.')
if __name__=='__main__':main()

