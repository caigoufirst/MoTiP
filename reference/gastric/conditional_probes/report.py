"""Offline, evidence-linked C0-C5 report and conventional scientific figures."""
from common import *
import html,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
FIG=RUN/'figures'
COLORS={'OLD9':'#9299a6','MATCH9':'#2279aa','EXT16':'#bd4052'}
PRIMARY=['CP02_AB','CP02_BC','CP02_CD','CP03_AB','CP03_BC','CP03_CD','CP03_AD']
SUPPLEMENT=['EX02_AD','DEL03_AB','DEL03_BC','DEL03_CD']
FOCUS=['COUNT_C02','COUNT_C03','PAIR02_03','PAIR03_02','JOINT_C02_C03']
def read(name):return pd.read_parquet(OUT/name) if name.endswith('.parquet') else pd.read_csv(OUT/name,sep='\t')
def select(df,bg='CT',rep='EXT16',ev='source',q=.5,subset='all'):
    return df[(df.bg==bg)&(df.representation==rep)&(df.evaluation==ev)&(df.q==q)&(df.subset==subset)].copy()
def fmt(v):
    if pd.isna(v):return '—'
    if isinstance(v,(float,np.floating)):return f'{v:.5g}'
    return str(v)
def table(df,cols=None,limit=None):
    if cols is not None:df=df[cols]
    if limit is not None:df=df.head(limit)
    return '<div class="scroll">'+df.to_html(index=False,escape=True,na_rep='—',float_format=lambda x:f'{x:.5g}',classes='data',border=0)+'</div>'
def image(name,caption):return f'<figure><a href="../figures/{name}.svg"><img src="../figures/{name}.png" loading="lazy" alt="{html.escape(caption)}"></a><figcaption>{caption} 点击可打开 SVG；同目录另有 PDF。</figcaption></figure>'
def finish(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=155,bbox_inches='tight');fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def graphs(ops):
    fig,axes=plt.subplots(3,5,figsize=(15,9));pos={'a':(-1,1),'b':(1,1),'c':(1,-1),'d':(-1,-1)}
    rows=[dict(operation_id='Original C02',source='C02',edge='',after='',target='C02'),dict(operation_id='Original C03',source='C03',edge='',after='',target='C03')]+ops.to_dict('records')
    assert len(rows)==15
    for ax,row in zip(axes.flat,rows):
        relations={'ab':'C','bc':'C','cd':'C','ac':'P','bd':'P','ad':'none' if row['source']=='C02' else 'P'}
        if row['edge']:relations[row['edge']]=row['after']
        for pair,typ in relations.items():
            xy=np.array([pos[pair[0]],pos[pair[1]]]);changed=pair==row['edge'];color='#bd4052' if changed else ('#383f78' if typ=='C' else '#258c99')
            if typ=='none' and not changed:color='#aeb6c0'
            ax.plot(xy[:,0],xy[:,1],color=color,lw=3 if changed else 1.8,linestyle='-' if typ=='C' else ('--' if typ=='P' else ':'),alpha=.9 if typ!='none' else .35,zorder=1)
            if changed:ax.text(xy[:,0].mean(),xy[:,1].mean(),typ,fontsize=8,color='#aa233e',bbox=dict(facecolor='white',edgecolor='none',pad=1),zorder=5)
        for label,(x,y) in pos.items():
            state='S01' if label in ['a','c'] else 'S15';ax.scatter([x],[y],s=620,c='#e2edf1' if state=='S01' else '#f4e2d8',edgecolors='#536071',zorder=3);ax.text(x,y,f'{label}\n{state}',ha='center',va='center',fontsize=8,zorder=4)
        ax.set(xlim=(-1.7,1.7),ylim=(-1.6,1.6),aspect='equal');ax.axis('off');ax.set_title(f"{row['operation_id']} → {row['target']}",fontsize=10)
    fig.suptitle('Canonical role diagrams: C solid; P dashed; absent faint dotted; edited relation red',fontsize=13);fig.tight_layout();finish(fig,'canonical_operations')
def forest(s):
    g=select(s).set_index('operation').loc[PRIMARY+SUPPLEMENT];fig,axes=plt.subplots(1,2,figsize=(13,6.5),sharey=True);yy=np.arange(len(g))
    for ax,val,lo,hi,title in [(axes[0],'mean_delta_eta','source_eta_mean_CI_low','source_eta_mean_CI_high','Mean Δη'),(axes[1],'mean_delta_risk730_pp','source_mean_CI_low','source_mean_CI_high','Mean Δrisk730 (percentage points)')]:
        ax.axvline(0,color='#999',lw=.8)
        for j,(_,r) in enumerate(g.iterrows()):
            ax.plot([r[lo],r[hi]],[j,j],color='#bd4052',lw=2);ax.plot(r[val],j,'o',color='#bd4052');ax.text(.99,j,f'n={int(r.patients)}',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=8)
        ax.axhline(6.5,color='#aaa',ls=':');ax.set_xlabel(title);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(yy,g.index);axes[0].invert_yaxis();fig.suptitle('CT / EXT16 / source holdout / nominal q=0.5\n95% source-cluster intervals, 2,000 paired draws; supplementary below dotted line');fig.tight_layout();finish(fig,'primary_supplement_forest')
def distribution(p):
    g=p[(p.bg=='CT')&(p.representation=='EXT16')&(p.evaluation=='source')&p.budget_scope.eq('own_donor')&p.target_present&p.nominal_q_aliases.map(lambda z:.5 in json.loads(z))]
    fig,axes=plt.subplots(1,2,figsize=(13,6.5),sharey=True)
    for ax,col,title in [(axes[0],'delta_eta','Δη'),(axes[1],'delta_risk730_pp','Δrisk730 (pp)')]:
        values=[g[g.operation==op][col].to_numpy() for op in PRIMARY+SUPPLEMENT]
        ax.boxplot(values,orientation='horizontal',tick_labels=PRIMARY+SUPPLEMENT,showfliers=True,flierprops=dict(marker='.',markersize=3,alpha=.6));ax.axvline(0,color='#999',lw=.8);ax.axhline(7.5,color='#aaa',ls=':');ax.set_xlabel(title);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.suptitle('Complete patient distributions; CT / EXT16 / source / nominal q=0.5\nBox: median and IQR; whiskers 1.5 IQR; all extreme values retained');fig.tight_layout();finish(fig,'response_distributions')
def doses(p):
    fig,axes=plt.subplots(2,4,figsize=(16,7),sharex=True)
    for i,bg in enumerate(['CT','T']):
        for j,op in enumerate(FOCUS[:4]):
            ax=axes[i,j]
            for rep in REPS:
                g=p[(p.bg==bg)&(p.representation==rep)&(p.evaluation=='source')&(p.operation==op)&p.target_present&(p.budget_scope=='own_donor')];med=[];lo=[];hi=[]
                for q in Q:
                    z=g[g.nominal_q_aliases.map(lambda x:q in json.loads(x))].delta_risk730_pp
                    med.append(z.median());lo.append(z.quantile(.25));hi.append(z.quantile(.75))
                ax.plot(Q,med,'o-',color=COLORS[rep],label=rep,ms=3);ax.fill_between(Q,lo,hi,color=COLORS[rep],alpha=.08)
            ax.axhline(0,color='#999',lw=.7);ax.set_title(f'{bg}: {op}');ax.grid(alpha=.15);ax.set_xlabel('Nominal q (actual integer k retained)')
            if j==0:ax.set_ylabel('Median Δrisk730 (pp)');ax.legend(fontsize=8)
    fig.suptitle('Population dose display, source holdout; shaded IQR\nOLD9 historical replay with explicit new dose states; MATCH9 and EXT16 newly fitted');fig.tight_layout();finish(fig,'dose_comparison')
def paired_plot(ps):
    g=select(ps);families=['C02_CP_positions','C03_CP_positions','C03_deletion_positions','cross_background_CP'];g=g[g.family.isin(families)].sort_values(['family','lhs_operation','rhs_operation']);fig,axes=plt.subplots(1,2,figsize=(14,7),sharey=True)
    for ax,col,lo,hi,title in [(axes[0],'mean_delta_eta','source_eta_mean_CI_low','source_eta_mean_CI_high','Mean Δη(lhs) − Δη(rhs)'),(axes[1],'mean_delta_risk730_pp','source_mean_CI_low','source_mean_CI_high','Mean risk(lhs) − risk(rhs), pp')]:
        for j,r in enumerate(g.itertuples()):ax.plot([getattr(r,lo),getattr(r,hi)],[j,j],color='#2279aa');ax.plot(getattr(r,col),j,'o',color='#2279aa')
        ax.axvline(0,color='#999',lw=.8);ax.set_xlabel(title);ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(len(g)),[f'{r.lhs_operation} − {r.rhs_operation} (n={int(r.patients)})' for r in g.itertuples()]);axes[0].invert_yaxis();fig.suptitle('Same patient, same frozen model, same k: CT / EXT16 / source / q=0.5\nCross-background comparisons use 76 dual holders and B=min(N02,N03)');fig.tight_layout();finish(fig,'paired_positions_background')
def examples(p,d):
    rows=[]
    for typ,pairop in [('C02','PAIR02_03'),('C03','PAIR03_02')]:
        j=TYPES.index(typ);holders=np.flatnonzero(d['counts'][:,j]>0);holders=sorted(holders,key=lambda i:(d['counts'][i,j],d['patients'].patient_id.iloc[i]));inds=[0,(len(holders)-1)//2,len(holders)-1];fig,axes=plt.subplots(2,3,figsize=(14,7))
        for col,(rank,pos) in enumerate(zip(['lowest','median','highest'],inds)):
            pi=holders[pos];g=p[(p.bg=='CT')&(p.representation=='EXT16')&(p.evaluation=='source')&(p.row_index==pi)&(p.operation==pairop)&(p.budget_scope=='own_donor')].sort_values('k');assert len(g)
            rows.append(dict(type=typ,rank=rank,rank_index=pos,row_index=int(pi),patient_id=g.patient_id.iloc[0],source_id=g.source_id.iloc[0],N_donor=int(g.N_donor.iloc[0]),N_recipient=int(g.N_recipient.iloc[0]),selection_rule='original donor count ascending, patient ID tie, indices 0/floor((n-1)/2)/(n-1), no response selection'))
            ax=axes[0,col];ax.plot(g.k,g.delta_eta,'o-',label='total',color='#202d45',ms=3);ax.plot(g.k,g.delta_eta_A,'--',label='A',color='#2279aa');ax.plot(g.k,g.delta_eta_P_num,':',label='P_num',color='#bd4052');ax.axhline(0,color='#aaa',lw=.7);ax.set_ylabel('Δη');ax.legend(fontsize=8)
            ax.set_title(f'{typ} {rank} count: N={int(g.N_donor.iloc[0])}, receiver={int(g.N_recipient.iloc[0])}\n{g.patient_id.iloc[0]} / source {g.source_id.iloc[0]}',fontsize=9)
            ax=axes[1,col];ax.plot(g.k,g.delta_risk730_pp,'o-',color='#258c99',ms=3);ax.axhline(0,color='#aaa',lw=.7);ax.set_ylabel('Δrisk730 (pp)');ax.set_xlabel('Actual integer k')
        fig.suptitle(f'{pairop}: cases chosen by original donor-count rank, not response\nCT / EXT16 / source; only sampled integer states shown');fig.tight_layout();finish(fig,f'examples_{typ}')
    save('representative_case_selection.tsv',rows)
def sources(p):
    g=p[(p.bg=='CT')&(p.representation=='EXT16')&(p.evaluation=='source')&p.operation.isin(PRIMARY+SUPPLEMENT)&p.target_present&p.nominal_q_aliases.map(lambda x:.5 in json.loads(x))];mat=g.pivot_table(index='operation',columns='source_id',values='delta_risk730_pp',aggfunc='mean').reindex(PRIMARY+SUPPLEMENT);lim=max(abs(mat.to_numpy()[np.isfinite(mat.to_numpy())]));fig,ax=plt.subplots(figsize=(14,6));m=ax.imshow(mat.to_numpy(),cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto');ax.set_xticks(range(len(mat.columns)),mat.columns);ax.set_yticks(range(len(mat)),mat.index);fig.colorbar(m,ax=ax,label='Mean Δrisk730 (pp)');ax.set_title('CT / EXT16 / source / q=0.5: per-source mean; blank = no donor holders');fig.tight_layout();finish(fig,'source_distribution')
    per=g.groupby(['operation','source_id']).agg(patients=('row_index','nunique'),mean_delta_eta=('delta_eta','mean'),median_delta_eta=('delta_eta','median'),mean_delta_risk730_pp=('delta_risk730_pp','mean'),median_delta_risk730_pp=('delta_risk730_pp','median')).reset_index();save('per_source_primary_supplement.tsv',per)
def calibration_figure(original):
    fig,axes=plt.subplots(1,2,figsize=(12,5));bins=np.linspace(0,1,11);records=[]
    for ax,bg in zip(axes,['CT','T']):
        ax.plot([0,1],[0,1],ls='--',color='#999')
        for rep in REPS:
            g=original[(original.bg==bg)&(original.representation==rep)&(original.evaluation=='source')];x=[];y=[]
            for j in range(10):
                z=g[(g.risk730>=bins[j])&((g.risk730<bins[j+1]) if j<9 else (g.risk730<=1))];w=z.calibration_weight.to_numpy();den=w.sum()
                if not len(z) or den<=0:continue
                observed=(z.event&(z.time<=730)).to_numpy(float);xp=float((w*z.risk730.to_numpy()).sum()/den);yp=float((w*observed).sum()/den);x.append(xp);y.append(yp);records.append(dict(bg=bg,representation=rep,bin_left=bins[j],bin_right=bins[j+1],patients=len(z),IPCW_weight_sum=den,predicted_weighted_mean=xp,observed_IPCW_event_fraction=yp,diagnostic_only=True))
            ax.plot(x,y,'o-',color=COLORS[rep],label=rep,ms=4)
        ax.set(title=f'{bg}: source holdout calibration',xlabel='IPCW weighted mean predicted risk730',ylabel='IPCW event fraction at730',xlim=(0,1),ylim=(0,1));ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Untouched input; fixed 0.1 probability bins; no prediction recalibration');fig.tight_layout();finish(fig,'A_calibration');save('A_calibration_bins.tsv',records)
def main():
    assert json.loads((OUT/'VALIDATION_COMPLETE.json').read_text())['status']=='passed';assert (OUT/'C5_STATISTICS_COMPLETE.json').exists()
    d=data();s=read('summary.tsv');ps=read('paired_contrasts.tsv');p=read('patient_responses.parquet');ops=pd.read_csv(RUN/'protocol/C02_C03_OPERATIONS.tsv',sep='\t');a=read('A_summary.tsv');ap=read('A_paired_comparisons.tsv');shape=read('dose_shape_counts.tsv');v=json.loads((OUT/'VALIDATION_COMPLETE.json').read_text())
    # The report is downstream of all frozen experiments and never trains or selects a model.
    h.RidgeCox.fit=lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError('report cannot train'))
    graphs(ops);forest(s);distribution(p);doses(p);paired_plot(ps);examples(p,d);sources(p);calibration_figure(read('original_predictions.parquet'))
    half=select(s).set_index('operation');mainhalf=half.loc[PRIMARY].reset_index();supphalf=half.loc[SUPPLEMENT].reset_index();numeric=['operation','patients','median_delta_eta','median_delta_risk730_pp','mean_delta_risk730_pp','positive','negative','near_zero','source_mean_CI_low','source_mean_CI_high','actual_fraction_median']
    maincols=['operation','patients','mean_delta_eta','median_delta_eta','source_eta_mean_CI_low','source_eta_mean_CI_high','mean_delta_risk730_pp','median_delta_risk730_pp','source_mean_CI_low','source_mean_CI_high','positive','negative','near_zero']
    range_table=select(s,subset='within_training_range');range_table=range_table[range_table.operation.isin(PRIMARY+SUPPLEMENT)][['operation','patients','cohort_holders','median_delta_eta','median_delta_risk730_pp','mean_delta_risk730_pp']]
    own=p[(p.bg=='CT')&(p.representation=='EXT16')&(p.evaluation=='source')&p.operation.isin(PRIMARY+SUPPLEMENT)&p.target_present&p.nominal_q_aliases.map(lambda x:.5 in json.loads(x))&(p.budget_scope=='own_donor')]
    support=own.groupby('operation').agg(patients=('row_index','nunique'),joint_holders_min=('joint_training_holders','min'),joint_holders_max=('joint_training_holders','max'),joint_sources_min=('joint_training_sources','min'),joint_sources_max=('joint_training_sources','max'),newly_outside_patients=('newly_outside_training_range','sum')).reindex(PRIMARY+SUPPLEMENT).reset_index()
    projections=read('final_type_projection.tsv');omitted=projections[~projections.retained.astype(bool)];selection=read('training_selection.tsv');lam=selection[selection.inner.astype(str).eq('selection')&selection.selected.eq(True)].groupby(['bg','representation','lambda_value']).size().rename('outer_fits').reset_index()
    oldshape=read('C0_old_dose_shape_counts.tsv') if (OUT/'C0_old_dose_shape_counts.tsv').exists() else pd.DataFrame()
    pairs=select(ps);zero=select(ps,subset='all_recipients_originally_zero');source=read('source_sensitivity.tsv');focus_src=source[(source.bg=='CT')&(source.representation=='EXT16')&(source.evaluation=='source')&(source.q==.5)&source.operation.isin(PRIMARY+SUPPLEMENT)]
    loso=focus_src.groupby('operation').agg(exclusions=('excluded_source','size'),mean_risk_min=('mean_delta_risk730_pp','min'),mean_risk_max=('mean_delta_risk730_pp','max'),median_risk_min=('median_delta_risk730_pp','min'),median_risk_max=('median_delta_risk730_pp','max')).reindex(PRIMARY+SUPPLEMENT).reset_index()
    txt=[]
    def add(x):txt.append(x)
    add('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>C02/C03 V1.6 C0–C5 实验结果</title>')
    add('''<style>body{font:16px/1.7 system-ui,"Noto Sans CJK SC",sans-serif;color:#213049;background:#f4f6fa;margin:0}main{max-width:1260px;margin:auto;padding:38px 32px;background:white}h1{font-size:30px;line-height:1.3}h2{margin-top:40px;border-top:1px solid #dde3ea;padding-top:22px}h3{margin-top:25px}a{color:#08799c}code{overflow-wrap:anywhere;background:#f3f6f9;padding:2px 4px}table{border-collapse:collapse;font-size:12px;white-space:nowrap}th,td{padding:7px 10px;border-bottom:1px solid #dce2e9;text-align:right}th{background:#edf3f8;position:sticky;top:0}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto;max-height:530px;border:1px solid #e0e5eb;margin:12px 0}figure{margin:22px 0}img{max-width:100%;height:auto}figcaption{color:#56677b;font-size:14px}.box{padding:18px 22px;background:#edf6f7;border-left:4px solid #197b8e;margin:20px 0}.warning{background:#fff6e8;border-color:#bb8a20}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}.card{border:1px solid #ddd;padding:15px;border-radius:7px}nav{display:flex;flex-wrap:wrap;gap:16px;margin:20px 0}details{margin:18px 0}summary{cursor:pointer;font-weight:600}input{padding:9px;width:80%;max-width:520px}footer{margin-top:45px;font-size:13px;color:#68778c}</style><main>''')
    add(f'<h1>C02/C03 数量与边关系扰动：V1.6 C0–C5</h1><p>执行日期 2026-10-16 · 独立运行 <code>{RUN.name}</code> · 报告生成 {now()}。345 位患者、134 个事件、21 个来源；CT 为主背景，T 为敏感性。以下主结论均为来源分组留出，Δrisk730 单位为百分点。</p>')
    add('<nav>'+''.join(f'<a href="#{anchor}">{label}</a>' for anchor,label in [('findings','主要发现'),('design','实验定义'),('A','训练与A诊断'),('B','数量和关系结果'),('pairs','同k配对'),('limits','适用范围'),('validation','验证与复跑'),('files','产物索引')])+'</nav>')
    add(f'<div class="grid"><div class="card"><b>120</b> 新最终 AP 拟合<br>CT/T × MATCH9/EXT16 × 30 外层槽位</div><div class="card"><b>7 主项 + 4 补充项</b><br>外加已有双向替换与数量/gcd剂量</div><div class="card"><b>{v["labelled_responses"]:,}</b> 逐折操作响应<br>{v["all_model_fit_intervention_states_checked"]:,} 模型×独特输入状态</div><div class="card"><b>{v["paired_rows"]:,}</b> 逐折配对比较<br>跨背景交集 76 人</div></div>')
    add('<h2 id="findings">主要发现及条件</h2><div class="box"><p><b>冻结模型区分边位置和数量背景，但当前实验解释的是模型的条件响应。</b>全部七项主对照及四项补充操作完成；没有新增择优结构名单。</p><ul>')
    for op,text in [('COUNT_C02','C02 单独数量减半'),('COUNT_C03','C03 单独数量减半'),('CP02_BC','C02 的 bc 接触→近邻'),('CP03_CD','C03 的 cd 接触→近邻')]:
        r=half.loc[op];add(f'<li>{text}：中位 Δη {r.median_delta_eta:+.5f}，中位 Δrisk730 {r.median_delta_risk730_pp:+.4f} pp；风险上升/下降/近零 {int(r.positive)}/{int(r.negative)}/{int(r.near_zero)}，n={int(r.patients)}。剂量为名义 q=0.5，实际整数 k 已单列。</li>')
    add('<li>C02 的 bc→P 在同患者、同 k 下比 ab→P 和 cd→P 更降低风险；C03 的 cd→P 比 ab→P 和 bc→P 更降低风险。跨 C02/C03 同位置比较只使用 76 位共同持有患者和共同预算，方向随位置改变。</li><li>C03 的 ab/bc/cd 接触删除与接触→近邻有不同条件响应，不能把“关系存在”与“是否接触”合并成同一个效应。具体比较及受体零计数敏感性见 C5。</li><li>扩展表示改变了 C03 单独减量的方向：名义半量时 16/97 人下降，81/97 人上升。旧九类型的 97/97 上升已独立复核，旧结果和新结果保持模型身份区分。</li></ul></div>')
    add('<p>异质性不能用单一中位数掩盖：CP02_AB 的中位风险变化约 +0.097 pp、均值约 +2.193 pp，58 人上升、33 人下降；CP03_BC 的中位数约 −0.305 pp，但均值约 +0.239 pp。T 敏感性中 CP02_BC 和 CP03_CD 仍全部风险下降，CP03_BC 则有 72/97 人上升、中位 +0.086 pp，显示响应随模型背景改变。完整分布和逐来源结果保留了这些差异。</p>')
    add('<h2 id="design">结构、输入与操作定义</h2><p>规范角色 a=S01、b=S15、c=S01、d=S15。C02/C03 共有 C(ab)、C(bc)、C(cd)、P(ac)、P(bd)；ad 在 C02 无边、在 C03 为 P。C 为接触，P 为既有阈值内且非接触的近邻。示意图只定义精确类型，不代表真实组织实例定位。</p>')
    add(image('canonical_operations','图 1：两种原始规范结构和 13 项明确操作，按操作表顺序展示；同构归并只共享目标类型，保留各自操作语义。'))
    add(table(ops,['operation_id','family','source','edge','before','after','target','target_exact_key']))
    add('<p>所有操作从患者原始输入独立重置。k=N−floor((1−q)N)，q={0,0.1,0.25,0.5,0.75,1}；N≤20 时补齐 k=0…N。同一整数输入只预测一次，保留全部名义剂量别名。受体原计数保留，供受体合计、S 多重集合、D、O4、非目标原始输入固定。无供体记录为 no_donor，不作为零效应证据。gcd 同比减量只使用精确整数比例，g=1 只有原始与归零。</p>')
    add('<p>16 类型包含原九 AP 及 EDGE_10/08/09/14/16/15/11。A=log1p(N/D)，P_num=sqrt(N/O)，二者同步改变；P_num 与图中的 P 边含义不同。各 AP 使用原有阶次机会数，新增七类用四阶机会数。精确计数来自完整 combination_bank，未重用旧发现筛选排除 EDGE_11/16。</p>')
    add(table(read('type_catalog.tsv'),['type','exact_key','order','patients','sources','canonical_exact','full_bank_filter_applied']))
    add('<h2 id="A">C0/C1：合规训练、原始预测评价及冻结</h2><p>外层沿用原 25 个患者重复 CV 槽位和 5 个来源分组槽位。MATCH9 与 EXT16 共享同一新内层三折；患者侧事件分层，来源侧按来源分组。标准化、零方差/重复列处理和 AP 选参均只见对应训练范围，不增加 AP PCA。所有实际骨干、临床、生成器和变换训练行均递归审计；内训练 offset 由内训练范围再交叉拟合，内验证患者及外层留出患者均排除。</p>')
    add('<p>现有 offset 缓存不匹配新内层种子/范围，因此仅重建必要骨干训练范围。采用训练前固定的既有配置：T rank4、λ=0.003 area；CT 使用原 CT_WEAK_LOCAL_ON 第一候选，生成器 λ=0.003、融合 λ=10、local 绝对惩罚 1.6。内部临床交叉拟合保留原患者分层规则，但始终位于允许训练范围内；AP 的来源内验证严格来源隔离。外层最终骨干保持对应原冻结模型。此选择规则在任何新内验证分数计算前锁定，详见 <a href="../protocol/INNER_BACKBONE_RULE.json">锁定规则</a>。</p>')
    add('<p>AP ridge 候选 10/1/0.1/0.01，每一候选完整评价同三折。按平均 Uno C730 选择最佳，以候选与最佳的三折配对差计算 one-SE，再在合格候选中选最大 ridge。最终保存 1,440 个成功的新内层 AP 候选拟合、120 个新最终拟合；这些是独立视图计数，不包含失败和修复时重复尝试的调用数。180 个最终模型视图含 60 个 OLD9 重放视图。OLD9 是历史冻结九类型，MATCH9 是本次流程九类型对照，EXT16 是本次十六类型；来源 CT 的 OLD9/MATCH9 此次数值一致不能推广为流程等效。</p>')
    add(table(lam));add(table(a,['bg','representation','evaluation','C730','Brier730','calibration_intercept','calibration_slope','repeats']))
    add('<p>A 表开发指标为每次重复的完整 OOF 指标再取五次平均；来源指标为五来源外层折的全部 OOF 风险合并。删失权重逐患者来自其训练折。校准截距/斜率为 IPCW logit 诊断，预测没有重新校准。理想值截距 0、斜率 1；T 来源斜率约 0.53，临床预后解释需谨慎。CT/T 同时区别于临床与局部通路，不能把 CT−T 差异仅归于临床。</p>')
    add(image('A_calibration','图 2：固定风险概率箱的原始留出校准诊断；稀疏箱保留，未用留出结局修正预测。'))
    add('<h3>原始输入的配对性能差</h3>');add(table(ap[(ap.evaluation=='source')&(ap.comparison=='EXT16-MATCH9')],['bg','comparison','metric','resampling','mean_bootstrap_delta','CI_low','CI_high','valid_replicates']))
    add('<p>CT 来源 EXT16−MATCH9 的观测 C730 差约 +0.00384，来源簇区间跨 0；Brier 差约 −0.00498，来源簇区间约 [−0.00783,−0.00153]。这是条件于冻结拟合的配对预测诊断，不包含重训不确定性；未预设等效/非劣界值，不能宣称模型等效或全面更优。性能未用于重新选择 B 的模型或筛选操作。</p>')
    add('<h2 id="B">C2–C4：数量、已有替换及边关系响应</h2>');add('<h3>主分析半量：七项主对照全部报告</h3>');add(table(mainhalf,maincols));add('<h3>四项补充操作</h3>');add(table(supphalf,maincols))
    add('<p>positive/negative/near_zero 为 Δrisk730 方向人数，阈值 ±1e−10 pp；η 的方向人数、四分位数、平均绝对响应及患者重采样区间在完整 summary.tsv 中另列。表内区间是均值的 95% 来源簇区间，不能当作中位数区间或真实因果置信区间。</p>')
    add('<h3>T 与患者重复 CV 敏感性：名义半量</h3>');sensitivity=s[(s.representation=='EXT16')&(s.q==.5)&(s.subset=='all')&s.operation.isin(PRIMARY+SUPPLEMENT)&~((s.bg=='CT')&(s.evaluation=='source'))];add(table(sensitivity,['bg','evaluation']+maincols))
    add('<details><summary>CT／来源留出：全部主/补充操作的全量极端剂量 q=1</summary>');full=select(s,q=1);add(table(full[full.operation.isin(PRIMARY+SUPPLEMENT)],maincols));add('<p>全量为极端输入剂量，范围标记及敏感性子集在完整汇总单列，不将它当作最优编辑方案。</p></details>')
    add(image('primary_supplement_forest','图 3：七项主对照与四项补充的 Δη 和风险均值、来源簇区间。'));add(image('response_distributions','图 4：完整患者效应分布；极端响应保留，展示均值与中位数差异。'))
    add('<h3>数量和已有关系对的衔接</h3>');add(table(s[(s.evaluation=='source')&(s.subset=='all')&s.operation.isin(FOCUS)],['bg','representation','operation','q','patients','median_delta_eta','median_delta_risk730_pp','mean_delta_risk730_pp','positive','negative','near_zero','actual_fraction_median']))
    add(image('dose_comparison','图 5：四项 C02/C03 数量/替换操作在 OLD9、MATCH9、EXT16 中的名义剂量响应。阴影为患者四分位范围；不是相同实际 k 的跨操作比较。'))
    add('<h3>已采样非单调曲线与分量解释</h3><p>C0 独立复核旧来源 CT：C02 单独减量 91/91、C03 97/97 已采样单调增加；C02→C03 有 10/91 非单调，C03→C02 有 51/97 非单调。此处为旧结果再分析。新增 EXT16 来源曲线：C02→C03 非单调 7/91，C03→C02 42/97；C03 单独减量另有 5/97 非单调。每条曲线保存实际 k 和已采样转折，未采样整数区间不推断。</p>')
    add(table(shape[(shape.bg=='CT')&(shape.evaluation=='source')&shape.operation.isin(FOCUS[:4])]))
    add('<p><code>f_m(n)=b_mA·log1p(n/D)+b_mP·sqrt(n/O)</code>；逐状态独立验证 <code>Δη=f_d(Nd−k)−f_d(Nd)+f_r(Nr+k)−f_r(Nr)</code>。受体已有计数、供体计数起点以及两个计数变换的曲率足以产生转折，不能称为生物协同或新增模型交互项。n=0 使用离散计数差，不用奇异连续导数。概率变化非线性，四个分量只相加还原 Δη，不相加还原 Δrisk。</p>')
    add(image('examples_C02','图 6：按原 C02 计数低/中/高秩预定选择的病例，展示 C02→C03 的 A/P_num 分解和实际 k 风险曲线。'));add(image('examples_C03','图 7：按原 C03 计数低/中/高秩选择的对应病例；选例未依据响应大小。'))
    add('<h2 id="pairs">C5：同患者、同拟合、同基线、同实际 k</h2><p>三态比较中 ORIGINAL 表示同患者原始输入；各编辑独立起始，未串联。表内差为 lhs−rhs 的 Δη 及同基线风险差。跨结构背景只使用 N02>0 且 N03>0 的 76 人，共同预算 B=min(N02,N03)，每次两臂实际 k 严格相同。不能用两组群体中位数之差替代这些配对差。</p>')
    paircols=['family','lhs_operation','rhs_operation','patients','mean_delta_eta','median_delta_eta','mean_delta_risk730_pp','median_delta_risk730_pp','source_mean_CI_low','source_mean_CI_high','positive','negative']
    add(table(pairs,paircols));add(image('paired_positions_background','图 8：同 k 位置和结构背景比较；所有预定位置完整列出。'))
    add('<h3>受体背景及供体数量分层</h3><p>主分析保留受体原有计数。以下敏感性只包括相关受体原计数全部为零的人；样本覆盖如实报告，不重新挑子集。供体预算 1–5、6–20、>20，以及任一受体原已存在的完整分层见 paired_contrasts.tsv。跨结构比较的分层预算是共同 B。EX02_AD 的全体中位风险响应 +0.0496 pp，在受体原为零的 19 人子集中为 −0.0243 pp，提示计数背景限制普遍化；两组不是随机对照。双向已有替换的共同受体零子集为空，因为交集患者必然持有两类，不强行生成结论。</p>');add(table(zero,paircols));
    add('<h3>完整配对明细筛选</h3><p>输入文字过滤表中行；搜索可输入 CT、T、三态 family、操作名、within_training_range 等。下表保留两个剂量与全部分层的汇总，底层逐折及患者级数据另存 Parquet。</p><input id="pairfilter" placeholder="例如 cross_background_CP 或 C03_AB_three_states" aria-label="筛选配对汇总">')
    add('<div id="pairtable">'+table(ps,['bg','representation','evaluation','family','lhs_operation','rhs_operation','q','subset','patients','mean_delta_eta','median_delta_eta','mean_delta_risk730_pp','median_delta_risk730_pp','source_mean_CI_low','source_mean_CI_high'])+'</div>')
    add('<h2 id="limits">表示可识别性、范围和来源稳定性</h2><p>全量患者始终保留；范围内敏感性要求所有改变坐标在原始及修改后均位于对应外层训练单变量范围内。开发结果要求五次留出拟合均满足。单变量范围内仍不保证供受体联合支持或真实图可实现性。联合支持表是训练中同时持有供/受体的患者及来源数，不能替代真实图实现验证。</p>');add(table(range_table));add(table(support));
    add(f'<p>180 个最终视图的坐标投影审计共 {len(projections)} 行；其中未独立保留 {len(omitted)} 行。被零方差/重复列投影的坐标会注明原因，数值零不作生物学无作用解释。全部投影见 <a href="final_type_projection.tsv">final_type_projection.tsv</a>，每内外训练范围支持见 <a href="training_type_support.tsv">training_type_support.tsv</a>，原始相关矩阵见 training_correlations.npz。</p>')
    if len(omitted):add(table(omitted,limit=40))
    add(image('source_distribution','图 9：完整来源分布；颜色为各来源患者均值，没有供体持有者的格为空。'));add('<p>逐来源人数/均值/中位数见 per_source_primary_supplement.tsv；下面列出每次排除一个来源后的均值和中位数范围，完整 source_sensitivity.tsv 包含 VQ 及所有其他有供体来源的排除诊断。</p>');add(table(loso))
    add('<div class="box warning"><p>适用限制：① 这是冻结 Cox 模型在精确类型计数输入上的诊断，未改原母图、几何、parent 或组织标签；不能推断真实组织编辑后的全量伴随变化。② 边位置差仍受目标类型系数、受体计数起点、面积/机会数及骨干背景影响，不是普适边权重或独立交互项。③ 风险与 η 均为条件预测响应，来源簇区间条件于已有拟合，不包含训练不确定性。④ T 来源预测和校准较弱，支持有限时保持诊断性质。⑤ 极端全量及训练范围外状态分别标记；真实实现性未验证。⑥ 当前未测试剩余 EDGE_01/02/03/04/05/06/12，不能宣称已证明所有边必要。</p></div>')
    add('<h2 id="validation">完整验证、数值修复和复跑</h2>');add(table(pd.DataFrame([{'check':k,'result':fmt(value)} for k,value in v.items() if not isinstance(value,(dict,list))])))
    add(f'<p>所有操作、模型、折和独特整数输入状态均通过非负整数、正计数机会数、转移守恒、非目标坐标一致、计数恢复、完整预测重放和 A/P 分量还原检查。零剂量最大误差 {v["max_zero_error"]:.2g}；Δη 账本最大误差 {v["max_eta_accounting_error"]:.3g}；完整生存预测最大误差 {v["max_probability_error"]:.3g}。原输入哈希 {v["input_hashes_unchanged"]} 项、冻结模型/预处理 {v["model_and_preprocessing_hashes_unchanged"]} 项保持不变；补充骨干实际读取依赖与历史资产哈希另作追溯和终末复核。</p>')
    add('<p>三项执行问题均保留失败日志并已修复：Brier 库对 730 天之外随访请求训练侧不支持的删失尾部，改用等价的 endpoint 行政截断调用，并逐折验证与原 IPCW 实现一致；一个极小生存概率的重复幂运算产生约 6.84e−8 误差，改用冻结骨干 logH 加 AP 增量及 Δη 在最终取指数前重放；同一基线批次运算产生最大 4.44e−16 末位差，统一复用 A 阶段保存的原始预测。未删患者、删剂量或放松误差阈值，未在 B 重训或重校准。</p>')
    add('<p>开发响应先在每次患者留出拟合内计算，再逐患者平均五次原/新概率和变化。汇总使用 2,000 次全局患者配对重抽样和 2,000 次来源簇重抽样，同患者的所有模型、重复和操作共用 multiplicity；空子集保留 0 覆盖及有效重抽样次数。未输出 p 值、因果显著性或临时阳性名单。</p>')
    add('<p><a href="../REPRODUCE.sh">REPRODUCE.sh</a> 在新的同级时间戳目录完整运行；默认不覆盖本目录。代码含旧路径隔离及写入保护，依赖原只读资产和既有 Python 环境。代码/协议/模型/结果/图的哈希见 <a href="outputs_manifest.json">outputs_manifest.json</a>。原始输入依赖为本地只读资产，未将历史训练包装为新训练。</p>')
    add('<h2 id="files">交付索引与停止位置</h2>')
    links=[('summary.tsv','全部操作、剂量与范围敏感性汇总'),('paired_contrasts.tsv','配对比较与全部预定分层汇总'),('patient_responses.parquet','患者级响应：开发五次先合并'),('risk_responses.parquet','逐折响应：η、risk、整数剂量、四分量'),('paired_contrasts.parquet','逐折同患者同 k 配对'),('patient_paired_contrasts.parquet','患者级配对响应'),('feature_change_ledger.parquet','按唯一输入状态的规范分量账本'),('interventions.tsv','剂量/输入状态及名义别名'),('paired_contrast_definitions.tsv','冻结配对定义'),('representation_audit.tsv','训练范围、表示碰撞及独立坐标'),('final_type_projection.tsv','最终模型坐标投影'),('dose_shape_diagnostics.tsv','实际 k、分量与已采样转折'),('source_sensitivity.tsv','逐来源排除敏感性'),('per_source_primary_supplement.tsv','来源分布明细'),('training_selection.tsv','全部候选与配对 one-SE'),('offset_provenance.tsv','offset 训练/验证范围及路径'),('model_index.tsv','180 个模型视图的身份和路径'),('original_predictions.parquet','A 阶段原始留出预测'),('A_validation.tsv','逐折 Uno/Brier/校准'),('A_summary.tsv','A 汇总'),('A_paired_comparisons.tsv','A 配对区间'),('counts_by_patient.parquet','16 类型计数和原分母'),('type_catalog.tsv','精确类型规范键'),('inputs_manifest.json','输入及协议哈希'),('environment.json','环境与种子'),('B_full_pipeline_validation.tsv','180 视图全量状态验证'),('independent_validation.tsv','独立 f(n) 重建'),('input_immutability.tsv','原输入不可变性'),('VALIDATION_COMPLETE.json','硬验证完成记录'),('../locks/MODEL_FREEZE.json','冻结模型和预处理哈希'),('../locks/INTERVENTION_LOCK.json','操作/配对锁定记录'),('../inputs/inner_splits.json','实际内层行号'),('../inputs/execution_scope.json','本窗口执行范围'),('../inputs/backbone_dependency_manifest.json','原骨干实际读取依赖'),('../code/report.py','报告和标准科学图生成源码'),('../ARTIFACTS.txt','数据关系及复跑说明'),('COMPLETE.json','C0–C5 终末完成记录')]
    add('<ul>'+''.join(f'<li><a href="{path}">{html.escape(path)}</a> — {label}</li>' for path,label in links)+'</ul>')
    add('<p><b>本窗口停止于 C5。</b>未启动三角后续、母图/组织编辑、局部重枚举或其余删除目标。下一窗口若继续，应先明确三角成员问题的冻结模型身份与训练侧筛选规则；图/组织编辑仍需随后单独授权和全量伴随变化验证。本轮结构操作不能替代这些检查。</p><footer>报告来自本次实际训练/冻结预测产物。历史资产的重放、再分析与新拟合/新输入状态计算分别标记。所有结论首先解释模型。</footer></main>')
    add('''<script>document.getElementById('pairfilter').addEventListener('input',function(){const q=this.value.toLowerCase();document.querySelectorAll('#pairtable tbody tr').forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'});});</script></html>''')
    txt.insert(-2,'<p><a href="focused_count_component_trace.parquet">focused_count_component_trace.parquet</a> 按每条 C02/C03 数量/关系曲线显式列出两个类型的四个坐标前后值、原尺度系数与四项 Δη；共同减量使用 co_reduction_type1/type2 角色。规范 feature_change_ledger 中仍按唯一输入状态保存全部类型；risk_responses 的 donor/recipient 分量字段用于单类型及转移语义。</p>')
    (OUT/'RESULTS.html').write_text('\n'.join(txt))
    save('report_main_findings.tsv',mainhalf[maincols]);say('REPORT_GENERATED',figures=9,html_bytes=(OUT/'RESULTS.html').stat().st_size)
if __name__=='__main__':main()
