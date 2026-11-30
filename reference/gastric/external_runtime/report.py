"""Standalone HTML and six groups of exportable scientific figures with source tables."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import html

PRIMARY='CT/CLOSURE_FULL111/slot25'
COLORS={'M19':'#147d92','Mnext':'#7060a5','W':'#d15d3b','M-ID':'#147d92','W-ID':'#d15d3b'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.facecolor':'white','axes.titleweight':'bold'})

def figure_done(fig,name):
    fig.tight_layout();fig.savefig(RUN/'figures'/(name+'.svg'),bbox_inches='tight');fig.savefig(RUN/'figures'/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)

def table(d,columns=None):
    if columns is not None:d=d[columns]
    return d.to_html(index=False,escape=True,na_rep='NA',border=0,float_format=lambda x:f'{x:.6g}',classes='data')

def main():
    assert read(OUT/'VALIDATION_COMPLETE.json')['passed']
    claim=read(OUT/'CLAIM_MATRIX.json');estimate=frame(OUT/'PRIMARY_ESTIMATES.tsv');pairs=frame(OUT/'PATIENT_ENDPOINTS.tsv')
    cases=frame(OUT/'actual_cases.tsv');support=frame(OUT/'SUPPORT_AUDIT_FINAL.tsv');support=support[support.cohort.eq('evaluation59')]
    A=frame(OUT/'IDENTIFICATION_RESULTS.parquet');ap=frame(OUT/'IDENTIFICATION_PATIENTS.tsv');solver=frame(OUT/'IDENTIFICATION_SOLVERS.tsv')
    B=frame(OUT/'EFFICIENCY_RESULTS.parquet');curves=frame(OUT/'AREA_RISK_CURVES.parquet');primary_curves=curves[curves.model_identity.eq(PRIMARY)]
    risk=frame(OUT/'RISK_RESPONSES.parquet');index=frame(OUT/'STATE_INDEX.tsv')
    sources=frame(OUT/'SOURCE_RESULTS.tsv');bridge=frame(OUT/'RECIPIENT_BRIDGE.tsv')
    first=read(OUT/'DESIGN_LOCK.json')['eligible_patients'][0];plan=read(RUN/'datasets/design'/(first+'.json'))
    figmanifest=[]
    # 1. Common tasks, frozen budgets, and separate evidence types.
    f1=[dict(track='A',task='known structural sign recovery',truth='15 prespecified simulated rules',budget='5 logical queries/design',M='2 tissue + 3 P-to-none probes',W='5 global channel states',outcome='family-balanced T sign accuracy'),
        dict(track='B',task='locate frozen-model risk dependence',truth='actual full frozen predictor',budget='5 tissue-area budgets/path',M='original motif locations; S19 recipient',W='whole-channel platforms; own runner-up',outcome='1-a_star/0.025 if observed hit; otherwise 0')]
    save('FIG01_SOURCE.tsv',f1)
    fig,axes=plt.subplots(2,1,figsize=(12,4.8))
    for ax,row in zip(axes,f1):
        ax.set_axis_off();ax.text(.01,.85,row['track']+'  '+row['task'],weight='bold',fontsize=13)
        xs=[.01,.28,.56,.81];texts=[row['truth'],row['M']+'\nvs\n'+row['W'],row['budget']+'\nsame A/L/T + solver' if row['track']=='A' else row['budget']+'\n|delta risk730| >= 0.1 pp',row['outcome']]
        if row['track']=='B':
            texts[1]='motif sites; S19 recipient\nvs global channel;\nrunner-up recipient'
            texts[3]='observed hit: 1 - a*/0.025\nno hit: 0'
        else:texts[3]='family-balanced\nT sign accuracy'
        for x,text in zip(xs,texts):ax.text(x,.38,text,va='center',wrap=True,bbox=dict(boxstyle='round,pad=.65',fc='#f0f4f4',ec='#d0d9da'),fontsize=9)
        for x in [.225,.505,.765]:ax.annotate('',xy=(x+.035,.38),xytext=(x,.38),arrowprops=dict(arrowstyle='->',color='#667'))
    figure_done(fig,'FIG01_TASKS');figmanifest.append(dict(figure='FIG01_TASKS',sources='FIG01_SOURCE.tsv'))
    # 2. Original support and complete reachable tissue budgets, including empty actions.
    sup=support.groupby('source_id').agg(candidates=('patient_id','size'),eligible=('final_original_eligible','sum')).reset_index()
    save('FIG02_SUPPORT_SOURCE.tsv',sup)
    budgets=primary_curves.groupby(['patient_id','arm','q'],dropna=False).actual_fraction_S02.mean().reset_index()
    budgets=budgets.groupby(['arm','q']).actual_fraction_S02.agg(['mean','min','max']).reset_index();save('FIG02_BUDGET_SOURCE.tsv',budgets)
    recipients=[]
    for patient in pairs.patient_id:
        p=read(RUN/'datasets/design'/(patient+'.json'))
        for arm in ['M19','Mnext','W']:
            row=next(a for a in p['aliases'] if a['arm']==arm and (arm=='W' or a['seed']==20261015) and a['q']==.025)
            mat=np.load(RUN/'datasets/masks'/row['mask_id']/'transition_pixels.npy')
            for state in range(20):
                if state==2:continue
                recipients.append(dict(patient_id=patient,arm=arm,recipient_state=state,pixels=int(mat[2,state]),scope='first_seed_qmax_same_M19_Mnext_positions_W_single_path'))
    recipient=save('FIG02_RECIPIENT_SOURCE.tsv',recipients)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    x=np.arange(len(sup));axes[0].bar(x-.17,sup.candidates,.34,label='All original candidates',color='#bac5c8');axes[0].bar(x+.17,sup.eligible,.34,label='Original eligible',color=COLORS['M19']);axes[0].set_xticks(x,sup.source_id);axes[0].set_ylabel('Patients');axes[0].set_title('Original applicability');axes[0].legend(fontsize=7)
    for arm,d in budgets.groupby('arm'):
        axes[1].plot(d.q*100,d['mean']*100,'o-',label=arm,color=COLORS[arm]);axes[1].fill_between(d.q*100,d['min']*100,d['max']*100,alpha=.07,color=COLORS[arm])
    axes[1].plot([0,2.5],[0,2.5],':',c='#999',lw=1);axes[1].set_xlabel('Budget cap (% original S02)');axes[1].set_ylabel('Actual edited area (% original S02)');axes[1].set_title('Complete reachable states');axes[1].legend(fontsize=7)
    totals=recipient.groupby(['arm','recipient_state']).pixels.sum();bottom=np.zeros(3);arms=['M19','Mnext','W'];den=recipient.groupby('arm').pixels.sum()
    palette=plt.get_cmap('tab20')
    for state in range(20):
        if state==2:continue
        height=np.array([totals.get((arm,state),0)/den[arm] if den[arm] else 0 for arm in arms])
        axes[2].bar(arms,height,bottom=bottom,label=f'S{state:02d}',color=palette(state));bottom+=height
    axes[2].set_ylabel('Share of actual edited pixels');axes[2].set_title('Recipients at first-seed qmax');axes[2].legend(ncol=4,fontsize=5,loc='upper center',bbox_to_anchor=(.5,-.12))
    figure_done(fig,'FIG02_SUPPORT_BUDGET');figmanifest.append(dict(figure='FIG02_SUPPORT_BUDGET',sources='FIG02_SUPPORT_SOURCE.tsv;FIG02_BUDGET_SOURCE.tsv;FIG02_RECIPIENT_SOURCE.tsv'))
    # 3. Known-rule correctness and identifiable coverage.
    families=['abundance','low_order','structure','mixed','null'];a=A[A.factor.eq('T')]
    fam=a.groupby(['patient_id','method','family']).correct.mean().reset_index();fam=fam.groupby(['method','family']).correct.mean().reset_index();save('FIG03_FAMILY_SOURCE.tsv',fam)
    coverage=ap.groupby('method')[['structure_answer_coverage','false_structure_claim_rate','S_A']].mean().reset_index();save('FIG03_COVERAGE_SOURCE.tsv',coverage)
    ranks=solver.groupby(['method','rank']).size().reset_index(name='patients');save('FIG03_RANK_SOURCE.tsv',ranks)
    fig,axes=plt.subplots(1,3,figsize=(14,3.8));x=np.arange(5)
    for j,method in enumerate(['M-ID','W-ID']):
        v=fam[fam.method.eq(method)].set_index('family').reindex(families).correct
        axes[0].bar(x+(-.18 if j==0 else .18),v,.36,label=method,color=COLORS[method])
    axes[0].set_xticks(x,families,rotation=20);axes[0].set_ylim(0,1.05);axes[0].set_ylabel('T sign/zero correctness');axes[0].set_title('Known simulated rules; five equal families');axes[0].legend(fontsize=7)
    cov=coverage.set_index('method').reindex(['M-ID','W-ID'])
    axes[1].bar(['M-ID','W-ID'],cov.structure_answer_coverage,color=[COLORS['M-ID'],COLORS['W-ID']]);axes[1].set_ylim(0,1.05);axes[1].set_title('T coordinate identifiable coverage');axes[1].set_ylabel('Patient fraction')
    bottom=np.zeros(2)
    for rank in range(4):
        vals=np.array([ranks[(ranks.method.eq(m))&ranks['rank'].eq(rank)].patients.sum() for m in ['M-ID','W-ID']]);axes[2].bar(['M-ID','W-ID'],vals,bottom=bottom,label=f'Rank {rank}',color=plt.get_cmap('Blues')(.2+.2*rank));bottom+=vals
    axes[2].set_title('Actual query-matrix ranks');axes[2].set_ylabel('Patients');axes[2].legend(fontsize=7)
    figure_done(fig,'FIG03_IDENTIFICATION');figmanifest.append(dict(figure='FIG03_IDENTIFICATION',sources='FIG03_FAMILY_SOURCE.tsv;FIG03_COVERAGE_SOURCE.tsv;FIG03_RANK_SOURCE.tsv'))
    # 4. Fixed original-order case; never select the largest observed response.
    witnesses=risk[risk.kind.eq('relation')].copy();save('FIG04_ALL_REAL_WITNESSES.tsv',witnesses)
    edge=next(e for e in plan['edge_queries'] if e['operation']=='G_TRI_PCP_OPEN');mid=edge['mask_id'];six=frame(RUN/'datasets/states'/mid/'six_type_counts.tsv');save('FIG04_SIX_TYPE_SOURCE.tsv',six)
    wr=witnesses[witnesses.mask_id.eq(mid)].copy();save('FIG04_FIXED_CASE_RISK_SOURCE.tsv',wr)
    fig,axes=plt.subplots(1,3,figsize=(14,3.8));x=np.arange(len(six))
    axes[0].bar(x-.18,six.before,.36,label='Original',color='#aab8bd');axes[0].bar(x+.18,six.after,.36,label='P-to-none',color=COLORS['M19']);axes[0].set_xticks(x,six.type,rotation=25);axes[0].set_title(first+' | fixed PCP probe');axes[0].set_ylabel('Exact unique U loci');axes[0].legend(fontsize=7)
    labels=[s.replace('/slot25','').replace('CLOSURE_FULL111','FULL111') for s in wr.model_identity];axes[1].barh(labels,wr.delta_risk730_pp,color='#647e8b');axes[1].axvline(0,color='#999',lw=.7);axes[1].set_xlabel('Signed delta risk730 (percentage points)');axes[1].set_title('Actual frozen-model witness')
    row=wr[wr.model_identity.eq(PRIMARY)].iloc[0];blocks=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags'];values=[row['delta_eta_'+k] for k in blocks]
    axes[2].barh(['Target block','Other AP/composition','Coarse global','Coarse local/flags'],values,color=['#147d92','#91a5ae','#d9a167','#b9867f']);axes[2].axvline(0,color='#999',lw=.7);axes[2].set_xlabel('Contribution to delta eta');axes[2].set_title('Four-block contribution ledger')
    figure_done(fig,'FIG04_REAL_WITNESS');figmanifest.append(dict(figure='FIG04_REAL_WITNESS',sources='FIG04_ALL_REAL_WITNESSES.tsv;FIG04_SIX_TYPE_SOURCE.tsv;FIG04_FIXED_CASE_RISK_SOURCE.tsv'))
    # 5. Area/risk trajectories, all-patient scores, four hit categories per seed.
    save('FIG05_CURVE_SOURCE.tsv',primary_curves);save('FIG05_SCORE_SOURCE.tsv',pairs)
    hit=frame(OUT/'PAIRED_HIT_COUNTS.tsv');hit=hit[hit.model_identity.eq(PRIMARY)];save('FIG05_HIT_SOURCE.tsv',hit)
    fig,axes=plt.subplots(1,3,figsize=(14,4));example=primary_curves[primary_curves.patient_id.eq(first)]
    for (arm,seed),d in example.groupby(['arm','seed'],dropna=False):
        if arm=='Mnext':continue
        d=d.sort_values('q');axes[0].plot(d.actual_fraction_S02*100,abs(d.delta_risk730_pp),'o-',c=COLORS[arm],alpha=.65,label=arm+(f' {int(seed)}' if pd.notna(seed) else ''))
    axes[0].axhline(.1,c='#7d5d5d',ls='--',lw=1,label='0.1 pp target');axes[0].set_xlabel('Actual area (% original S02)');axes[0].set_ylabel('|delta risk730| (pp)');axes[0].set_title(first+' | fixed original-order case');axes[0].legend(fontsize=6)
    axes[0].set_xlim(0,2.5);axes[0].set_ylim(bottom=0,top=max(.12,float(example.delta_risk730_pp.abs().max())*1.1))
    if example.status.eq('no_action_within_budget').all():
        axes[0].text(.5,.45,'All tissue paths: no action within budget',transform=axes[0].transAxes,ha='center',fontsize=8,color='#63757d')
    for r in pairs.itertuples():axes[1].plot([0,1],[r.S_B_M_seed_mean,r.S_B_W],c='#bac5c8',alpha=.6,lw=.8)
    axes[1].scatter(np.zeros(len(pairs)),pairs.S_B_M_seed_mean,c=COLORS['M19'],s=17);axes[1].scatter(np.ones(len(pairs)),pairs.S_B_W,c=COLORS['W'],s=17);axes[1].set_xticks([0,1],['M19 (seed mean)','W']);axes[1].set_ylim(-.02,1.02);axes[1].set_ylabel('S_B; nonattainment retained as 0');axes[1].set_title('All eligible patients, equal weight')
    bottom=np.zeros(3);seeds=[20261015,20261016,20261017]
    for cat,color in [('both_hit','#147d92'),('M_only','#79b7b8'),('W_only','#d15d3b'),('neither_hit','#c7cdcf')]:
        v=np.array([hit[hit.seed.eq(s)&hit.category.eq(cat)].patients.sum() for s in seeds]);axes[2].bar([str(s)[-2:] for s in seeds],v,bottom=bottom,label=cat,color=color);bottom+=v
    axes[2].set_xlabel('Fixed M seed suffix');axes[2].set_ylabel('Patients per seed');axes[2].set_title('Paired within-budget hit categories');axes[2].legend(fontsize=6)
    figure_done(fig,'FIG05_EFFICIENCY');figmanifest.append(dict(figure='FIG05_EFFICIENCY',sources='FIG05_CURVE_SOURCE.tsv;FIG05_SCORE_SOURCE.tsv;FIG05_HIT_SOURCE.tsv'))
    # 6. Source heterogeneity, first-seed recipient bridge, and full-input ranges.
    save('FIG06_SOURCE_SOURCE.tsv',sources);save('FIG06_BRIDGE_SOURCE.tsv',bridge)
    rr=risk[risk.model_identity.eq(PRIMARY)&risk.kind.eq('tissue')].copy();rr['range_category']=np.where(rr.newly_any_outside,'newly outside',np.where(rr.before_any_outside|rr.after_any_outside,'preexisting/outside','within both'))
    ranged=rr.groupby('range_category').size().reset_index(name='unique_states');save('FIG06_RANGE_SOURCE.tsv',ranged)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    ss=sorted(sources.source_id.unique())
    for j,name in enumerate(['D_A','D_B']):
        d=sources[sources.endpoint.eq(name)].set_index('source_id').reindex(ss);axes[0].plot(np.arange(len(ss)),d['mean'],'o-',label=name,color=['#7060a5','#147d92'][j])
    axes[0].axhline(0,c='#999',lw=.7);axes[0].set_xticks(np.arange(len(ss)),ss);axes[0].set_ylabel('Patient-equal paired difference');axes[0].set_title('Eligible sources; candidate-only sources NA');axes[0].legend(fontsize=7)
    br=bridge.groupby('model_identity').difference.mean();axes[1].barh([x.replace('/slot25','').replace('CLOSURE_FULL111','FULL111') for x in br.index],br.values,color=COLORS['Mnext']);axes[1].axvline(0,c='#999',lw=.7);axes[1].set_xlabel('Mean S_M19 - S_Mnext');axes[1].set_title('First-seed recipient bridge only')
    axes[2].bar(ranged.range_category,ranged.unique_states,color=['#d7a07a','#9fb1b9','#7db6a9'][:len(ranged)]);axes[2].tick_params(axis='x',rotation=20);axes[2].set_ylabel('Unique primary-model tissue states');axes[2].set_title('Full consumed-input marginal ranges')
    figure_done(fig,'FIG06_SCOPE');figmanifest.append(dict(figure='FIG06_SCOPE',sources='FIG06_SOURCE_SOURCE.tsv;FIG06_BRIDGE_SOURCE.tsv;FIG06_RANGE_SOURCE.tsv;LEAVE_ONE_SOURCE_OUT.tsv'))
    save('FIGURE_MANIFEST.tsv',figmanifest)
    hist=Path(read(RUN/'protocol/CONFIG.json')['historical_v120'])/'results/INVARIANT_AUDIT.tsv'
    historical=frame(hist);save('HISTORICAL_INVARIANT_AUDIT.tsv',historical)
    assert len(historical[historical.status.eq('not_verified')])==6
    hit_summary=[]
    b=B[B.model_identity.eq(PRIMARY)&B.endpoint.eq('risk730_abs_0.1pp')]
    for arm in ['M19','W','Mnext']:
        q=b[b.arm.eq(arm)];per=q.groupby('patient_id')[['score','hit_within_qmax','hit_at_max_query']].mean()
        hit_summary.append(dict(arm=arm,n_patients=len(per),seeds=3 if arm=='M19' else 1,mean_S_B=float(per.score.mean()),
            within_budget_hit_rate=float(per.hit_within_qmax.mean()),max_query_state_hit_rate=float(per.hit_at_max_query.mean()),
            successful_observed_a_star_median=float(q.loc[q.hit_within_qmax,'a_star'].median()) if q.hit_within_qmax.any() else np.nan))
    hitsummary=save('HIT_AND_AREA_SUMMARY.tsv',hit_summary)
    image_sections=[
        ('共同任务与两类证据','FIG01_TASKS','A 使用真实图上的预设模拟响应函数判对错；真实生存模型没有机制真值标签。B 读取完整冻结预测器的实际风险变化。双方查询预算、因素及恢复器固定。'),
        ('原图适用性、可达平台与实际面积','FIG02_SUPPORT_BUDGET','59 人全部保留在适用性与暴露账本中。原始无 S02 或无目标角色者不作为编辑后零效应。合法空动作保留为预算内未达标。受体分布仅展示第一种子最大预算；W 为确定性路径。'),
        ('已知规则的正确率、误报与不可辨识','FIG03_IDENTIFICATION','五家族等权，家族内规则等权。不可辨识计未正确回答，并另报覆盖率；不能解释为真实零作用。主分析无噪声，未按结果更换规则或恢复算法。'),
        ('真实图关系与冻结风险见证','FIG04_REAL_WITNESS',f'示例固定为原名单第一位适用患者 {html.escape(first)} 的 PCP 探针，没有按响应大小选择。关系覆盖保持原标签与面积；未验证几何可实现性。六类转化及四块贡献均来自实际测量，不能将模拟 T 真值移植为真实模型的独立机制标签。'),
        ('面积—风险与完整分母效率','FIG05_EFFICIENCY','只在五个预锁离散查询中取已观察达标状态的最小面积。未达标得 0；最大预算恰好达标也可能得 0，因此同时报告达标率和四类配对人数。M 先对三种子平均，W 每患者只计一次；未跨种子挑最优。'),
        ('来源、桥接、越界与限制','FIG06_SCOPE','来源簇区间仅基于少数适用来源，需结合逐来源及留一来源结果。桥接仅第一种子，不能分解三种子主效应或证明纯选址优势。主结果保留所有越界状态，不截断输入、不按范围重选掩膜。')]
    source_links={r['figure']:r['sources'].split(';') for r in figmanifest}
    def endpoint_text(name):
        q=estimate[estimate.endpoint.eq(name)]
        return '；'.join(f'{r.bootstrap}: {r.estimate:.6g} [{r.lower:.6g}, {r.upper:.6g}]' for r in q.itertuples())
    css='''body{margin:0;background:#f3f5f4;color:#20323a;font:16px/1.65 system-ui,-apple-system,"Microsoft YaHei",sans-serif}main{max-width:1220px;margin:0 auto;padding:42px 24px 80px}h1{font-size:32px;line-height:1.3;margin:12px 0}h2{font-size:22px}p{max-width:1100px}.meta{font:12px/1.8 ui-monospace,monospace;color:#63757d}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:26px 0}.card,section{background:white;border:1px solid #dce3e2;border-radius:12px;padding:22px;margin:18px 0}.card{margin:0}.card b{font-size:23px;display:block}.badge{display:inline-block;background:#e2efeb;color:#256955;padding:3px 10px;border-radius:20px;font-size:12px}.note{border-left:4px solid #d9a167;padding:12px 18px;background:#fff8ef}.figure{width:100%;height:auto}.links{font-size:12px;overflow-wrap:anywhere}a{color:#147d92}table.data{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}table.data th,table.data td{padding:8px 10px;border-bottom:1px solid #e3e8e7;text-align:left}.scroll{overflow:auto}select{padding:7px 12px;margin:6px;border:1px solid #bdcccc;border-radius:7px;background:white}#curve{background:#fafcfc;border:1px solid #dce3e2;border-radius:8px;width:100%}footer{font-size:12px;color:#63757d}@media(max-width:800px){.cards{grid-template-columns:1fr 1fr}main{padding:24px 12px}h1{font-size:25px}}@media print{section,.card{break-inside:avoid}body{background:white}.interactive{display:none}}'''
    sections=[]
    for title,name,caption in image_sections:
        links=' · '.join(f'<a href="results/{html.escape(x)}">{html.escape(x)}</a>' for x in source_links[name])
        sections.append(f'<section><h2>{title}</h2><img class="figure" src="figures/{name}.svg" alt="{title}"><p>{caption}</p><div class="links">可复算源数据：{links} · <a href="figures/{name}.png">PNG</a> · <a href="figures/{name}.svg">SVG</a></div></section>')
    interactive='''<section class="interactive"><h2>浏览完整离散剂量—风险曲线</h2><label>患者 <select id="patient"></select></label><label>冻结模型 <select id="model"></select></label><svg id="curve" viewBox="0 0 1100 420"></svg><p class="meta">所有点均为已锁定实际状态；虚线为 ±0.1 个百分点。折线只连接离散查询点，不用于插值、阈值搜索或主评分。</p><div id="curveTable" class="scroll"></div></section>'''
    script=r'''const rows=__DATA__;const pid=document.querySelector('#patient'),model=document.querySelector('#model');[...new Set(rows.map(r=>r.patient_id))].forEach(x=>pid.add(new Option(x,x)));[...new Set(rows.map(r=>r.model_identity))].forEach(x=>model.add(new Option(x,x)));model.value='CT/CLOSURE_FULL111/slot25';const colors={M19:'#147d92',Mnext:'#7060a5',W:'#d15d3b'};function draw(){let d=rows.filter(r=>r.patient_id===pid.value&&r.model_identity===model.value),svg=document.querySelector('#curve');svg.replaceChildren();let el=(n,a,t)=>{let e=document.createElementNS('http://www.w3.org/2000/svg',n);Object.entries(a).forEach(([k,v])=>e.setAttribute(k,v));if(t)e.textContent=t;svg.append(e);return e};let ymax=Math.max(.12,...d.map(r=>Math.abs(r.delta_risk730_pp)))*1.12,X=x=>75+x/2.5*960,Y=y=>210-y/ymax*160;el('line',{x1:75,y1:210,x2:1035,y2:210,stroke:'#889'});el('line',{x1:75,y1:40,x2:75,y2:375,stroke:'#889'});[-.1,.1].forEach(y=>{el('line',{x1:75,y1:Y(y),x2:1035,y2:Y(y),stroke:'#b78c80','stroke-dasharray':'5 4'});el('text',{x:10,y:Y(y)+4,'font-size':12},y+' pp')});[0,.5,1,1.5,2,2.5].forEach(x=>el('text',{x:X(x),y:399,'font-size':12,'text-anchor':'middle'},x+'%'));el('text',{x:550,y:419,'text-anchor':'middle','font-size':12},'实际编辑面积 / 原 S02 面积');let paths=new Map;d.forEach(r=>{let k=r.arm+'|'+r.seed;if(!paths.has(k))paths.set(k,[]);paths.get(k).push(r)});let leg=0;paths.forEach((p,k)=>{p.sort((a,b)=>a.q-b.q);let c=colors[p[0].arm];el('polyline',{points:p.map(r=>X(r.actual_fraction_S02*100)+','+Y(r.delta_risk730_pp)).join(' '),stroke:c,fill:'none','stroke-width':2,opacity:.7});p.forEach(r=>{let n=el('circle',{cx:X(r.actual_fraction_S02*100),cy:Y(r.delta_risk730_pp),r:4,fill:c});let t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent=k+' q='+r.q+' area='+r.actual_fraction_S02+' delta='+r.delta_risk730_pp+' pp '+r.status;n.append(t)});el('text',{x:800,y:24+16*leg++,'font-size':11,fill:c},k)});let table=document.createElement('table');table.className='data';let tr=document.createElement('tr');['策略','种子','预算','实际面积比例','Δrisk730 (pp)','Δη','状态'].forEach(x=>{let th=document.createElement('th');th.textContent=x;tr.append(th)});table.append(tr);d.forEach(r=>{let tr=document.createElement('tr');[r.arm,r.seed??'确定性',r.q,r.actual_fraction_S02,r.delta_risk730_pp,r.delta_eta,r.status].forEach(x=>{let td=document.createElement('td');td.textContent=typeof x==='number'?x.toPrecision(6):x;tr.append(td)});table.append(tr)});document.querySelector('#curveTable').replaceChildren(table)}pid.onchange=model.onchange=draw;draw();'''
    script=script.replace("r.seed??'确定性'", "(r.seed==null?'确定性':r.seed)")
    script=script.replace('__DATA__;', '__DATA__;\n')
    payload=[{k:clean(v) for k,v in r.items()} for r in curves.to_dict('records')]
    script=script.replace('__DATA__',json.dumps(clean(payload),ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V1.21 独立专项结果</title><style>{css}</style><main>
<span class="badge">P0–P5 完成 · 已停止</span><h1>结构作用辨识与风险依赖定位效率</h1><p class="meta">V1.21 · 2026-10-19 · {html.escape(RUN.name)} · 原始方案与历史资产只读 · 数值线程 1 · CPU worker 上限按本轮授权为 32</p>
<div class="cards"><div class="card">评价适用范围<b>{len(pairs)} / 59 人</b>{claim['primary_sources']} 个适用来源；候选 5 来源</div><div class="card">A 登记辨识优势<b>{'支持' if claim['identification_advantage_supported'] else '未建立'}</b>预设模拟规则；阶段完成 ≠ 优势成立</div><div class="card">B 登记面积效率优势<b>{'支持' if claim['risk_efficiency_advantage_supported'] else '未建立'}</b>CT/CLOSURE_FULL111/slot25</div><div class="card">独立验收<b>通过</b>整数精确；连续与账本误差按预登记容差</div></div>
<section><h2>两项主终点</h2><p><b>D_A：</b>{endpoint_text('D_A')}。</p><p><b>D_B：</b>{endpoint_text('D_B')}。</p><p>均为患者等权配对差；区间为各主终点 97.5% 双侧区间，患者与来源簇各 10,000 次 bootstrap，seed=2026101921。A 另须满足非结构家族误报率差上界不超过 0.05。最低支持检查为 20 人、3 来源，并非功效保证。</p><div class="scroll">{table(estimate)}</div><p class="note">A 的真值是预设模拟响应函数，不能称为真实生物机制。B 衡量冻结模型的计算依赖定位；风险上升、下降均可达标，0.1 个百分点不代表临床获益阈值。真实模型证据范围：{html.escape(claim['real_model_scope'])}。</p></section>
{''.join(sections)}{interactive}
<section><h2>达标、面积与覆盖率伴随结果</h2><div class="scroll">{table(hitsummary)}</div><p>成功者最小面积中位数仅为补充；主评分保留全部预算内未达标者。M19 的种子先在患者内平均；Mnext 仅第一种子。以下覆盖率与误报率为患者等权：</p><div class="scroll">{table(coverage)}</div><p><a href="results/PAIRED_HIT_COUNTS.tsv">逐种子四类达标人数</a> · <a href="results/EFFICIENCY_SENSITIVITY.tsv">四模型与预设阈值敏感性</a> · <a href="results/LEAVE_ONE_SOURCE_OUT.tsv">留一来源结果</a> · <a href="results/RANGE_SENSITIVITY.json">共同范围内子集（为空则 NA）</a></p></section>
<section><h2>59 人完整适用性账本</h2><p>该名单属于原 slot25 留出人群，已有历史算子暴露；不称新的外部队列、全新独立确认或前瞻性验证。未适用者不补换，也不计为编辑后的零响应。</p><div class="scroll">{table(support,['patient_id','source_id','S02_pixels','original_PCP_count','final_original_eligible','reason'])}</div><p><a href="results/EXPOSURE_AUDIT.tsv">逐人既往暴露</a> · <a href="results/PATIENT_MODEL_IDENTITY.tsv">全部模型分区与身份</a></p></section>
<section><h2>证据边界与历史缺口</h2><p>文献参照仅为本项目冻结的 VirtualWSI-style 全局原型通道收缩，不是原版 PrismNet/PathPrism 全系统复现。本轮比较完整策略差异；不同受体规则与关系探针不支持自动宣称纯选址优势、独立 motif 因果或全面解释优势。</p><p>关系覆盖不作零面积效率排名，未验证真实组织几何可实现性。最小面积只是在五个已观察状态中取得；预算内未达标不代表已知无限面积。全部越界保留，完整输入共同范围内子集为空时报告 NA。少数来源的簇区间不稳定。</p><p>以下六项历史保持量仍为 <code>not_verified</code>，本轮不回改：</p><div class="scroll">{table(historical[historical.status.eq('not_verified')],['family','invariant','status','measurement_detail'])}</div></section>
<section><h2>复算与验收文件</h2><p><a href="results/VALIDATION_COMPLETE.json">独立验收</a> · <a href="results/CLAIM_MATRIX.json">完成与优势标志</a> · <a href="results/PATIENT_ENDPOINTS.tsv">患者主终点源数据</a> · <a href="results/STATE_INDEX.tsv">完整状态索引</a> · <a href="results/RISK_RESPONSES.parquet">风险响应</a> · <a href="results/ETA_LEDGER.tsv">四块贡献总账</a> · <a href="results/IDENTIFICATION_RESULTS.parquet">已知规则全部恢复结果</a> · <a href="results/EFFICIENCY_RESULTS.parquet">面积效率全部结果</a> · <a href="results/DATASET_MANIFEST.json">数据与代码清单</a> · <a href="results/COMPUTATION_BUDGET.json">实际计算预算账本</a> · <a href="code/README.txt">复跑与迁移说明</a> · <a href="code/reproduce.py">复跑入口</a> · <a href="results/NEXT_EXECUTION.txt">P5 停止记录</a></p><p>每个状态的 parent、C/P/无边决策、U-locus、AP4–6、机会数、全输入、标签与关系恢复、实际转化、逐坐标贡献及范围信息见状态索引。冻结模型、原始支持与通道数据为只读外部依赖，哈希与路径映射说明随包交付。没有重训生存、表示或 G/R 模型。</p></section>
<footer>本报告只关闭 V1.21 预登记范围。不自动增加病例、剂量、噪声、算法或后续实验。总方案、历史结果与旧 layer3 状态未改写。</footer></main><script>{script}</script></html>'''
    report=report.replace('<a href="results/ETA_LEDGER.tsv">', '<a href="results/ACTUAL_TRANSITIONS.tsv">逐状态实际转化索引</a> · <a href="results/ETA_LEDGER.tsv">')
    if claim['real_model_scope']=='extrapolative_computational_response':
        report=report.replace('extrapolative_computational_response','外推下的计算响应；全部达标比较涉及训练范围越界输入，尚未建立稳健的组织解释')
    (RUN/'RESULTS.html').write_text(report)
    (OUT/'RESULTS.html').write_text(report.replace('src="figures/','src="../figures/').replace('href="figures/','href="../figures/').replace('href="results/','href="').replace('href="code/','href="../code/'))
    js(OUT/'REPORT_FILES.json',dict(at=now(),report=str(RUN/'RESULTS.html'),figures=figmanifest,all_source_tables=True,static_SVG_PNG=True,interactive_existing_discrete_curves=True,fixed_example_patient=first,response_selected_example=False))
    say('REPORT_COMPLETE',figures=6,patient_example=first)

if __name__=='__main__':main()
