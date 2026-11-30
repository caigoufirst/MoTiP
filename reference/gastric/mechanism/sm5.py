from common import *
import html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#b45a33','#8073ac','#287e8e','#b79b3f']
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
FIGURES=[]
def figsave(fig,name,source):
    fig.tight_layout()
    for ext in ['svg','pdf','png']:
        p=RUN/'figures'/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');FIGURES.append(dict(group=name.split('_')[0],path=str(p.relative_to(RUN)),source=source,sha256=sha(p)))
    plt.close(fig)
def bootstrap(df,groups,metrics,task):
    rows=[]
    for keys,g in df.groupby(groups,dropna=False,sort=True):
        keys=keys if isinstance(keys,tuple) else (keys,);meta=dict(zip(groups,keys));assert not g.patient_id.duplicated().any()
        for metric in metrics:
            x=g[metric].to_numpy(float);valid=np.isfinite(x);z=x[valid];n=len(z);rng=np.random.default_rng(2026102301)
            lo=hi=np.nan
            if n>=10:
                boot=np.mean(z[rng.integers(n,size=(10000,n))],axis=1);lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(task=task,**meta,metric=metric,patients=n,mean=float(z.mean()) if n else np.nan,median=float(np.median(z)) if n else np.nan,minimum=float(z.min()) if n else np.nan,maximum=float(z.max()) if n else np.nan,CI_low=lo,CI_high=hi,CI_status='descriptive_patient_bootstrap' if n>=10 else 'NA_fewer_than_10',replicates=10000,seed=2026102301,aggregation='patient_equal_weight'))
            sources=g.loc[valid,'source_id'].to_numpy();us=sorted(set(sources))
            if n>=10 and len(us)>=3:
                sm=np.array([z[sources==s].sum() for s in us]);sz=np.array([(sources==s).sum() for s in us]);ix=rng.integers(len(us),size=(10000,len(us)));bb=sm[ix].sum(1)/sz[ix].sum(1);low,high=np.quantile(bb,[.025,.975]);rows.append(dict(task=task,**meta,metric=metric,patients=n,mean=z.mean(),median=np.median(z),CI_low=low,CI_high=high,CI_status='descriptive_source_cluster_sensitivity_not_independent_hospitals',replicates=10000,seed=2026102301,aggregation='source_cluster_resample_patients_retained'))
    return pd.DataFrame(rows)
def triangle(ax,motif,title):
    pts=np.array([[0,0],[1,0],[.5,.85]])
    for k,(a,b) in enumerate([(0,1),(0,2),(1,2)]):
        rel=motif[k];ax.plot(pts[[a,b],0],pts[[a,b],1],color={'C':'#287e8e','P':'#b45a33','0':'#d5d5d5'}[rel],lw=2.5,ls='--' if rel=='0' else '-');mid=(pts[a]+pts[b])/2;ax.text(*mid,rel,ha='center',bbox=dict(facecolor='white',edgecolor='none',pad=1))
    for i,(x,y) in enumerate(pts):ax.scatter(x,y,s=550,c='#dfaa6e' if i<2 else '#8cc2cc',edgecolors='white',zorder=4);ax.text(x,y,['a','b','c'][i],ha='center',va='center',zorder=5)
    ax.set_title(title);ax.set_aspect('equal');ax.set_xlim(-.2,1.2);ax.set_ylim(-.2,1.1);ax.axis('off')
def main():
    assert read(OUT/'SM1_COMPLETE.json')['local_gap'] is None
    patients=frame(RUN/'protocol/PATIENTS_OPT4.tsv');m1=frame(RUN/'tables/T2_FOUR_STATE_MECHANISM.tsv');m2=frame(RUN/'tables/T3_CONTRIBUTION_CANCELLATION.tsv');m3=frame(RUN/'tables/T4_REWIRE_FEASIBILITY.tsv')
    block=pd.concat([frame(RUN/'datasets/M1'/p/'BLOCK_LEDGER.tsv') for p in patients.patient_id]);block=block.set_index(['patient_id','model_identity','block']).reindex(pd.MultiIndex.from_product([patients.patient_id,CFG['M1']['models'],BLOCKS],names=['patient_id','model_identity','block']),fill_value=0).reset_index();mech=pd.concat([frame(RUN/'datasets/M1'/p/'MECHANISM_LEDGER.tsv') for p in patients.patient_id]);ranges=pd.concat([frame(RUN/'datasets/M1'/p/'RANGE.tsv') for p in patients.patient_id]);save('M1_BLOCK_LEDGER.tsv',block);save('M1_MECHANISM_LEDGER.tsv',mech);save('M1_RANGE_REPORT.tsv',ranges)
    first=patients.iloc[0].patient_id;lineage=frame(RUN/'datasets/M1'/first/'FEATURE_LINEAGE.parquet');save('FEATURE_LINEAGE.parquet',lineage)
    stats=pd.concat([bootstrap(m1,['model_identity'],['E_CC','E_CP','I_eta','I_risk_pp','raw_sign_reversal','reversal_outside_near_zero'],'M1'),bootstrap(m2,['slot','operation_id','model_identity'],['d_total','mean_target_block','d_accompanying','C_abs','K','positive_total','negative_total','directed_disagreement','directed_target_total_near_zero','raw_sign_disagreement','small_components'],'M2')],ignore_index=True);save('DESCRIPTIVE_STATISTICS.tsv',stats)
    save('M1_SOURCE_STRATA.tsv',m1.groupby(['source_id','model_identity'],as_index=False).agg(patients=('patient_id','size'),E_CC=('E_CC','mean'),E_CP=('E_CP','mean'),I_eta=('I_eta','mean')))
    save('M2_SOURCE_STRATA.tsv',m2.groupby(['source_id','slot','operation_id','model_identity'],as_index=False).agg(patients=('patient_id','size'),d_total=('d_total','mean'),directed_disagreement=('directed_disagreement','mean'),K=('K','mean')))
    # G1: actual fixed witness topology, paired effects and raw count path.
    fig=plt.figure(figsize=(13,8));gs=fig.add_gridspec(2,4,height_ratios=[1,1.5])
    for j,(s,t) in enumerate(zip(['00','10','01','11'],['PCC','0CC','PCP','0CP'])):triangle(fig.add_subplot(gs[0,j]),t,s+' = '+t+'\n'+first)
    for j,model in enumerate(CFG['M1']['models']):
        ax=fig.add_subplot(gs[1,j*2:j*2+2]);d=m1[m1.model_identity.eq(model)].sort_values('patient_id');x=np.arange(len(d));ax.plot(x,d.E_CC,'o-',label='E_CC');ax.plot(x,d.E_CP,'s-',label='E_CP');ax.plot(x,d.I_eta,'x--',label='I_eta');ax.axhspan(-.001,.001,color='gray',alpha=.15,label='near-zero band');ax.axhline(0,color='gray',lw=.5);ax.set_xticks(x,d.patient_id.str.replace('TCGA-',''),rotation=90);ax.set_ylabel('Frozen eta difference');ax.set_title(model);ax.legend(fontsize=8)
    fig.suptitle('G1  Same saved physical instance: relation background changes conditional response',fontsize=14,y=1.01);figsave(fig,'G1_four_states','tables/T2_FOUR_STATE_MECHANISM.tsv; original WITNESS_STATES and pair manifests')
    # G2: signed four-block activity and mechanism accounting retain mixed classes.
    fig,axes=plt.subplots(2,2,figsize=(14,10));ids=patients.patient_id.tolist()
    for j,model in enumerate(CFG['M1']['models']):
        ax=axes[0,j];v=block[block.model_identity.eq(model)].pivot(index='patient_id',columns='block',values='I_component').reindex(index=ids,columns=BLOCKS,fill_value=0);pos=np.zeros(len(v));neg=np.zeros(len(v))
        for k,b in enumerate(BLOCKS):
            a=v[b].to_numpy();ax.bar(np.arange(len(v)),a,bottom=np.where(a>=0,pos,neg),color=COLORS[k],label=b);pos+=np.maximum(a,0);neg+=np.minimum(a,0)
        ax.plot(np.arange(len(v)),v.sum(1),'k.',label='I_eta');ax.axhline(0,color='gray',lw=.5);ax.set_xticks(range(len(v)),[p.replace('TCGA-','') for p in ids],rotation=90);ax.set_title(model);ax.set_ylabel('Signed I_eta contribution');ax.legend(fontsize=7)
        ax=axes[1,j];mm=mech[mech.model_identity.eq(model)].groupby('mechanism').agg(signed=('I_component','sum'),absolute=('absolute_activity','sum'));xx=np.arange(len(mm));ax.barh(xx-.15,mm.signed/20,height=.3,label='mean signed component');ax.barh(xx+.15,mm.absolute/20,height=.3,label='mean absolute coordinate activity',alpha=.6);ax.set_yticks(xx,[x.replace('_',' ') for x in mm.index],fontsize=7);ax.set_xlabel('eta units (descriptive accounting, not causal shares)');ax.legend(fontsize=8)
    figsave(fig,'G2_mechanism_accounting','results/M1_BLOCK_LEDGER.tsv; results/M1_MECHANISM_LEDGER.tsv')
    # G3 primary scatter and patient cancellation spectrum.
    primary=m2[(m2.slot==25)&m2.background.eq('CT')];ops=CFG['M2']['operations'];fig,axes=plt.subplots(2,4,figsize=(15,7))
    for j,op in enumerate(ops):
        d=primary[primary.operation_id.eq(op)].sort_values('patient_id');ax=axes[0,j];ax.scatter(d.mean_target_block,d.d_total,c=np.where(d.directed_disagreement>0,COLORS[0],COLORS[2]),s=27);ax.axhspan(-.001,.001,color='gray',alpha=.1);ax.axvspan(-.001,.001,color='gray',alpha=.1);lim=max(abs(d.mean_target_block).max(),abs(d.d_total).max())*1.1;ax.plot([-lim,lim],[-lim,lim],color='gray',ls='--',lw=.7);ax.set_xlabel('Patient-mean target contribution');ax.set_ylabel('Patient-mean full delta_eta');ax.set_title(op+'\nn='+str(len(d)));ax=axes[1,j];ax.scatter(range(len(d)),d.K,c=np.where(d.small_components>0,'#b9b9b9',COLORS[2]),s=24);ax.set_ylim(-.03,1.03);ax.set_ylabel('Mean within-patient seed K');ax.set_xlabel('Patients, fixed ID order');ax.set_title('Gray: any small-component seed')
    figsave(fig,'G3_cancellation','tables/T3_CONTRIBUTION_CANCELLATION.tsv; seed metrics define primary proportions')
    examples=frame(RUN/'locks/M2_EXAMPLE_LOCK.tsv');trans=frame(RUN/'ledgers/M2_EXAMPLES_motif_transition_ledger.parquet');exrows=[];fig,axes=plt.subplots(2,4,figsize=(15,7))
    for ax,ex in zip(axes.ravel(),examples.itertuples()):
        t=trans[trans.mask_id.eq(ex.mask_id)];g=t.groupby('transition').size();ax.barh(g.index,g.values,color=COLORS[2]);ax.set_title(ex.patient_id+'\n'+ex.operation_id,fontsize=9);ax.set_xlabel('Actual saved transition records')
        for name,n in g.items():exrows.append(dict(patient_id=ex.patient_id,operation_id=ex.operation_id,mask_id=ex.mask_id,transition=name,records=n,support_hash=ex.support_hash))
    save(RUN/'tables/G3_FIXED_EXAMPLE_TRANSITIONS.tsv',exrows);figsave(fig,'G3_fixed_examples','locks/M2_EXAMPLE_LOCK.tsv; ledgers/M2_EXAMPLES_motif_transition_ledger.parquet')
    # G4 negative feasibility with an actual rejected original graph.
    audit=pd.concat([frame(RUN/'datasets/M3'/p/'CANDIDATE_AUDIT.tsv') for p in patients.patient_id]);failure=audit.reason.value_counts();save('M3_REJECTION_COUNTS.tsv',failure.rename_axis('reason').reset_index(name='candidate_checks'))
    fig,axes=plt.subplots(2,2,figsize=(13,8));ax=axes[0,0];ax.bar(['Symbolic\nchecks','Discrete\npasses','Full G2\ntests','Scientific\nforwards'],[len(audit),0,0,0],color=[COLORS[2],'gray','gray','gray']);ax.set_ylabel('Count');ax.set_title('Registered feasibility funnel; unqueried response = NA')
    ax=axes[0,1];ax.barh(failure.index,failure.values,color=COLORS[0]);ax.set_xlabel('Candidate rejection count');ax=axes[1,0];ax.barh(m3.patient_id.str.replace('TCGA-',''),m3.symbolic_checks,color=COLORS[2]);ax.set_xlabel('Canonical candidates checked');ax.tick_params(axis='y',labelsize=7)
    ax=axes[1,1];candidate=audit[audit.reason.eq('recipient_existing_edge_other_window')].sort_values(['patient_id','candidate_index']).iloc[0];row=patients.set_index('patient_id').loc[candidate.patient_id];don=json.loads(candidate.donors);rec=json.loads(candidate.recipients);W=json.loads(candidate.window_set);nodes=sorted(set(sum(don,[])));positions={n:np.array(v) for n,v in zip(nodes,[(0,0),(1,0),(1,1),(0,1)])};pairs=frame(Path(row.saved_state_root)/'00/all_pair_decisions.parquet');g=pairs[pairs.a.isin(nodes)&pairs.b.isin(nodes)];src=[]
    for a,b in itertools.combinations(nodes,2):
        z=g[(g.a==a)&(g.b==b)];cset=set(z.relation_code);isdon=sorted([a,b]) in [sorted(e) for e in don];isrec=sorted([a,b]) in [sorted(e) for e in rec];col=COLORS[0] if isrec else COLORS[2] if isdon else '#cccccc';p=np.array([positions[a],positions[b]]);ax.plot(p[:,0],p[:,1],color=col,lw=3 if isdon else 2,ls='--' if isrec else '-');src.append(dict(patient_id=candidate.patient_id,a=a,b=b,relations=json.dumps(sorted(map(int,cset))),P_windows=json.dumps(z[z.relation_code.eq(2)].window_ordinal.tolist()),role='receiver_rejected' if isrec else 'donor' if isdon else 'context'))
    for n,p in positions.items():ax.scatter(*p,s=450,color='#dfaa6e',zorder=3);ax.text(*p,str(n),ha='center',va='center',zorder=4,fontsize=8)
    ax.set_title(candidate.patient_id+'\nActual original relationships; receivers fail across-window zero rule');ax.set_xlim(-.2,1.2);ax.set_ylim(-.2,1.2);ax.set_aspect('equal');ax.axis('off');save(RUN/'tables/G4_ORIGINAL_REJECTED_GRAPH.tsv',src);figsave(fig,'G4_feasibility','tables/T4_REWIRE_FEASIBILITY.tsv; results/M3_REJECTION_COUNTS.tsv; tables/G4_ORIGINAL_REJECTED_GRAPH.tsv')
    # Source tables, complete per-patient cards, and range statements.
    masks=frame(RUN/'ledgers/M2_PRIMARY_SEED_METRICS.parquet');save(RUN/'tables/T1_SAMPLE_REUSE_COST.tsv',[dict(task='M1',screened=20,analyzed=20,logical_slots=80,saved_physical_states=80,saved_model_views=160,new_states=0,new_forwards=0),dict(task='M2_primary',screened=132,analyzed=101,logical_slots=1584,saved_physical_states=masks.mask_id.nunique(),saved_model_views=len(masks[['mask_id','model_identity']].drop_duplicates()),new_states=0,new_forwards=0),dict(task='M3',screened=20,analyzed=20,logical_slots=len(audit),saved_physical_states=20,saved_model_views=0,new_states=0,new_forwards=0)])
    cards=[]
    for pid in sorted(set(m1.patient_id)|set(m2.patient_id)):
        a=m1[m1.patient_id.eq(pid)];b=m2[m2.patient_id.eq(pid)];c=m3[m3.patient_id.eq(pid)]
        body=f'<h1>{html.escape(pid)}</h1><p>历史开发资料机制探索；模型、操作和逻辑种子分别保留。</p>'
        if len(a):
            body+='<h2>M1 同实例四状态</h2>'+a.to_html(index=False,float_format=lambda x:f'{x:.8g}')
            body+='<p>完整结构→原始计数/分母→变换→坐标账本见 <a href="../datasets/M1/'+pid+'/RAW_MEASUREMENTS.parquet">原始测量</a>、<a href="../datasets/M1/'+pid+'/COORDINATE_LEDGER.parquet">逐坐标贡献</a>。机制标签是非加性出现层次，不是唯一因果分摊。</p>'
            body+=mech[mech.patient_id.eq(pid)].to_html(index=False,float_format=lambda x:f'{x:.6g}')
        if len(b):body+='<h2>M2 目标与伴随贡献</h2><p>directed_disagreement 为患者内种子比例；mean_block_* 是先平均四块再分类的独立口径。K 分母≤1e-12保留NA。</p>'+b.to_html(index=False,float_format=lambda x:f'{x:.6g}')
        if len(c):body+='<h2>M3 可行性</h2>'+c.to_html(index=False)+'<p>没有合格重连；delta_eta和风险均未查询，NA不代表零效应。</p>'
        (RUN/'cards'/(pid+'.html')).write_text('<!doctype html><meta charset="utf-8"><style>body{font:14px sans-serif;max-width:1600px;margin:30px}table{border-collapse:collapse;font-size:11px}td,th{padding:5px;border:1px solid #ddd}</style>'+body);cards.append(dict(patient_id=pid,M1=bool(len(a)),M2=bool(len(b)),M3=bool(len(c)),path='cards/'+pid+'.html'))
    save('PATIENT_CARD_INDEX.tsv',cards);save('FIGURE_MANIFEST.tsv',FIGURES)
    range_summary=[]
    for model,g in ranges.groupby('model_identity'):
        s=g.groupby(['patient_id','state']).agg(baseline_outside=('baseline_outside','sum'),state_outside=('state_outside','sum'),newly_outside=('newly_outside','sum'));range_summary.append(dict(task='M1',model_identity=model,patients=20,baseline_outside_patients=s.reset_index().query('state=="00"').baseline_outside.gt(0).sum(),both_within_patient_states=int(((s.baseline_outside==0)&(s.state_outside==0)).sum()),range_interpretation='marginal range only; empty within-range effect estimate is NA'))
    for model,g in masks.groupby('model_identity'):range_summary.append(dict(task='M2',model_identity=model,patients=g.patient_id.nunique(),baseline_outside_patients=g[g.before_any_outside].patient_id.nunique(),both_within_patient_states=int(g[['mask_id','both_before_after_within_range']].drop_duplicates().both_before_after_within_range.sum()),range_interpretation='saved full consumed-input ranges; no clipping; empty subset effect is NA'))
    save(RUN/'RANGE_REPORT.tsv',range_summary)
    js(OUT/'SM5_COMPLETE.json',dict(status='completed',figure_groups=4,figure_files=len(FIGURES),patient_cards=len(cards),bootstrap_replicates=10000,bootstrap_seed=2026102301))
    say('SM5_COMPLETE',figures=len(FIGURES),patient_cards=len(cards))
if __name__=='__main__':main()
