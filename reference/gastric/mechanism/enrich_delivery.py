"""Make each saved result interpretable and each frozen transform reviewable."""
from common import *
from sm1 import effective_parts,numeric
def main():
    pats=frame(RUN/'protocol/PATIENTS_OPT4.tsv');first=pats.iloc[0].patient_id;models=frame(RUN/'protocol/MODEL_REFERENCES.tsv');lineage=frame(OUT/'FEATURE_LINEAGE.parquet');standard=[];artifacts=[]
    for r in models.head(2).itertuples():
        b=load(r.path);st=b['state'];dest=RUN/'datasets/frozen_transforms';dest.mkdir(exist_ok=True);tag=r.model_identity.replace('/','_')
        np.savez_compressed(dest/(tag+'_AP.npz'),beta=b['beta'],keep=st['keep'],mean=st['mean'],scale=st['scale'])
        for k,j in enumerate(st['keep']):standard.append(dict(model_identity=r.model_identity,coordinate=st['raw_columns'][j],frozen_mean=st['mean'][k],frozen_scale=st['scale'][k],standardized_coefficient=b['beta'][k],generator_multiplier=1.))
        for bank,t,weights,mult,path in effective_parts(b['bone_path']):
            L=np.zeros((len(t['positions']),len(t['factor_groups'])));start=0
            for bb in t['blocks']:
                n=bb['loadings'].shape[1];L[np.ix_(bb['positions'],range(start,start+n))]=bb['loadings'];start+=n
            np.savez_compressed(dest/(tag+'_'+bank+'_PCA.npz'),loadings=L,raw_positions=t['positions'],family_ids=t['ids'],mean=t['mean'],scale=t['scale'],backprojected_coefficient=weights,generator_multiplier=mult)
            pred=load(Path(pats.iloc[0].saved_state_root)/'00'/('prediction_'+tag+'.pkl'));p=next(x for x in pred['bone']['parts'] if x['bank']==bank);lin=lineage[(lineage.model_identity==r.model_identity)&lineage.coordinate.str.startswith(bank+':')];rawpos={int(k):j for j,k in enumerate(t['positions'])}
            for row in lin.itertuples():
                nm=row.coordinate.split(':',1)[1];ids=list(map(int,t['ids']));nf=len(ids)
                if bank=='area':rawindex=ids.index(int(nm.split('_')[-1]))
                elif nm.startswith('coverage_'):rawindex=ids.index(int(nm.split('_')[-1]))
                elif nm.startswith('concentration_'):rawindex=nf+ids.index(int(nm.split('_')[-1]))
                elif nm.startswith('valid_'):rawindex=2*nf+int(nm.split('_')[-1])
                else:rawindex=2*nf+180+int(nm.split('_')[-1])
                j=rawpos[rawindex];standard.append(dict(model_identity=r.model_identity,coordinate=row.coordinate,frozen_mean=t['mean'][j],frozen_scale=t['scale'][j],standardized_coefficient=weights[j],generator_multiplier=mult))
    lineage=lineage.merge(pd.DataFrame(standard),on=['model_identity','coordinate'],validate='one_to_one');assert lineage.frozen_scale.notna().all();save('FEATURE_LINEAGE.parquet',lineage)
    # Explicit four blocks include a numeric zero for the T model's absent local bank.
    block=frame(OUT/'M1_BLOCK_LEDGER.tsv')
    for pid,g in block.groupby('patient_id'):save(RUN/'datasets/M1'/pid/'BLOCK_LEDGER.tsv',g)
    # Both aggregation conventions are materialized separately.
    seed=frame(RUN/'ledgers/M2_PRIMARY_SEED_METRICS.parquet');rows=[]
    for keys,g in seed.groupby(['slot','operation_id','model_identity']):
        for a in ['negative','near_zero','positive']:
            for b in ['negative','near_zero','positive']:
                p=g.assign(flag=(g.target_direction==a)&(g.total_direction==b)).groupby('patient_id').flag.mean();rows.append(dict(slot=keys[0],operation_id=keys[1],model_identity=keys[2],target_direction=a,total_direction=b,patient_equal_seed_proportion=p.mean(),patients=len(p),logical_seeds=len(g)))
    save('M2_SEED_DIRECTION_MATRIX.tsv',rows)
    patient=frame(RUN/'tables/T3_CONTRIBUTION_CANCELLATION.tsv');save('M2_PATIENT_MEAN_BLOCK_DIRECTION_MATRIX.tsv',patient.groupby(['slot','operation_id','model_identity','mean_block_target_direction','mean_block_total_direction'],as_index=False).agg(patients=('patient_id','nunique')))
    # Concrete, individual explanations are inserted into each existing card.
    m1=frame(RUN/'tables/T2_FOUR_STATE_MECHANISM.tsv');m3=frame(RUN/'tables/T4_REWIRE_FEASIBILITY.tsv')
    for r in frame(OUT/'PATIENT_CARD_INDEX.tsv').itertuples():
        content=[]
        for row in m1[m1.patient_id==r.patient_id].itertuples():
            b=block[(block.patient_id==r.patient_id)&(block.model_identity==row.model_identity)].sort_values('I_component',key=abs,ascending=False);top=b.iloc[0]
            content.append(f'{row.model_identity}：E_CC={row.E_CC:.7g}，E_CP={row.E_CP:.7g}，I_eta={row.I_eta:.7g}。原始跨线={row.raw_sign_reversal}，两侧均离开近零带={row.reversal_outside_near_zero}。绝对值最大的四块净贡献为{top.block}（{top.I_component:.7g}），这是模型内记账，不是单一motif的因果效应。')
        for row in patient[patient.patient_id==r.patient_id].itertuples():content.append(f'{row.operation_id} / {row.model_identity}：{row.logical_seeds}个逻辑种子复用{row.unique_masks}个物理掩膜；平均目标贡献{row.mean_target_block:.7g}，完整响应{row.d_total:.7g}，正向总量{row.positive_total:.7g}，负向总量{row.negative_total:.7g}；有向不一致种子比例{row.directed_disagreement:.3%}，K有效种子{row.K_valid_seeds}。')
        for row in m3[m3.patient_id==r.patient_id].itertuples():content.append(f'M3：审计{row.symbolic_checks}个候选，拒绝原因{row.failure_counts}；没有候选进入实际G2测量，风险响应NA。')
        text='\n'.join(content);(RUN/'cards'/(r.patient_id+'.txt')).write_text(text+'\n')
        import html
        p=RUN/r.path;s=p.read_text();marker='</h1>';at=s.index(marker)+len(marker);s=s[:at]+'<section><h2>本患者解释</h2>'+''.join('<p>'+html.escape(x)+'</p>' for x in content)+'</section>'+s[at:];p.write_text(s)
    # An actual raw-count -> transformed-coordinate -> response path for the fixed first patient.
    from sm5 import plt,figsave,FIGURES
    co=frame(RUN/'datasets/M1'/first/'COORDINATE_LEDGER.parquet');raw=frame(RUN/'datasets/M1'/first/'RAW_MEASUREMENTS.parquet');target=co[(co.model_identity==CFG['M1']['models'][0])&(co.block=='target_block')];names=['PCC','PCP','PPP','0CC','0CP','0PP'];qcounts=[raw[(raw.measurement=='type_counts')&(raw.coordinate==str(numeric('S02.S02.S19|'+name)))].Q_r.iloc[0] if len(raw[(raw.measurement=='type_counts')&(raw.coordinate==str(numeric('S02.S02.S19|'+name)))]) else 0 for name in names]
    fig,ax=plt.subplots(1,3,figsize=(13,4));ax[0].bar(names,qcounts,color='#287e8e');ax[0].set_title('Raw six-type Q counts');ax[1].bar(range(len(target)),target.Q_x,color='#8073ac');ax[1].set_title('Actual transformed target Q_x');ax[2].bar(range(len(target)),target.I_component,color='#b45a33');ax[2].set_title('Frozen coefficient × Q_x')
    for a in ax:a.axhline(0,color='gray',lw=.5)
    for a in ax[1:]:a.set_xticks(range(len(target)),target.coordinate,rotation=75,fontsize=7)
    fig.suptitle(first+' · fixed first original case · CT/slot25');figsave(fig,'G1_structure_transform_path','datasets/M1/'+first+'/RAW_MEASUREMENTS.parquet; COORDINATE_LEDGER.parquet');existing=frame(OUT/'FIGURE_MANIFEST.tsv');save('FIGURE_MANIFEST.tsv',pd.concat([existing,pd.DataFrame(FIGURES)]));s=read(OUT/'SM5_COMPLETE.json');s['figure_files']=len(existing)+len(FIGURES);js(OUT/'SM5_COMPLETE.json',s)
    readme='SM1 手动复跑说明\n\n冻结Python：/data/yixuandai/project/envs/contextmotifsurv-v16-3p-v1/bin/python\n\n复跑（必须显式指定新目录运行；不会修改历史运行）：\n'+str(Path(sys.executable))+' '+str(RUN/'code/reproduce.py')+' --new-run\n\n代码自动按SM0→SM1（含保存局部统计追溯）→SM2→SM3→SM4→SM5→SM6执行。相同绑定资产应复现零合格M3候选；SM4在查询锁为空时关闭实际测量/风险门。复跑程序不会扩展患者、候选或模型。\n独立复查现有产物：\n'+str(Path(sys.executable))+' '+str(RUN/'code/validate_saved.py')+'\n\n输入依赖：MIGRATION_INPUT_MANIFEST.tsv（绝对路径、大小、SHA256）；模型依赖：locks/MODEL_LOCK.tsv；变换公式：results/FEATURE_LINEAGE.parquet；PCA/标准化数组：datasets/frozen_transforms。\n迁移时保持输入目录布局或映射这些只读路径。所有必要输入均须哈希一致；不能以替代资产继续。code/source_*.py为只读来源快照，不是直接运行入口。\n源表和Parquet均保留全精度浮点。TSV的NA为缺失，不代表零；state 00/10/01/11必须按字符串读取。\n图分四组，附各自源表；完整实例转化含identity_retained、many-to-many歧义、消失/新生记录。逐患者卡另存HTML/TXT。\n统计：患者等权、10000次描述性bootstrap、固定种子2026102301。所有结果为历史开发资料机制探索，非外部验证。\n'
    (RUN/'REPRODUCE.txt').write_text(readme)
    # Record plotting-only repair; no science computation or query was repeated.
    history=read(RUN/'audit/ENGINEERING_FAILURE_HISTORY.json') if (RUN/'audit/ENGINEERING_FAILURE_HISTORY.json').exists() else {'issues':[]}
    if not any(i.get('stage')=='SM5' for i in history['issues']):history['issues'].append(dict(stage='SM5',reason='T frozen model has no local bank; plotting expected four present columns',fix='Explicit numeric zero for structurally absent T local block',scientific_queries_repeated=0))
    js(RUN/'audit/ENGINEERING_FAILURE_HISTORY.json',history);save(RUN/'CODE_MANIFEST.tsv',[dict(path=str(p.relative_to(RUN)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted((RUN/'code').glob('*')) if p.is_file()]);js(RUN/'DEPENDENCIES.json',dict(python=sys.executable,numpy=np.__version__,pandas=pd.__version__,pyarrow=pa.__version__,numeric_threads=1,max_workers=2))
    say('DELIVERY_ENRICHED',lineage=len(lineage))
if __name__=='__main__':main()
