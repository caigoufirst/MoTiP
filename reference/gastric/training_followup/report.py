"""Report every prespecified procedure and keep failed hypotheses visible."""
import followup as f
from followup import np, pd, ROOT, e


def gate(dev,src,dd,ds,model,ref):
    a,b=dev.loc[model],dev.loc[ref]; c,d=src.loc[model],src.loc[ref]
    x=dd.loc[model+'-'+ref]; y=ds.loc[model+'-'+ref]
    checks=dict(patient_CI_positive=bool(x.CI_low>0),source_CI_positive=bool(y.CI_low>0),
        repeats_at_least_4=bool(x.positive_repeats>=4),patient_Brier_noninferior=bool(a.Brier_730<=b.Brier_730+1e-12),
        patient_IBS_noninferior=bool(a.IBS<=b.IBS+1e-12),source_Brier_noninferior=bool(c.Brier_730<=d.Brier_730+1e-12),
        source_IBS_noninferior=bool(c.IBS<=d.IBS+1e-12))
    return dict(passed=all(checks.values()),checks=checks)


def batch_report(setting,batch):
    dest=ROOT/'results'/('seed'+str(setting))/batch
    dev=pd.read_csv(dest/'development/performance.tsv',sep='\t').set_index('model')
    src=pd.read_csv(dest/'source/performance.tsv',sep='\t').set_index('model')
    dd=pd.read_csv(dest/'development/paired_deltas.tsv',sep='\t').set_index('comparison')
    ds=pd.read_csv(dest/'source/paired_deltas.tsv',sep='\t').set_index('comparison')
    models=[m for m in dev.index if m not in f.BASE_NAMES and not m.endswith('_ORIGINAL')]
    lines=[f'# 组织高点延伸：内层设置{setting}，批次{batch}', '',
        '所有数值来自同一345人、25患者外折及5来源外折。主指标为每次合并OOF后计算的两年Uno C，再平均五次。', '',
        '| 流程 | 患者C | 来源C | 患者Brier730 | 患者IBS | 来源Brier730 | 来源IBS |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in [*f.ANCHORS.values(),*f.LATEST.values(),*models]:
        a,b=dev.loc[m],src.loc[m]
        lines.append(f'| {m} | {a.C:.6f} | {b.C:.6f} | {a.Brier_730:.6f} | {a.IBS:.6f} | {b.Brier_730:.6f} | {b.IBS:.6f} |')
    lines+=['','| 流程 | 参照 | 患者ΔC | 95%配对区间 | 正增益重复 | 来源ΔC | 95%来源配对区间 | 稳定增益门 |',
            '|---|---|---:|---|---:|---:|---|---|']
    decisions=[]
    for m in models:
        kind='CT' if m.startswith('CT_') else 'T'
        refs=[f.ANCHORS[kind],f.LATEST[kind],f.RETAINED[kind]]
        if kind+'_ORIGINAL' in dev.index:
            refs.append(kind+'_ORIGINAL')
        for ref in refs:
            a=dd.loc[m+'-'+ref]; b=ds.loc[m+'-'+ref]; g=gate(dev,src,dd,ds,m,ref)
            decisions.append(dict(model=m,reference=ref,**g))
            lines.append(f'| {m} | {ref} | {a.delta_C:+.6f} | [{a.CI_low:+.6f}, {a.CI_high:+.6f}] | {int(a.positive_repeats)}/5 | {b.delta_C:+.6f} | [{b.CI_low:+.6f}, {b.CI_high:+.6f}] | '+('通过' if g['passed'] else '未通过')+' |')
    lines+=['','A_SELECT为保留原候选后的完整选择流程；A_NEW为强制进入新弱正则范围的消融。B_TOP2为内层前两名生存曲线平均；B_NEAR为内层距最高C不超过.005的候选等权平均。',
        '', '每个新内层设置只改变训练集内的三折划分，外层患者/来源成员和外层全量拟合seed不变。ORIGINAL为该设置下原候选流程的重新选参，历史模型名为固定旧OOF参照。',
        '', '2000次配对bootstrap条件于固定OOF；患者五次重复共享抽样权重，来源按TSS整组抽样。未校正历史多轮搜索，没有独立外部验证。formal_adoption=false，strict_validation=false。']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')
    f.write(dest/'stability_decisions.json',decisions)
    print('\n'.join(lines[:6+4+len(models)]),flush=True)
    for m in models:
        kind='CT' if m.startswith('CT_') else 'T'
        q=dd.loc[m+'-'+f.ANCHORS[kind]]
        print(m,'C',dev.loc[m,'C'],'delta',q.delta_C,'CI',[q.CI_low,q.CI_high],'repeat',q.positive_repeats,flush=True)


def consolidate():
    output=ROOT/'results/combined'; output.mkdir(parents=True,exist_ok=True)
    dirs=[ROOT/'results/seed0'/b for b in ['A','B']]
    frames=[pd.read_parquet(p/'OOF_predictions.parquet') for p in dirs]
    pred=pd.concat(frames,ignore_index=True).drop_duplicates(['evaluation','repeat','fold','row_index','model'])
    pred.to_parquet(output/'OOF_predictions.parquet',index=False)
    # The metrics for each model are already complete. Merge saved tables and
    # paired bootstrap vectors, without estimating a new post-hoc selector.
    for ev in ['development','source']:
        out=output/ev; out.mkdir(exist_ok=True)
        for fn,keys in [('performance.tsv',['model']),('by_repeat.tsv',['model','repeat']),
                        ('paired_deltas.tsv',['comparison']),('secondary.tsv',['model','repeat','time_days']),('calibration.tsv',['model','repeat','quintile'])]:
            a=pd.concat([pd.read_csv(p/ev/fn,sep='\t') for p in dirs],ignore_index=True).drop_duplicates(keys)
            a.to_csv(out/fn,sep='\t',index=False)
        boot={}
        for p in dirs:
            with np.load(p/ev/'paired_bootstrap.npz') as z:
                for k in z:
                    if k in boot:
                        assert np.array_equal(boot[k],z[k])
                    boot[k]=z[k]
        np.savez_compressed(out/'paired_bootstrap.npz',**boot)
    rows=[]
    for setting in [0,1,2]:
        base=output if setting==0 else ROOT/'results'/('seed'+str(setting))/'C'
        if not (base/'development/performance.tsv').exists():
            continue
        for ev in ['development','source']:
            a=pd.read_csv(base/ev/'performance.tsv',sep='\t').set_index('model')
            for m,q in a.iterrows():
                if m in f.BASE_NAMES:
                    continue
                kind='CT' if m.startswith('CT_') else 'T'
                rows.append(dict(setting=setting,evaluation=ev,model=m,C=q.C,
                    delta_anchor=q.C-a.loc[f.ANCHORS[kind],'C'],delta_latest=q.C-a.loc[f.LATEST[kind],'C'],
                    delta_matched_original=q.C-a.loc[kind+'_ORIGINAL','C'],Brier_730=q.Brier_730,IBS=q.IBS))
    pd.DataFrame(rows).to_csv(output/'inner_split_sensitivity.tsv',sep='\t',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':
    import sys
    f.pin(56)
    if sys.argv[1]=='batch':
        batch_report(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=='consolidate':
        consolidate()
