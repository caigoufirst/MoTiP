"""Audit saved density fits and report every predeclared comparison."""
import density_experiment as d
from density_experiment import np,pd,Path

def preflight():
    data=d.load_data();spec=data.splits[0];tr=np.array(spec['train']);te=np.array(spec['test']);checks={}
    for kind in d.KINDS:
        state,x=d.density_bank(data,tr,kind,d.ROOT/'provenance/preflight/transforms')
        raw=d.density_raw(data,kind,state['ids']);groups=data.root_gg if kind=='GROUP' else data.coarse_gg[state['ids']]
        changed=raw.copy();changed[te]=123.456
        st2,x2=d.pca_fit(changed,tr,groups,2,dict(density_kind=kind,ids=state['ids']))
        assert np.array_equal(state['positions'],st2['positions'])
        assert np.array_equal(state['mean'],st2['mean']) and np.array_equal(state['scale'],st2['scale'])
        assert np.allclose(x[tr],x2[tr],rtol=0,atol=1e-12)
        checks[kind]=dict(factors=x.shape[1],heldout_feature_perturbation_training_unchanged=True,
            transformation_replay_error=float(abs(d.density_transform(data,state)-x).max()))
    for s in data.splits:
        tr=np.array(s['train']);te=np.array(s['test']);assert set(tr).isdisjoint(te)
        if s['evaluation']=='source':assert set(data.sites[tr]).isdisjoint(data.sites[te])
        val=[]
        for q in s['inner']:
            a=np.array(q['train']);b=np.array(q['validation']);assert set(a).isdisjoint(b) and set(a)|set(b)==set(tr)
            if s['evaluation']=='source':assert set(data.sites[a]).isdisjoint(data.sites[b])
            assert ((data.y['event'][b])&(data.y['time'][b]<data.tau)).any();val.extend(b)
        assert sorted(val)==sorted(tr)
    d.write(d.ROOT/'results/preflight.json',dict(status='passed',checks=checks,outer_and_first_inner_splits=30,UTC=d.original.now()))
    print('preflight passed',flush=True)

def audit():
    d.verify_registration();data=d.load_data();checks=dict(density_models=0,M0_nested_selections=0,M0_candidate_models=0,
        max_gradient=0.,max_prediction_error=0.,max_breslow_error=0.,OFF_selected=0)
    choices=[];artifacts={};allframes=[]
    for slot,spec in enumerate(data.splits):
        name=d.original.folder(spec);out=d.ROOT/'folds'/name;outertr=np.array(spec['train']);outerte=np.array(spec['test'])
        for p in (out/'backbones/T').rglob('backbone_selection.json'):
            r=d.read(p);tr=np.array(r['training_rows']);iv=np.array(r['validation_rows'])
            assert set(tr)<=set(outertr) and set(tr).isdisjoint(iv)
            assert d.coarse.prior.candidate_summary(r['scores'],d.COARSE_IDS)==r['selected']
            seen=[]
            for q in r['splits']:
                qt=np.array(q['train']);qv=np.array(q['validation']);seen.extend(qv)
                assert set(qt).isdisjoint(qv) and set(qt)|set(qv)==set(tr)
                here=Path(q['context']);st=d.undump(here/'transforms/coarse.pkl');assert np.array_equal(st['training_rows'],qt)
                for k in d.COARSE_IDS:
                    b=d.undump(here/'models'/(k+'.pkl'));assert np.array_equal(b['training_rows'],qt)
                    assert b['model'].gradient_inf_<=2e-5;checks['M0_candidate_models']+=1
            assert sorted(seen)==sorted(tr);checks['M0_nested_selections']+=1
        for kind in d.KINDS:
            bout=out/kind;pred=pd.read_parquet(bout/'predictions.parquet');allframes.append(pred)
            scores=pd.read_parquet(bout/'inner_scores.parquet');selected=d.read(bout/'selected_candidates.json')
            cached={b:[d.undump((out/'backbones/T' if b=='T' else d.OLD/'folds/B'/name)/'tuning'/str(i)/'frozen_backbone.pkl') for i in range(3)]
                +[d.undump((out/'backbones/T' if b=='T' else d.OLD/'folds/B'/name)/'frozen_backbone.pkl')] for b in d.BACKBONES}
            survs={}
            for i in range(4):
                tr=np.array(spec['inner'][i]['train']) if i<3 else outertr
                val=np.array(spec['inner'][i]['validation']) if i<3 else outerte
                loc='inner'+str(i) if i<3 else 'outer'
                st=d.undump(out/'transforms'/loc/(kind+'.pkl'));assert np.array_equal(st['training_rows'],tr)
                x=d.density_transform(data,st);assert np.allclose(x[tr].std(0),1,rtol=1e-7,atol=1e-9)
                for bname in d.BACKBONES:
                    g=cached[bname][i]
                    for key,lam in zip(d.CANDIDATES[1:],d.LAMBDAS):
                        b=d.undump(bout/'models'/bname/loc/(key+'.pkl'))
                        assert np.array_equal(b['training_rows'],tr) and np.array_equal(b['validation_rows'],val)
                        assert np.array_equal(b['offset_train'],g['train']) and b['coefficient']==1.
                        assert np.allclose(x[tr],b['training_features'],rtol=0,atol=1e-12)
                        grad=float(abs(d.CoxObjective(x[tr],data.y[tr],np.ones(x.shape[1]),lam,g['train'])(b['model'].coef_)[1]).max())
                        assert grad<=2e-5;checks['max_gradient']=max(checks['max_gradient'],grad)
                        eta=b['model'].predict(x)+g['all'];assert np.allclose(eta[tr],b['training_eta'],rtol=0,atol=1e-12)
                        s=d.survival(b['baseline'],eta[val],data.grid)
                        independent=d.metrics.direct_survival(eta[tr],eta[val],data.y[tr],data.grid)
                        error=float(abs(s-independent).max());assert error<1e-10
                        checks['max_breslow_error']=max(checks['max_breslow_error'],error);checks['density_models']+=1
                        if i<3:
                            c=float(d.concordance_index_ipcw(data.y[tr],data.y[val],1-s[:,-1],tau=data.tau)[0])
                            saved=scores[(scores.backbone==bname)&(scores.inner==i)&(scores.candidate==key)].C.item()
                            assert abs(c-saved)<1e-12
                        else:survs[bname,key]=s
            for n,choice in selected.items():
                bname=n.split('_')[0];ref=d.BACKBONES[bname];ids=d.CANDIDATES[1:] if n.endswith('_ON') else d.CANDIDATES
                assert d.coarse.prior.candidate_summary(scores[scores.backbone==bname].to_dict('records'),ids)==choice
                pp=pred[pred.model==n].set_index('row_index').loc[outerte,[f'survival_{j}' for j in range(12)]].to_numpy()
                if choice['candidate']=='off':
                    expected=pred[pred.model==ref].set_index('row_index').loc[outerte,[f'survival_{j}' for j in range(12)]].to_numpy()
                    assert np.array_equal(pp,expected);checks['OFF_selected']+=1
                else:expected=survs[bname,choice['candidate']]
                error=float(abs(pp-expected).max());assert error<1e-10;checks['max_prediction_error']=max(checks['max_prediction_error'],error)
                choices.append(dict(evaluation=spec['evaluation'],repeat=spec['repeat'],fold=spec['fold'],model=n,
                    candidate=choice['candidate'],inner_mean_C=choice['mean_C']))
    # Exact baseline OOF reuse across both experiments, including IPCW/Brier columns.
    pred=pd.concat(allframes,ignore_index=True).drop_duplicates(['evaluation','repeat','row_index','model'])
    assert len(pred)==345*6*11
    pred.to_parquet(d.ROOT/'results/OOF_predictions.parquet',index=False)
    ch=pd.DataFrame(choices);ch.to_csv(d.ROOT/'results/selected_candidates.tsv',sep='\t',index=False)
    ch.groupby(['evaluation','model','candidate']).size().rename('folds').to_csv(d.ROOT/'results/selection_counts.tsv',sep='\t')
    for ev in ['development','source']:
        d.metrics.comparisons=d.comparisons
        d.metrics.aggregate(data,pred[pred.evaluation==ev],d.ROOT/'results'/ev,grouped=ev=='source')
    for p in sorted((d.ROOT/'folds').rglob('*')):
        if p.is_file():artifacts[str(p.relative_to(d.ROOT))]=d.sha(p)
    d.write(d.ROOT/'results/artifact_manifest.json',artifacts)
    d.write(d.ROOT/'results/audit.json',dict(status='passed',UTC=d.original.now(),**checks,artifacts=len(artifacts),
        inherited_baseline_code_unchanged=True,outer_baselines_reused=True,patient_source_isolation=True,
        full_legacy_audit_reference=str(d.OLD/'results/delivery_verification.json')))
    print(checks,flush=True)
    report()

def report():
    root=d.ROOT/'results';dev=pd.read_csv(root/'development/performance.tsv',sep='\t').set_index('model')
    src=pd.read_csv(root/'source/performance.tsv',sep='\t').set_index('model')
    dp=pd.read_csv(root/'development/paired_deltas.tsv',sep='\t').set_index('comparison')
    sp=pd.read_csv(root/'source/paired_deltas.tsv',sep='\t').set_index('comparison')
    selection=pd.read_csv(root/'selected_candidates.tsv',sep='\t');decisions=[]
    lines=['# 组织基线追加密度：完整结果','',
        '两批均完成原25个患者外折和5个来源外折。两个原基线直接复用，未覆盖；新块独立收缩。以下全部是预设流程，ON为强制开启的消融，非ON允许内层选择OFF。', '',
        '| 流程 | 患者 C | ΔC 对各自基线 | 95%配对区间 | 正增益重复 | 来源 C | 来源 ΔC | 稳定门 |',
        '|---|---:|---:|---|---:|---:|---:|---|']
    for b,ref in d.BACKBONES.items():
        lines.append(f'| {ref}（冻结） | {dev.loc[ref,"C"]:.6f} | — | — | — | {src.loc[ref,"C"]:.6f} | — | 参照 |')
        for kind in d.KINDS:
            for suffix in ['', '_ON']:
                n=b+'_'+kind+suffix;a=dp.loc[n+'-'+ref];s=sp.loc[n+'-'+ref]
                cal=all(table.loc[n,m]<=table.loc[ref,m]+1e-12 for table in [dev,src] for m in ['Brier_730','IBS'])
                passed=bool(a.CI_low>0 and s.CI_low>0 and a.positive_repeats>=4 and cal)
                decisions.append(dict(model=n,reference=ref,patient_delta_C=a.delta_C,patient_CI_low=a.CI_low,patient_CI_high=a.CI_high,
                    source_delta_C=s.delta_C,source_CI_low=s.CI_low,source_CI_high=s.CI_high,positive_repeats=int(a.positive_repeats),
                    calibration_noninferior=cal,stable_increment=passed,formal_adoption=False))
                lines.append(f'| {n} | {dev.loc[n,"C"]:.6f} | {a.delta_C:+.6f} | [{a.CI_low:+.6f}, {a.CI_high:+.6f}] | {int(a.positive_repeats)}/5 | {src.loc[n,"C"]:.6f} | {s.delta_C:+.6f} | {"通过" if passed else "未通过"} |')
    lines += ['', 'GROUP为根组总次数密度；FAMILY为粗家族次数密度。所有密度单位为次数/mm²，log1p后按9个view×shape各取2个训练内PCA因子。T接原M0_COARSE_ONLY；CT接原M1_AREA_ON。', '',
        '| 流程 | 患者 Brier730 | 患者 IBS | 来源 Brier730 | 来源 IBS | 患者 OFF折/25 | 来源 OFF折/5 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in [*d.BASE_NAMES]+[x['model'] for x in decisions]:
        off=[len(selection[(selection.model==n)&(selection.evaluation==ev)&(selection.candidate=='off')]) for ev in ['development','source']]
        lines.append(f'| {n} | {dev.loc[n,"Brier_730"]:.6f} | {dev.loc[n,"IBS"]:.6f} | {src.loc[n,"Brier_730"]:.6f} | {src.loc[n,"IBS"]:.6f} | {off[0] if n not in d.BASE_NAMES else "—"} | {off[1] if n not in d.BASE_NAMES else "—"} |')
    lines += ['', 'C计算沿用原方案：730天Uno C；每次重复合并5折患者OOF计算，再平均5次。区间为2000次配对患者bootstrap，来源按TSS整组抽样；患者权重跨重复共享。Brier/IBS使用外折训练集的删失分布。', '',
        '稳定增益要求患者和来源ΔC区间下限都大于0、至少4/5次患者重复改善、患者和来源Brier/IBS均不变差。保留所有预设负结果，不按本轮外层最高C继续调参。', '',
        '限制：此队列多轮用于开发，组织表示共享P356；配对区间没有覆盖历史搜索与全流程重训不确定性。formal_adoption=false，strict_validation=false。本结果不自动替换原基线，也不证明细胞密度融合会有相同效果。', '',
        '审计见 results/audit.json；逐重复指标、来源配对区间及全部消融比较见 results/development 与 results/source；模型选择见 results/selected_candidates.tsv。']
    (d.ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    d.write(root/'adoption_decision.json',dict(retained_baselines=d.BACKBONES,decisions=decisions,
        default_action='retain original baselines; no automatic adoption',formal_adoption=False,strict_validation=False))
    d.write(d.ROOT/'FINAL_STATUS.json',dict(status='complete',UTC=d.original.now(),batches=2,outer_folds=60,
        audit_status='passed',report=str(d.ROOT/'RESULTS.md'),formal_adoption=False))

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='preflight':preflight()
    else:audit()
