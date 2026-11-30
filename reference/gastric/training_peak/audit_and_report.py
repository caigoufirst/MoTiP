"""Independent saved-model audit and complete reporting of registered procedures."""
import peak_experiment as e
from peak_experiment import np,pd,Path,ROOT
import time,os,ctypes,multiprocessing as mp
DATA=None

def audit_fold(slot):
    d=DATA;spec=d.splits[slot];out=ROOT/'folds'/e.original.folder(spec);tr=np.asarray(spec['train']);te=np.asarray(spec['test'])
    checks=dict(slot=slot,models=0,ensembles=0,bootstrap_members=0,legal_crossfits=0,clinical_crossfits=0,
        max_gradient=0.,max_ensemble_replay_error=0.,max_direct_Breslow_error=0.,selections=0)
    for p in out.rglob('node.json'):
        q=e.read(p);assert set(q['training_rows'])<=set(tr) and set(q['training_rows']).isdisjoint(q['validation_rows'])
    for p in out.rglob('peak_selection.json'):
        q=e.read(p);ids=q['candidate_order'];assert e.coarse.prior.candidate_summary(q['scores'],ids)==q['selected']
        seen=[]
        for cp in q['children']:
            child=e.read(cp);a=child['training_rows'];b=child['validation_rows'];seen+=b
            assert set(a).isdisjoint(b) and set(a)|set(b)==set(q['training_rows'])
        assert sorted(seen)==sorted(q['training_rows']);checks['selections']+=1
    for p in out.rglob('frozen_peak.pkl'):
        g=e.undump(p);q=e.read(p.parent/'node.json')
        e.density.frozen_check(d,g,np.asarray(q['training_rows']),np.asarray(q['validation_rows']),te);checks['legal_crossfits']+=1
    for p in out.rglob('clinical.pkl'):
        c=e.undump(p);t=c['base']['training_rows'];assert set(t)<=set(tr);seen=[]
        for q in c['cross']:
            assert set(q['train']).isdisjoint(q['validation']) and sorted(np.r_[q['train'],q['validation']])==sorted(t)
            # Original prepared clinical caches store memberships but predate
            # the optional position field. Derive and verify their positions.
            vp=np.asarray(q.get('validation_positions',np.flatnonzero(np.isin(t,q['validation']))))
            assert np.array_equal(np.asarray(t)[vp],q['validation'])
            seen.extend(vp)
        assert sorted(seen)==list(range(len(t)));checks['clinical_crossfits']+=1
    for p in out.rglob('*.pkl'):
        if p.parent.name!='models':continue
        b=e.undump(p)
        if 'configuration' not in b:continue
        t=b['training_rows'];assert set(t)<=set(tr) and set(t).isdisjoint(te)
        m=b['model'];gradient=float(abs(e.CoxObjective(b['training_features'],b['training_y'],m.penalty_,m.lam,b['offset_train'])(m.coef_)[1]).max())
        assert gradient<=2e-5;checks['max_gradient']=max(checks['max_gradient'],gradient);checks['models']+=1
    for p in out.rglob('average.pkl'):
        v=e.undump(p);assert v['n']==20 and len(v['replicates'])==20
        rng=np.random.default_rng(v['bootstrap_seed']);preds=[];rows=v['validation_rows']
        for q in v['replicates']:
            assert np.array_equal(rng.choice(v['training_rows'],size=len(v['training_rows']),replace=True),q['training_rows'])
            assert set(q['training_rows'])<=set(v['training_rows']) and set(q['training_rows']).isdisjoint(rows)
            b=e.undump(q['model_path']);assert np.array_equal(b['training_rows'],q['training_rows'])
            ss,eta=e.original.predict_bundle(d,b,rows);preds.append(ss)
            direct=e.metrics.direct_survival(b['training_eta'],eta,d.y[b['training_rows']],d.grid)
            err=float(np.max(abs(ss-direct)));assert err<1e-9
            checks['max_direct_Breslow_error']=max(checks['max_direct_Breslow_error'],err);checks['bootstrap_members']+=1
        error=float(np.max(abs(np.mean(preds,axis=0)-v['survival'][rows])));assert error<1e-10
        checks['max_ensemble_replay_error']=max(checks['max_ensemble_replay_error'],error);checks['ensembles']+=1
    choices=[];frames=[];baseline=e.old_outputs(d,spec);cols=[f'survival_{j}' for j in range(12)]
    for batch in ['A','B']:
        here=out/batch;f=pd.read_parquet(here/'predictions.parquet');frames.append(f)
        for name,ss in baseline.items():assert np.max(abs(ss-f[f.model==name].set_index('row_index').loc[te,cols].to_numpy()))<1e-12
        scores=pd.read_parquet(here/'inner_scores.parquet');selection=e.read(here/'selected_candidates.json')
        for name,ch in selection.items():
            proc=name.removesuffix('_ON');qq=scores[scores.procedure==proc].to_dict('records')
            if name=='T_CAL_SELECT':
                ms={ck:float(np.mean([x['IBS'] for x in qq if x['candidate']==ck])) for ck in ['off','intercept','slope']}
                best=min(ms.values());assert ch['candidate']==next(k for k in ms if ms[k]<=best+1e-10)
            else:
                if name.startswith('CT_WEAK_LOCAL'):ids=e.WEAK_IDS if name.endswith('_ON') else ['off']+e.WEAK_IDS
                elif '_PEAK_' in name:ids=e.density.CANDIDATES[1:] if name.endswith('_ON') else e.density.CANDIDATES
                else:ids=[str(w) for w in e.WEIGHTS]
                selected=e.coarse.prior.candidate_summary(qq,ids);assert selected['candidate']==ch['candidate']
                assert abs(selected['mean_C']-ch['mean_C'])<1e-12
            choices.append(dict(evaluation=spec['evaluation'],repeat=spec['repeat'],fold=spec['fold'],model=name,candidate=ch['candidate']))
        # Independently re-evaluate stored survival and fold censoring weights/secondary scores.
        for name,q in f.groupby('model'):
            q=q.set_index('row_index').loc[te];ss=q[cols].to_numpy();secondary=e.coarse.prior.base.secondary_rows(d.y[tr],d.y[te],ss,d.grid)
            for j in range(12):assert np.max(abs(secondary[j][2]-q[f'brier_{j}'].to_numpy()))<1e-12
            cw=e.coarse.prior.base.event_weights(d.y[tr],d.y[te],d.tau);assert np.array_equal(cw,q.Uno_event_weight.to_numpy())
            assert abs(e.coarse.prior.base.weighted_c(d.y[te],1-ss[:,-1],cw)-e.concordance_index_ipcw(d.y[tr],d.y[te],1-ss[:,-1],tau=d.tau)[0])<1e-12
    # Density additions: verify offsets, new blocks, gradient, training baseline, and predictions.
    for kind in ['T','CT']:
        for dk in ['GROUP','FAMILY']:
            for i in range(4):
                loc='outer' if i==3 else 'inner'+str(i);t=tr if i==3 else np.asarray(spec['inner'][i]['train']);v=te if i==3 else np.asarray(spec['inner'][i]['validation'])
                gpath=out/'peaks'/kind
                if i<3:gpath=gpath/'tuning'/str(i)
                g=e.undump(gpath/'frozen_peak.pkl');st=e.undump(out/'density_transforms'/loc/(dk+'.pkl'))
                assert np.array_equal(st['training_rows'],t);x=e.density.density_transform(d,st)
                for key,lam in zip(e.density.CANDIDATES[1:],e.density.LAMBDAS):
                    b=e.undump(out/'B/density'/kind/dk/loc/(key+'.pkl'));assert np.array_equal(b['training_rows'],t)
                    assert np.array_equal(b['offset_train'],g['train']) and np.max(abs(x[t]-b['training_features']))<1e-12
                    grad=float(abs(e.CoxObjective(x[t],d.y[t],np.ones(x.shape[1]),lam,g['train'])(b['model'].coef_)[1]).max())
                    assert grad<=2e-5;checks['max_gradient']=max(checks['max_gradient'],grad);checks['models']+=1
                    eta=b['model'].predict(x)+g['all'];ss=e.survival(b['baseline'],eta[v],d.grid)
                    direct=e.metrics.direct_survival(eta[t],eta[v],d.y[t],d.grid);err=float(np.max(abs(ss-direct)));assert err<1e-10
                    checks['max_direct_Breslow_error']=max(checks['max_direct_Breslow_error'],err)
    e.write(out/'audit.json',dict(status='passed',**checks))
    return dict(checks=checks,choices=choices)

def init_worker():
    i=mp.current_process()._identity[0]-1;os.sched_setaffinity(0,{48+i%8});ctypes.CDLL(None).prctl(41,1,0,0,0)

def audit():
    global DATA
    os.sched_setaffinity(0,{56});e.verify_registration();DATA=e.load_data();ctx=mp.get_context('fork')
    with ctx.Pool(8,initializer=init_worker) as pool:
        results=[]
        for result in pool.imap_unordered(audit_fold,range(30)):
            results.append(result);print('audited',result['checks']['slot'],flush=True)
    ch=pd.DataFrame([v for r in results for v in r['choices']]);ch.to_csv(ROOT/'results/selected_candidates.tsv',sep='\t',index=False)
    ch.groupby(['evaluation','model','candidate']).size().rename('folds').to_csv(ROOT/'results/selection_counts.tsv',sep='\t')
    frames=[pd.read_parquet(ROOT/'results'/b/'OOF_predictions.parquet') for b in ['A','B']]
    pred=pd.concat(frames,ignore_index=True).drop_duplicates(['evaluation','repeat','row_index','model'])
    pred.to_parquet(ROOT/'results/OOF_predictions.parquet',index=False)
    e.metrics.comparisons=e.comparisons
    for ev in ['development','source']:e.metrics.aggregate(DATA,pred[pred.evaluation==ev],ROOT/'results'/ev,grouped=ev=='source')
    e.write(ROOT/'results/audit.json',dict(status='passed',UTC=e.original.now(),folds=[r['checks'] for r in results],
        peak_replay_exact=True,original_code_unchanged=True,bootstrap_patient_isolation=True,original_baselines_retained=True,
        formal_adoption=False,strict_validation=False))
    manifest={str(p.relative_to(ROOT)):e.sha(p) for p in sorted((ROOT/'folds').rglob('*')) if p.is_file()}
    e.write(ROOT/'results/artifact_manifest.json',manifest);report()

def report():
    root=ROOT/'results';dev=pd.read_csv(root/'development/performance.tsv',sep='\t').set_index('model');src=pd.read_csv(root/'source/performance.tsv',sep='\t').set_index('model')
    dp=pd.read_csv(root/'development/paired_deltas.tsv',sep='\t').set_index('comparison');sp=pd.read_csv(root/'source/paired_deltas.tsv',sep='\t').set_index('comparison')
    decisions=[];rows=[]
    for n in dev.index:
        if n in e.BASE_NAMES:continue
        kind='CT' if n.startswith('CT_') else 'T';checks=[]
        for ref in [e.REF[kind],e.PEAK[kind]]:
            a=dp.loc[n+'-'+ref];b=sp.loc[n+'-'+ref]
            cal=all(t.loc[n,m]<=t.loc[ref,m]+1e-12 for t in [dev,src] for m in ['Brier_730','IBS'])
            stable=bool(a.CI_low>0 and b.CI_low>0 and a.positive_repeats>=4 and cal)
            q=dict(model=n,reference=ref,patient_delta_C=float(a.delta_C),patient_CI_low=float(a.CI_low),patient_CI_high=float(a.CI_high),
                positive_repeats=int(a.positive_repeats),source_delta_C=float(b.delta_C),source_CI_low=float(b.CI_low),source_CI_high=float(b.CI_high),
                calibration_nonworse=cal,stable_increment=stable);decisions.append(q);checks.append(q)
        oldgate=None
        if kind=='CT':oldgate=all(dp.loc[n+'-'+r,'delta_C']>=.01 and dp.loc[n+'-'+r,'CI_low']>0 and dp.loc[n+'-'+r,'positive_repeats']>=3 for r in ['P0','M1_OFFSET'])
        rows.append(dict(model=n,patient_C=float(dev.loc[n,'C']),source_C=float(src.loc[n,'C']),
            versus_peak_CI=[checks[1]['patient_CI_low'],checks[1]['patient_CI_high']],stable_vs_ref=checks[0]['stable_increment'],
            stable_vs_peak=checks[1]['stable_increment'],original_fusion_gate=None if oldgate is None else bool(oldgate)))
    e.write(root/'adoption_decision.json',dict(retained_baselines=e.REF,comparisons=decisions,procedures=rows,formal_adoption=False,strict_validation=False))
    lines=['# 组织高点四步优化：完整结果','',
        '两批均完成原25个患者外折和5个来源外折；每批单独计算C-index。所有候选在查看新外层结果前登记，历史基线与高点直接复用。', '',
        '| 流程 | 患者 C730 | 来源 C730 | 患者 Brier730 | 患者 IBS | 来源 Brier730 | 来源 IBS |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in dev.index:
        sc=[f'{src.loc[n,k]:.6f}' if n in src.index else '—' for k in ['C','Brier_730','IBS']]
        lines.append(f'| {n} | {dev.loc[n,"C"]:.6f} | {sc[0]} | {dev.loc[n,"Brier_730"]:.6f} | {dev.loc[n,"IBS"]:.6f} | {sc[1]} | {sc[2]} |')
    lines+=['','| 新流程 | 参照 | 患者 ΔC | 95%配对区间 | 正增益重复 | 来源 ΔC | 来源95%配对区间 | 稳定增益门 |',
        '|---|---|---:|---|---:|---:|---|---|']
    for q in decisions:
        lines.append(f'| {q["model"]} | {q["reference"]} | {q["patient_delta_C"]:+.6f} | [{q["patient_CI_low"]:+.6f}, {q["patient_CI_high"]:+.6f}] | {q["positive_repeats"]}/5 | {q["source_delta_C"]:+.6f} | [{q["source_CI_low"]:+.6f}, {q["source_CI_high"]:+.6f}] | {"通过" if q["stable_increment"] else "未通过"} |')
    lines+=['','BAG=训练内原规则选参后的20次患者bootstrap完整重拟合平均；BLEND=与保留基线按内层选择权重混合；CAL=仅基线风险或向斜率1收缩的校准；WEAK_LOCAL=全局λ=.003加局部绝对强收缩；PEAK_GROUP/FAMILY=在原高点offset上独立追加次数密度。ON为强制启用消融。',
        '', 'C计算：每次重复合并5折患者OOF后算Uno C730，再平均5次；不是25个折C的简单平均。删失权重来自相应外折训练集。2000次配对患者bootstrap在5次重复共享同一患者权重，来源按TSS整组抽样。',
        '', '稳定门要求患者和来源ΔC区间下限均大于0、至少4/5重复改善、两套评估的Brier与IBS都不变差。旧融合开发门另见adoption_decision.json。临床融合的旧门通过不等于相对当前基线或高点有稳定额外增益。',
        '', '同一队列多轮开发且上游表示共享P356；区间没有覆盖历史模型搜索和全流程重训的不确定性。本轮不自动替换保留基线，formal_adoption=false，strict_validation=false。',
        '', '模型解释见 INTERPRETATION.md；所有折选择见 results/selected_candidates.tsv；每批指标见 results/A 和 results/B；完整审计见 results/audit.json。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    e.write(ROOT/'FINAL_STATUS.json',dict(status='complete',UTC=e.original.now(),outer_folds=60,batches=2,audit_status='passed',
        report=ROOT/'RESULTS.md',interpretation=ROOT/'INTERPRETATION.md',formal_adoption=False))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':audit()
