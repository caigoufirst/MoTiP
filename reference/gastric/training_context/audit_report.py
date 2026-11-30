"""Independent saved-artifact replay, registered decisions, and complete result report."""
from common import *
import backbones as bb
import context_features as cf
import importlib.util
from threadpoolctl import threadpool_info
DATA=None
_spec=importlib.util.spec_from_file_location('context_runner',ROOT/'experiment.py')
RUNNER=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(RUNNER)

def audit_fold(slot,batches=('A','B','C')):
    d=DATA;spec=d.splits[slot];tr=np.asarray(spec['train']);te=np.asarray(spec['test'])
    out=ROOT/'folds'/e.original.folder(spec);cols=[f'survival_{j}' for j in range(12)]
    ck=dict(slot=slot,nodes=0,selections=0,current_crossfits=0,raw_crossfits=0,clinical_crossfits=0,
        original_bundles=0,new_models=0,transforms=0,max_gradient=0.,max_prediction_error=0.,max_direct_Breslow_error=0.)
    if spec['evaluation']=='source':
        assert set(d.sites[tr]).isdisjoint(d.sites[te])
        for q in spec['inner']:assert set(d.sites[q['train']]).isdisjoint(d.sites[q['validation']])
    for p in out.rglob('node.json'):
        q=read(p);a=set(q['training_rows']);v=set(q['validation_rows'])
        assert a<=set(tr) and a.isdisjoint(v)
        if p.parent.name not in ['T','CT']:assert v<=set(tr)
        if p.parent.parent.name=='tuning':
            parent=read(p.parent.parent.parent/'node.json');assert a|v==set(parent['training_rows'])
        ck['nodes']+=1
    for fn in ['selection.json','raw_selection.json']:
        for p in out.rglob(fn):
            q=read(p)
            if q['scores']:
                assert e.coarse.prior.candidate_summary(q['scores'],q['candidate_order'])==q['selected']
            else:
                old=read(q['source'])
                expected=old.get('selected')
                if expected is None:expected=old['M0_REG_ON'] if fn=='raw_selection.json' else old[PEAK[read(p.parent/'node.json')['kind']]]
                assert q['selected']==expected
            ck['selections']+=1
    for p in out.rglob('current_frozen.pkl'):
        bb.verify_frozen(undump(p),te);ck['current_crossfits']+=1
    for p in out.rglob('raw_frozen.pkl'):
        g=undump(p);q=read(p.parent/'node.json')
        error=e.density.frozen_check(d,g,np.asarray(q['training_rows']),np.asarray(q['validation_rows']),te)
        assert error<1e-9;ck['raw_crossfits']+=1

    # Check every new historical-model fit; recursively validate dependencies of
    # reused selected bundles too. No fit is performed by this audit.
    visited={};clinical_seen=set()
    def bundle(path,expected=None):
        path=Path(path);b=undump(path);t=np.asarray(b['training_rows'])
        if expected is not None:assert np.array_equal(t,expected)
        assert set(t)<=set(tr) and set(t).isdisjoint(te)
        if str(path) in visited:return b
        visited[str(path)]=True;assert np.array_equal(b['training_y'],d.y[t])
        m=b['model'];gr=float(np.max(abs(e.CoxObjective(b['training_features'],b['training_y'],m.penalty_,m.lam,b['offset_train'])(m.coef_)[1])))
        assert gr<=2e-5;ck['max_gradient']=max(ck['max_gradient'],gr);ck['original_bundles']+=1
        here=Path(b['context'])
        for name in b['features'].get('banks',[]):assert np.array_equal(undump(here/'transforms'/(name+'.pkl'))['training_rows'],t)
        for key in b['features'].get('generators',[]):
            g=undump(here/'generators'/(key+'.pkl'));bundle(g['full_model_path'],t);seen=[]
            for q in g['cross']:
                a=np.asarray(q['training_rows']);v=np.asarray(q['validation_rows'])
                assert set(a).isdisjoint(v) and set(a)|set(v)==set(t);bundle(q['model_path'],a);seen.extend(v)
            assert sorted(seen)==sorted(t)
        if b['configuration']['scope']=='P0' and str(here) not in clinical_seen:
            c=undump(here/'clinical.pkl');assert np.array_equal(c['base']['training_rows'],t)
            seen=[]
            for q in c['cross']:
                assert set(q['train']).isdisjoint(q['validation']) and set(q['train'])|set(q['validation'])==set(t)
                seen.extend(q['validation'])
            assert sorted(seen)==sorted(t)
            assert np.array_equal(c['offset'],b['offset_train'])
            clinical_seen.add(str(here));ck['clinical_crossfits']+=1
        return b
    for p in out.rglob('*.pkl'):
        if p.parent.name=='models':bundle(p)
    for p in out.rglob('current_fit.pkl'):
        f=undump(p);t=f['training_rows'];b=undump(f['model_path'])
        if 'density_state' in f:
            st=undump(f['density_state']);x=e.density.density_transform(d,st);g=undump(f['offset_path'])
            assert np.array_equal(st['training_rows'],t) and np.array_equal(b['offset_train'],g['train'])
            eta=b['model'].predict(x)+g['all'];s=e.survival(b['baseline'],eta,d.grid)
            assert np.max(abs(b['training_features']-x[t]))<1e-12
            gr=float(np.max(abs(e.CoxObjective(x[t],d.y[t],b['model'].penalty_,b['model'].lam,g['train'])(b['model'].coef_)[1])))
            assert gr<=2e-5;ck['max_gradient']=max(ck['max_gradient'],gr)
        else:
            bundle(f['model_path'],t);s,eta=e.original.predict_bundle(d,b,np.arange(len(d.y)))
        err=float(np.max(abs(s-f['survival'])));assert err<1e-9
        assert np.max(abs(e.offset_values(b,eta,d.tau)-f['z']))<1e-9
        direct=e.metrics.direct_survival(eta[t],eta,d.y[t],d.grid);err2=float(np.max(abs(s-direct)));assert err2<1e-9
        ck['max_prediction_error']=max(ck['max_prediction_error'],err);ck['max_direct_Breslow_error']=max(ck['max_direct_Breslow_error'],err2)

    # Full refit of the outcome-free transformations from training rows, then
    # direct reproduction of each perturbation penalty and model prediction.
    feature_cache={};u_cache={}
    for p in sorted((out/'transforms').rglob('*.pkl')):
        saved=undump(p);st=saved['state'];t=st['training_rows'];assert set(t)<=set(tr)
        st2=cf.initial_state(d,t,st['kind']);st2['variant']=st['variant'];a=cf.raw(d,st2,st['variant'])
        groups=np.zeros(a.shape[1],int) if st['kind']=='CLR' else np.r_[d.coarse_gg[st['ids']],np.tile(d.root_gg,3)]
        st2,x=cf.pca(a,t,groups,12 if st['kind']=='CLR' else 2,st2)
        assert np.array_equal(st['ids'],st2['ids']) and np.array_equal(st['positions'],st2['positions'])
        assert np.max(abs(x-saved['scores']))<1e-10
        feature_cache[str(p)]=x
        if saved['instability'] is not None:
            u=np.zeros(x.shape[1]) if st['kind']=='CLR' else np.mean([np.mean((cf.transform(d,st,v)[t]-x[t])**2,axis=0) for v in PERTURB],axis=0)
            assert np.max(abs(u-saved['instability']))<1e-12;u_cache[str(p)]=u
        ck['transforms']+=1
    model_surv={}
    for kind in ['T','CT']:
        for loc in ['inner0','inner1','inner2','outer']:
            here=out/'backbones'/kind
            if loc!='outer':here=here/'tuning'/loc[-1]
            g=undump(here/'current_frozen.pkl');t=g['training_rows']
            for p in sorted((out/'additions'/kind/loc).glob('*.pkl')):
                b=undump(p);c=b['configuration'];assert np.array_equal(b['training_rows'],t)
                assert b['coefficient']==1 and np.array_equal(b['offset_train'],g['train']) and np.array_equal(b['offset_all'],g['all'])
                x=np.column_stack([feature_cache[r['path']][:,r['columns']] for r in b['feature_refs']])
                pen=np.concatenate([1+4*u_cache[r['path']][r['columns']]/(1+u_cache[r['path']][r['columns']])
                    if c['adaptive'] and Path(r['path']).name!='CLR_r500.pkl' else np.ones(len(r['columns'])) for r in b['feature_refs']])
                assert np.max(abs(pen-b['penalty']))<1e-12 and np.max(abs(x[t]-b['training_features']))<1e-12
                assert np.array_equal(b['training_y'],d.y[t])
                gr=float(np.max(abs(e.CoxObjective(x[t],d.y[t],pen,c['lam'],g['train'])(b['model'].coef_)[1])))
                assert gr<=2e-5;ck['max_gradient']=max(ck['max_gradient'],gr)
                eta=x@b['model'].coef_+g['all'];assert np.max(abs(eta-b['all_eta']))<1e-10
                v=b['validation_rows'];s=e.survival(b['baseline'],eta[v],d.grid)
                direct=e.metrics.direct_survival(eta[t],eta[v],d.y[t],d.grid);err=float(np.max(abs(s-direct)));assert err<1e-10
                ck['max_direct_Breslow_error']=max(ck['max_direct_Breslow_error'],err)
                ck['new_models']+=1;model_surv[(kind,loc,p.stem)]=s
    selections=[]
    old=RUNNER.reference_frame(spec)
    for batch in batches:
        target=out/batch;f=pd.read_parquet(target/'predictions.parquet');scores=pd.read_parquet(target/'inner_scores.parquet')
        choices=read(target/'selected_candidates.json');receipt=read(target/'complete.json')
        assert len(receipt['CPU'])==1 and receipt['CPU'][0] in range(48,56)
        assert all(q['num_threads']==1 for q in receipt['library_threads'])
        for kind in ['T','CT']:
            ss=scores[scores.kind==kind].to_dict('records')
            for score in ss:
                i=int(score['inner']);q=spec['inner'][i];key=score['candidate']
                s=undump(out/'backbones'/kind/'tuning'/str(i)/'current_fit.pkl')['survival'][q['validation']] if key=='off' else model_surv[kind,'inner'+str(i),key]
                direct=e.score(d,np.asarray(q['train']),np.asarray(q['validation']),s,key,i)
                for metric in ['C','Brier730','IBS']:assert abs(score[metric]-direct[metric])<1e-12
            for label,ids in RUNNER.FAMILIES[batch].items():
                for suffix,eligible in [('',ids),('_ON',ids[1:])]:
                    name=kind+'_'+label+suffix;choice=e.coarse.prior.candidate_summary(ss,eligible);assert choice==choices[name]
                    key=choice['candidate'];s=undump(out/'backbones'/kind/'current_fit.pkl')['survival'][te] if key=='off' else model_surv[kind,'outer',key]
                    recorded=f[f.model==name].set_index('row_index').loc[te,cols].to_numpy();assert np.max(abs(s-recorded))<1e-12
                    selections.append(dict(evaluation=spec['evaluation'],repeat=spec['repeat'],fold=spec['fold'],batch=batch,model=name,candidate=key,
                        configuration='OFF' if key=='off' else json.dumps(RUNNER.CONFIGS[key],sort_keys=True)))
        for name,q in old.groupby('model'):
            assert np.array_equal(q.set_index('row_index').loc[te,cols].to_numpy(),f[f.model==name].set_index('row_index').loc[te,cols].to_numpy())
        for name,q in f.groupby('model'):
            q=q.set_index('row_index').loc[te];s=q[cols].to_numpy()
            weights=e.coarse.prior.base.event_weights(d.y[tr],d.y[te],d.tau);assert np.array_equal(weights,q.Uno_event_weight)
            assert np.max(abs(q.risk_tau.to_numpy()-(1-s[:,-1])))<1e-12
            secondary=e.coarse.prior.base.secondary_rows(d.y[tr],d.y[te],s,d.grid)
            for j in range(12):assert np.max(abs(secondary[j][2]-q[f'brier_{j}'].to_numpy()))<1e-12
    name='audit.json' if len(batches)==3 else 'audit_'+'_'.join(batches)+'.json'
    write(out/name,dict(status='passed',**ck));return dict(checks=ck,selections=selections)

def init_worker():pin(48+(mp.current_process()._identity[0]-1)%8)

def audit():
    global DATA
    pin(56);verify_registration();RUNNER.lock_candidates();freeze=read(ROOT/'protocol/code_freeze.json')
    assert freeze['sources']=={p.name:sha(p) for p in sorted(ROOT.glob('*.py')) if p.name!='audit_report.py'}
    assert freeze['assets_sha256']==sha(ROOT/'inputs/asset_manifest.json') and freeze['candidates_sha256']==sha(ROOT/'protocol/candidates.json')
    manifest=read(ROOT/'inputs/asset_manifest.json')
    for p,h in manifest['files'].items():assert sha(ROOT/'inputs'/p)==h
    source_inputs={};spatial=[]
    for p in sorted((ROOT/'inputs/patients').glob('*.json')):
        receipt=read(p);assert receipt['root_conservation'] and sha(p.with_suffix('.npz'))==receipt['sha256']
        for source,h in receipt['inputs'].items():
            if source in source_inputs:assert source_inputs[source]==h
            source_inputs[source]=h
        spatial.extend(dict(patient=receipt['patient'],**q) for q in receipt['spatial'])
    for p,h in source_inputs.items():assert sha(p)==h
    pd.DataFrame(spatial).to_csv(ROOT/'results/context_asset_summary.tsv',sep='\t',index=False)
    DATA=cf.attach(data());assert read(ROOT/'results/execution_complete.json')['status']=='complete'
    assert e.clean(DATA.coarse_keys)==manifest['coarse_keys']
    ctx=mp.get_context('fork');results=[]
    with ctx.Pool(8,initializer=init_worker) as pool:
        for r in pool.imap_unordered(audit_fold,range(30)):
            results.append(r);print('audited',r['checks']['slot'],flush=True)
    selections=pd.DataFrame([q for r in results for q in r['selections']]);selections.to_csv(ROOT/'results/selected_candidates.tsv',sep='\t',index=False)
    selections.groupby(['evaluation','model','configuration']).size().rename('folds').to_csv(ROOT/'results/selection_counts.tsv',sep='\t')
    instability=[]
    for p in sorted((ROOT/'folds').glob('*/transforms/outer/*_r500.pkl')):
        saved=undump(p)
        if saved['instability'] is None:continue
        for j,u in enumerate(saved['instability']):
            instability.append(dict(fold=p.parents[2].name,block=saved['state']['kind'],PC=j+1,mean_square_perturbation=float(u),penalty_factor=float(1+4*u/(1+u))))
    pd.DataFrame(instability).to_csv(ROOT/'results/spatial_penalty_summary.tsv',sep='\t',index=False)
    frames=[pd.read_parquet(ROOT/'results'/batch/'OOF_predictions.parquet') for batch in ['A','B','C']]
    predictions=pd.concat(frames,ignore_index=True).drop_duplicates(['evaluation','repeat','row_index','model'])
    predictions.to_parquet(ROOT/'results/OOF_predictions.parquet',index=False);e.metrics.comparisons=RUNNER.comparisons
    for ev in ['development','source']:
        dest=ROOT/'results'/ev;f=predictions[predictions.evaluation==ev];e.metrics.aggregate(DATA,f,dest,grouped=ev=='source')
        # Bootstrap numerator/denominator implementation is independently checked
        # with patient-pair loops for every model and three paired resamples.
        rng=np.random.default_rng(20260922);n=len(DATA.y)
        if ev=='source':
            sites,si=np.unique(DATA.sites,return_inverse=True);counts=rng.multinomial(len(sites),np.full(len(sites),1/len(sites)),size=3)[:,si]
        else:counts=rng.multinomial(n,np.full(n,1/n),size=3)
        boot=np.load(dest/'paired_bootstrap.npz')
        for name in f.model.unique():
            for j in range(3):
                direct=np.mean([e.metrics.slow_c(q.sort_values('row_index'),counts[j]) for _,q in f[f.model==name].groupby('repeat')])
                assert abs(direct-boot[name][j])<1e-12
    verify_registration();write(ROOT/'results/audit.json',dict(status='passed',UTC=e.original.now(),folds=sorted([r['checks'] for r in results],key=lambda r:r['slot']),
        full_peak_replay_exact=True,inherited_code_unchanged=True,training_only_transform_refits=True,nested_memberships_checked=True,
        original_baselines_retained=True,independent_paired_bootstrap_checks=True,source_input_hashes_checked=len(source_inputs),formal_adoption=False,strict_validation=False))
    write(ROOT/'results/artifact_manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'folds').rglob('*')) if p.is_file()})
    report()

LABELS={'A_P500':'A：500µm背景比例','A_D500':'A：500µm背景密度','A_PD500':'A：背景比例＋密度',
    'A_P1000':'A：1000µm比例敏感性','B_CLR':'B：全局比例平衡','C_ROBUST':'C：背景扰动收缩选择','C_FUSION':'C：背景＋比例平衡组合选择'}

def report():
    root=ROOT/'results';dev=pd.read_csv(root/'development/performance.tsv',sep='\t').set_index('model');src=pd.read_csv(root/'source/performance.tsv',sep='\t').set_index('model')
    dp=pd.read_csv(root/'development/paired_deltas.tsv',sep='\t').set_index('comparison');sp=pd.read_csv(root/'source/paired_deltas.tsv',sep='\t').set_index('comparison')
    decisions=[];procedures=[]
    for n in dev.index:
        if n in RUNNER.BASE_NAMES:continue
        kind='CT' if n.startswith('CT_') else 'T';checks=[]
        for ref in [REF[kind],PEAK[kind]]:
            a=dp.loc[n+'-'+ref];b=sp.loc[n+'-'+ref]
            cal=all(t.loc[n,m]<=t.loc[ref,m]+1e-12 for t in [dev,src] for m in ['Brier_730','IBS'])
            stable=bool(a.CI_low>0 and b.CI_low>0 and a.positive_repeats>=4 and cal)
            q=dict(model=n,reference=ref,patient_delta_C=float(a.delta_C),patient_CI_low=float(a.CI_low),patient_CI_high=float(a.CI_high),
                positive_repeats=int(a.positive_repeats),source_delta_C=float(b.delta_C),source_CI_low=float(b.CI_low),source_CI_high=float(b.CI_high),
                calibration_nonworse=bool(cal),stable_increment=stable);decisions.append(q);checks.append(q)
        oldgate=None
        if kind=='CT':oldgate=bool(all(dp.loc[n+'-'+r,'delta_C']>=.01 and dp.loc[n+'-'+r,'CI_low']>0 and dp.loc[n+'-'+r,'positive_repeats']>=3 for r in ['P0','M1_OFFSET']))
        procedures.append(dict(model=n,patient_C=float(dev.loc[n,'C']),source_C=float(src.loc[n,'C']),stable_vs_retained=checks[0]['stable_increment'],
            stable_vs_peak=checks[1]['stable_increment'],old_clinical_development_gate=oldgate))
    write(root/'adoption_decision.json',dict(retained_baselines=REF,optimization_targets=PEAK,comparisons=decisions,procedures=procedures,formal_adoption=False,strict_validation=False))
    lines=['# 自有组织资产三批优化：完整结果','',
        '三批均完成25个患者外折和5个来源外折。只使用本项目G20、原区域图和既有motif位置；没有使用CENTRAL作者的特征、标签或分割图。候选与代码在查看新外层结果前冻结。','']
    for kind in ['T','CT']:
        candidates=[q for q in procedures if q['model'].startswith(kind+'_')]
        best=max(candidates,key=lambda q:q['patient_C']);n=best['model'];delta=next(q for q in decisions if q['model']==n and q['reference']==PEAK[kind])
        lines.append(f'{kind}本轮新增流程中患者C最高为 {n}：{best["patient_C"]:.6f}，对应来源C={best["source_C"]:.6f}；相对原高点患者ΔC={delta["patient_delta_C"]:+.6f}，95%配对区间[{delta["patient_CI_low"]:+.6f}, {delta["patient_CI_high"]:+.6f}]。此最高点为查看全部结果后的描述，不能当成又一条预先选定的验证流程。')
    passed=[q['model'] for q in procedures if q['stable_vs_peak'] and q['stable_vs_retained']]
    lines+=['', '同时通过对原高点和保留基线稳定增益门的新增流程：'+('、'.join(passed) if passed else '无')+'。保留基线未替换。','',
        '| 主流程（包含内层OFF选择） | motif-only患者C | 临床＋motif患者C | motif-only来源C | 临床＋motif来源C |',
        '|---|---:|---:|---:|---:|']
    for label,names in [('保留基线',REF),('本轮原高点',PEAK)]:
        lines.append(f'| {label} | {dev.loc[names["T"],"C"]:.6f} | {dev.loc[names["CT"],"C"]:.6f} | {src.loc[names["T"],"C"]:.6f} | {src.loc[names["CT"],"C"]:.6f} |')
    for key,label in LABELS.items():
        lines.append(f'| {label} | {dev.loc["T_"+key,"C"]:.6f} | {dev.loc["CT_"+key,"C"]:.6f} | {src.loc["T_"+key,"C"]:.6f} | {src.loc["CT_"+key,"C"]:.6f} |')
    lines+=['','完整流程及强制ON消融：','',
        '| 流程 | 患者 C730 | 来源 C730 | 患者 Brier730 | 患者 IBS | 来源 Brier730 | 来源 IBS |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in dev.index:
        sv=[f'{src.loc[n,k]:.6f}' if n in src.index else '—' for k in ['C','Brier_730','IBS']]
        lines.append(f'| {n} | {dev.loc[n,"C"]:.6f} | {sv[0]} | {dev.loc[n,"Brier_730"]:.6f} | {dev.loc[n,"IBS"]:.6f} | {sv[1]} | {sv[2]} |')
    lines+=['','| 新流程 | 参照 | 患者 ΔC | 患者95%配对区间 | 正增益重复 | 来源 ΔC | 来源95%配对区间 | 稳定增益门 |',
        '|---|---|---:|---|---:|---:|---|---|']
    for q in decisions:
        lines.append(f'| {q["model"]} | {q["reference"]} | {q["patient_delta_C"]:+.6f} | [{q["patient_CI_low"]:+.6f}, {q["patient_CI_high"]:+.6f}] | {q["positive_repeats"]}/5 | {q["source_delta_C"]:+.6f} | [{q["source_CI_low"]:+.6f}, {q["source_CI_high"]:+.6f}] | {"通过" if q["stable_increment"] else "未通过"} |')
    lines+=['',
        'P：按局部20状态面积混合度计算高/低背景的家族面积比例差；D：对应rooted次数/mm²的密度差；PD：比例和密度各自降维后拼接。它们追加在完整旧高点上，旧高点的整体logH730 offset系数固定1。CLR：在完整root×view×shape字典内做平滑比例的中心化对数变换，再按训练出现率过滤、训练PCA压缩至6或12维。',
        '', 'C_ROBUST内层选择背景块、统一或扰动加权惩罚及λ；C_FUSION进一步允许比例平衡块及预登记组合。ON为强制启用；未带ON允许内层返回原高点。1000µm仅为尺度敏感性，不按其外层结果改主尺度。',
        '', 'C730计算：每次重复合并5折OOF后计算Uno C，再平均5次。删失权重来自相应外折训练集。2000次配对患者bootstrap在5次重复共享患者权重；来源以TSS整组抽样。来源结果与患者结果并列，不能只挑患者最高点。',
        '', '稳定增益门：相对对应保留基线与原高点分别检查患者和来源ΔC区间下限>0、至少4/5患者重复改善、患者和来源Brier730/IBS都不劣。临床旧开发门另列，不等同于相对当前高点的稳定额外增益。',
        '', '范围与限制：本轮背景是按有效面积加权的G20混合度，不是病理标注的肿瘤内外/浸润边界；112µm格点中心近似且包括motif自身支持。小幅空间扰动是对背景汇总的数值敏感性检查，不能代替跨队列稳定性。原C/P邻接关系和粗家族定义未变。',
        '', '本队列已多轮开发，上游表示共享P356；固定OOF区间不覆盖历史搜索或全流程重训不确定性，没有外部验证或多重搜索校正。本轮不自动替换保留基线，formal_adoption=false、strict_validation=false。',
        '', '批次结果：results/A、results/B、results/C。选参和启用频率：results/selected_candidates.tsv、results/selection_counts.tsv。完整审计：results/audit.json；决策：results/adoption_decision.json。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'FINAL_STATUS.json',dict(status='complete',UTC=e.original.now(),batches=3,outer_folds=90,audit_status='passed',
        report=str(ROOT/'RESULTS.md'),formal_adoption=False,strict_validation=False,retained_baselines=REF))
    print(pd.DataFrame(procedures).to_string(index=False),flush=True)

if __name__=='__main__':audit()
