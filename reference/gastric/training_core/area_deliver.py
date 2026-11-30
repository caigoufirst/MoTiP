"""Independent reconstruction, isolation and performance checks for the six follow-up experiments."""
from pathlib import Path
import json
import experiment as e
from methods import *
from new_features import raw,transform,WEIGHTED
from new_models import source_weights,truncate
from sksurv.metrics import concordance_index_ipcw,brier_score
import metrics
ROOT=e.ROOT

def comparisons():
    pairs=[]
    for batch,families in e.FAMILIES.items():
        for name in families:
            refs=['M0_COARSE_ONLY','M0_AREA_ON','P0'] if name.startswith('M0') else ['P0','M1_OFFSET','M1_COARSE_SCORE1','M1_AREA_ON']
            pairs.extend((name,ref) for ref in refs if name!=ref)
            if name.endswith('_ON') and name[:-3] in families:pairs.append((name,name[:-3]))
        pairs.append(('M1_'+batch+'_SELECT_OFF','M1_'+batch+'_SELECT'))
    return list(dict.fromkeys(pairs))
metrics.comparisons=comparisons

def independent_gradient(x,y,coef,penalty,lam,offset,weights):
    eta=x@coef+(0. if offset is None else offset);grad=np.zeros(x.shape[1]);den=float(np.sum(weights*y['event']))
    for t in np.unique(y['time'][y['event']]):
        risk=y['time']>=t;death=y['event']&(y['time']==t);v=eta[risk]+np.log(weights[risk]);v-=v.max();p=np.exp(v);p/=p.sum()
        grad+=np.sum(weights[death])*(p@x[risk])-np.sum(weights[death,None]*x[death],axis=0)
    return grad/den+lam*penalty*coef

def audit(data):
    reg=e.read(ROOT/'protocol/registration.json');assert reg['splits']==data.splits
    assert reg['families']==e.FAMILIES and reg['candidates']==e.CONFIGS
    assert e.read(ROOT/'results/asset_validation.json')['status']=='passed'
    for section in ['source_files','input_files','launchers']:
        assert all(e.sha(p)==h for p,h in reg[section].items()),section
    assert e.sha(ROOT/'protocol/PLAN.md')==reg['plan_sha256']
    am=e.read(ROOT/'inputs/asset_manifest.json')
    assert all(e.sha(p)==h for p,h in am['source_inputs'].items())
    maxeta=maxbres=maxreplay=maxbrier=maxoff=maxgradient=maxxt=0.
    seen_models=set();seen_contexts=set();seen_gen=set();seen_bases=set();transforms=0;submodels=0;baseline_equal=0;polishes=[]
    frames=[];choices=[];receipts=[];inner_polishes=[];selector_changes=[];unchanged_direction_predictions=0
    cache={};tc={};heldout_sites=set()

    def isolation(tr,excluded):
        assert not set(tr)&set(excluded);assert not set(data.sites[tr])&heldout_sites
    def trans(here,name):
        key=(str(here),name)
        if key not in tc:tc[key]=transform(data,e.undump(here/'transforms'/(name+'.pkl')),np.arange(len(data.y)))
        return tc[key]
    def predict(path):
        key=str(path)
        if key in cache:return cache[key]
        b=e.undump(path);here=Path(b['context']);f=b['features'];off=0.
        if b['configuration']['scope']=='P0':
            p0=e.undump(here/'clinical.pkl')['base'];off=offset_values(p0,e.old.clinical_eta(data,p0,np.arange(len(data.y))),data.tau)
        if 'generators' in f:
            cols=[];traincols=[]
            for k in f['generators']:
                g=e.undump(here/'generators'/(k+'.pkl'));gb,eta,_,_=predict(g['full_model_path'])
                cols.append((offset_values(gb,eta,data.tau)-g['mean'])/g['scale']);traincols.append((g['train']-g['mean'])/g['scale'])
            if 'residualization' in f:
                r=f['residualization'];beta=np.linalg.lstsq(np.column_stack([np.ones(len(b['training_rows'])),traincols[0]]),traincols[1],rcond=None)[0]
                residual=traincols[1]-beta[0]-beta[1]*traincols[0]
                assert np.max(abs(beta-r['coef']))<1e-10 and abs(residual.std()-r['scale'])<1e-10
                cols[1]=(cols[1]-beta[0]-beta[1]*cols[0])/r['scale'];traincols[1]=residual/r['scale']
            x=np.column_stack(cols);xt=np.column_stack(traincols)
        else:
            x=np.column_stack([trans(here,n)[:,k] for n,k in zip(f['banks'],f['keeps'])]);xt=x[b['training_rows']]
        eta=b['model'].predict(x)+off;cache[key]=(b,eta,x,xt);return cache[key]
    def audit_base(b,tr,excluded):
        nonlocal maxbres
        assert np.array_equal(b['training_rows'],tr);isolation(tr,excluded)
        key=(tuple(tr),tuple(b['model'].coef_))
        if key in seen_bases:return
        seen_bases.add(key);st=b['state'];p=data.patients.iloc[tr]
        assert abs(st['median']-np.nanmedian(p.age))<1e-12
        cx=clinical_transform(data,st,tr);assert np.max(abs(cx.mean(0)))<1e-8 and np.max(abs(cx.std(0)-1))<1e-8
        eta=e.old.clinical_eta(data,b,tr)
        maxbres=max(maxbres,float(np.max(abs(survival(b['baseline'],eta,data.grid)-metrics.direct_survival(eta,eta,data.y[tr],data.grid)))))
    def audit_context(here,tr,excluded):
        nonlocal maxoff,transforms
        isolation(tr,excluded)
        if str(here) in seen_contexts:return
        seen_contexts.add(str(here))
        if (here/'clinical.pkl').exists():
            info=e.undump(here/'clinical.pkl');audit_base(info['base'],tr,excluded);result=np.full(len(tr),np.nan);coverage=[]
            expected=e.old.cv_splits(data,tr,info['seed']+7001,False)
            for i,q in enumerate(info['cross']):
                it=np.asarray(q['train']);iv=np.asarray(q['validation']);assert set(it)|set(iv)==set(tr)
                assert np.array_equal(it,expected[i]['train']) and np.array_equal(iv,expected[i]['validation'])
                b=q.get('model') or e.undump(q['model_file']);audit_base(b,it,np.r_[iv,excluded])
                pos=np.array(q.get('validation_positions',[j for j,r in enumerate(tr) if r in set(iv)]));assert np.array_equal(tr[pos],iv)
                result[pos]=offset_values(b,e.old.clinical_eta(data,b,iv),data.tau);coverage.extend(pos)
            assert sorted(coverage)==list(range(len(tr)));maxoff=max(maxoff,float(np.max(abs(result-info['offset']))))
        for path in (here/'transforms').glob('*.pkl'):
            st=e.undump(path);assert np.array_equal(st['training_rows'],tr);transforms+=1
            if st['kind']=='conditional':a=raw_transform(data,st,tr);used=a
            elif st['kind']=='coarse':
                import legacy_features
                a=legacy_features.coarse_raw(data,st,tr);used=a[:,st['positions']]
            else:
                a=raw(data,st,tr);used=a[:,st['positions']]
                expected_ids=np.flatnonzero((data.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
                if 'ids' in st:assert np.array_equal(st['ids'],expected_ids)
                if st['kind']=='root_marginal':
                    s=data.anchor_totals['conditional'][tr].sum(0);de=np.bincount(data.root_gg,weights=s);nc=np.bincount(data.root_gg)
                    assert np.allclose(st['prior'],(s+.5)/(de[data.root_gg]+.5*nc[data.root_gg]),rtol=1e-12)
                elif st['kind'] in WEIGHTED:
                    s=np.asarray(data.weighted[st['kind']][tr]).sum(0);de=np.bincount(data.coarse_cg,weights=s);nc=np.bincount(data.coarse_cg);ids=st['ids']
                    assert np.allclose(st['prior'],(s[ids]+.5)/(de[data.coarse_cg[ids]]+.5*nc[data.coarse_cg[ids]]),rtol=1e-12)
                elif st['kind']=='geometry':
                    de=data.area_totals[tr].sum(0)
                    for j,name in enumerate(['geometry_contact','geometry_distance']):
                        su=np.asarray(getattr(data,name)[tr]).sum(0);num=np.bincount(data.coarse_cg,weights=su)
                        expected=np.divide(num,de,out=np.zeros_like(num),where=de>0)[data.coarse_cg[st['ids']]]
                        assert np.allclose(st['prior'][j],expected,rtol=1e-12,atol=1e-12)
            assert np.allclose(used.mean(0),st['mean'],rtol=1e-8,atol=1e-9)
            assert np.allclose(used.std(0),st['scale'],rtol=1e-8,atol=1e-9)
            z=trans(here,path.stem)[tr]
            for g in set(st['factor_groups']):
                zz=z[:,st['factor_groups']==g];assert np.max(abs(zz.T@zz/len(tr)-np.eye(zz.shape[1])))<1e-7
    def audit_generator(here,key,tr,excluded):
        nonlocal maxoff,submodels
        path=here/'generators'/(key+'.pkl')
        if str(path) in seen_gen:return
        seen_gen.add(str(path));g=e.undump(path);z=np.full(len(tr),np.nan);pos={int(v):i for i,v in enumerate(tr)};covered=[]
        for q in g['cross']:
            it=np.asarray(q['training_rows']);iv=np.asarray(q['validation_rows']);assert set(it)|set(iv)==set(tr)
            audit_model(q['model_path'],tr,np.r_[iv,excluded]);b,eta,_,_=predict(q['model_path']);assert np.array_equal(b['training_rows'],it)
            idx=[pos[int(v)] for v in iv];z[idx]=offset_values(b,eta[iv],data.tau);covered.extend(idx);submodels+=1
        assert sorted(covered)==list(range(len(tr)));maxoff=max(maxoff,float(np.max(abs(z-g['train']))))
        assert abs(z.mean()-g['mean'])<1e-9 and abs(z.std()-g['scale'])<1e-9
        audit_model(g['full_model_path'],tr,excluded);b,eta,_,_=predict(g['full_model_path']);assert np.array_equal(b['training_rows'],tr)
        maxoff=max(maxoff,float(np.max(abs(offset_values(b,eta,data.tau)-g['all']))))
    def audit_model(path,parent,excluded):
        nonlocal maxeta,maxbres,maxgradient,maxxt
        b=e.undump(path);tr=b['training_rows'];assert set(tr)<=set(parent);isolation(tr,excluded)
        if str(path) in seen_models:return
        seen_models.add(str(path));here=Path(b['context']);audit_context(here,tr,excluded)
        for key in b['features'].get('generators',[]):audit_generator(here,key,tr,excluded)
        _,eta,x,xt=predict(path);maxxt=max(maxxt,float(np.max(abs(xt-b['training_features']))))
        maxeta=max(maxeta,float(np.max(abs(eta[tr]-b['training_eta']))))
        y=truncate(data.y[tr],data.tau) if b['configuration'].get('variant')=='time730' else data.y[tr]
        assert np.array_equal(y,b['training_y'])
        maxbres=max(maxbres,float(np.max(abs(survival(b['baseline'],eta[excluded],data.grid)-metrics.direct_survival(eta[tr],eta[excluded],y,data.grid)))))
        off=e.undump(here/'clinical.pkl')['offset'] if b['configuration']['scope']=='P0' else None
        assert (off is None and b['offset_train'] is None) or np.array_equal(off,b['offset_train'])
        m=b['model'];weights=source_weights(data.sites[tr]) if b['configuration'].get('variant')=='source_balanced' else np.ones(len(tr))
        if hasattr(m,'weights_'):assert np.array_equal(m.weights_,weights)
        grad=float(np.max(abs(independent_gradient(xt,y,m.coef_,m.penalty_,m.lam,off,weights))));maxgradient=max(maxgradient,grad)
        assert m.optimizer_success_ and grad<=2e-5
        if m.polished_:polishes.append(dict(file=str(path),**b['numerical']))

    for slot,spec in enumerate(data.splits):
        tr=np.array(spec['train']);te=np.array(spec['test']);heldout_sites=set(data.sites[te]) if spec['evaluation']=='source' else set()
        previous=pd.read_parquet(e.PREV/'folds/B'/e.folder(spec)/'predictions.parquet');a_frame=None
        for batch in ['A','B']:
            out=ROOT/'folds'/batch/e.folder(spec);receipt=e.read(out/'complete.json');receipts.append(receipt)
            assert receipt['status']=='complete' and receipt['registration_sha256']==e.sha(ROOT/'protocol/registration.json')
            assert receipt['CPU'][0] in range(64,80) and all(v['num_threads']==1 for v in receipt['library_threads'])
            q=pd.read_parquet(out/'predictions.parquet');assert not q.duplicated(['model','row_index']).any()
            for n in e.BASELINES:
                if n not in set(previous.model):continue
                a=q[q.model==n].set_index('row_index').loc[te];b=previous[previous.model==n].set_index('row_index').loc[te]
                cols=['risk_tau','Uno_event_weight']+[f'survival_{j}' for j in range(12)]+[f'brier_{j}' for j in range(12)]
                assert a.patient_id.tolist()==b.patient_id.tolist() and np.max(abs(a[cols].to_numpy()-b[cols].to_numpy()))<1e-9;baseline_equal+=1
            scores=pd.read_parquet(out/'inner_scores.parquet');selected=e.read(out/'selected_candidates.json')
            assert len(scores)==3*(len(e.candidates(batch))+1) and scores.status.eq('success').all()
            assert selected==e.selections(scores.to_dict('records'),batch)
            for r in scores.itertuples():
                if isinstance(r.numerical_json,str):
                    v=json.loads(r.numerical_json);assert v['final_gradient']<=2e-5
                    if v['polished']:inner_polishes.append(dict(slot=slot,batch=batch,inner=r.inner,candidate=r.candidate,**v))
            audit_context(out,tr,te)
            for path in sorted(out.rglob('models/*.pkl')):audit_model(path,tr,te)
            for n,v in selected.items():
                key=v['candidate'];actual=q[q.model==n].set_index('row_index').loc[te][[f'survival_{j}' for j in range(12)]].to_numpy()
                if key=='off_P0':expected=q[q.model=='P0'].set_index('row_index').loc[te][[f'survival_{j}' for j in range(12)]].to_numpy()
                else:
                    b,eta,_,_=predict(out/'models'/(key+'.pkl'));expected=survival(b['baseline'],eta[te],data.grid)
                    public,_=e.predict_bundle(data,b,te);assert np.max(abs(public-expected))<1e-9
                maxreplay=max(maxreplay,float(np.max(abs(expected-actual))))
                choices.append(dict(evaluation=spec['evaluation'],batch=batch,slot=slot,repeat=spec['repeat'],fold=spec['fold'],model=n,
                    candidate=key,inner_C=v['mean_C'],off=key=='off_P0',**e.CONFIGS.get(key,{})))
            for n,g in q.groupby('model'):
                g=g.set_index('row_index').loc[te];s=g[[f'survival_{j}' for j in range(12)]].to_numpy()
                w=e.base.event_weights(data.y[tr],data.y[te],data.tau);assert np.array_equal(w,g.Uno_event_weight)
                assert np.array_equal(1-s[:,-1],g.risk_tau)
                assert abs(e.base.weighted_c(data.y[te],g.risk_tau.to_numpy(),w)-concordance_index_ipcw(data.y[tr],data.y[te],g.risk_tau,tau=data.tau)[0])<1e-12
                maxbrier=max(maxbrier,float(np.max(abs(brier_score(data.y[tr],data.y[te],s,data.grid)[1]-np.array([g[f'brier_{j}'].mean() for j in range(12)])))))
            if a_frame is None:frames.append(q);a_frame=q
            else:
                common=set(q.model)&set(a_frame.model)
                for n in common:
                    assert np.max(abs(q[q.model==n].sort_values('row_index').risk_tau.to_numpy()-a_frame[a_frame.model==n].sort_values('row_index').risk_tau.to_numpy()))<1e-9
                frames.append(q[~q.model.isin(common)])
            cache.clear();tc.clear()
        print(json.dumps(dict(audited_slot=slot,saved_models=len(seen_models),max_replay=maxreplay)),flush=True)
    assert maxeta<1e-8 and maxxt<1e-8 and maxbres<1e-9 and maxreplay<1e-9 and maxbrier<1e-12 and maxoff<1e-8
    pred=pd.concat(frames,ignore_index=True);choices=pd.DataFrame(choices)
    assert not pred.duplicated(['evaluation','patient_id','repeat','model']).any()
    for mode,g in pred.groupby('evaluation'):assert len(g)==len(data.y)*(5 if mode=='development' else 1)*g.model.nunique()
    pred.to_parquet(ROOT/'results/OOF_predictions.parquet',index=False);choices.to_csv(ROOT/'results/selected_candidates.tsv',sep='\t',index=False)
    choices.groupby(['evaluation','model','candidate'],dropna=False).size().rename('folds').reset_index().to_csv(ROOT/'results/selection_counts.tsv',sep='\t',index=False)
    e.write(ROOT/'results/numerical_polishes.json',polishes);e.write(ROOT/'results/inner_numerical_polishes.json',inner_polishes)
    evidence=dict(UTC=e.now(),status='passed',outer_jobs=60,saved_models=len(seen_models),checked_clinical_models=len(seen_bases),checked_generators=len(seen_gen),
        generator_submodels=submodels,checked_transforms=transforms,old_baseline_fold_models=baseline_equal,source_and_input_hashes_unchanged=True,
        nested_membership_and_selection_rederived=True,source_outer_isolation=True,risk_crossfit='patient-stratified-3 inside the source-excluded training set',
        max_prediction_replay_error=maxreplay,max_independent_Breslow_error=maxbres,max_Brier_library_error=maxbrier,max_training_eta_error=maxeta,
        max_training_feature_error=maxxt,max_crossfit_replay_error=maxoff,max_independent_gradient=maxgradient,
        selected_model_numerical_polishes=len(polishes),inner_fit_numerical_polishes=len(inner_polishes),peak_worker_RSS_bytes=max(r['peak_RSS_bytes'] for r in receipts),
        strict_validation=False)
    e.write(ROOT/'results/delivery_verification.json',evidence);return pred,choices,evidence

def diagnostics(data,pred):
    rows=[]
    for s in sorted(set(data.sites)):
        ix=np.flatnonzero(data.sites==s);rows.append(dict(source=s,n=len(ix),events=int(data.y['event'][ix].sum()),events730=int(np.sum(data.y['event'][ix]&(data.y['time'][ix]<=data.tau))),
            median_time=float(np.median(data.y['time'][ix])),mean_log_area=float(data.comp[ix,-1].mean()),mean_log_loci=float(np.log1p(data.counts[ix].sum(1)).mean())))
    pd.DataFrame(rows).to_csv(ROOT/'results/source_composition_diagnostics.tsv',sep='\t',index=False)
    rows=[]
    for (evaluation,repeat,fold,name),q in pred.groupby(['evaluation','repeat','fold','model']):
        rows.append(dict(evaluation=evaluation,repeat=int(repeat),fold=int(fold),model=name,n=len(q),events=int(q.event.sum()),C=metrics.slow_c(q),
            mean_risk=float(q.risk_tau.mean()),sd_risk=float(q.risk_tau.std()),Brier730=float(q.brier_11.mean())))
    pd.DataFrame(rows).to_csv(ROOT/'results/fold_diagnostics.tsv',sep='\t',index=False)

def report(data,results,choices,evidence):
    perf,deltas=results['development'];source,sd=results['source'];p=perf.set_index('model');d=deltas.set_index('comparison');sp=source.set_index('model');sdi=sd.set_index('comparison')
    decisions={};direction_rows=[]
    for name in choices.model.unique():
        scope='M0' if name.startswith('M0') else 'M1';ref=scope+'_AREA_ON';r={}
        if scope=='M0':
            r['point_at_least_clinical']=bool(p.loc[name,'C']>=p.loc['P0','C']);r['vs_clinical']=d.loc[name+'-P0'].to_dict()
            r['vs_original_motif']=d.loc[name+'-M0_COARSE_ONLY'].to_dict()
        else:
            tests={}
            for rr in ['P0','M1_OFFSET']:
                v=d.loc[name+'-'+rr];tests[rr]=dict(**v.to_dict(),passed=bool(v.delta_C>=.01 and v.CI_low>0 and v.positive_repeats>=3))
            r.update(references=tests,development_gate=all(v['passed'] for v in tests.values()))
        if name!=ref:
            v=d.loc[name+'-'+ref];sv=sdi.loc[name+'-'+ref]
            r.update(vs_area_reference=v.to_dict(),source_vs_area_reference=sv.to_dict(),stable_increment=bool(v.CI_low>0 and sv.CI_low>0 and v.positive_repeats>=4 and
                p.loc[name,'Brier_730']<=p.loc[ref,'Brier_730'] and p.loc[name,'IBS']<=p.loc[ref,'IBS'] and sp.loc[name,'Brier_730']<=sp.loc[ref,'Brier_730'] and sp.loc[name,'IBS']<=sp.loc[ref,'IBS']))
            direction_rows.append(dict(model=name,C=p.loc[name,'C'],source_C=sp.loc[name,'C'],delta_C=v.delta_C,CI_low=v.CI_low,CI_high=v.CI_high,
                positive_repeats=v.positive_repeats,source_delta_C=sv.delta_C,source_CI_low=sv.CI_low,source_CI_high=sv.CI_high,
                Brier_delta=p.loc[name,'Brier_730']-p.loc[ref,'Brier_730'],IBS_delta=p.loc[name,'IBS']-p.loc[ref,'IBS'],stable_increment=r['stable_increment']))
        decisions[name]=r
    pd.DataFrame(direction_rows).to_csv(ROOT/'results/direction_summary.tsv',sep='\t',index=False)
    summary=dict(UTC=e.now(),status='complete',patients=len(data.y),events=int(data.y['event'].sum()),sources=len(set(data.sites)),outer_jobs=60,
        candidates_by_batch={b:len(e.candidates(b)) for b in e.FAMILIES},performance={k:v[0].to_dict('records') for k,v in results.items()},decisions=decisions,
        formal_adoption=False,strict_validation=False,validation=evidence,
        limitations=['Repeatedly inspected development cohort and shared full-P356 representation.',
            'Conditional bootstrap excludes refitting, model selection and historical adaptive-search uncertainty.',
            'TSS is a source proxy; held-out-source diagnostics do not constitute external confirmation.',
            'Geometry uses existing locus witness windows; centroid-bin areas are not exact spatial tissue partitions.'])
    e.write(ROOT/'results/summary.json',summary);e.write(ROOT/'results/adoption_decision.json',dict(formal_adoption=False,decisions=decisions))
    lines=['# 面积表示五方向优化结果','','345人、134事件；A/B各25个原患者划分和5个来源留出任务。候选在外层评价前冻结。',
        'POWER=幂面积；CAPACITY=面积rank6；REG=独立减弱正则；SHARED=root组内精确共享面积；GEOMETRY=去重连续几何；AREA_LOCAL=面积加权局部分布。',
        '不带_ON的方向允许内层退回面积基线；_ON强制开启方向。SELECT是预设的跨方向内层选择流程。',
        '','| 模型 | 原划分C730 | 来源留出C730 | Brier730 | IBS |','|---|---:|---:|---:|---:|']
    for v in perf.itertuples():lines.append(f'| {v.model} | {v.C:.6f} | {sp.loc[v.model,"C"]:.6f} | {v.Brier_730:.6f} | {v.IBS:.6f} |')
    lines+=['','## 相对当前面积基线的增益','','| 模型 | ΔC | 条件95%区间 | 改善重复数 | 来源ΔC | 来源区间 | 稳定增益门 |','|---|---:|---|---:|---:|---|---|']
    for v in direction_rows:lines.append(f'| {v["model"]} | {v["delta_C"]:+.6f} | [{v["CI_low"]:+.5f}, {v["CI_high"]:+.5f}] | {v["positive_repeats"]} | {v["source_delta_C"]:+.6f} | [{v["source_CI_low"]:+.5f}, {v["source_CI_high"]:+.5f}] | {v["stable_increment"]} |')
    lines+=['','## 判定和限制','','原融合开发晋级门与超越当前面积模型是不同判定；详见adoption_decision.json。稳定增益门要求患者/来源条件区间下限均>0、至少4/5患者重复改善，患者及来源Brier/IBS均不变差。',
        '固定重复患者划分和来源留出均为开发诊断。当前队列被多次观察，上游共享full-P356表示；条件bootstrap未计入历史搜索和全流程重拟合不确定性。formal_adoption=false，strict_validation=false。',
        '共享面积只在相同view×shape×root_state内守恒，各root覆盖可以重叠；连续几何仅使用原locus witness窗口；质心分箱不等于组织真实分区。',
        '','## 独立核验','',json.dumps(evidence,ensure_ascii=False),'','完整候选、分数、OOF、模型和资产分别位于protocol、folds、results、inputs。']
    (ROOT/'results/REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(15,11))
    for ax,stem in zip(axes,['M0','M1']):
        names=[n for n in p.index if n.startswith(stem) or n=='P0'];yy=np.arange(len(names))
        ax.scatter(p.loc[names,'C'],yy,label='Repeated patient splits');ax.scatter(sp.loc[names,'C'],yy,marker='x',label='Held-out sources')
        ax.set_yticks(yy,names);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_xlabel('Uno C at 730 days');ax.legend(fontsize=8)
        ax.axvline(float(p.loc['P0','C']),color='gray',linestyle='--',alpha=.5)
    fig.tight_layout();fig.savefig(ROOT/'results/comparison.png',dpi=180);fig.savefig(ROOT/'results/comparison.pdf');plt.close(fig)
    print(json.dumps(dict(status='complete',best_m0=perf[perf.model.str.startswith('M0')].sort_values('C',ascending=False).iloc[0].to_dict(),
        best_m1=perf[perf.model.str.startswith('M1')].sort_values('C',ascending=False).iloc[0].to_dict(),stable=[k for k,v in decisions.items() if v.get('stable_increment')]),ensure_ascii=False),flush=True)

def main():
    data=e.Data(assets=True);pred,choices,evidence=audit(data);results={}
    for mode in ['development','source']:results[mode]=metrics.aggregate(data,pred[pred.evaluation==mode],ROOT/'results'/mode,grouped=mode=='source')
    diagnostics(data,pred);report(data,results,choices,evidence)
    e.write(ROOT/'results/fold_artifact_manifest.json',dict(UTC=e.now(),files={str(p.relative_to(ROOT)):e.sha(p) for p in sorted((ROOT/'folds').rglob('*')) if p.is_file()}))
    e.write(ROOT/'results/final_manifest.json',dict(UTC=e.now(),files={str(p.relative_to(ROOT)):e.sha(p) for p in sorted((ROOT/'results').rglob('*')) if p.is_file() and p.name!='final_manifest.json'}))
