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
            refs=['M0_COARSE_ONLY','M0_AREA_ON','M0_REG_ON','M0_SMALL_9CV','P0'] if name.startswith('M0') else ['P0','M1_OFFSET','M1_COARSE_SCORE1','M1_AREA_ON','M1_AREA_LOCAL_ON']
            pairs.extend((name,ref) for ref in refs if name!=ref)
            if name.endswith('_ON') and name[:-3] in families:pairs.append((name,name[:-3]))
    pairs.append(('M0_SMALL_9CV','M0_SMALL_3CV'))
    pairs += [('M1_AREA_ON','P0'),('M1_AREA_ON','M1_OFFSET'),('M1_AREA_ON','M1_COARSE_SCORE1'),('M0_AREA_ON','M0_COARSE_ONLY'),('M0_REG_ON','M0_AREA_ON')]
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
    for section in ['source_files','input_files','launchers']:
        assert all(e.sha(p)==h for p,h in reg[section].items()),section
    assert e.sha(ROOT/'protocol/PLAN.md')==reg['plan_sha256']
    maxeta=maxbres=maxreplay=maxbrier=maxoff=maxgradient=maxxt=0.
    seen_models=set();seen_contexts=set();seen_gen=set();seen_bases=set();transforms=0;submodels=0;baseline_equal=0;polishes=[]
    frames=[];choices=[];receipts=[];inner_polishes=[];selector_changes=[];unchanged_direction_predictions=0
    cache={};tc={};heldout_sites=set();seen_frozen=set();seen_selections=set()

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
        if f.get('frozen_backbone'):
            g=e.undump(here/'frozen_backbone.pkl');bb,be,_,_=predict(g['full_model_path']);off=offset_values(bb,be,data.tau)
        elif b['configuration']['scope']=='P0':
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
    def audit_selection(here,tr,excluded):
        path=here/'backbone_selection.pkl'
        if str(path) in seen_selections:return
        seen_selections.add(str(path));v=e.undump(path)
        assert np.array_equal(v['training_rows'],tr) and v['candidate_order']==e.BACKBONE_IDS
        assert v['selected']==e.old.prior.candidate_summary(v['scores'],e.BACKBONE_IDS)
        expected=spec['inner'] if np.array_equal(tr,spec['train']) else e.old.cv_splits(data,tr,v['seed']+30001,v['grouped'])
        for i,q in enumerate(v['splits']):
            it=np.asarray(q['train']);iv=np.asarray(q['validation'])
            assert np.array_equal(it,expected[i]['train']) and np.array_equal(iv,expected[i]['validation'])
            assert set(it)|set(iv)==set(tr) and not set(it)&set(iv)
            if v['grouped']:assert not set(data.sites[it])&set(data.sites[iv])
            for k in e.BACKBONE_IDS:
                path=Path(v['child_contexts'][i])/'models'/(k+'.pkl')
                audit_model(path,tr,np.r_[iv,excluded]);bb,eta,_,_=predict(path)
                assert np.array_equal(bb['training_rows'],it)
                ss=survival(bb['baseline'],eta[iv],data.grid)
                cc=concordance_index_ipcw(data.y[it],data.y[iv],1-ss[:,-1],tau=data.tau)[0]
                saved=[q['C'] for q in v['scores'] if q['inner']==i and q['candidate']==k]
                assert len(saved)==1 and abs(cc-saved[0])<1e-12

    def audit_frozen(here,tr,excluded):
        nonlocal maxoff
        if str(here) in seen_frozen:return
        seen_frozen.add(str(here));g=e.undump(here/'frozen_backbone.pkl');assert np.array_equal(g['training_rows'],tr)
        assert g['coefficient']==1.;audit_selection(here,tr,excluded)
        z=np.full(len(tr),np.nan);pos={int(v):i for i,v in enumerate(tr)};covered=[]
        for q in g['cross']:
            it=np.asarray(q['training_rows']);iv=np.asarray(q['validation_rows']);assert set(it)|set(iv)==set(tr)
            child=Path(q['selection_path']).parent;audit_selection(child,it,np.r_[iv,excluded])
            selection=e.undump(q['selection_path']);assert Path(q['model_path']).stem==selection['selected']['candidate']
            audit_model(q['model_path'],tr,np.r_[iv,excluded]);bb,eta,_,_=predict(q['model_path'])
            assert np.array_equal(bb['training_rows'],it);ix=[pos[int(v)] for v in iv]
            z[ix]=offset_values(bb,eta[iv],data.tau);covered.extend(ix)
        assert sorted(covered)==list(range(len(tr)));maxoff=max(maxoff,float(np.max(abs(z-g['train']))))
        audit_model(g['full_model_path'],tr,excluded);bb,eta,_,_=predict(g['full_model_path'])
        assert np.array_equal(bb['training_rows'],tr);assert Path(g['full_model_path']).stem==e.undump(g['selection_path'])['selected']['candidate']
        maxoff=max(maxoff,float(np.max(abs(offset_values(bb,eta,data.tau)-g['all']))))

    def audit_model(path,parent,excluded):
        nonlocal maxeta,maxbres,maxgradient,maxxt
        b=e.undump(path);tr=b['training_rows'];assert set(tr)<=set(parent);isolation(tr,excluded)
        if str(path) in seen_models:return
        seen_models.add(str(path));here=Path(b['context']);audit_context(here,tr,excluded)
        for key in b['features'].get('generators',[]):audit_generator(here,key,tr,excluded)
        if b['features'].get('frozen_backbone'):audit_frozen(here,tr,excluded)
        _,eta,x,xt=predict(path);maxxt=max(maxxt,float(np.max(abs(xt-b['training_features']))))
        maxeta=max(maxeta,float(np.max(abs(eta[tr]-b['training_eta']))))
        y=truncate(data.y[tr],data.tau) if b['configuration'].get('variant')=='time730' else data.y[tr]
        assert np.array_equal(y,b['training_y'])
        maxbres=max(maxbres,float(np.max(abs(survival(b['baseline'],eta[excluded],data.grid)-metrics.direct_survival(eta[tr],eta[excluded],y,data.grid)))))
        off=e.undump(here/'frozen_backbone.pkl')['train'] if b['features'].get('frozen_backbone') else (e.undump(here/'clinical.pkl')['offset'] if b['configuration']['scope']=='P0' else None)
        assert (off is None and b['offset_train'] is None) or np.array_equal(off,b['offset_train'])
        if b['configuration'].get('variant')=='area_pc':
            st=e.undump(here/'transforms/area.pkl');assert np.array_equal(b['model'].penalty_,np.where(st['within'][st['within']<4]<2,1.,b['configuration']['tail']))
        m=b['model'];weights=source_weights(data.sites[tr]) if b['configuration'].get('variant')=='source_balanced' else np.ones(len(tr))
        if hasattr(m,'weights_'):assert np.array_equal(m.weights_,weights)
        grad=float(np.max(abs(independent_gradient(xt,y,m.coef_,m.penalty_,m.lam,off,weights))));maxgradient=max(maxgradient,grad)
        assert m.optimizer_success_ and grad<=2e-5
        if m.polished_:polishes.append(dict(file=str(path),**b['numerical']))

    for slot,spec in enumerate(data.splits):
        tr=np.array(spec['train']);te=np.array(spec['test']);heldout_sites=set(data.sites[te]) if spec['evaluation']=='source' else set()
        previous=e.prior_frame(spec);a_frame=None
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
            assert len(scores)==(180 if batch=='A' else 12) and scores.status.eq('success').all()
            if batch=='A':assert e.read(out/'inner_splits.json')==reg['repeated_inner'][e.folder(spec)]
            else:assert e.read(out/'inner_splits.json')==spec['inner']
            assert selected==e.selections(scores.to_dict('records'),batch)
            for r in scores.itertuples():
                if isinstance(r.numerical_json,str):
                    v=json.loads(r.numerical_json);assert v['final_gradient']<=2e-5
                    if v['polished']:inner_polishes.append(dict(slot=slot,batch=batch,inner=r.inner,candidate=r.candidate,**v))
            audit_context(out,tr,te)
            for path in sorted(out.rglob('models/*.pkl')):audit_model(path,tr,te)
            if batch=='B':
                for path in out.rglob('backbone_selection.pkl'):
                    info=e.undump(path);audit_selection(path.parent,info['training_rows'],te)
            for n,v in selected.items():
                key=v['candidate'];actual=q[q.model==n].set_index('row_index').loc[te][[f'survival_{j}' for j in range(12)]].to_numpy()
                if key=='off_frozen':expected=q[q.model=='M1_AREA_ON'].set_index('row_index').loc[te][[f'survival_{j}' for j in range(12)]].to_numpy()
                else:
                    b,eta,_,_=predict(out/'models'/(key+'.pkl'));expected=survival(b['baseline'],eta[te],data.grid)
                    public,_=e.predict_bundle(data,b,te);assert np.max(abs(public-expected))<1e-9
                maxreplay=max(maxreplay,float(np.max(abs(expected-actual))))
                choices.append(dict(evaluation=spec['evaluation'],batch=batch,slot=slot,repeat=spec['repeat'],fold=spec['fold'],model=n,
                    candidate=key,inner_C=v['mean_C'],off=key=='off_frozen',**e.CONFIGS.get(key,{})))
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
        generator_submodels=submodels,checked_transforms=transforms,checked_frozen_backbones=len(seen_frozen),checked_nested_selections=len(seen_selections),old_baseline_fold_models=baseline_equal,source_and_input_hashes_unchanged=True,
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
    perf,deltas=results['development'];source,sd=results['source']
    p=perf.set_index('model');sp=source.set_index('model');d=deltas.set_index('comparison');sdi=sd.set_index('comparison')
    decisions={};direction_rows=[]
    for name in choices.model.unique():
        scope='M0' if name.startswith('M0') else 'M1';ref=scope+'_AREA_ON'
        v=d.loc[name+'-'+ref];sv=sdi.loc[name+'-'+ref]
        checks=dict(patient_CI_positive=bool(v.CI_low>0),source_CI_positive=bool(sv.CI_low>0),at_least_four_positive_repeats=bool(v.positive_repeats>=4),
            patient_Brier_nonworse=bool(p.loc[name,'Brier_730']<=p.loc[ref,'Brier_730']),patient_IBS_nonworse=bool(p.loc[name,'IBS']<=p.loc[ref,'IBS']),
            source_Brier_nonworse=bool(sp.loc[name,'Brier_730']<=sp.loc[ref,'Brier_730']),source_IBS_nonworse=bool(sp.loc[name,'IBS']<=sp.loc[ref,'IBS']))
        r=dict(vs_area_reference=v.to_dict(),source_vs_area_reference=sv.to_dict(),stable_increment_checks=checks,stable_increment=all(checks.values()))
        if scope=='M0':
            r.update(point_at_least_clinical=bool(p.loc[name,'C']>=p.loc['P0','C']),vs_clinical=d.loc[name+'-P0'].to_dict(),
                vs_original_motif=d.loc[name+'-M0_COARSE_ONLY'].to_dict(),vs_previous_weak_ridge=d.loc[name+'-M0_REG_ON'].to_dict())
        else:
            tests={}
            for rr in ['P0','M1_OFFSET']:
                row=d.loc[name+'-'+rr];tests[rr]=dict(**row.to_dict(),passed=bool(row.delta_C>=.01 and row.CI_low>0 and row.positive_repeats>=3))
            r.update(references=tests,development_gate=all(x['passed'] for x in tests.values()))
        decisions[name]=r
        direction_rows.append(dict(model=name,C=p.loc[name,'C'],source_C=sp.loc[name,'C'],delta_C=v.delta_C,CI_low=v.CI_low,CI_high=v.CI_high,
            positive_repeats=int(v.positive_repeats),source_delta_C=sv.delta_C,source_CI_low=sv.CI_low,source_CI_high=sv.CI_high,
            Brier_delta=p.loc[name,'Brier_730']-p.loc[ref,'Brier_730'],IBS_delta=p.loc[name,'IBS']-p.loc[ref,'IBS'],stable_increment=r['stable_increment']))
    pd.DataFrame(direction_rows).to_csv(ROOT/'results/direction_summary.tsv',sep='\t',index=False)
    fd=pd.read_csv(ROOT/'results/fold_diagnostics.tsv',sep='\t',float_precision='round_trip');foldpairs=[]
    for a,b in comparisons():
        for evaluation in ['development','source']:
            aa=fd[(fd.model==a)&(fd.evaluation==evaluation)];bb=fd[(fd.model==b)&(fd.evaluation==evaluation)]
            if aa.empty or bb.empty:continue
            x=aa.merge(bb,on=['repeat','fold'],suffixes=('_a','_b'));diff=x.C_a-x.C_b
            foldpairs.append(dict(evaluation=evaluation,comparison=a+'-'+b,positive_folds=int((diff>0).sum()),folds=len(diff),deltas=diff.tolist()))
    e.write(ROOT/'results/source_fold_comparisons.json',foldpairs)
    summary=dict(UTC=e.now(),status='complete',patients=len(data.y),events=int(data.y['event'].sum()),sources=len(set(data.sites)),outer_jobs=60,
        candidates_by_batch={b:len(e.candidates(b)) for b in e.FAMILIES},performance={k:v[0].to_dict('records') for k,v in results.items()},decisions=decisions,
        formal_adoption=False,strict_validation=False,validation=evidence,
        limitations=['Repeatedly inspected development cohort and shared full-P356 representation.',
            'Conditional bootstrap excludes refitting, model-selection and historical adaptive-search uncertainty.',
            'TSS is a source proxy; source diagnostics do not constitute external validation.',
            'Local footprint centroid bins are not exact tissue partitions.'])
    e.write(ROOT/'results/summary.json',summary);e.write(ROOT/'results/adoption_decision.json',dict(formal_adoption=False,decisions=decisions))
    lines=['# 三方向优化结果','','345 人、134 事件；两批各 25 个患者外折和 5 个来源外折。固定旧划分和输入缓存。',
        'v1 的最深层来源调参在4个来源任务中不可计算（来源数不足或零事件）。v2 保留其记录，最外层及原第一层来源划分不变，仅将更深层骨架调参改为训练集内部患者分层；两批全部重新执行。该修订没有根据外层性能改变候选或门槛。',
        'SMALL_3CV/9CV：固定四维、四个正则候选，只改变内层重复数；PC_SHRINK：只加强每组后两个主成分收缩；LOCAL_FIXED：冻结整个原融合骨架后追加局部校正。',
        '带 _ON 是强制开启的诊断流程；不带 _ON 允许在内层退回参照方案。所有表列出预设流程，最高外层点估计不构成新的选模流程。',
        '','| 模型 | 原划分 C730 | 来源留出 C730 | Brier730 | IBS |','|---|---:|---:|---:|---:|']
    for v in perf.itertuples():
        sc=f'{sp.loc[v.model,"C"]:.6f}' if v.model in sp.index else '未评估'
        lines.append(f'| {v.model} | {v.C:.6f} | {sc} | {v.Brier_730:.6f} | {v.IBS:.6f} |')
    lines+=['','## 相对当前面积参照的增益','','| 模型 | ΔC | 条件 95% 区间 | 改善重复数 | 来源 ΔC | 来源区间 | 稳定增益门 |','|---|---:|---|---:|---:|---|---|']
    for v in direction_rows:
        lines.append(f'| {v["model"]} | {v["delta_C"]:+.6f} | [{v["CI_low"]:+.5f}, {v["CI_high"]:+.5f}] | {v["positive_repeats"]}/5 | {v["source_delta_C"]:+.6f} | [{v["source_CI_low"]:+.5f}, {v["source_CI_high"]:+.5f}] | {v["stable_increment"]} |')
    lines+=['','## 直接消融比较','','| 比较 | ΔC | 条件 95% 区间 | 来源 ΔC |','|---|---:|---|---:|']
    for pair in ['M0_SMALL_9CV-M0_SMALL_3CV','M0_PC_SHRINK-M0_SMALL_9CV','M0_PC_SHRINK_ON-M0_SMALL_9CV',
                 'M1_LOCAL_FIXED-M1_AREA_LOCAL_ON','M1_LOCAL_FIXED_ON-M1_AREA_LOCAL_ON']:
        v=d.loc[pair];sv=sdi.loc[pair];lines.append(f'| {pair} | {v.delta_C:+.6f} | [{v.CI_low:+.5f}, {v.CI_high:+.5f}] | {sv.delta_C:+.6f} |')
    lines+=['','## 判定与限制','','当前面积参照：M0_AREA_ON=0.619070，M1_AREA_ON=0.665542；M0 原主模型为 M0_COARSE_ONLY=0.613403。上轮 M0_REG_ON=0.630092、M1_AREA_LOCAL_ON=0.666489 仅为探索参照。',
        '原融合开发晋级门与超越当前面积模型分别判定，详见 adoption_decision.json。稳定增益门要求患者和来源条件区间下限均>0、至少4/5患者重复改善，并且两种评价的 Brier730/IBS 均不变差。',
        '原队列已被多轮观察，上游表示共享 P356；这些是开发和来源诊断。配对条件区间未计入历史搜索、选模和全流程重新拟合的不确定性，不能称为新的独立外部验证。',
        '冻结局部校正的 OFF 精确使用原融合曲线；ON 仅学习局部系数并重新估计总风险 Breslow 基线。每次生成 OOF 骨架风险都在相应子训练集内重新选模。',
        '','## 独立核验','',json.dumps(evidence,ensure_ascii=False),
        '','完整候选、成绩、OOF、模型、嵌套成员和哈希位于 protocol、folds、results；所有输入引用历史只读缓存。']
    (ROOT/'results/REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,7))
    for ax,stem in zip(axes,['M0','M1']):
        names=[n for n in p.index if n.startswith(stem) or n=='P0'];yy=np.arange(len(names))
        ax.scatter(p.loc[names,'C'],yy,label='Repeated patient splits');ax.scatter(sp.reindex(names).C,yy,marker='x',label='Held-out sources')
        ax.set_yticks(yy,names);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_xlabel('Uno C at 730 days');ax.legend(fontsize=8)
        ax.axvline(float(p.loc['P0','C']),color='gray',linestyle='--',alpha=.5)
    fig.tight_layout();fig.savefig(ROOT/'results/comparison.png',dpi=180);fig.savefig(ROOT/'results/comparison.pdf');plt.close(fig)
    print(json.dumps(dict(status='complete',best_new_m0=p.loc[[n for n in choices.model.unique() if n.startswith('M0')]].C.to_dict(),
        best_new_m1=p.loc[[n for n in choices.model.unique() if n.startswith('M1')]].C.to_dict(),stable=[n for n,v in decisions.items() if v['stable_increment']]),ensure_ascii=False),flush=True)

def main():
    data=e.Data(assets=True);pred,choices,evidence=audit(data);results={}
    for mode in ['development','source']:
        results[mode]=metrics.aggregate(data,pred[pred.evaluation==mode],ROOT/'results'/mode,grouped=mode=='source')
    diagnostics(data,pred);report(data,results,choices,evidence)
    import psutil
    before=e.read(ROOT/'provenance/protected_processes.json');after=[]
    for v in before:
        process=psutil.Process(v['pid']);r=dict(pid=v['pid'],create_time=process.create_time(),CPU=process.cpu_affinity())
        assert r==v;after.append(r)
    e.write(ROOT/'results/runtime_end_check.json',dict(UTC=e.now(),status='passed',protected_processes=after))
    e.write(ROOT/'results/fold_artifact_manifest.json',dict(UTC=e.now(),files={str(p.relative_to(ROOT)):e.sha(p) for p in sorted((ROOT/'folds').rglob('*')) if p.is_file()}))
    e.write(ROOT/'results/final_manifest.json',dict(UTC=e.now(),files={str(p.relative_to(ROOT)):e.sha(p) for p in sorted((ROOT/'results').rglob('*')) if p.is_file() and p.name!='final_manifest.json'}))
