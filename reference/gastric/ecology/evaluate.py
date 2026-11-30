"""Original pooled Uno, fold censoring weights, shared paired bootstrap and error gates."""
from runtime import *
f=legacy();e=f.e;np=e.np;pd=e.pd
REFS=['M0_REG_ON','M1_AREA_LOCAL_ON','T_A_D500','CT_WEAK_LOCAL_ON','P0']
HISTORY={'M0_REG_ON':(.6300918236324731,.5868996366773749),
         'M1_AREA_LOCAL_ON':(.6664894335312084,.6440089487717374),
         'T_A_D500':(.6317571244840607,.5849400044986222),
         'CT_WEAK_LOCAL_ON':(.6691769496250055,.6422508542118331)}

def metrics(d,pred,comparisons=(),destination=None):
    dest=destination or ROOT/'results';dest.mkdir(parents=True,exist_ok=True)
    performance=[];repeats=[];bootstrap={};bootstrap_repeat={};den_cache={}
    for ev in ['development','source']:
        data=pred[pred.evaluation==ev]
        rng=np.random.default_rng(20260922);n=len(d.y)
        if ev=='source':
            sites,si=np.unique(d.sites,return_inverse=True);ng=len(sites)
            counts=rng.multinomial(ng,np.full(ng,1/ng),size=2000).astype(float)[:,si]
        else:counts=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
        for name in data.model.unique():
            boots=[];rr=[]
            for repeat,q in data[data.model==name].groupby('repeat',sort=True):
                q=q.sort_values('row_index')
                if not np.array_equal(q.row_index.to_numpy(),np.arange(n)):continue
                assert len(q.fold.unique())==5
                assert np.array_equal(q.patient_id.to_numpy(),d.patients.index.to_numpy())
                a,b=e.original.base.pair_matrices(d.y,q.risk_tau.to_numpy(),q.Uno_event_weight.to_numpy())
                cache_key=ev,int(repeat)
                if cache_key not in den_cache:den_cache[cache_key]=(b,np.einsum('bi,bi->b',counts@b,counts))
                den,bd=den_cache[cache_key];assert np.array_equal(den,b) and (bd>0).all()
                boot=np.einsum('bi,bi->b',counts@a,counts)/bd;boots.append(boot);bootstrap_repeat[ev,name,int(repeat)]=boot
                bs=np.array([np.mean(q[f'brier_{j}'].to_numpy()) for j in range(12)])
                row=dict(evaluation=ev,repeat=int(repeat),model=name,C=float(a.sum()/b.sum()),
                    Brier_730=float(bs[-1]),IBS=float(np.trapezoid(bs,d.grid)/(d.grid[-1]-d.grid[0])),patients=n)
                rr.append(row);repeats.append(row)
            if not rr:continue
            bootstrap[ev,name]=np.mean(boots,axis=0);lo,hi=np.quantile(bootstrap[ev,name],[.025,.975])
            performance.append(dict(evaluation=ev,model=name,C=np.mean([q['C'] for q in rr]),CI_low=lo,CI_high=hi,
                Brier_730=np.mean([q['Brier_730'] for q in rr]),IBS=np.mean([q['IBS'] for q in rr]),
                complete_repeats=len(rr),status='complete' if len(rr)==(5 if ev=='development' else 1) else 'interim',
                patients=n,representation_status='developmental_shared_tissue_representation'))
    perf=pd.DataFrame(performance);rep=pd.DataFrame(repeats);delta=[]
    for a,b in dict.fromkeys(comparisons):
        gates={};items=[]
        for ev in ['development','source']:
            if (ev,a) not in bootstrap or (ev,b) not in bootstrap:continue
            aa=perf[(perf.evaluation==ev)&(perf.model==a)].iloc[0];bb=perf[(perf.evaluation==ev)&(perf.model==b)].iloc[0]
            ar=rep[(rep.evaluation==ev)&(rep.model==a)].set_index('repeat');br=rep[(rep.evaluation==ev)&(rep.model==b)].set_index('repeat')
            common=ar.index.intersection(br.index)
            if not len(common):continue
            ar=ar.loc[common];br=br.loc[common]
            delta_boot=np.mean([bootstrap_repeat[ev,a,int(r)]-bootstrap_repeat[ev,b,int(r)] for r in common],axis=0)
            lo,hi=np.quantile(delta_boot,[.025,.975])
            abs730=float(np.mean(ar.Brier_730));bbs730=float(np.mean(br.Brier_730));aibs=float(np.mean(ar.IBS));bibs=float(np.mean(br.IBS))
            positive=int((ar.C>br.C).sum());error_ok=bool(np.isfinite([abs730,aibs,bbs730,bibs]).all() and abs730<=bbs730 and aibs<=bibs)
            gates[ev]=bool(lo>0 and error_ok and aa.status=='complete' and bb.status=='complete' and (ev=='source' or positive>=4))
            items.append(dict(model=a,reference=b,evaluation=ev,delta_C=float(np.mean(ar.C-br.C)),CI_low=lo,CI_high=hi,
                positive_repeats=positive,paired_repeats=','.join(map(str,common)),Brier_noninferior=bool(abs730<=bbs730),IBS_noninferior=bool(aibs<=bibs),
                all_error_metrics_measurable=bool(np.isfinite([abs730,aibs,bbs730,bibs]).all())))
        for item in items:item['stable_gain']=gates.get('development',False) and gates.get('source',False)
        delta.extend(items)
    perf.to_csv(dest/'performance.tsv',sep='\t',index=False)
    rep.to_csv(dest/'repeat_cindex.tsv',sep='\t',index=False)
    perf[perf.evaluation=='source'].to_csv(dest/'source_performance.tsv',sep='\t',index=False)
    pd.DataFrame(delta).to_csv(dest/'paired_deltas.tsv',sep='\t',index=False)
    return perf,rep,pd.DataFrame(delta)

def references(d):
    frames=[]
    for spec in d.splits:
        q=f.baseline_frame(spec);q=q[q.model.isin(REFS)].copy()
        if 'patient_id' not in q:q['patient_id']=d.patients.index.to_numpy()[q.row_index]
        if 'source_id' not in q:q['source_id']=d.sites[q.row_index]
        outputs={name:rows.set_index('row_index').loc[spec['test'],[f'survival_{j}' for j in range(12)]].to_numpy() for name,rows in q.groupby('model')}
        replay=e.coarse.prior.predictions_frame(d,spec,outputs);replay['evaluation']=spec['evaluation'];replay['source_id']=d.sites[replay.row_index]
        replay['patient_id']=d.patients.index.to_numpy()[replay.row_index]
        for name in REFS:
            old=q[q.model==name].sort_values('row_index');new=replay[replay.model==name].sort_values('row_index')
            for col in ['risk_tau','Uno_event_weight',*[f'brier_{j}' for j in range(12)]]:
                assert np.allclose(old[col],new[col],rtol=0,atol=1e-12),col
        frames.append(replay)
    pred=pd.concat(frames,ignore_index=True)
    pred.to_parquet(ROOT/'predictions/references.parquet',index=False)
    pairs=[('M0_REG_ON','T_A_D500'),('M1_AREA_LOCAL_ON','CT_WEAK_LOCAL_ON'),('M1_AREA_LOCAL_ON','P0')]
    perf,rep,delta=metrics(d,pred,pairs,ROOT/'results/PT0_references')
    checks=[]
    for name,values in HISTORY.items():
        for ev,expected in zip(['development','source'],values):
            actual=float(perf[(perf.model==name)&(perf.evaluation==ev)].iloc[0].C)
            err=abs(actual-expected);assert err<=1e-10
            checks.append(dict(model=name,evaluation=ev,recomputed_C=actual,historical_C=expected,error=err))
    write(ROOT/'results/PT0_reference_verification.json',dict(status='passed',checks=checks,patients=len(d.y),events=int(d.y['event'].sum())))
    models=pd.read_csv(ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv',sep='\t')
    print('MODEL_TABLE_COLUMNS',models.columns.tolist(),flush=True)
    perf.to_csv(ROOT/'results/cumulative_cindex.tsv',sep='\t',index=False)
    print(perf[['evaluation','model','C','Brier_730','IBS']].to_string(index=False),flush=True)
    return pred
