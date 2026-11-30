"""Reusable full-procedure fitting, including legal training risk crossfits.

The historical OOF table is an evaluation artifact. To use this algorithm as a
learned offset in a subsequent fusion, call crossfit_node inside each new
training node; never train a fusion with global OOF outcomes used in its tuning.
"""
import followup as f
from followup import np,e,ROOT


def fit_node(d,tr,rows,fit_seed,kind,policy,out,*,tuning_splits=None,child_seeds=None,
             prepared=None,child_prepared=None,previous=(),child_previous=None,
             source_validation=False):
    tr=np.asarray(tr); rows=np.asarray(rows); out=f.Path(out)
    assert set(tr).isdisjoint(rows) and len(set(tr))==len(tr)
    assert kind in f.POOLS and policy in ['ORIGINAL','A_SELECT','A_NEW','B_TOP2','B_NEAR']
    if source_validation:
        assert set(d.sites[tr]).isdisjoint(d.sites[rows])
    tuning_splits=tuning_splits or e.coarse.cv_splits(d,tr,fit_seed+30001,source_validation)
    child_seeds=child_seeds or [fit_seed+200003+1009*i for i in range(3)]
    child_prepared=child_prepared or [None]*3
    child_previous=child_previous or [()]*3
    scores=[]
    for i,q in enumerate(tuning_splits):
        a,v=np.asarray(q['train']),np.asarray(q['validation'])
        assert set(a).isdisjoint(v) and set(a)|set(v)==set(tr)
        ctx=f.CachedContext(d,a,v,child_seeds[i],output=out/'tuning'/str(i),prepared=child_prepared[i],
                            clinical=False,previous=child_previous[i],grouped=source_validation)
        for key in f.POOLS[kind]:
            s,_,_=ctx.fit(f.CONFIGS[key]); scores.append(e.score(d,a,v,s,key,i))
    chosen=f.policies(scores,kind)[policy]
    ctx=f.CachedContext(d,tr,rows,fit_seed,output=out/'full',prepared=prepared,clinical=False,previous=previous,
                        grouped=source_validation)
    s=0.; paths={}
    for key,w in chosen['weights'].items():
        prediction,_,_=ctx.fit(f.CONFIGS[key]); s=s+w*prediction
        paths[key]=str(ctx.output/'models'/(key+'.pkl'))
    result=dict(training_rows=tr,validation_rows=rows,kind=kind,policy=policy,fit_seed=fit_seed,
        selection=chosen,model_paths=paths,survival=s,tuning_splits=tuning_splits,child_seeds=child_seeds,
        procedure_source_sha256=f.sha(f.Path(__file__)))
    f.dump(out/'fitted_procedure.pkl',result)
    f.write(out/'selection.json',dict(training_rows=tr,validation_rows=rows,selected=chosen,scores=scores))
    return result


def crossfit_node(d,tr,rows,fit_seed,kind,policy,out,**kwargs):
    """Each child reselects parameters using only that child's training labels."""
    out=f.Path(out); full=fit_node(d,tr,rows,fit_seed,kind,policy,out,**kwargs)
    tr=np.asarray(tr); pos={int(r):i for i,r in enumerate(tr)}
    train_s=np.full((len(tr),len(d.grid)),np.nan); records=[]
    for i,q in enumerate(full['tuning_splits']):
        # More deeply nested tuning uses patient splits; all ancestral test
        # patients/sources remain excluded by construction.
        child=fit_node(d,q['train'],q['validation'],full['child_seeds'][i],kind,policy,out/'crossfit'/str(i),
            prepared=(kwargs.get('child_prepared') or [None]*3)[i],
            previous=(kwargs.get('child_previous') or [()]*3)[i])
        assert set(child['training_rows']).isdisjoint(child['validation_rows'])
        assert (set(child['training_rows'])|set(child['validation_rows'])).isdisjoint(rows)
        train_s[[pos[int(r)] for r in child['validation_rows']]]=child['survival']
        records.append(str(out/'crossfit'/str(i)/'fitted_procedure.pkl'))
    assert np.isfinite(train_s).all()
    # Refuse a saturated curve rather than silently clip a learned offset.
    assert np.all((train_s[:,-1]>0)&(train_s[:,-1]<1)), 'Saturated training curve; use a log-domain mixture implementation.'
    assert np.all((full['survival'][:,-1]>0)&(full['survival'][:,-1]<1)), 'Saturated validation curve.'
    result=dict(training_rows=tr,validation_rows=np.asarray(rows),training_survival=train_s,
        training_logH730=np.log(-np.log(train_s[:,-1])),validation_survival=full['survival'],
        validation_logH730=np.log(-np.log(full['survival'][:,-1])),crossfit_procedures=records,
        full_procedure=str(out/'fitted_procedure.pkl'),coefficient=1.,labels_used_only_within_current_training_set=True)
    f.dump(out/'crossfit_offset.pkl',result)
    return result


def check_reuse():
    f.pin(56); d=e.load_data(); spec=d.splits[0]; name=e.original.folder(spec); b=f.base_seed(0)
    checks=[]
    for kind in ['T','CT']:
        result=fit_node(d,spec['train'],spec['test'],b+9,kind,'A_SELECT',ROOT/'handoff/reuse_check'/kind,
            tuning_splits=spec['inner'],child_seeds=[b+i for i in range(3)],
            prepared=e.coarse.COND/'prepared'/name/'outer',
            child_prepared=[e.coarse.COND/'prepared'/name/('inner'+str(i)) for i in range(3)],
            previous=[ROOT/'folds'/name/'outer'/kind],
            child_previous=[[ROOT/'folds'/name/'seed0'/kind/('inner'+str(i))] for i in range(3)])
        p=f.pd.read_parquet(ROOT/'folds'/name/'seed0/A/predictions.parquet')
        ref=p[p.model==kind+'_A_SELECT'].set_index('row_index').loc[spec['test'],[f'survival_{j}' for j in range(12)]].to_numpy()
        err=float(np.max(abs(ref-result['survival']))); assert err<1e-9
        checks.append(dict(kind=kind,error=err))
    f.write(ROOT/'handoff/reuse_check.json',dict(status='passed',checks=checks,
        training_crossfit_helper_implemented=True,training_crossfit_helper_executed=False))
    print(checks,flush=True)


if __name__=='__main__':
    check_reuse()
