"""Thin output/cache adapter; original numerical models and 2/16 selection pools."""
from runtime import *
f=legacy();e=f.e;np=e.np

class Context(f.CachedContext):
    def __init__(self,*args,previous=(),**kwargs):
        self.previous=[Path(p) for p in previous]
        # Avoid only the old ROOT assertion. All scientific methods are inherited.
        e.DiskContext.__init__(self,*args,**kwargs)
        writable(self.output)
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:
                self.children[i]=Context(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                    output=self.output/'cross'/str(i),clinical=False,
                    previous=[p/'cross'/str(i) for p in self.previous])
        return [self.children[i] for i in range(len(self.cross))]

def original_context(d,slot,kind,inner=None):
    spec=d.splits[slot];name=e.original.folder(spec);grouped=spec['evaluation']=='source'
    seed=f.base_seed(slot);prep=None
    if inner is None:
        tr,te=spec['train'],spec['test'];seed+=9
        previous=[OLD/'folds'/name/'outer'/kind,f.OLD/'folds'/name/'peaks'/kind,e.AREA/'folds'/('A' if kind=='T' else 'B')/name]
        if not grouped:prep=e.coarse.COND/'prepared'/name/'outer'
    else:
        q=spec['inner'][inner];tr,te=q['train'],q['validation'];seed+=inner
        previous=[OLD/'folds'/name/'seed0'/kind/('inner'+str(inner)),f.OLD/'folds'/name/'peaks'/kind/'tuning'/str(inner)]
        if not grouped:prep=e.coarse.COND/'prepared'/name/('inner'+str(inner))
    return dict(tr=tr,rows=te,fit_seed=seed,prepared=prep,previous=previous,source_validation=grouped)

def fit_node(d,tr,rows,fit_seed,kind,*,tuning_splits=None,child_seeds=None,prepared=None,
             child_prepared=None,previous=(),child_previous=None,source_validation=False):
    tr=np.asarray(tr,int);rows=np.asarray(rows,int)
    assert set(tr).isdisjoint(rows) and len(set(tr))==len(tr)
    assert kind in ('T','CT') and len(f.ORIGINAL[kind])=={'T':2,'CT':16}[kind]
    if source_validation:assert set(d.sites[tr]).isdisjoint(d.sites[rows])
    tuning_splits=tuning_splits or e.coarse.cv_splits(d,tr,fit_seed+30001,source_validation)
    child_seeds=child_seeds or [fit_seed+200003+1009*i for i in range(3)]
    child_prepared=child_prepared or [None]*3;child_previous=child_previous or [()]*3
    key=scope_key(tr,fit_seed,[kind,source_validation,tuning_splits,child_seeds])
    out=ROOT/'models/backbones'/key
    complete=out/'fitted_procedure.pkl'
    if complete.exists():
        b=undump(complete)
        assert np.array_equal(b['training_rows'],tr) and np.array_equal(b['training_y'],d.y[tr])
        model=undump(b['model_path']);s,eta=e.original.predict_bundle(d,model,rows)
        return dict(b,validation_rows=rows,survival=s,logH=e.offset_values(model,eta,d.tau))
    scores=[]
    for i,q in enumerate(tuning_splits):
        a,v=np.asarray(q['train']),np.asarray(q['validation'])
        assert set(a).isdisjoint(v) and set(a)|set(v)==set(tr)
        ctx=Context(d,a,v,child_seeds[i],output=out/'tuning'/str(i),prepared=child_prepared[i],
                    clinical=False,previous=child_previous[i],grouped=source_validation)
        for c in f.ORIGINAL[kind]:
            s,_,_=ctx.fit(f.CONFIGS[c]);scores.append(e.score(d,a,v,s,c,i))
        del ctx
    chosen=e.coarse.prior.candidate_summary(scores,f.ORIGINAL[kind]);c=chosen['candidate']
    ctx=Context(d,tr,rows,fit_seed,output=out/'full',prepared=prepared,clinical=False,previous=previous,grouped=source_validation)
    s,model,eta=ctx.fit(f.CONFIGS[c]);logh=e.offset_values(model,eta[rows],d.tau)
    b=dict(training_rows=tr,training_y=d.y[tr],validation_rows=rows,kind=kind,fit_seed=fit_seed,
           candidate_order=f.ORIGINAL[kind],selection=chosen,scores=scores,
           model_path=str(ctx.output/'models'/(c+'.pkl')),tuning_splits=tuning_splits,child_seeds=child_seeds,
           source_validation=source_validation,scope=key)
    dump(complete,b);write(out/'selection.json',{k:v for k,v in b.items() if k!='training_y'})
    return dict(b,survival=s,logH=logh)

def fit_original(d,slot,kind):
    outer=original_context(d,slot,kind)
    children=[original_context(d,slot,kind,i) for i in range(3)]
    return fit_node(d,kind=kind,**outer,tuning_splits=d.splits[slot]['inner'],
        child_seeds=[c['fit_seed'] for c in children],child_prepared=[c['prepared'] for c in children],
        child_previous=[c['previous'] for c in children])

def crossfit(d,tr,rows,fit_seed,kind,**kwargs):
    full=fit_node(d,tr,rows,fit_seed,kind,**kwargs)
    tr=np.asarray(tr);pos={int(r):i for i,r in enumerate(tr)};z=np.full(len(tr),np.nan);records=[]
    for i,q in enumerate(full['tuning_splits']):
        b=fit_node(d,q['train'],q['validation'],full['child_seeds'][i],kind,
            prepared=(kwargs.get('child_prepared') or [None]*3)[i],
            previous=(kwargs.get('child_previous') or [()]*3)[i])
        assert (set(b['training_rows'])|set(b['validation_rows'])).isdisjoint(rows)
        z[[pos[int(r)] for r in q['validation']]]=b['logH'];records.append(b['scope'])
    assert np.isfinite(z).all() and np.isfinite(full['logH']).all()
    return dict(full,train_logH=z,crossfit_scopes=records)
