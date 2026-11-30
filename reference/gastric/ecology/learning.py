"""Complete nested selection of tissue backbones, new block generators and OFF/ON fusion."""
from runtime import *
from backbone import e,f,np,fit_node,original_context,fit_original
from representations import Store

class Scope:
    def __init__(self,d,tr,rows,seed,*,slot=None,inner=None,depth=0,tuning=None,child_seeds=None,prepared=None,previous=()):
        self.d=d;self.tr=np.asarray(tr,int);self.rows=np.asarray(rows,int);self.seed=int(seed)
        self.slot=slot;self.inner=inner;self.depth=depth;self.prepared=prepared;self.previous=previous
        assert set(self.tr).isdisjoint(self.rows)
        self.tuning=tuning or e.coarse.cv_splits(d,self.tr,seed+30001,False)
        self.child_seeds=child_seeds or [seed+200003+1009*i for i in range(3)]
        self.key=scope_key(self.tr,seed,[self.tuning,self.child_seeds])
        for q in self.tuning:
            assert set(q['train']).isdisjoint(q['validation']) and set(q['train'])|set(q['validation'])==set(self.tr)
    @classmethod
    def outer(cls,d,slot):
        spec=d.splits[slot];seed=f.base_seed(slot)
        return cls(d,spec['train'],spec['test'],seed+9,slot=slot,tuning=spec['inner'],child_seeds=[seed+i for i in range(3)])
    def children(self):
        result=[]
        for i,q in enumerate(self.tuning):
            prepared=None
            if self.depth==0 and self.d.splits[self.slot]['evaluation']=='development':
                prepared=e.coarse.COND/'prepared'/e.original.folder(self.d.splits[self.slot])/('inner'+str(i))
            child=Scope(self.d,q['train'],q['validation'],self.child_seeds[i],slot=self.slot,inner=i if self.depth==0 else None,
                depth=self.depth+1,prepared=prepared)
            assert (set(child.tr)|set(child.rows)).isdisjoint(self.rows)
            if self.depth==0 and self.d.splits[self.slot]['evaluation']=='source':assert set(self.d.sites[child.tr]).isdisjoint(self.d.sites[child.rows])
            result.append(child)
        return result

def choose(scores,order):
    means={k:float(np.mean([q['C'] for q in scores if q['candidate']==k])) for k in order}
    assert all(np.isfinite(v) for v in means.values())
    assert all(sum(q['candidate']==k for q in scores)==3 for k in order)
    best=max(means.values());selected=next(k for k in order if means[k]>=best-1e-10)
    return dict(candidate=selected,means=means,tie_tolerance=1e-10,candidate_order=order)

def pca_fit(raw,tr):
    x=np.asarray(raw['values'],float);tr=np.asarray(tr);names=list(raw['keys']);indicator=np.asarray(raw['indicator'],bool)
    finite=np.isfinite(x[tr]);support=finite.mean(0);eligible=(support>=.8)|indicator
    eligible &= finite.any(0)
    ids=np.flatnonzero(eligible);median=np.array([np.median(x[tr,j][finite[:,j]]) for j in ids])
    values=np.where(np.isfinite(x[:,ids]),x[:,ids],median)
    # Missingness indicators are learned separately and retained even if the value column is filtered.
    missing_ids=np.flatnonzero((~finite).any(0)&~indicator)
    if len(missing_ids):values=np.column_stack([values,~np.isfinite(x[:,missing_ids])])
    keys=[names[j] for j in ids]+['unmeasurable:'+names[j] for j in missing_ids]
    continuous=[not indicator[j] for j in ids]+[False]*len(missing_ids)
    mu=values[tr].mean(0);sd=values[tr].std(0);keep=[];seen={}
    for j in np.flatnonzero(sd>1e-12):
        column=np.ascontiguousarray(values[tr,j]);digest=hashlib.sha256(column.tobytes()).digest()
        if digest in seen and np.array_equal(column,values[tr,seen[digest]]):continue
        seen[digest]=j;keep.append(int(j))
    keep=np.array(keep,int);a=(values[:,keep]-mu[keep])/sd[keep]
    if len(keep):
        if len(keep)>len(tr):
            # Small dual eigenproblem; unwhitened principal-component scores.
            vals,u=np.linalg.eigh(a[tr]@a[tr].T/len(tr));order=np.argsort(-vals,kind='stable');vals=vals[order];u=u[:,order]
            rank=min(4,int(np.sum(vals>max(1e-10,vals[0]*1e-10))),len(tr)-1)
            load=(a[tr].T@u[:,:rank])/np.sqrt(len(tr)*vals[:rank])
        else:
            cov=a[tr].T@a[tr]/len(tr)
            vals,vec=np.linalg.eigh(cov);order=np.argsort(-vals,kind='stable');vals=vals[order];vec=vec[:,order]
            rank=min(4,int(np.sum(vals>max(1e-10,vals[0]*1e-10))),len(tr)-1);load=vec[:,:rank]
        sign=np.sign(load[np.argmax(abs(load),axis=0),np.arange(rank)]);sign[sign==0]=1;load*=sign
    else:rank=0;load=np.zeros((0,0));vals=np.zeros(0)
    state=dict(training_rows=tr,raw_keys=names,raw_value_ids=ids,raw_missing_indicator_ids=missing_ids,median=median,
        expanded_keys=keys,expanded_keep=keep,mean=mu[keep],scale=sd[keep],loadings=load,rank=rank,
        measurable_fraction=support,deleted_for_support=[names[j] for j in np.flatnonzero(~eligible)],
        nonzero_eigenvalues=vals[:rank],whiten=False,
        measurement_only=not any(continuous[j] for j in keep),degenerate=rank==0)
    return state,a@load

class Learner:
    def __init__(self,d):
        self.d=d;self.store=Store(d.patients.index);self.version=sha(ROOT/'source/learning.py')+':'+self.store.version
        self.bone_cache={};self.generator_cache={};self.fusion_cache={}
    def bone(self,scope,kind):
        key=scope.key,kind
        if key in self.bone_cache:return self.bone_cache[key]
        if scope.depth==0:result=fit_original(self.d,scope.slot,kind)
        else:
            previous=[]
            if scope.depth==1:previous=original_context(self.d,scope.slot,kind,scope.inner)['previous']
            result=fit_node(self.d,scope.tr,scope.rows,scope.seed,kind,tuning_splits=scope.tuning,child_seeds=scope.child_seeds,
                prepared=scope.prepared,previous=previous,source_validation=False)
        self.bone_cache[key]=result;return result
    def bone_crossfit(self,scope,kind):
        full=self.bone(scope,kind);pos={int(r):i for i,r in enumerate(scope.tr)};train=np.full(len(scope.tr),np.nan);scopes=[]
        for child in scope.children():
            b=self.bone(child,kind);train[[pos[int(r)] for r in child.rows]]=b['logH'];scopes.append(b['scope'])
        assert np.isfinite(train).all()
        return dict(full,train_logH=train,crossfit_scopes=scopes)
    def raw_generator(self,scope,block,lam):
        out=ROOT/'models/generators'/scope.key/block;path=out/(str(lam)+'.pkl')
        if path.exists():
            b=undump(path);assert b['version']==self.version and np.array_equal(b['training_y'],self.d.y[scope.tr]);return b
        raw=self.store.get(scope.tr,block);st,x=pca_fit(raw,scope.tr)
        if st['rank']==0:
            model=None;eta=np.zeros(len(self.d.y));baseline=e.LogBreslow(eta[scope.tr],self.d.y[scope.tr]);logH=np.zeros(len(self.d.y))
        else:
            model=e.RidgeCox(lam).fit(x[scope.tr],self.d.y[scope.tr],np.ones(x.shape[1]));eta=model.predict(x)
            baseline=e.LogBreslow(eta[scope.tr],self.d.y[scope.tr]);logH=e.offset_values(dict(baseline=baseline),eta,self.d.tau)
        survival=e.survival(baseline,eta,self.d.grid)
        b=dict(version=self.version,scope=scope.key,training_rows=scope.tr,training_y=self.d.y[scope.tr],block=block,lambda_value=lam,
            state=st,model=model,baseline=baseline,all_survival=survival,all_logH=logH,
            representation_scope=self.store.scope(scope.tr),degenerate=st['rank']==0,measurement_only=st['measurement_only'])
        dump(path,b);return b
    def generator(self,scope,block):
        key=scope.key,block
        if key in self.generator_cache:return self.generator_cache[key]
        out=ROOT/'models/generators'/scope.key/block;path=out/'selection.pkl'
        if path.exists():
            selected=undump(path);assert selected['version']==self.version and np.array_equal(selected['training_y'],self.d.y[scope.tr])
        else:
            scores=[]
            for i,child in enumerate(scope.children()):
                for lam in [.1,.01]:
                    b=self.raw_generator(child,block,lam);s=b['all_survival'][child.rows]
                    scores.append(e.score(self.d,child.tr,child.rows,s,str(lam),i))
            chosen=choose(scores,['0.1','0.01']);selected=dict(version=self.version,choice=chosen,scores=scores,
                training_rows=scope.tr,training_y=self.d.y[scope.tr],complete_algorithm_selection=True)
            dump(path,selected);write(out/'selection.json',{k:v for k,v in selected.items() if k!='training_y'})
        b=self.raw_generator(scope,block,float(selected['choice']['candidate']));result=dict(b,selection=selected)
        self.generator_cache[key]=result;return result
    def generator_crossfit(self,scope,block):
        full=self.generator(scope,block);pos={int(r):i for i,r in enumerate(scope.tr)};train=np.full(len(scope.tr),np.nan);refs=[]
        for child in scope.children():
            # The child chooses its own lambda using its own grandchildren.
            b=self.generator(child,block);train[[pos[int(r)] for r in child.rows]]=b['all_logH'][child.rows];refs.append(dict(scope=child.key,choice=b['selection']['choice']))
        assert np.isfinite(train).all()
        mean=float(train.mean());sd=float(train.std())
        degenerate=full['degenerate'] or sd<=1e-12
        z=np.zeros(len(train)) if degenerate else (train-mean)/sd
        v=np.zeros(len(scope.rows)) if degenerate else (full['all_logH'][scope.rows]-mean)/sd
        return dict(train=z,validation=v,mean=mean,scale=sd,degenerate=degenerate,measurement_only=full['measurement_only'],
            full_scope=scope.key,child_selections=refs,block=block)
    def fusion_candidates(self,scope,kind,blocks):
        key=scope.key,kind,tuple(blocks)
        if key in self.fusion_cache:return self.fusion_cache[key]
        out=ROOT/'models/fusions'/scope.key/kind/('-'.join(blocks));path=out/'candidates.pkl'
        if path.exists():
            b=undump(path);assert b['version']==self.version and np.array_equal(b['training_y'],self.d.y[scope.tr]);self.fusion_cache[key]=b;return b
        bone=self.bone_crossfit(scope,kind);generators=[self.generator_crossfit(scope,k) for k in blocks]
        active=[g for g in generators if not g['degenerate']]
        fits={};survival={'OFF':bone['survival']}
        if active:
            xt=np.column_stack([g['train'] for g in active]);xv=np.column_stack([g['validation'] for g in active])
            for lam in [10.,1.,.1,.01]:
                model=e.RidgeCox(lam).fit(xt,self.d.y[scope.tr],np.ones(len(active)),bone['train_logH'])
                train_eta=bone['train_logH']+model.predict(xt);eta=bone['logH']+model.predict(xv)
                baseline=e.LogBreslow(train_eta,self.d.y[scope.tr]);s=e.survival(baseline,eta,self.d.grid)
                fits[str(lam)]=dict(model=model,baseline=baseline,training_eta=train_eta,validation_logH=e.offset_values(dict(baseline=baseline),eta,self.d.tau))
                survival[str(lam)]=s
        else:
            for lam in [10.,1.,.1,.01]:fits[str(lam)]=dict(degenerate=True);survival[str(lam)]=bone['survival']
        b=dict(version=self.version,training_rows=scope.tr,training_y=self.d.y[scope.tr],validation_rows=scope.rows,kind=kind,blocks=blocks,
            active_blocks=[g['block'] for g in active],generators=generators,backbone_scope=bone['scope'],
            backbone_crossfit_scopes=bone['crossfit_scopes'],fits=fits,survival=survival,degenerate=not active,OFF_exact=True)
        dump(path,b);self.fusion_cache[key]=b;return b
    def procedure(self,scope,kind,blocks):
        scores=[]
        for i,child in enumerate(scope.children()):
            candidates=self.fusion_candidates(child,kind,blocks)
            for key,s in candidates['survival'].items():scores.append(e.score(self.d,child.tr,child.rows,s,key,i))
        main=choose(scores,['OFF','10.0','1.0','0.1','0.01']);on=choose(scores,['10.0','1.0','0.1','0.01'])
        full=self.fusion_candidates(scope,kind,blocks)
        return dict(main_survival=full['survival'][main['candidate']],on_survival=full['survival'][on['candidate']],
            main=main,on=on,scores=scores,degenerate=full['degenerate'],active_blocks=full['active_blocks'],
            generators=full['generators'],scope=scope.key,representation_scope=self.store.scope(scope.tr),
            models=str(ROOT/'models/fusions'/scope.key/kind/('-'.join(blocks))/'candidates.pkl'))
    def prune(self):
        self.bone_cache.clear();self.generator_cache.clear();self.fusion_cache.clear();self.store.prune()
