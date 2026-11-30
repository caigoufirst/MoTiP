"""Train-only context contrasts, CLR balances and perturbation-specific penalties."""
from common import *
from methods import standardizer,eigh

def attach(d):
    m=read(ROOT/'inputs/asset_manifest.json');assert m['patients']==d.patients.index.tolist()
    d.context={v:{s:np.load(ROOT/'inputs'/(v+'_'+s+'.npy'),mmap_mode='r') for s in
        ['area_high','area_valid','count_high','count_valid','D']} for v in VARIANTS}
    d.context_totals={v:{s:np.asarray(d.context[v][s]@d.coarse_rootmat) for s in
        ['area_high','area_valid','count_high','count_valid']} for v in VARIANTS}
    return d

def initial_state(d,tr,kind):
    tr=np.asarray(tr);ids=np.flatnonzero((d.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
    mass=np.asarray(d.area_counts[tr]).sum(0);den=np.bincount(d.coarse_cg,weights=mass,minlength=len(d.root_gg))
    k=np.bincount(d.coarse_cg,minlength=len(d.root_gg))
    prior=(mass+.5)/(den[d.coarse_cg]+.5*k[d.coarse_cg])
    st=dict(kind=kind,ids=ids,prior=prior,training_rows=tr.copy())
    if kind=='CLR':
        prob=np.divide(mass,den[d.coarse_cg],out=1/k[d.coarse_cg].astype(float),where=den[d.coarse_cg]>0)
        st['clr_prior']=.99*prob+.01/k[d.coarse_cg]
        nr=d.anchor_totals['conditional'][tr].sum(0)
        unit=np.divide(den,nr,out=np.ones(len(den)),where=nr>0)
        st['kappa']=5*np.maximum(unit,1e-12)
        assert np.allclose(st['clr_prior']@d.coarse_rootmat,1,atol=1e-12)
    return st

def raw(d,st,variant='r500'):
    ids=st['ids'];kind=st['kind'];n=len(d.y);cg=d.coarse_cg[ids]
    if kind=='CLR':
        pp=(d.area_counts+st['kappa'][d.coarse_cg]*st['clr_prior'])/(d.area_totals[:,d.coarse_cg]+st['kappa'][d.coarse_cg])
        assert np.all(pp>0) and np.allclose(pp@d.coarse_rootmat,1,atol=1e-10)
        lp=np.log(pp);cats=np.bincount(d.coarse_cg);center=(lp@d.coarse_rootmat)/cats
        out=lp[:,ids]-center[:,cg]
        assert np.max(abs((lp-center[:,d.coarse_cg])@d.coarse_rootmat))<1e-8
        return out
    a=d.context[variant];t=d.context_totals[variant]
    nh=t['count_high'];nl=np.maximum(t['count_valid']-nh,0.)
    total=d.anchor_totals['conditional']
    frac=np.divide(t['count_valid'],total,out=np.zeros_like(total),where=total>0)
    flags=[frac,(nh<=1e-12).astype(float),(nl<=1e-12).astype(float)]
    if kind=='P':
        gh=t['area_high'][:,cg];gl=np.maximum(t['area_valid']-t['area_high'],0.)[:,cg]
        globalp=np.broadcast_to(st['prior'][ids],(n,len(ids))).copy()
        np.divide(d.area_counts[:,ids],d.area_totals[:,cg],out=globalp,where=d.area_totals[:,cg]>0)
        vals=[]
        for mass,den,num in [(a['area_high'][:,ids],gh,nh[:,cg]),
                             (np.maximum(a['area_valid'][:,ids]-a['area_high'][:,ids],0.),gl,nl[:,cg])]:
            p=globalp.copy();np.divide(mass,den,out=p,where=den>0)
            r=num/(num+5.);vals.append(np.sqrt(np.clip(r*p+(1-r)*globalp,0,1)))
        out=vals[0]-vals[1]
    elif kind=='D':
        denh=a['D'][:,0,None];denl=np.maximum(a['D'][:,1,None]-denh,0.)
        x=a['count_high'][:,ids];y=np.maximum(a['count_valid'][:,ids]-x,0.)
        hi=np.divide(x,denh,out=np.zeros_like(x),where=denh>1e-12)
        lo=np.divide(y,denl,out=np.zeros_like(y),where=denl>1e-12)
        out=np.log1p(hi)-np.log1p(lo)
    else:raise ValueError(kind)
    ans=np.column_stack([out,*flags]);assert np.isfinite(ans).all();return ans

def pca(a,tr,groups,rank,st):
    good,mu,sd=standardizer(a[tr]);z=(a[:,good]-mu)/sd;groups=groups[good]
    st.update(positions=good,mean=mu,scale=sd,blocks=[]);xx=[]
    for g in sorted(set(groups)):
        ix=np.flatnonzero(groups==g);xt=z[np.ix_(tr,ix)];n=len(tr);gram=xt@xt.T/n
        vals,u=eigh(gram,subset_by_index=(max(0,n-rank),n-1),check_finite=False)
        vals=vals[::-1];u=u[:,::-1];keep=vals>max(1e-10,vals.max()*1e-10);vals=vals[keep];u=u[:,keep]
        if not len(vals):continue
        load=xt.T@u/(np.sqrt(n)*vals)
        sign=np.sign(load[np.argmax(abs(load),axis=0),np.arange(len(vals))]);sign[sign==0]=1;load*=sign
        scores=z[:,ix]@load;assert np.max(abs(scores[tr].T@scores[tr]/n-np.eye(len(vals))))<1e-7
        st['blocks'].append(dict(group=int(g),positions=ix,loadings=load,eigenvalues=vals));xx.append(scores)
    assert xx;return st,np.column_stack(xx)

def transform(d,st,variant=None):
    variant=variant or st.get('variant','r500');a=raw(d,st,variant)
    z=(a[:,st['positions']]-st['mean'])/st['scale']
    return np.column_stack([z[:,b['positions']]@b['loadings'] for b in st['blocks']])

class Banks:
    def __init__(self,d,tr,out):self.d=d;self.tr=np.asarray(tr);self.out=out;self.cache={}
    def one(self,kind,variant='r500'):
        key=kind+'_'+variant;p=self.out/(key+'.pkl')
        if key in self.cache:return self.cache[key]
        if p.exists():
            saved=undump(p);st=saved['state'];assert np.array_equal(st['training_rows'],self.tr)
            x=saved['scores'];u=saved.get('instability')
        else:
            st=initial_state(self.d,self.tr,kind);st['variant']=variant;a=raw(self.d,st,variant)
            groups=np.zeros(a.shape[1],int) if kind=='CLR' else np.r_[self.d.coarse_gg[st['ids']],np.tile(self.d.root_gg,3)]
            st,x=pca(a,self.tr,groups,12 if kind=='CLR' else 2,st);u=None
            dump(p,dict(state=st,scores=x,instability=u))
        self.cache[key]=(st,x,u);return st,x,u
    def instability(self,kind):
        key=kind+'_r500';st,x,u=self.one(kind)
        if u is None:
            if kind=='CLR':u=np.zeros(x.shape[1])
            else:u=np.mean([np.mean((transform(self.d,st,v)[self.tr]-x[self.tr])**2,axis=0) for v in PERTURB],axis=0)
            assert np.isfinite(u).all() and np.all(u>=0)
            self.cache[key]=(st,x,u);dump(self.out/(key+'.pkl'),dict(state=st,scores=x,instability=u))
        return u
    def design(self,block,rank=0,adaptive=False):
        parts=[];pen=[];refs=[]
        names=[]
        if block.startswith('PD'):names=['P','D']
        elif block.startswith('P'):names=['P']
        elif block.startswith('D'):names=['D']
        variant='r1000' if block.endswith('1000') else 'r500'
        for kind in names:
            st,x,_=self.one(kind,variant);parts.append(x);refs.append(dict(path=str(self.out/(kind+'_'+variant+'.pkl')),columns=list(range(x.shape[1]))))
            u=self.instability(kind) if adaptive else np.zeros(x.shape[1]);pen.extend(1+4*u/(1+u))
        if rank:
            st,x,_=self.one('CLR');assert x.shape[1]>=rank
            parts.append(x[:,:rank]);pen.extend(np.ones(rank));refs.append(dict(path=str(self.out/'CLR_r500.pkl'),columns=list(range(rank))))
        assert parts;return np.column_stack(parts),np.asarray(pen),refs
