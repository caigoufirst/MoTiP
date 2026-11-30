"""Root-preserving representations; every learned statistic uses training rows."""
from methods import *
import legacy_features as legacy
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedGroupKFold

class ExtendedData(legacy.ExtendedData):
    def __init__(self):
        super().__init__(spatial=False)
        self.sites=np.array([p.split('-')[1] for p in self.patients.index])
        self.splits=[dict(s,evaluation='development') for s in self.splits]
        cv=StratifiedGroupKFold(5,shuffle=True,random_state=20260924)
        for i,(tr,te) in enumerate(cv.split(np.zeros(len(self.y)),self.y['event'],self.sites)):
            inn=StratifiedGroupKFold(3,shuffle=True,random_state=20260924+101+i)
            inner=[dict(train=tr[a].tolist(),validation=tr[b].tolist()) for a,b in inn.split(tr,self.y['event'][tr],self.sites[tr])]
            self.splits.append(dict(repeat=0,fold=i,train=tr.tolist(),test=te.tolist(),inner=inner,evaluation='source'))
        coarse_lookup={k:i for i,k in enumerate(self.coarse_keys)}
        root_lookup={tuple(k):i for i,k in enumerate(self.anchor['root_groups'])}
        self.fine_parent=[]
        for j,t in enumerate(self.anchor['type']):
            v,s,r=self.anchor['root_groups'][self.anchor['conditional_group'][j]]
            states=list(json.loads(self.dictionary.canonical_json.iloc[t])['states']);states.remove(r)
            self.fine_parent.append(coarse_lookup[(v,s,r,tuple(sorted(states)))])
        self.fine_parent=np.array(self.fine_parent)
        mids=[];ti=[]
        for t,row in enumerate(self.dictionary.itertuples()):
            obj=json.loads(row.canonical_json);states=obj['states'];degree=np.zeros(len(states),int);contact=degree.copy()
            for pair,edge in zip(obj['pair_order'],obj['edge_codes']):
                assert edge in (0,1,2)
                for j in pair:degree[j]+=int(edge!=0);contact[j]+=int(edge==1)
            roots=np.flatnonzero(degree==2) if row.shape=='open_path' else range(len(states))
            for r in roots:
                other=tuple(sorted(states[:r]+states[r+1:]))
                mids.append((row.view,row.shape,int(states[r]),other,int(contact[r])));ti.append(t)
        self.middle_keys=sorted(set(mids));lookup={k:i for i,k in enumerate(self.middle_keys)}
        mi=np.array([lookup[k] for k in mids]);mat=csr_matrix((np.ones(len(ti)),(ti,mi)),shape=(self.k,len(lookup)))
        self.middle=np.asarray(self.counts@mat)
        self.middle_parent=np.array([coarse_lookup[k[:4]] for k in self.middle_keys])
        self.middle_cg=np.array([root_lookup[k[:3]] for k in self.middle_keys])
        self.middle_gg=np.array([self.anchor['global_groups'].index(k[:2]) for k in self.middle_keys])
        parentmat=csr_matrix((np.ones(len(lookup)),(np.arange(len(lookup)),self.middle_parent)),shape=(len(lookup),len(coarse_lookup)))
        assert np.array_equal(self.middle@parentmat,self.coarse)
        rootmat=csr_matrix((np.ones(len(lookup)),(np.arange(len(lookup)),self.middle_cg)),shape=(len(lookup),len(root_lookup)))
        assert np.array_equal(self.middle@rootmat,self.anchor_totals['conditional'])
        self.views=sorted(set(k[0] for k in self.coarse_keys));self.states=sorted(set(k[2] for k in self.coarse_keys))
        nv,ns=len(self.views),len(self.states)
        self.neighbors=np.zeros((len(self.y),nv,ns,ns));self.allowed=np.zeros((nv,ns,ns),bool)
        indices=[]
        for i,k in enumerate(self.coarse_keys):
            v,s,r,others=k;vi=self.views.index(v);ri=self.states.index(r);oi=[self.states.index(s) for s in others]
            if s=='dyad':
                self.neighbors[:,vi,ri,oi[0]]=self.coarse[:,i];self.allowed[vi,ri,oi[0]]=True
            indices.append((vi,ri,oi[0],oi[-1],int(len(others)==2 and oi[0]!=oi[1])))
        self.background_indices=np.array(indices).T
        self.higher=np.array([k[1]!='dyad' for k in self.coarse_keys])
        self.coarse_rootmat=csr_matrix((np.ones(len(self.coarse_keys)),(np.arange(len(self.coarse_keys)),self.coarse_cg)),shape=(len(self.coarse_keys),len(root_lookup)))
        self.opportunity=np.column_stack([np.log1p(self.anchor_totals['conditional']),self.anchor_totals['conditional']==0])

def pca_fit(raw,tr,groups,rank,state,screen=None,offset=None,data=None):
    tr=np.asarray(tr);good,mu,sd=standardizer(raw[tr]);a=(raw[:,good]-mu)/sd;groups=groups[good]
    if screen is not None:
        score=cox_scores(a[tr],data.y[tr],offset)
        selected=[]
        for g in sorted(set(groups)):
            ix=np.flatnonzero(groups==g);n=min(len(ix),max(8,int(np.ceil(screen*len(ix)))))
            selected.extend(ix[np.argsort(-score[ix],kind='stable')[:n]])
        selected=np.array(sorted(selected),int)
        state['screening']=dict(fraction=screen,scores=score,eligible_positions=good.copy(),selected_positions=selected,
                                clinical_conditioned=offset is not None,offset=None if offset is None else np.array(offset))
        good=good[selected];mu=mu[selected];sd=sd[selected];a=a[:,selected];groups=groups[selected]
    state.update(positions=good,mean=mu,scale=sd,training_rows=tr.copy(),blocks=[])
    scores=[];within=[];gg=[]
    for g in sorted(set(groups)):
        ix=np.flatnonzero(groups==g);xt=a[np.ix_(tr,ix)];n=len(tr);gram=xt@xt.T/n
        first=min(rank,4)
        vals,u=eigh(gram,subset_by_index=(max(0,n-first),n-1),check_finite=False)
        order=np.argsort(-vals,kind='stable');vals=vals[order];u=u[:,order]
        if rank==6:
            ev,eu=eigh(gram,subset_by_index=(max(0,n-6),n-1),check_finite=False)
            order=np.argsort(-ev,kind='stable');ev=ev[order];eu=eu[:,order]
            assert np.allclose(vals,ev[:4],rtol=1e-10,atol=1e-9)
            vals=np.r_[vals,ev[4:]];u=np.column_stack([u,eu[:,4:]])
        keep=vals>max(1e-10,vals.max()*1e-10);vals=vals[keep];u=u[:,keep]
        if not len(vals):continue
        load=xt.T@u/(np.sqrt(n)*vals)
        sign=np.sign(load[np.argmax(abs(load),axis=0),np.arange(len(vals))]);sign[sign==0]=1;load*=sign
        z=a[:,ix]@load;assert np.allclose(z[tr].std(0),1,rtol=1e-7,atol=1e-9)
        state['blocks'].append(dict(group=int(g),positions=ix,loadings=load,eigenvalues=vals))
        scores.append(z);within.extend(range(len(vals)));gg.extend([g]*len(vals))
    state.update(within=np.array(within,int),factor_groups=np.array(gg,int))
    return state,np.column_stack(scores) if scores else np.empty((len(raw),0))

def cox_scores(x,y,offset=None):
    eta=np.zeros(len(y)) if offset is None else np.asarray(offset)
    times=np.unique(y['time'][y['event']]);deaths=np.array([sum(y['event']&(y['time']==t)) for t in times])
    lp=np.where(y['time'][None,:]>=times[:,None],eta,-np.inf)
    p=np.exp(lp-logsumexp(lp,axis=1)[:,None]);mean=p@x
    u=x.T@(y['event'].astype(float)-deaths@p)
    info=deaths@(p@(x*x)-mean*mean)
    return np.divide(abs(u),np.sqrt(np.maximum(info,0)),out=np.zeros(x.shape[1]),where=info>1e-12)

def background_expected(data,state,rows):
    d=data.neighbors[rows];q=(d+state['neighbor_prior'])/(d.sum(-1,keepdims=True)+1.)
    vi,ri,sa,sb,diff=data.background_indices
    mass=q[:,vi,ri,sa]*q[:,vi,ri,sb]*np.where(diff,2.,1.)
    den=np.asarray(mass@data.coarse_rootmat)
    assert (den>0).all()
    expected=mass/den[:,data.coarse_cg]
    assert np.allclose(expected@data.coarse_rootmat,1,atol=1e-12)
    return expected

def raw_transform_new(data,state,rows):
    kind=state['kind'];ids=state.get('ids');rows=np.asarray(rows)
    if kind=='opportunity':return data.opportunity[rows]
    if kind=='detail':
        count=np.asarray(data.counts[np.ix_(rows,data.anchor['type'][ids])],float)*data.anchor['multiplicity'][ids]
        parent=data.fine_parent[ids];family=data.coarse[np.ix_(rows,parent)]
        den=data.anchor_totals['conditional'][np.ix_(rows,data.anchor['conditional_group'][ids])]
        return np.divide(count-family*state['composition'],den,out=np.zeros_like(count),where=den>0)
    bank='middle' if kind=='middle' else 'coarse';count=getattr(data,bank)[np.ix_(rows,ids)]
    cg=getattr(data,bank+'_cg')[ids];den=data.anchor_totals['conditional'][np.ix_(rows,cg)]
    alpha=state['kappa'][cg];p=np.broadcast_to(state['prior'],count.shape).copy()
    np.divide(count+alpha*state['prior'],den+alpha,out=p,where=den+alpha>0)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<1+1e-12
    raw=np.sqrt(p)
    if kind=='background':
        expect=background_expected(data,state,rows)[:,ids];high=data.higher[ids]
        raw[:,high]-=np.sqrt(expect[:,high]);raw[(den==0)&high[None,:]]=0.
    return raw

def bank_fit(data,tr,name,offset=None):
    if name=='fine':return factor_fit(data,tr,'conditional',0.,4)
    if name=='coarse':return legacy.additional_fit(data,tr,'coarse')
    tr=np.asarray(tr);kind=name.split(':')[0];state=dict(kind=kind,name=name);rank=4;screen=None
    if kind=='opportunity':
        raw=data.opportunity;groups=np.zeros(raw.shape[1],int);rank=2
    elif kind=='detail':
        eligible=(data.counts[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr))))
        ids=np.flatnonzero(eligible[data.anchor['type']]);fp=data.fine_parent
        summed=np.asarray(data.counts[tr],float).sum(0)[data.anchor['type']]*data.anchor['multiplicity']
        families=np.bincount(fp,weights=summed,minlength=data.coarse.shape[1]);nc=np.bincount(fp,minlength=data.coarse.shape[1])
        comp=(summed+.5)/(families[fp]+.5*nc[fp])
        assert np.allclose(np.bincount(fp,weights=comp),1,atol=1e-12)
        state.update(ids=ids,composition=comp[ids],full_composition=comp)
        raw=raw_transform_new(data,state,np.arange(len(data.y)));groups=data.anchor['global_group'][ids];rank=2
    else:
        bank='middle' if kind=='middle' else 'coarse';values=getattr(data,bank);cg=getattr(data,bank+'_cg');gg=getattr(data,bank+'_gg')
        ids=np.flatnonzero((values[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
        summed=values[tr].sum(0);den=np.bincount(cg,weights=summed);categories=np.bincount(cg)
        strength=float(name.split(':')[1]) if kind=='smooth' else 0.
        totals=data.anchor_totals['conditional'][tr]
        kappa=np.array([np.median(v[v>0]) if np.any(v>0) else 1. for v in totals.T])*strength
        state.update(ids=ids,prior=(summed[ids]+.5)/(den[cg[ids]]+.5*categories[cg[ids]]),kappa=kappa,strength=strength)
        if kind=='background':
            sums=data.neighbors[tr].sum(0)+.5*data.allowed
            state['neighbor_prior']=sums/sums.sum(-1,keepdims=True)
            assert np.isfinite(state['neighbor_prior']).all()
        if kind=='rank6':rank=6
        if kind=='spca':screen=float(name.split(':')[1])
        raw=raw_transform_new(data,state,np.arange(len(data.y)));groups=gg[ids]
    return pca_fit(raw,tr,groups,rank,state,screen=screen,offset=offset if kind=='spca' else None,data=data)

def bank_transform(data,state,rows):
    if state['kind']=='conditional':return factor_transform(data,state,rows)
    if state['kind']=='coarse':return legacy.additional_transform(data,state,rows)
    raw=raw_transform_new(data,state,rows);a=(raw[:,state['positions']]-state['mean'])/state['scale']
    return np.column_stack([a[:,b['positions']]@b['loadings'] for b in state['blocks']])
