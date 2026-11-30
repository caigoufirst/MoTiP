"""Weighted within-S MORPH/TOP/MT roles; no outcomes, heldout fitting or outer-score selection."""
from runtime import *
f=legacy();np=f.np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score

def weighted_median(x,w):
    good=np.isfinite(x)&(w>0)
    if not good.any():return np.nan
    v=x[good];ww=w[good];ix=np.argsort(v,kind='stable')
    return float(v[ix[np.searchsorted(np.cumsum(ww[ix]),.5*ww.sum())]])

def fit_transform(x,w,rank):
    good=w>0;x=x[good];w=w[good];w=w/w.sum()
    median=np.array([weighted_median(v,w) for v in x.T]);ids=np.flatnonzero(np.isfinite(median))
    if not len(ids):return dict(ids=ids,median=np.zeros(0),mean=np.zeros(0),scale=np.zeros(0),loadings=np.zeros((0,0)),rank=0)
    a=np.where(np.isfinite(x[:,ids]),x[:,ids],median[ids]);mu=w@a;sd=np.sqrt(w@((a-mu)**2))
    keep=sd>1e-12;ids=ids[keep];a=a[:,keep];mu=mu[keep];sd=sd[keep]
    if not len(ids):return dict(ids=ids,median=median[ids],mean=mu,scale=sd,loadings=np.zeros((0,0)),rank=0)
    a=(a-mu)/sd;cov=a.T@(a*w[:,None]);eig,vec=np.linalg.eigh(cov);order=np.argsort(-eig,kind='stable');eig=eig[order];vec=vec[:,order]
    k=min(rank,int(np.sum(eig>max(1e-10,eig[0]*1e-10))),len(x)-1)
    load=vec[:,:k];sign=np.sign(load[np.argmax(abs(load),axis=0),np.arange(k)]);sign[sign==0]=1;load*=sign
    return dict(ids=ids,median=median[ids],mean=mu,scale=sd,loadings=load,rank=k,eigenvalues=eig[:k])

def transform(x,st):
    a=x[:,st['ids']];a=np.where(np.isfinite(a),a,st['median'])
    return ((a-st['mean'])/st['scale'])@st['loadings']

def role_inputs(raw,indices=None):
    H=raw['H'];U=raw['UNI32'];G=raw['G']
    if indices is not None:H=H[indices];U=U[indices];G=G[indices]
    M=np.column_stack([H,U]);T=G.copy()
    # H is already transformed once in measure.py. Centralities and signed UNI remain signed/linear.
    T[:,7:49]=np.sqrt(T[:,7:49])
    return M,T

def fit_branch(M,T,w,mode):
    if mode=='M':
        a=fit_transform(M,w,8);return dict(mode=mode,M=a),transform(M,a)
    if mode=='T':
        b=fit_transform(T,w,8);return dict(mode=mode,T=b),transform(T,b)
    a=fit_transform(M,w,4);b=fit_transform(T,w,4);u=transform(M,a);v=transform(T,b)
    energy=[float(np.sum(w*np.sum(z*z,axis=1))/w.sum()) for z in [u,v]]
    scales=[np.sqrt(v) if v>1e-24 else 1. for v in energy]
    return dict(mode='MT',M=a,T=b,energy=energy,scales=scales),np.column_stack([u/scales[0],v/scales[1]])*np.sqrt(.5)

def apply_branch(M,T,st):
    if st['mode']=='M':return transform(M,st['M'])
    if st['mode']=='T':return transform(T,st['T'])
    return np.column_stack([transform(M,st['M'])/st['scales'][0],transform(T,st['T'])/st['scales'][1]])*np.sqrt(.5)

def nearest(x,centers):
    if len(centers)==1:return np.zeros(len(x),int)
    return np.argmin(np.sum((x[:,None,:]-centers[None,:,:])**2,axis=2),axis=1)

def canonical_centers(c):
    if c.shape[1]==0:return c
    return c[np.lexsort(tuple(c[:,j] for j in reversed(range(c.shape[1]))))]

def learn_roles(raws,tr,mode,scope):
    tr=np.asarray(tr,int);sample=[];counts=[];patients=[];states=[];Ms=[];Ts=[]
    # Fixed 500 area-probability draws per patient; merge repeated observations into weights.
    for r in tr:
        raw=raws[r];a=raw['observation_area_um2'];rng=np.random.default_rng(seed_for(scope,raw['patient'],'role_sample'))
        drawn=rng.choice(len(a),size=500,replace=True,p=a/a.sum());ix,c=np.unique(drawn,return_counts=True)
        M,T=role_inputs(raw,ix);Ms.append(M);Ts.append(T);counts.extend(c/500);patients.extend([r]*len(ix));states.extend(raw['observation_state'][ix]);sample.extend(zip([int(r)]*len(ix),ix.tolist()))
    M=np.vstack(Ms);T=np.vstack(Ts);weights=np.array(counts);patient=np.array(patients);state=np.array(states)
    models=[];n=len(tr);min_support=max(5,int(np.ceil(.05*n)))
    for s in range(20):
        ix=np.flatnonzero(state==s);keys=[sample[i] for i in ix]
        if not len(ix):
            models.append(dict(state=s,k=1,status='unseen_training_state',transform=None,centers=None,candidates=[]));continue
        ms,ts,w=M[ix],T[ix],weights[ix];p=patient[ix]
        st,z=fit_branch(ms,ts,w,mode)
        rng=np.random.default_rng(seed_for(scope,mode,s,'role_anchors'))
        anchor=np.sort(rng.choice(len(ix),size=min(512,len(ix)),replace=False,p=w/w.sum()))
        # Real full-observation area is used for role support, not sampled counts.
        fullM=[];fullT=[];fullP=[];fullA=[];fullD=[]
        for r in tr:
            raw=raws[r];i=np.flatnonzero(raw['observation_state']==s)
            if not len(i):continue
            u,v=role_inputs(raw,i);fullM.append(u);fullT.append(v);fullP.extend([r]*len(i));fullA.extend(raw['observation_area_um2'][i]);fullD.extend([raw['window_area_um2'].sum()]*len(i))
        fm=np.vstack(fullM);ft=np.vstack(fullT);fp=np.array(fullP);fa=np.array(fullA);fw=fa/np.array(fullD);fz=apply_branch(fm,ft,st)
        boot_rng=np.random.default_rng(seed_for(scope,mode,s,'role_patient_bootstrap'))
        bootstrap=[]
        for j in range(10):
            draw=boot_rng.choice(tr,size=n,replace=True);mult=np.bincount(draw,minlength=len(raws));bw=w*mult[p]
            if np.count_nonzero(bw)>1:
                bst,bz=fit_branch(ms,ts,bw,mode);anchor_z=apply_branch(ms[anchor],ts[anchor],bst)
                bootstrap.append((bw,bst,bz,anchor_z))
            else:bootstrap.append(None)
        candidates=[]
        for k in [2,3]:
            if z.shape[1]==0 or len(z)<=k or len(np.unique(z,axis=0))<k:
                candidates.append(dict(k=k,qualified=False,reason='insufficient_nonzero_rank_or_distinct_samples'));continue
            km=KMeans(n_clusters=k,random_state=11,n_init=20,algorithm='lloyd').fit(z,sample_weight=w)
            centers=canonical_centers(km.cluster_centers_);anchor_labels=nearest(z[anchor],centers)
            if len(np.unique(anchor_labels))<2 or len(np.unique(anchor_labels))>=len(anchor_labels):
                candidates.append(dict(k=k,qualified=False,reason='degenerate_silhouette_anchors'));continue
            sil=float(silhouette_score(z[anchor],anchor_labels));labels=nearest(fz,centers)
            fraction=np.bincount(labels,weights=fw,minlength=k)/fw.sum();ps=[]
            for role in range(k):
                num=np.bincount(fp,weights=fa*(labels==role),minlength=len(raws));den=np.bincount(fp,weights=fa,minlength=len(raws))
                ps.append(int(np.sum((num>=.01*den)&(den>0))))
            aris=[]
            for b in bootstrap:
                if b is None:continue
                bw,bst,bz,az=b;good=bw>0
                if bz.shape[1]==0 or np.count_nonzero(good)<k or len(np.unique(bz[good],axis=0))<k:continue
                bkm=KMeans(n_clusters=k,random_state=11,n_init=20,algorithm='lloyd').fit(bz[good],sample_weight=bw[good])
                lab=nearest(az,bkm.cluster_centers_)
                if len(np.unique(lab))<k:continue
                aris.append(float(adjusted_rand_score(anchor_labels,lab)))
            median=float(np.median(aris)) if aris else None
            qualified=bool(fraction.min()>=.05 and min(ps)>=min_support and len(aris)>=8 and median>=.75 and sil>=.05)
            candidates.append(dict(k=k,centers=centers,silhouette=sil,role_area_fraction=fraction,patient_support=ps,
                bootstrap_ARI=aris,valid_bootstraps=len(aris),degenerate_bootstraps=10-len(aris),median_ARI=median,qualified=qualified))
        good=[v for v in candidates if v['qualified']]
        if good:
            best=max(v['silhouette'] for v in good);ch=min([v for v in good if v['silhouette']>=best-.001],key=lambda v:v['k']);centers=ch['centers'];k=ch['k'];status='separated'
        else:centers=np.average(z,weights=w,axis=0)[None,:];k=1;status='single_role_fallback'
        models.append(dict(state=s,k=k,status=status,transform=st,centers=centers,candidates=candidates,
            sampling_keys=keys,sample_weights=w,anchor_keys=[keys[i] for i in anchor],actual_rank=z.shape[1]))
    return dict(scope=scope,training_rows=tr,mode=mode,models=models,sampling='500 replacement area draws per patient; repeated rows merged',
        bootstrap_sampling='patient resampling of fixed scope observation sample; transformations refitted',
        full_assignment=True,metadata_transforms_applied_once=True,min_patient_support=min_support)

def assign_roles(raw,dictionary):
    counts=[v['k'] for v in dictionary['models']];offset=np.r_[0,np.cumsum(counts)]
    labels=np.zeros(len(raw['observation_state']),int);leafkeys=[]
    for model in dictionary['models']:
        s=model['state'];ix=np.flatnonzero(raw['observation_state']==s)
        leafkeys.extend([f'S{s:02d}:R{j:02d}' for j in range(model['k'])])
        if not len(ix):continue
        if model['k']==1:lab=np.zeros(len(ix),int)
        else:
            M,T=role_inputs(raw,ix);z=apply_branch(M,T,model['transform']);lab=nearest(z,model['centers'])
        labels[ix]=offset[s]+lab
    area=np.zeros((len(raw['window_area_um2']),offset[-1]));np.add.at(area,(raw['observation_window'],labels),raw['observation_area_um2'])
    assert np.allclose(area.sum(1),raw['window_area_um2'],rtol=0,atol=1e-8)
    return area/raw['window_area_um2'][:,None],leafkeys,labels
