"""Training-scope spatial correlation, stable Ward modules, exact R/D/SPACE, spatial null."""
from runtime import *
f=legacy();np=f.np
from scipy.cluster.hierarchy import linkage,cut_tree
from sklearn.metrics import adjusted_rand_score,silhouette_score

def correlation(p,edges):
    k=p.shape[1];out=np.full((k,k),np.nan)
    if not len(edges):return out
    ids=np.unique(edges);n=len(ids)
    if n<20:return out
    mu=p[ids].mean(0);x=p-mu;ss=np.square(x[ids]).sum(0);valid=ss>1e-24
    cross=x[edges[:,0]].T@x[edges[:,1]];cross=(cross+cross.T)*(n/(2*len(edges)))
    den=np.sqrt(ss[:,None]*ss[None,:]);mask=valid[:,None]&valid[None,:]
    np.divide(cross,den,out=out,where=mask)
    return out

def average_corr(corr,weights,active):
    c=corr[:,active][:,:,active];finite=np.isfinite(c);support=np.einsum('n,nij->ij',weights,finite)
    num=np.einsum('n,nij->ij',weights,np.nan_to_num(c,nan=0.))
    good=support>=max(5,int(np.ceil(.1*weights.sum())))
    mean=np.zeros(support.shape);np.divide(num,support,out=mean,where=good)
    return mean,good,support

def ward(x,k):
    if len(x)<=k or not np.isfinite(x).all() or np.max(np.ptp(x,axis=0),initial=0)<=1e-12:return None
    labels=cut_tree(linkage(x,method='ward',metric='euclidean'),n_clusters=k).ravel()
    if len(np.unique(labels))!=k:return None
    return labels

def fit_modules(corr,area_fractions,tr,leaf_keys,scope):
    tr=np.asarray(tr,int);n=len(tr);min_support=max(10,int(np.ceil(.1*n)))
    active=np.flatnonzero((area_fractions[tr]>=.001).sum(0)>=min_support)
    weights=np.ones(n);c,meas,support=average_corr(corr[tr],weights,active)
    candidates=[];rng=np.random.default_rng(seed_for(scope,'module_bootstrap'))
    boot_weights=[np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(20)]
    boot_matrices=[average_corr(corr[tr],w,active)[0] for w in boot_weights]
    for k in range(2,min(8,len(active)-1)+1):
        labels=ward(c,k)
        if labels is None:
            candidates.append(dict(k=k,qualified=False,reason='degenerate_profiles'));continue
        sil=float(silhouette_score(c,labels));aris=[]
        for mat in boot_matrices:
            lab=ward(mat,k)
            if lab is not None:aris.append(float(adjusted_rand_score(labels,lab)))
        ps=[int((area_fractions[tr][:,active[labels==j]].sum(1)>=.001).sum()) for j in range(k)]
        median=float(np.median(aris)) if aris else None
        qualified=len(aris)>=16 and median>=.75 and sil>=.05 and min(ps)>=min_support
        candidates.append(dict(k=k,labels=labels,silhouette=sil,bootstrap_ARI=aris,valid_bootstraps=len(aris),
            degenerate_bootstraps=20-len(aris),median_ARI=median,patient_support=ps,qualified=qualified))
    good=[v for v in candidates if v['qualified']]
    if good:
        best=max(v['silhouette'] for v in good);chosen=min((v for v in good if v['silhouette']>=best-.001),key=lambda v:v['k'])
        labels=chosen['labels'];status='separated'
    else:labels=np.zeros(len(active),int);status='structure_not_separated' if len(active) else 'OTHER_only'
    groups=[sorted([leaf_keys[active[i]] for i in np.flatnonzero(labels==j)]) for j in sorted(set(labels))]
    groups=sorted(groups);mapping=np.full(len(leaf_keys),len(groups),int)
    for i,key in enumerate(leaf_keys):
        for j,g in enumerate(groups):
            if key in g:mapping[i]=j
    keys=['M:'+'|'.join(g) for g in groups]+['OTHER']
    return dict(scope=scope,training_rows=tr,leaf_keys=leaf_keys,active=active,mean_correlation=np.where(meas,c,np.nan),clustering_profiles=c,
        measurable_mask=meas,measurable_patient_counts=support,candidates=candidates,module_members=groups,
        module_keys=keys,leaf_to_module=mapping,selected_k=len(groups),status=status,
        min_patient_support=min_support,OTHER_is_support_class=True)

def module_features(raw,p,edges,dictionary):
    assert np.isfinite(raw['window_locus_equivalents']).all(), 'input_unknown: nonfinite locus equivalents'
    assert np.isfinite(raw['window_area_um2']).all() and (raw['window_area_um2']>0).all(), 'input_unknown: invalid D area'
    mapping=dictionary['leaf_to_module'];keys=dictionary['module_keys'];m=len(keys)
    g=np.zeros((len(p),m))
    for s,j in enumerate(mapping):g[:,j]+=p[:,s]
    assert np.allclose(g.sum(1),1.,rtol=0,atol=1e-12)
    best=g.max(1);ties=g>=best[:,None]-1e-12;assigned=np.argmax(ties,axis=1)
    # Canonical member keys are ordered; OTHER follows active groups under the same frozen order.
    area=raw['window_area_um2'];A=np.bincount(assigned,weights=area,minlength=m)
    R=A/area.sum();N=np.zeros((m,9));np.add.at(N,assigned,raw['window_locus_equivalents'])
    D=np.full_like(N,np.nan);np.divide(N,A[:,None]/1e6,out=D,where=A[:,None]>0)
    assert np.allclose(N.sum(0),raw['locus_counts'],rtol=1e-12,atol=1e-8)
    assert np.allclose(np.nansum(A[:,None]/1e6*D,axis=0),raw['locus_counts'],rtol=1e-12,atol=1e-8)
    assert abs(A.sum()-area.sum())<1e-8 and abs(R.sum()-1)<1e-12
    present=(A>0).astype(float)
    Moran=np.full(m,np.nan)
    if len(edges):
        # Moran's I uses the same eligible nonisolated equal-window support as correlation.
        ids=np.unique(edges);x=g-g[ids].mean(0);den=np.square(x[ids]).sum(0)
        num=2*(x[edges[:,0]]*x[edges[:,1]]).sum(0)
        np.divide(len(ids)/(2*len(edges))*num,den,out=Moran,where=den>1e-24)
    transitions=[];pairs=[]
    for a in range(m):
        for b in range(a,m):
            pairs.append((a,b))
            if len(edges):
                lab=np.sort(assigned[edges],axis=1);transitions.append(float(np.mean((lab[:,0]==a)&(lab[:,1]==b))))
            else:transitions.append(np.nan)
    if len(edges):assert abs(sum(transitions)-1)<1e-12
    blocks={
        'R':dict(values=np.r_[np.sqrt(R),present],keys=[f'R:{k}' for k in keys]+[f'present:{k}' for k in keys],indicator=np.r_[np.zeros(m,bool),np.ones(m,bool)]),
        'D':dict(values=np.r_[np.log2(1+D).ravel(),present],keys=[f'D:{k}:{v}:{s}' for k in keys for v,s in raw['groups']]+[f'present:{k}' for k in keys],indicator=np.r_[np.zeros(9*m,bool),np.ones(m,bool)]),
        'SPACE':dict(values=np.r_[Moran,transitions,present],keys=[f'Moran:{k}' for k in keys]+[f'transition:{keys[a]}:{keys[b]}' for a,b in pairs]+[f'present:{k}' for k in keys],indicator=np.r_[np.zeros(m+len(pairs),bool),np.ones(m,bool)])}
    return blocks,dict(A_um2=A,N=N,D_per_mm2=D,R=R,Moran=Moran,transition=transitions,window_soft_scores=g,
        soft_score_area_mean_composition_diagnostic=np.average(g,axis=0,weights=area),
        assigned=assigned,tie_area_um2=float(area[ties.sum(1)>1].sum()),OTHER_area_um2=float(A[-1]),
        Moran_status=['measured' if np.isfinite(x) else ('no_W_edges' if not len(edges) else 'constant_score_on_nonisolated_windows') for x in Moran],
        transition_status='measured' if len(edges) else 'no_W_edges',
        density_status=np.where(A[:,None]==0,'no_module',np.where(N==0,'measurable_zero','measured')).tolist())

def spatial_null_reference(edges,n,scope,patient,base_seed):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(edges):return edges.copy(),dict(edges=0,swaps=0,attempts=0,exchangeable_edge_fraction=0.,partial_null=True)
    _,cc=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(n,n)),directed=False)
    rng=np.random.default_rng(seed_for(scope,patient,'W_null',seed=base_seed));result=[];stats=[];exchangeable=0
    for comp in np.unique(cc):
        ix=np.flatnonzero(cc[edges[:,0]]==comp)
        if not len(ix):continue
        ee=[tuple(map(int,v)) for v in edges[ix]];es=set(ee);adj={int(v):set() for v in np.flatnonzero(cc==comp)}
        for a,b in ee:adj[a].add(b);adj[b].add(a)
        success=attempts=0;changed=set();m=len(ee)
        if m>=2:
            while success<10*m and attempts<100*m:
                attempts+=1;i,j=rng.choice(m,2,replace=False);a,b=ee[i];c,d=ee[j]
                if rng.integers(2):c,d=d,c
                if len({a,b,c,d})<4:continue
                ab=tuple(sorted((a,b)));cd=tuple(sorted((c,d)));ac=tuple(sorted((a,c)));bd=tuple(sorted((b,d)))
                if ac in es or bd in es:continue
                adj[a].remove(b);adj[b].remove(a);adj[c].remove(d);adj[d].remove(c)
                adj[a].add(c);adj[c].add(a);adj[b].add(d);adj[d].add(b)
                # Only components containing changed endpoints can be separated by this swap.
                seen={a};front=[a];need={b,c,d}
                while front and need:
                    u=front.pop()
                    for v in adj[u]:
                        if v not in seen:seen.add(v);front.append(v);need.discard(v)
                if need:
                    adj[a].remove(c);adj[c].remove(a);adj[b].remove(d);adj[d].remove(b)
                    adj[a].add(b);adj[b].add(a);adj[c].add(d);adj[d].add(c);continue
                es.remove(ab);es.remove(cd);es.add(ac);es.add(bd);ee[i]=ac;ee[j]=bd;success+=1;changed.update([int(i),int(j)])
        if success:exchangeable+=len(changed)
        result.extend(ee);stats.append(dict(component=int(comp),edges=m,successful_swaps=success,attempts=attempts,changed_edge_slots=len(changed),target_met=success>=10*m))
    result=np.array(sorted(result),int).reshape(-1,2)
    assert len(result)==len(edges) and len(set(map(tuple,result)))==len(result)
    assert np.array_equal(np.bincount(result.ravel(),minlength=n),np.bincount(edges.ravel(),minlength=n))
    _,newcc=connected_components(coo_matrix((np.ones(len(result)),(result[:,0],result[:,1])),shape=(n,n)),directed=False)
    assert adjusted_rand_score(cc,newcc)==1
    fraction=exchangeable/len(edges)
    return result,dict(components=stats,edges=len(edges),exchangeable_edge_fraction=fraction,partial_null=fraction<.5,
        swaps=sum(s['successful_swaps'] for s in stats),attempts=sum(s['attempts'] for s in stats))

def spatial_null(edges,n,scope,patient,base_seed):
    """Same registered graph constraints; compiled exact BFS avoids Python graph scans."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(edges):return edges.copy(),dict(edges=0,swaps=0,attempts=0,exchangeable_edge_fraction=0.,partial_null=True)
    library=ctypes.CDLL(str(ROOT/'source/null_kernel.so'))
    kernel=library.connected_swaps
    pointer=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    kernel.argtypes=[pointer,ctypes.c_int64,ctypes.c_int64,ctypes.c_uint64,pointer];kernel.restype=ctypes.c_int
    _,cc=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(n,n)),directed=False)
    result=[];stats=[];exchangeable=0
    for comp in np.unique(cc):
        ix=np.flatnonzero(cc[edges[:,0]]==comp)
        if not len(ix):continue
        ee=np.ascontiguousarray(edges[ix],dtype=np.int64);values=np.zeros(3,np.int64)
        seed=seed_for(scope,patient,int(comp),'W_null',seed=base_seed)
        assert kernel(ee,len(ee),n,seed,values)==0
        success,attempts,changed=map(int,values);exchangeable+=changed;result.extend(ee)
        stats.append(dict(component=int(comp),edges=len(ee),successful_swaps=success,attempts=attempts,
            changed_edge_slots=changed,target_met=success>=10*len(ee),derived_seed=seed))
    result=np.array(sorted(map(tuple,result)),int).reshape(-1,2)
    assert len(result)==len(edges) and len(set(map(tuple,result)))==len(result)
    assert np.array_equal(np.bincount(result.ravel(),minlength=n),np.bincount(edges.ravel(),minlength=n))
    _,newcc=connected_components(coo_matrix((np.ones(len(result)),(result[:,0],result[:,1])),shape=(n,n)),directed=False)
    assert adjusted_rand_score(cc,newcc)==1
    fraction=exchangeable/len(edges)
    return result,dict(components=stats,edges=len(edges),exchangeable_edge_fraction=fraction,partial_null=fraction<.5,
        swaps=sum(s['successful_swaps'] for s in stats),attempts=sum(s['attempts'] for s in stats),
        engine='C++17 mt19937_64; uniform distinct edge pair and orientation; exact BFS connectivity',
        kernel_sha256=sha(ROOT/'source/null_kernel.so'))
