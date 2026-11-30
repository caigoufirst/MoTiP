"""Outcome-free cached geometry summaries and training-only coarse/PCA transforms."""
from methods import *
from scipy.sparse import csr_matrix, coo_matrix
from prior_experiment import sha
COHORT=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_motif_full_cohort_v1')

class ExtendedData(Data):
    def __init__(self, spatial=True):
        super().__init__()
        states=[json.loads(x)['states'] for x in self.dictionary.canonical_json]
        keys=[]
        for j,t in enumerate(self.anchor['type']):
            g=self.anchor['conditional_group'][j];v,s,r=self.anchor['root_groups'][g]
            others=list(states[t]);others.remove(r)
            keys.append((v,s,r,tuple(sorted(others))))
        vocab={k:i for i,k in enumerate(sorted(set(keys)))}
        ci=np.array([vocab[k] for k in keys]);nc=len(vocab)
        matrix=csr_matrix((self.anchor['multiplicity'],(self.anchor['type'],ci)),shape=(self.k,nc))
        self.coarse=np.asarray(self.counts@matrix,float)
        self.coarse_keys=list(vocab)
        root_lookup={tuple(k):i for i,k in enumerate(self.anchor['root_groups'])}
        self.coarse_cg=np.array([root_lookup[k[:3]] for k in vocab])
        self.coarse_gg=np.array([self.anchor['global_groups'].index(k[:2]) for k in vocab])
        mat=csr_matrix((np.ones(nc),(np.arange(nc),self.coarse_cg)),shape=(nc,len(root_lookup)))
        assert np.array_equal(self.coarse@mat,self.anchor_totals['conditional'])
        if spatial:
            self.spatial_core=np.load(ROOT/'inputs/spatial_core.npy')
            self.spatial_control=np.load(ROOT/'inputs/spatial_control.npy')
            meta=base.read(ROOT/'inputs/spatial_manifest.json')
            assert meta['patients']==self.patients.index.tolist()
            assert self.spatial_core.shape==(len(self.y),36) and self.spatial_control.shape==(len(self.y),27)

def local_summaries(type_bin,data):
    """type_bin is a sparse unique-locus count table, centroid bin by fine type."""
    a=data.anchor; nr=len(a['type']);ng=len(a['root_groups'])
    incidence=csr_matrix((a['multiplicity'],(a['type'],np.arange(nr))),shape=(data.k,nr))
    c=(type_bin@incidence).tocsr()
    groupmat=csr_matrix((np.ones(nr),(np.arange(nr),a['conditional_group'])),shape=(nr,ng))
    den=(c@groupmat).toarray();valid=den>=5
    cc=c.tocoo();good=valid[cc.row,a['conditional_group'][cc.col]]
    row=cc.row[good];col=cc.col[good];count=cc.data[good]
    dg=den[row,a['conditional_group'][col]]
    rootden=(den*valid).sum(0);catcount=np.bincount(col,weights=count,minlength=nr)
    glob=np.divide(catcount,rootden[a['conditional_group']],out=np.zeros(nr),where=rootden[a['conditional_group']]>0)
    similarity=np.bincount(a['global_group'][col],weights=dg*np.sqrt(count/dg*glob[col]),minlength=9)
    rootgg=np.array([a['global_groups'].index(tuple(k[:2])) for k in a['root_groups']])
    goodn=np.bincount(rootgg,weights=rootden,minlength=9)
    alln=np.bincount(rootgg,weights=den.sum(0),minlength=9)
    hot=np.bincount(a['global_group'][col],weights=count*(count/dg>=2*glob[col]),minlength=9)
    tc=type_bin.tocoo(); nt=np.asarray(type_bin.sum(0)).ravel()
    concentration=np.bincount(data.gi[tc.col],weights=tc.data**2/nt[tc.col],minlength=9)
    tn=np.bincount(data.gi,weights=nt,minlength=9)
    bins=np.array([np.count_nonzero(np.asarray(type_bin[:,data.gi==g].sum(1))) for g in range(9)])
    divide=lambda x,y:np.divide(x,y,out=np.zeros(9),where=y>0)
    core=np.column_stack([np.clip(1-divide(similarity,goodn),0,1)*(goodn>0),divide(hot,goodn),divide(concentration,tn)])
    control=np.column_stack([divide(goodn,alln),np.log1p(bins),tn==0])
    assert np.isfinite(core).all() and np.isfinite(control).all()
    return core,control

def spatial_patient(data,row):
    import time
    start=time.monotonic();patient=data.patients.index[row]
    tasks=pd.read_csv(COHORT/'manifests/tasks_356.tsv',sep='\t')
    wsis=tasks.loc[tasks.patient_id==patient,'wsi_id'].tolist();assert len(wsis)==1
    here=COHORT/'results/configurations/G/baseline'/wsis[0]
    names=['compact/types.parquet','compact/complete.json','support/complete.json','support/type_support_summary.parquet']
    names+=['support/'+n+'.npy' for n in ['locus_type_numeric','footprint_area_px','x_moment2','y_moment2']]
    inputs={str(here/n):sha(here/n) for n in names}
    types=pd.read_parquet(here/'compact/types.parquet').sort_values('type_numeric')
    mapping=pd.Series(np.arange(data.k),index=data.dictionary.type_key)
    global_types=mapping.loc[types.type_key].to_numpy()
    numeric=np.load(here/'support/locus_type_numeric.npy');pos=np.searchsorted(types.type_numeric.to_numpy(),numeric)
    assert np.array_equal(types.type_numeric.to_numpy()[pos],numeric)
    ti=global_types[pos];counts=np.bincount(ti,minlength=data.k)
    assert np.array_equal(counts,data.counts[row])
    area=np.load(here/'support/footprint_area_px.npy');assert (area>0).all()
    xy=np.column_stack([np.load(here/('support/'+d+'_moment2.npy'))/(4.*area) for d in ['x','y']])
    cores=[];controls=[]
    for origin in [0.,500.]:
        bins=np.floor((xy-origin)/1000).astype(np.int64)
        _,bi=np.unique(bins,axis=0,return_inverse=True)
        tb=coo_matrix((np.ones(len(ti)),(bi,ti)),shape=(int(bi.max())+1,data.k)).tocsr()
        assert np.array_equal(np.asarray(tb.sum(0)).ravel(),counts)
        a,b=local_summaries(tb,data);cores.append(a);controls.append(b)
    support=pd.read_parquet(here/'support/type_support_summary.parquet')
    sg=data.gi[mapping.loc[support.type_key].to_numpy()]
    union=np.bincount(sg,weights=support.union_area_px,minlength=9)
    overlap=np.bincount(sg,weights=support.same_type_multi_locus_area_px,minlength=9)
    assert (overlap<=union).all()
    core=np.column_stack([np.mean(cores,axis=0),np.divide(overlap,union,out=np.zeros(9),where=union>0)])
    control=np.mean(controls,axis=0)
    result=dict(patient=patient,row=row,core=core.ravel().tolist(),control=control.ravel().tolist(),unique_loci=len(ti),
                inputs=inputs,count_conservation=True,seconds=time.monotonic()-start)
    base.write(ROOT/'inputs/patients'/f'{row:03d}.json',result)
    return dict(row=row,patient=patient,seconds=time.monotonic()-start)

def finish_spatial(data):
    records=[base.read(ROOT/'inputs/patients'/f'{i:03d}.json') for i in range(len(data.y))]
    core=np.array([r['core'] for r in records]);control=np.array([r['control'] for r in records])
    assert np.isfinite(core).all() and np.isfinite(control).all()
    assert core.min()>=0 and core.max()<=1+1e-12
    np.save(ROOT/'inputs/spatial_core.npy',core);np.save(ROOT/'inputs/spatial_control.npy',control)
    inputs={k:v for r in records for k,v in r['inputs'].items()}
    names=['hellinger','hot_mass','centroid_concentration','same_type_overlap']
    ctrl=['valid_opportunity_fraction','log_nonempty_bins','empty_group']
    base.write(ROOT/'inputs/spatial_manifest.json',dict(patients=data.patients.index.tolist(),source_inputs=inputs,
        unique_loci=sum(r['unique_loci'] for r in records),count_conservation=True,
        core_columns=[str(g)+':'+n for g in data.anchor['global_groups'] for n in names],
        control_columns=[str(g)+':'+n for g in data.anchor['global_groups'] for n in ctrl],
        feature_scope='unique-locus footprint centroids at fixed 1mm grids; exact same-type support overlap'))
    base.write(ROOT/'results/feature_audit.json',dict(patients=len(records),fine_rooted=len(data.anchor['type']),coarse_rooted=data.coarse.shape[1],
        groups=[dict(group=g,fine=int(sum(data.anchor['global_group']==g)),coarse=int(sum(data.coarse_gg==g))) for g in range(9)],
        coarse_count_conservation=True,spatial_count_conservation=True,
        mean_fine_prevalence=float(np.mean(data.counts>0)),mean_coarse_prevalence=float(np.mean(data.coarse>0))))

def pca_fit(a,tr,groups,maxrank,state):
    good,mu,sd=standardizer(a[tr]);state.update(positions=good,mean=mu,scale=sd,training_rows=np.asarray(tr),blocks=[])
    a=(a[:,good]-mu)/sd;groups=groups[good];scores=[];within=[];gg=[]
    for g in sorted(set(groups)):
        ids=np.flatnonzero(groups==g);xt=a[np.ix_(tr,ids)];n=len(tr)
        vals,u=eigh(xt@xt.T/n,subset_by_index=(max(0,n-maxrank),n-1),check_finite=False)
        order=np.argsort(-vals,kind='stable');vals=vals[order];u=u[:,order]
        keep=vals>max(1e-10,vals.max()*1e-10);vals=vals[keep];u=u[:,keep]
        if not len(vals):continue
        load=xt.T@u/(np.sqrt(n)*vals)
        sign=np.sign(load[np.argmax(abs(load),axis=0),np.arange(len(vals))]);sign[sign==0]=1;load*=sign
        z=a[:,ids]@load;assert np.allclose(z[tr].std(0),1,rtol=1e-7,atol=1e-9)
        state['blocks'].append(dict(group=int(g),positions=ids,loadings=load,eigenvalues=vals))
        scores.append(z);within.extend(range(len(vals)));gg.extend([g]*len(vals))
    state.update(within=np.array(within),factor_groups=np.array(gg))
    return state,np.column_stack(scores) if scores else np.empty((len(a),0))

def coarse_raw(data,state,rows):
    ids=state['ids'];count=data.coarse[np.ix_(rows,ids)]
    den=data.anchor_totals['conditional'][np.ix_(rows,data.coarse_cg[ids])]
    raw=np.broadcast_to(state['prior'],count.shape).copy();np.divide(count,den,out=raw,where=den>0)
    assert np.isfinite(raw).all() and raw.max()<=1+1e-12
    return np.sqrt(raw)

def additional_fit(data,tr,kind):
    if kind=='coarse':
        ids=np.flatnonzero((data.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
        summed=data.coarse[tr].sum(0);cg=data.coarse_cg
        den=np.bincount(cg,weights=summed);categories=np.bincount(cg)
        state=dict(kind=kind,ids=ids,prior=(summed[ids]+.5)/(den[cg[ids]]+.5*categories[cg[ids]]))
        raw=coarse_raw(data,state,np.arange(len(data.y)));groups=data.coarse_gg[ids];rank=4
    else:
        raw=getattr(data,kind);state=dict(kind=kind);groups=np.zeros(raw.shape[1],int);rank=6 if kind=='spatial_core' else 2
    return pca_fit(raw,tr,groups,rank,state)

def additional_transform(data,state,rows):
    raw=coarse_raw(data,state,rows) if state['kind']=='coarse' else getattr(data,state['kind'])[rows]
    a=(raw[:,state['positions']]-state['mean'])/state['scale']
    return np.column_stack([a[:,b['positions']]@b['loadings'] for b in state['blocks']])
