"""Outcome-free cached assets and training-only additions to the frozen coarse representation."""
from methods import *
from features import ExtendedData as OriginalData, pca_fit
from scipy.sparse import csr_matrix, coo_matrix
from prior_experiment import sha
import features as old_features

ROOT = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923')
COHORT = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_motif_full_cohort_v1')

class Data(OriginalData):
    def __init__(self, assets=False):
        super().__init__()
        self.root_gg=np.array([self.anchor['global_groups'].index(tuple(k[:2])) for k in self.anchor['root_groups']])
        self.type_coarse=csr_matrix((self.anchor['multiplicity'],(self.anchor['type'],self.fine_parent)),
                                   shape=(self.k,self.coarse.shape[1]))
        assert np.array_equal(self.counts@self.type_coarse,self.coarse)
        if assets:
            meta=base.read(ROOT/'inputs/asset_manifest.json')
            assert meta['patients']==self.patients.index.tolist()
            for name in ['coverage','concentration','valid_fraction','root_empty','area_counts']:
                setattr(self,name,np.load(ROOT/'inputs'/(name+'.npy'),mmap_mode='r'))
            self.area_totals=np.asarray(self.area_counts@self.coarse_rootmat)
            assert (self.area_totals>=0).all() and np.array_equal(self.area_counts>0,self.coarse>0)

def local_family(type_bin,data):
    c=(type_bin@data.type_coarse).tocsr();den=(c@data.coarse_rootmat).toarray()
    assert np.array_equal(np.asarray(c.sum(0)).ravel(),np.asarray(type_bin.sum(0)).ravel()@data.type_coarse)
    valid=den>=5.;valid_den=np.where(valid,den,0).sum(0);all_den=den.sum(0)
    cc=c.tocoo();g=data.coarse_cg[cc.col];keep=valid[cc.row,g]
    cols=cc.col[keep];vals=cc.data[keep];d=den[cc.row[keep],g[keep]];n=data.coarse.shape[1]
    covered=np.bincount(cols,weights=d,minlength=n)
    count=np.bincount(cols,weights=vals,minlength=n)
    second=np.bincount(cols,weights=vals*vals/d,minlength=n)
    coverage=np.divide(covered,valid_den[data.coarse_cg],out=np.zeros(n),where=valid_den[data.coarse_cg]>0)
    concentration=np.divide(second,count,out=np.zeros(n),where=count>0)
    fraction=np.divide(valid_den,all_den,out=np.zeros_like(all_den),where=all_den>0)
    for x in [coverage,concentration,fraction]:assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1+1e-12
    return coverage,concentration,fraction,(all_den==0).astype(float)

def asset_patient(data,row):
    import time
    started=time.monotonic();patient=data.patients.index[row]
    tasks=pd.read_csv(COHORT/'manifests/tasks_356.tsv',sep='\t')
    wsis=tasks.loc[tasks.patient_id==patient,'wsi_id'].tolist();assert len(wsis)==1
    here=COHORT/'results/configurations/G/baseline'/wsis[0]
    names=['compact/types.parquet','compact/complete.json','support/complete.json']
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
    assert np.isfinite(xy).all()
    values=[]
    for origin in [0.,500.]:
        bins=np.floor((xy-origin)/1000).astype(np.int64);_,bi=np.unique(bins,axis=0,return_inverse=True)
        tb=coo_matrix((np.ones(len(ti)),(bi,ti)),shape=(int(bi.max())+1,data.k)).tocsr()
        assert np.array_equal(np.asarray(tb.sum(0)).ravel(),counts)
        values.append(local_family(tb,data))
    result={k:np.mean([v[i] for v in values],axis=0) for i,k in enumerate(['coverage','concentration','valid_fraction','root_empty'])}
    area_by_type=np.bincount(ti,weights=area.astype(float)*.25,minlength=data.k)
    result['area_counts']=np.asarray(area_by_type@data.type_coarse)
    assert np.array_equal(result['area_counts']>0,data.coarse[row]>0)
    # Independent rooted denominator calculation checks multiplicity including repeated states.
    mat=csr_matrix((data.anchor['multiplicity'],(data.anchor['type'],data.anchor['conditional_group'])),
                   shape=(data.k,len(data.anchor['root_groups'])))
    assert np.allclose(result['area_counts']@data.coarse_rootmat,area_by_type@mat,rtol=1e-12,atol=1e-6)
    target=ROOT/'inputs/patients'/f'{row:03d}.npz';target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,**result)
    receipt=dict(patient=patient,row=row,unique_loci=len(ti),seconds=time.monotonic()-started,inputs=inputs,
                 count_conservation=True,area_root_conservation=True,centroid_units='um',area_units='um2',result_sha256=sha(target))
    base.write(target.with_suffix('.json'),receipt);return dict(row=row,seconds=receipt['seconds'],loci=len(ti))

def finish_assets(data):
    names=['coverage','concentration','valid_fraction','root_empty','area_counts']
    records=[base.read(ROOT/'inputs/patients'/f'{i:03d}.json') for i in range(len(data.y))]
    for k in names:
        rows=[]
        for i,r in enumerate(records):
            p=ROOT/'inputs/patients'/f'{i:03d}.npz';assert r['result_sha256']==sha(p)
            with np.load(p) as f:rows.append(f[k])
        a=np.array(rows);assert np.isfinite(a).all();np.save(ROOT/'inputs'/(k+'.npy'),a)
    base.write(ROOT/'inputs/asset_manifest.json',dict(patients=data.patients.index.tolist(),source_inputs={p:h for r in records for p,h in r['inputs'].items()},
        unique_loci=sum(r['unique_loci'] for r in records),count_conservation=True,area_root_conservation=True,
        files={k:sha(ROOT/'inputs'/(k+'.npy')) for k in names},scales_um=[1000],origins_um=[0,500],minimum_root_opportunities=5,
        coarse_keys=data.coarse_keys,root_groups=data.anchor['root_groups'],feature_definition='PLAN.md directions 4 and 6'))

def raw(data,st,rows):
    kind=st['kind'];rows=np.asarray(rows);ids=st.get('ids')
    if kind=='root_marginal':
        count=data.anchor_totals['conditional'][rows];den=np.column_stack([count[:,data.root_gg==g].sum(1) for g in range(9)])
        p=np.broadcast_to(st['prior'],count.shape).copy();np.divide(count,den[:,data.root_gg],out=p,where=den[:,data.root_gg]>0)
        return np.column_stack([np.sqrt(p),den[:,data.root_gg]==0])
    if kind=='local_family':
        return np.column_stack([data.coverage[np.ix_(rows,ids)],data.concentration[np.ix_(rows,ids)],data.valid_fraction[rows],data.root_empty[rows]])
    if kind=='area':
        count=data.area_counts[np.ix_(rows,ids)];den=data.area_totals[np.ix_(rows,data.coarse_cg[ids])]
        p=np.broadcast_to(st['prior'],count.shape).copy();np.divide(count,den,out=p,where=den>0)
        assert p.min()>=0 and p.max()<=1+1e-12
        return np.sqrt(p)
    raise ValueError(kind)

def fit_bank(data,tr,name):
    if name in ['fine','coarse']:return old_features.bank_fit(data,tr,name)
    tr=np.asarray(tr);st=dict(kind=name);rank=2
    if name=='root_marginal':
        summed=data.anchor_totals['conditional'][tr].sum(0)
        den=np.bincount(data.root_gg,weights=summed);cats=np.bincount(data.root_gg)
        st['prior']=(summed+.5)/(den[data.root_gg]+.5*cats[data.root_gg]);groups=np.tile(data.root_gg,2)
    else:
        ids=np.flatnonzero((data.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
        st['ids']=ids
        if name=='local_family':groups=np.r_[data.coarse_gg[ids],data.coarse_gg[ids],data.root_gg,data.root_gg]
        elif name=='area':
            summed=np.asarray(data.area_counts[tr]).sum(0);den=np.bincount(data.coarse_cg,weights=summed);cats=np.bincount(data.coarse_cg)
            st['prior']=(summed[ids]+.5)/(den[data.coarse_cg[ids]]+.5*cats[data.coarse_cg[ids]])
            groups=data.coarse_gg[ids];rank=4
        else:raise ValueError(name)
    return pca_fit(raw(data,st,np.arange(len(data.y))),tr,groups,rank,st)

def transform(data,st,rows):
    if st['kind'] in ['coarse','conditional']:return old_features.bank_transform(data,st,rows)
    a=(raw(data,st,rows)[:,st['positions']]-st['mean'])/st['scale']
    return np.column_stack([a[:,b['positions']]@b['loadings'] for b in st['blocks']])
