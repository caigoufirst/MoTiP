"""Outcome-free area refinements, exact shared support and deduplicated geometry."""
from methods import *
from features import pca_fit
from previous_area_features import Data as PreviousData, fit_bank as previous_fit, transform as previous_transform, raw as previous_raw, COHORT
from scipy.sparse import csr_matrix, coo_matrix
from prior_experiment import sha
import sqlite3,time
from collections import defaultdict
import pyarrow.parquet as pq
ROOT=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_area_refinement_v1_20260923')
PREV=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923')
NAMES=['power05','power075','shared','geometry_contact','geometry_distance','area_local_coverage','area_local_concentration','area_local_valid_fraction']
WEIGHTED=['area','power05','power075','shared']

class Data(PreviousData):
    def __init__(self,assets=False):
        super().__init__(assets=True)
        self.weighted={'area':self.area_counts};self.weighted_totals={'area':self.area_totals}
        if assets:
            am=base.read(ROOT/'inputs/asset_manifest.json');assert am['patients']==self.patients.index.tolist()
            for name in NAMES:setattr(self,name,np.load(ROOT/'inputs'/(name+'.npy'),mmap_mode='r'))
            for name in WEIGHTED[1:]:
                a=getattr(self,name);self.weighted[name]=a;self.weighted_totals[name]=np.asarray(a@self.coarse_rootmat)
                assert np.array_equal(a>0,self.coarse>0)

def union_length(segments):
    """Axis-aligned closed segments: endpoints have zero length."""
    lines=defaultdict(list)
    for x0,y0,x1,y1 in segments:
        assert (x0==x1) != (y0==y1)
        key=(0,y0) if y0==y1 else (1,x0);lo,hi=sorted((x0,x1) if y0==y1 else (y0,y1));lines[key].append((lo,hi))
    length=0
    for intervals in lines.values():
        left=right=None
        for lo,hi in sorted(intervals):
            if right is None:left,right=lo,hi
            elif lo<=right:right=max(right,hi)
            else:length+=right-left;left,right=lo,hi
        length+=right-left
    return length

def shared_area(here,ti,area,data,inputs):
    paths=[here/'support'/n for n in ['atoms.parquet','atom_locus_offsets.npy','atom_loci.i64']]
    inputs.update({str(p):sha(p) for p in paths})
    atoms=pd.read_parquet(paths[0],columns=['atom_id','area_px']).sort_values('atom_id');assert np.array_equal(atoms.atom_id,np.arange(len(atoms)))
    ao=np.load(paths[1]);al=np.memmap(paths[2],mode='r',dtype=np.int64)
    assert len(ao)==len(atoms)+1 and ao[0]==0 and ao[-1]==len(al)
    n=data.coarse.shape[1];out=np.zeros(n);original=np.zeros(n);union=np.zeros(data.coarse_rootmat.shape[1]);locus_area=np.zeros(len(ti))
    for start in range(0,len(atoms),1024):
        stop=min(start+1024,len(atoms));offset=ao[start:stop+1];ids=al[int(offset[0]):int(offset[-1])]
        ix=np.repeat(np.arange(stop-start),np.diff(offset));aa=atoms.area_px.to_numpy()[start:stop].astype(float)*.25
        assert np.all((ids[1:]>ids[:-1]) | (ix[1:]!=ix[:-1]))
        locus_area+=np.bincount(ids,weights=aa[ix],minlength=len(ti))
        tb=coo_matrix((np.ones(len(ids)),(ix,ti[ids])),shape=(stop-start,data.k)).tocsr()
        c=(tb@data.type_coarse).tocoo();d=(c.tocsr()@data.coarse_rootmat).toarray();g=data.coarse_cg[c.col]
        original+=np.bincount(c.col,weights=aa[c.row]*c.data,minlength=n)
        out+=np.bincount(c.col,weights=aa[c.row]*c.data/d[c.row,g],minlength=n)
        union+=((d>0)*aa[:,None]).sum(0)
    assert np.array_equal(locus_area,area)
    assert np.allclose(original,np.asarray(np.bincount(ti,weights=area,minlength=data.k)@data.type_coarse),rtol=1e-12,atol=1e-6)
    err=float(np.max(abs(out@data.coarse_rootmat-union)));assert np.allclose(out@data.coarse_rootmat,union,rtol=1e-11,atol=1e-6)
    assert np.all(out<=original+1e-6)
    return out,dict(atom_memberships=len(al),atoms=len(atoms),shared_conservation_error_um2=err,unshared_root_area=float(original.sum()),shared_root_area=float(out.sum()))

def geometry(here,ti,area,data,inputs):
    db=here/'graph.sqlite';windows_path=here/'compact/windows.parquet';inputs[str(db)]=sha(db);inputs[str(windows_path)]=sha(windows_path)
    windows=pd.read_parquet(windows_path);wm=dict(zip(windows.window_id,windows.window_ordinal))
    con=sqlite3.connect('file:'+str(db)+'?mode=ro&immutable=1',uri=True);edges={};segments=0
    for wid,a,b,relation,length,dist,witness in con.execute("SELECT window_id,a,b,relation,length_px,distance_sq,CASE WHEN relation='C' THEN witness_json ELSE NULL END FROM edges"):
        if relation=='C':
            seg=json.loads(witness)['segments_px'];assert union_length(seg)==length;segments+=len(seg);value=(1,seg,int(length))
        else:assert relation=='P' and 0<=dist<=224**2;value=(2,int(dist))
        edges[(int(wm[wid]),a,b)]=value
    con.close();cache={};values=np.zeros((len(ti),2));seen=np.zeros(len(ti),bool);duplicates=naive=dedup=0
    for path in sorted((here/'compact/loci').glob('*.parquet')):
        inputs[str(path)]=sha(path)
        for batch in pq.ParquetFile(path).iter_batches(columns=['locus_id','a','b','c','relation_code','window_ordinals']):
            for row in batch.to_pylist():
                lid=row['locus_id'];assert not seen[lid];seen[lid]=True
                ww=tuple(sorted(row['window_ordinals']));assert len(ww)==len(set(ww));parents=[row['a'],row['b'],row['c']];code=row['relation_code'];contact=0.;distances=[]
                for j,(u,v) in enumerate([(0,1),(0,2),(1,2)]):
                    rel=(code//(3**j))%3
                    if rel==0:continue
                    a,b=parents[u],parents[v];assert 0<=a<b;key=(a,b,rel,ww)
                    if key not in cache:
                        ee=[edges[(w,a,b)] for w in ww];assert all(e[0]==rel for e in ee);duplicates+=len(ee)-1
                        if rel==1:
                            total=sum(e[2] for e in ee);unique=union_length(s for e in ee for s in e[1]);assert 0<unique<=total
                            cache[key]=unique;naive+=total;dedup+=unique
                        else:cache[key]=np.sqrt(min(e[1] for e in ee))
                    if rel==1:contact+=cache[key]
                    else:distances.append(cache[key])
                scale=np.sqrt(area[lid]/.25)
                values[lid]=[np.log1p(contact/scale),np.log1p(np.mean(distances)/scale) if distances else 0.]
    assert seen.all() and np.isfinite(values).all()
    out=[np.asarray(np.bincount(ti,weights=area*values[:,j],minlength=data.k)@data.type_coarse) for j in range(2)]
    return out,dict(graph_edges=len(edges),contact_segments=segments,unique_pair_windowsets=len(cache),repeated_window_edge_records=duplicates,naive_contact_px=naive,union_contact_px=dedup,
                   geometry_definition='per locus witness union contact; minimum cached P distance per pair')

def local_area(ti,xy,area,data):
    result=[];n=data.coarse.shape[1]
    for origin in [0.,500.]:
        _,bi=np.unique(np.floor((xy-origin)/1000).astype(np.int64),axis=0,return_inverse=True);shape=(int(bi.max())+1,data.k)
        count=coo_matrix((np.ones(len(ti)),(bi,ti)),shape=shape).tocsr()@data.type_coarse
        ca=(coo_matrix((area,(bi,ti)),shape=shape).tocsr()@data.type_coarse).tocsr();den=(ca@data.coarse_rootmat).toarray()
        valid=(count@data.coarse_rootmat).toarray()>=5.;validden=np.where(valid,den,0).sum(0);allden=den.sum(0)
        c=ca.tocoo();g=data.coarse_cg[c.col];keep=valid[c.row,g];col=c.col[keep];v=c.data[keep];d=den[c.row[keep],g[keep]]
        covered=np.bincount(col,weights=d,minlength=n);mass=np.bincount(col,weights=v,minlength=n);second=np.bincount(col,weights=v*v/d,minlength=n)
        cov=np.divide(covered,validden[data.coarse_cg],out=np.zeros(n),where=validden[data.coarse_cg]>0)
        conc=np.divide(second,mass,out=np.zeros(n),where=mass>0);frac=np.divide(validden,allden,out=np.zeros_like(allden),where=allden>0)
        for a in [cov,conc,frac]:assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1+1e-12
        result.append((cov,conc,frac))
    return [np.mean([v[i] for v in result],axis=0) for i in range(3)]

def asset_patient(data,row):
    started=time.monotonic();patient=data.patients.index[row];tasks=pd.read_csv(COHORT/'manifests/tasks_356.tsv',sep='\t')
    wsis=tasks.loc[tasks.patient_id==patient,'wsi_id'].tolist();assert len(wsis)==1;here=COHORT/'results/configurations/G/baseline'/wsis[0]
    names=['compact/types.parquet','compact/complete.json','support/complete.json']+['support/'+n+'.npy' for n in ['locus_type_numeric','footprint_area_px','x_moment2','y_moment2']]
    inputs={str(here/n):sha(here/n) for n in names};types=pd.read_parquet(here/'compact/types.parquet').sort_values('type_numeric')
    mapping=pd.Series(np.arange(data.k),index=data.dictionary.type_key);gt=mapping.loc[types.type_key].to_numpy()
    num=np.load(here/'support/locus_type_numeric.npy');pos=np.searchsorted(types.type_numeric.to_numpy(),num);assert np.array_equal(types.type_numeric.to_numpy()[pos],num)
    ti=gt[pos];assert np.array_equal(np.bincount(ti,minlength=data.k),data.counts[row])
    px=np.load(here/'support/footprint_area_px.npy');assert (px>0).all();area=px.astype(float)*.25
    xy=np.column_stack([np.load(here/('support/'+d+'_moment2.npy'))/(4.*px) for d in ['x','y']])
    assert np.array_equal(np.asarray(np.bincount(ti,weights=area,minlength=data.k)@data.type_coarse),data.area_counts[row])
    out={name:np.asarray(np.bincount(ti,weights=area**power,minlength=data.k)@data.type_coarse) for name,power in [('power05',.5),('power075',.75)]}
    out['shared'],sr=shared_area(here,ti,area,data,inputs);geo,gr=geometry(here,ti,area,data,inputs);out.update(zip(['geometry_contact','geometry_distance'],geo))
    out.update(zip(NAMES[-3:],local_area(ti,xy,area,data)))
    target=ROOT/'inputs/patients'/f'{row:03d}.npz';target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,**out)
    receipt=dict(patient=patient,row=row,unique_loci=len(ti),seconds=time.monotonic()-started,inputs=inputs,shared=sr,geometry=gr,result_sha256=sha(target))
    base.write(target.with_suffix('.json'),receipt);return dict(row=row,seconds=receipt['seconds'],loci=len(ti))

def finish_assets(data):
    records=[base.read(ROOT/'inputs/patients'/f'{i:03d}.json') for i in range(len(data.y))]
    for name in NAMES:
        rows=[]
        for i,r in enumerate(records):
            p=ROOT/'inputs/patients'/f'{i:03d}.npz';assert r['result_sha256']==sha(p)
            with np.load(p) as f:rows.append(f[name])
        a=np.array(rows);assert np.isfinite(a).all();np.save(ROOT/'inputs'/(name+'.npy'),a)
    base.write(ROOT/'inputs/asset_manifest.json',dict(patients=data.patients.index.tolist(),source_inputs={p:h for r in records for p,h in r['inputs'].items()},unique_loci=sum(r['unique_loci'] for r in records),
        files={n:sha(ROOT/'inputs'/(n+'.npy')) for n in NAMES},coarse_keys=data.coarse_keys,root_groups=data.anchor['root_groups'],feature_definition='protocol/PLAN.md',shared_conservation=True,
        contact_window_duplicates_removed=True,total_repeated_window_edge_records=sum(r['geometry']['repeated_window_edge_records'] for r in records),
        naive_contact_px=sum(r['geometry']['naive_contact_px'] for r in records),union_contact_px=sum(r['geometry']['union_contact_px'] for r in records)))

def raw(data,st,rows):
    kind=st['kind'];rows=np.asarray(rows);ids=st.get('ids')
    if kind in WEIGHTED:
        count=data.weighted[kind][np.ix_(rows,ids)];den=data.weighted_totals[kind][np.ix_(rows,data.coarse_cg[ids])]
        p=np.broadcast_to(st['prior'],count.shape).copy();np.divide(count,den,out=p,where=den>0);assert p.min()>=0 and p.max()<=1+1e-12;return np.sqrt(p)
    if kind=='geometry':
        den=data.area_counts[np.ix_(rows,ids)];cols=[]
        for j,name in enumerate(['geometry_contact','geometry_distance']):
            v=np.broadcast_to(st['prior'][j],den.shape).copy();np.divide(getattr(data,name)[np.ix_(rows,ids)],den,out=v,where=den>0);cols.append(v)
        return np.column_stack(cols)
    if kind=='area_local':return np.column_stack([data.area_local_coverage[np.ix_(rows,ids)],data.area_local_concentration[np.ix_(rows,ids)],data.area_local_valid_fraction[rows],data.root_empty[rows]])
    return previous_raw(data,st,rows)

def fit_bank(data,tr,name):
    if name in ['fine','coarse']:return previous_fit(data,tr,name)
    tr=np.asarray(tr);ids=np.flatnonzero((data.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
    st=dict(kind=name,ids=ids);rank=2
    if name in WEIGHTED:
        s=np.asarray(data.weighted[name][tr]).sum(0);den=np.bincount(data.coarse_cg,weights=s);cats=np.bincount(data.coarse_cg)
        st['prior']=(s[ids]+.5)/(den[data.coarse_cg[ids]]+.5*cats[data.coarse_cg[ids]]);groups=data.coarse_gg[ids];rank=6 if name=='area' else 4
    elif name=='geometry':
        den=data.area_totals[tr].sum(0);prior=[]
        for k in ['geometry_contact','geometry_distance']:
            s=np.asarray(getattr(data,k)[tr]).sum(0);num=np.bincount(data.coarse_cg,weights=s);prior.append(np.divide(num,den,out=np.zeros_like(num),where=den>0)[data.coarse_cg[ids]])
        st['prior']=np.array(prior);groups=np.tile(data.coarse_gg[ids],2)
    elif name=='area_local':groups=np.r_[data.coarse_gg[ids],data.coarse_gg[ids],data.root_gg,data.root_gg]
    else:raise ValueError(name)
    return pca_fit(raw(data,st,np.arange(len(data.y))),tr,groups,rank,st)

def transform(data,st,rows):
    if st['kind'] in ['coarse','conditional']:return previous_transform(data,st,rows)
    a=(raw(data,st,rows)[:,st['positions']]-st['mean'])/st['scale'];return np.column_stack([a[:,b['positions']]@b['loadings'] for b in st['blocks']])
