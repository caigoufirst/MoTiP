"""Outcome-free postprocessing of frozen G20 maps and motif locus centroids."""
from common import *
from scipy.signal import fftconvolve
from scipy.ndimage import map_coordinates
DATA=None

def field(a,radius):
    k=int(np.ceil(radius/112.));yy,xx=np.mgrid[-k:k+1,-k:k+1]
    kernel=((xx*112.)**2+(yy*112.)**2<=radius**2).astype(float)
    mass=np.array([np.maximum(fftconvolve(v,kernel,mode='same'),0.) for v in a])
    mass[mass<1e-6]=0.;total=mass.sum(0);probs=np.divide(mass,total[None],out=np.zeros_like(mass),where=total[None]>0)
    ent=-np.sum(probs*np.log(np.maximum(probs,1e-300)),axis=0)/np.log(20.)
    assert ent.min()>-1e-12 and ent.max()<1+1e-12
    return np.clip(ent,0,1),total,float(kernel.sum()*112.**2),kernel

def sample(ent,total,capacity,xy,shift):
    coords=np.array([(xy[:,1]+shift[1]-56.)/112.,(xy[:,0]+shift[0]-56.)/112.])
    den=map_coordinates(total,coords,order=1,mode='constant',cval=0.,prefilter=False)
    h=np.clip(map_coordinates(ent,coords,order=1,mode='constant',cval=0.,prefilter=False),0,1)
    valid=(den>=.2*capacity).astype(float)
    return h*valid,valid

def one(row):
    d=DATA;dest=ROOT/'inputs/patients'/f'{row:03d}.npz';receipt=dest.with_suffix('.json')
    if receipt.exists():assert sha(dest)==read(receipt)['sha256'];return read(receipt)
    started=time.monotonic();tasks=pd.read_csv(e.nf.COHORT/'manifests/tasks_356.tsv',sep='\t').set_index('patient_id')
    t=tasks.loc[d.patients.index[row]];here=e.nf.COHORT/'results/configurations/G/baseline'/t.wsi_id
    paths=[Path(t.assignment_path),here/'compact/types.parquet']+[here/'support'/(s+'.npy') for s in ['locus_type_numeric','footprint_area_px','x_moment2','y_moment2']]
    fingerprints={str(p):sha(p) for p in paths}
    p=pd.read_parquet(t.assignment_path,columns=['global_grid_row','global_grid_column','probe_state','effective_valid_tissue_area_um2'])
    rr=p.global_grid_row.to_numpy();cc=p.global_grid_column.to_numpy();ss=p.probe_state.to_numpy();aw=p.effective_valid_tissue_area_um2.to_numpy()
    assert p[['global_grid_row','global_grid_column']].duplicated().sum()==0 and set(ss)<=set(range(20)) and (aw>0).all()
    assert abs(aw.sum()/1e6-d.area_mm2[row])<1e-8
    atlas=np.zeros((20,int(rr.max())+12,int(cc.max())+12));atlas[ss,rr,cc]=aw
    types=pd.read_parquet(here/'compact/types.parquet').sort_values('type_numeric')
    numeric=np.load(paths[2]);pos=np.searchsorted(types.type_numeric.to_numpy(),numeric)
    assert np.array_equal(types.type_numeric.to_numpy()[pos],numeric)
    lookup=pd.Series(np.arange(d.k),index=d.dictionary.type_key);ti=lookup.loc[types.type_key].to_numpy()[pos]
    px=np.load(paths[3]);area=px.astype(float)*.25
    xy=np.column_stack([np.load(paths[j])/(4.*px) for j in [4,5]])
    assert np.array_equal(np.bincount(ti,minlength=d.k),d.counts[row])
    assert np.array_equal(np.bincount(ti,weights=area,minlength=d.k)@d.type_coarse,d.area_counts[row])
    fields={r:field(atlas,r) for r in sorted({v[0] for v in VARIANTS.values()})}
    # An explicit sparse-neighbor calculation checks FFT field definitions at fixed patch sites.
    check=[]
    for radius,(h,tot,cap,kernel) in fields.items():
        for ii in np.linspace(0,len(p)-1,7,dtype=int):
            keep=((rr-rr[ii])*112.)**2+((cc-cc[ii])*112.)**2<=radius**2
            mass=np.bincount(ss[keep],weights=aw[keep],minlength=20);prob=mass/mass.sum()
            hh=-np.sum(prob*np.log(np.maximum(prob,1e-300)))/np.log(20.)
            assert abs(tot[rr[ii],cc[ii]]-mass.sum())<1e-6
            assert abs(h[rr[ii],cc[ii]]-hh)<1e-10
            check.append(float(abs(h[rr[ii],cc[ii]]-hh)))
    result={};spatial=[];patchxy=np.column_stack([(cc+.5)*112.,(rr+.5)*112.])
    for name,(radius,sx,sy) in VARIANTS.items():
        ent,tot,cap,_=fields[radius];hi,valid=sample(ent,tot,cap,xy,(sx,sy));ph,pv=sample(ent,tot,cap,patchxy,(sx,sy))
        for suffix,w in [('area_high',area*hi),('area_valid',area*valid),('count_high',hi),('count_valid',valid)]:
            result[name+'_'+suffix]=np.asarray(np.bincount(ti,weights=w,minlength=d.k)@d.type_coarse)
        result[name+'_D']=np.array([aw@ph/1e6,aw@pv/1e6])
        assert np.all(result[name+'_area_high']<=result[name+'_area_valid']+1e-6)
        assert np.all(result[name+'_area_valid']<=d.area_counts[row]+1e-6)
        assert np.all(result[name+'_count_high']<=result[name+'_count_valid']+1e-8)
        assert np.all(result[name+'_count_valid']<=d.coarse[row]+1e-8)
        assert 0<=result[name+'_D'][0]<=result[name+'_D'][1]+1e-9<=d.area_mm2[row]+1e-8
        # Root totals from full family catalogue agree with independent rooted type incidence.
        from scipy.sparse import csr_matrix
        rootmat=csr_matrix((d.anchor['multiplicity'],(d.anchor['type'],d.anchor['conditional_group'])),shape=(d.k,len(d.root_gg)))
        for suffix,w in [('area_high',area*hi),('area_valid',area*valid),('count_high',hi),('count_valid',valid)]:
            direct=np.bincount(ti,weights=w,minlength=d.k)@rootmat
            assert np.allclose(result[name+'_'+suffix]@d.coarse_rootmat,direct,rtol=2e-12,atol=1e-5)
        spatial.append(dict(variant=name,locus_valid_fraction=float(valid.mean()),D_valid_fraction=float(aw@pv/aw.sum()),D_high_mm2=float(aw@ph/1e6)))
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.pending.npz');np.savez_compressed(tmp,**result);os.replace(tmp,dest)
    rec=dict(row=row,patient=d.patients.index[row],loci=len(ti),patches=len(p),seconds=time.monotonic()-started,
        inputs=fingerprints,sha256=sha(dest),spatial=spatial,max_field_error=max(check),root_conservation=True)
    write(receipt,rec);return rec

def worker_init():pin(48+(mp.current_process()._identity[0]-1)%8)

def main():
    global DATA
    pin(56);registration();DATA=data();assert shutil.disk_usage(ROOT).free>50*1024**3
    jobs=list(range(345));ctx=mp.get_context('fork');started=time.monotonic()
    with ctx.Pool(8,initializer=worker_init) as pool:
        records=[]
        for rec in pool.imap_unordered(one,jobs):
            records.append(rec);write(ROOT/'results/assets_progress.json',dict(completed=len(records),total=345,seconds=time.monotonic()-started))
            if len(records)%10==0 or len(records)==1:print('ASSETS',len(records),round(time.monotonic()-started,1),flush=True)
    for variant in VARIANTS:
        for suffix in ['area_high','area_valid','count_high','count_valid','D']:
            name=variant+'_'+suffix
            rows=[]
            for i in jobs:
                with np.load(ROOT/'inputs/patients'/f'{i:03d}.npz') as f:rows.append(f[name])
            a=np.array(rows);assert np.isfinite(a).all();np.save(ROOT/'inputs'/(name+'.npy'),a)
    write(ROOT/'inputs/asset_manifest.json',dict(patients=DATA.patients.index.tolist(),variants=VARIANTS,coarse_keys=DATA.coarse_keys,
        files={p.name:sha(p) for p in sorted((ROOT/'inputs').glob('*.npy'))},patients_receipts=345,
        root_conservation=True,field_check_max_error=max(r['max_field_error'] for r in records),seconds=time.monotonic()-started,author_assets_used=False))
    print('ASSETS COMPLETE',time.monotonic()-started,flush=True)

if __name__=='__main__':main()
