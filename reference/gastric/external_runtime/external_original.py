"""Explicit external original/zero graph construction; no historical patient lookup.

All geometry, partition, C/P, motif, normalization and model equations are the
unchanged copied frozen implementations. Only explicit new-input routing and
the source-only geometry cache constructor are supplied here.
"""
from portable import *
from execute_support import build,predict,persist,relation_bind
from independent_measure import inspect_state
from validate_saved import independent_predict
import inspect,textwrap,traceback,resource

EXEC=RUN.parent
ROUTE=Path('/data/yixuandai/project/routes/contextmotifsurv_v1_6')

def reject_historical_patient_inputs(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.fsdecode(args[0])).resolve()
    if path.is_relative_to(BASE/'features/patients') or ('/cache/TCGA-' in str(path)):
        raise PermissionError('External inference forbids historical patient input/cache lookup: '+str(path))
sys.addaudithook(reject_historical_patient_inputs)

def no_history_primitives():
    source=textwrap.dedent(inspect.getsource(Source._primitives))
    begin=source.index('    if not path.exists():')
    end=source.index('    if path.exists():',begin)
    source=source[:begin]+source[end:]
    source=source.replace("support=PackedSupport.open(self.task['acquisition_dir'])","support=self.explicit_support")
    assert 'historical=' not in source and 'BASE/v' not in source
    namespace=dict(__import__('tissue_engine').__dict__)
    exec(compile(source,__file__,'exec'),namespace)
    return namespace['_primitives']

def sparse_source(manifest,*,geometry=True):
    src=Source.__new__(Source);src.patient=manifest['patient_id'];src.pi=0;src.record=SimpleNamespace(patient_id=src.patient,wsi_id=manifest['wsi_id']);src.cache=RUN/'cache'/src.patient;src.cache.mkdir(exist_ok=True)
    src.task=manifest['physical_support'];src.frame=frame(manifest['support_path']).reset_index(drop=True);src.ids=src.frame.patch_id.to_numpy(str);src.xy=src.frame[['global_grid_row','global_grid_column']].to_numpy(int);src.lookup={tuple(x):i for i,x in enumerate(src.xy)};src.pixels=src.frame.effective_support_pixels.to_numpy(np.int64)
    src.ds=ExplicitSchema(dict(age=None,male=None,stage=None),int(src.pixels.sum()));src.ds.bundles={key:b for key,b in src.ds.bundles.items() if key[1]=='T'}
    _,src.states,runner=assign_features(manifest)
    src.assignment=pd.DataFrame(dict(patch_id=src.ids,probe_state=src.states,runner_up_state=runner));src.assignment.to_parquet(src.cache/'native_assignments.parquet',index=False)
    src.contacts=frame(manifest['contacts_path']);src.edges=src.contacts[['patch_a','patch_b']].to_numpy(int);src.contact={tuple(sorted((int(r.patch_a),int(r.patch_b)))):int(round(2*r.length_um)) for r in src.contacts.itertuples()}
    src.old=pd.DataFrame(dict(region_id=partition(src.ids,src.states,src.edges)))
    src.explicit_support=PackedSupport(Path(src.task['acquisition_dir']),manifest['support_raster_metadata'],np.load(track(Path(src.task['acquisition_dir'])/'effective_core_support_global_0p5um.packbits.npy'),mmap_mode='r',allow_pickle=False))
    src.windows=manifest['windows'];src.coarse_nw=manifest['coarse_nw'];src.ap_window_set=set(manifest['ap_window_ordinals']);src.window_patches={};src.window_pairs={};pairs=set()
    for w,win in enumerate(src.windows):
        x0,y0,x1,y1=[int(win[k]) for k in ['x0','y0','x1','y1']];assert x1-x0==y1-y0==896 and x0%224==y0%224==0
        ps=sorted(src.lookup[rr,cc] for rr in range(y0//224,y1//224) for cc in range(x0//224,x1//224) if (rr,cc) in src.lookup);assert len(ps)<=16;src.window_patches[w]=np.asarray(ps,int);ab=list(itertools.combinations(ps,2));src.window_pairs[w]=np.asarray(ab,int).reshape(-1,2);pairs.update(ab)
    src.all_pairs=sorted(pairs);src.union_rect_cache={};src.threshold_pair_cache={};src.support_bbox_cache={}
    if geometry:no_history_primitives()(src)
    return src

def prepare_manifest(patient):
    folder=RUN/'datasets/inputs'/patient;encoding=read(folder/'ENCODING_COMPLETE.json');q=Path(encoding['pixel_QC_path']);qc=read(q/'COMPLETE.json');f=frame(q/'valid_patch_support.parquet').reset_index(drop=True)
    packed=np.load(track(q/'effective_core_support_global_0p5um.packbits.npy'),mmap_mode='r',allow_pickle=False);nr=packed.shape[0]//224;nc=packed.shape[1]//28
    metadata=dict(origin_um=[0.,0.],pixel_size_um=[.5,.5],unpacked_shape=[nr*224,nc*224],bitorder='little')
    support=PackedSupport(q,metadata,packed);xy=f[['global_grid_row','global_grid_column']].to_numpy(int);lookup={tuple(x):i for i,x in enumerate(xy)};boundary=[];bbox=[10**18,10**18,-1,-1]
    for rr,cc in xy:
        mask=support.patch(int(rr),int(cc));yy,xx=np.nonzero(mask);assert len(xx)>0
        bbox=[min(bbox[0],int(cc)*224+int(xx.min())),min(bbox[1],int(rr)*224+int(yy.min())),max(bbox[2],int(cc)*224+int(xx.max())+1),max(bbox[3],int(rr)*224+int(yy.max())+1)]
        boundary.append([mask[:,0],mask[:,-1],mask[0],mask[-1]])
    boundary=np.asarray(boundary);contacts=[]
    for (rr,cc),a in lookup.items():
        for ij,l,r in [((rr,cc+1),1,0),((rr+1,cc),3,2)]:
            b=lookup.get(ij)
            if b is not None:
                length=int((boundary[a,l]&boundary[b,r]).sum())
                if length:contacts.append(dict(patch_a=a,patch_b=b,length_um=length*.5))
    pd.DataFrame(contacts,columns=['patch_a','patch_b','length_um']).to_parquet(folder/'actual_patch_contacts.parquet',index=False)
    xmin,ymin,xmax,ymax=bbox;imin,imax=(xmin-672)//448+1,(xmax+223)//448;jmin,jmax=(ymin-672)//448+1,(ymax+223)//448
    windows=[dict(i=i,j=j,x0=-224+448*i,y0=-224+448*j,x1=672+448*i,y1=672+448*j) for i in range(imin,imax+1) for j in range(jmin,jmax+1)];coarse_nw=len(windows);ordinal={(w['i'],w['j']):i for i,w in enumerate(windows)}
    apxy=2*np.unique(((xy[:,::-1]+1)//2)//2,axis=0);ap=[]
    for i,j in apxy:
        if (int(i),int(j)) not in ordinal:
            ordinal[int(i),int(j)]=len(windows);windows.append(dict(i=int(i),j=int(j),x0=int(-224+448*i),y0=int(-224+448*j),x1=int(672+448*i),y1=int(672+448*j)))
        ap.append(ordinal[int(i),int(j)])
    m=dict(patient_id=patient,wsi_id=encoding['wsi_id'],feature_path=encoding['feature_path'],feature_mapping_path=str(folder/'feature_mapping.parquet'),support_path=str(q/'valid_patch_support.parquet'),contacts_path=str(folder/'actual_patch_contacts.parquet'),windows=windows,coarse_nw=coarse_nw,ap_window_ordinals=ap,physical_support=dict(acquisition_dir=str(q),support_pixels=int(f.effective_support_pixels.sum()),n_patches=len(f)),support_raster_metadata=metadata,clinical=dict(age=None,male=None,stage=None),clinical_CT_admitted=False,MPP=.5,historical_lookup_fallback=False,asset_version='original_native_G20_seed011; original local K50 retained',source_sha256=encoding['source_sha256'])
    js(folder/'explicit_manifest.json',m);return m

def original_local(patient):
    sys.path.insert(0,str(ROUTE/'src'))
    from contextmotifsurv_v16.v16_2 import pipeline
    folder=RUN/'datasets/inputs'/patient;receipt=folder/'local/local_summary.json'
    if receipt.exists():assert read(receipt)['status']=='passed';return
    if not (folder/'local_fit_sample.tsv').exists():pipeline.make_fit_sample(folder,folder/'local_fit_sample.tsv')
    out=folder/'local';assert not out.exists(),'unfinished local fit must be archived and investigated before retry'
    result=pipeline.fit_local_wsi(patient_id=patient,wsi_id=read(folder/'ENCODING_COMPLETE.json')['wsi_id'],feature_dir=folder,sample_path=folder/'local_fit_sample.tsv',output_dir=out,registration_sha256=sha(folder/'ENCODING_COMPLETE.json'),monitor=SimpleNamespace(full_scheduler_cpu_set=list(os.sched_getaffinity(0))))
    js(receipt,result)

def _run_original(patient,engineering=True):
    target=RUN/'datasets/originals'/patient;target.mkdir(parents=True,exist_ok=True)
    if (target/'COMPLETE.json').exists():assert read(target/'COMPLETE.json')['passed'];return
    encoded=read(RUN/'datasets/inputs'/patient/'ENCODING_COMPLETE.json')
    for name,digest in encoded['sha256'].items():assert sha(RUN/'datasets/inputs'/patient/name)==digest,('encoded input changed',patient,name)
    original_local(patient);m=prepare_manifest(patient);src=sparse_source(m);ff=fast_forward_install(FrozenForward(src.ds))
    # T is explicitly tissue-only. Any accidental clinical access is rejected.
    ff.clinical=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('T sensitivity attempted clinical access'))
    g=build('X0' if engineering else 'X1','external_original',src,src.states.copy(),'original');p=predict('X0' if engineering else 'X1','external_original',patient,'original',src.ds,ff,g,['EXT16','CLOSURE_FULL111']);persist(g,target/'original',p)
    tests={}
    if engineering:
        zero=build('X0','external_zero',src,src.states.copy(),'actual_zero');equal_features(g.base_features,zero.base_features);assert zero.graph_hash==g.graph_hash and zero.canonical_loci()==g.canonical_loci()
        zp=predict('X0','external_zero',patient,'zero',src.ds,ff,zero,['EXT16','CLOSURE_FULL111']);persist(zero,target/'zero',zp)
        for key in p:assert abs(p[key]['eta']-zp[key]['eta'])<=1e-10 and abs(p[key]['risk730']-zp[key]['risk730'])<=1e-10
        source=dict(labels=src.states,patch_ids=src.ids,pixels=src.pixels,old_parents=g.patch_parent)
        tests=inspect_state(src.ds,target/'original',source,src.frame,src.edges,src.stats,{'S02.S02.S19|'+k:v for k,v in dict(PCP=2323216,PCC=2323215,PPP=2323219,**{'0CP':2323198,'0CC':2323197,'0PP':2323201}).items()})
        tests={k:v for k,v in tests.items() if k not in ['features','labels','parents','factors']}
        for key,b in src.ds.bundles.items():
            independent=independent_predict(src.ds,b,g.base_features,0);ref=p['%s/%s/slot25'%(key[1],key[2])];assert abs(independent['eta']-ref['eta'])<=1e-10 and abs(independent['risk730']-ref['risk730'])<=1e-10
    area2=int(src.pixels[src.states==2].sum());counts=g.base_features['type_counts'];summary=dict(at=now(),passed=True,patient_id=patient,engineering=engineering,source_sha256=m['source_sha256'],graph_hash=g.graph_hash,input_hash=g.input_hash,local_K50_run=True,original_plus_actual_zero_passed=engineering,independent=tests,CT_status='pending_verified_clinical_semantics',T_models=list(p),S02_pixels=area2,PCP=int(counts.get(2323216,0)),PCC=int(counts.get(2323215,0)),PPP=int(counts.get(2323219,0)),C02=int(g.base_features['AP_counts'][1]),C03=int(g.base_features['AP_counts'][2]),original_manifest_sha256=sha(RUN/'datasets/inputs'/patient/'explicit_manifest.json'),historical_lookup_fallback=False,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    runtime_state={k:v for k,v in g.__dict__.items() if k not in ['src','ds','kernel']}
    with gzip.open(target/'original_runtime.pkl.gz','wb',compresslevel=3) as f:pickle.dump(runtime_state,f,protocol=5)
    summary['original_runtime_sha256']=sha(target/'original_runtime.pkl.gz');summary['geometry_sha256']=sha(src.cache/'patch_primitives.pkl.gz')
    js(target/'COMPLETE.json',summary);say('EXTERNAL_ORIGINAL_COMPLETE',**summary)

def run_original(patient,engineering=True):
    locks=RUN/'cache/tasklocks';locks.mkdir(exist_ok=True)
    with (locks/(patient+'_original.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _run_original(patient,engineering)

if __name__=='__main__':run_original(sys.argv[1])
