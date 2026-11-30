"""Explicit feature/support/clinical inference, with no patient or row lookup."""
from tissue_engine import *
from frozen_forward import FrozenForward, attribution
from forward_cache import fast_forward_install
import resource

ACTIVE_INPUT_GUARD=None
ACCESS_LOG=[]
def input_guard(event,args):
    if ACTIVE_INPUT_GUARD is None or event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    path=Path(os.fsdecode(args[0])).resolve();flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
    if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):return
    if str(path).startswith(('/data/','/data1/')):
        ACCESS_LOG.append(dict(patient_id=ACTIVE_INPUT_GUARD['patient_id'],path=str(path)))
        prohibited=('/features/patients/' in str(path) or path.name in ['graph.sqlite','graph.pkl','graph.pkl.gz','features.pkl.gz','full_inputs.npz','source_array_identity.npz'] or 'original_measurements' in str(path))
        if prohibited:raise PermissionError('Portable inference rejects historical graph/input cache: '+str(path))
sys.addaudithook(input_guard)

def assign_features(manifest):
    conf=read(RUN/'protocol/CHANNEL_SOURCE_CONFIG.json');assets={}
    for k,rel in conf['sources']['frozen_assets_relative_to_route'].items():
        p=Path(conf['sources']['route'])/rel;assert sha(p)==conf['sources']['frozen_assets_sha256'][k];assets[k]=np.load(track(p),allow_pickle=False)
    mean,std,basis,centers=[assets[k] for k in ['mean','std','basis','centers']]
    mapping=manifest.get('feature_mapping_path') or manifest.get('assignment_path');assert mapping,'explicit feature-row / patch-ID mapping required'
    a=frame(mapping).sort_values('feature_row',kind='stable').reset_index(drop=True)
    x=np.load(track(manifest['feature_path']),mmap_mode='r',allow_pickle=False);assert x.shape==(len(a),1536)
    d2=np.empty((len(a),20),np.float64);norm=np.einsum('ij,ij->i',centers,centers)
    for start in range(0,len(a),256):
        end=min(start+256,len(a));z=((np.asarray(x[start:end])-mean)/std)@basis.T
        d=np.einsum('ij,ij->i',z,z)[:,None]+norm[None,:]-2*z@centers.T;np.maximum(d,0,out=d);d2[start:end]=d
    rank=np.argsort(d2,axis=1,kind='stable');labels=rank[:,0].astype(np.int32);runner=rank[:,1].astype(np.int32)
    if 'probe_state' in a:assert np.array_equal(labels,a.probe_state.to_numpy()),'nearest assignment mismatch'
    if 'runner_up_state' in a:assert np.array_equal(runner,a.runner_up_state.to_numpy()),'runner-up assignment mismatch'
    ix=np.arange(len(a));gap=d2[ix,runner]-d2[ix,labels]
    if 'nearest_runner_up_squared_gap' in a:assert np.allclose(gap,a.nearest_runner_up_squared_gap,rtol=1e-12,atol=1e-12)
    support=frame(manifest['support_path']);order=a.set_index('patch_id').loc[support.patch_id].feature_row.to_numpy(int)
    assert np.array_equal(a.feature_row,np.arange(len(a)))
    return d2[order],labels[order],runner[order]

class ExplicitSchema:
    raw_ap=Repository.raw_ap;transform=Repository.transform;rawcoef=Repository.rawcoef
    def __init__(self,clinical,total_pixels):
        self.fam=frame(CFG['sources']['family_dictionary']);self.nf=len(self.fam)
        manifest=read(ASSET/'asset_manifest.json');self.roots=[tuple(x) for x in manifest['root_groups']];self.ng=len(self.roots)
        self.cg=self.fam.root_group_index.to_numpy(int)
        self.lut={(r.block,r.root_S,*sorted(json.loads(r.other_S_json))):r.feature_index for r in self.fam.itertuples()}
        self.rootmap={(['contact_only','proximity_only','typed_union'].index(v)*3+['dyad','open_path','triangle'].index(s),int(r)):i for i,(v,s,r) in enumerate(self.roots)}
        # Fixed canonical keys are dictionary constants, independent of patient data.
        dictionary=read(RUN/'protocol/PORTABLE_DICTIONARY.json')
        self.keys16=np.asarray(dictionary['keys16'],np.uint64);self.keypos={int(k):i for i,k in enumerate(self.keys16)}
        self.m={'areas':np.array([int(total_pixels)*.25/1e6])};self.co=pd.DataFrame([clinical]);self.bundles={}
        for r in frame(RUN/'protocol/MODELS.tsv').itertuples():
            assert sha(r.path)==r.sha256;b=load(r.path);bg,rep,_=r.model_identity.split('/');self.bundles[(25,bg,rep)]=b

def source_from_manifest(manifest,reencode=True):
    t0=time.monotonic();src=Source.__new__(Source)
    src.patient=manifest['patient_id'];src.pi=0;src.record=SimpleNamespace(patient_id=src.patient,wsi_id=manifest['wsi_id']);src.task=manifest['physical_support']
    src.cache=RUN/'cache'/src.patient;src.cache.mkdir(exist_ok=True)
    src.frame=frame(manifest['support_path']).reset_index(drop=True);src.ids=src.frame.patch_id.to_numpy(str);assert not src.frame.patch_id.duplicated().any()
    src.xy=src.frame[['global_grid_row','global_grid_column']].to_numpy(int);src.lookup={tuple(v):i for i,v in enumerate(src.xy)};src.pixels=src.frame.effective_support_pixels.to_numpy(np.int64)
    src.ds=ExplicitSchema(manifest['clinical'],int(src.pixels.sum()))
    src.contacts=frame(manifest['contacts_path']);src.edges=src.contacts[['patch_a','patch_b']].to_numpy(int);src.contact={tuple(sorted((int(r.patch_a),int(r.patch_b)))):int(round(2*r.length_um)) for r in src.contacts.itertuples()}
    if reencode:
        d,src.states,runner=assign_features(manifest)
    else:
        a=frame(manifest['assignment_path']).set_index('patch_id').loc[src.ids];src.states=a.probe_state.to_numpy(np.int32)
    src.windows=manifest['windows'];src.coarse_nw=manifest['coarse_nw'];src.ap_window_set=set(manifest['ap_window_ordinals']);src.window_patches={};src.window_pairs={};pairs=set()
    for w,win in enumerate(src.windows):
        x0,y0,x1,y1=[int(win[k]) for k in ['x0','y0','x1','y1']];assert x0%224==y0%224==x1%224==y1%224==0 and x1-x0==y1-y0==896
        ps=sorted(src.lookup[(rr,cc)] for rr in range(y0//224,y1//224) for cc in range(x0//224,x1//224) if (rr,cc) in src.lookup)
        assert len(ps)<=16;src.window_patches[w]=np.array(ps,int);ab=list(itertools.combinations(ps,2));src.window_pairs[w]=np.asarray(ab,int).reshape(-1,2);pairs.update(ab)
    src.all_pairs=sorted(pairs);src.union_rect_cache={};src.threshold_pair_cache={};src.support_bbox_cache={}
    path=Path(manifest['geometry_path']);assert sha(path)==manifest['geometry_sha256']
    with gzip.open(track(path),'rb') as f:src.stats,src.rectangles,src.geometry,src.patch_support_hash=pickle.load(f)
    assert np.array_equal(src.stats[:,0],src.pixels) and set(src.geometry)==set(src.all_pairs)
    src.portable_load_seconds=time.monotonic()-t0
    return src

def infer(manifest,tag,reencode=True):
    global ACTIVE_INPUT_GUARD
    ACTIVE_INPUT_GUARD=manifest
    try:
        src=source_from_manifest(manifest,reencode);g=src.rebuild(src.states.copy(),tag)
        ff=fast_forward_install(FrozenForward(src.ds));pred={}
        for key,b in src.ds.bundles.items():pred['%s/%s/slot25'%(key[1],key[2])]=ff.model(b,g.base_features,0)
        return src,g,pred
    finally:ACTIVE_INPUT_GUARD=None
