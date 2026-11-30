"""Frozen CT and full external geometry adapter. All mutable state is in RUN."""
from common import *
from repository import Repository,tri_numeric
from tissue_engine import Source,RebuiltGraph,feature_hash,equal_features,partition
from measurement import APKernal
from frozen_forward import FrozenForward,attribution
from forward_cache import fast_forward_install

class Schema:
    raw_ap=Repository.raw_ap;transform=Repository.transform;rawcoef=Repository.rawcoef
    def __init__(self,pid,total):
        self.fam=frame(CFG['sources']['family_dictionary']);self.nf=len(self.fam)
        asset=read('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923/inputs/asset_manifest.json')
        self.roots=[tuple(x) for x in asset['root_groups']];self.ng=len(self.roots);self.cg=self.fam.root_group_index.to_numpy(int)
        self.lut={(r.block,r.root_S,*sorted(json.loads(r.other_S_json))):r.feature_index for r in self.fam.itertuples()}
        self.rootmap={(['contact_only','proximity_only','typed_union'].index(v)*3+['dyad','open_path','triangle'].index(s),int(r)):i for i,(v,s,r) in enumerate(self.roots)}
        self.keys16=np.asarray(read(RUN/'protocol/PORTABLE_DICTIONARY.json')['keys16'],np.uint64);self.keypos={int(k):i for i,k in enumerate(self.keys16)}
        self.m={'areas':np.array([int(total)*.25/1e6])}
        cl=next(x for x in rows(RUN/'plan/CLINICAL_INPUTS.tsv') if x['patient_id']==pid)
        self.co=pd.DataFrame([dict(age=float(cl['age_years']),male=int(cl['male_known_mapping']),stage=cl['stage'])])
        model=rows(RUN/'protocol/MODELS.tsv')[0];assert sha(model['path'])==model['sha256'];self.bundle=load(model['path'])
        self.bundles={(25,'CT','CLOSURE_FULL111'):self.bundle};self.patient_id=pid

def source(pid):
    c=next(x for x in CASES if x['patient_id']==pid);z=arrays(c['runner_up_path']);m=read(EXT/'datasets/inputs'/pid/'explicit_manifest.json')
    s=Source.__new__(Source);s.patient=pid;s.pi=0;s.record=SimpleNamespace(patient_id=pid,wsi_id=c['wsi_id']);s.cache=RUN/'cache'/pid;s.cache.mkdir(exist_ok=True)
    s.frame=frame(m['support_path']).reset_index(drop=True);s.ids=s.frame.patch_id.to_numpy(str);s.pixels=s.frame.effective_support_pixels.to_numpy(np.int64);s.states=z['labels'];s.runner=z['runner_up']
    assert np.array_equal(s.ids,z['patch_ids']) and np.array_equal(s.pixels,z['pixels'])
    s.ds=Schema(pid,int(s.pixels.sum()));s.task=m['physical_support'];s.xy=s.frame[['global_grid_row','global_grid_column']].to_numpy(int);s.lookup={tuple(x):i for i,x in enumerate(s.xy)}
    s.contacts=frame(m['contacts_path']);s.edges=s.contacts[['patch_a','patch_b']].to_numpy(int);s.contact={tuple(sorted((int(r.patch_a),int(r.patch_b)))):int(round(2*r.length_um)) for r in s.contacts.itertuples()}
    s.windows=m['windows'];s.coarse_nw=m['coarse_nw'];s.ap_window_set=set(m['ap_window_ordinals']);s.window_patches={};s.window_pairs={};pairs=set()
    for w,win in enumerate(s.windows):
        x0,y0,x1,y1=[int(win[k]) for k in ['x0','y0','x1','y1']];assert x1-x0==y1-y0==896
        ps=sorted(s.lookup[rr,cc] for rr in range(y0//224,y1//224) for cc in range(x0//224,x1//224) if (rr,cc) in s.lookup);assert len(ps)<=16
        s.window_patches[w]=np.array(ps,int);ab=list(itertools.combinations(ps,2));s.window_pairs[w]=np.asarray(ab,int).reshape(-1,2);pairs.update(ab)
    s.all_pairs=sorted(pairs);s.union_rect_cache={};s.threshold_pair_cache={};s.support_bbox_cache={}
    assert sha(c['geometry_path'])==c['geometry_sha256'];s.stats,s.rectangles,s.geometry,s.patch_support_hash=load(c['geometry_path']);assert np.array_equal(s.stats[:,0],s.pixels)
    cp=s.cache/'engineering_geometry_cache.pkl.gz'
    if cp.exists():
        prior=load(cp);assert prior['geometry_sha256']==c['geometry_sha256']
        for k in ['union_rect_cache','threshold_pair_cache','support_bbox_cache']:setattr(s,k,prior[k])
    return s

def save_geometry_cache(s):
    c=next(x for x in CASES if x['patient_id']==s.patient)
    dump(s.cache/'engineering_geometry_cache.pkl.gz',dict(geometry_sha256=c['geometry_sha256'],**{k:getattr(s,k) for k in ['union_rect_cache','threshold_pair_cache','support_bbox_cache']}))

def saved_original(s):
    state=load(EXT/'datasets/originals'/s.patient/'original_runtime.pkl.gz');g=RebuiltGraph.__new__(RebuiltGraph);g.__dict__.update(state);g.src=s;g.ds=s.ds;g.kernel=APKernal()
    c=next(x for x in CASES if x['patient_id']==s.patient);assert g.input_hash==c['original_input_hash'] and g.graph_hash==c['original_graph_hash'] and np.array_equal(g.labels,s.states)
    return g

@lru_cache(maxsize=1)
def historical():return {(x['patient_id'],x['state_id'],x['model_identity'],PLAN['clinical_mapping_sha256']):x for x in rows(RUN/'plan/HISTORICAL_REUSE_LEDGER.tsv')}
def old_prediction(pid,sid='original'):
    r=historical()[pid,sid,PRIMARY,PLAN['clinical_mapping_sha256']];done=read(r['prediction_complete_path']);p=Path(r['prediction_complete_path']).parent/'prediction.pkl'
    assert sha(p)==done['prediction_sha256'];return load(p)

def accounted(category,pid,state,fn,*a):
    path=RUN/'logs/FORWARD_EVENTS.jsonl';counter=RUN/'locks/FORWARD_COUNTER.json'
    feat=a[1] if hasattr(fn,'__self__') else a[2]
    identity=dict(category=category,patient_id=pid,state_id=state,model_identity=PRIMARY,model_sha256=PLAN['model_file_sha256'],clinical_mapping_sha256=PLAN['clinical_mapping_sha256'],input_hash=feature_hash(feat))
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();cache=RUN/'cache/forward_calls'/key;cache.mkdir(parents=True,exist_ok=True)
    if (cache/'COMPLETE.json').exists():
        done=read(cache/'COMPLETE.json');assert done['identity']==identity and sha(cache/'prediction.pkl')==done['prediction_sha256']
        return load(cache/'prediction.pkl')
    with (RUN/'locks/forward.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);c=read(counter) if counter.exists() else dict(production=0,validation=0,attempts_by_category={},successes_by_category={})
        group='production' if category=='new_production' else 'validation';cap=3044 if group=='production' else 5924
        assert c[group]<cap,(group,'budget exhausted');c[group]+=1;c['attempts_by_category'][category]=c['attempts_by_category'].get(category,0)+1;js(counter,c)
        with path.open('a') as f:f.write(json.dumps(dict(at=now(),kind='attempt',category=category,patient_id=pid,state_id=state,model_identity=PRIMARY))+'\n')
    try:p=fn(*a)
    except Exception as ex:
        with path.open('a') as f:f.write(json.dumps(dict(at=now(),kind='failure',category=category,patient_id=pid,state_id=state,error=repr(ex)))+'\n')
        raise
    dump(cache/'prediction.pkl',p);js(cache/'COMPLETE.json',dict(passed=True,identity=identity,prediction_sha256=sha(cache/'prediction.pkl')))
    with (RUN/'locks/forward.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);c=read(counter);c['successes_by_category'][category]=c['successes_by_category'].get(category,0)+1;js(counter,c)
        with path.open('a') as f:f.write(json.dumps(dict(at=now(),kind='success',category=category,patient_id=pid,state_id=state,eta=p['eta'],risk730=p['risk730']))+'\n')
    return p

def persist_graph(g,folder):
    RebuiltGraph.persist_state(g,folder)
    table(folder/'ap_instances.parquet',pd.DataFrame([(w,int(k),int(m)) for w,(kk,mm) in g.base_ap.items() for k,m in zip(kk,mm)],columns=['window_ordinal','canonical_key','node_mask']).astype({'canonical_key':'uint64'}))
    table(folder/'window_nodes.parquet',[dict(window_ordinal=w,position=j,parent_id=int(p)) for w,ps in g.nodes.items() for j,p in enumerate(ps)])
    table(folder/'windows.parquet',[dict(window_ordinal=w,**{k:int(row[k]) for k in ['i','j','x0','y0','x1','y1']},is_AP=w in g.ap_window_set,is_coarse=w<g.coarse_nw) for w,row in enumerate(g.windows)])

def compare_graph(a,b):
    e=equal_features(a.base_features,b.base_features);assert a.graph_hash==b.graph_hash and a.canonical_loci()==b.canonical_loci();return e

def clinical_vector(ds):
    bone=load(ds.bundle['bone_path']);cl=load(Path(bone['context'])/'clinical.pkl')['base'];st=cl['state'];co=ds.co
    raw=np.column_stack([co.age.fillna(st['median']),co.male,*[co.stage.eq(s) for s in ['II','III','IV','unknown']],co.age.isna()]).astype(float)[0]
    return (raw[st['ids']]-st['mean'])/st['scale'],np.asarray(cl['model'].coef_)

def full_ledger(ds,p0,p1):
    b=ds.bundle;ranges=load(EXT5/'protocol/FROZEN_CT_INPUT_RANGES.pkl')[PRIMARY];desc={r['component']:r for r in ranges};out=[]
    components=[('AP_registered_raw',p0['raw'],p1['raw'],ds.rawcoef(b,len(p0['raw'])))]
    for x,y in zip(p0['bone']['parts'],p1['bone']['parts']):components.append((x['bank']+'_standardized',x['standardized'],y['standardized'],x['standardized_coefficients']*x['delta_multiplier']))
    z,coef=clinical_vector(ds);components.append(('clinical_standardized',z,z,coef))
    for name,x,y,coef in components:
        x,y,coef=[np.asarray(v).ravel() for v in [x,y,coef]];d=desc[name];lo,hi=d['lo'],d['hi'];assert len(x)==len(y)==len(coef)==len(lo)
        for i in range(len(x)):
            out.append(dict(component=name,coordinate_index=i,before=x[i],after=y[i],contribution_coefficient=coef[i],delta_eta=(y[i]-x[i])*coef[i],training_min=lo[i],training_max=hi[i],retained_model_coordinate=bool(d['consumed'][i]),before_outside=bool(max(lo[i]-x[i],x[i]-hi[i],0)>1e-12),after_outside=bool(max(lo[i]-y[i],y[i]-hi[i],0)>1e-12)))
    df=pd.DataFrame(out);err=abs(df.delta_eta.sum()-(p1['eta']-p0['eta']));assert err<=1e-10,err
    assert np.all(df[df.component.eq('clinical_standardized')].delta_eta==0)
    parts,_,_=attribution(ds,b,p0,p1,'G_TRI_REGISTERED');assert parts['clinical_fixed']==0
    return df,dict(ledger_error=err,**{'delta_eta_'+k:v for k,v in parts.items()},before_any_outside=bool(df[df.retained_model_coordinate].before_outside.any()),after_any_outside=bool(df[df.retained_model_coordinate].after_outside.any()))

def verify_lock():
    c=read(OUT/'CODE_LOCK.json')
    for name,digest in c['scientific_files'].items():assert sha(RUN/'code'/name)==digest,('code lock',name)
    e=read(OUT/'E2_COMPLETE.json')
    for name,digest in e['locks'].items():assert sha(OUT/name)==digest,('E2 lock',name)
