"""Persistent state/call accounting and full relation/tissue state artifacts."""
from portable import *
from measurement import compare_features
from input_support import audit,model_id
from tissue_ledgers import parent_ledger,motif_transitions
import copy,traceback,resource,shutil

def archive_previous_failure(stage,patient):
    root=RUN/'datasets'/stage/patient
    if (root/'FAILED.json').exists() and not (root/'COMPLETE.json').exists():
        dest=RUN/'datasets/failed_attempts'/(stage+'_'+patient+'_attempt1')
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True);shutil.copytree(root,dest)
            js(dest/'ARCHIVE_RECEIPT.json',dict(at=now(),reason='preserve failed locked implementation attempt before retrying same patient/target; no reselection',source=str(root)))

def ensure_primitives(src):
    old=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333/cache')/src.patient/'patch_primitives.pkl.gz'
    if not (src.cache/'patch_primitives.pkl.gz').exists() and old.exists():
        with gzip.open(track(old),'rb') as f:src.stats,src.rectangles,src.geometry,src.patch_support_hash=pickle.load(f)
        assert np.array_equal(src.stats[:,0],src.pixels)
        js(src.cache/'geometry_reuse.json',dict(source=str(old),sha256=sha(old),label_independent=True,read_only=True));return
    src.primitives()

def event(stage,patient,kind,**kw):
    if kind in ['state_attempt','model_attempt'] and kw.get('category')=='scientific':
        previous=RUN/'logs'/('events_'+stage+'_'+patient+'.jsonl')
        if previous.exists():
            for line in previous.read_text().splitlines():
                r=json.loads(line)
                signature=['input_hash'] if kind=='model_attempt' else ['labels_hash','operations']
                if r.get('kind')==kind and r.get('state_id')==kw.get('state_id') and r.get('model_identity')==kw.get('model_identity') and all(r.get(k)==kw.get(k) for k in signature):
                    kw['category']='scientific_repeat';break
    with (RUN/'logs'/('events_'+stage+'_'+patient+'.jsonl')).open('a') as f:
        f.write(json.dumps(clean(dict(at=now(),stage=stage,patient_id=patient,kind=kind,**kw)),ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def predict(stage,category,patient,sid,ds,ff,g,representations):
    result={};started=time.monotonic()
    for key,b in ds.bundles.items():
        if key[2] not in representations:continue
        identity=model_id(key);event(stage,patient,'model_attempt',category=category,state_id=sid,model_identity=identity,input_hash=g.input_hash)
        try:
            p=ff.model(b,g.base_features,g.pi);result[identity]=p
            event(stage,patient,'model_success',category=category,state_id=sid,model_identity=identity,eta=p['eta'],risk730=p['risk730'])
        except Exception as e:
            event(stage,patient,'model_failure',category=category,state_id=sid,model_identity=identity,error=str(e));raise
    g.forward_seconds=time.monotonic()-started
    return result

def build(stage,category,src,labels,sid):
    event(stage,src.patient,'state_attempt',category=category,state_id=sid,labels_hash=ah(labels))
    try:
        g=src.rebuild(labels,sid);event(stage,src.patient,'state_success',category=category,state_id=sid,graph_hash=g.graph_hash,input_hash=g.input_hash);return g
    except Exception as e:event(stage,src.patient,'state_failure',category=category,state_id=sid,error=str(e));raise

def persist(g,folder,pred=None):
    started=time.monotonic();folder=Path(folder);RebuiltGraph.persist_state(g,folder)
    pd.DataFrame([(w,j,int(p)) for w,ps in g.nodes.items() for j,p in enumerate(ps)],columns=['window_ordinal','position','parent_id']).to_parquet(folder/'window_nodes.parquet',index=False)
    pd.DataFrame([dict(window_ordinal=w,**{k:int(row[k]) for k in ['i','j','x0','y0','x1','y1']},is_AP=w in g.ap_window_set,is_coarse=w<g.coarse_nw) for w,row in enumerate(g.windows)]).to_parquet(folder/'windows.parquet',index=False)
    pd.DataFrame([(w,int(k),int(m)) for w,(kk,mm) in g.base_ap.items() for k,m in zip(kk,mm)],columns=['window_ordinal','canonical_key','node_mask']).astype({'canonical_key':'uint64'}).to_parquet(folder/'ap_instances.parquet',index=False)
    if pred:
        for identity,p in pred.items():dump(folder/('prediction_'+identity.replace('/','_')+'.pkl'),p)
    js(folder/'PERFORMANCE.json',dict(**getattr(g,'performance',{}),model_forward_seconds=getattr(g,'forward_seconds',None),disk_write_seconds=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,worker=1,numeric_threads=1,cache_condition='OS cache uncontrolled; immutable geometry reused'))

def relation_bind(g):
    # RebuiltGraph already has all original matrices. This adds relation API metadata without historical lookup.
    g.pos={w:{int(p):j for j,p in enumerate(ps)} for w,ps in g.nodes.items()};g.rel={};g.profiles=defaultdict(dict);g.edge_witness={};g.record=g.src.record
    for w,ps in g.nodes.items():
        g.rel[w]={}
        for i,j in itertools.combinations(range(len(ps)),2):
            a,b=sorted((int(ps[i]),int(ps[j])));code=int(g.matrices[w][i,j]);g.profiles[(a,b)][w]=code
            if code:g.rel[w][(a,b)]='0CP'[code];g.edge_witness[(w,a,b)]={'a':a,'b':b,'relation':'0CP'[code]}
    # matrix() uses rel rather than graph_json. Full enumeration below bypasses changed_graph().
    return g

def rel_state(stage,category,g,operations,sid,full=False):
    event(stage,g.patient,'state_attempt',category=category,state_id=sid,operations=operations)
    # Legacy __getstate__ deliberately removes ds/kernel for serialization.
    # Runtime copies must retain those immutable handles for full/restore calls.
    out=object.__new__(type(g));out.__dict__=g.__dict__.copy();matrices={w:m.copy() for w,m in g.matrices.items()};touched=set()
    for r in operations:
        w,a,b,new=map(int,[r['window_ordinal'],r['a'],r['b'],r['after']]);i=g.pos[w][a];j=g.pos[w][b]
        assert int(matrices[w][i,j])==int(r['before']) or int(matrices[w][i,j])==new
        matrices[w][i,j]=matrices[w][j,i]=new;touched.add(w)
    out.matrices=matrices;out.geometry_rows=[(w,a,b,int(matrices[w][g.pos[w][a],g.pos[w][b]]),length,dist) for w,a,b,code,length,dist in g.geometry_rows]
    obs={} if full else dict(g.base_obs);aps={} if full else dict(g.base_ap)
    t0=time.monotonic()
    for w in range(g.nw) if full else sorted(touched):obs[w]=g.enumerate23(w,matrices[w]);aps[w]=g.ap(w,matrices[w])
    out.base_obs=obs;out.base_ap=aps
    out.base_loci=g.reference_loci(obs.values()) if full else g.loci(g.groups(obs.values()))
    out.base_features=g.summarize(out.base_loci,aps);out.base_groups=g.groups(obs.values());out.input_hash=feature_hash(out.base_features);out.graph_hash=RebuiltGraph.canonical_graph_hash(out);out.tag=sid
    out.performance=dict(relation_enumeration_and_summary_seconds=time.monotonic()-t0,full_windows=bool(full),touched_windows=len(touched))
    event(stage,g.patient,'state_success',category=category,state_id=sid,graph_hash=out.graph_hash,input_hash=out.input_hash)
    return out

def make_ops(g,pair,before,after):
    pair=tuple(sorted(pair));out=[]
    for w,old in sorted(g.profiles[pair].items()):out.append(dict(window_ordinal=w,a=pair[0],b=pair[1],before=int(old),after=int(after if old==before else old)))
    return out

def diff_artifacts(stage,patient,sid,ds,g0,g1,p0,p1,folder,operation,ranges):
    folder=Path(folder);blocks=[];coordinates=[];range_rows=[];range_summary=[]
    for key,b in ds.bundles.items():
        identity=model_id(key)
        if identity not in p1:continue
        dump(folder/('reference_prediction_'+identity.replace('/','_')+'.pkl'),p0[identity])
        parts,terms,error=attribution(ds,b,p0[identity],p1[identity],operation)
        for r in terms:coordinates.append(dict(patient_id=patient,state_id=sid,stage=stage,model_identity=identity,**r))
        blocks.append(dict(patient_id=patient,state_id=sid,stage=stage,model_identity=identity,delta_eta=p1[identity]['eta']-p0[identity]['eta'],delta_risk730_pp=100*(p1[identity]['risk730']-p0[identity]['risk730']),ledger_error=error,**parts))
        rr,ss=audit(identity,p0[identity],p1[identity],ranges,sid,patient);range_rows+=rr;range_summary.append(dict(stage=stage,**ss))
    pd.DataFrame(blocks).to_csv(folder/'BLOCK_LEDGER.tsv',sep='\t',index=False);pd.DataFrame(coordinates).to_parquet(folder/'CONTRIBUTION_LEDGER.parquet',index=False)
    pd.DataFrame(range_rows).to_parquet(folder/'RANGE_COORDINATES.parquet',index=False);pd.DataFrame(range_summary).to_csv(folder/'RANGE_SUMMARY.tsv',sep='\t',index=False)
    # Full count changes for every coarse and AP type, plus physical locus/parent transitions.
    counts=[]
    for bank in ['type_counts','AP_all_counts']:
        a=g0.base_features[bank];b=g1.base_features[bank]
        for k in sorted(set(a)|set(b)):
            if a.get(k,0)!=b.get(k,0):counts.append(dict(bank=bank,type_key=int(k),before=a.get(k,0),after=b.get(k,0),delta=b.get(k,0)-a.get(k,0)))
    pd.DataFrame(counts,columns=['bank','type_key','before','after','delta']).to_csv(folder/'ALL_TYPE_CHANGES.tsv',sep='\t',index=False)
    parents,structure=parent_ledger(g0,g1,sid);parents.to_parquet(folder/'PARENT_TRANSITIONS.parquet',index=False);js(folder/'STRUCTURE_SUMMARY.json',structure)
    trans=motif_transitions(g0,g1,sid);trans.to_parquet(folder/'MOTIF_TRANSITIONS.parquet',index=False)
    return blocks,range_summary

def restore_labels(stage,src,edited,sid,g0,ff,representations):
    # Start with the actual edited labels, apply the saved original patch labels, and fully rebuild.
    labels=edited.labels.copy();changed=np.flatnonzero(labels!=src.states);labels[changed]=src.states[changed]
    assert np.array_equal(labels,src.states)
    restored=build(stage,'restore',src,labels,sid);compare_features(g0.base_features,restored.base_features);assert restored.graph_hash==g0.graph_hash
    pr=predict(stage,'restore',src.patient,sid,src.ds,ff,restored,representations)
    return restored,pr

def saved_graph(g):
    # Pickling drops runtime CDLL and data references through inherited __getstate__.
    return g
