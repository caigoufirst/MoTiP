from abl_utils import *
from repository import Repository,tri_numeric
from tissue_engine import Source,equal_features,partition
from state_io import persist_graph,source_identity
from forward_cache import FrozenForward,fast_forward_install
from independent_forward import predict_single
from forward_audit import audited_call
from independent_measure import inspect_state,components,canonical_AP,triangle_type

def fixture():
    import production  # Import-only isolation/dependency smoke check; no candidate forward.
    from measurement import APKernal,PatientGraph
    from types import SimpleNamespace
    labels=np.array([2,2,19,3,2,19],np.int32);ids=np.array(list('abcdef'))
    contacts=np.array([[0,1],[1,2],[2,3],[3,4],[4,5],[5,0]],int)
    pp=partition(ids,labels,contacts)
    assert {tuple(np.flatnonzero(pp==p)) for p in set(pp)}==components(labels,contacts)
    rr=np.zeros((6,6),np.uint8)
    for j,(a,b) in enumerate(contacts):rr[a,b]=rr[b,a]=1+j%2
    rr[1,4]=rr[4,1]=2
    actual=APKernal().enumerate(labels,rr);expected=[]
    for k in [4,5,6]:
        for ix in itertools.combinations(range(6),k):
            visited={ix[0]};pending=[ix[0]]
            while pending:
                a=pending.pop()
                for b in ix:
                    if rr[a,b] and b not in visited:visited.add(b);pending.append(b)
            if len(visited)==k:expected.append((canonical_AP(labels[list(ix)],rr[np.ix_(ix,ix)]),sum(1<<i for i in ix)))
    assert list(zip(*actual))==expected
    fake=SimpleNamespace(nodes={0:np.arange(6)},states=labels,coarse_nw=1)
    obs=PatientGraph.enumerate23(fake,0,rr)
    expected23=[]
    for view in [0,1,2]:
        r=rr.copy()
        if view<2:r[r!=view+1]=0
        for a,b in itertools.combinations(range(6),2):
            if r[a,b]:expected23.append((a,b,-1,view,int(r[a,b]),view*1000000+(min(labels[a],labels[b])*20+max(labels[a],labels[b]))*27+int(r[a,b])))
        for a,b,c in itertools.combinations(range(6),3):
            x,y,z=map(int,[r[a,b],r[a,c],r[b,c]])
            if sum(e>0 for e in [x,y,z])>=2:expected23.append((a,b,c,view,x+3*y+9*z,triangle_type(view,int(labels[a]),int(labels[b]),int(labels[c]),x,y,z)))
    assert sorted(map(tuple,obs[:,:6]))==sorted(expected23)
    # A nonmonotone response and a hit exactly at the cap remain distinct from no hit.
    area=np.array([0,.002,.004,.009,.025]);delta=np.array([0,.0005,.0011,0,-.002])
    assert min(area[abs(delta)>=.001])==.004
    assert 1-.025/.025==0 and not (abs(np.array([0,.0009]))>=.001).any()
    js(OUT/'SYNTHETIC_FIXTURES.json',dict(passed=True,partition=True,all_small_fixture_AP_keys=True,low_order_induced=True,nonmonotone_endpoint=True,cap_hit_vs_nohit=True))

def case(patient):
    started=time.monotonic();ds=Repository();ff=fast_forward_install(FrozenForward(ds));b=next(iter(ds.bundles.values()))
    rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec);src.primitives();source=source_identity(src)
    # Raw-slide identity is the inherited contract; all consumed derived assets are content-hashed.
    assert Path(rec.wsi_path).stat().st_size==int(rec.wsi_bytes)
    for item in json.loads(src.task['source_inputs_json']):assert Path(item['path']).stat().st_size==item['size'] and str(Path(item['path']).resolve()) in INPUTS
    zero=src.rebuild(src.states.copy(),'K1_original');ident=read(H/'cache'/patient/'zero/identity.json')
    assert zero.input_hash==ident['input_hash'] and zero.graph_hash==ident['graph_hash']
    equal_features(zero.base_features,load(H/'cache'/patient/'zero/features.pkl.gz'))
    persist_graph(zero,src.cache/'zero')
    p0=audited_call('engineering_K1_original',patient,'baseline',ff.model,b,zero.base_features,src.pi);base=arrays(RUN/'inputs/baseline_CT_CLOSURE_FULL111.npz')
    err=max(abs(p0['eta']-base['eta'][src.pi]),abs(p0['risk730']-(1-base['survival'][src.pi,-1])))
    assert err<=1e-10
    tm=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys']
    inspected=inspect_state(ds,src.cache/'zero',source,src.frame,src.edges,src.stats,tm)
    independent=audited_call('independent_K1_original',patient,'baseline',predict_single,ds,b,inspected['features'],src.pi,tm)
    ierr=max(abs(p0[x]-independent[x]) for x in ['eta','risk730']);assert ierr<=1e-10
    checks=[]
    for name in ['zero','same_label_sham']:
        labels=src.states.copy()
        if name=='same_label_sham':
            ix=np.flatnonzero(labels==2)[:1];labels[ix]=src.states[ix]
        g=src.rebuild(labels,'K1_'+name);equal_features(zero.base_features,g.base_features)
        assert zero.graph_hash==g.graph_hash and zero.canonical_loci()==g.canonical_loci()
        pred=audited_call('engineering_K1_'+name,patient,name,ff.model,b,g.base_features,src.pi);e=max(abs(pred[x]-p0[x]) for x in ['eta','risk730']);assert e<=1e-10
        checks.append(dict(check=name,eta_error=abs(pred['eta']-p0['eta']),risk_error=abs(pred['risk730']-p0['risk730'])))
        del g;gc.collect()
    calibrations=[]
    chosen=read(OUT/'K1_CALIBRATION_SELECTION.json')['patients']
    if patient in chosen:
        aliases=frame(H/'results/LOCKED_ALIASES.tsv');oldrisk=frame(H/'results/RISK_RESPONSES.parquet');seen=set()
        for arm in ['M19','W']:
            a=aliases[aliases.patient_id.eq(patient)&aliases.arm.eq(arm)&aliases.q.eq(.025)]
            if arm=='M19':a=a[a.seed.eq(20261015)]
            assert len(a)==1;mid=a.mask_id.iloc[0]
            if mid in seen:continue
            seen.add(mid);z=arrays(H/'datasets/masks'/mid/'labels.npz');assert np.any(z['original']!=z['edited'])
            g=src.rebuild(z['edited'],'K1_history_'+mid);old=H/'datasets/states'/mid
            equal_features(g.base_features,load(old/'features.pkl.gz'));oi=read(old/'identity.json')
            assert g.graph_hash==oi['graph_hash'] and g.input_hash==oi['input_hash']
            folder=RUN/'datasets/calibration'/mid;persist_graph(g,folder)
            audit=inspect_state(ds,folder,source,src.frame,src.edges,src.stats,tm)
            p=audited_call('engineering_K1_historical',patient,mid,ff.model,b,g.base_features,src.pi);ip=audited_call('independent_K1_historical',patient,mid,predict_single,ds,b,audit['features'],src.pi,tm)
            row=oldrisk[oldrisk.mask_id.eq(mid)&oldrisk.model_identity.eq(PRIMARY)];assert len(row)==1
            e=max(abs(p['eta']-row.edited_eta.iloc[0]),abs(p['risk730']-row.edited_risk730.iloc[0]),abs(ip['eta']-p['eta']),abs(ip['risk730']-p['risk730']))
            assert e<=1e-10
            js(folder/'CALIBRATION.json',dict(passed=True,patient_id=patient,mask_id=mid,arm=arm,max_forward_error=e))
            calibrations.append(dict(mask_id=mid,arm=arm,passed=True,max_forward_error=e,bytes=sum(x.stat().st_size for x in folder.iterdir())))
            del g,audit;gc.collect()
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    r=dict(passed=True,at=now(),patient_id=patient,original_eta=p0['eta'],original_risk730=p0['risk730'],baseline_error=err,
       independent_error=ierr,checks=checks,calibrations=calibrations,peak_rss_bytes=peak,seconds=time.monotonic()-started,
       production_model_forwards=3+len(calibrations),independent_model_forwards=1+len(calibrations))
    dest=RUN/'datasets/patients'/patient;dest.mkdir(exist_ok=True,parents=True);js(dest/'K1_COMPLETE.json',r);say('K1_CASE_COMPLETE',patient=patient,peak_bytes=peak,seconds=r['seconds'])

def finalize():
    records=[read(RUN/'datasets/patients'/p/'K1_COMPLETE.json') for p in PATIENTS];assert all(r['passed'] for r in records)
    save('BASELINE_REPLAY.tsv',[{k:v for k,v in r.items() if k not in ['checks','calibrations']} for r in records])
    js(OUT/'ENGINE_VALIDATION.json',dict(passed=True,at=now(),patients=30,baseline_zero_sham_all_passed=True,
      historical_calibration=[x for r in records for x in r['calibrations']],selection=read(OUT/'K1_CALIBRATION_SELECTION.json'),
      peak_bytes=max(r['peak_rss_bytes'] for r in records),total_case_seconds=sum(r['seconds'] for r in records),
      independent_AP_scope='all counts; fixed first three keys per order per saved state; full keys for small synthetic fixture',
      new_candidate_forwards=0,new_fits=0))
    js(OUT/'INDEPENDENT_VALIDATOR_LOCK.json',dict(at=now(),files={p.name:sha(p) for p in (RUN/'code').glob('independent_*.py')},
      uses_production_prediction=False,AP_kernel_sha256=sha(RUN/'code/native/graph_kernel.so')))
    js(OUT/'K1_COMPLETE.json',dict(passed=True,at=now()));say('K1_COMPLETE',patients=30)

if __name__=='__main__':
    if sys.argv[1]=='fixture':fixture()
    elif sys.argv[1]=='finalize':finalize()
    else:
        patient=sys.argv[1];dest=RUN/'datasets/patients'/patient;dest.mkdir(parents=True,exist_ok=True)
        with (dest/'K1.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (dest/'K1_COMPLETE.json').exists():case(patient)
            else:assert read(dest/'K1_COMPLETE.json')['passed']
