from runtime import *
from independent_forward import predict_single
from independent_measure import inspect_state,triangle_type,canonical_AP,components
from independent_geometry import audit_relations

def type_map():
    # Independently canonicalize the complete registered triangle key list.
    model=load(rows(RUN/'plan/MODEL.tsv')[0]['path']);keys={k for g in model['state']['groups'] for k in g['keys']}
    keys.update('S02.S02.S19|'+x for x in ['PCP','PCC','PPP','0CP','0CC','0PP']);out={}
    for key in sorted(keys):
        ss,ee=key.split('|');s=[int(x[1:]) for x in ss.split('.')];e=[{'0':0,'C':1,'P':2}[x] for x in ee]
        out[key]=triangle_type(2,*s,*e)
    return out

def fixture():
    import platform,importlib.metadata,difflib
    js(OUT/'ENVIRONMENT.json',dict(at=now(),python=sys.version,executable=sys.executable,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','pyarrow','shapely','matplotlib']},numeric_threads=1,GPU_workers=0,cpu_affinity=sorted(os.sched_getaffinity(0))))
    (OUT/'IMPLEMENTATION_DIFF.txt').write_text('External239 isolated adapter changes:\n- All IO, temporary files, locks, accounting and checkpoints derive RUN from this code directory. Audit hook refuses writes outside RUN and raw image reads.\n- Source uses accepted external support, frozen original labels/runner_up, physical contacts, windows and content-checked geometry. No WSI encoding or feature reassignment.\n- CT schema contains exactly CT/CLOSURE_FULL111/slot25 and the inherited EXT5 clinical table vector; no internal patient row or clinical offset.\n- Existing measurement, native AP, frozen forward and independent measurement/forward are copied locally. They are never imported from history.\n- Added full coordinate contribution/range ledger, patient-aware prediction identity, atomic state receipts, independent masks and statistics, actual full restoration with original asset references.\n- No scientific definition, threshold, budget or contrast direction changed.\n')
    with (OUT/'IMPLEMENTATION_DIFF.txt').open('a') as f:
        f.write('\nExact shared-IO adapter diff against EXT3 (read-only source):\n')
        f.writelines(difflib.unified_diff((EXT/'code/common.py').read_text().splitlines(True),(RUN/'code/common.py').read_text().splitlines(True),fromfile=str(EXT/'code/common.py'),tofile='code/common.py'))
    provenance=[]
    for name in ['repository.py','measurement.py','original_numeric.py','original_geometry_functions.py','exact_geometry.py','packed_support.py','tissue_engine.py','parquet_stream.py','frozen_forward.py','forward_cache.py','independent_forward.py','independent_measure.py']:
        p=EXT/'code'/name;q=RUN/'code'/name;provenance.append(dict(file=name,source=str(p),source_sha256=sha(p),local_sha256=sha(q),copied_exact=sha(p)==sha(q)))
    assert all(x['copied_exact'] for x in provenance);table(OUT/'CODE_PROVENANCE.tsv',provenance)
    labels=np.array([2,2,19,3,2,19],np.int32);ids=np.array(list('abcdef'));edges=np.array([[0,1],[1,2],[2,3],[3,4],[4,5],[5,0]],int)
    pp=partition(ids,labels,edges);assert {tuple(np.flatnonzero(pp==p)) for p in set(pp)}==components(labels,edges)
    rr=np.zeros((6,6),np.uint8)
    for i,(a,b) in enumerate(edges):rr[a,b]=rr[b,a]=1+i%2
    rr[1,4]=rr[4,1]=2;actual=APKernal().enumerate(labels,rr);expected=[]
    for k in [4,5,6]:
        for ix in itertools.combinations(range(6),k):
            reached={ix[0]};todo=[ix[0]]
            while todo:
                a=todo.pop()
                for b in ix:
                    if rr[a,b] and b not in reached:reached.add(b);todo.append(b)
            if len(reached)==k:expected.append((canonical_AP(labels[list(ix)],rr[np.ix_(ix,ix)]),sum(1<<i for i in ix)))
    assert list(zip(*actual))==expected
    runner=np.array([1,19,2,0,3,1],np.int32);sel=np.array([1,0,0,0,1,0],bool)
    for recipient in [19,runner]:
        lab=labels.copy();lab[sel]=recipient if isinstance(recipient,int) else recipient[sel];assert np.array_equal(lab!=labels,sel)
    area=np.array([0,.002,.004,.009,.025]);delta=np.array([0,.0005,.0011,0,-.002]);assert min(area[abs(delta)>=.001])==.004
    assert (abs(np.array([.001,-.001]))>=.001).all() and 1-.025/.025==0
    from statistics_e4 import score_path
    fixture=pd.DataFrame(dict(actual_fraction_S02=area,delta_risk730=delta,delta_eta=delta*10,q=PLAN['q_budgets'],state_id=list('abcde'),changed_pixels=[0,2,4,9,25]))
    ep=PLAN['endpoints'][0];sc=score_path(fixture,ep);assert sc['hit'] and sc['a_star']==.004 and sc['response_sign']==1
    fixture['delta_risk730']=[0,0,0,0,.001];sc=score_path(fixture,ep);assert sc['hit'] and sc['E']==0 and sc['a_star']==.025
    fixture['delta_risk730']=0.;sc=score_path(fixture,ep);assert not sc['hit'] and sc['E']==0 and math.isnan(sc['a_star'])
    fixture.loc[0,'delta_risk730']=np.nan
    try:score_path(fixture,ep)
    except AssertionError:pass
    else:raise AssertionError('technical missing response must not be scored zero')
    js(OUT/'SYNTHETIC_FIXTURES.json',dict(passed=True,all_small_AP_keys=True,four_arm_mask_rules=True,partition=True,nonmonotone_minimum=True,threshold_inclusive=True,cap_hit_distinct_from_nohit=True))
    tm=type_map();js(OUT/'RAW_TRIANGLE_KEY_MAP.json',dict(keys=tm,implementation='independent scalar 6-permutation canonicalization'))
    old=rows(RUN/'plan/EXISTING_ALIASES.tsv');chosen=[]
    for pid in PATIENTS:
        if all(any(x['patient_id']==pid and x['arm']==arm and x['q']==.025 and (arm=='W' or x['seed']==20261015) and x['source_state_id']!='original' for x in old) for arm in ['M19','W']):chosen.append(pid)
        if len(chosen)==3:break
    js(OUT/'E1_CALIBRATION_SELECTION.json',dict(patients=chosen,rule='first three CASES-order patients with both nonzero M19 first seed and W at largest q; no response selection'))

def case(pid):
    dest=RUN/'datasets/patients'/pid;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'E1_COMPLETE.json').exists():assert read(dest/'E1_COMPLETE.json')['passed'];return
    started=time.monotonic();s=source(pid);g0=saved_original(s);ff=fast_forward_install(FrozenForward(s.ds));tm=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys']
    zero=s.rebuild(s.states.copy(),'E1_original');compare_graph(g0,zero)
    p=accounted('original_production',pid,'original',ff.model,s.ds.bundle,zero.base_features,0);old=old_prediction(pid)
    error=max(abs(p[k]-old[k]) for k in ['eta','risk730']);assert error<=1e-10
    ip=accounted('original_independent',pid,'original',predict_single,s.ds,s.ds.bundle,zero.base_features,0,tm)
    ierr=max(abs(p[k]-ip[k]) for k in ['eta','risk730']);assert ierr<=1e-10
    dump(dest/'INDEPENDENT_ORIGINAL.pkl',ip)
    checks=[];del zero;gc.collect()
    for name in ['zero','same_label_sham']:
        lab=s.states.copy()
        if name=='same_label_sham':
            ix=np.flatnonzero(lab==2)[:1];lab[ix]=s.states[ix]
        g=s.rebuild(lab,'E1_'+name);compare_graph(g0,g);v=accounted(name,pid,name,ff.model,s.ds.bundle,g.base_features,0)
        err=max(abs(v[k]-p[k]) for k in ['eta','risk730']);assert err<=1e-10
        checks.append(dict(kind=name,graph_hash=g.graph_hash,input_hash=g.input_hash,forward_error=err));del g;gc.collect()
    cal=[]
    if pid in read(OUT/'E1_CALIBRATION_SELECTION.json')['patients']:
        aa=rows(RUN/'plan/EXISTING_ALIASES.tsv')
        for arm in ['M19','W']:
            a=next(a for a in aa if a['patient_id']==pid and a['arm']==arm and a['q']==.025 and (arm=='W' or a['seed']==20261015));sid=a['source_state_id'];lab=arrays(a['source_labels_path'])['edited'];g=s.rebuild(lab,'E1_'+sid)
            oldfolder=EXT/'datasets/states'/sid;equal_features(g.base_features,load(oldfolder/'features.pkl.gz'));ident=read(oldfolder/'identity.json');assert g.graph_hash==ident['graph_hash'] and g.input_hash==ident['input_hash']
            folder=RUN/'datasets/calibration'/sid;persist_graph(g,folder);audit=inspect_state(s.ds,folder,dict(labels=s.states,patch_ids=s.ids,pixels=s.pixels),s.frame,s.edges,s.stats,tm)
            rel=audit_relations(folder,s.frame,s.geometry,s.rectangles,{})
            v=accounted('historical_production',pid,sid,ff.model,s.ds.bundle,g.base_features,0);iv=accounted('historical_independent',pid,sid,predict_single,s.ds,s.ds.bundle,audit['features'],0,tm)
            ref=old_prediction(pid,sid);err=max(abs(x[k]-ref[k]) for x in [v,iv] for k in ['eta','risk730']);assert err<=1e-10
            ledger,summary=full_ledger(s.ds,p,v);table(folder/'INPUT_LEDGER.parquet',ledger)
            r=dict(passed=True,patient_id=pid,state_id=sid,arm=arm,forward_error=err,ledger_error=summary['ledger_error'],**rel);js(folder/'CALIBRATION.json',r);cal.append(r);del g,audit;gc.collect()
    save_geometry_cache(s)
    js(dest/'E1_COMPLETE.json',dict(passed=True,at=now(),patient_id=pid,eta=p['eta'],risk730=p['risk730'],baseline_error=error,independent_error=ierr,checks=checks,calibrations=cal,seconds=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    say('E1_CASE_PASS',patient_id=pid,seconds=time.monotonic()-started)

def finalize():
    rr=[read(RUN/'datasets/patients'/p/'E1_COMPLETE.json') for p in PATIENTS];assert all(x['passed'] for x in rr)
    counter=read(RUN/'locks/FORWARD_COUNTER.json')
    expected=dict(original_production=239,original_independent=239,zero=239,same_label_sham=239,historical_production=6,historical_independent=6)
    assert counter['production']==0 and counter['validation']==968
    assert counter['attempts_by_category']==expected and counter['successes_by_category']==expected
    table(OUT/'BASELINE_REPLAY.tsv',[{k:v for k,v in x.items() if k not in ['checks','calibrations']} for x in rr])
    cal=[c for x in rr for c in x['calibrations']];assert len(cal)==6
    js(OUT/'ENGINE_VALIDATION.json',dict(passed=True,at=now(),patients=239,baseline_zero_sham_all_passed=True,calibration=cal,new_candidate_forwards=0,peak_bytes=max(x['peak_rss_bytes'] for x in rr),total_case_seconds=sum(x['seconds'] for x in rr)))
    js(OUT/'INDEPENDENT_VALIDATOR_LOCK.json',dict(files={p.name:sha(p) for p in (RUN/'code').glob('independent_*.py')},uses_production_forward=False,AP_kernel_sha256=sha(RUN/'code/native/graph_kernel.so'),AP_scope='all saved counts/opportunities; first 3 instances per order per state canonicalized independently; full AP keys on small fixture'))
    js(OUT/'E1_COMPLETE.json',dict(passed=True,at=now()));say('E1_COMPLETE')
if __name__=='__main__':
    if sys.argv[1]=='fixture':fixture()
    elif sys.argv[1]=='finalize':finalize()
    else:case(sys.argv[1])
