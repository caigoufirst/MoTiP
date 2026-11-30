"""R0 identity/replay, R1 pre-response design, R2 single-edge measurement."""
from core import *
from graph_counts import Graph
import pickle

def r0():
    assert not (OUT/'R1_COMPLETE.json').exists()
    audit=[]
    for p in sorted((RUN/'code_provenance/v121').glob('*.py')):
        tree=ast.parse(p.read_text());imports=[];calls=[];absolute=[]
        for node in tree.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):imports.append(ast.unparse(node))
            if not isinstance(node,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub,ast.Call):calls.append(ast.unparse(sub.func))
            for sub in ast.walk(node):
                if isinstance(sub,ast.Constant) and isinstance(sub.value,str) and sub.value.startswith(('/data/','/data1/')):absolute.append(sub.value)
        audit.append(dict(file=p.name,sha256=sha(p),imports=imports,import_time_calls=calls,absolute_paths=absolute,
            execution_policy='copy_only_never_import' if p.name not in ['recover_only.py','oracle_interface.py'] else 'standalone_numpy_only_copy_after_audit'))
    js(OUT/'OUTPUT_BINDING_AUDIT.json',dict(at=now(),passed=True,old_runtime_imports=0,
        historical_common_sets_RUN_OUT_and_atexit_persist=True,
        active_historical_modules=['recover_only.py','oracle_interface.py'],
        isolation='new core.py audit hook rejects writes outside new run; historical common/engine/design never imported',files=audit))
    for n in ['recover_only.py','oracle_interface.py']:
        src=RUN/'code_provenance/v121'/n
        tree=ast.parse(src.read_text())
        assert all(not isinstance(t,ast.ImportFrom) for t in tree.body)
        shutil.copy2(src,RUN/'code'/n)
    for n in ['TEACHERS.tsv','CASES_DEVELOPMENT.tsv','CASES_EVALUATION.tsv','MODELS.tsv']:
        shutil.copy2(OLD/'protocol'/n,RUN/'protocol'/n)
    for n in ['DESIGN_LOCK.json','QUERY_LOCK.json','FACTOR_SCALE_LOCK.json','FACTORS.tsv','IDENTIFICATION_PATIENTS.tsv','IDENTIFICATION_SOLVERS.tsv','IDENTIFICATION_RESULTS.parquet','actual_cases.tsv','EXPOSURE_AUDIT.tsv']:
        shutil.copy2(OLD/'results'/n,OUT/('REUSED_'+n))
    cfg=json.loads((RUN/'protocol/CONFIG.json').read_text());design=read(OUT/'REUSED_DESIGN_LOCK.json')
    assert len(design['patients'])==59 and len(design['eligible_patients'])==30
    assert design['eligible_patients']==cfg['historical_eligible_patient_ids']
    cases=table(OUT/'REUSED_actual_cases.tsv');dev=cases[cases.cohort.eq('development48')]
    assert len(dev)==48 and not set(dev.patient_id)&set(design['patients'])
    for r in cases.itertuples():assert json.loads(r.all_included_wsi_json)==[r.wsi_id],('unexpected WSI support',r.patient_id)
    pat=cases[cases.patient_id.isin(design['patients'])].copy()
    pat['eligible']=pat.patient_id.isin(design['eligible_patients']);pat['historical_evaluation_not_new_independent_validation']=True
    save('PATIENT_LOCK.tsv',pat);save('DEVELOPMENT_LOCK.tsv',dev)
    protected=set()
    for root in [OLD,Path(cfg['inputs']['v122'])]:
        for name in ['results','protocol','code']:
            protected.update(p for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        if (root/'RESULTS.html').exists():protected.add(root/'RESULTS.html')
    for r in csv.DictReader((RUN/'protocol/SOURCES.tsv').open(),delimiter='\t'):protected.add(Path(r['path']))
    plan_source=Path('/data/yixuandai/pure_tissue_ecology_20261008/paper_blueprint_20261019/next_round_v1_23')
    protected.update(p for p in plan_source.iterdir() if p.is_file());protected.add(plan_source.parent/'PAPER_PENDING_EXPERIMENTS.tsv')
    for r in table(RUN/'protocol/MODELS.tsv').itertuples():
        p=Path(r.path);assert sha(p)==r.sha256;protected.add(p)
    for r in cases[cases.cohort.eq('development48')|cases.patient_id.isin(design['eligible_patients'])].itertuples():
        protected.add(Path(r.graph_path))
        if r.cohort=='development48':
            native=Path('/data/yixuandai/pure_tissue_ecology_20261008/features/patients')/r.patient_id
            protected.add(native/'raw.pkl')
            if (native/'reconstructed_boundary_window_graphs.pkl').exists():protected.add(native/'reconstructed_boundary_window_graphs.pkl')
        if r.patient_id in design['eligible_patients']:
            for n in ['source_array_identity.npz','zero/parents.parquet','zero/all_pair_decisions.parquet','PREPARED.json','zero/identity.json']:
                protected.add(OLD/'cache'/r.patient_id/n)
            for n in ['zero/windows.parquet','zero/window_nodes.parquet','zero/loci.parquet']:
                protected.add(OLD/'cache'/r.patient_id/n)
            protected.add(OLD/'datasets/design'/(r.patient_id+'.json'))
            plan=read(OLD/'datasets/design'/(r.patient_id+'.json'))
            query=next(q for q in read(OUT/'REUSED_QUERY_LOCK.json')['cases'] if q['patient_id']==r.patient_id)
            selected={q.get('mask_id') for a in ['M_ID','W_ID'] for q in query[a] if q.get('mask_id')}
            for m in plan['masks']:
                if m['mask_id'] in selected and m['kind']=='tissue':
                    p=Path(m['labels_path']);assert sha(p)==m['labels_sha256'];protected.add(p)
            for mid in selected:
                for n in ['FACTORS.json','identity.json']:
                    p=OLD/'datasets/states'/mid/n
                    if p.exists():protected.add(p)
            for method in ['M-ID','W-ID']:protected.add(OLD/'datasets/identification'/r.patient_id/(method+'.npz'))
    rows=[];cached={}
    if (OUT/'SOURCE_MANIFEST_START.tsv').exists():cached={r.path:r for r in table(OUT/'SOURCE_MANIFEST_START.tsv').itertuples()}
    for j,p in enumerate(sorted(protected)):
        s=p.stat();prev=cached.get(str(p))
        if prev:
            assert prev.bytes==s.st_size and prev.mtime_ns==s.st_mtime_ns
            h=prev.sha256
        else:h=sha(p)
        rows.append(dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=h,read_only=True))
        if j%250==0:log('R0_SOURCE_IDENTITY',files=j,total=len(protected))
    save('SOURCE_MANIFEST_START.tsv',rows)
    from recover_only import recover
    from oracle_interface import responses,score_answers
    scales=np.array([v['scale'] for v in read(OUT/'REUSED_FACTOR_SCALE_LOCK.json')['factors']])
    factors=table(OUT/'REUSED_FACTORS.tsv');teachers=table(RUN/'protocol/TEACHERS.tsv',keep_default_na=False);coeff=teachers[['bA','bL','bT']].to_numpy(float)
    truth=table(OUT/'REUSED_IDENTIFICATION_PATIENTS.tsv');details=table(OUT/'REUSED_IDENTIFICATION_RESULTS.parquet')
    replay=[]
    for q in read(OUT/'REUSED_QUERY_LOCK.json')['cases']:
        patient=q['patient_id']
        if patient not in design['eligible_patients']:continue
        f=factors[factors.patient_id.eq(patient)].set_index('mask_id');baseline=f.loc['baseline',['A','L','T']].to_numpy(float)
        for method,key in [('M-ID','M_ID'),('W-ID','W_ID')]:
            X=[];ids=[];seen=set()
            for slot in q[key]:
                mid=slot.get('mask_id')
                if mid and mid not in seen:
                    seen.add(mid);delta=(f.loc[mid,['A','L','T']].to_numpy(float)-baseline)/scales
                    if np.any(delta!=0):X.append(delta);ids.append(mid)
            X=np.array(X).reshape(-1,3);y=responses(X,coeff);rec=recover(X,y);score=score_answers(rec['answers'],coeff,teachers.family)
            old=np.load(OLD/'datasets/identification'/patient/(method+'.npz'))
            for n,v in [('X',X),('y',y),('answers',rec['answers']),('beta',rec['beta']),('singular_values',rec['singular_values'])]:
                assert np.array_equal(old[n],v,equal_nan=True),(patient,method,n)
            d=details[details.patient_id.eq(patient)&details.method.eq(method)]
            for row in d.itertuples():
                k=['A','L','T'].index(row.factor);j=teachers.teacher_id.tolist().index(row.teacher_id);ans=rec['answers'][k,j]
                assert (pd.isna(row.answer) and np.isnan(ans)) or row.answer==ans
                assert row.correct==bool(ans==np.sign(coeff[j,k]))
            saved=truth[truth.patient_id.eq(patient)&truth.method.eq(method)].iloc[0]
            assert score['score_all_factors'][2]==saved.S_A
            assert score['false_structure_claim_rate']==saved.false_structure_claim_rate
            replay.append(dict(patient_id=patient,method=method,S_A=float(score['score_all_factors'][2]),answers_exact=True,saved_X_y_beta_spectrum_exact=True,unique_states=len(ids)))
    save('R0_REPLAY.tsv',replay)
    totals=pd.DataFrame(replay).groupby('method').S_A.sum().to_dict();assert totals=={'M-ID':29.,'W-ID':21.},totals
    js(OUT/'R0_COMPLETE.json',dict(at=now(),passed=True,screened=59,eligible=30,development_originals=48,all_selected_WSI_verified=True,
        replay_scores=totals,patient_answers_exact=True,old_runtime_imports=0,new_survival_forwards=0,protected_files=len(rows),source_manifest_sha256=sha(OUT/'SOURCE_MANIFEST_START.tsv')))
    record_reads('R0');log('R0_COMPLETE',scores=totals,protected_files=len(rows))

def extract_metadata(rec,evaluation):
    patient=rec.patient_id;folder=RUN/'datasets/original_metadata'/patient;folder.mkdir(exist_ok=True)
    if not evaluation:return extract_development_metadata(rec,folder)
    source=OLD/'cache'/patient
    with np.load(source/'source_array_identity.npz') as z:data={n:z[n].copy() for n in z.files}
    parents=table(source/'zero/parents.parquet');mapping={}
    for r in parents.itertuples():
        ix=np.array(r.patch_indices,int);old=np.unique(data['old_parents'][ix]);assert len(old)==1
        mapping[int(r.parent_id)]=int(old[0]);assert np.all(data['labels'][ix]==r.state)
        assert int(data['pixels'][ix].sum())==r.support_pixels
        assert hashlib.sha256('\n'.join(sorted(data['patch_ids'][ix])).encode()).hexdigest()==r.support_identity
    assert len(set(mapping.values()))==len(mapping)
    pair=table(source/'zero/all_pair_decisions.parquet');parents.parent_id=parents.parent_id.map(mapping)
    aa=pair.a.map(mapping).to_numpy(int);bb=pair.b.map(mapping).to_numpy(int);pair.a=np.minimum(aa,bb);pair.b=np.maximum(aa,bb)
    parents=parents.sort_values('parent_id').reset_index(drop=True);pair=pair.sort_values(['window_ordinal','a','b']).reset_index(drop=True)
    # Independently check original parent and coarse C/P/0 identities in SQLite.
    con=sqlite3.connect('file:'+rec.graph_path+'?mode=ro&immutable=1',uri=True)
    original=con.execute('SELECT region_id,state,area_px FROM regions ORDER BY region_id').fetchall()
    assert original==[tuple(map(int,x)) for x in parents[['parent_id','state','support_pixels']].to_numpy()]
    ww=con.execute('SELECT window_id,i,j,x0,y0,x1,y1 FROM windows ORDER BY i,j').fetchall();wi={x[0]:i for i,x in enumerate(ww)}
    coarse=sorted((wi[w],int(a),int(b),['none','C','P'].index(rel)) for w,a,b,rel in con.execute('SELECT window_id,a,b,relation FROM pair_decisions'))
    actual=[tuple(map(int,x)) for x in pair.loc[pair.window_ordinal.lt(len(ww)),['window_ordinal','a','b','relation_code']].to_numpy()]
    assert coarse==actual,('original graph relation mismatch',patient)
    con.close()
    parents.to_parquet(folder/'parents.parquet',index=False,compression='zstd');pair.to_parquet(folder/'all_pair_decisions.parquet',index=False,compression='zstd')
    np.savez_compressed(folder/'source_arrays.npz',**data)
    if evaluation:
        windows=table(source/'zero/windows.parquet');nodes=table(source/'zero/window_nodes.parquet');nodes.parent_id=nodes.parent_id.map(mapping)
        assert [tuple(map(int,x)) for x in windows[windows.is_coarse][['i','j','x0','y0','x1','y1']].to_numpy()]==[x[1:] for x in ww]
        for n,d in [('windows',windows),('window_nodes',nodes)]:d.to_parquet(folder/(n+'.parquet'),index=False,compression='zstd')
    pixels=data['pixels'];labels=data['labels'];area=int(pixels.sum())*.25/1e6
    js(folder/'IDENTITY.json',dict(patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,cohort=rec.cohort,
        A=float(pixels[labels==2].sum()/pixels.sum()),total_area_mm2=area,native_states=list(range(20)),source_array_sha256=sha(source/'source_array_identity.npz'),
        original_graph_path=rec.graph_path,source_parent_id_remap=mapping,original_parent_and_coarse_relations_exact=True,
        labels_hash=ah(labels),parents_hash=ah(data['old_parents']),areas_hash=ah(pixels),pair_hash=ah(pair[['window_ordinal','a','b','relation_code']].to_numpy(np.int64)),
        local_files={n:sha(p) for n,p in ((p.name,p) for p in folder.iterdir() if p.is_file() and p.name!='IDENTITY.json')}))
    return folder

def extract_development_metadata(rec,folder):
    """All 48 original graphs, including cases without a V1.21 runtime cache."""
    con=sqlite3.connect('file:'+rec.graph_path+'?mode=ro&immutable=1',uri=True)
    parents=pd.read_sql_query('SELECT region_id AS parent_id,state,area_px AS support_pixels,region_key AS support_identity FROM regions ORDER BY region_id',con)
    ww=con.execute('SELECT window_id,i,j FROM windows ORDER BY i,j').fetchall();wi={r[0]:i for i,r in enumerate(ww)};coord={(r[1],r[2]):i for i,r in enumerate(ww)}
    edge={(wi[w],int(a),int(b)):(int(length or 0),int(ds) if ds is not None else -1) for w,a,b,length,ds in con.execute('SELECT window_id,a,b,length_px,distance_sq FROM edges')}
    rows=[]
    for w,a,b,relation in con.execute('SELECT window_id,a,b,relation FROM pair_decisions'):
        key=(wi[w],int(a),int(b));length,ds=edge.get(key,(0,-1));rows.append((*key,['none','C','P'].index(relation),length,ds))
    con.close()
    native=Path('/data/yixuandai/pure_tissue_ecology_20261008/features/patients')/rec.patient_id
    with (native/'raw.pkl').open('rb') as f:raw=pickle.load(f)
    assert np.array_equal(raw['parent_state'],parents.state.to_numpy(int))
    assert np.array_equal(raw['parent_area_um2'],parents.support_pixels.to_numpy(int)*.25)
    reconstructed={}
    if (native/'reconstructed_boundary_window_graphs.pkl').exists():
        with (native/'reconstructed_boundary_window_graphs.pkl').open('rb') as f:reconstructed={tuple(map(int,r['indices'])):r['graph'] for r in pickle.load(f)}
    extra=0
    for aw,xy in enumerate(raw['window_indices']):
        ij=tuple(map(int,2*xy))
        if ij in coord:continue
        original=reconstructed[ij];w=len(coord);coord[ij]=w;extra+=1
        ps=sorted(map(int,raw['observation_parent'][raw['observation_window']==aw]));er={(int(e['a']),int(e['b'])):e for e in original['edges']}
        assert set(ps)==set(map(int,original['nodes']))
        for a,b in itertools.combinations(ps,2):
            e=er.get((a,b));code=['none','C','P'].index(e['relation']) if e else 0
            rows.append((w,a,b,code,int(e.get('length_px',0) or 0) if e else 0,int(e['distance_sq']) if e and e.get('distance_sq') is not None else -1))
    pair=pd.DataFrame(rows,columns=['window_ordinal','a','b','relation_code','contact_length_px','distance_sq']).sort_values(['window_ordinal','a','b']).reset_index(drop=True)
    parents.to_parquet(folder/'parents.parquet',index=False,compression='zstd');pair.to_parquet(folder/'all_pair_decisions.parquet',index=False,compression='zstd')
    total=int(parents.support_pixels.sum());A=float(parents.loc[parents.state.eq(2),'support_pixels'].sum()/total)
    assert np.isclose(total*.25/1e6,raw['D_area_mm2'],rtol=1e-12,atol=1e-10)
    js(folder/'IDENTITY.json',dict(patient_id=rec.patient_id,wsi_id=rec.wsi_id,source_id=rec.source_id,cohort=rec.cohort,A=A,total_area_mm2=total*.25/1e6,
        original_graph_path=rec.graph_path,original_graph_exact=True,native_AP_boundary_windows=extra,new_nonzero_states=0,
        pair_hash=ah(pair[['window_ordinal','a','b','relation_code']].to_numpy(np.int64)),
        metadata_source='native immutable SQLite plus saved original AP boundary graphs; no old runtime required',
        local_files={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='IDENTITY.json'}))
    return folder

def covariates(g,rec):
    degrees={k:defaultdict(set) for k in ['C','P','U']};areas={int(r.parent_id):int(r.support_pixels)*.25 for r in g.parents.itertuples()}
    for (a,b),indices in g.profile.items():
        codes=set(map(int,g.arr[indices,3]))
        for code,name in [(1,'C'),(2,'P')]:
            if code in codes:degrees[name][a].add(b);degrees[name][b].add(a)
        if codes&{1,2}:degrees['U'][a].add(b);degrees['U'][b].add(a)
    hist={}
    for p in areas:
        v=np.bincount([g.states[q] for q in degrees['U'][p]],minlength=20).astype(float)
        if v.sum():v/=v.sum()
        hist[p]=v
    rows=[]
    for a,b in sorted(g.p_edges()):
        indices=g.profile[(a,b)];d=g.pair.iloc[indices];ds=d.distance_sq.to_numpy(int);good=ds[ds>=0]
        gap=float(np.sqrt(good.min())*.5) if len(good) else np.nan
        aa=sorted([np.log1p(areas[a]),np.log1p(areas[b])]);v=aa[:]
        for name in ['C','P','U']:v+=sorted([len(degrees[name][a]),len(degrees[name][b])])
        v+=[gap];v+=list((hist[a]+hist[b])/2)+list(abs(hist[a]-hist[b]))
        codes=Counter(map(int,d.relation_code));eid=rec.patient_id+'|'+rec.wsi_id+'|'+str(a)+'|'+str(b)
        rows.append(dict(patient_id=rec.patient_id,wsi_id=rec.wsi_id,source_id=rec.source_id,cohort=rec.cohort,edge_id=eid,a=a,b=b,
            windows=len(d),P_windows=codes[2],C_windows=codes[1],zero_windows=codes[0],mixed_CP=bool(codes[1] and codes[2]),
            metadata_complete=bool(np.isfinite(v[:len(GEOM)]).all()),**dict(zip(COVARS,v))))
    return rows

def r1():
    assert read(OUT/'R0_COMPLETE.json')['passed'];assert not (OUT/'R2_COMPLETE.json').exists()
    cases=table(OUT/'REUSED_actual_cases.tsv');eligible=read(OUT/'REUSED_DESIGN_LOCK.json')['eligible_patients']
    cov=[];stats=[]
    for rec in cases[cases.cohort.eq('development48')|cases.patient_id.isin(eligible)].sort_values('patient_id').itertuples():
        folder=extract_metadata(rec,rec.patient_id in eligible);g=Graph(rec.patient_id);rows=covariates(g,rec);cov.extend(rows)
        stats.append(dict(patient_id=rec.patient_id,cohort=rec.cohort,candidate_edges=len(rows),parents=len(g.parents),pair_window_records=len(g.pair),
            original_graph_exact=True,original_metadata_bytes=sum(x.stat().st_size for x in folder.iterdir())))
        log('ORIGINAL_METADATA',patient=rec.patient_id,cohort=rec.cohort,candidates=len(rows))
    df=save('MATCH_COVARIATES.parquet',cov);save('ORIGINAL_METADATA_AUDIT.tsv',stats)
    dev=df[df.cohort.eq('development48')];means=[];seconds=[]
    for patient,d in dev.groupby('patient_id'):
        a=d[COVARS].to_numpy(float);means.append(np.nanmean(a,axis=0));seconds.append(np.nanmean(a*a,axis=0))
    mean=np.nanmean(means,axis=0);sd=np.sqrt(np.maximum(0,np.nanmean(seconds,axis=0)-mean*mean))
    # Avoid cancellation falsely treating an exactly constant coordinate as positive SD.
    for j,c in enumerate(COVARS):
        values=dev[c].dropna().unique()
        if len(values)==1:sd[j]=0.
    js(OUT/'MATCH_SCALE_LOCK.json',dict(at=now(),development_registered=48,development_with_candidates=len(means),
        per_patient_candidate_counts=dev.groupby('patient_id').size().to_dict(),covariates=COVARS,mean=mean,sd=sd,
        method='patient_equal_population_mean_and_sd_of_all_original_S02_S02_P_physical_pairs',
        missing_values='finite coordinates weighted within patient; exact missingness pattern matching; mandatory missing geometry rejects L slot',
        new_development_nonzero_states=0))
    pool=df[df.patient_id.isin(eligible)].copy();save('CANDIDATE_EDGE_POOL.parquet',pool)
    js(OUT/'COVARIATE_DEFINITIONS.json',dict(at=now(),geometry_covariates=GEOM,marginal_covariates=COMP,
        area='log1p(original parent support pixels * 0.25 um2)',degree='unique physical full original graph neighbors; C and P may both include a pair; U union once',
        gap='sqrt(minimum nonnegative original recorded squared boundary distance over all windows) * 0.5 um/px; no synthetic missing values',
        composition='unweighted unique U-neighbor marginal proportions; all 20 source-native indices 0..19, no state omitted; mean and absolute endpoint difference',
        state_label_note='Plan S01..S20 means 20 histogram coordinates. Historical native labels are S00..S19; S02=2 and S19=19 preserved exactly.',
        forbidden_inputs=['shared-neighbor identities','motif counts','edited factors','response','risk'],forbidden_inputs_used=False))
    queries=[];masks={};support=[];matching=[];oldq={q['patient_id']:q for q in read(OUT/'REUSED_QUERY_LOCK.json')['cases']}
    for patient in eligible:
        p=pool[pool.patient_id.eq(patient)].sort_values('edge_id');records=p.to_dict('records');byid={r['edge_id']:r for r in records};bypair={(r['a'],r['b']):r for r in records}
        g=Graph(patient);q0=oldq[patient];arms=[];failure=[];active=[q for q in q0['M_ID'][2:] if q.get('mask_id')]
        for method,key in [('M-ID','M_ID'),('W-ID','W_ID')]:
            arms.append(dict(method=method,seed=0,queries=[dict(q,slot=q.get('slot',q.get('query_slot'))) for q in q0[key]],historical_exact=True))
        def register(edge,method,seed,slot,target=None,distance=None,top=None):
            eid=edge['edge_id'];mid=patient+'_R_'+stable('V1.23','P_to_0',eid)[:20]
            if mid not in masks:
                rows=[]
                for idx in g.profile[(edge['a'],edge['b'])]:
                    w,a,b,old=map(int,g.arr[idx]);rows.append(dict(window_ordinal=w,a=a,b=b,before=old,after=0 if old==2 else old,applied=old==2))
                masks[mid]=dict(mask_id=mid,patient_id=patient,wsi_id=edge['wsi_id'],edge_id=eid,a=edge['a'],b=edge['b'],
                    operator='all_window_P_to_0_from_original',independent_from_original=True,windows=rows,original_relation_hash=g.base_hash,
                    original_metadata=str(g.folder.relative_to(RUN)),new_tissue_masks=0)
            return dict(slot=slot,mask_id=mid,status='available',edge_id=eid,a=edge['a'],b=edge['b'],target_edge_id=target,distance=distance,nearest_top_k=top)
        for seed in SEEDS:
            order=sorted(records,key=lambda r:(stable('V1.23','R-edge',seed,patient,r['edge_id']),r['edge_id']))
            rr=[dict(q,slot=j+1) for j,q in enumerate(q0['M_ID'][:2])]
            for slot in [3,4,5]:
                j=slot-3;rr.append(register(order[j],'R-edge',seed,slot) if j<len(order) else dict(slot=slot,mask_id=None,status='random_pool_exhausted'))
            arms.append(dict(method='R-edge',seed=seed,queries=rr))
            ll=[dict(q,slot=j+1) for j,q in enumerate(q0['M_ID'][:2])];used=set()
            for mq in q0['M_ID'][2:]:
                slot=mq['query_slot'];target=mq.get('edges',[None])[0]
                if not mq.get('mask_id'):
                    ll.append(dict(slot=slot,mask_id=None,status='shared_original_M_empty_slot'));continue
                t=bypair[tuple(target)];tv=np.array([t[c] for c in COVARS],float);options=[];caliper_n=0
                if np.isfinite(tv[:len(GEOM)]).all():
                    for row in records:
                        if row['edge_id']==t['edge_id'] or row['edge_id'] in used or row['wsi_id']!=t['wsi_id']:continue
                        rv=np.array([row[c] for c in COVARS],float)
                        if not np.array_equal(np.isnan(tv),np.isnan(rv)):continue
                        finite=np.isfinite(tv)&np.isfinite(rv);zero=(sd==0)&finite
                        if np.any(tv[zero]!=rv[zero]):continue
                        delta=np.zeros(len(sd));nz=(sd>0)&finite;delta[nz]=(rv[nz]-tv[nz])/sd[nz]
                        if np.any(abs(delta[:len(GEOM)])>1):continue
                        caliper_n+=1;dist=float(np.mean(delta[:len(GEOM)]**2)+np.mean(delta[len(GEOM):]**2))
                        options.append((dist,row['edge_id']))
                options.sort();top=options[:10]
                if top:
                    dist,eid=min(top,key=lambda z:(stable('V1.23','L-edge',seed,patient,slot,z[1]),z[1]));used.add(eid)
                    ll.append(register(byid[eid],'L-edge',seed,slot,t['edge_id'],dist,[e for _,e in top]));status='available'
                else:
                    status='mandatory_original_metadata_missing' if not np.isfinite(tv[:len(GEOM)]).all() else 'no_caliper_matched_alternative'
                    ll.append(dict(slot=slot,mask_id=None,status=status,target_edge_id=t['edge_id']));failure.append(dict(seed=seed,slot=slot,reason=status))
                matching.append(dict(patient_id=patient,seed=seed,slot=slot,target_edge_id=t['edge_id'],caliper_candidates=caliper_n,top_k=len(top),status=status,
                    selected_edge_id=ll[-1].get('edge_id'),distance=ll[-1].get('distance')))
            arms.append(dict(method='L-edge',seed=seed,queries=ll))
        support.append(dict(patient_id=patient,source_id=g.source['source_id'],candidate_edges=len(records),M_active_slots=len(active),
            L_supported_all_five_seeds=not failure,L_support_failures_json=json.dumps(failure),historical_evaluation=True))
        queries.append(dict(patient_id=patient,source_id=g.source['source_id'],wsi_id=g.source['wsi_id'],arms=arms))
    save('MATCH_AVAILABILITY.tsv',matching);save('L_SUPPORT_LOCK.tsv',support)
    js(OUT/'QUERY_LOCK.json',dict(at=now(),cases=queries,seeds=SEEDS,shared_tissue_slots=[1,2],relation_slots=[3,4,5],new_responses_read=False,
        random_order='ascending SHA256(V1.23|R-edge|seed|patient|canonical edge_id); without replacement',
        L_order='nearest top10 by distance then canonical ID; minimum seeded SHA256 within top10; without replacement active slots',
        logical_budget=5,patient_is_unit=True,seed_aggregation='mean of five; never best seed'))
    js(OUT/'MASK_LOCK.json',dict(at=now(),masks=sorted(masks.values(),key=lambda x:x['mask_id']),new_responses_read=False))
    analysis=dict(CFG['endpoints'],statistics=CFG['statistics'],factors=CFG['factors'],decoder=CFG['decoder'],
        full_MR=eligible,L_supported=[r['patient_id'] for r in support if r['L_supported_all_five_seeds']],
        balance='patient-equal mean of within-patient active-slot mean of (M - L) / development SD, after seed mean; max abs <=0.2',
        secondary_balance='pooled marginal distribution SMD also reported; no relaxation',
        gain_gate='minimum n>=20 and sources>=3; patient and source-cluster 97.5% CI score difference lower>0; both FPR difference upper<=.05; L balance pass',
        technical_sentinels='first patient in stable patient ID order; lexicographically first legal state in each new arm, drawn inside locked budget',
        independent='lexicographically first mask per patient per new arm; full exhaustive triples at all coarse windows, plus restore',
        duplicate_states='physical edge state deduplicated within design; exact baseline factor delta omitted; identical factor rows from different physical states retained as historical decoder does',
        method_scope='historical-patient developmental attribution; W is historical whole-tool reference; no new independent verification',
        new_responses_read=False,at=now())
    js(OUT/'ANALYSIS_LOCK.json',analysis)
    files={p.name:sha(p) for p in (RUN/'code').glob('*.py')}
    js(OUT/'CODE_LOCK.json',dict(at=now(),scientific_files=files,old_runtime_modules_imported=0))
    candidates=sum(q['status']=='available' for p in queries for arm in p['arms'] if arm['method'] in ['R-edge','L-edge'] for q in arm['queries'][2:])
    assert candidates<=900
    names=['PATIENT_LOCK.tsv','CANDIDATE_EDGE_POOL.parquet','MATCH_COVARIATES.parquet','MATCH_SCALE_LOCK.json','L_SUPPORT_LOCK.tsv','QUERY_LOCK.json','MASK_LOCK.json','CODE_LOCK.json','ANALYSIS_LOCK.json','COVARIATE_DEFINITIONS.json']
    js(OUT/'R1_COMPLETE.json',dict(at=now(),passed=True,new_responses_read=False,new_states_measured=0,candidate_relation_states_before_dedup=candidates,
        unique_relation_states=len(masks),L_supported=analysis['L_supported'],locks={n:sha(OUT/n) for n in names},
        original_metadata_bytes=sum(p.stat().st_size for p in (RUN/'datasets/original_metadata').rglob('*') if p.is_file())))
    record_reads('R1');log('R1_COMPLETE',before_dedup=candidates,unique=len(masks),L_support=len(analysis['L_supported']))

def r2():
    check_locks('R2');assert read(OUT/'R1_COMPLETE.json')['passed']
    from independent_counts import enumerate_full
    lock=read(OUT/'MASK_LOCK.json');queries=read(OUT/'QUERY_LOCK.json')['cases'];eligible=read(OUT/'ANALYSIS_LOCK.json')['full_MR']
    old=table(OUT/'REUSED_FACTORS.tsv');factors=[];state_rows=[];qa=[];restores=[];six=[];exposure=[];fullqa=[];resources=[];coverage=[]
    independent={}
    for p in queries:
        for method in ['R-edge','L-edge']:
            ids=sorted({q['mask_id'] for a in p['arms'] if a['method']==method for q in a['queries'][2:] if q.get('mask_id')})
            if ids:independent[(p['patient_id'],method)]=ids[0]
    started=time.monotonic()
    for pi,patient in enumerate(sorted(eligible)):
        t0=time.monotonic();g=Graph(patient);obs=g.observations();groups=g.group(obs);counts=g.counts(groups);base=g.factors(counts)
        frozen={n:sha(g.folder/n) for n in ['source_arrays.npz','parents.parquet','windows.parquet','window_nodes.parquet']}
        saved=old[old.patient_id.eq(patient)&old.mask_id.eq('baseline')].iloc[0]
        for k,v in base.items():
            if k.startswith('N_') or k=='physical_S02_S02_P_pairs':assert v==saved[k],(patient,k,v,saved[k])
            else:assert np.isclose(v,saved[k],rtol=1e-12,atol=1e-10),(patient,k,v,saved[k])
        # Zero-edit independently enumerates the full window universe.
        ic,ig=enumerate_full(g.parents,g.nodes,g.pair,g.window);assert ic==counts and ig==groups,(patient,'zero enumeration')
        fullqa.append(dict(patient_id=patient,method='zero_edit',mask_id='baseline',six_counts_exact=True,locus_windows_exact=True,restored=True))
        factors.append(dict(patient_id=patient,mask_id='baseline',**base))
        sparse_base=[dict(a=k[0],b=k[1],c=k[2],relation_code=k[3],type=v[0],components=[list(x) for x in v[1]]) for k,v in sorted(groups.items())]
        js(g.folder/'BASELINE_SIX_LOCI.json',sparse_base)
        masks=[m for m in lock['masks'] if m['patient_id']==patient]
        for mask in masks:
            mid=mask['mask_id'];edge=(mask['a'],mask['b']);folder=RUN/'datasets/states'/mid;folder.mkdir(exist_ok=True)
            assert mask['original_relation_hash']==g.base_hash and ah(g.arr)==g.base_hash
            indices=g.profile[edge];oldcodes=g.arr[indices,3].copy();assert np.any(oldcodes==2)
            for row,idx in zip(mask['windows'],indices):assert int(g.arr[idx,3])==row['before']
            changed_idx=np.array(indices)[oldcodes==2];g.arr[changed_idx,3]=0
            edited_hash=ah(g.arr);assert edited_hash!=g.base_hash
            updated,touched=g.update(obs,edge);aftergroups=g.group(updated);aftercounts=g.counts(aftergroups);value=g.factors(aftercounts)
            assert value['physical_S02_S02_P_pairs']==base['physical_S02_S02_P_pairs']-1
            assert value['A']==base['A'];assert sha(g.folder/'parents.parquet')==g.parent_hash
            assert all(sha(g.folder/n)==h for n,h in frozen.items()),(patient,mid,'frozen source invariant')
            for r in mask['windows']:coverage.append(dict(patient_id=patient,mask_id=mid,**r))
            # Persist full changed-window observations and every altered spatial locus group.
            transitions=[]
            for key in sorted(set(groups)|set(aftergroups)):
                before=groups.get(key);after=aftergroups.get(key)
                if before!=after:transitions.append(dict(a=key[0],b=key[1],c=key[2],relation_code=key[3],
                    before_type=before[0] if before else None,after_type=after[0] if after else None,
                    before_components=[list(x) for x in before[1]] if before else [],after_components=[list(x) for x in after[1]] if after else []))
            new_open=sum(len(r['after_components']) for r in transitions if r['after_type'] in ['0CP','0CC','0PP'] and not r['before_components'])
            js(folder/'MASK.json',mask);js(folder/'FACTORS.json',value);js(folder/'LOCUS_TRANSITIONS.json',transitions)
            js(folder/'CHANGED_WINDOW_OBSERVATIONS.json',[dict(window_ordinal=w,observations=[dict(a=k[0],b=k[1],c=k[2],relation_code=k[3],type=v) for k,v in sorted(rows.items())]) for w,rows in sorted(touched.items())])
            # Selected independent arm checks are full exhaustive enumeration, not a production delta function.
            checked=[method for (pat,method),sid in independent.items() if pat==patient and sid==mid]
            if checked:
                ep=g.pair.copy();ep.relation_code=g.arr[:,3]
                cc,gg=enumerate_full(g.parents,g.nodes,ep,g.window)
                assert cc==aftercounts and gg==aftergroups,(patient,mid,'independent edit')
                for method in checked:fullqa.append(dict(patient_id=patient,method=method,mask_id=mid,six_counts_exact=True,locus_windows_exact=True,restored=True))
            for typ in TYPES:six.append(dict(patient_id=patient,mask_id=mid,type=typ,before=counts[typ],after=aftercounts[typ],delta=aftercounts[typ]-counts[typ]))
            exp=Counter()
            for key,(typ,components) in groups.items():
                if edge[0] in key[:3] and edge[1] in key[:3]:exp[typ]+=len(components)
            exposure.append(dict(patient_id=patient,mask_id=mid,a=edge[0],b=edge[1],new_open_locus_groups=new_open,**{k:int(exp[k]) for k in TYPES}))
            factors.append(dict(patient_id=patient,mask_id=mid,**value))
            state_rows.append(dict(patient_id=patient,mask_id=mid,edge_id=mask['edge_id'],a=edge[0],b=edge[1],relative_folder=str(folder.relative_to(RUN)),
                original_metadata=mask['original_metadata'],original_relation_hash=g.base_hash,edited_relation_hash=edited_hash,edited_P_windows=len(changed_idx),
                C_windows_preserved=int(np.sum(oldcodes==1)),zero_windows_preserved=int(np.sum(oldcodes==0)),new_open_loci=new_open,
                factors_sha256=sha(folder/'FACTORS.json'),scope='complete_A_L_T_and_six_types_only_not_all_survival_inputs'))
            # Restore the actually edited arrays from the locked original manifest.
            g.arr[indices,3]=oldcodes;assert ah(g.arr)==g.base_hash
            restored,r_windows=g.update(obs,edge);rg=g.group(restored);assert rg==groups and g.counts(rg)==counts
            if checked:
                rp=g.pair.copy();rp.relation_code=g.arr[:,3];cc,gg=enumerate_full(g.parents,g.nodes,rp,g.window)
                assert cc==counts and gg==groups
            restores.append(dict(patient_id=patient,mask_id=mid,original_hash=g.base_hash,restored_hash=ah(g.arr),exact=True,counts_exact=True))
            qa.append(dict(patient_id=patient,mask_id=mid,labels_unchanged=True,parent_support_unchanged=True,area_unchanged=True,window_geometry_unchanged=True,
                all_P_windows_covered=True,C_windows_preserved=True,physical_P_pair_delta=-1,A_delta=0.,restore_hash_exact=True,technical_failure=False))
        resources.append(dict(patient_id=patient,seconds=time.monotonic()-t0,max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            states=len(masks),local_output_bytes=sum(p.stat().st_size for m in masks for p in (RUN/'datasets/states'/m['mask_id']).rglob('*') if p.is_file()),
            disk_free_bytes=shutil.disk_usage(RUN).free))
        save('RESOURCE_LEDGER.tsv',resources)
        if pi==0:
            js(OUT/'TECHNICAL_SENTINEL.json',dict(at=now(),passed=True,patient_id=patient,states=len(masks),
                first_stable_legal_per_arm={method:sid for (pat,method),sid in independent.items() if pat==patient},
                inside_900_budget=True,max_rss_KiB=resources[-1]['max_rss_KiB'],output_bytes=resources[-1]['local_output_bytes'],
                patient_workers=1,reason='single worker sufficient; limited output disk; no extra experiment'))
        log('R2_PATIENT_COMPLETE',patient=patient,states=len(masks),seconds=time.monotonic()-t0)
    save('NEW_FACTORS.tsv',factors);save('STATE_INDEX.tsv',state_rows);save('MANIPULATION_AUDIT.tsv',qa);save('RESTORE_LEDGER.tsv',restores)
    save('SIX_TYPE_COUNTS.tsv',six);save('MULTI_BACKGROUND_EXPOSURE.tsv',exposure);save('INDEPENDENT_FULL_ENUMERATION.tsv',fullqa)
    save('RELATION_COVERAGE.tsv',coverage)
    before=read(OUT/'R1_COMPLETE.json')['candidate_relation_states_before_dedup']
    assert len(state_rows)==read(OUT/'R1_COMPLETE.json')['unique_relation_states']
    js(OUT/'R2_COMPLETE.json',dict(at=now(),passed=True,unique_states=len(state_rows),candidate_states_before_dedup=before,
        independent_full_checks=len(fullqa),expected_new_arm_checks=len(independent),zero_checks=30,integer_counts_exact=True,
        all_restored=True,new_open_loci_counted=sum(r['new_open_loci'] for r in state_rows),new_tissue_masks=0,new_survival_forwards=0,
        new_training=0,new_auxiliary_predictor_fits=0,patient_workers=1,BLAS_threads=1,seconds=time.monotonic()-started))
    record_reads('R2');log('R2_COMPLETE',states=len(state_rows),full_checks=len(fullqa))

if __name__=='__main__':
    stage=sys.argv[1];assert stage in ['R0','R1','R2'];globals()[stage.lower()]()
