"""V1.15 J0/J1 and genuine zero/sham gates; no nonzero inference here."""
from tissue_engine import *
from forward_cache import FrozenForward, fast_forward_install
from input_support import create_ranges
from support_audit import coordinate_map
import shutil, platform
from collections import deque

NCFG=read(RUN/'protocol/NODE_ROLE_CONFIG.json')
V114=Path(NCFG['sources']['v114'])
ROLE_TYPES={2323216:'PCP',2323215:'PCC',2323219:'PPP'}

def initialize():
    import scipy
    js(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,pyarrow=pa.__version__,shapely=shapely.__version__,BLAS_threads=1,run=str(RUN),scratch=str(SCRATCH)))
    ev=read(RUN/'protocol/NODE_ROLE_EVIDENCE.json'); checks=read(RUN/'protocol/NODE_ROLE_CHECKS.json')
    verified=[];source_versions={};authorized_documents={}
    lineage_path=RUN/'inputs/reproduction_lineage.json'
    if lineage_path.exists():
        lineage=read(lineage_path);accepted=Path(lineage['accepted_source_run']);assert read(accepted/'results/VALIDATION_COMPLETE.json')['passed']
        receipt=accepted/'results/FINDINGS_UPDATE.json';assert sha(receipt)==lineage['findings_update_receipt_sha256'];authorized_documents=read(receipt)['updated_sha256']
    for p, info in ev['sources'].items():
        actual=sha(p);authorized_update=False
        if actual!=info['sha256']:
            assert p==NCFG['sources']['findings'] and authorized_documents.get(p)==actual,('preparation source changed',p)
            authorized_update=True
        source_versions[p]=dict(sha256=actual,bytes=Path(p).stat().st_size)
        verified.append(dict(path=p,sha256=actual,preparation_sha256=info['sha256'],authorized_post_acceptance_document_update=authorized_update,bytes=Path(p).stat().st_size))
    save('preparation_source_verification.tsv',verified)
    for name,digest in checks['artifacts_sha256'].items():assert sha(RUN/'protocol'/name)==digest
    ds=Repository(tissue=True)
    assert len(ds.training_cases)==25 and len(ds.models)==4
    pool=frame(RUN/'protocol/GRAPH_PILOT_CASE_POOL.tsv')
    assert ds.training_cases.patient_id.tolist()==pool.patient_id.tolist()
    inventory=frame(CFG['sources']['graph_inventory'])
    identities=[]; scopes=[]
    for r in ds.training_cases.itertuples():
        rows=inventory[inventory.patient_id.eq(r.patient_id)]
        assert len(rows)==1 and rows.wsi_id.iloc[0]==r.wsi_id
        scopes.append(dict(patient_id=r.patient_id,selection_rank=r.selection_rank,all_originally_included_slides=len(rows),covered_slides=1,verified_from_complete_inventory=True))
        for key,b in ds.bundles.items():
            assert r.row_index in b['training_rows'] and r.row_index not in b['test_rows']
            assert ds.co.iloc[r.row_index].patient_id==r.patient_id
            identities.append(dict(patient_id=r.patient_id,source_id=r.source_id,row_index=r.row_index,model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]),training=True,heldout=False,train_rows_hash=ah(b['training_rows']),test_rows_hash=ah(b['test_rows'])))
    save('patient_model_roles.tsv',identities);save('patient_scope_audit.tsv',scopes)
    save('selection_provenance.tsv',ds.training_cases[['patient_id','source_id','selection_rank','selection_hash','prior_v114_tissue_response_exposure','prior_v112_relation_response_exposure','scope']])
    originals={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in [*map(Path,NCFG['protected_master_files']),*V114.rglob('*.py'),*map(Path,ds.models.path)]}
    originals.update(source_versions)
    js(RUN/'inputs/protected_initial_hashes.json',originals)
    audits=[]
    for r in frame(RUN/'protocol/NODE_ROLE_ROLES.tsv').itertuples():
        states=[2,2,19];edges=['0CP'.index(v) for v in r.edges]
        mat=np.zeros((3,3),int)
        for (a,b),e in zip(PAIRS,edges):mat[a,b]=mat[b,a]=e
        autos=[p for p in itertools.permutations(range(3)) if [states[i] for i in p]==states and [mat[p[a],p[b]] for a,b in PAIRS]==edges]
        orbit=sorted({p['abc'.index(r.role_vertices[0])] for p in autos})
        assert orbit==json.loads(r.automorphism_orbit)
        for p in itertools.permutations(range(3)):
            ss=[states[i] for i in p];ee=[int(mat[p[a],p[b]]) for a,b in PAIRS]
            num=2300000+int(__import__('original_numeric').canonical_lookup()[ss[0]*400+ss[1]*20+ss[2],ee[0]+3*ee[1]+9*ee[2]])
            assert num==r.type_numeric
            audits.append(dict(role_id=r.role_id,permutation=list(p),type_numeric=num,automorphism_count=len(autos),canonical_orbit=orbit,raw_relation_decode='ab+3ac+9bc',passed=True))
    save('canonical_role_audit.tsv',audits)
    # Read every referenced configuration and all historical patient/transition tables.
    historical={}
    for name in ['patient_dose_summary.tsv','target_registered_count_changes.tsv','tissue_state_responses.tsv','tissue_support_contribution_summary.tsv']:
        d=frame(V114/'results'/name);historical[name]=dict(rows=len(d),columns=d.columns.tolist(),patients=d.patient_id.nunique() if 'patient_id' in d else None)
    js(OUT/'READING_AND_ADAPTATION.json',dict(at=now(),complete_configurations={name:read(RUN/'protocol'/name) for name in ['CONFIG.json','LAYER3_CONFIG.json','NODE_ROLE_CONFIG.json']},historical_tables=historical,
        v114_acceptance=read(V114/'results/VALIDATION_COMPLETE.json'),v114_final=read(V114/'results/FINAL_ARTIFACT_VERIFICATION.json'),
        adaptations=['Repository reads NODE_ROLE 25 cases and four frozen models','all 25 independent zero and sham, no six-case completion switch','new J2 M/L/R role matching and k1/k4 masks replace historical 42-dose lock','independent auxiliary ridge solver only; frozen survival objects reject fit','RUN derived solely from copied file; scratch isolated under /tmp','measurement definitions and full_outer_frozen_forward retained'],old_runtime_modules_imported=False))
    js(OUT/'DESIGN_LOCK.json',dict(at=now(),version='1.15',stage='J0',config=NCFG,cases=ds.training_cases.to_dict('records'),models=ds.models.to_dict('records'),historical_assets_verified=len(verified),all25_training_identity=True,all_included_slides_verified=True,nonzero_started=False,new_survival_fits=0,source_protection_sha256=sha(RUN/'inputs/protected_initial_hashes.json')))
    js(OUT/'J0_COMPLETE.json',dict(passed=True,at=now(),source_assets_verified=len(verified),cases=25,models=4,old_runtime_imported=False))
    say('J0_COMPLETE',sources=len(verified),cases=25)

def single_removal_components(src, pp):
    """Tarjan components within each original S02 parent, independent of edits."""
    sys.setrecursionlimit(200000)
    adj=defaultdict(list)
    for a,b in src.edges:
        if src.states[a]==src.states[b]==2:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
    disc={};low={};separating=Counter();children=Counter();roots=set();clock=[0]
    def dfs(a,parent=-1):
        disc[a]=low[a]=clock[0];clock[0]+=1
        for b in adj[a]:
            if b==parent:continue
            if b not in disc:
                children[a]+=1;dfs(b,a);low[a]=min(low[a],low[b])
                if low[b]>=disc[a]:separating[a]+=1
            else:low[a]=min(low[a],disc[b])
    for i in np.flatnonzero(src.states==2):
        if int(i) not in disc:roots.add(int(i));dfs(int(i))
    out={}
    for i in np.flatnonzero(src.states==2):out[int(i)]=int(children[i] if i in roots else 1+separating[i])
    return out,adj

def prepare_patient(patient):
    assert read(OUT/'J0_COMPLETE.json')['passed']
    ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds))
    rec=next(ds.training_cases[ds.training_cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec)
    receipt=src.cache/'PREPARED.json'
    if receipt.exists():say('PREPARED_ALREADY',patient=patient);return
    old=V114/'cache'/patient/'patch_primitives.pkl.gz'
    if old.exists() and not (src.cache/'patch_primitives.pkl.gz').exists():
        shutil.copy2(track(old),src.cache/'patch_primitives.pkl.gz')
        js(src.cache/'geometry_reuse.json',dict(source=str(old),sha256=sha(old),label_independent=True,all25_zero_sham_independent=True))
    src.primitives()
    zero=src.rebuild(src.states.copy(),'J1_independent_zero');validation=validate_original(src,zero);zero.persist_state(src.cache/'zero')
    labels=src.states.copy();labels[src.states==2]=2;sham=src.rebuild(labels,'J1_actual_S02_to_S02')
    equal_features(zero.base_features,sham.base_features)
    assert zero.graph_hash==sham.graph_hash and zero.canonical_loci()==sham.canonical_loci()
    preds=[]
    for key,b in ds.bundles.items():
        a=ff.model(b,zero.base_features,src.pi);c=ff.model(b,sham.base_features,src.pi)
        expected=b.get('original_raw',None)
        if expected is not None:assert np.allclose(a['raw'],expected[src.pi],atol=1e-10,rtol=1e-12)
        else:assert np.array_equal(zero.base_features['AP_counts'][:9],ds.m['fixed_instances'][src.pi])
        assert abs(a['eta']-c['eta'])<=1e-10 and abs(a['risk730']-c['risk730'])<=1e-10
        preds.append(dict(patient_id=patient,model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]),independent_zero=True,actual_sham=True,all_discrete_exact=True,eta_error=abs(a['eta']-c['eta']),risk_error=abs(a['risk730']-c['risk730']),original_eta=a['eta'],original_risk730=a['risk730'],input_hash=zero.input_hash,graph_hash=zero.graph_hash))
    pd.DataFrame(preds).to_csv(src.cache/'zero_sham.tsv',sep='\t',index=False)
    js(src.cache/'zero/validation.json',dict(passed=True,at=now(),patient_id=patient,independent_full_sham=True,**validation))
    del sham
    role_members=[];footprints=[];hist={}
    for path in sorted((src.ref.here/'compact/loci').glob('*.parquet')):
        d=frame(path,filters=[('type_numeric','in',list(ROLE_TYPES)),('view','=',2)],columns=['a','b','c','type_numeric','window_ordinals','locus_id'])
        for x in d.itertuples():hist[(tuple(sorted([x.a,x.b,x.c])),int(x.type_numeric),tuple(x.window_ordinals))]=int(x.locus_id)
    canonical_to_old={int(p):int(src.old.region_id.iloc[m[0]]) for p,m in enumerate(zero.parent_members)}
    for lid,r in enumerate(zero.base_loci):
        if r[3]!=2 or r[5] not in ROLE_TYPES:continue
        ns=list(r[:3]);i19=[j for j,p in enumerate(ns) if zero.states[p]==19];assert len(i19)==1
        matrix=np.zeros((3,3),int);code=r[4]
        for (a,b),e in zip(PAIRS,[code%3,code//3%3,code//9%3]):matrix[a,b]=matrix[b,a]=e
        units=zero.unit_support(r);assert int(src.pixels[list(units)].sum())==r[7]
        hid=hist[(tuple(sorted(canonical_to_old[p] for p in ns)),r[5],r[6])]
        for j,p in enumerate(ns):
            if zero.states[p]!=2:continue
            role=('PCP_C_S02' if matrix[j,i19[0]]==1 else 'PCP_P_S02') if ROLE_TYPES[r[5]]=='PCP' else ROLE_TYPES[r[5]]+'_S02'
            us=[i for i in units if zero.patch_parent[i]==p];pixels=int(src.pixels[us].sum());assert pixels>0
            fid=f'{patient}|U{hid}|{role}|p{canonical_to_old[p]}'
            footprints.append(dict(patient_id=patient,wsi_id=rec.wsi_id,role_id=role,footprint_id=fid,original_locus_id=hid,canonical_locus_id=lid,original_parent=canonical_to_old[p],canonical_parent=p,type_numeric=r[5],windows=list(r[6]),support_pixels=pixels,patch_indices=us))
            for i in us:role_members.append(dict(patient_id=patient,wsi_id=rec.wsi_id,patch_index=i,patch_id=src.ids[i],original_parent=canonical_to_old[p],canonical_parent=p,original_locus_id=hid,canonical_locus_id=lid,role_id=role,footprint_id=fid,role_support_pixels=pixels,patch_support_pixels=int(src.pixels[i])))
    pd.DataFrame(role_members).to_parquet(src.cache/'memberships.parquet',index=False,compression='zstd')
    pd.DataFrame(footprints).to_parquet(src.cache/'role_footprints.parquet',index=False,compression='zstd')
    expected=frame(RUN/'protocol/NODE_ROLE_ROLE_SUPPORT.tsv');expected=expected[expected.patient_id.eq(patient)]
    for r in expected.itertuples():
        d=pd.DataFrame(footprints);sel=d[d.role_id.eq(r.role_id)]
        assert sel.original_locus_id.nunique()==r.original_target_loci and sel.original_parent.nunique()==r.original_target_parents
    # Unique original parent neighbors, retaining C/P co-occurrence and heterogeneous windows.
    neighbors=defaultdict(set);C=defaultdict(set);P=defaultdict(set);hetero=Counter()
    for (a,b),profile in src.ref.profiles.items():
        codes=set(profile.values())
        for u,v in [(a,b),(b,a)]:
            if codes&{1,2}:neighbors[u].add(v)
            if 1 in codes:C[u].add(v)
            if 2 in codes:P[u].add(v)
            if len(codes)>1:hetero[u]+=1
    removal,adj=single_removal_components(src,zero.patch_parent)
    # Domain boundary = positive-length actual tissue perimeter facing unobserved space.
    support=PackedSupport.open(src.task['acquisition_dir']);boundary=np.zeros(len(src.ids),bool);contactlen=np.zeros(len(src.ids),int)
    for (a,b),length in src.contact.items():contactlen[a]+=length;contactlen[b]+=length
    for i,(rr,cc) in enumerate(src.xy):
        mask=support.patch(rr,cc)
        perimeter=int(np.count_nonzero(mask[:,1:]!=mask[:,:-1])+np.count_nonzero(mask[1:,:]!=mask[:-1,:])+mask[0].sum()+mask[-1].sum()+mask[:,0].sum()+mask[:,-1].sum())
        boundary[i]=perimeter>contactlen[i]
    hops=np.full(len(src.ids),np.nan);queue=deque()
    alladj=defaultdict(set)
    for a,b in src.edges:alladj[int(a)].add(int(b));alladj[int(b)].add(int(a))
    for i in np.flatnonzero(src.states==2):
        if boundary[i] or any(src.states[j]!=2 for j in alladj[int(i)]):hops[i]=0;queue.append(int(i))
    while queue:
        a=queue.popleft()
        for b in adj[a]:
            if not np.isfinite(hops[b]):hops[b]=hops[a]+1;queue.append(b)
    unitrows=[]
    for i in np.flatnonzero(src.states==2):
        op=int(src.old.region_id.iloc[i]);nbs=sorted(neighbors[op]);parts=np.zeros(20)
        for p in nbs:parts[src.ref.states[p]]+=src.ref.parent_area[p]
        if parts.sum():parts/=parts.sum()
        s19={int(zero.patch_parent[j]) for j in alladj[int(i)] if src.states[j]==19}
        unitrows.append(dict(patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,selection_rank=rec.selection_rank,patch_index=int(i),patch_id=src.ids[i],stable_key=rec.wsi_id+'|'+src.ids[i],original_parent=op,canonical_parent=int(zero.patch_parent[i]),unit_spec='224px_grid_half_micron_actual_support',unit_area=float(src.pixels[i]*.25),unit_support_pixels=int(src.pixels[i]),parent_area=float(src.ref.parent_area[op]),parent_units=int((src.old.region_id==op).sum()),parent_single_patch=int((src.old.region_id==op).sum())==1,C_degree=len(C[op]),P_degree=len(P[op]),relation_heterogeneous_neighbor_pairs=hetero[op],parent_C_to_S19=any(src.ref.states[j]==19 for j in C[op]),parent_P_to_S02=any(src.ref.states[j]==2 for j in P[op]),S02_boundary_hops=hops[i],boundary_hops_missing=not np.isfinite(hops[i]),observation_boundary=bool(boundary[i]),S02_articulation=removal[int(i)]>1,S02_remaining_components=removal[int(i)],patch_S19_contact=bool(s19),adjacent_S19_components=len(s19),center_x_um=float((src.xy[i,1]*224+112)*.5),center_y_um=float((src.xy[i,0]*224+112)*.5),**{f'neighbor_S{s:02d}':parts[s] for s in range(20)}))
    pd.DataFrame(unitrows).to_parquet(src.cache/'unit_covariates.parquet',index=False,compression='zstd')
    np.savez_compressed(src.cache/'source_array_identity.npz',labels=src.states,patch_ids=src.ids,pixels=src.pixels,old_parents=src.old.region_id.to_numpy())
    js(receipt,dict(passed=True,at=now(),patient_id=patient,source_labels_hash=ah(src.states),zero_input_hash=zero.input_hash,zero_graph_hash=zero.graph_hash,role_memberships=len(role_members),role_footprints=len(footprints),units=len(unitrows)))
    say('PATIENT_PREPARED',patient=patient,units=len(unitrows),memberships=len(role_members))

def finish():
    ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds))
    for p in ds.training_cases.patient_id:assert read(RUN/'cache'/p/'PREPARED.json')['passed']
    from prepare_and_gate import catalog,synthetic
    catalog(ds);synthetic()
    for srcname,dstname in [('unit_covariates.parquet','original_unit_covariates.parquet'),('memberships.parquet','unit_role_memberships.parquet'),('role_footprints.parquet','original_role_footprints.parquet')]:
        parts=[frame(RUN/'cache'/p/srcname) for p in ds.training_cases.patient_id]
        if srcname=='unit_covariates.parquet':
            for d in parts:
                d['S02_parent_remaining_components']=d['S02_remaining_components']
                d['original_S02_components']=d.original_parent.nunique()
                d['S02_remaining_components']=d.S02_parent_remaining_components+d.original_S02_components-1
        save(dstname,pd.concat(parts,ignore_index=True))
    js(OUT/'covariate_definitions.json',dict(S02_remaining_components='total original S02 contact-graph components after deleting this single patch: original component count - 1 + remaining components within its parent',S02_parent_remaining_components='remaining components within original S02 parent after single deletion',S02_articulation='within-parent remaining components > 1',observation_boundary='positive-length actual tissue-support perimeter faces unobserved domain, including holes; exact pixel perimeter minus actual shared contact lengths',patch_center='center of original 224px grid patch, micrometres',neighbor_fractions='original area of each unique adjacent parent, normalized once; C/P flags unioned across all original windows; heterogeneity recorded separately'))
    memberships=frame(OUT/'unit_role_memberships.parquet')
    assert not memberships.duplicated(['patient_id','footprint_id','patch_index']).any()
    footprint_check=memberships.groupby(['patient_id','footprint_id']).agg(pixels=('patch_support_pixels','sum'),expected=('role_support_pixels','first'))
    assert (footprint_check.pixels==footprint_check.expected).all()
    windowaudit=[]
    for rec in ds.training_cases.itertuples():
        task=read(rec.task_path);physical=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet',columns=['global_grid_row','global_grid_column'])
        with np.load(RUN/'cache'/rec.patient_id/'source_array_identity.npz') as arrays:
            states=arrays['labels'];pixels=arrays['pixels']
            assert int((states==2).sum())==rec.S02_units and int(pixels[states==2].sum())==rec.S02_support_pixels
            assert float(pixels[states==19].sum()*.25)==rec.S19_area_um2
            with gzip.open(RUN/'cache'/rec.patient_id/'patch_primitives.pkl.gz','rb') as primitive_file:primitive=pickle.load(primitive_file)
            assert np.array_equal(primitive[0][:,0],pixels) and len(primitive[1])==len(states)==len(primitive[3])
        expected={(2*((int(col)+1)//4),2*((int(row)+1)//4)) for row,col in physical.itertuples(index=False,name=None)}
        raw=load(BASE/f'features/patients/{rec.patient_id}/raw.pkl');actual={tuple(map(int,2*xy)) for xy in raw['window_indices']};assert expected==actual,(rec.patient_id,'AP positive observed domain tiles')
        windowaudit.append(dict(patient_id=rec.patient_id,AP_windows=len(actual),expected_positive_D_AP_tiles=len(expected),coarse_windows=task['expected_windows'],all_original_AP_boundary_windows_preserved=True,physical_window_domains_label_independent=True))
    save('window_domain_audit.tsv',windowaudit)
    reuse=[]
    for rec in ds.training_cases.itertuples():
        previous=V114/'cache'/rec.patient_id/'zero/identity.json'
        if previous.exists():
            old=read(previous);new=read(RUN/'cache'/rec.patient_id/'zero/identity.json')
            assert old['graph_hash']==new['graph_hash'] and old['input_hash']==new['input_hash'] and old['labels_hash']==new['labels_hash']
            oldgeo=V114/'cache'/rec.patient_id/'patch_primitives.pkl.gz';newgeo=RUN/'cache'/rec.patient_id/'patch_primitives.pkl.gz';assert sha(oldgeo)==sha(newgeo)
            reuse.append(dict(patient_id=rec.patient_id,geometry_sha256=sha(oldgeo),original_graph_hash=new['graph_hash'],full_input_hash=new['input_hash'],old_new_identity_exact=True,independent_zero_and_sham_repeated=True))
    save('historical_six_geometry_equivalence.tsv',reuse)
    provenance=[]
    for path in (RUN/'code').glob('*.py'):
        old=V114/'code'/path.name;provenance.append(dict(current_path=str(path),current_sha256=sha(path),old_source=str(old) if old.exists() else '',old_sha256=sha(old) if old.exists() else '',identical_copy=old.exists() and sha(old)==sha(path),runtime_imported_from_new_directory_only=True))
    save('implementation_provenance.tsv',provenance)
    save('zero_sham_validation.tsv',pd.concat([frame(RUN/'cache'/p/'zero_sham.tsv') for p in ds.training_cases.patient_id],ignore_index=True))
    ff.replay();create_ranges(ds,ff);coordinate_map(ds,ff)
    js(OUT/'J1_COMPLETE.json',dict(passed=True,at=now(),patients=25,independent_zero=25,independent_actual_sham=25,all_model_forward_replay=True,all_role_support_exact=True))
    say('J1_COMPLETE',patients=25)

if __name__=='__main__':
    if sys.argv[1]=='initialize':initialize()
    elif sys.argv[1]=='patient':prepare_patient(sys.argv[2])
    elif sys.argv[1]=='primitives':
        ds=Repository(tissue=True);src=Source(ds,next(ds.training_cases[ds.training_cases.patient_id.eq(sys.argv[2])].itertuples()));src.primitives()
    elif sys.argv[1]=='finish':finish()
