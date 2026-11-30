"""E5 all-state audit. No production graph/forward/scoring modules imported."""
from common import *
from independent_measure import inspect_state
from independent_forward import predict_single,raw_single
from independent_geometry import audit_relations
from independent_masks import check_patient
import independent_forward
independent_forward.load=lru_cache(maxsize=64)(load)  # Frozen parameters only.

def independent_context(pid,pixels):
    fam=frame(CFG['sources']['family_dictionary']);root=read('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923/inputs/asset_manifest.json')['root_groups']
    ds=SimpleNamespace(nf=len(fam),ng=len(root),cg=fam.root_group_index.to_numpy(int),keys16=np.asarray(read(RUN/'protocol/PORTABLE_DICTIONARY.json')['keys16'],np.uint64),m={'areas':np.asarray([sum(map(int,pixels))*.25/1e6])})
    ds.lut={(int(r.block),int(r.root_S),*sorted(json.loads(r.other_S_json))):int(r.feature_index) for r in fam.itertuples()}
    ds.rootmap={(['contact_only','proximity_only','typed_union'].index(v)*3+['dyad','open_path','triangle'].index(s),int(r)):i for i,(v,s,r) in enumerate(root)}
    cl=next(x for x in rows(EXT5/'CLINICAL_MAPPING_VALIDATED.tsv') if x['patient_id']==pid)
    ds.co=pd.DataFrame([dict(age=float(cl['age_years']),male=int(cl['male_known_mapping']),stage=cl['stage'])])
    model=rows(RUN/'protocol/MODELS.tsv')[0];b=load(model['path']);return ds,b

def clinical_values(ds,b):
    bone=load(b['bone_path']);base=load(Path(bone['context'])/'clinical.pkl')['base'];st=base['state'];p=ds.co.iloc[0]
    raw=np.array([st['median'] if pd.isna(p.age) else p.age,p.male,*[int(p.stage==s) for s in ['II','III','IV','unknown']],int(pd.isna(p.age))],float)
    return (raw[st['ids']]-st['mean'])/st['scale']

def independent_coefficients(b,nraw):
    st=b['state'];raw=np.zeros(nraw);raw[st['keep']]=np.asarray(b['beta'])/st['scale']
    for j in st.get('zero_design_positions',[]):raw[int(st['keep'][j])]=0
    coeff=dict(AP_registered_raw=raw)
    outer=load(b['bone_path']);ctx=Path(outer['context']);clinical=load(ctx/'clinical.pkl')['base'];coeff['clinical_standardized']=np.asarray(clinical['model'].coef_)
    gen=load(ctx/'generators'/(outer['features']['generators'][0]+'.pkl'));mult=float(outer['model'].coef_[0]/gen['scale']);child=load(gen['full_model_path']);pos=0
    for bank,keep in zip(child['features']['banks'],child['features']['keeps']):
        transform=load(Path(child['context'])/'transforms'/(bank+'.pkl'));nf=sum(x['loadings'].shape[1] for x in transform['blocks']);fcoef=np.zeros(nf);keep=np.asarray(keep)
        nk=int(keep.sum()) if keep.dtype==bool else len(keep);fcoef[keep]=np.asarray(child['model'].coef_)[pos:pos+nk];pos+=nk
        c=np.zeros(len(transform['positions']));offset=0
        for block in transform['blocks']:
            width=block['loadings'].shape[1];c[np.asarray(block['positions'],int)]+=block['loadings']@fcoef[offset:offset+width];offset+=width
        coeff[bank+'_standardized']=c*mult
    return coeff

def independent_accounted(pid,sid,fn,*args):
    # Own accounting implementation shares only the new RUN budget namespace.
    with (RUN/'locks/forward.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);c=read(RUN/'locks/FORWARD_COUNTER.json');assert c['validation']<5924;c['validation']+=1
        c['attempts_by_category']['new_independent']=c['attempts_by_category'].get('new_independent',0)+1;js(RUN/'locks/FORWARD_COUNTER.json',c)
        with (RUN/'logs/FORWARD_EVENTS.jsonl').open('a') as log:log.write(json.dumps(dict(at=now(),kind='attempt',category='new_independent',patient_id=pid,state_id=sid,independent_implementation=True))+'\n')
    p=fn(*args)
    with (RUN/'locks/forward.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);c=read(RUN/'locks/FORWARD_COUNTER.json');c['successes_by_category']['new_independent']=c['successes_by_category'].get('new_independent',0)+1;js(RUN/'locks/FORWARD_COUNTER.json',c)
        with (RUN/'logs/FORWARD_EVENTS.jsonl').open('a') as log:log.write(json.dumps(dict(at=now(),kind='success',category='new_independent',patient_id=pid,state_id=sid,eta=p['eta'],risk730=p['risk730']))+'\n')
    return p

def case(pid):
    for name,digest in read(OUT/'CODE_LOCK.json')['scientific_files'].items():assert sha(RUN/'code'/name)==digest
    target=OUT/'E5_CASES'/(pid+'.json');target.parent.mkdir(exist_ok=True)
    if target.exists():assert read(target)['passed'];return
    c=next(x for x in CASES if x['patient_id']==pid);source=arrays(c['runner_up_path']);ds,b=independent_context(pid,source['pixels']);m=read(EXT/'datasets/inputs'/pid/'explicit_manifest.json');patch=frame(m['support_path']);contacts=frame(m['contacts_path'])[['patch_a','patch_b']].to_numpy(int)
    assert sha(c['geometry_path'])==c['geometry_sha256'];stats,rectangles,geometry,_=load(c['geometry_path']);tm=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys']
    aliases=rows(OUT/'ALIAS_LOCK.tsv');maskaudit,trans=check_patient(pid,aliases)
    actual=frame(OUT/'ACTUAL_TRANSITIONS.tsv',dtype={'patient_id':str});actual=actual[actual.patient_id.eq(pid)];seen=set()
    for a in [x for x in aliases if x['patient_id']==pid]:
        sid=a['state_id']
        if sid in seen:continue
        seen.add(sid);labels=source['labels'] if sid=='original' else arrays(a['labels_path'])['edited'];expected=defaultdict(int)
        for before,after,pix in zip(source['labels'],labels,source['pixels']):expected[int(before),int(after)]+=int(pix)
        recorded={(int(r.original_state),int(r.edited_state)):int(r.pixels) for r in actual[actual.state_id.eq(sid)].itertuples()};assert dict(expected)==recorded,(pid,sid,'actual transition table')
    maskaudit['all_actual_transitions_exact']=True
    original=EXT/'datasets/originals'/pid/'original';zero=inspect_state(ds,original,source,patch,contacts,stats,tm)
    baseline=load(RUN/'datasets/patients'/pid/'INDEPENDENT_ORIGINAL.pkl');br=read(RUN/'datasets/patients'/pid/'E1_COMPLETE.json');assert br['passed'] and br['independent_error']<=1e-10
    coefficients=independent_coefficients(b,len(baseline['raw']))
    # E1 already performed the required 239 independent baseline forwards.
    assert abs(baseline['eta']-br['eta'])<=1e-10 and abs(baseline['risk730']-br['risk730'])<=1e-10
    assert np.array_equal(raw_single(ds,b,zero['features'],0,tm),baseline['raw'])
    cache={};original_geometry=audit_relations(original,patch,geometry,rectangles,cache);records=[];errors=defaultdict(float)
    masks=[m for m in read(OUT/'MASK_LOCK.json')['new_unique_states'] if m['patient_id']==pid]
    for m in masks:
        sid=m['state_id'];folder=RUN/'datasets/states'/sid;receipt=verify_receipt(folder)
        if (folder/'INDEPENDENT_ACCEPTANCE.json').exists():records.append(read(folder/'INDEPENDENT_ACCEPTANCE.json'));continue
        s=inspect_state(ds,folder,source,patch,contacts,stats,tm);assert ah(s['labels'])==m['labels_hash']
        digest=[]
        for k,v in sorted(s['features'].items()):digest.append((k,ah(v) if isinstance(v,np.ndarray) else sorted(v.items()) if isinstance(v,dict) else v))
        assert hashlib.sha256(repr(digest).encode()).hexdigest()==receipt['input_hash']
        geom=audit_relations(folder,patch,geometry,rectangles,cache)
        p=independent_accounted(pid,sid,predict_single,ds,b,s['features'],0,tm);r=rows(folder/'RESPONSES.tsv')[0]
        for field in ['eta','risk730']:
            err=abs(p[field]-r['edited_'+field]);assert err<=1e-10;errors[field]=max(errors[field],err)
            assert abs((p[field]-baseline[field])-r['delta_'+field])<=1e-10
        for ep in PLAN['endpoints']:
            field='risk730' if ep['field']=='delta_risk730' else 'eta'
            assert (abs(p[field]-baseline[field])>=ep['threshold'])==(abs(r[ep['field']])>=ep['threshold']),('threshold boundary classification',sid,ep['id'])
        ledger=frame(folder/'INPUT_LEDGER.parquet');assert not ledger.duplicated(['component','coordinate_index']).any()
        bv=dict(AP_registered_raw=baseline['raw'],**{x['bank']+'_standardized':x['standardized'] for x in baseline['bone_parts']},clinical_standardized=clinical_values(ds,b))
        av=dict(AP_registered_raw=p['raw'],**{x['bank']+'_standardized':x['standardized'] for x in p['bone_parts']},clinical_standardized=clinical_values(ds,b))
        for component,g in ledger.groupby('component'):
            ix=g.coordinate_index.to_numpy(int);assert len(ix)==len(bv[component]) and set(ix)==set(range(len(bv[component])))
            assert np.allclose(g.before,np.asarray(bv[component]).ravel()[ix],rtol=1e-12,atol=1e-10)
            assert np.allclose(g.after,np.asarray(av[component]).ravel()[ix],rtol=1e-12,atol=1e-10)
            assert np.allclose(g.contribution_coefficient,np.asarray(coefficients[component]).ravel()[ix],rtol=1e-12,atol=1e-10)
        err=abs(ledger.delta_eta.sum()-(p['eta']-baseline['eta']));assert err<=1e-10;errors['ledger']=max(errors['ledger'],err)
        assert np.max(abs(ledger.delta_eta-(ledger.after-ledger.before)*ledger.contribution_coefficient))<=1e-10
        assert (ledger[ledger.component.eq('clinical_standardized')].delta_eta==0).all()
        for side in ['before','after']:
            excess=np.maximum(np.maximum(ledger.training_min-ledger[side],ledger[side]-ledger.training_max),0);assert np.array_equal(excess>1e-12,ledger[side+'_outside'])
        restored=s['labels'].copy()
        for i,v in enumerate(source['labels']):
            if restored[i]!=v:restored[i]=v
        lr=read(folder/'LABEL_RESTORE.json');assert np.array_equal(restored,source['labels']) and lr['restored_labels_hash']==ah(restored)
        result=dict(passed=True,at=now(),patient_id=pid,state_id=sid,independent_prediction={k:p[k] for k in ['eta','risk730']},independent_raw_hash=ah(p['raw']),independent_support_rows=s['independent_support_rows'],independent_AP_canonical_keys=s['independent_AP_canonical_keys'],AP_key_scope='first_3_instances_per_order',all_counts_and_opportunities_exact=True,continuous_errors=s['continuous_errors'],independent_induced_observations=s['independent_induced_observations'],independent_locus_components=s['independent_locus_components'],**geom)
        js(folder/'INDEPENDENT_ACCEPTANCE.json',result);records.append(result);say('E5_STATE_PASS',patient_id=pid,state_id=sid,complete=len(records),total=len(masks));del s,p,ledger;gc.collect()
    rest=read(RUN/'datasets/patients'/pid/'E3_RESTORES.json')
    assert len(rest['targets'])==4
    for x in rest['unique_full_restores']:
        assert sha(x['path'])==x['sha256'];r=read(x['path']);assert r['passed'] and r['full_graph_exact'] and r['full_loci_exact'] and r['full_inputs_exact'] and r['actual_full_rebuild'] and r['max_forward_error']<=1e-10
        assert r['graph_hash']==c['original_graph_hash'] and r['input_hash']==c['original_input_hash']
        for a in r['artifacts']:assert a['normalized_payload_exact'] and sha(a['reference_path'])==a['reference_sha256']
    assert {x['state_id'] for x in rest['targets'] if x['applicable']}=={x['state_id'] for x in rest['unique_full_restores']}
    js(target,dict(passed=True,at=now(),patient_id=pid,new_states=len(records),masks=maskaudit,independent_original_inputs=True,independent_original_forward_receipt=str(RUN/'datasets/patients'/pid/'E1_COMPLETE.json'),baseline_geometry=original_geometry,full_restores=len(rest['unique_full_restores']),max_errors=dict(errors),states=[x['state_id'] for x in records],peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024));say('E5_CASE_PASS',patient_id=pid)
if __name__=='__main__':
    lockdir=RUN/'locks/e5_patients';lockdir.mkdir(exist_ok=True)
    with (lockdir/(sys.argv[1]+'.lock')).open('a') as patient_lock:
        fcntl.flock(patient_lock,fcntl.LOCK_EX)
        case(sys.argv[1])
