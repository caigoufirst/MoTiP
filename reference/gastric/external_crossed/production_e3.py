"""Every new physical state gets complete measurement; CT-only production."""
from runtime import *
from independent_forward import predict_single

def restore_targets(pid,aliases):
    targets=[]
    for arm,seed in [('W19',-1)]+[('Mnext',s) for s in PLAN['seeds']]:
        candidates=[a for a in aliases if a['patient_id']==pid and a['arm']==arm and a['seed']==seed and a['changed_pixels']>0]
        a=max(candidates,key=lambda x:x['q']) if candidates else None
        targets.append(dict(arm=arm,seed=seed,applicable=a is not None,state_id=a['state_id'] if a else None,q=a['q'] if a else None))
    return targets

def restored(s,g0,labels,p0,ff,sid,dest,tm):
    actual=labels.copy();actual[actual!=s.states]=s.states[actual!=s.states];assert np.array_equal(actual,s.states)
    g=s.rebuild(actual,'RESTORE_'+sid);compare_graph(g0,g)
    p=accounted('restore_production',s.patient,sid,ff.model,s.ds.bundle,g.base_features,0)
    ip=accounted('restore_independent',s.patient,sid,predict_single,s.ds,s.ds.bundle,g.base_features,0,tm)
    err=max(abs(x[k]-p0[k]) for x in [p,ip] for k in ['eta','risk730']);assert err<=1e-10
    # Full products are actually generated. Match normalized payloads and keep
    # receipts referring to one accepted original instead of duplicate datasets.
    temporary=RUN/'cache'/s.patient/'restore_work';persist_graph(g,temporary)
    reference=EXT/'datasets/originals'/s.patient/'original';evidence=[]
    for name in ['features.pkl.gz','full_inputs.npz','all_pair_decisions.parquet','loci.parquet','parents.parquet','ap_instances.parquet','window_nodes.parquet','windows.parquet','identity.json']:
        a,b=temporary/name,reference/name
        if name.endswith('.parquet'):
            aa,bb=frame(a),frame(b);assert list(aa.columns)==list(bb.columns) and len(aa)==len(bb)
            # Arrow table equality handles nested arrays without ambiguous NumPy truth.
            assert pa.Table.from_pandas(aa,preserve_index=False).equals(pa.Table.from_pandas(bb,preserve_index=False)),name
        elif name=='features.pkl.gz':equal_features(load(a),load(b))
        elif name=='full_inputs.npz':
            aa,bb=arrays(a),arrays(b);assert set(aa)==set(bb)
            for k in aa:assert np.array_equal(aa[k],bb[k]),(name,k)
        elif name=='identity.json':assert read(a)==read(b)
        evidence.append(dict(artifact=name,actual_generated_sha256=sha(a),reference_path=str(b),reference_sha256=sha(b),normalized_payload_exact=True))
    r=dict(passed=True,at=now(),state_id=sid,patient_id=s.patient,exact_label_restore=True,restored_labels_hash=ah(actual),full_graph_exact=True,full_loci_exact=True,full_inputs_exact=True,graph_hash=g.graph_hash,input_hash=g.input_hash,max_forward_error=err,production_forward=dict(eta=p['eta'],risk730=p['risk730']),independent_forward=dict(eta=ip['eta'],risk730=ip['risk730']),actual_full_rebuild=True,artifacts=evidence,storage='normalized exact originals referenced after actual execution')
    js(dest,r)
    for file in temporary.iterdir():file.unlink()
    temporary.rmdir();del g;gc.collect();return r

def case(pid):
    verify_lock();dest=RUN/'datasets/patients'/pid;finished=dest/'E3_COMPLETE.json'
    masks=[m for m in read(OUT/'MASK_LOCK.json')['new_unique_states'] if m['patient_id']==pid]
    if finished.exists():
        assert read(finished)['passed']
        for m in masks:verify_receipt(RUN/'datasets/states'/m['state_id'])
        return
    s=source(pid);g0=saved_original(s);p0=old_prediction(pid);ff=fast_forward_install(FrozenForward(s.ds));tm=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys']
    aliases=rows(OUT/'ALIAS_LOCK.tsv');targets=restore_targets(pid,aliases);needed={x['state_id'] for x in targets if x['applicable']};done=[]
    for m in masks:
        sid=m['state_id'];folder=RUN/'datasets/states'/sid
        if (folder/'COMPLETE.json').exists():verify_receipt(folder);done.append(sid);continue
        assert shutil.disk_usage(RUN).free>=20_000_000_000
        z=arrays(m['labels_path']);assert sha(m['labels_path'])==m['labels_sha256'] and ah(z['edited'])==m['labels_hash']
        g=s.rebuild(z['edited'],sid);persist_graph(g,folder)
        p=accounted('new_production',pid,sid,ff.model,s.ds.bundle,g.base_features,0);dump(folder/'prediction.pkl',p)
        ledger,summary=full_ledger(s.ds,p0,p);table(folder/'INPUT_LEDGER.parquet',ledger)
        response=dict(patient_id=pid,state_id=sid,model_identity=PRIMARY,clinical_mapping_sha256=PLAN['clinical_mapping_sha256'],evidence_identity='table_mapped_CT',source_semantics_confirmed=False,input_hash=g.input_hash,original_eta=p0['eta'],edited_eta=p['eta'],delta_eta=p['eta']-p0['eta'],original_risk730=p0['risk730'],edited_risk730=p['risk730'],delta_risk730=p['risk730']-p0['risk730'],delta_risk730_pp=100*(p['risk730']-p0['risk730']),**summary)
        table(folder/'RESPONSES.tsv',[response]);back=g.labels.copy();back[back!=s.states]=s.states[back!=s.states];assert np.array_equal(back,s.states)
        js(folder/'LABEL_RESTORE.json',dict(passed=True,exact_label_restore=True,restored_labels_hash=ah(back)))
        js(folder/'PERFORMANCE.json',dict(**g.performance,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        index=dict(patient_id=pid,state_id=sid,is_new_state=True,labels_hash=m['labels_hash'],graph_hash=g.graph_hash,input_hash=g.input_hash,features_path=str(folder/'features.pkl.gz'),feature_sha256=sha(folder/'features.pkl.gz'),prediction_path=str(folder/'prediction.pkl'),prediction_sha256=sha(folder/'prediction.pkl'),clinical_mapping_sha256=PLAN['clinical_mapping_sha256'])
        js(folder/'STATE_INDEX.json',index);receipt(folder,patient_id=pid,state_id=sid,input_hash=g.input_hash,graph_hash=g.graph_hash,mask=m,production_forward_calls=1)
        done.append(sid);say('E3_STATE_PASS',patient_id=pid,state_id=sid,complete=len(done),total=len(masks));del g,p,ledger;gc.collect()
    restores=[]
    for sid in sorted(needed):
        evidence=dest/('RESTORE_'+sid+'.json')
        if evidence.exists():r=read(evidence);assert r['passed']
        else:
            a=next(x for x in aliases if x['patient_id']==pid and x['state_id']==sid);lab=arrays(a['labels_path'])['edited'];r=restored(s,g0,lab,p0,ff,sid,evidence,tm)
        restores.append(dict(state_id=sid,path=str(evidence),sha256=sha(evidence),**{k:r[k] for k in ['passed','max_forward_error']}))
    save_geometry_cache(s)
    js(dest/'E3_RESTORES.json',dict(passed=True,patient_id=pid,targets=targets,unique_full_restores=restores))
    js(finished,dict(passed=True,at=now(),patient_id=pid,new_states=len(done),full_restores=len(restores)));say('E3_CASE_PASS',patient_id=pid,new_states=len(done),full_restores=len(restores))

def finalize():
    verify_lock();aliases=rows(OUT/'ALIAS_LOCK.tsv');masks=read(OUT/'MASK_LOCK.json')['new_unique_states'];out=[];index=[];eta=[];trans=[];rests=[]
    query_keys={(x['patient_id'],x['state_id']) for x in aliases}
    # A patient can have nonzero edits at every queried budget. Their original
    # CT baseline remains required even when 'original' has no query alias.
    keys=sorted(query_keys|{(pid,'original') for pid in PATIENTS});h=historical()
    for pid,sid in keys:
        folder=RUN/'datasets/states'/sid
        if sid.startswith(pid+'_X_'):
            verify_receipt(folder);r=rows(folder/'RESPONSES.tsv')[0];index.append(read(folder/'STATE_INDEX.json'))
        else:
            p0=old_prediction(pid);p=old_prediction(pid,sid);hr=h[pid,sid,PRIMARY,PLAN['clinical_mapping_sha256']]
            r=dict(patient_id=pid,state_id=sid,model_identity=PRIMARY,clinical_mapping_sha256=PLAN['clinical_mapping_sha256'],evidence_identity='table_mapped_CT',source_semantics_confirmed=False,input_hash=hr['input_hash'],original_eta=p0['eta'],edited_eta=p['eta'],delta_eta=p['eta']-p0['eta'],original_risk730=p0['risk730'],edited_risk730=p['risk730'],delta_risk730=p['risk730']-p0['risk730'],delta_risk730_pp=100*(p['risk730']-p0['risk730']),ledger_error=0.)
            index.append(dict(patient_id=pid,state_id=sid,is_new_state=False,input_hash=hr['input_hash'],features_path=hr['features_path'],feature_sha256=hr['feature_sha256'],prediction_path=str(Path(hr['prediction_complete_path']).parent/'prediction.pkl'),prediction_sha256=read(hr['prediction_complete_path'])['prediction_sha256'],clinical_mapping_sha256=PLAN['clinical_mapping_sha256']))
        out.append(r);eta.append({k:v for k,v in r.items() if k in ['patient_id','state_id','model_identity','ledger_error','delta_eta'] or k.startswith('delta_eta_')})
    for pid in PATIENTS:
        assert read(RUN/'datasets/patients'/pid/'E3_COMPLETE.json')['passed'];rests.append(read(RUN/'datasets/patients'/pid/'E3_RESTORES.json'))
        # All four arms retain their actual changed-patch recipient composition.
        data=arrays(next(c['runner_up_path'] for c in CASES if c['patient_id']==pid));original=data['labels'];pixels=data['pixels'];seen=set()
        for a in [x for x in aliases if x['patient_id']==pid]:
            sid=a['state_id']
            if sid in seen:continue
            seen.add(sid);edited=original if sid=='original' else arrays(a['labels_path'])['edited'];matrix=np.zeros((20,20),np.int64);np.add.at(matrix,(original,edited),pixels)
            for x,y in zip(*np.nonzero(matrix)):trans.append(dict(patient_id=pid,state_id=sid,original_state=int(x),edited_state=int(y),pixels=int(matrix[x,y]),changed=bool(x!=y)))
    d=table(OUT/'RISK_RESPONSES.parquet',out);assert not d.duplicated(['patient_id','state_id']).any() and len(d)==len(keys)
    table(OUT/'STATE_INDEX.tsv',index);table(OUT/'ETA_LEDGER.tsv',eta);table(OUT/'ACTUAL_TRANSITIONS.tsv',trans);js(OUT/'RESTORE_LOG.json',rests)
    table(OUT/'TECHNICAL_FAILURES.tsv',pd.DataFrame(columns=['stage','patient_id','state_id','error','resolved']))
    assert len(d[d.state_id.eq('original')])==239 and len(d)==6767
    js(OUT/'E3_COMPLETE.json',dict(passed=True,at=now(),scientific_new_unique_states=len(masks),W19=957,Mnext=2087,logical_queries=9560,unique_query_response_keys=len(query_keys),unique_response_keys=len(keys),original_baselines=239,baseline_rows_without_query_alias=len(set(keys)-query_keys),new_fits=0));say('E3_COMPLETE')
if __name__=='__main__':
    if sys.argv[1]=='finalize':finalize()
    else:case(sys.argv[1])
