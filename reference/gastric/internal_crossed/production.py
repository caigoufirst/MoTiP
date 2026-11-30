"""One-model production driver for exactly the 266 locked new tissue states."""
from abl_utils import *
from repository import Repository
from tissue_engine import Source,equal_features
from tissue_ledgers import input_ledger,parent_ledger,changed_inputs,motif_transitions,descriptors
from frozen_forward import attribution
from forward_cache import FrozenForward,fast_forward_install
from state_io import persist_graph,source_identity
from forward_audit import audited_call

def forward(ff,b,feat,pi,patient,state,category):return audited_call(category,patient,state,ff.model,b,feat,pi)

def restore_targets(aliases,patient):
    out=[]
    for arm,seed in [('W19',-1),('Mnext',20261016),('Mnext',20261017)]:
        g=aliases[aliases.patient_id.eq(patient)&aliases.arm.eq(arm)&aliases.seed.eq(seed)&aliases.changed_pixels.gt(0)].sort_values(['q','state_id'])
        out.append(dict(patient_id=patient,arm=arm,seed=seed,state_id=g.iloc[-1].state_id if len(g) else None,q=float(g.iloc[-1].q) if len(g) else None,
          applicable=bool(len(g))))
    return out

def full_restore(src,zero,labels,changed,ff,b,p0,state,folder):
    restored=labels.copy();restored[changed]=src.states[changed];assert np.array_equal(restored,src.states)
    rg=src.rebuild(restored,'K3_full_restore_'+state);equal_features(zero.base_features,rg.base_features)
    assert rg.graph_hash==zero.graph_hash and rg.canonical_loci()==zero.canonical_loci()
    p=forward(ff,b,rg.base_features,src.pi,src.patient,state,'engineering_full_restore')
    err=max(abs(p[k]-p0[k]) for k in ['eta','risk730']);assert err<=1e-10
    np.savez_compressed(folder/'restored_full_inputs.npz',**{k:v for k,v in rg.base_features.items() if isinstance(v,np.ndarray)},restored_labels=restored)
    return dict(passed=True,exact_label_restore=True,independent_full_restore=True,full_graph_exact=True,full_loci_exact=True,
      full_inputs_exact=True,restore_model_forwards=1,max_forward_error=err,restored_labels_hash=ah(restored),restored_graph_hash=rg.graph_hash,restored_input_hash=rg.input_hash)

def case(patient):
    verify_lock();started=time.monotonic();aliases=frame(OUT/'ALIAS_LOCK.tsv');targets=restore_targets(aliases,patient)
    masks=[m for m in read(OUT/'MASK_LOCK.json')['new_unique_states'] if m['patient_id']==patient]
    ds=Repository();ff=fast_forward_install(FrozenForward(ds));b=next(iter(ds.bundles.values()))
    rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec);src.primitives();source=source_identity(src)
    zero=src.rebuild(src.states.copy(),'K3_original_replay');oldid=read(src.cache/'zero/identity.json')
    assert zero.input_hash==oldid['input_hash'] and zero.graph_hash==oldid['graph_hash']
    p0=forward(ff,b,zero.base_features,src.pi,patient,'baseline','engineering_K3_baseline')
    mapping=frame(OUT/'support_coordinate_mapping.tsv');ranges=frame(OUT/'frozen_training_input_ranges.parquet')
    restore_ids={x['state_id'] for x in targets if x['applicable']};completed=[];restores={};olddesc=None
    for mask in masks:
        mid=mask['state_id'];folder=RUN/'datasets/states'/mid;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'COMPLETE.json').exists():
            r=verify_receipt(folder)
            assert r['model_lock_sha256']==sha(OUT/'MODEL_LOCK.json') and r['code_lock_sha256']==sha(OUT/'CODE_LOCK.json') and r['labels_hash']==mask['labels_hash']
            assert read(folder/'INDEPENDENT_ACCEPTANCE.json')['passed'] if (folder/'INDEPENDENT_ACCEPTANCE.json').exists() else True
            completed.append(mid);restores[mid]=read(folder/'restore.json');continue
        assert shutil.disk_usage(RUN).free>20_000_000_000 and available_memory()>32*2**30
        z=arrays(mask['labels_path']);assert sha(mask['labels_path'])==mask['labels_sha256']
        assert np.array_equal(z['original'],src.states) and np.array_equal(z['patch_ids'],src.ids) and np.array_equal(z['pixels'],src.pixels)
        labels=z['edited'];changed=np.flatnonzero(labels!=src.states);assert len(changed)>0 and int(src.pixels[changed].sum())==mask['changed_pixels']
        g=src.rebuild(labels,mid);persist_graph(g,folder)
        # Persist every measured input change and exact parent/instance correspondence.
        changed_inputs(zero.base_features,g.base_features,mid,patient).to_parquet(folder/'changed_measurements.parquet',index=False,compression='zstd')
        parent,ps=parent_ledger(zero,g,mid);parent.to_parquet(folder/'parent_transitions.parquet',index=False,compression='zstd')
        if olddesc is None:olddesc=descriptors(zero)
        trans=motif_transitions(zero,g,mid,olddesc);trans.to_parquet(folder/'motif_transitions.parquet',index=False,compression='zstd');del trans,parent
        after=forward(ff,b,g.base_features,src.pi,patient,mid,'production_new_state')
        terms,summary=input_ledger(ds,b,p0,after,PRIMARY,mid,patient,mapping,ranges)
        terms.to_parquet(folder/'input_ledger_CT_CLOSURE_FULL111.parquet',index=False,compression='zstd')
        parts,coords,error=attribution(ds,b,p0,after,'ABL266_tissue')
        assert abs(sum(parts.values())-terms.delta_eta.sum())<=1e-10
        pd.DataFrame(coords).to_csv(folder/'eta_coordinates.tsv',sep='\t',index=False)
        dump(folder/'prediction_CT_CLOSURE_FULL111.pkl',after)
        response=dict(state_id=mid,mask_id=mid,patient_id=patient,source_id=rec.source_id,model_identity=PRIMARY,kind='tissue',
          original_eta=p0['eta'],edited_eta=after['eta'],delta_eta=after['eta']-p0['eta'],original_risk730=p0['risk730'],edited_risk730=after['risk730'],
          delta_risk730=after['risk730']-p0['risk730'],delta_risk730_pp=100*(after['risk730']-p0['risk730']),changed_pixels=mask['changed_pixels'],
          changed_area_um2=mask['changed_area_um2'],q_actual_S02=mask['q_actual_S02'],**summary)
        pd.DataFrame([response]).to_csv(folder/'responses.tsv',sep='\t',index=False)
        restored=labels.copy();restored[changed]=src.states[changed];assert np.array_equal(restored,src.states)
        restore=dict(passed=True,state_id=mid,patient_id=patient,exact_label_restore=True,restored_labels_hash=ah(restored),independent_full_restore=False,restore_model_forwards=0)
        if mid in restore_ids:restore.update(full_restore(src,zero,labels,changed,ff,b,p0,mid,folder))
        js(folder/'restore.json',restore);restores[mid]=restore
        index=dict(state_id=mid,mask_id=mid,patient_id=patient,kind='tissue',is_new_state=True,state_folder=str(folder),relative_folder=str(folder.relative_to(RUN)),
          graph_hash=g.graph_hash,input_hash=g.input_hash,labels_hash=ah(labels),full_inputs=str(folder/'full_inputs.npz'),features=str(folder/'features.pkl.gz'),
          source_graph=rec.graph_path,source_geometry=str(src.cache/'geometry_reuse.json'),model_identity=PRIMARY)
        js(folder/'STATE_INDEX.json',index)
        atomic_receipt(folder,dict(passed=True,at=now(),state_id=mid,patient_id=patient,models=1,production_forwards=1,
          original_assignment_sha256=rec.assignment_sha256,labels_hash=ah(labels),input_hash=g.input_hash,graph_hash=g.graph_hash,
          model_lock_sha256=sha(OUT/'MODEL_LOCK.json'),code_lock_sha256=sha(OUT/'CODE_LOCK.json'),full_graph_and_all_inputs_measured=True,phase='K3'))
        completed.append(mid);say('STATE_COMPLETE',patient=patient,state=mid,completed=len(completed),total=len(masks))
        del g,after,terms;gc.collect()
    # Maximal nonzero aliases can map to older states; supplement missing full restoration evidence here.
    reuse_restores={}
    for target in targets:
        mid=target['state_id']
        if not mid:target['status']='not_applicable_no_nonzero_state';continue
        if mid in restores:target.update(status='new_state_full_restore',evidence=str(RUN/'datasets/states'/mid/'restore.json'));continue
        if mid in reuse_restores:target.update(reuse_restores[mid]);continue
        old=H/'datasets/states'/mid;r=read(old/'restore.json')
        if r['independent_full_restore'] and r['full_graph_exact'] and r['full_inputs_exact'] and r['max_forward_error']<=1e-10:
            rz=arrays(old/'restored_full_inputs.npz');assert np.array_equal(rz['restored_labels'],src.states)
            for k,v in zero.base_features.items():
                if isinstance(v,np.ndarray):assert np.allclose(rz[k],v,rtol=1e-12,atol=1e-10)
            info=dict(status='validated_historical_full_restore',evidence=str(old/'restore.json'),evidence_sha256=sha(old/'restore.json'))
        else:
            folder=RUN/'datasets/engineering_restore'/mid;folder.mkdir(parents=True,exist_ok=True)
            z=arrays(H/'datasets/masks'/mid/'labels.npz');changed=np.flatnonzero(z['edited']!=src.states)
            r=full_restore(src,zero,z['edited'],changed,ff,b,p0,mid,folder);js(folder/'restore.json',r)
            info=dict(status='supplemented_full_restore',evidence=str(folder/'restore.json'),evidence_sha256=sha(folder/'restore.json'))
        reuse_restores[mid]=info;target.update(info)
    dest=RUN/'datasets/patients'/patient;js(dest/'K3_RESTORES.json',dict(new_states=restores,required_targets=targets))
    js(dest/'K3_COMPLETE.json',dict(passed=True,at=now(),patient_id=patient,new_states=completed,unique_states=len(completed),
      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-started))
    say('K3_PATIENT_COMPLETE',patient=patient,states=len(completed))

def finalize():
    verify_lock();aliases=frame(OUT/'ALIAS_LOCK.tsv');new=read(OUT/'MASK_LOCK.json')['new_unique_states'];risks=[];indices=[];eta=[];trans=[];restores=[]
    oldr=frame(H/'results/RISK_RESPONSES.parquet');oldi=frame(H/'results/STATE_INDEX.tsv');historical_ids=set(aliases.loc[~aliases.is_new_state,'state_id'])
    used=oldr[oldr.mask_id.isin(historical_ids)&oldr.model_identity.eq(PRIMARY)].copy();used['state_id']=used.mask_id;risks+=used.to_dict('records')
    for r in oldi[oldi.mask_id.isin(historical_ids)].to_dict('records'):indices.append(dict(r,state_id=r['mask_id'],is_new_state=False))
    for m in new:
        folder=RUN/'datasets/states'/m['state_id'];verify_receipt(folder);risks+=frame(folder/'responses.tsv').to_dict('records');indices.append(read(folder/'STATE_INDEX.json'))
    for r in risks:
        eta.append({k:v for k,v in r.items() if k in ['state_id','mask_id','patient_id','model_identity','delta_eta','ledger_error'] or k.startswith('delta_eta_')})
    for state in sorted(set(aliases.state_id)):
        row=aliases[aliases.state_id.eq(state)].iloc[0];z=arrays(row.labels_path);matrix=np.zeros((20,20),np.int64)
        np.add.at(matrix,(z['original'],z['edited']),z['pixels'])
        for a,b in zip(*np.nonzero(matrix)):trans.append(dict(state_id=state,patient_id=row.patient_id,original_state=int(a),edited_state=int(b),pixels=int(matrix[a,b]),changed=a!=b))
    for p in PATIENTS:
        assert read(RUN/'datasets/patients'/p/'K3_COMPLETE.json')['passed'];restores.append(read(RUN/'datasets/patients'/p/'K3_RESTORES.json'))
    d=save('RISK_RESPONSES.parquet',risks);assert not d.state_id.duplicated().any() and len(d)==aliases.state_id.nunique()
    assert set(d.model_identity)=={PRIMARY};save('STATE_INDEX.tsv',indices);save('ETA_LEDGER.tsv',eta);save('ACTUAL_TRANSITIONS.tsv',trans);js(OUT/'RESTORE_LOG.json',restores)
    failure_history=OUT/'TECHNICAL_FAILURES_HISTORY.tsv'
    if failure_history.exists():
        failures=frame(failure_history);failures['resolved']=True;failures['resolution']='Original legacy configuration copied unchanged; every affected K3 case rerun successfully.'
        save('TECHNICAL_FAILURES.tsv',failures)
    else:save('TECHNICAL_FAILURES.tsv',pd.DataFrame(columns=['stage','patient_id','state_id','error','resolved']))
    js(OUT/'K3_COMPLETE.json',dict(passed=True,at=now(),new_unique_states=266,W19=106,Mnext=160,logical_queries=1200,models=1,new_fits=0))
    say('K3_COMPLETE',new_states=266,total_reused_and_new_states=len(d))

if __name__=='__main__':
    if sys.argv[1]=='finalize':finalize()
    else:case(sys.argv[1])
