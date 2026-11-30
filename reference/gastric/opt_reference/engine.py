"""Complete V1.21 state measurement, frozen forwards, contribution and restore ledgers."""
from tissue_ledgers import *
from forward_cache import FrozenForward,fast_forward_install
from input_support import model_id,create_ranges
from support_audit import coordinate_map
from measurement import compare_features,APKernal
from design import V113,hash_order
import copy,resource,gc,shutil

def initialize_frozen_audit():
    ds=Repository();ff=fast_forward_install(FrozenForward(ds))
    if not (OUT/'support_coordinate_mapping.tsv').exists():coordinate_map(ds,ff)
    if not (OUT/'frozen_training_input_ranges.parquet').exists():create_ranges(ds,ff)
    if not (OUT/'RAW_TRIANGLE_KEY_MAP.json').exists():
        keys={k:tri_numeric(k) for b in ds.bundles.values() for g in b['state'].get('groups',[]) for k in g['keys']}
        js(OUT/'RAW_TRIANGLE_KEY_MAP.json',dict(keys=keys,source='frozen_registered_triangle_coordinate_keys',new_coordinates=0))
    if not (OUT/'CLINICAL_INPUT_LOCK.tsv').exists():
        selected=ds.co[ds.co.patient_id.isin(ds.cases.patient_id)]
        save('CLINICAL_INPUT_LOCK.tsv',selected[[c for c in ['patient_id','source_id','row_index','age','male','stage'] if c in selected]])
    return ds,ff

def persist_ap(g,folder):
    rows=[(w,int(k),int(m)) for w,(kk,mm) in g.base_ap.items() for k,m in zip(kk,mm)]
    pd.DataFrame(rows,columns=['window_ordinal','canonical_key','node_mask']).astype({'canonical_key':'uint64'}).to_parquet(folder/'ap_instances.parquet',index=False,compression='zstd')

def factor_record(g):
    pixels=g.src.pixels;labels=g.labels
    density=set()
    for w,ps in g.nodes.items():
        matrix=g.matrices[w]
        for i,j in zip(*np.nonzero(np.triu(matrix==2,1))):
            a,b=int(ps[i]),int(ps[j])
            if g.states[a]==g.states[b]==2:density.add(tuple(sorted((a,b))))
    from repository import tri_numeric
    counts={k:int(g.base_features['type_counts'].get(tri_numeric('S02.S02.S19|'+k),0)) for k in ['PCP','PCC','PPP','0CP','0CC','0PP']}
    return dict(A=float(pixels[labels==2].sum()/pixels.sum()),L=len(density)/(pixels.sum()*.25/1e6),
        T=(counts['PCP']-counts['PCC'])/(1+sum(counts.values())),physical_S02_S02_P_pairs=len(density),
        total_area_mm2=float(pixels.sum()*.25/1e6),**{'N_'+k:v for k,v in counts.items()})

def bind_graph_to_patches(g,src):
    g.src=src;g.labels=src.states.copy();g.patch_parent=src.old.region_id.to_numpy(np.int32)
    g.parent_members=[tuple(np.flatnonzero(g.patch_parent==p)) for p in range(g.np)]
    g.parent_identity=[hashlib.sha256('\n'.join(sorted(src.ids[list(x)])).encode()).hexdigest() for x in g.parent_members]
    atompatch=defaultdict(list)
    for i,(row,col) in enumerate(src.xy):atompatch[g.atom_lookup[(int(g.patch_parent[i]),int((col+1)//2),int((row+1)//2))]].append(i)
    g.unit_support=lambda r:tuple(sorted(i for a in r[10] for i in atompatch[a]))
    return g

def relation_reference(src,zero):
    cached=V113/'cache'/src.patient/'graph.pkl.gz'
    if cached.exists():
        g=load(cached);assert g.identity==src.ref.identity
        g.ds=src.ds;g.kernel=APKernal();compare_features(zero.base_features,g.base_features)
        js(src.cache/'RELATION_BASELINE_IDENTITY.json',dict(passed=True,source=str(cached),sha256=sha(cached),original_identity=g.identity,all_original_inputs_verified=True,read_only=True))
    else:
        g=src.ref;g.base_obs={};g.base_ap={}
        for w in range(g.nw):g.base_obs[w]=g.enumerate23(w,g.matrices[w]);g.base_ap[w]=g.ap(w,g.matrices[w])
        g.base_groups=g.groups(g.base_obs.values());g.base_loci=g.reference_loci(g.base_obs.values());g.base_features=g.summarize(g.base_loci,g.base_ap)
        compare_features(zero.base_features,g.base_features)
        js(src.cache/'RELATION_BASELINE_IDENTITY.json',dict(passed=True,source='new_full_original_enumeration',original_identity=g.identity,all_original_inputs_verified=True))
    bind_graph_to_patches(g,src)
    assert RebuiltGraph.canonical_graph_hash(g)==zero.graph_hash
    return g

def relation_state(g,edges,tag,full=False,restore=False):
    over,manifest=g.overrides(edges,2,0,restore=restore)
    if full:
        obs={};aps={}
        for w in range(g.nw):
            rr=g.matrix(w,over);obs[w]=g.enumerate23(w,rr);aps[w]=g.ap(w,rr)
        loci=g.reference_loci(obs.values());features=g.summarize(loci,aps)
    else:features,loci,obs,aps=g.measure(over,mode='reference')
    out=copy.copy(g);out.base_features=features;out.base_loci=loci;out.base_obs=obs;out.base_ap=aps
    out.matrices={w:g.matrix(w,over) for w in range(g.nw)}
    out.geometry_rows=[]
    for w,ps in out.nodes.items():
        for i,j in itertools.combinations(range(len(ps)),2):
            a,b=int(ps[i]),int(ps[j]);code=int(out.matrices[w][i,j]);orig=g.edge_witness.get((w,a,b),{})
            out.geometry_rows.append((w,a,b,code,int(orig.get('length_px',0) or 0),int(orig.get('distance_sq',-1) if orig.get('distance_sq') is not None else -1)))
    out.tag=tag;out.input_hash=feature_hash(features);out.graph_hash=RebuiltGraph.canonical_graph_hash(out)
    return out,over,manifest

def graph_state_persist(g,folder):
    RebuiltGraph.persist_state(g,folder);persist_ap(g,folder)
    pd.DataFrame([dict(window_ordinal=w,position=j,parent_id=int(p)) for w,ps in g.nodes.items() for j,p in enumerate(ps)]).to_parquet(folder/'window_nodes.parquet',index=False,compression='zstd')
    pd.DataFrame([dict(window_ordinal=w,**{k:int(row[k]) for k in ['i','j','x0','y0','x1','y1']},is_AP=w in g.ap_window_set,is_coarse=w<g.coarse_nw) for w,row in enumerate(g.windows)]).to_parquet(folder/'windows.parquet',index=False,compression='zstd')

def selected_masks(plan,phase):
    if phase=='P3':return plan['masks']
    ids=set()
    for arm in ['M19','Mnext','W']:
        a=[r for r in plan['aliases'] if r['arm']==arm and (arm=='W' or r['seed']==20261015) and r['status']=='legal_nonzero']
        if a:ids.add(max(a,key=lambda r:r['q'])['mask_id'])
    ids.update(e['mask_id'] for e in plan['edge_queries'] if e['mask_id'])
    return [m for m in plan['masks'] if m['mask_id'] in ids]

def verify_code_lock():
    lock=read(OUT/'CODE_LOCK.json')
    for n,h in lock['scientific_files'].items():assert sha(RUN/'code'/n)==h,('locked scientific code changed',n)
    if (OUT/'P2_COMPLETE.json').exists():
        q=read(OUT/'P2_COMPLETE.json')
        for n,h in q['locks'].items():assert sha(OUT/n)==h

def execute_patient(patient,phase):
    assert phase in ['P1','P3'];assert read(OUT/'P0_COMPLETE.json')['passed']
    if phase=='P3':
        assert read(OUT/'P2_COMPLETE.json')['passed'];assert read(OUT/'RESOURCE_GATE_P2.json')['passed'];verify_code_lock()
    started=time.monotonic();ds=Repository();ff=fast_forward_install(FrozenForward(ds))
    rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec);src.primitives()
    plan=read(RUN/'datasets/design'/(patient+'.json'));assert phase=='P1' or plan['cohort']=='evaluation59'
    original_id=read(src.cache/'zero/identity.json')
    zero=src.rebuild(src.states.copy(),phase+'_baseline_replay')
    assert zero.graph_hash==original_id['graph_hash'] and zero.input_hash==original_id['input_hash']
    p0={key:ff.model(b,zero.base_features,src.pi) for key,b in ds.bundles.items()}
    baseline=factor_record(zero);js(src.cache/'BASELINE_FACTORS.json',baseline)
    mapping=frame(OUT/'support_coordinate_mapping.tsv');ranges=frame(OUT/'frozen_training_input_ranges.parquet')
    masks=selected_masks(plan,phase);fullrestore=set()
    for arm in ['M19','Mnext','W']:
        a=[r for r in plan['aliases'] if r['arm']==arm and (arm=='W' or r['seed']==20261015) and r['status']=='legal_nonzero']
        if a:fullrestore.add(max(a,key=lambda r:r['q'])['mask_id'])
    olddesc=None;reference=None;refdesc=None;completed=[];responses=[];restores=[];indices=[]
    for mask in masks:
        mid=mask['mask_id'];folder=RUN/'datasets/states'/mid;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'COMPLETE.json').exists():
            assert read(folder/'COMPLETE.json')['passed'];responses+=frame(folder/'responses.tsv').to_dict('records')
            restores.append(read(folder/'restore.json'));indices.append(read(folder/'STATE_INDEX.json'));completed.append(mid);continue
        assert shutil.disk_usage(RUN).free>=20*10**9,('minimum free reserve',patient,mid)
        labels=src.states.copy();manifest=None;over=None
        if mask['kind']=='tissue':
            with np.load(mask['labels_path']) as z:
                assert np.array_equal(z['original'],src.states) and np.array_equal(z['patch_ids'],src.ids)
                labels=z['edited'].copy()
            assert sha(mask['labels_path'])==mask['labels_sha256']
            changed=np.flatnonzero(labels!=src.states);assert int(src.pixels[changed].sum())==mask['changed_pixels']
            if len(changed):
                g=src.rebuild(labels,mid);graph_state_persist(g,folder)
                if olddesc is None:olddesc=descriptors(zero)
                trans=motif_transitions(zero,g,mid,olddesc)
                parent,ps=parent_ledger(zero,g,mid);parent.to_parquet(folder/'parent_transitions.parquet',index=False,compression='zstd')
            else:
                g=zero;graph_state_persist(g,folder)
                trans=pd.DataFrame(columns=['kind','view','type_numeric','type_key','side','transition'])
                parent,ps=parent_ledger(zero,zero,mid);parent.to_parquet(folder/'parent_transitions.parquet',index=False,compression='zstd')
            before=zero
        else:
            if reference is None:reference=relation_reference(src,zero)
            if mask['original_identity'] is not None:assert mask['original_identity']==reference.identity
            g,over,manifest=relation_state(reference,mask['edges'],mid,full=(phase=='P1'))
            # Independent changed-window and complete enumeration equivalence on sentinels.
            if phase=='P1':
                other,_,_=relation_state(reference,mask['edges'],mid+'_changed_window_reference',full=False)
                compare_features(g.base_features,other.base_features)
                assert sorted(g.base_loci)==sorted(other.base_loci);del other
            graph_state_persist(g,folder);pd.DataFrame(manifest).to_parquet(folder/'window_relation_overrides.parquet',index=False,compression='zstd')
            if refdesc is None:refdesc=descriptors(reference)
            trans=motif_transitions(reference,g,mid,refdesc)
            parent,ps=parent_ledger(reference,g,mid);parent.to_parquet(folder/'parent_transitions.parquet',index=False,compression='zstd')
            changed=np.empty(0,int);before=reference
        trans.to_parquet(folder/'motif_transitions.parquet',index=False,compression='zstd')
        if len(trans):
            trans.groupby(['kind','view','type_numeric','type_key','side','transition'],dropna=False).size().reset_index(name='instances').to_parquet(folder/'transition_summary.parquet',index=False,compression='zstd')
        del trans,parent
        changed_inputs(before.base_features,g.base_features,mid,patient).to_parquet(folder/'changed_measurements.parquet',index=False,compression='zstd')
        factors=factor_record(g);js(folder/'FACTORS.json',factors)
        six=pd.DataFrame([dict(mask_id=mid,patient_id=patient,type=k,before=baseline['N_'+k],after=factors['N_'+k],delta=factors['N_'+k]-baseline['N_'+k]) for k in ['PCP','PCC','PPP','0CP','0CC','0PP']])
        six.to_csv(folder/'six_type_counts.tsv',sep='\t',index=False)
        rr=[]
        for key,b in ds.bundles.items():
            identity=model_id(key);after=ff.model(b,g.base_features,src.pi)
            terms,summary=input_ledger(ds,b,p0[key],after,identity,mid,patient,mapping,ranges)
            terms.to_parquet(folder/('input_ledger_'+key[1]+'_'+key[2]+'.parquet'),index=False,compression='zstd')
            # Independently mapped four-block ledger from raw frozen coefficients.
            parts,coords,error=__import__('frozen_forward').attribution(ds,b,p0[key],after,'V121_registered_task')
            assert abs(sum(parts.values())-terms.delta_eta.sum())<=1e-10
            dump(folder/('prediction_'+key[1]+'_'+key[2]+'.pkl'),after)
            row=dict(mask_id=mid,patient_id=patient,source_id=rec.source_id,cohort=rec.cohort,kind=mask['kind'],
                model_identity=identity,original_eta=p0[key]['eta'],edited_eta=after['eta'],delta_eta=after['eta']-p0[key]['eta'],
                original_risk730=p0[key]['risk730'],edited_risk730=after['risk730'],delta_risk730=after['risk730']-p0[key]['risk730'],
                delta_risk730_pp=100*(after['risk730']-p0[key]['risk730']),changed_pixels=mask['changed_pixels'],
                changed_area_um2=mask['changed_area_um2'],q_actual_S02=mask['q_actual_S02'],**summary)
            rr.append(row);responses.append(row)
        pd.DataFrame(rr).to_csv(folder/'responses.tsv',sep='\t',index=False)
        if mask['kind']=='tissue':
            restored=labels.copy();restored[changed]=src.states[changed];assert np.array_equal(restored,src.states)
            restore=dict(mask_id=mid,patient_id=patient,kind='tissue',exact_label_restore=True,
                independent_full_restore=mid in fullrestore,restore_model_forwards=0)
            if mid in fullrestore:
                rg=src.rebuild(restored,'independent_full_restore_'+mid)
                equal_features(zero.base_features,rg.base_features)
                assert rg.graph_hash==zero.graph_hash and rg.canonical_loci()==zero.canonical_loci()
                errs=[]
                for key,b in ds.bundles.items():
                    rp=ff.model(b,rg.base_features,src.pi);err=max(abs(rp['eta']-p0[key]['eta']),abs(rp['risk730']-p0[key]['risk730']))
                    assert err<=1e-10;errs.append(err)
                np.savez_compressed(folder/'restored_full_inputs.npz',**{k:v for k,v in rg.base_features.items() if isinstance(v,np.ndarray)},restored_labels=restored)
                restore.update(full_graph_exact=True,full_loci_exact=True,full_inputs_exact=True,max_forward_error=max(errs),restore_model_forwards=4)
                del rg
        else:
            original_over=dict(over)
            for r in manifest:original_over[(r['window_ordinal'],r['a'],r['b'])]=r['before']
            assert all(value==reference.profiles[(a,b)][w] for (w,a,b),value in original_over.items())
            rf,rl,ro,ra=reference.restore(over,manifest);compare_features(reference.base_features,rf)
            restore=dict(mask_id=mid,patient_id=patient,kind='relation',exact_window_relation_restore=True,
                exact_labels_preserved=True,independent_full_restore=phase=='P1',restore_model_forwards=0)
            if phase=='P1':
                rg,_,_=relation_state(reference,mask['edges'],'independent_full_relation_restore_'+mid,full=True,restore=True)
                compare_features(zero.base_features,rg.base_features)
                assert rg.graph_hash==zero.graph_hash
                errs=[]
                for key,b in ds.bundles.items():
                    rp=ff.model(b,rg.base_features,src.pi);err=max(abs(rp['eta']-p0[key]['eta']),abs(rp['risk730']-p0[key]['risk730']))
                    assert err<=1e-10;errs.append(err)
                restore.update(full_graph_exact=True,full_inputs_exact=True,max_forward_error=max(errs),restore_model_forwards=4)
                del rg
        js(folder/'restore.json',restore);restores.append(restore)
        index=dict(mask_id=mid,patient_id=patient,kind=mask['kind'],state_folder=str(folder),graph_hash=g.graph_hash,input_hash=g.input_hash,
            full_inputs=str(folder/'full_inputs.npz'),features=str(folder/'features.pkl.gz'),loci=str(folder/'loci.parquet'),
            all_pair_decisions=str(folder/'all_pair_decisions.parquet'),parents=str(folder/'parents.parquet'),ap_instances=str(folder/'ap_instances.parquet'),
            structural_transitions=str(folder/'motif_transitions.parquet'),parent_transitions=str(folder/'parent_transitions.parquet'),
            original_features=str(src.cache/'zero/features.pkl.gz'),original_full_inputs=str(src.cache/'zero/full_inputs.npz'),
            source_graph=str(rec.graph_path),source_geometry=str(src.cache/'geometry_reuse.json'),relative_folder=str(folder.relative_to(RUN)))
        js(folder/'STATE_INDEX.json',index);indices.append(index)
        js(folder/'COMPLETE.json',dict(passed=True,at=now(),mask_id=mid,kind=mask['kind'],models=4,
            original_assignment_sha256=rec.assignment_sha256,labels_hash=ah(labels),input_hash=g.input_hash,graph_hash=g.graph_hash,
            full_graph_and_all_inputs_measured=True,full_scope_regrouping=True,phase=phase))
        completed.append(mid);say('STATE_COMPLETE',patient=patient,mask_id=mid,kind=mask['kind'],completed=len(completed),total=len(masks),phase=phase)
        if g is not zero:del g
        gc.collect()
    dest=RUN/'datasets/patients'/patient;dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(responses).to_csv(dest/(phase+'_responses.tsv'),sep='\t',index=False)
    pd.DataFrame(indices).to_csv(dest/(phase+'_state_index.tsv'),sep='\t',index=False)
    js(dest/(phase+'_RESTORES.json'),restores)
    receipt=dict(passed=True,at=now(),patient_id=patient,phase=phase,unique_states=len(completed),
        masks=completed,model_forwards=4*len(completed),baseline_model_forwards=4,
        restore_model_forwards=sum(r['restore_model_forwards'] for r in restores),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-started)
    js(dest/(phase+'_COMPLETE.json'),receipt);say('PATIENT_COMPLETE',**receipt)

if __name__=='__main__':execute_patient(sys.argv[1],sys.argv[2])
