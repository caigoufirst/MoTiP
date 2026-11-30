from tissue_engine import *
from forward_cache import fast_forward_install,FrozenForward
from input_support import create_ranges

def synthetic():
    examples={
        'no_merge':([(0,0),(0,1),(0,2)],[2,2,3]),
        'merge':([(0,0),(0,1),(0,2)],[2,19,3]),
        'split':([(0,0),(0,1),(0,2)],[2,2,2]),
        'split_and_merge':([(0,0),(0,1),(0,2),(1,1)],[2,2,2,19]),
        'partial':([(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)],[2,2,2,19,2,19])}
    rows=[]
    for name,(xy,ss) in examples.items():
        ids=np.array(['p%d'%i for i in range(len(ss))]);ss=np.array(ss,int)
        edges=[(i,j) for i,j in itertools.combinations(range(len(xy)),2) if sum(abs(a-b) for a,b in zip(xy[i],xy[j]))==1]
        sources=np.flatnonzero(ss==2)
        for bits in range(1<<len(sources)):
            chosen=sources[[bool(bits>>i&1) for i in range(len(sources))]]
            labels=ss.copy();labels[chosen]=19;pp=partition(ids,labels,edges)
            remaining=set(range(len(ids)));oracle=[]
            while remaining:
                todo=[min(remaining)];component=set()
                while todo:
                    i=todo.pop()
                    if i in component:continue
                    component.add(i);remaining.discard(i)
                    todo += [b if a==i else a for a,b in edges if i in (a,b) and labels[a]==labels[b] and (b if a==i else a) not in component]
                oracle.append(frozenset(component))
            assert set(oracle)=={frozenset(np.flatnonzero(pp==p)) for p in set(pp)}
            restored=labels.copy();restored[chosen]=ss[chosen]
            assert np.array_equal(restored,ss)
            assert np.array_equal(partition(ids,restored,edges),partition(ids,ss,edges))
            rows.append(dict(layout=name,edit_bits=bits,selected_units=len(chosen),parent_count=len(set(pp)),independent_BFS_exact=True,exact_partial_restore=True,original_S19_preserved=True))
    save('synthetic_rebuild_validation.tsv',rows);js(OUT/'SYNTHETIC_VALIDATION.json',dict(passed=True,exhaustive_states=len(rows),layouts=list(examples),scientific_samples=0))

def catalog(ds):
    targets=[];audit=[];sets=[]
    for key,b in ds.bundles.items():
        identity='%s/%s/slot%d'%(key[1],key[2],key[0])
        for g in b['state'].get('groups',[]):
            for j,k in enumerate(g['keys']):
                train=np.asarray(g['counts'])[b['training_rows'],j]
                r=dict(model_identity=identity,family='registered_triangle',type_key=k,type_numeric=tri_numeric(k),composition=g['composition'],training_supported=bool(np.any(train>0)),representation='exact_registered_composition_amount_and_allocation' if np.any(train>0) else 'fold_no_training_support',independent_type_coefficient=False)
                audit.append(r)
                if g['composition']=='S02_S02_S19':targets.append(r)
                if 'S02' in k:sets.append(dict(model_identity=identity,set_id='all_registered_containing_S02',type_key=k,overlapping_marker_only=True))
        if b['representation']=='OLD9':
            audit.append(dict(model_identity=identity,family='registered_triangle',type_key='S02_S02_S19_independent_triangle_block',representation='not_represented',training_supported=None,independent_type_coefficient=False))
        for i,k in enumerate(ds.keys16[:9]):
            order=int(k>>np.uint64(60));colors=int(k)>> (order*(order-1));ss=[(colors>>(5*j))&31 for j in range(order)]
            if 2 in ss:
                typ=b.get('types',['AP%02d'%j for j in range(9)])[i] if 'types' in b else 'AP%02d'%i
                audit.append(dict(model_identity=identity,family='AP',type_key=str(int(k)),composition='_'.join('S%02d'%s for s in sorted(ss)),representation='exact_AP_window_count',training_supported=bool(ds.m['fixed_instances'][b['training_rows'],i].sum()>0),independent_type_coefficient=True))
                sets.append(dict(model_identity=identity,set_id='all_AP_containing_S02',type_key=str(int(k)),display_name=typ,overlapping_marker_only=True))
        for f in ds.fam.itertuples():
            other=json.loads(f.other_S_json)
            if f.root_S==2 or 2 in other:
                audit.append(dict(model_identity=identity,family='coarse',type_key='family_%d'%f.feature_index,representation='coarse_rooted_family_only',training_supported=bool(ds.origarea[b['training_rows'],f.feature_index].sum()>0),independent_type_coefficient=False))
                sets.append(dict(model_identity=identity,set_id='all_coarse_containing_S02',type_key='family_%d'%f.feature_index,overlapping_marker_only=True))
    save('tissue_target_catalog.tsv',targets);save('representation_audit.tsv',audit);save('tissue_related_motif_sets.tsv',sets)

def prepare():
    assert read(OUT/'I0_COMPLETE.json')['passed']
    ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds));catalog(ds);synthetic()
    allunits=[];roles=[];scope=[]
    for r in ds.training_cases.itertuples():
        src=Source(ds,r)
        units=src.frame[['patient_id','wsi_id','patch_id','global_grid_row','global_grid_column','effective_support_pixels','actual_valid_tissue_area_um2']].copy()
        units['patch_index']=np.arange(len(units));units['original_state']=src.states;units['original_parent']=src.old.region_id.to_numpy()
        units['stable_unit_key']=units.wsi_id+'|'+units.patch_id;units['is_source_S02']=src.states==2
        units['assignment_path']=r.assignment_path;units['source_contact_path']=str(Path(src.task['prepared_dir'])/'actual_patch_contacts.parquet')
        allunits.append(units)
        for key,b in ds.bundles.items():roles.append(dict(patient_id=r.patient_id,model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]),row_index=r.row_index,training=True,heldout=False,model_sha256=sha(next(p.path for p in ds.models.itertuples() if p.background==key[1] and p.representation==key[2]))))
        scope.append(dict(patient_id=r.patient_id,wsi_id=r.wsi_id,originally_included_slides=1,all_included_slides_covered=True,units=len(units),support_pixels=int(src.pixels.sum()),source_S02_pixels=int(src.pixels[src.states==2].sum()),scope_area_equals_original_model_input=True))
    save('original_unit_manifest.tsv',pd.concat(allunits,ignore_index=True));save('patient_model_roles.tsv',roles);save('patient_scope_audit.tsv',scope)
    js(OUT/'DESIGN_LOCK.json',dict(at=now(),S='S02',T='S19',cases=ds.training_cases.patient_id.tolist(),case_order='original_selection_rank',models=ds.models.to_dict('records'),
        dose=read(RUN/'protocol/TISSUE_PILOT_CONFIG.json')['dose'],scope=scope,original_units_sha256=sha(OUT/'original_unit_manifest.tsv'),target_catalog_sha256=sha(OUT/'tissue_target_catalog.tsv'),representation_sha256=sha(OUT/'representation_audit.tsv'),
        original_dictionary_id='v16_2i_full_P356_seed011',prior_relation_response_exposure=True,nonzero_tissue_predictions_started=False,no_risk_selection=True,
        measurement_contract='full parent/C/P/AP/coarse/locus rebuild from patch labels; only label-independent complete-patch support geometry cached; no edited-state locus reuse',
        model_forward='full_outer_frozen_forward',no_new_fits=True,layer3_complete=False))
    say('I1_DESIGN_LOCKED',cases=6,models=4)

def gate(patient=None):
    assert read(OUT/'DESIGN_LOCK.json')['S']=='S02'
    ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds));rows=[]
    records=ds.training_cases
    if patient:records=records[records.patient_id.eq(patient)]
    for r in records.itertuples():
        src=Source(ds,r);src.primitives()
        zero=src.rebuild(src.states.copy(),'zero');validation=validate_original(src,zero)
        zero.persist_state(src.cache/'zero')
        # Same-label sham executes assignments through the actual unit editor.
        shamlabels=src.states.copy();shamlabels[np.flatnonzero(src.states==2)]=2
        sham=src.rebuild(shamlabels,'S02_to_S02_sham')
        equal_features(zero.base_features,sham.base_features)
        assert zero.graph_hash==sham.graph_hash and zero.canonical_loci()==sham.canonical_loci()
        predictions=[]
        for key,b in ds.bundles.items():
            identity='%s/%s/slot%d'%(key[1],key[2],key[0]);p0=ff.model(b,zero.base_features,src.pi);ps=ff.model(b,sham.base_features,src.pi)
            expectedraw=b['original_raw'][src.pi] if 'original_raw' in b else np.r_[np.log1p(ds.m['fixed_instances'][src.pi]/ds.m['areas'][src.pi]),np.sqrt(div(ds.m['fixed_instances'][src.pi],ds.m['opportunities'][src.pi,(ds.keys16[:9]>>np.uint64(60)).astype(int)-4]))]
            assert np.allclose(p0['raw'],expectedraw,rtol=1e-12,atol=1e-10),(src.patient,identity,'original full AP input')
            bf=ff.forward_bone(b['bone_path'],ds.original_features(src.pi),[src.pi]);inc=float(ds.transform(expectedraw,b)@b['beta'])
            expectedrisk=float(1-np.exp(-np.exp(np.asarray(bf['logH']).ravel()[-1]+inc)))
            error=abs(p0['risk730']-expectedrisk);assert error<=1e-10
            assert abs(p0['eta']-ps['eta'])<=1e-10 and abs(p0['risk730']-ps['risk730'])<=1e-10
            rows.append(dict(patient_id=src.patient,model_identity=identity,zero_rebuild_passed=True,sham_rebuild_passed=True,zero_risk_error=error,sham_risk_error=abs(p0['risk730']-ps['risk730']),sham_eta_error=abs(p0['eta']-ps['eta']),all_discrete_identity_exact=True,input_hash=zero.input_hash,graph_hash=zero.graph_hash,geometry_contract_passed=True,full_forward_training_reference=True))
            predictions.append(dict(model_identity=identity,eta=p0['eta'],risk730=p0['risk730']))
        save(src.patient+'_zero_sham.tsv',rows[-4:]);js(src.cache/'zero/validation.json',dict(passed=True,at=now(),patient_id=src.patient,**validation,predictions=predictions,independent_full_sham=True))
    paths=sorted(OUT.glob('TCGA-*_zero_sham.tsv'))
    if len(paths)==6:
        d=pd.concat([frame(p) for p in paths]);assert len(d)==24;save('zero_sham_rebuild_validation.tsv',d)
        ff.replay()
        js(OUT/'I2_COMPLETE.json',dict(passed=True,at=now(),patients=6,models=4,independent_full_zero_rebuilds=6,independent_full_same_label_shams=6,synthetic_passed=read(OUT/'SYNTHETIC_VALIDATION.json')['passed'],max_probability_error=float(d.zero_risk_error.max())))
        create_ranges(ds,ff)
        say('I2_COMPLETE',patients=6)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='gate':gate(sys.argv[2] if len(sys.argv)>2 else None)
    elif sys.argv[1]=='primitives':
        ds=Repository(tissue=True);src=Source(ds,next(ds.training_cases[ds.training_cases.patient_id.eq(sys.argv[2])].itertuples()));src.primitives()
