"""Execute every locked feasible mask, once per physical intervention and own-slot model."""
from incremental import *
from frozen_forward import *
from h2_gate import engine_identity,canon
from execute_masks import feature_changes,transitions
from input_support import create_ranges,audit,vectors,model_id
from parquet_stream import merge_parquet
import concurrent.futures,subprocess,traceback

TABLES=['mask_responses','input_block_ledger','all_changed_features','motif_transition_ledger',
    'locus_reorganization_ledger','window_relation_overrides','training_input_range_audit',
    'input_range_summary','state_validation','independent_count_validation','unrepresented_types']

def locus_ledger(g,mid,removed,added):
    old={tuple(r[:6])+(tuple(r[6]),):r for r in removed};new={tuple(r[:6])+(tuple(r[6]),):r for r in added};rows=[]
    for key in sorted(set(old)^set(new)):
        r=(old if key in old else new)[key]
        rows.append(dict(mask_id=mid,patient_id=g.patient,change='removed_original_locus' if key in old else 'formed_edited_locus',
            a=r[0],b=r[1],c=r[2],view=r[3],relation_code=r[4],type_numeric=r[5],type_identity=numeric_key(r[5]),window_ordinals=list(r[6]),
            footprint_area_px=r[7],x_moment2=r[8],y_moment2=r[9],atom_ids=list(r[10])))
    return rows

def independent_counts(g,feat,tc,lc):
    types=Counter(g.base_features['type_counts']);ap=Counter(g.base_features['AP_all_counts']);opp=g.base_features['opportunities'].copy()
    area=g.base_features['area'].copy();den=g.base_features['den'].copy()
    for row in lc:
        s=1 if row['change']=='formed_edited_locus' else -1;types[int(row['type_numeric'])]+=s
        ns=[row['a'],row['b']]+([row['c']] if row['c']>=0 else []);code=row['relation_code'];ee=[code%3,(code//3)%3,(code//9)%3]
        deg=[int(ee[0]>0)+int(ee[1]>0),int(ee[0]>0)+int(ee[2]>0),int(ee[1]>0)+int(ee[2]>0)]
        block=row['view']*3+(0 if len(ns)==2 else 2 if sum(x>0 for x in ee)==3 else 1)
        for j,p in enumerate(ns):
            if len(ns)==3 and sum(x>0 for x in ee)==2 and deg[j]!=2:continue
            root=int(g.states[p]);others=sorted(int(g.states[q]) for jj,q in enumerate(ns) if j!=jj)
            family=g.ds.lut.get((block,root,*others));group=g.ds.rootmap[(block,root)];delta=s*row['footprint_area_px']*.25
            den[group]+=delta
            if family is not None:area[family]+=delta
    for row in tc:
        if row['unit']!='AP_window_induced_4_6':continue
        for s,k in [(-1,row['before_key']),(1,row['after_key'])]:
            if k is not None:k=int(k);ap[k]+=s;opp[(k>>60)-4]+=s
    assert +types==Counter(feat['type_counts']) and +ap==Counter(feat['AP_all_counts'])
    assert np.array_equal(opp,feat['opportunities']) and np.array_equal(area,feat['area']) and np.array_equal(den,feat['den'])
    return dict(all_type_counts_exact=True,AP_counts_and_opportunities_exact=True,coarse_areas_and_root_denominators_exact=True)

def worker(patient):
    assert read(OUT/'ENGINE_FREEZE.json')['code_hashes']==engine_identity()
    held=read(OUT/'HELDOUT_MASK_LOCK.json');assert held['locked_masks_sha256']==sha(RUN/'inputs/locked_masks.pkl')
    dest=RUN/'cache/patient_results'/patient
    if (dest/'H4_COMPLETE.json').exists():return
    ds=Repository();r=next(r for r in ds.cases.itertuples() if r.patient_id==patient);lock=load(RUN/'inputs/locked_masks.pkl')
    masks=[m for m in lock['masks'] if m['patient_id']==patient];labels=[l for l in lock['labels'] if l['patient_id']==patient and l['status']=='executable']
    assert masks and r.any_target_holder
    ff=fast_forward_install(FrozenForward(ds));ranges=load(RUN/'inputs/frozen_input_ranges.pkl')
    g=load_graph(ds,r);agg=DeltaAggregator(g);base=g.base_features;tables={name:[] for name in TABLES}
    original_identity=(ah(g.states),ah(g.parent_area),ah(g.atom_vals),
        hashlib.sha256(b''.join(g.matrices[w].tobytes() for w in range(g.nw))).hexdigest())
    active=[(key,b) for key,b in ds.bundles.items() if key[0]==r.slot]
    references={key:ff.model(b,base,g.pi) for key,b in active}
    payload={}
    for key,p in references.items():
        for j,v in enumerate(vectors(p)):payload[model_id(key).replace('/','__')+'__component_'+str(j)]=v
    cache_identity=dict(original_graph_identity=g.identity,engine_freeze_sha256=sha(OUT/'ENGINE_FREEZE.json'),
        models={model_id(key):sha(ds.models[(ds.models.slot==key[0])&(ds.models.background==key[1])&(ds.models.representation==key[2])].path.iloc[0]) for key in references},
        frozen_preprocessing_and_backbone_dependencies={path:sha(path) for path in ff.cache},
        frozen_range_cache_sha256=sha(RUN/'inputs/frozen_input_ranges.pkl'))
    cache_identity['cache_identity_sha256']=hashlib.sha256(json.dumps(clean(cache_identity),sort_keys=True).encode()).hexdigest()
    payload['__cache_identity_json']=np.array(json.dumps(clean(cache_identity),sort_keys=True))
    np.savez_compressed(dest/'complete_original_model_inputs.npz',**payload)
    js(dest/'model_input_cache_identity.json',cache_identity)
    known23=set(frame(CFG['sources']['exact_dictionary']).type_numeric)
    for ordinal,mask in enumerate(masks):
        mid=mask['mask_id'];start=time.monotonic();before,after=(1,2) if mask['operator']=='C_to_P' else (2,0)
        try:
            edits,manifest=g.overrides(mask['edges'],before,after);changed=[row for row in manifest if row['applied']]
            assert len(mask['edges'])==mask['unique_edges'] and changed
            for w in sorted({w for w,a,b in edits}):
                rr=g.matrix(w,edits);orig=g.matrices[w]
                for i,j in itertools.combinations(range(len(g.nodes[w])),2):
                    a,b=map(int,(g.nodes[w][i],g.nodes[w][j]));expected=after if (a,b) in mask['edges'] and orig[i,j]==before else orig[i,j]
                    assert rr[i,j]==expected
                restored=rr.copy()
                for row in manifest:
                    if row['window_ordinal']==w:
                        i,j=g.pos[w][row['a']],g.pos[w][row['b']];restored[i,j]=restored[j,i]=row['before']
                assert np.array_equal(restored,orig)
            feat,loci,obs,aps,removed,added=agg.measure(edits)
            tc=transitions(g,mask,edits,obs,aps);lc=locus_ledger(g,mid,removed,added)
            ic=independent_counts(g,feat,tc,lc);tables['independent_count_validation'].append(dict(mask_id=mid,patient_id=patient,**ic,passed=True))
            # Actual restoration measured through the same validated incremental engine.
            restore_edits={(row['window_ordinal'],row['a'],row['b']):row['before'] for row in manifest}
            restored_feat=agg.measure(restore_edits)[0];restore_errors=compare_features(base,restored_feat)
            linked=[l for l in labels if l['mask_id']==mid];ops=sorted({l['operation_id'] for l in linked})
            relevant=[(key,b) for key,b in active if key[2] in (['EXT16','OLD9'] if mask['operator']=='C_to_P' else ['CLOSURE_FULL111','OLD9'])]
            assert len(relevant)==4
            maxrestore=maxledger=0.
            for key,b in relevant:
                identity=model_id(key);p0=references[key];p1=ff.model(b,feat,g.pi);pr=ff.model(b,restored_feat,g.pi)
                re=float(abs(p0['survival']-pr['survival']).max(initial=0));assert re<=1e-10;maxrestore=max(maxrestore,re)
                detail,support=audit(identity,p0,p1,ranges,mid,patient);tables['training_input_range_audit']+=detail;tables['input_range_summary'].append(support)
                for op in ops:
                    parts,rows,err=attribution(ds,b,p0,p1,op);maxledger=max(maxledger,err)
                    targetrisk=float(1-survival_logH(p0['logH']+parts['target_block']).ravel()[-1])
                    delta=p1['eta']-p0['eta'];pattern='target_block_near_zero' if abs(parts['target_block'])<=1e-12 else 'reversed_by_accompanying_inputs' if parts['target_block']*delta<0 else 'partly_cancelled' if abs(delta)<abs(parts['target_block']) else 'same_direction_enhanced_or_retained'
                    tables['mask_responses'].append(dict(mask_id=mid,patient_id=patient,row_index=g.pi,source_id=r.source_id,operation_id=op,slot=r.slot,background=key[1],representation=key[2],model_identity=identity,
                        unique_edges=mask['unique_edges'],relation_observations_changed=len(changed),original_eta=p0['eta'],edited_eta=p1['eta'],delta_eta=delta,
                        original_risk730=p0['risk730'],edited_risk730=p1['risk730'],delta_risk730_pp=100*(p1['risk730']-p0['risk730']),
                        target_only_risk730=targetrisk,target_only_delta_risk730_pp=100*(targetrisk-p0['risk730']),ledger_error=err,
                        restore_survival_error=re,response_pattern=pattern,engineering_sample_only=False,own_test_slot=True,prior_L1_response_exposure=True,
                        **{'delta_eta_'+k:v for k,v in parts.items()},**{k:v for k,v in support.items() if k not in ['mask_id','patient_id','model_identity','blocks']}))
                    tables['input_block_ledger'] += [dict(mask_id=mid,patient_id=patient,operation_id=op,model_identity=identity,slot=r.slot,background=key[1],representation=key[2],**row) for row in rows]
            tables['all_changed_features']+=feature_changes(mid,patient,base,feat);tables['motif_transition_ledger']+=tc;tables['locus_reorganization_ledger']+=lc
            tables['window_relation_overrides'] += [dict(mask_id=mid,**row) for row in manifest]
            for num,count in feat['type_counts'].items():
                if num not in known23:tables['unrepresented_types'].append(dict(mask_id=mid,patient_id=patient,domain='2_3_original_dictionary',identity=numeric_key(num),count=count,denominator_policy='included_original_root_and_local_contract_no_new_coordinate'))
            for key,count in feat['unknown_coarse'].items():tables['unrepresented_types'].append(dict(mask_id=mid,patient_id=patient,domain='coarse',identity=str(key),count=count,denominator_policy='included_original_root_and_local_contract_no_new_coordinate'))
            for key,count in feat['AP_all_counts'].items():
                if key not in set(map(int,ds.keys16)) and count!=base['AP_all_counts'].get(key,0):tables['unrepresented_types'].append(dict(mask_id=mid,patient_id=patient,domain='AP',identity=str(key),count=count,denominator_policy='included_O4_O5_O6_no_new_coordinate'))
            assert original_identity==(ah(g.states),ah(g.parent_area),ah(g.atom_vals),
                hashlib.sha256(b''.join(g.matrices[w].tobytes() for w in range(g.nw))).hexdigest())
            auditrow=dict(mask_id=mid,patient_id=patient,operator=mask['operator'],actual_k=mask['unique_edges'],changed_relation_observations=len(changed),
                edited_windows=len({v['window_ordinal'] for v in changed}),AP_windows_edited=len({v['window_ordinal'] for v in changed}&g.ap_window_set),
                before_loci=base['n_loci'],after_loci=feat['n_loci'],locus_changes=len(lc),window_transitions=len(tc),
                original_identity_retained=True,original_none_unchanged=True,unselected_relations_unchanged=True,
                exact_relation_restore=True,max_restore_raw_error=max(restore_errors.values(),default=0),max_restore_survival_error=maxrestore,ledger_max_error=maxledger,passed=True)
            tables['state_validation'].append(auditrow)
            # Save complete measurements compressed; complete model inputs reconstruct from
            # original vectors plus the exhaustive input-block delta ledger.
            with gzip.open(RUN/'cache/states'/(mid+'.pkl.gz'),'wb',compresslevel=3) as f:pickle.dump(feat,f,protocol=5)
            js(RUN/'cache/states'/(mid+'.identity.json'),dict(mask_id=mid,original_graph_identity=g.identity,
                original_SQLite_sha256=INPUTS[str(Path(r.graph_path).resolve())]['sha256'],
                override_manifest_sha256=hashlib.sha256(json.dumps(clean(manifest),sort_keys=True).encode()).hexdigest(),
                window_grid_sha256=g.identity['window_grid'],AP_window_set_sha256=ah(np.asarray(g.ap_windows,np.int64)),
                measurement_hash=mask['measurement_hash'],engine_freeze_sha256=sha(OUT/'ENGINE_FREEZE.json'),
                features_sha256=sha(RUN/'cache/states'/(mid+'.pkl.gz')),model_independent_measurement=True))
            if ordinal%10==0 or ordinal==len(masks)-1:say('H4_MASK_PROGRESS',patient=patient,done=ordinal+1,total=len(masks),seconds=time.monotonic()-start)
        except BaseException:
            js(dest/'H4_TECHNICAL_FAILURE.json',dict(mask_id=mid,error=traceback.format_exc(),at=now(),counts_as_NA=False,counts_as_zero=False));raise
    for name,rows in tables.items():
        df=pd.DataFrame(rows)
        if not len(df):df=pd.DataFrame(columns=['mask_id','patient_id'])
        df.to_parquet(dest/(name+'.parquet'),index=False,compression='zstd')
    assert len(tables['state_validation'])==len(masks)
    js(dest/'H4_COMPLETE.json',dict(passed=True,completed_at=now(),patient_id=patient,actual_unique_masks=len(masks),actual_unique_graph_model_states=4*len(masks),response_rows=len(tables['mask_responses'])))
    say('H4_PATIENT_ALL_MASKS_COMPLETE',patient=patient,masks=len(masks))

def main():
    assert read(OUT/'H3_COMPLETE.json')['passed']
    if len(sys.argv)>2 and sys.argv[1]=='worker':worker(sys.argv[2]);return
    ds=Repository();ff=fast_forward_install(FrozenForward(ds))
    if not (RUN/'inputs/frozen_input_ranges.pkl').exists():create_ranges(ds,ff)
    lock=load(RUN/'inputs/locked_masks.pkl');patients=list(dict.fromkeys(m['patient_id'] for m in lock['masks']))
    def launch(p):
        if (RUN/'cache/patient_results'/p/'H4_COMPLETE.json').exists():return
        with (RUN/'logs'/('h4_'+p+'.log')).open('w') as f:z=subprocess.run([sys.executable,'-B',str(RUN/'code/h4_execute.py'),'worker',p],stdout=f,stderr=subprocess.STDOUT)
        if z.returncode:raise RuntimeError('H4 worker failed: '+p)
        say('H4_WORKER_FINISHED',patient=p)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(launch,patients))
    for name in TABLES:
        paths=[RUN/'cache/patient_results'/p/(name+'.parquet') for p in patients]
        merge_parquet(paths,OUT/(name+'.parquet'))
        if name in ['state_validation','independent_count_validation']:save(name+'.tsv',frame(OUT/(name+'.parquet')))
        say('H4_ARTIFACT_ASSEMBLED',table=name,rows=pq.ParquetFile(OUT/(name+'.parquet')).metadata.num_rows)
    actual=frame(OUT/'state_validation.parquet');assert set(actual.mask_id)=={m['mask_id'] for m in lock['masks']}
    js(OUT/'H4_EXECUTION_COMPLETE.json',dict(passed=True,completed_at=now(),unique_masks=len(actual),unique_graph_model_states=4*len(actual),all_feasible_locked_masks_executed=True))
    say('H4_ALL_LOCKED_MASKS_EXECUTED',masks=len(actual),graph_model_states=4*len(actual))

if __name__=='__main__':main()
