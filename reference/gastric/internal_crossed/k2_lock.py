from abl_utils import *
from tissue_engine import feature_hash

def main():
    assert read(OUT/'K1_COMPLETE.json')['passed']
    engineering=read(OUT/'ENGINE_GEOMETRY_CALIBRATION.json');assert engineering['passed'] and len(engineering['checks'])==9 and engineering['validator_sha256']==sha(RUN/'code/independent_geometry.py')
    old=frame(RUN/'plan/EXISTING_750_ALIASES.tsv',keep_default_na=False)
    pending=frame(RUN/'plan/PLANNED_ALIASES.tsv',keep_default_na=False)
    old_masks=frame(H/'results/LOCKED_MASKS.tsv',keep_default_na=False).set_index('mask_id')
    cases=frame(OUT/'actual_cases.tsv').set_index('patient_id')
    rows=[];new={};hist={};maskrows=[];area_checks=[]
    for patient in PATIENTS:
        rec=cases.loc[patient];source=arrays(H/'cache'/patient/'source_array_identity.npz')
        total=int(source['pixels'][source['labels']==2].sum());geom=read(H/'cache'/patient/'geometry_reuse.json')
        gp=H/'cache'/patient/'patch_primitives.pkl.gz'
        if not gp.exists():gp=Path(geom['source'])
        graphsha=sha(rec.graph_path);geomsha=sha(gp)
        distancepath=next(x for x in pending[pending.patient_id.eq(patient)].frozen_distance_path if x)
        distances=arrays(distancepath)
        assert np.array_equal(distances['patch_ids'],source['patch_ids']) and np.array_equal(distances['pixels'],source['pixels'])
        assert np.array_equal(distances['labels'],source['labels'])
        ranks=np.argsort(distances['squared_distances'],axis=1,kind='stable')
        assert np.array_equal(ranks[:,0],source['labels']) and np.array_equal(ranks[:,1],distances['runner_up'])
        for x in old[old.patient_id.eq(patient)].to_dict('records'):
            seed=-1 if x['seed']=='' else int(float(x['seed']));q=float(x['q']);mid=x['mask_id']
            z=arrays(old_masks.loc[mid,'labels_path']);changed=z['edited']!=source['labels']
            rows.append(dict(alias_id=f'{patient}__{x["arm"]}__s{seed if seed!=-1 else "none"}__q{q}',patient_id=patient,source_id=x['source_id'],
              arm=x['arm'],seed=seed,q=q,state_id=mid,mask_id=mid,changed_pixels=int(source['pixels'][changed].sum()),original_S02_pixels=total,
              actual_area_fraction_S02=int(source['pixels'][changed].sum())/total,status=x['status'],is_new_state=False,is_existing_alias=True,
              labels_path=old_masks.loc[mid,'labels_path'],expected_edited_labels_hash=ah(z['edited']),source_mask_id=mid,
              original_labels_hash=ah(source['labels']),patch_ids_hash=ah(source['patch_ids']),pixels_hash=ah(source['pixels'])))
        for x in pending[pending.patient_id.eq(patient)].to_dict('records'):
            z=arrays(x['source_labels_path']);assert np.array_equal(z['original'],source['labels'])
            assert np.array_equal(z['patch_ids'],source['patch_ids']) and np.array_equal(z['pixels'],source['pixels'])
            select=z['edited']!=z['original'];assert np.all(source['labels'][select]==2)
            candidate=source['labels'].copy();candidate[select]=19 if x['arm']=='W19' else ranks[select,1]
            assert np.array_equal(select,candidate!=source['labels'])
            cp=int(source['pixels'][select].sum());digest=ah(candidate)
            assert cp==int(x['changed_pixels']) and digest==x['expected_edited_labels_hash']
            assert cp/total==float(x['actual_area_fraction_S02'])
            reused=bool(x['reuse_mask_id']);mid=x['reuse_mask_id'] if reused else x['proposed_state_id']
            if reused:
                zz=arrays(old_masks.loc[mid,'labels_path']);assert np.array_equal(candidate,zz['edited'])
                labelspath=old_masks.loc[mid,'labels_path']
            else:
                labelspath=str(RUN/'datasets/masks'/mid/'labels.npz')
                if mid not in new:
                    folder=Path(labelspath).parent;folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(labelspath,original=source['labels'],edited=candidate,patch_ids=source['patch_ids'],pixels=source['pixels'])
                    transition=np.zeros((20,20),np.int64);np.add.at(transition,(source['labels'],candidate),source['pixels']);np.save(folder/'transition_pixels.npy',transition)
                    new[mid]=dict(state_id=mid,mask_id=mid,patient_id=patient,source_id=x['source_id'],arm=x['arm'],kind='tissue',
                       changed_pixels=cp,changed_area_um2=cp*.25,q_actual_S02=cp/total,labels_hash=digest,labels_path=labelspath,
                       labels_sha256=sha(labelspath),transition_sha256=sha(folder/'transition_pixels.npy'),
                       original_assignment_sha256=rec.assignment_sha256,source_graph_sha256=graphsha,geometry_sha256=geomsha,
                       source_array_sha256=sha(H/'cache'/patient/'source_array_identity.npz'),original_labels_hash=ah(source['labels']),
                       patch_ids_hash=ah(source['patch_ids']),pixels_hash=ah(source['pixels']),logical_aliases=[])
                new[mid]['logical_aliases'].append(x['alias_id'])
            rows.append(dict(alias_id=x['alias_id'],patient_id=patient,source_id=x['source_id'],arm=x['arm'],seed=-1 if x['seed']=='' else int(float(x['seed'])),
              q=float(x['q']),state_id=mid,mask_id=mid,changed_pixels=cp,original_S02_pixels=total,actual_area_fraction_S02=cp/total,
              status='legal_nonzero' if cp else 'no_action_within_budget',is_new_state=not reused,is_existing_alias=False,labels_path=labelspath,
              expected_edited_labels_hash=digest,source_mask_id=x['source_mask_id'],original_labels_hash=ah(source['labels']),patch_ids_hash=ah(source['patch_ids']),pixels_hash=ah(source['pixels'])))
        for mid in sorted({x['state_id'] for x in rows if x['patient_id']==patient and not x['is_new_state']}):
            mask=old_masks.loc[mid].to_dict();mask.update(assignment_sha256=rec.assignment_sha256,source_graph_sha256=graphsha,geometry_sha256=geomsha)
            audit=immutable_history_state(mid,patient,source,mask)
            assert feature_hash(load(H/'datasets/states'/mid/'features.pkl.gz'))==audit['input_hash']
            hist[mid]=audit
        say('K2_MASKS_CHECKED',patient=patient,new_so_far=len(new),reused_states_so_far=len(hist))
    aliases=save('ALIAS_LOCK.tsv',rows);assert len(aliases)==1200 and not aliases.alias_id.duplicated().any()
    assert aliases.is_existing_alias.sum()==750 and (~aliases.is_existing_alias).sum()==450
    assert len(new)==266 and Counter(x['arm'] for x in new.values())=={'W19':106,'Mnext':160}
    assert aliases[(~aliases.is_existing_alias)&(~aliases.is_new_state)].shape[0]==164
    for key,g in aliases.groupby(['patient_id','arm','seed']):assert len(g)==5
    for patient in PATIENTS:
        for q in PLAN['q_budgets']:
            g=aliases[aliases.patient_id.eq(patient)&aliases.q.eq(q)]
            for seed in PLAN['seeds']:
                a=g[g.seed.eq(seed)&g.arm.eq('M19')].iloc[0];b=g[g.seed.eq(seed)&g.arm.eq('Mnext')].iloc[0]
                az=arrays(a.labels_path);bz=arrays(b.labels_path)
                assert a.changed_pixels==b.changed_pixels and np.array_equal(az['edited']!=az['original'],bz['edited']!=bz['original'])
            a=g[g.arm.eq('W')].iloc[0];b=g[g.arm.eq('W19')].iloc[0]
            az=arrays(a.labels_path);bz=arrays(b.labels_path)
            assert a.changed_pixels==b.changed_pixels and np.array_equal(az['edited']!=az['original'],bz['edited']!=bz['original'])
    save('NEW_STATES.tsv',[{k:v for k,v in x.items() if k!='logical_aliases'} for x in new.values()])
    js(OUT/'MASK_LOCK.json',dict(at=now(),new_unique_states=list(new.values()),historical_unique_states=list(hist),
       counts=dict(W19=106,Mnext=160,total=266,aliases=1200,new_aliases=450,reused_new_aliases=164),
       within_location_masks_and_areas_exact=True,all20_original_runner_up_exact=True))
    save('REUSE_LEDGER.tsv',[dict(alias_id=x['alias_id'],arm=x['arm'],seed=x['seed'],q=x['q'],**hist[x['state_id']]) for x in rows if not x['is_new_state']])
    # The source bootstrap matrices are reused only after regenerating the exact original RNG stream.
    z=arrays(RUN/'inputs/bootstrap_draws.npz');rng=np.random.default_rng(2026101921)
    ix=rng.integers(0,30,size=(10000,30));sx=rng.integers(0,4,size=(10000,4))
    assert z['patient_ids'].tolist()==PATIENTS and np.array_equal(ix,z['patient_indices']) and np.array_equal(sx,z['source_indices'])
    assert z['sources'].tolist()==sorted(PLAN['source_counts'])
    assert np.array_equal(z['patient_weights'],np.array([np.bincount(row,minlength=30) for row in ix]))
    sourceids=[p.split('-')[1] for p in PATIENTS];c=np.array([np.bincount(row,minlength=4) for row in sx])
    assert np.array_equal(z['cluster_patient_weights'],c[:,[z['sources'].tolist().index(s) for s in sourceids]])
    js(OUT/'EVALUATION_LOCK.json',dict(at=now(),plan=PLAN,analysis_code_sha256=sha(RUN/'code/analysis_core.py'),
      independent_analysis_sha256=sha(RUN/'code/independent_stats.py'),alias_lock_sha256=sha(OUT/'ALIAS_LOCK.tsv'),model_lock_sha256=sha(OUT/'MODEL_LOCK.json'),
      bootstrap_sha256=sha(RUN/'inputs/bootstrap_draws.npz'),new_response_calculations_started=False,
      prior_V121_results_seen=True,definition='Appenditional analysis fixed before new responses; original V1.21 results previously seen.'))
    js(OUT/'CODE_LOCK.json',dict(at=now(),scientific_files={str(p.relative_to(RUN/'code')):sha(p) for p in sorted((RUN/'code').rglob('*')) if p.is_file()},
      protocol_files={p.name:sha(p) for p in (RUN/'protocol').iterdir() if p.is_file()}))
    validation=read(OUT/'ENGINE_VALIDATION.json');sizes=[x['bytes'] for x in validation['historical_calibration']]
    # Include full graph tables, ledgers/transitions, originals, full restores, validation, plots and margins.
    historic_manifest=read(H/'results/DATASET_MANIFEST.json')['outputs']
    folderbytes=Counter()
    for entry in historic_manifest:
        parts=entry['path'].split('/')
        if len(parts)>3 and parts[:2]==['datasets','states'] and any(parts[2].startswith(p+'_') for p in PATIENTS):folderbytes[parts[2]]+=entry['bytes']
    estimated=max(max(sizes)*2.5,max(folderbytes.values()))*266+3_000_000_000
    gate=resource_gate('K2',estimated,workers=8,peak_bytes=validation['peak_bytes'])
    names=['ALIAS_LOCK.tsv','MASK_LOCK.json','REUSE_LEDGER.tsv','CODE_LOCK.json','EVALUATION_LOCK.json','MODEL_LOCK.json','RESOURCE_GATE_K2.json']
    js(OUT/'K2_COMPLETE.json',dict(passed=True,at=now(),new_unique_states=266,locks={n:sha(OUT/n) for n in names}))
    say('K2_COMPLETE',new_unique=266,aliases=1200,workers=gate['admitted_workers'],estimated_remaining_bytes=estimated)

if __name__=='__main__':main()
