from tissue_ledgers import *
from forward_cache import FrozenForward,fast_forward_install
from parquet_stream import merge_parquet

def execute(stage,patient_filter=None):
    assert read(OUT/'I2_COMPLETE.json')['passed']
    lock=read(OUT/'MASK_LOCK.json');ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds))
    # This receipt locks actual measurement and prediction code, not report prose.
    for rel,digest in lock['code_sha256'].items():
        if Path(rel).name in ['common.py','repository.py','frozen_forward.py','measurement.py','original_numeric.py','original_geometry_functions.py','exact_geometry.py','packed_support.py','forward_cache.py','tissue_engine.py','tissue_ledgers.py','execute_tissue.py','input_support.py','support_audit.py']:
            assert sha(RUN/rel)==digest,('locked executable changed',rel)
    if stage=='dose':assert read(OUT/'I3_COMPLETE.json')['passed']
    selected=[m for m in lock['masks'] if m['edited_units']>0 and ((m['kind']=='sentinel')==(stage=='sentinels'))]
    all_stage_masks=list(selected)
    if patient_filter:
        assert stage=='dose'
        assert patient_filter in set(ds.training_cases.patient_id)
        selected=[m for m in selected if m['patient_id']==patient_filter]
    selected.sort(key=lambda x:(x['selection_rank'],x['kind'],x.get('q_nominal') or -1,x.get('seed') or -1,x['mask_id']))
    js(OUT/'EXECUTION_STATUS.json',dict(at=now(),phase='I3_real_sentinels' if stage=='sentinels' else 'I4_locked_doses',tissue_edit_started=bool(selected),tissue_pilot_complete=False,heldout_tissue_edit_started=False,NODE01_complete=False,RULE01_started=False,layer3_complete=False))
    mapping=frame(OUT/'support_coordinate_mapping.tsv');ranges=frame(OUT/'frozen_training_input_ranges.parquet')
    all_labels=frame(OUT/'tissue_edit_masks.tsv');restores=[];sentinelrows=[]
    for patient in dict.fromkeys(m['patient_id'] for m in selected):
        rec=ds.training_cases[ds.training_cases.patient_id.eq(patient)].iloc[0]
        src=Source(ds,next(ds.training_cases[ds.training_cases.patient_id.eq(patient)].itertuples()));src.primitives()
        before=src.rebuild(src.states.copy(),stage+'_original_reference')
        original_receipt=read(src.cache/'zero/identity.json')
        assert before.graph_hash==original_receipt['graph_hash'] and before.input_hash==original_receipt['input_hash']
        p0={key:ff.model(b,before.base_features,src.pi) for key,b in ds.bundles.items()}
        olddesc=descriptors(before)
        for m in [m for m in selected if m['patient_id']==patient]:
            mid=m['mask_id'];dest=RUN/'cache/states'/mid;dest.mkdir(exist_ok=True,parents=True)
            if (dest/'COMPLETE.json').exists():
                say('ALREADY_COMPLETED',mask_id=mid);continue
            indices=np.asarray(m['patch_indices'],int);labels=src.states.copy();labels[indices]=19
            assert np.all(src.states[indices]==2)
            assert np.array_equal(labels[src.states!=2],src.states[src.states!=2])
            after=src.rebuild(labels,mid)
            area=int(src.pixels[indices].sum());assert area==m['edited_support_pixels']
            a0=np.bincount(src.states,weights=src.pixels,minlength=20).astype(np.int64)
            a1=np.bincount(labels,weights=src.pixels,minlength=20).astype(np.int64)
            expected=a0.copy();expected[2]-=area;expected[19]+=area;assert np.array_equal(a1,expected) and a0.sum()==a1.sum()
            after.persist_state(dest)
            parent,parent_stats=parent_ledger(before,after,mid);parent.to_parquet(dest/'parent_transitions.parquet',index=False,compression='zstd')
            transitions=motif_transitions(before,after,mid,olddesc);transitions.to_parquet(dest/'motif_transitions.parquet',index=False,compression='zstd')
            changes=changed_inputs(before.base_features,after.base_features,mid,patient);changes.to_parquet(dest/'changed_inputs.parquet',index=False,compression='zstd')
            allcoords=[];response=[]
            for key,b in ds.bundles.items():
                identity='%s/%s/slot%d'%(key[1],key[2],key[0]);base=p0[key];edited=ff.model(b,after.base_features,src.pi)
                d,summary=input_ledger(ds,b,base,edited,identity,mid,patient,mapping,ranges)
                allcoords.append(d)
                delta=edited['eta']-base['eta']
                riskmap=-np.expm1(np.log1p(-base['risk730'])*np.exp(delta));riskerror=abs(riskmap-edited['risk730']);assert riskerror<=1e-10
                row=dict(mask_id=mid,patient_id=patient,source_id=src.record.source_id,selection_rank=src.record.selection_rank,kind=m['kind'],q_nominal=m['q_nominal'],seed=m['seed'],
                    model_identity=identity,background=key[1],representation=key[2],slot=key[0],original_eta=base['eta'],edited_eta=edited['eta'],delta_eta=delta,
                    original_risk730=base['risk730'],edited_risk730=edited['risk730'],delta_risk730_pp=100*(edited['risk730']-base['risk730']),risk_mapping_error=float(riskerror),
                    edited_support_pixels=area,edited_area_um2=area*.25,q_actual=m['q_actual'],edited_units=len(indices),delta_A_S02_um2=-area*.25,delta_A_S19_um2=area*.25,total_area_conserved=True,
                    training_engineering_case=True,model_forward='full_outer_frozen_forward',**parent_stats,**summary)
                response.append(row)
            pd.concat(allcoords,ignore_index=True).to_parquet(dest/'input_ledger.parquet',index=False,compression='zstd')
            pd.DataFrame(response).to_csv(dest/'responses.tsv',sep='\t',index=False)
            # Restore only actually edited source units. Original S19 is immutable.
            restored=labels.copy();restored[indices]=src.states[indices]
            assert np.array_equal(restored,src.states) and np.all(restored[src.states==19]==19)
            labs=all_labels[all_labels.mask_id.eq(mid)]
            fullrestore=bool(labs.kind.eq('sentinel').any() or labs.q_nominal.eq(1).any() or (labs.q_nominal.eq(.5)&labs.seed.eq(2026101701)).any())
            etaerror=riskerror=0.
            if fullrestore:
                recovered=src.rebuild(restored,'independent_restore_'+mid)
                equal_features(before.base_features,recovered.base_features)
                assert recovered.graph_hash==before.graph_hash and recovered.input_hash==before.input_hash
                assert recovered.canonical_loci()==before.canonical_loci()
                for key,b in ds.bundles.items():
                    replay=ff.model(b,recovered.base_features,src.pi);etaerror=max(etaerror,abs(replay['eta']-p0[key]['eta']));riskerror=max(riskerror,abs(replay['risk730']-p0[key]['risk730']))
                del recovered
                method='independent_full_patch_parent_graph_locus_measurement_and_prediction_restore'
            else:
                # The independently completed true-zero and same-label sham prove
                # the canonical full-input hash for this exact original label array.
                valid=read(src.cache/'zero/validation.json');assert valid['passed'] and valid['independent_full_sham']
                assert ah(restored)==ah(before.labels) and before.input_hash==original_receipt['input_hash']
                method='exact_restored_labels_plus_independent_zero_and_sham_full_input_hash_evidence_cached_forward'
            assert etaerror<=1e-10 and riskerror<=1e-10
            restore=dict(mask_id=mid,patient_id=patient,exact_labels_restored=True,original_S19_preserved=True,independent_full_restore=fullrestore,method=method,input_hash=before.input_hash,canonical_graph_hash=before.graph_hash,eta_error=etaerror,risk_error=riskerror,passed=True)
            js(dest/'restore.json',restore)
            if m['kind']=='sentinel':
                classes=labs.sentinel_class.dropna().unique().tolist()
                source_components=[];merged_original_S19=[]
                for i in indices:
                    original_parent=int(before.patch_parent[i]);original_members=before.patch_parent==original_parent
                    remaining=(original_members & (after.labels==2));source_components.append(len(np.unique(after.patch_parent[remaining])))
                    edited_parent=int(after.patch_parent[i]);merged_original_S19.append(bool(np.any((after.patch_parent==edited_parent)&(src.states==19))))
                for cls in classes:
                    if cls=='merge_with_original_S19':assert parent_stats['merged_new_parents']>0 and all(merged_original_S19)
                    if cls=='split_original_S02_via_articulation':assert max(source_components)>=2
                    if cls=='topology_preserving_state_change':assert sorted(before.parent_identity)==sorted(after.parent_identity)
                js(dest/'sentinel_validation.json',dict(mask_id=mid,patient_id=patient,classes=classes,passed=True,complete_measurement=True,four_model_states=True,restore_passed=True,source_S02_remaining_components=source_components,edited_parent_contains_original_S19=merged_original_S19,**parent_stats))
            if m['q_nominal']==1:
                assert not np.any(after.labels==2)
                for typ,count in after.base_features['type_counts'].items():
                    assert count==0 or 2 not in __import__('original_numeric').decode_type(typ)[1]
                js(dest/'q1_definition_check.json',dict(all_original_S02_replaced=True,all_S02_exact23_types_absent=True,interpretation='definition consequence; not causal evidence'))
            js(dest/'COMPLETE.json',dict(at=now(),passed=True,mask_id=mid,patient_id=patient,model_states=4,full_rebuild=True,area_conserved=True,unmodified_labels_exact=True,restore_passed=True,code_lock_sha256=sha(OUT/'MASK_LOCK.json')))
            say('TISSUE_MASK_COMPLETE',patient=patient,mask_id=mid,q=m['q_nominal'],actual=m['q_actual'],**parent_stats)
            del after,allcoords,transitions,changes,parent
    complete=[RUN/'cache/states'/m['mask_id']/'COMPLETE.json' for m in selected]
    assert all(p.exists() for p in complete)
    if stage=='sentinels':
        vals=[read(p.parent/'sentinel_validation.json') for p in complete]
        save('sentinel_validation.tsv',vals)
        js(OUT/'I3_COMPLETE.json',dict(passed=True,at=now(),all_masks_locked_before_any_nonzero_prediction=True,unique_real_sentinel_masks=len(complete),four_models_per_sentinel=True,all_sentinels_restored_independently=True))
    else:
        allcomplete=[RUN/'cache/states'/m['mask_id']/'COMPLETE.json' for m in all_stage_masks]
        if all(p.exists() for p in allcomplete):
            js(OUT/'I4_COMPLETE.json',dict(passed=True,at=now(),all_feasible_locked_sem01_masks_executed=True,unique_sem01_nonzero_masks=len(allcomplete)))
    say('STAGE_COMPLETE',stage=stage,masks=len(complete))

if __name__=='__main__':execute(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
