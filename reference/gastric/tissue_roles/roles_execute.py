"""J3: execute every locked unique physical mask; full rebuild and recovery."""
from tissue_ledgers import *
from forward_cache import FrozenForward,fast_forward_install
from original_numeric import decode_type

CRITICAL=['common.py','repository.py','measurement.py','original_numeric.py','original_geometry_functions.py','exact_geometry.py','packed_support.py','frozen_forward.py','forward_cache.py','tissue_engine.py','tissue_ledgers.py','roles_match.py','roles_execute.py']

def execute(patient):
    assert read(OUT/'J1_COMPLETE.json')['passed'] and read(OUT/'J2_COMPLETE.json')['passed']
    lock=read(OUT/'MASK_LOCK.json')
    assert sha(CFG['sources']['AP_kernel'])==lock['AP_kernel_sha256']
    for name in CRITICAL:assert sha(RUN/'code'/name)==lock['code_sha256']['code/'+name],('locked implementation changed',name)
    for name,digest in lock['artifacts_sha256'].items():assert sha(OUT/name)==digest
    ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds));rec=next(ds.training_cases[ds.training_cases.patient_id.eq(patient)].itertuples())
    src=Source(ds,rec);src.primitives();before=src.rebuild(src.states.copy(),'J3_original_reference')
    receipt=read(src.cache/'zero/identity.json');assert before.graph_hash==receipt['graph_hash'] and before.input_hash==receipt['input_hash']
    p0={key:ff.model(b,before.base_features,src.pi) for key,b in ds.bundles.items()};olddesc=descriptors(before)
    mapping=frame(OUT/'support_coordinate_mapping.tsv');ranges=frame(OUT/'frozen_training_input_ranges.parquet')
    selected=[m for m in lock['masks'] if m['patient_id']==patient]
    selected.sort(key=lambda m:(m['question_id'],m['seed'],m['k'],m['arm'],m['mask_id']))
    registered={}
    for b in ds.bundles.values():
        for g in b['state'].get('groups',[]):
            for k in g['keys']:registered[tri_numeric(k)]=(g['composition'],k)
    for ordinal,m in enumerate(selected):
        started=time.monotonic();mid=m['mask_id'];dest=RUN/'cache/states'/mid;dest.mkdir(exist_ok=True,parents=True)
        if (dest/'COMPLETE.json').exists():say('SKIP_COMPLETE',mask_id=mid);continue
        indices=np.array(m['patch_indices'],int);labels=src.states.copy();labels[indices]=19
        assert np.all(src.states[indices]==2) and len(set(src.old.region_id.iloc[indices]))==len(indices)
        assert np.array_equal(labels[np.setdiff1d(np.arange(len(labels)),indices)],src.states[np.setdiff1d(np.arange(len(labels)),indices)])
        pixels=int(src.pixels[indices].sum());assert pixels==m['edited_support_pixels'] and pixels/int(src.pixels[src.states==2].sum())<=.025
        js(dest/'STARTED.json',dict(at=now(),mask_id=mid,patient_id=patient,mask_lock_sha256=sha(OUT/'MASK_LOCK.json'),mask_lock_at=lock['at'],nonzero_forward_not_yet_called=True))
        after=src.rebuild(labels,mid);after.persist_state(dest)
        area0=np.bincount(src.states,weights=src.pixels,minlength=20).astype(np.int64);area1=np.bincount(labels,weights=src.pixels,minlength=20).astype(np.int64)
        expected=area0.copy();expected[2]-=pixels;expected[19]+=pixels;assert np.array_equal(area1,expected)
        parent,stats=parent_ledger(before,after,mid);parent.to_parquet(dest/'parent_transitions.parquet',index=False,compression='zstd')
        transitions=motif_transitions(before,after,mid,olddesc);transitions.to_parquet(dest/'motif_transitions.parquet',index=False,compression='zstd')
        transitions.groupby(['mask_id','patient_id','kind','view','side','transition','parent_split_merge_context'],dropna=False).size().reset_index(name='instances').to_csv(dest/'transition_summary.tsv',sep='\t',index=False)
        changes=changed_inputs(before.base_features,after.base_features,mid,patient);changes.to_parquet(dest/'changed_inputs.parquet',index=False,compression='zstd')
        countrows=[]
        for family in ['type_counts','AP_all_counts']:
            a=before.base_features[family];b=after.base_features[family];reg=set(registered) if family=='type_counts' else set(map(int,ds.keys16[:9]))
            for typ in sorted(set(a)|set(b)|reg):
                x,y=a.get(typ,0),b.get(typ,0)
                if x==y and typ not in reg:continue
                if family=='type_counts':view,states,edges=decode_type(typ);key=numeric_key(typ);composition='_'.join('S%02d'%s for s in sorted(states))
                else:
                    order=int(typ)>>60;colors=int(typ)>>(order*(order-1));states=[(colors>>(5*j))&31 for j in range(order)];composition='_'.join('S%02d'%s for s in sorted(states));key=str(typ);view='AP'
                countrows.append(dict(mask_id=mid,patient_id=patient,family=family,type_numeric=typ,type_key=key,view=view,composition=composition,original_count=x,edited_count=y,delta_count=y-x,registered=typ in reg))
        pd.DataFrame(countrows).to_parquet(dest/'type_count_changes.parquet',index=False,compression='zstd')
        target=[]
        keys=sorted((num,comp,key) for num,(comp,key) in registered.items() if comp=='S02_S02_S19')
        total0=sum(before.base_features['type_counts'].get(n,0) for n,c,k in keys);total1=sum(after.base_features['type_counts'].get(n,0) for n,c,k in keys)
        assert len(keys)==6
        for num,comp,key in keys:
            x=before.base_features['type_counts'].get(num,0);y=after.base_features['type_counts'].get(num,0)
            target.append(dict(mask_id=mid,patient_id=patient,type_numeric=num,type_key=key,original_count=x,edited_count=y,delta_count=y-x,registered_total_before=total0,registered_total_after=total1,original_allocation=x/total0 if total0 else np.nan,edited_allocation=y/total1 if total1 else np.nan))
        pd.DataFrame(target).to_csv(dest/'registered_changes.tsv',sep='\t',index=False)
        ledgers=[];responses=[];supportsummary=[];clinical=[]
        for key,b in ds.bundles.items():
            identity='%s/%s/slot%d'%(key[1],key[2],key[0]);base=p0[key];edited=ff.model(b,after.base_features,src.pi)
            ledger,summary=input_ledger(ds,b,base,edited,identity,mid,patient,mapping,ranges);ledgers.append(ledger)
            de=edited['eta']-base['eta'];rp=-np.expm1(np.log1p(-base['risk730'])*np.exp(de));riskerr=abs(rp-edited['risk730']);assert riskerr<=1e-10
            responses.append(dict(mask_id=mid,patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,selection_rank=rec.selection_rank,model_identity=identity,background=key[1],representation=key[2],slot=key[0],original_eta=base['eta'],edited_eta=edited['eta'],delta_eta=de,original_risk730=base['risk730'],edited_risk730=edited['risk730'],delta_risk730_pp=100*(edited['risk730']-base['risk730']),risk_mapping_error=riskerr,edited_units=len(indices),edited_support_pixels=pixels,edited_area_um2=pixels*.25,q_global=pixels/int(area0[2]),total_area_conserved=True,**stats,**summary))
            total=float(ledger.absolute_delta_eta.sum());cats=['unchanged_inside','unchanged_preexisting_outside','changed_both_inside','changed_newly_outside','changed_outside_to_inside','changed_both_outside']
            for cat in cats:
                d=ledger[ledger.support_category.eq(cat)];supportsummary.append(dict(mask_id=mid,patient_id=patient,model_identity=identity,support_category=cat,coordinates=len(d),signed_delta_eta=float(d.delta_eta.sum()),absolute_delta_eta=float(d.absolute_delta_eta.sum()),absolute_share=float(d.absolute_delta_eta.sum()/total) if total>0 else np.nan))
            clinical.append(dict(mask_id=mid,patient_id=patient,model_identity=identity,clinical_fixed_before=float(np.asarray(base['bone'].get('clinical_fixed',0)).ravel()[0]),clinical_fixed_after=float(np.asarray(edited['bone'].get('clinical_fixed',0)).ravel()[0]),delta_eta=0.,unchanged=True))
        allcoords=pd.concat(ledgers,ignore_index=True);allcoords.to_parquet(dest/'input_ledger.parquet',index=False,compression='zstd')
        allcoords[allcoords.changed|allcoords.before_outside|allcoords.after_outside].to_parquet(dest/'input_support.parquet',index=False,compression='zstd')
        pd.DataFrame(responses).to_csv(dest/'responses.tsv',sep='\t',index=False);pd.DataFrame(supportsummary).to_csv(dest/'support_summary.tsv',sep='\t',index=False);pd.DataFrame(clinical).to_csv(dest/'clinical_fixed.tsv',sep='\t',index=False)
        restored=labels.copy();restored[indices]=src.states[indices];assert np.array_equal(restored,src.states) and np.all(restored[src.states==19]==19)
        etaerr=riskerr=0.;full=m['independent_full_restore_required']
        if full:
            recovered=src.rebuild(restored,'independent_full_restore_'+mid);equal_features(before.base_features,recovered.base_features)
            assert before.graph_hash==recovered.graph_hash and before.input_hash==recovered.input_hash and before.canonical_loci()==recovered.canonical_loci()
            for key,b in ds.bundles.items():
                pr=ff.model(b,recovered.base_features,src.pi);etaerr=max(etaerr,abs(pr['eta']-p0[key]['eta']));riskerr=max(riskerr,abs(pr['risk730']-p0[key]['risk730']))
            del recovered
        else:
            assert read(src.cache/'zero/validation.json')['passed'] and ah(restored)==ah(before.labels)
        assert etaerr<=1e-10 and riskerr<=1e-10
        js(dest/'restore.json',dict(mask_id=mid,patient_id=patient,passed=True,exact_labels_restored=True,original_S19_preserved=True,independent_full_restore=full,method='independent_full_rebuild_and_four_model_forward' if full else 'exact_labels_plus_independent_zero_sham_canonical_input_identity',labels_hash=ah(restored),input_hash=before.input_hash,graph_hash=before.graph_hash,eta_error=etaerr,risk_error=riskerr))
        js(dest/'COMPLETE.json',dict(passed=True,at=now(),mask_id=mid,patient_id=patient,four_model_states=True,full_rebuild=True,unmodified_labels_exact=True,area_conserved=True,restore_passed=True,mask_lock_sha256=sha(OUT/'MASK_LOCK.json'),seconds=time.monotonic()-started))
        say('ROLE_MASK_COMPLETE',patient=patient,mask_id=mid,ordinal=ordinal+1,total=len(selected),seconds=time.monotonic()-started,**stats)
        del after,parent,transitions,changes,allcoords,ledgers
    js(src.cache/'J3_PATIENT_COMPLETE.json',dict(passed=True,at=now(),patient_id=patient,masks=len(selected),model_states=4*len(selected)))
    say('PATIENT_EXECUTION_COMPLETE',patient=patient,masks=len(selected))

if __name__=='__main__':execute(sys.argv[1])
