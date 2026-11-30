"""Independent saved-asset replay on prospectively hash-selected external states."""
from external_science import *
from independent_measure import inspect_state
from validate_saved import independent_predict

def main():
    lock=verify_locks();records=[];root=RUN/'datasets/independent_saved_replay';root.mkdir(exist_ok=True)
    for patient,digest in lock['prospective_original_role_mask_relation_audits'].items():assert sha(RUN/'datasets/design'/(patient+'_AUDIT.json'))==digest
    type_map={'S02.S02.S19|'+k:v for k,v in dict(PCP=2323216,PCC=2323215,PPP=2323219,**{'0CP':2323198,'0CC':2323197,'0PP':2323201}).items()}
    for sentinel in lock['independent_saved_replay_sentinels']:
        patient,sid=sentinel['patient_id'],sentinel['state_id'];saved=RUN/'datasets/states'/sid
        if not (saved/'COMPLETE.json').exists():
            records.append(dict(**sentinel,status='NA_scientific_state_technical_failure',passed=None));continue
        done=read(saved/'COMPLETE.json')
        for name,digest in done['sha256'].items():assert sha(saved/name)==digest
        src,g0,m=original(patient);dest=root/sid;dest.mkdir(exist_ok=True)
        # Copy the accepted persistent inputs to a distinct replay directory.
        for name in ['full_inputs.npz','features.pkl.gz','all_pair_decisions.parquet','loci.parquet','parents.parquet','windows.parquet','window_nodes.parquet','ap_instances.parquet','identity.json']:
            shutil.copy2(saved/name,dest/name);assert sha(saved/name)==sha(dest/name)
        source=dict(labels=src.states,patch_ids=src.ids,pixels=src.pixels,old_parents=g0.patch_parent)
        test=inspect_state(src.ds,dest,source,src.frame,src.edges,src.stats,type_map)
        for key in ['A','L','T']:assert abs(test['factors'][key]-done['factors'][key])<=1e-10
        pp=predictions(saved);errors=[]
        for key,b in src.ds.bundles.items():
            identity=model_id(key)
            if identity not in pp:continue
            event('X5',patient,'model_attempt',category='independent_saved_replay',state_id=sid,model_identity=identity,input_hash=done['input_hash'])
            p=independent_predict(src.ds,b,test['features'],0);err=max(abs(p['eta']-pp[identity]['eta']),abs(p['risk730']-pp[identity]['risk730']));assert err<=1e-10;errors.append(err)
            event('X5',patient,'model_success',category='independent_saved_replay',state_id=sid,model_identity=identity,eta=p['eta'],risk730=p['risk730'])
        record=dict(**sentinel,passed=True,status='passed',factor_replay_exact_within_1e10=True,counts_and_opportunities_exact=test['counts_and_opportunities_exact'],independent_parent_partition=test['independent_parent_partition'],max_prediction_error=max(errors or [0.]),prediction_replays=len(errors),source_state_sha256=sha(saved/'COMPLETE.json'))
        records.append(record);js(dest/'ACCEPTANCE.json',record)
    # Verify every accepted state and every contribution algebra, not just sentinels.
    ledger_errors=[];n=0
    for p in (RUN/'datasets/states').glob('*/COMPLETE.json'):
        done=read(p);assert done['passed'];n+=1
        for b in done['blocks']:assert abs(sum(b[k] for k in BLOCKS)-b['delta_eta'])<=1e-10;ledger_errors.append(b['ledger_error'])
        assert done['restore']['actual_edit_reversed']
        for ledger in p.parent.glob('ledger_*/CONTRIBUTION_LEDGER.parquet'):
            d=frame(ledger)
            if len(d):assert np.allclose((d.raw_after-d.raw_before)*d.raw_coefficient,d.delta_eta,rtol=1e-12,atol=1e-10)
    js(OUT/'INDEPENDENT_EXTERNAL_ACCEPTANCE.json',dict(at=now(),passed=True,prospective_sentinels=records,all_accepted_states=n,max_block_ledger_error=max(ledger_errors or [0.]),code_and_dependency_hashes_reverified=True,new_scientific_states=0,new_scientific_forwards=0,independent_prediction_replays=sum(r.get('prediction_replays',0) for r in records)))
    say('EXTERNAL_INDEPENDENT_ACCEPTANCE_COMPLETE',states=n,sentinels=len(records))
