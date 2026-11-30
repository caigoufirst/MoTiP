"""Identity replay and training-only design lock. No graph edits."""
from matching import *
from frozen_forward import *
import platform

def main():
    assert not (OUT/'STAGE_DESIGN_LOCK.json').exists(),'Refuse to overwrite design lock'
    evidence=read(RUN/'protocol/GRAPH_VALIDATION_EVIDENCE.json')
    for a in evidence['protected_artifacts']:
        p=track(a['path']);assert INPUTS[str(p)]['sha256']==a['sha256'],a['path']
    say('H0_PROTECTED_HASHES_PASS',files=len(evidence['protected_artifacts']))
    old=Path(CFG['sources']['graph_pilot']);closed=read(old/'results/GRAPH_PILOT_CLOSEOUT.json')
    assert closed['G0_G5_complete'] and not closed['layer3_complete'] and not closed['tissue_edit_started']
    validation=read(old/'results/VALIDATION_COMPLETE.json')
    assert validation.get('passed',validation.get('all_passed',False)),validation.keys()
    ds=Repository();say('H0_REPOSITORY_LOADED',models=len(ds.bundles))
    ff=FrozenForward(ds);receipts=ff.replay();roles=[]
    say('H0_FROZEN_MODEL_REPLAY_PASS',models=len(receipts))
    assert len(ds.cases)==ds.cases.patient_id.nunique()==132 and int(ds.cases.any_target_holder.sum())==101
    train=set(ds.training_cases.row_index);assert len(train)==12 and not train & set(ds.cases.row_index)
    for slot in [25,28]:
        c=ds.cases[ds.cases.slot==slot]
        assert set(c.row_index)==set(ds.scopes[slot]['test'])
        assert train<=set(ds.scopes[slot]['train'])
    inv=frame(CFG['sources']['graph_inventory'])
    for r in ds.cases.itertuples():
        assert len(inv[inv.patient_id==r.patient_id])==1
        for k in ['graph_path','task_path','parent_mapping']:track(getattr(r,k))
        task=read(r.task_path)
        for key,b in ds.bundles.items():
            if key[0]!=r.slot:continue
            assert r.row_index in b['test_rows'] and r.row_index not in b['training_rows']
            roles.append(dict(patient_id=r.patient_id,row_index=r.row_index,source_id=r.source_id,slot=r.slot,
                background=key[1],representation=key[2],role='original_source_heldout',
                own_slot_only=True,prior_L1_response_exposure=True,included_slides=1,wsi_id=r.wsi_id))
    save('patient_model_roles.tsv',roles)
    js(OUT/'H0_COMPLETE.json',dict(passed=True,completed_at=now(),frozen_models=len(receipts),
        patients=132,training_design_patients=12,new_fits=0,prior_L1_response_exposure=True))
    js(RUN/'ENVIRONMENT.json',dict(python=sys.executable,version=sys.version,platform=platform.platform(),
        numpy=np.__version__,pandas=pd.__version__,scipy=__import__('scipy').__version__,
        pyarrow=pa.__version__,all_thread_limits=1))
    catalog=decode_catalog(frame(old/'results/edge_role_catalog.parquet'))
    scales=read(CFG['matching']['scales']);js(OUT/'matching_scales.json',scales)
    pairs=[];balances=[];caps=[]
    for r in ds.training_cases.itertuples():
        cs=[c for c in catalog if c['patient_id']==r.patient_id]
        for op in OPS:
            sd=np.asarray(scales['SD']['C_to_P' if op==OPS[0] else 'P_to_none'])
            for tier in TIERS:
                pp,bb,cap,M=solve(cs,op,sd,tier);pairs+=pp;balances+=bb
                caps.append(dict(patient_id=r.patient_id,**cap))
    actual=save('training_matching_capacity.tsv',caps)
    expected=frame(RUN/'protocol/GRAPH_VALIDATION_TRAINING_MATCH_AUDIT.tsv')
    cmp=actual.merge(expected,on=['patient_id','operation_id','tier'],suffixes=('_actual','_expected'))
    for k in ['target_unique_edges','control_candidates','eligible_pair_links','maximum_matching_count']:
        assert np.array_equal(cmp[k+'_actual'],cmp[k+'_expected']),k
    save('training_edge_matching.tsv',pairs);save('training_matching_balance.tsv',balances)
    dump(RUN/'inputs/training_matching.pkl',dict(candidates=catalog,pairs=pairs,capacity=caps))
    lock=dict(stage='V1.13',locked_at=now(),phase='H1',status='locked_before_new_nonzero_responses',
        rules=CFG,training_cases_sha256=sha(RUN/'protocol/GRAPH_PILOT_CASES.tsv'),
        cases_sha256=sha(RUN/'protocol/GRAPH_VALIDATION_HELDOUT_CASES.tsv'),
        models_sha256=sha(RUN/'protocol/GRAPH_VALIDATION_MODELS.tsv'),
        matching_scales_sha256=sha(OUT/'matching_scales.json'),
        training_capacity_sha256=sha(OUT/'training_matching_capacity.tsv'),
        training_pairs_sha256=sha(OUT/'training_edge_matching.tsv'),matching_code_sha256=sha(RUN/'code/matching.py'),
        fitting_calls=0,new_nonzero_predictions_so_far=0,
        interpretation='R1 controls basic spatial properties; motif role plus accompanying context; no motif independent effect claim')
    js(OUT/'STAGE_DESIGN_LOCK.json',lock);js(RUN/'locks/STAGE_DESIGN_LOCK.json',lock)
    js(OUT/'H1_COMPLETE.json',dict(passed=True,completed_at=now(),all_144_training_capacities_replayed=True,
        maximum_matching_verified_independently=True,new_nonzero_predictions_so_far=0))
    say('H0_H1_COMPLETE',models=12,training_cases=12,capacity_rows=len(actual))

if __name__=='__main__':main()
