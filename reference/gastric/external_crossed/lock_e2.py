from common import *
from independent_masks import check_patient

def main():
    assert read(OUT/'E1_COMPLETE.json')['passed'];assert not list((RUN/'datasets/states').iterdir())
    counts=read(RUN/'locks/FORWARD_COUNTER.json');assert counts['production']==0 and not counts['attempts_by_category'].get('new_independent',0)
    old=rows(RUN/'plan/EXISTING_ALIASES.tsv');new=rows(RUN/'plan/PLANNED_ALIASES.tsv');aliases=[];unique={};trans=[]
    for pid in PATIENTS:
        c=next(x for x in CASES if x['patient_id']==pid);z=arrays(c['runner_up_path']);original=z['labels'];runner=z['runner_up']
        for r in [x for x in old+new if x['patient_id']==pid]:
            isnew=r['arm'] in ['W19','Mnext'];sid=r['candidate_state_id'] if isnew else r['source_state_id'];newstate=isnew and r['reuse_kind']=='new_unique_label_state'
            path=r['source_labels_path'];selected=np.zeros(len(original),bool)
            if path:
                src=arrays(path);assert np.array_equal(src['original'],original) and np.array_equal(src['patch_ids'],z['patch_ids']) and np.array_equal(src['pixels'],z['pixels']);selected=src['edited']!=original
            edited=original.copy()
            if isnew:edited[selected]=19 if r['arm']=='W19' else runner[selected]
            elif path:edited=src['edited']
            assert ah(edited)==r['expected_labels_hash'] and np.all(original[selected]==2)
            assert int(z['pixels'][edited!=original].sum())==r['changed_pixels']
            if newstate:
                folder=RUN/'datasets/masks'/sid;folder.mkdir(exist_ok=True);path=str(folder/'labels.npz')
                if sid not in unique:
                    np.savez_compressed(path,original=original,edited=edited,patch_ids=z['patch_ids'],pixels=z['pixels'])
                    unique[sid]=dict(patient_id=pid,state_id=sid,candidate_key=r['candidate_key'],labels_path=path,labels_sha256=sha(path),labels_hash=ah(edited),changed_pixels=r['changed_pixels'],actual_fraction_S02=r['actual_fraction_S02'],arm=r['arm'],geometry_sha256=c['geometry_sha256'])
            elif sid=='original':path=''
            elif isnew:
                path=str(EXT/'datasets/masks'/sid/'labels.npz');assert np.array_equal(arrays(path)['edited'],edited)
            aliases.append(dict(patient_id=pid,wsi_id=c['wsi_id'],arm=r['arm'],seed=r['seed'],q=r['q'],state_id=sid,model_identity=PRIMARY,clinical_mapping_sha256=PLAN['clinical_mapping_sha256'],is_new_state=newstate,reuse_kind=r.get('reuse_kind','existing_arm'),labels_path=path,expected_labels_hash=ah(edited),changed_pixels=r['changed_pixels'],original_S02_pixels=c['original_S02_pixels'],actual_fraction_S02=r['actual_fraction_S02'],original_input_hash=c['original_input_hash'],original_graph_hash=c['original_graph_hash'],geometry_sha256=c['geometry_sha256']))
        check,t=check_patient(pid,aliases);trans+=t
        js(RUN/'datasets/patients'/pid/'E2_MASK_AUDIT.json',check)
        say('E2_PATIENT_MASK_PASS',patient_id=pid)
    assert len(aliases)==9560 and len(unique)==3044 and Counter(m['arm'] for m in unique.values())=={'W19':957,'Mnext':2087}
    table(OUT/'ALIAS_LOCK.tsv',aliases);table(OUT/'PLANNED_TRANSITIONS.tsv',trans)
    table(OUT/'REUSE_LEDGER.tsv',rows(RUN/'plan/HISTORICAL_REUSE_LEDGER.tsv'))
    balance=[];by={(x['patient_id'],x['arm'],x['seed'],x['q']):x for x in aliases}
    for pid in PATIENTS:
        for seed in PLAN['seeds']:
            for q in PLAN['q_budgets']:
                m=by[pid,'M19',seed,q];w=by[pid,'W',-1,q]
                assert m['changed_pixels']==by[pid,'Mnext',seed,q]['changed_pixels'] and w['changed_pixels']==by[pid,'W19',-1,q]['changed_pixels']
                balance.append(dict(patient_id=pid,seed=seed,q=q,M_changed_pixels=m['changed_pixels'],W_changed_pixels=w['changed_pixels'],M_actual_fraction=m['actual_fraction_S02'],W_actual_fraction=w['actual_fraction_S02'],area_fraction_difference=m['actual_fraction_S02']-w['actual_fraction_S02'],both_nonzero=m['changed_pixels']>0 and w['changed_pixels']>0,exact_equal_nonzero=m['changed_pixels']>0 and w['changed_pixels']>0 and m['changed_pixels']==w['changed_pixels']))
    assert len(balance)==3585;table(OUT/'AREA_BALANCE.tsv',balance)
    js(OUT/'MASK_LOCK.json',dict(at=now(),new_unique_states=list(unique.values()),new_state_count=3044,logical_new_queries=4780,final_queries=9560,within_location_exact_same_mask_and_area=True,exact_area_nonzero_pairs=sum(x['exact_equal_nonzero'] for x in balance),strict_equal_area_design=False))
    peak=read(OUT/'ENGINE_VALIDATION.json')['peak_bytes'];gate=resource_gate('E2',PLAN['resources']['estimated_new_state_bytes']+8_000_000_000,8,peak)
    js(OUT/'COMPUTATION_BUDGET.json',dict(at=now(),namespace='EXT_ABL239_new_independent_of_EXT5',limits=PLAN['budgets'],current=counts,storage='one complete payload per new state; originals referenced; restores actually rebuilt then content receipts reference original assets',independent_AP_scope=PLAN['validation']['AP_key_check']))
    js(OUT/'EVALUATION_LOCK.json',dict(at=now(),config_sha256=sha(RUN/'plan/CONFIG.json'),plan=PLAN,bootstrap_sha256=sha(PLAN['bootstrap']['frozen_file']),case_order=PATIENTS,prior_results_seen=PLAN['prior_results_seen'],new_responses_computed=False,new_state_model_calls=0))
    scientific={str(p.relative_to(RUN/'code')):sha(p) for p in sorted((RUN/'code').rglob('*')) if p.is_file() and p.suffix in ['.py','.so','.cpp','.c']}
    js(OUT/'CODE_LOCK.json',dict(at=now(),scientific_files=scientific,independent_prediction_imports_production=False))
    names=['ALIAS_LOCK.tsv','MASK_LOCK.json','REUSE_LEDGER.tsv','CODE_LOCK.json','EVALUATION_LOCK.json','COMPUTATION_BUDGET.json','MODEL_LOCK.json','CLINICAL_LOCK.json','RAW_TRIANGLE_KEY_MAP.json','AREA_BALANCE.tsv']
    js(OUT/'E2_COMPLETE.json',dict(passed=True,at=now(),locks={x:sha(OUT/x) for x in names},first_new_response_not_computed=True,new_unique_states=3044))
    say('E2_COMPLETE',states=3044,exact_area_pairs=sum(x['exact_equal_nonzero'] for x in balance))
if __name__=='__main__':main()
