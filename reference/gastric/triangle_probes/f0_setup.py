from representation import *
import importlib.metadata,platform

def audit_model(path,allowed,forbidden,seen,rows):
    path=str(path)
    if path in seen:return
    seen.add(path);b=load(path);tr=set(map(int,b['training_rows']));assert tr<=set(allowed) and not tr&set(forbidden),path
    rows.append(dict(path=path,training_rows_hash=rh(sorted(tr)),training_n=len(tr),forbidden_seen=0,scope_status='passed'))
    here=Path(b['context']);f=b['features']
    for bank in f.get('banks',[]):assert set(map(int,load(here/'transforms'/f'{bank}.pkl')['training_rows']))==tr
    if b['configuration']['scope']=='P0':
        cl=load(here/'clinical.pkl');assert set(map(int,cl['base']['training_rows']))==tr
        for cr in cl['cross']:
            a=set(map(int,cr['train']));v=set(map(int,cr['validation']));assert not a&v and a|v==tr and not a&set(forbidden)
            if 'model' in cr:assert set(map(int,cr['model']['training_rows']))==a
    for key in f.get('generators',[]):
        g=load(here/'generators'/f'{key}.pkl');audit_model(g['full_model_path'],tr,forbidden,seen,rows)
        for q in g['cross']:
            a=set(map(int,q['training_rows']));v=set(map(int,q['validation_rows']));assert not a&v and a|v==tr
            audit_model(q['model_path'],a,set(forbidden)|v,seen,rows)

def main():
    evidence=read(RUN/'protocol/TRIANGLE_CLOSEOUT_EVIDENCE.json')
    for item in evidence['protected_artifacts']:assert sha(track(item['path']))==item['sha256'],item['path']
    prior=read(MEMBERS/'results/VALIDATION_COMPLETE.json');assert prior['status']=='passed' and prior['planned_scope_executed'] and prior['instance_trace_complete']
    read(MEMBERS/'results/MODEL_FREEZE.json');read(MEMBERS/'results/D5_COMPLETE.json')
    save('V110_prior_claims_read.tsv',frame(MEMBERS/'results/claims.tsv'));frame(MEMBERS/'results/A_EVALUATION.tsv');frame(MEMBERS/'results/instance_trace.tsv')
    ds=dataset();co=ds['co'];cat=ds['cat'];assert len(cat)==107 and int(cat.new_open_type.sum())==9 and cat[cat.new_open_type].canonical_key.nunique()==4 and len(ds['pairs'])==23
    lockmeta=frame(TRI/'results/triangle_lock_manifest.tsv').set_index('slot');locks=[]
    for slot in range(30):
        p=TRI/f'locks/fit{slot:02d}.json';lock=read(p);assert len(lock['shortlist'])==5 and sha(p)==lockmeta.loc[slot,'sha256'];locks.append(dict(slot=slot,sha256=sha(p),members=[q['composition'] for q in lock['shortlist']],preserved=True))
        if slot in SLOTS:assert set(cat[cat.slot==slot].composition)=={q['composition'] for q in lock['shortlist']}
    oldident=frame(PREP/'results/model_identity.tsv');continuation=[]
    for q in oldident.itertuples():
        assert sha(track(q.backbone_path))==q.backbone_sha256 and sha(track(q.AP_path))==q.AP_sha256
        for p,h in zip(json.loads(q.preprocessing_paths),json.loads(q.preprocessing_sha256)):assert sha(track(p))==h
        continuation.append(dict(slot=q.slot,model=q.model_name,replay_mode='fresh_F0_replay' if q.slot in SLOTS else 'reuse_V17_passed_replay_unchanged_hash'))
    offsetindex={};replays=[];checks=[];rowmanifest=[];splitdifferences=[];innerall=read(C23/'inputs/inner_splits.json');actualinner={};previous=np.load(track(PREP/'results/predictions_recomputed.npz'))['risk730']
    for slot in SLOTS:
        s=ds['scopes'][slot];tr=np.asarray(s['train']);te=np.asarray(s['test']);lock=read(TRI/f'locks/fit{slot:02d}.json');assert lock['training_rows']==tr.tolist() and not set(tr)&set(te) and set(co.source_id.iloc[tr]).isdisjoint(co.source_id.iloc[te])
        inner=s['inner'];actualinner[str(slot)]=dict(splits=inner,rule='original scope_index source-group inner splits',C23_exact_identity=inner==innerall[str(slot)]['splits']);prov=read(C23/f'inputs/offset_provenance_s{slot:02d}.json');offsetindex[str(slot)]={}
        for j,(q,cq) in enumerate(zip(inner,innerall[str(slot)]['splits'])):
            splitdifferences.append(dict(slot=slot,inner=j,original_equals_C23=q==cq,original_validation_rows_hash=rh(q['validation']),C23_validation_rows_hash=rh(cq['validation']),changed_validation_rows=json.dumps(sorted(set(q['validation'])^set(cq['validation']))),resolution='reuse_exact_C23_receipt' if q==cq else 'reuse_original_scope_frozen_assets_no_backbone_fit; MATCH9_refit_required'))
        for role,rows in [('training',tr),('heldout',te)]:
            for i in rows:rowmanifest.append(dict(slot=slot,role=role,row_index=int(i),patient_id=co.patient_id.iloc[i],source_id=co.source_id.iloc[i]))
        for bg in BG:
            old=load(C23/f'models/final/s{slot:02d}/{bg}_OLD9.pkl');assert np.array_equal(old['training_rows'],tr) and np.array_equal(old['test_rows'],te)
            refpath=MEMBERS/f'models/s{slot}_{bg}_TRI_COMPOSITION110_frozen.pkl';ref=load(refpath)
            assert np.array_equal(ref['training_rows'],tr) and np.array_equal(ref['test_rows'],te)
            assert np.array_equal(ref['original_raw'][:,:18],ds['raw9'])
            assert np.array_equal(ref['training_offset'],old['training_offset']) and np.array_equal(ref['base_survival'],old['base_survival'])
            for g in ref['state']['groups']:
                for j,ti in enumerate(g['indices']):assert np.array_equal(g['counts'][:,j],ds['counts'][:,ds['index'][int(ti)]])
            sv=anchor(ref['base_survival'],transform110(ref['original_raw'][te],ref['state'])@ref['beta'])
            error=float(abs(sv-ref['heldout_survival']).max());zero=float(abs(anchor(sv,np.zeros(len(te)))-sv).max());assert error<=1e-10 and zero<=1e-12
            replays.append(dict(slot=slot,background=bg,model='TRI_COMPOSITION110',asset_path=str(refpath),asset_sha256=sha(refpath),original_error=error,zero_error=zero,heldout_n=len(te),train_n=len(tr),status='passed',closed_only_encoding_preserved=True))
            audit_model(old['bone_path'],tr,te,set(),checks);offsetindex[str(slot)][bg]=[]
            for j,q in enumerate(inner):
                a=np.asarray(q['train']);v=np.asarray(q['validation']);assert not set(a)&set(v) and set(a)|set(v)==set(tr) and set(co.source_id.iloc[a]).isdisjoint(co.source_id.iloc[v])
                if q==innerall[str(slot)]['splits'][j]:
                    entry=next(r for r in prov if r['bg']==bg and r['inner']==j and r['role']=='AP_inner_validation_backbone');path=next(p/'receipt.pkl' for p in Path(entry['model_path']).parents if (p/'receipt.pkl').is_file());off=load(path)
                else:raise RuntimeError('Unexpected offset scope mismatch; original frozen receipt required')
                assert np.array_equal(off['training_rows'],a) and np.array_equal(off['validation_rows'],v);coverage=[]
                for r in off['provenance']:
                    ta=set(r['training_rows']);va=set(r['validation_rows']);assert not ta&va and ta|va<=set(a)|set(v);forbid=set(te)|set(v)
                    if r['role']=='AP_inner_training_crossfit':
                        assert ta|va==set(a);forbid|=va;coverage+=list(va)
                    audit_model(r['model_path'],ta,forbid,set(),checks)
                assert sorted(coverage)==sorted(a)
                offsetindex[str(slot)][bg].append(dict(inner=j,receipt_path=str(path),receipt_sha256=sha(path),training_rows=a,validation_rows=v,train_offset_hash=ah(off['train_offset']),base_survival_hash=ah(off['base_survival'])))
        say('F0_SLOT_OFFSETS_VERIFIED',slot=slot,train=len(tr),heldout=len(te),correct_receipts=6)
    # Five source folds partition patients exactly once; training remains a separate repeated scope.
    held=[r['row_index'] for r in rowmanifest if r['role']=='heldout'];assert len(held)==185 and len(set(held))==185
    save('original_replay.tsv',replays);save('historical_model_continuation.tsv',continuation);save('offset_scope_validation.tsv',checks);save('patient_scopes.tsv',rowmanifest)
    save('inner_split_identity_and_resolution.tsv',splitdifferences)
    js(RUN/'inputs/offset_index.json',offsetindex);js(RUN/'inputs/inner_splits.json',actualinner)
    lock=dict(locked_at=now(),version='1.11',config_sha256=sha(RUN/'protocol/TRIANGLE_CLOSEOUT_CONFIG.json'),type_catalog_sha256=sha(RUN/'protocol/TRIANGLE_CLOSEOUT_TYPES.tsv'),pair_catalog_sha256=sha(RUN/'protocol/TRIANGLE_CLOSEOUT_OPERATIONS.tsv'),original_locks=locks,slots=SLOTS,models=REPS,backgrounds=BG,fold_dictionaries=CFG['selection']['folds'],dose=CFG['dose'],selection=CFG['selection'],representation=CFG['representation'],statistics=CFG['endpoints'],inner_splits_sha256=sha(RUN/'inputs/inner_splits.json'),offset_index_sha256=sha(RUN/'inputs/offset_index.json'),dataset_sha256=sha(RUN/'inputs/dataset.pkl'),new_backbone_fits=0,heldout_selection=False,write_boundary=str(RUN),stop_after='F5',triangle_L1_complete=False)
    js(OUT/'DESIGN_LOCK.json',lock);js(RUN/'locks/DESIGN_LOCK.json',lock)
    js(RUN/'environment/environment.json',dict(python=sys.executable,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-survival','pyarrow','matplotlib']},historical_runtime_imported=False,old_nofit_modified=False))
    js(OUT/'F0_COMPLETE.json',dict(completed_at=now(),protected_artifacts=len(evidence['protected_artifacts']),locks_preserved=30,original_rows_preserved=150,fresh_closed110_replays=6,reused_old9_records=60,correct_inner_offset_receipts=18,heldout_patients_unique=len(held),new_fits=0));say('F0_COMPLETE',closed110_replays=6,offset_receipts=18)
if __name__=='__main__':main()
