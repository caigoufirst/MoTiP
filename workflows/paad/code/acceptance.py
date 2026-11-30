"""Independent per-patient audit of actual sources, inputs, predictions and ledgers."""
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import numpy as np
import pandas as pd
from common import read,write,sha,receipt_valid,now,log,tsv

def patient_worker(args):
    c,fold,patient=args;root=Path(c['work_root'])
    with (root/'logs'/f'accept_{patient}.log').open('a') as f,redirect_stdout(f),redirect_stderr(f):
        from scopes import Provider,load
        from training import final
        from graphs import open_support
        from operators import execute
        from graph_fixtures import independent_window
        from independent import forward,check_counts
        from algorithms.graph_primitives import compare_features
        from algorithms import encoder_primitives as e
        import h5py,openslide
        p=Provider(c);p.verify_patient(patient);feature_root=Path(p.records[patient]['feature_root']);source_record=read(feature_root/'SOURCE.json')
        assert sha(source_record['path'])==source_record['sha256'],'raw slide content changed'
        frame=pd.read_parquet(feature_root/'feature_mapping.parquet');q=read(feature_root/'QC_COMPLETE.json');pixels=[]
        with h5py.File(feature_root/'support.h5','r') as support,openslide.OpenSlide(source_record['path']) as slide:
            for i in sorted({0,len(frame)//2,len(frame)-1}):
                row=frame.iloc[i];box=e.physical_read_box(center_x_um=row.center_x_um,center_y_um=row.center_y_um,edge_um=112,
                    mpp_x=row.native_mpp_x,mpp_y=row.native_mpp_y,dimensions=q['header']['dimensions_level0'])
                metrics,mask=e.measure_image_qc(e._read_box_rgb(slide,box));assert np.array_equal(e.pack_support(mask),support['packbits'][i]);pixels.append(i)
        directory=p.assets/'perturbations'/p.code_identity[:16]/f"fold_{fold['fold']}"/patient;plan=read(directory/'PLAN.json');done=read(directory/'COMPLETE.json')
        assert receipt_valid(directory/'COMPLETE.json',done['inputs']);src=p.support(patient);labels,runner,d2=p.labels(fold['training_ids'],patient,True);base=src.rebuild(labels,'C6_independent_original')
        assert base.graph_hash==plan['original_graph_hash'];compare_features(load(directory/'states'/plan['baseline_state_id']/'features.pkl.gz'),base.base_features)
        windows=[w for w,ps in src.window_patches.items() if len(ps)];verified=[]
        for i in sorted({0,len(windows)//2,len(windows)-1}):independent_window(src,base,windows[i]);verified.append(windows[i])
        models={kind:final(p,fold['training_ids'],kind) for kind in ['CT','T']};clinical=p.table([patient]).iloc[0].to_dict();errors=[];n_states=0
        primary=plan['candidate'];keys=sorted({k for m in models.values() for k in m['state']['ap_keys']});check_counts(base,primary,keys)
        baseline={kind:forward(model,base.base_features,clinical) for kind,model in models.items()};replayed=[]
        for kind in ['tissue','relation']:
            states=sorted(s for s,v in plan['states'].items() if v['kind']==kind)
            if not states:continue
            sid=states[0];edited,restored=execute(base,plan['states'][sid]);saved=load(directory/'states'/sid/'features.pkl.gz');compare_features(saved,edited.base_features)
            check_counts(edited,primary,keys);assert restored['passed'];replayed.append(sid)
        for sid,digest in done['state_receipts'].items():
            folder=directory/'states'/sid;receipt=read(folder/'COMPLETE.json');assert sha(folder/'COMPLETE.json')==digest and receipt_valid(folder/'COMPLETE.json',receipt['inputs'])
            assert receipt['restore']['passed'] and receipt['restore']['real_restore'];measure=load(folder/'features.pkl.gz');n_states+=1
            for kind,model in models.items():
                oracle=forward(model,measure,clinical);reported=receipt['predictions'][kind]
                error=abs(oracle['eta']-reported['eta']);errors.append(error);assert np.isclose(oracle['eta'],reported['eta'],atol=1e-10,rtol=1e-10)
                risk=reported['risk730'] if reported['risk730'] is not None else np.nan;assert np.isclose(oracle['risk730'],risk,atol=1e-10,rtol=1e-10,equal_nan=True)
                with np.load(folder/f'ledger_{kind}.npz') as a:
                    total=0.
                    for bank in ['area','area_local','AP']:
                        if bank+'_before' not in a:continue
                        expected=(a[bank+'_after']-a[bank+'_before'])*a[bank+'_coef'];assert np.array_equal(expected,a[bank+'_contribution']);total+=float(expected.sum())
                    assert np.isclose(total,oracle['eta']-baseline[kind]['eta'],atol=1e-10,rtol=1e-10)
        result=dict(patient_id=patient,fold=fold['fold'],passed=True,raw_source_sha256_exact=True,pixel_mask_replays=pixels,independent_raster_windows=verified,
            original_critical_counts_exact=True,physical_replayed_states=replayed,all_saved_states_checked=n_states,all_state_receipts_and_artifacts_exact=True,
            independent_eta_max_abs_error=max(errors,default=0.),all_complete_ledgers_checked=True)
        write(root/'audit/acceptance'/f'{patient}.json',result);return result

def run(c):
    from pipeline import parallel
    from runtime import enter_cpu
    from release import verify_release
    enter_cpu(32);release=verify_release(c);root=Path(c['work_root']);assert read(root/'audit/STATISTICS_COMPLETE.json')['passed'];lock=read(root/'locks/ANALYSIS_LOCK.json')
    for path,digest in lock['clinical_source_files'].items():assert sha(path)==digest,'Clinical/metadata source content changed'
    assert sha(c['encoder_checkpoint'])==c['protocol']['pretrained_encoder']['sha256']
    scopes=[]
    for key,scope in lock['training_scopes'].items():
        path=Path(c['output_root'])/'training_scopes'/release['code_identity'][:16]/key/'dictionary';receipt=read(path/'COMPLETE.json')
        assert receipt_valid(path/'COMPLETE.json',receipt['inputs']) and receipt['scope']['training_ids']==scope['training_ids']
        table=pd.read_parquet(path/'training_local_assignments.parquet');assert sorted(table.patient_id.unique())==scope['training_ids']
        assert (table.groupby('patient_id').size()==50).all();assert np.allclose(table.groupby('patient_id').weight.sum(),1/len(scope['training_ids']),rtol=1e-12,atol=1e-12)
        for child in scope['children']:
            assert not set(child['training_ids'])&set(child['validation_ids'])
            assert set(child['training_ids'])|set(child['validation_ids'])==set(scope['training_ids'])
        scopes.append(dict(scope_id=key,n_training=len(scope['training_ids']),training_rows_exact=True,patient_weights_exact=True,heldout_used=False))
    tsv(root/'audit/ALL_TRAINING_SCOPES_ACCEPTANCE.tsv',scopes)
    tasks=[(c,fold,p) for fold in lock['outer_folds'] for p in fold['test_ids']];workers=min(16,c['protocol']['resources']['max_cpu_workers'])
    results=parallel(c,'independent_acceptance',tasks,patient_worker,workers)
    from inference import independent_bootstrap
    with np.load(root/'results/BOOTSTRAP_INDICES.npz') as a:indices=a['indices'];ids=a['patient_ids'].tolist();folds=a['folds']
    assert ids==lock['included_patient_ids']
    for row in indices:assert np.array_equal(folds[row],folds)
    vectors=read(root/'results/CI_PATIENT_VECTORS.json');ci=pd.read_csv(root/'results/CONFIDENCE_INTERVALS.tsv',sep='\t');assert len(vectors['vectors'])==len(ci)
    errors=[]
    for i,r in enumerate(vectors['vectors']):
        bounds=independent_bootstrap(np.array([np.nan if v is None else v for v in r['values']]),indices,r['confidence']);expected=ci.iloc[i][['lower','upper']].to_numpy(float)
        assert np.allclose(bounds,expected,atol=1e-10,rtol=1e-10,equal_nan=True)
        if np.isfinite(bounds).all():errors.append(float(abs(bounds-expected).max()))
    expected_patients=lock['included_patient_ids'];assert sorted(r['patient_id'] for r in results)==expected_patients
    result=dict(at=now(),passed=True,stage='C6',cohort=c['cohort'],all_required_stages_complete=True,patients=len(results),training_scopes=len(scopes),
        independently_checked_states=sum(r['all_saved_states_checked'] for r in results),independent_eta_max_abs_error=max(r['independent_eta_max_abs_error'] for r in results),
        independent_statistics_max_abs_error=max(errors,default=0.),formal_models=10,outer_folds=5,outer_repeats=1,
        shared_implementation_release_sha256=release['release_sha256'],analysis_lock_sha256=sha(root/'locks/ANALYSIS_LOCK.json'),model_lock_sha256=sha(root/'locks/MODEL_LOCK.json'),
        clinical_semantics_confirmed_only_to_source_documented_extent=True,raw_source_hashes_exact=True,historical_assets_written_by_this_run=False,
        positive_scientific_result_required=False,cohort_pooling=False,evaluated_cohorts=[c['cohort']],manuscript_modified=False,
        patient_receipts={r['patient_id']:sha(root/'audit/acceptance'/f'{r["patient_id"]}.json') for r in results})
    write(root/'FINAL_ACCEPTANCE.json',result);log('FINAL_ACCEPTANCE',passed=True,patients=len(results),states=result['independently_checked_states'])
