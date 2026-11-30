"""Final scope, OOF coverage, exact OFF and declared completion audit."""
from runtime import *
pin(32);protect()
from evaluate import e,np,pd

def main():
    d=e.load_data();registration=pd.read_csv(ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv',sep='\t').fillna('')
    expected=set(registration.model_id);assert len(expected)==89
    pred=pd.read_parquet(ROOT/'predictions/OOF_predictions.parquet')
    assert set(pred.model)==expected and len(pred)==89*345*6
    assert not pred.duplicated(['evaluation','repeat','fold','model','row_index']).any()
    manifest=read(ROOT/'features/raw_measurement_manifest.json')
    assert manifest['status']=='complete' and manifest['patients']==list(d.patients.index)
    assert len(manifest['receipts'])==345 and not manifest['failures'] and not manifest['CellViT_read']
    cumulative=pd.read_csv(ROOT/'results/cumulative_cindex.tsv',sep='\t')
    assert set(cumulative.model_id)==expected and (cumulative.patient_status=='complete').all() and (cumulative.source_status=='complete').all()
    curves=[f'survival_{i}' for i in range(12)];checks=0;off_checks=0;procedures=0;metadata_cache={}
    def generator_metadata(scope,block):
        key=scope,block
        if key not in metadata_cache:metadata_cache[key]=read(ROOT/'models/generators'/scope/block/'selection.json')
        return metadata_cache[key]
    for slot,spec in enumerate(d.splits):
        rows=np.asarray(spec['test']);training=set(spec['train']);name=e.original.folder(spec)
        group=pred[(pred.evaluation==spec['evaluation'])&(pred.repeat==spec['repeat'])&(pred.fold==spec['fold'])]
        for model in expected:
            q=group[group.model==model].set_index('row_index').loc[rows]
            assert len(q)==len(rows) and np.array_equal(q.patient_id,d.patients.index[rows])
            s=q[curves].to_numpy();assert np.isfinite(s).all() and s.min()>=0 and s.max()<=1 and np.all(np.diff(s,axis=1)<=1e-12)
            assert np.array_equal(q.risk_tau.to_numpy(),1-s[:,-1]);checks+=1
        for stage in ['PT1','PT2','PT3']:
            registered=registration[registration.stage==stage]
            receipt=read(ROOT/'predictions'/stage/name/'complete.json')
            assert receipt['status']=='complete' and set(receipt['models'])==set(registered.model_id) and not receipt['failures']
            for path in (ROOT/'models/procedures'/stage/name).glob('*/selection.json'):
                q=read(path);procedures+=1
                assert set(q['training_rows'])==training and np.array_equal(q['validation_rows'],rows)
                assert set(q['model_ids'])<=set(registered.model_id)
                for generator in q['generators']:
                    full=generator_metadata(generator['full_scope'],generator['block'])
                    assert set(full['training_rows'])==training and full['complete_algorithm_selection']
                    assert len(full['scores'])==6 and full['choice']['candidate_order']==['0.1','0.01']
                    held=[]
                    for child in generator['child_selections']:
                        child_meta=generator_metadata(child['scope'],generator['block']);child_train=set(child_meta['training_rows'])
                        assert child_train<training and child_train.isdisjoint(rows)
                        assert child_meta['complete_algorithm_selection'] and len(child_meta['scores'])==6
                        held.extend(training-child_train)
                    assert len(held)==len(training) and set(held)==training
                if q['main']['candidate']=='OFF':
                    model=next(m for m in q['model_ids'] if not m.endswith('_ON'))
                    ref=registered[registered.model_id==model].iloc[0].backbone_id
                    aa=group[group.model==model].set_index('row_index').loc[rows,curves].to_numpy()
                    bb=group[group.model==ref].set_index('row_index').loc[rows,curves].to_numpy()
                    assert np.allclose(aa,bb,rtol=0,atol=1e-8);off_checks+=1
    assert procedures==1260 and checks==2670
    repeats=pd.read_csv(ROOT/'results/repeat_cindex.tsv',sep='\t')
    assert len(repeats)==89*6
    for row in cumulative.itertuples():
        for ev,prefix in [('development','patient'),('source','source')]:
            rr=repeats[(repeats.model==row.model_id)&(repeats.evaluation==ev)]
            assert len(rr)==(5 if ev=='development' else 1)
            assert abs(rr.C.mean()-getattr(row,prefix+'_C'))<1e-12
    for stage in ['PT1','PT2','PT3']:
        assert set(read(ROOT/'results'/stage/'complete.json')['models'])==set(registration[registration.stage==stage].model_id)
    assert read(ROOT/'results/new_fusion_invariance.json')['status']=='passed'
    assert read(ROOT/'results/atlas/complete.json')['prediction_use'] is False
    status=read(ROOT/'FINAL_STATUS.json');assert status['status']=='complete' and not status['PT4_started'] and not status['formal_adoption']
    for path,value in read(ROOT/'protocol/training_source_binding.json')['sources'].items():assert sha(path)==value
    write(ROOT/'results/final_integrity_verification.json',dict(status='passed',models=89,new_procedures=84,
        OOF_rows=len(pred),model_outer_folds=checks,complete_procedure_fits=procedures,
        OFF_reference_checks=off_checks,complete_generator_scope_metadata=len(metadata_cache),
        original_cohort_and_splits=True,child_algorithm_reselection_scopes=True,source_bindings_unchanged=True,
        PT4_started=False,representation='developmental_shared_tissue_representation'))
    print('FINAL_INTEGRITY_PASSED',checks,procedures,off_checks,flush=True)

if __name__=='__main__':main()
