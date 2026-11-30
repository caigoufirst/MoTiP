"""Synthetic execution of the actual C4 persistence/response/statistics paths."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import io,tempfile,shutil,tarfile
import numpy as np
import pandas as pd
from common import write,read,sha,now,log
from graphs import Support,native,schema
from scopes import stack
from modeling import tissue_fit,tissue_eta,clinical_fit,clinical_eta,ap_state,ridge,LogBreslow,logH
from operators import factors
from identification import factor_scale
from matching import scale_fit

def run(c):
    native(c);rng=np.random.default_rng(74138);xy=np.array([(r,col) for r in range(9) for col in range(9)])
    masks=np.ones((81,224,224),bool);labels=(xy.sum(1)%2).astype(np.int32);pid='SYNTHETIC-HELDOUT';wsi='SYNTHETIC-SLIDE'
    frame=pd.DataFrame(dict(patch_id=[f'p{i:04d}' for i in range(81)],global_grid_row=xy[:,0],global_grid_column=xy[:,1],effective_support_pixels=masks.sum((1,2))))
    src=Support(pid,frame,lambda i:masks[i]);src.primitives();base=src.rebuild(labels,'integration_original');ds=schema()
    runner=np.where(labels==0,np.where(np.arange(81)%3,1,2),0).astype(np.int32);distance=np.full((81,20),100.);distance[np.arange(81),labels]=0.;distance[np.arange(81),runner]=1.+np.arange(81)*.1
    n=40;ids=[f'SYNTHETIC-TRAIN-{i:03d}' for i in range(n)];primary=dict(composition=(0,0,1),source_state=0,recipient_state=1)
    family=__import__('modeling').triangle_family((0,0,1),True);measurements=[]
    for i in range(n):
        m=dict(base.base_features);m['area']=base.base_features['area']*rng.uniform(.2,2,ds.nf);m['den']=np.bincount(ds.cg,weights=m['area'],minlength=ds.ng)
        for name in ['coverage','concentration']:m[name]=base.base_features[name]*rng.uniform(.1,1,ds.nf)
        m['valid']=base.base_features['valid']*rng.uniform(.1,1,ds.ng);m['type_counts']={key:int(rng.integers(1,60)) for _,key in family}
        m['state_area_pixels']=rng.integers(1,1000,20);m['same_state_P_pair_counts']=rng.integers(1,50,20);measurements.append(m)
    events=np.arange(n)%2==0;times=np.where(events,rng.uniform(30,650,n),rng.uniform(900,1800,n));y=np.array(list(zip(events,times)),dtype=[('event',bool),('time',float)])
    table=pd.DataFrame(dict(patient_id=ids,Age=rng.uniform(35,80,n),Gender=np.where(rng.random(n)<.5,'FEMALE','MALE'),Stage=np.where(rng.random(n)<.5,'I','II')))
    models={};features=stack(measurements);clinical=clinical_fit(table,y);st,x=ap_state(measurements,np.arange(n),[],[(0,0,1)],ids,primary=(0,0,1))
    for kind in ['CT','T']:
        tissue,eta=tissue_fit(features,np.arange(n),y,ids,4 if kind=='CT' else 2,.4 if kind=='CT' else None)
        if kind=='CT':
            eta=logH(clinical['baseline'],clinical_eta(clinical,table))+.3*logH(tissue['baseline'],eta)
            back=dict(kind=kind,clinical=clinical,tissue=tissue,coef=np.array([.3]),generator_mean=0.,generator_scale=1.,training_ids=ids,baseline=LogBreslow(eta,y))
        else:back=dict(kind=kind,tissue=tissue,training_ids=ids,baseline=tissue['baseline'])
        model=ridge(x,y,np.ones(x.shape[1]),1.,eta);model.update(kind=kind,state=st,backbone=back,baseline=back['baseline'],training_ids=ids,discovery={'triangles':{'primary':primary}});models[kind]=model
    training_edges={p:[dict(values=np.r_[rng.uniform(5,15,2),rng.uniform(0,15,6),rng.uniform(0,112),rng.uniform(0,.3,40)].tolist()) for _ in range(10)] for p in ids}
    cal=dict(primary=primary,factor_scale=factor_scale(measurements,ids,primary),match_scale=scale_fit(training_edges,ids))
    assert cal['factor_scale']['available']
    class Provider:
        def table(self,patients):return pd.DataFrame([dict(patient_id=p,Age=55.,Gender='FEMALE',Stage='II') for p in patients])
        def support(self,patient):assert patient==pid;return src
        def labels(self,ids,patient,full_distances=False):assert patient==pid;return labels.copy(),runner.copy(),distance.copy()
        def measurement(self,ids,patient):return base.base_features
    root=Path(c['work_root']);folder=root/'audit/synthetic_integration';folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='C4_',dir=folder) as temp:
        p=Provider();p.root=Path(temp);p.assets=p.root/'assets';p.code_identity='synthetic_integration_only';p.records={pid:{'slide_id':wsi}};p.c=dict(c,work_root=str(p.root),output_root=str(p.assets));p.assets.mkdir()
        write(p.root/'locks/ANALYSIS_LOCK.json',dict(synthetic_fixture=True,formal_training_authorized=False));fold=dict(fold=0,training_ids=ids,test_ids=[pid],scope_id='synthetic')
        from perturbations import patient
        with patch('perturbations.calibration',return_value=cal),patch('perturbations.final',side_effect=lambda p,ids,kind:models[kind]):
            result=patient(p,fold,pid);replay=patient(p,fold,pid);assert result['artifacts']==replay['artifacts']
        directory=p.assets/'perturbations'/p.code_identity[:16]/'fold_0'/pid
        from inference import area_endpoints,independent_bootstrap
        from endpoints import bootstrap_indices,paired_estimate
        paths=pd.read_parquet(directory/'AREA_PATHS.parquet');assert len(paths)==120
        seeds,patients=area_endpoints(paths);assert len(seeds)==96 and len(patients)==8
        physical=pd.read_parquet(directory/'PHYSICAL_RESPONSES.parquet');assert physical.ledger_eta.notna().all()
        assert (physical['error'].abs()<1e-10).all();assert (physical['kind']=='tissue').any()
        noisy=pd.read_parquet(directory/'IDENTIFICATION_PATIENT_SEEDS.parquet');assert set(noisy.sigma)=={0.,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,.001}
        assert set(noisy.method)>={'M-ID','W-ID','R-edge'}
        indices=bootstrap_indices(np.repeat([0,1],20));values=rng.normal(size=40);values[3]=np.nan
        for confidence in [.95,.975,.9875]:
            a=paired_estimate(values,indices,confidence);b=independent_bootstrap(values,indices,confidence);assert np.allclose([a['lower'],a['upper']],b,atol=1e-12,rtol=1e-12)
        # Execute the complete aggregation on this explicitly synthetic cohort.
        write(p.root/'locks/ANALYSIS_LOCK.json',dict(synthetic_fixture=True,included_patient_ids=[pid],outer_folds=[fold],shared_implementation_code_sha256=p.code_identity))
        write(p.root/'audit/PERTURBATIONS_COMPLETE.json',dict(passed=True,synthetic_fixture=True))
        clinical_table=table.copy();clinical_table['event']=events.astype(int);clinical_table['time']=times
        clinical_table=pd.concat([clinical_table,pd.DataFrame([dict(patient_id=pid,Age=55.,Gender='FEMALE',Stage='II',event=1,time=300.)])],ignore_index=True)
        clinical_table.to_csv(p.root/'audit/PATIENTS_FINAL.tsv',sep='\t',index=False)
        prediction_rows=[]
        for kind in ['CT','T']:
            r=read(directory/'states'/read(directory/'PLAN.json')['baseline_state_id']/'COMPLETE.json')['predictions'][kind]
            prediction_rows.append(dict(patient_id=pid,fold=0,model=kind,eta=r['eta'],risk730=r['risk730']))
        (p.root/'results').mkdir();pd.DataFrame(prediction_rows).to_csv(p.root/'results/OOF_PREDICTIONS.tsv',sep='\t',index=False)
        from inference import run as inference_run
        inference_run(p.c);stat=read(p.root/'audit/STATISTICS_COMPLETE.json');assert stat['passed'] and stat['confidence_intervals']>100
        summary=dict(passed=True,unique_states=result['unique_states'],conditional_probes=result['conditional_probes'],same_instance_status=result['same_instance_status'],noise_available=result['noise_available'],
            raw_physical_rows=len(physical),area_alias_rows=len(paths),noisy_patient_seed_rows=len(noisy),replay_receipts_exact=True,
            complete_C5_aggregation=True,independent_confidence_intervals=stat['confidence_intervals'])
        # Report-generation smoke test with explicit synthetic-only acceptance
        # inputs, confined to this disposable fixture directory.
        p.c['cohort']='SYNTHETIC_FIXTURE'
        write(p.root/'FINAL_ACCEPTANCE.json',dict(passed=True,synthetic_fixture=True,patients=1,
            independently_checked_states=result['unique_states'],training_scopes=0,independent_eta_max_abs_error=0.,
            independent_statistics_max_abs_error=0.,shared_implementation_release_sha256='synthetic_placeholder'))
        candidates=dict(triangles=dict(primary=primary,primary_status='available',selected=[(0,0,1)]),ap={'keys':[]})
        write(p.root/'locks/MODEL_LOCK.json',dict(synthetic_fixture=True,models=[dict(model='CT',fold=0,candidates=candidates,AP_lambda=1.)]))
        heldout=clinical_table[clinical_table.patient_id==pid].copy();heldout['exclusion_reasons']=''
        heldout.to_csv(p.root/'audit/PATIENTS_FINAL.tsv',sep='\t',index=False)
        heldout.to_csv(p.root/'audit/PATIENTS_ALL_WITH_EXCLUSIONS.tsv',sep='\t',index=False)
        pd.DataFrame([dict(patient_id=pid,slide_id=wsi)]).to_csv(p.root/'audit/SLIDE_MAPPING.tsv',sep='\t',index=False)
        for name in ['CLINICAL_SEMANTICS.json','C0_METADATA_SUMMARY.json']:write(p.root/'audit'/name,dict(synthetic_fixture=True))
        (p.root/'handoff').mkdir();archive=p.root/'handoff/SHARED_IMPLEMENTATION_RELEASE.tar.gz'
        with tarfile.open(archive,'w:gz'):pass
        archive.with_name(archive.name+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
        from report import run as report_run
        report_run(p.c);assert read(p.root/'DELIVERY_COMPLETE.json')['passed']
        rendered=(p.root/'RESULTS.html').read_text();assert '合成数据报告生成测试；不属于队列结果或正式验收' in rendered
        previews=folder/'report_previews';previews.mkdir(exist_ok=True)
        for path in (p.root/'figures').glob('*.png'):shutil.copyfile(path,previews/('SYNTHETIC_'+path.name))
        summary['synthetic_report_and_lightweight_handoff_generated']=True
        # Keep a compact, reviewable receipt and small expected-result tables.
        patients.to_parquet(folder/'expected_patient_endpoints.parquet',index=False);write(folder/'fixture_plan.json',read(directory/'PLAN.json'))
    checks=['actual_C4_driver_tissue_relation_four_states_full_ledgers_independent_forward_and_restore',
        'actual_512_replicate_fifteen_teacher_shared_noise_execution','atomic_artifact_resume_without_duplicate_queries',
        'four_arms_three_seeds_patient_endpoints_and_independent_paired_bootstrap',
        'synthetic_only_report_figures_and_lightweight_handoff']
    write(root/'audit/INTEGRATION_FIXTURES.json',dict(at=now(),passed=True,checks=checks,number=len(checks),summary=summary,source_sha256=sha(Path(__file__))))
    log('INTEGRATION_FIXTURES',passed=True,checks=len(checks),states=summary['unique_states'])
