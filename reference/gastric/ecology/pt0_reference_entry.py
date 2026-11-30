from runtime import *
pin(112);protect()
import traceback
try:
    from evaluate import references,e,f,np,pd
    print('Loading original tissue inputs',flush=True);d=e.load_data()
    registration=read(OLD/'protocol/registration.json')
    assert d.splits==registration['splits'] and d.patients.index.tolist()==registration['patients']
    assert len(d.y)==345 and int(d.y['event'].sum())==134
    plan=read(ROOT/'protocol/v16_pure_tissue_ecology_20261008.plan.json')
    cohort=d.patients.copy();cohort['row_index']=np.arange(len(d.y));cohort['source_id']=d.sites
    cohort.to_csv(ROOT/'inputs/cohort.tsv',sep='\t',index=True)
    write(ROOT/'inputs/scope_index.json',dict(outer=d.splits,original_registration=str(OLD/'protocol/registration.json'),
        deeper_scope_rule='original patient-stratified 3; exclude all ancestral heldout patients/sources'))
    write(ROOT/'protocol/resolved_registration.json',dict(plan=plan,activated_stages=['PT0','PT1','PT2','PT3'],PT4=False,
        patients=registration['patients'],events=134,splits=d.splits,backbone_candidates=f.ORIGINAL,
        data_root=str(DATA_ROOT),logical_root=str(ROOT),data1_free_bytes=shutil.disk_usage(DATA_ROOT).free,
        user_storage_threshold_bytes=75*1024**3,storage_fallback='/home/yixuandai/pure_tissue_ecology_20261008',
        GPU=0,initial_workers=2,max_workers=8,initial_cores=[112,113],library_threads=1,
        sources=registration['sources'],allowed_image_inputs=plan['scope']['allowed_image_inputs'],
        developmental_label='developmental_shared_tissue_representation',formal_adoption=False,strict_validation=False))
    print('Reference predictions',flush=True);references(d)
    print('PT0 reference metrics passed',flush=True)
except BaseException:
    write(ROOT/'logs/pt0_reference_failure.json',dict(error=traceback.format_exc()))
    raise
