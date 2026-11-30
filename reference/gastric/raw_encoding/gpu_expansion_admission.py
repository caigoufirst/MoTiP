"""Two newly idle GPUs: genuine image replay only, no new unique input patches."""
from runlib import *
import sys,time,threading,concurrent.futures as cf,resource

def main(slot):
    import numpy as np,pandas as pd,openslide,torch
    sys.path.insert(0,str(ROUTE/'src'))
    from contextmotifsurv_v16.v16_1_single_patch import engineering as base
    config=read(RUN/'locks/GPU_EXPANSION_CONFIG.json');item=config['slots'][slot];uuid=item['uuid'];assert os.environ['V16_3P_GPU_UUID']==uuid
    os.sched_setaffinity(0,set(item['admission_cpus']));device,identity=base.configure_torch(uuid)
    chain=read(OPT/'results/RAW_IMAGE_CHAIN.json');checkpoint=Path(chain['checkpoint']);assert sha(checkpoint)==base.CHECKPOINT_SHA256
    model=base.build_uni2(checkpoint,device);root=RUN/'datasets/GPU_EXPANSION_ADMISSION'/uuid;root.mkdir(parents=True,exist_ok=True);calls=[]
    manifest=read(next(c['manifest'] for c in read(OPT/'locks/OPT1_ENGINEERING_LOCK.json')['cases'] if c['patient_id']==chain['patient_id']))
    case=next(r for r in rows(OPT/'results/actual_cases.tsv') if r['patient_id']==chain['patient_id']);mapping=pd.read_parquet(Path(manifest['feature_path']).parent/'feature_mapping.parquet').set_index('patch_id').loc[chain['patch_ids']]
    reference_RGB={r['patch_id']:r['rgb_sha256'] for r in rows(RUN/'results/RAW32_PATCH_READS.tsv')};images=[]
    with openslide.OpenSlide(case['wsi_path']) as slide:
        for row in mapping.reset_index().itertuples(index=False):
            image=base._read_box_rgb(slide,base._core_box_from_manifest_row(row));assert hashlib.sha256(image.tobytes()).hexdigest()==reference_RGB[row.patch_id];images.append(image)
    a=base.infer_rgb_batch(model,images,device);calls.append(dict(purpose='historical32',rows=32))
    b=base.infer_rgb_batch(model,images,device);calls.append(dict(purpose='historical32_repeat',rows=32));reference=np.load(RUN/'datasets/raw32_current.float32.npy')
    assert np.array_equal(a,b) and np.array_equal(a,reference),'New GPU must reproduce the already admitted current encoder'
    np.save(root/'historical32.float32.npy',a,allow_pickle=False)
    checks=[]
    for r in rows(RUN/'locks/ENGINEERING_10.tsv'):
        patient=r['patient_id'];folder=RUN/'external_runtime/datasets/inputs'/patient;m=pd.read_parquet(folder/'feature_mapping.parquet').iloc[:256];reference=np.load(folder/'z112.float32.npy',mmap_mode='r')[:len(m)]
        local=threading.local();handles=[];mutex=threading.Lock()
        def decode(row):
            if not hasattr(local,'slide'):
                local.slide=openslide.OpenSlide(r['wsi_path'])
                with mutex:handles.append(local.slide)
            return base._read_box_rgb(local.slide,base._core_box_from_manifest_row(row))
        try:
            with cf.ThreadPoolExecutor(max_workers=2) as pool:images=list(pool.map(decode,m.itertuples(index=False)))
            output=base.infer_rgb_batch(model,images,device);calls.append(dict(purpose='engineering10_existing_batch',patient_id=patient,rows=len(m)));assert np.array_equal(output,reference),(patient,'GPU current numerical identity')
            np.save(root/(patient+'.float32.npy'),output,allow_pickle=False);checks.append(dict(patient_id=patient,rows=len(m),bitwise_current_reference_equal=True))
        finally:
            for handle in handles:handle.close()
    js(RUN/'results'/('GPU_EXPANSION_ADMISSION_'+str(slot)+'.json'),dict(at=now(),passed=True,uuid=uuid,process_identity=identity,historical32_current_and_repeat_bitwise=True,engineering10=checks,unique_new_historical_patches=0,unique_new_external_patches=0,encoder_calls=len(calls),internal_encoder_rows=sum(r['rows'] for r in calls),calls=calls,source_model_sha256=base.CHECKPOINT_SHA256,precision_changed=False,scientific_nonzero_graphs=0,new_survival_forwards=0,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    log('GPU_EXPANSION_ADMITTED',uuid=uuid,engineering_cases=len(checks),calls=len(calls))

if __name__=='__main__':main(int(sys.argv[1]))
