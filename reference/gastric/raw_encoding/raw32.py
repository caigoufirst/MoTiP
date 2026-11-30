"""Actual raw image encoding using immutable historical reader/UNI2-h functions."""
from runlib import *
import time, resource, traceback

def main():
    import numpy as np, pandas as pd, openslide, torch
    sys=__import__('sys');sys.path.insert(0,str(ROUTE/'src'))
    from contextmotifsurv_v16.v16_1_single_patch import engineering as base
    lockpath=RUN/'locks/RAW32_NUMERIC_LOCK.json'
    assert lockpath.exists(),'save numeric lock before running encoder'
    lock=read(lockpath);plan=read(OPT/'results/RAW_IMAGE_CHAIN.json')
    cases=rows(OPT/'results/actual_cases.tsv');case=next(r for r in cases if r['patient_id']==plan['patient_id'])
    manifest=read(next(c['manifest'] for c in read(OPT/'locks/OPT1_ENGINEERING_LOCK.json')['cases'] if c['patient_id']==plan['patient_id']))
    checkpoint=Path(plan['checkpoint']);assert sha(checkpoint)==plan['expected_checkpoint_sha256']
    gpu=os.environ['V16_3P_GPU_UUID'];assert gpu in lock['allowed_UUIDs']
    mapping=pd.read_parquet(Path(manifest['feature_path']).parent/'feature_mapping.parquet').set_index('patch_id').loc[plan['patch_ids']].reset_index()
    support=pd.read_parquet(manifest['support_path']).set_index('patch_id')
    p=Path(case['wsi_path']);stat=p.stat();assert stat.st_size==int(case['wsi_bytes'])
    images=[];audit=[];started=time.monotonic()
    with openslide.OpenSlide(str(p)) as slide:
        for r in mapping.itertuples(index=False):
            box=base._core_box_from_manifest_row(r)
            rebuilt=base.physical_read_box(center_x_um=r.center_x_um,center_y_um=r.center_y_um,edge_um=112,mpp_x=r.native_mpp_x,mpp_y=r.native_mpp_y,dimensions=slide.dimensions)
            assert (box.x0,box.y0,box.width,box.height)==(rebuilt.x0,rebuilt.y0,rebuilt.width,rebuilt.height)
            image=base._read_box_rgb(slide,box);metrics,mask=base.measure_image_qc(image);reasons=base.core_qc_reasons(metrics)
            assert not reasons and int(mask.sum())==int(support.loc[r.patch_id,'effective_support_pixels'])
            images.append(image);audit.append(dict(patch_id=r.patch_id,feature_row=int(r.feature_row),x0=box.x0,y0=box.y0,width=box.width,height=box.height,physical_edge_um=112,target_mpp=.5,rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),support_pixels=int(mask.sum()),QC_pass=True))
    tsv(RUN/'results/RAW32_PATCH_READS.tsv',audit)
    log('RAW32_READ',patches=len(images));device,identity=base.configure_torch(gpu)
    load=time.monotonic();model=base.build_uni2(checkpoint,device);loadseconds=time.monotonic()-load
    a=base.infer_rgb_batch(model,images,device);np.save(RUN/'datasets/raw32_current.float32.npy',a,allow_pickle=False)
    log('RAW32_ENCODED',unique_patches=32,load_seconds=loadseconds)
    b=base.infer_rgb_batch(model,images,device);np.save(RUN/'datasets/raw32_replay.float32.npy',b,allow_pickle=False)
    x=base.normalize_core(a);np.save(RUN/'datasets/raw32_current_l2.float64.npy',x,allow_pickle=False)
    ix=mapping.feature_row.to_numpy(int);ref=np.asarray(np.load(Path(manifest['feature_path']).parent/'z112.float32.npy',mmap_mode='r')[ix]);refx=np.asarray(np.load(manifest['feature_path'],mmap_mode='r')[ix])
    rel=np.linalg.norm(a.astype(float)-ref,axis=1)/np.linalg.norm(ref,axis=1);maxerr=float(np.max(np.abs(a-ref)))
    conf=read(OPT/'protocol/CHANNEL_SOURCE_CONFIG.json');assets={k:np.load(ROUTE/v,allow_pickle=False) for k,v in conf['sources']['frozen_assets_relative_to_route'].items()}
    for k,v in conf['sources']['frozen_assets_relative_to_route'].items():assert sha(ROUTE/v)==conf['sources']['frozen_assets_sha256'][k]
    def project(x):
        z=((x-assets['mean'])/assets['std'])@assets['basis'].T
        centers=assets['centers'];d=np.einsum('ij,ij->i',z,z)[:,None]+np.einsum('ij,ij->i',centers,centers)[None,:]-2*z@centers.T;np.maximum(d,0,out=d)
        return z,np.argsort(d,axis=1,kind='stable')[:,:2]
    z,states=project(x);zr,refstates=project(refx)
    frozen=pd.read_parquet(manifest['assignment_path']).set_index('patch_id').loc[plan['patch_ids']]
    checks=dict(actual_raw_patch_reads_32=len(images)==32,same_batch_replay=bool(np.allclose(a,b,rtol=lock['same_batch_rtol'],atol=lock['same_batch_atol'])),raw_relative_L2=bool(np.all(rel<=lock['migration_raw_relative_L2_max'])),raw_max_abs=bool(maxerr<=lock['migration_raw_max_abs']),normalized_relative_L2=bool(np.all(np.linalg.norm(x-refx,axis=1)<=lock['migration_normalized_L2_max'])),native_states_exact=bool(np.array_equal(states[:,0],frozen.probe_state.to_numpy())),runner_up_exact=bool(np.array_equal(states[:,1],frozen.runner_up_state.to_numpy())),cached_projection_states_exact=bool(np.array_equal(states,refstates)))
    np.savez_compressed(RUN/'datasets/raw32_projection.npz',current=z,reference=zr,states=states,reference_states=refstates)
    result=dict(at=now(),passed=all(checks.values()),checks=checks,raw_relative_L2_max=float(rel.max()),raw_max_abs=maxerr,normalized_L2_max=float(np.linalg.norm(x-refx,axis=1).max()),projection_max_abs=float(np.max(abs(z-zr))),same_batch_bitwise_equal=bool(np.array_equal(a,b)),raw32_numeric_lock_sha256=sha(lockpath),actual_unique_raw_patches_encoded=32,replay_patch_encodings=32,encoder_calls=2,historical_original_batch_size=256,current_batch_size=32,historical_GPU='GPU-334c0856-1fdf-81db-5fc9-00028b8ae24d',current_GPU=gpu,precision='FP32, autocast=False, TF32=False; L2/scale/PCA=float64',model_sha256=sha(checkpoint),process_identity=identity,elapsed_seconds=time.monotonic()-started,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_GPU_bytes=torch.cuda.max_memory_allocated(device),scientific_nonzero_external_edits=0)
    js(RUN/'results/RAW32_ENCODING_ACCEPTANCE.json',result);log('RAW32_ACCEPTANCE',passed=result['passed'],checks=checks)

if __name__=='__main__':
    try:main()
    except Exception as e:
        js(RUN/'results/RAW32_FAILURE.json',dict(at=now(),error=repr(e),traceback=traceback.format_exc()));raise
