"""Resident frozen UNI2-h workers, explicit new-image input and atomic batch cursors."""
from runlib import *
import time, threading, concurrent.futures as cf, resource, traceback

def run(gpu_slot,scope='engineering10'):
    import sys
    sys.path.insert(0,str(ROUTE/'src'))
    import numpy as np,pandas as pd,openslide,torch,pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    from contextmotifsurv_v16.v16_1_single_patch import engineering as base
    assert read(RUN/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json')['raw_embedding_difference_is_blocking']==False
    allrows=rows(RUN/'locks/ENGINEERING_10.tsv') if scope=='engineering10' else rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv')
    assigned=[r for i,r in enumerate(allrows) if i%2==gpu_slot];uuid=read(PLAN/'CONFIG.json')['GPU_initial_candidate_UUIDs'][gpu_slot]
    assert os.environ['V16_3P_GPU_UUID']==uuid
    cpus=list(range(0,6)) if gpu_slot==0 else list(range(12,18));os.sched_setaffinity(0,set(cpus))
    device,identity=base.configure_torch(uuid);checkpoint=Path(read(OPT/'results/RAW_IMAGE_CHAIN.json')['checkpoint']);assert sha(checkpoint)==base.CHECKPOINT_SHA256
    model=base.build_uni2(checkpoint,device);ext=RUN/'external_runtime';completed=[];start=time.monotonic()
    while assigned:
        ready=[]
        for r in assigned:
            dest=ext/'datasets/inputs'/r['patient_id'];receipt=dest/'ENCODING_COMPLETE.json'
            if receipt.exists():
                d=read(receipt);assert d['source_sha256']==read(RUN/'source_hashes'/(r['patient_id']+'.json'))['sha256'];completed.append(r['patient_id']);continue
            qc=RUN/'datasets/engineering_pixel_QC'/r['patient_id']
            if (qc/'COMPLETE.json').exists():ready.append((r,qc,dest))
            elif scope!='engineering10' and (RUN/'results/COHORT_PIXEL_QC_COMPLETE.json').exists():
                dest.mkdir(parents=True,exist_ok=True)
                js(dest/'ENCODING_BLOCKED.json',dict(at=now(),patient_id=r['patient_id'],reason='no_accepted_pixel_QC_after_all_source_tasks_terminal',failure_checkpoint=str(RUN/'checkpoints'/('QC_FAILURE_'+r['patient_id']+'.json')),not_zero_effect=True))
                completed.append(r['patient_id'])
        assigned=[r for r in assigned if r['patient_id'] not in completed]
        if not ready:
            if not assigned:break
            time.sleep(5);continue
        for r,qc,dest in ready:
            patient=r['patient_id'];dest.mkdir(parents=True,exist_ok=True);p=Path(r['wsi_path']);st=p.stat();assert (st.st_size,st.st_mtime_ns)==(int(r['size_bytes']),int(r['mtime_ns']))
            qcdata=read(qc/'COMPLETE.json');assert qcdata['passed'];m=pd.read_parquet(qc/'valid_patch_support.parquet').reset_index(drop=True);assert not m.patch_id.duplicated().any();n=len(m)
            if n<50:
                js(dest/'ENCODING_NOT_QUALIFIED.json',dict(at=now(),patient_id=patient,reason='fewer_than50_valid_cores',valid_cores=n));completed.append(patient);continue
            m['feature_row']=np.arange(n);m['center_x_level0_px']=m.center_x_um/float(r['mpp_x']);m['center_y_level0_px']=m.center_y_um/float(r['mpp_y']);m['effective_valid_tissue_area_um2']=m.effective_support_pixels*.25;m['grid_version']='v16_global_origin_0um_half_open_core112_target0p5_v1';m['representation_version']='uni2h_core112_l2_single_patch_v1';m['raw_support_pixels_0p5um']=m.support_pixels
            m.to_parquet(dest/'feature_mapping.parquet',index=False,compression='zstd')
            local=threading.local();handles=[];mutex=threading.Lock()
            def decode(row):
                if not hasattr(local,'slide'):
                    local.slide=openslide.OpenSlide(str(p))
                    with mutex:handles.append(local.slide)
                return base._read_box_rgb(local.slide,base._core_box_from_manifest_row(row))
            path=dest/'z112.float32.npy';cursor=dest/'ENCODER_CURSOR.json';begin=0
            if cursor.exists():
                c=read(cursor);assert c['gpu_uuid']==uuid and c['source_sha256']==qcdata['patient_source_sha256'];begin=c['rows_committed'];raw=np.load(path,mmap_mode='r+')
                assert raw.shape==(n,1536)
                for part in c['chunks']:assert hashlib.sha256(np.ascontiguousarray(raw[part['begin']:part['end']]).tobytes()).hexdigest()==part['sha256']
                chunks=c['chunks']
            else:raw=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,1536));chunks=[]
            began=time.monotonic();log('EXTERNAL_ENCODING_START',patient_id=patient,valid_cores=n,gpu_uuid=uuid,start_row=begin)
            try:
                with cf.ThreadPoolExecutor(max_workers=4) as pool:
                    for lo in range(begin,n,256):
                        hi=min(lo+256,n);images=list(pool.map(decode,m.iloc[lo:hi].itertuples(index=False)));out=base.infer_rgb_batch(model,images,device);raw[lo:hi]=out;raw.flush();chunks.append(dict(begin=lo,end=hi,sha256=hashlib.sha256(out.tobytes()).hexdigest()))
                        js(cursor,dict(at=now(),patient_id=patient,gpu_uuid=uuid,source_sha256=qcdata['patient_source_sha256'],rows_committed=hi,rows_total=n,chunks=chunks))
                        if lo%2048==0:log('EXTERNAL_ENCODING_PROGRESS',patient_id=patient,done=hi,total=n)
                    count=min(256,n);images=list(pool.map(decode,m.iloc[:count].itertuples(index=False)));repeated=base.infer_rgb_batch(model,images,device)
                    assert np.allclose(np.asarray(raw[:count]),repeated,rtol=1e-12,atol=1e-12),'new external same-batch encoder replay failed'
                x=np.lib.format.open_memmap(dest/'x112_l2.float64.npy',mode='w+',dtype=np.float64,shape=(n,1536))
                for lo in range(0,n,256):x[lo:lo+256]=base.normalize_core(np.asarray(raw[lo:lo+256]))
                x.flush();st2=p.stat();assert (st.st_size,st.st_mtime_ns)==(st2.st_size,st2.st_mtime_ns)
                js(dest/'ENCODING_COMPLETE.json',dict(at=now(),patient_id=patient,wsi_id=p.stem,source_sha256=qcdata['patient_source_sha256'],rows=n,feature_path=str(dest/'x112_l2.float64.npy'),mapping_path=str(dest/'feature_mapping.parquet'),pixel_QC_path=str(qc),GPU_UUID=uuid,batch_size=256,precision='original FP32 no autocast/TF32',current_same_batch_replay_exact=bool(np.array_equal(raw[:count],repeated)),current_same_batch_replay_tolerance_passed=True,raw_migration_amendment_sha256=sha(RUN/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json'),original_patch_encoder_rows=n,replay_patch_encoder_rows=count,elapsed_seconds=time.monotonic()-began,peak_GPU_bytes=torch.cuda.max_memory_allocated(device),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,sha256={name:sha(dest/name) for name in ['feature_mapping.parquet','z112.float32.npy','x112_l2.float64.npy']},no_historical_lookup=True))
                completed.append(patient);log('EXTERNAL_ENCODING_COMPLETE',patient_id=patient,valid_cores=n,seconds=time.monotonic()-began)
            finally:
                for handle in handles:handle.close()
        assigned=[r for r in assigned if r['patient_id'] not in completed]
    js(RUN/'checkpoints'/('ENCODER_'+scope+'_GPU'+str(gpu_slot)+'.json'),dict(at=now(),completed=completed,passed=True,scope=scope,seconds=time.monotonic()-start,gpu_identity=identity))
if __name__=='__main__':run(int(__import__('sys').argv[1]))
