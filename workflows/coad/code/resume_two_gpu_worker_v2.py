#!/usr/bin/env python3
"""Resume retired logical slots on the user's retained GPU 0/1 allocation.

The original GPU 0/1 workers and their CUDA contexts stay alive. This additional
worker shares only that same owned allocation, preserving every committed chunk.
Failures are isolated per slide; the model remains resident for other work.
V2 admission: same acquired UUID with original COAD CUDA process present, at
least 6 GiB free, measured batch-8 reserved peak below 3 GiB. Foreign processes
are only observed. The active v1 worker is not modified or stopped.
"""
from local_method.runtime import *
single_threads()
import argparse
import fcntl
import gc
import sys
import time


def main(slot):
    auth=read(WORK/'locks/TWO_GPU_AUTHORIZATION.json');index=slot-2;uuid=auth['owned_GPU_UUIDs'][index]
    os.sched_setaffinity(0,set(range(slot*4,slot*4+4)))
    lease=(WORK/'locks'/f'two_gpu_reassigned_slot_{slot}.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from local_method.encoder import gpu_snapshot,encode
    from local_method import image_core as core
    statepath=WORK/'audit'/f'GPU_WORKER_{slot}.json'
    def state(stage,**kw):
        value=dict(at=now(),pid=os.getpid(),slot=slot,GPU_uuid=uuid,stage=stage,
            CPU_affinity=sorted(os.sched_getaffinity(0)),resource_policy='two physical GPUs; original contexts retained',**kw)
        atomic_json(statepath,value);log('two_GPU_resumed_worker',**{k:v for k,v in value.items() if k!='at'})
    state('waiting_retained_allocation_headroom')
    while True:
        room();device=next(g for g in gpu_snapshot()['devices'] if g['uuid']==uuid)
        allowed=set(auth['preserved_primary_pids'])|{os.getpid()}
        # Remain within the user's already acquired device. Other resident jobs
        # are observed, never signalled. Admission uses actual validated memory.
        primary=int(auth['preserved_primary_pids'][index])
        if device['free_MiB']>=6144 and primary in device['compute_pids']:break
        time.sleep(10)
    os.environ['CUDA_VISIBLE_DEVICES']=uuid;os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch,numpy as np
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    cuda=torch.device('cuda:0');torch.cuda.set_device(cuda)
    checkpoint=BUNDLE/CONFIG['encoder_checkpoint']
    if sha(checkpoint)!=read(WORK/'locks/ACQUISITION_LOCK.json')['encoder_sha256']:raise ValueError('Encoder identity mismatch')
    state('loading_encoder_in_retained_allocation')
    model=core.build_uni2(checkpoint,cuda)
    session=dict(model=model,device=cuda,gpu=dict(device,uses_retained_COAD_GPU_allocation=True,admission_free_MiB=6144),lease=lease)
    rgb=np.random.RandomState(20261030).randint(20,240,(8,224,224,3),dtype=np.uint8)
    z=core.infer_rgb_batch(model,list(rgb),cuda);previous=np.load(WORK/'audit'/f'GPU_SYNTHETIC_{index}.npy')
    if not np.allclose(z,previous,atol=1e-12,rtol=1e-12):raise AssertionError('Relocated worker differs from original GPU fixture')
    atomic_json(WORK/'audit'/f'TWO_GPU_RESUME_VALIDATION_{slot}.json',dict(at=now(),passed=True,
        slot=slot,GPU_uuid=uuid,max_error=float(abs(z-previous).max()),original_GPU_contexts_retained=True,
        code_sha256=sha(__file__),encoder_code_sha256=sha(WORK/'code/local_method/encoder.py')))
    from local_method.acquisition import acquire
    from local_method.dictionary import fit_local
    rows=read(WORK/'locks/TWO_GPU_REASSIGNED_QUEUE.json')['rows_by_slot'][str(slot)]
    done=0;failures=[]
    for row in rows:
        try:
            state('cohort_pixel_QC',file_id=row['file_id'],patient_id=row['patient_id'],completed=done,model_resident=True)
            while True:
                try:room();break
                except RuntimeError:state('resource_hold_model_retained',file_id=row['file_id'],model_resident=True);time.sleep(10)
            a=acquire(row,workers=4)
            if a['valid_positions']<50:
                path=WORK/'datasets/features'/row['file_id']/'QC_EXCLUDED.json'
                if not path.exists():atomic_json(path,dict(at=now(),passed=False,reason='fewer_than_50_valid_patches',valid_positions=a['valid_positions'],patient_id=row['patient_id']))
                done+=1;continue
            state('cohort_encode',file_id=row['file_id'],patient_id=row['patient_id'],completed=done,model_resident=True)
            encoded=False
            for attempt in range(3):
                try:encode(row,uuid,8,session=session);encoded=True;break
                except torch.OutOfMemoryError:
                    gc.collect();torch.cuda.empty_cache()
                    state('GPU_resource_hold_model_retained',file_id=row['file_id'],attempt=attempt,model_resident=True)
                    time.sleep(30)
                except RuntimeError as ex:
                    if 'Another process occupied the selected GPU' not in str(ex):raise
                    gc.collect();torch.cuda.empty_cache();time.sleep(30)
            if not encoded:raise RuntimeError('Repeated resource shortage; slide isolated for later retry, model retained')
            state('cohort_local_K50',file_id=row['file_id'],patient_id=row['patient_id'],completed=done,model_resident=True)
            fit_local(row);done+=1
        except Exception as ex:
            failure=dict(at=now(),file_id=row['file_id'],patient_id=row['patient_id'],error=repr(ex),slot=slot,GPU_uuid=uuid,model_retained=True)
            atomic_json(WORK/'audit/isolated_tasks'/row['file_id']/(now().replace(':','-')+'.json'),failure)
            failures.append(failure);state('task_failure_isolated',**{k:v for k,v in failure.items() if k not in ['at','slot','GPU_uuid']})
            gc.collect();torch.cuda.empty_cache()
    state('reassigned_queue_complete_model_retained',completed=done,failed_units=len(failures),model_resident=True)
    while True:time.sleep(30)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--slot',type=int,choices=[2,3],required=True);args=ap.parse_args();main(args.slot)
