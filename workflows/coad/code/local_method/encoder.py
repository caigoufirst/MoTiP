"""Frozen FP32 UNI2-h encoding, complete batches, atomic chunk resume."""
from .runtime import *
single_threads()
from concurrent.futures import ThreadPoolExecutor
import fcntl
import resource
import subprocess
import sys
import threading
import time
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from . import image_core as core


class GPUResourceBusy(RuntimeError):
    """Transient resource wait; the controller may retry without changing science."""


def gpu_snapshot():
    result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
    if result.returncode:raise RuntimeError('Host GPU status inaccessible; launch with authorized host device access: '+result.stderr.strip())
    rows=[]
    for line in result.stdout.strip().splitlines():
        i,uuid,name,used,free,total,util=[v.strip() for v in line.split(',')]
        rows.append(dict(index=int(i),uuid=uuid,name=name,used_MiB=int(used),free_MiB=int(free),total_MiB=int(total),utilization=int(util)))
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=20)
    occupied={}
    for line in processes.stdout.splitlines():
        if ',' in line:
            uuid,pid=[x.strip() for x in line.split(',')]
            occupied.setdefault(uuid,[]).append(int(pid))
    for r in rows:
        r['compute_pids']=occupied.get(r['uuid'],[])
        r['idle']=not r['compute_pids'] and r['used_MiB']<512 and r['utilization']<=5
    if not rows:raise RuntimeError('GPU inventory is empty')
    return dict(at=now(),devices=rows,policy='no other compute process; memory <512 MiB; utilization <=5 percent')


def idle_gpus():
    snapshot=gpu_snapshot()
    with (WORK/'locks/GPU_STATUS.lock').open('a') as status_lock:
        fcntl.flock(status_lock,fcntl.LOCK_EX)
        atomic_json(WORK/'audit/GPU_LATEST.json',snapshot)
    return [r for r in snapshot['devices'] if r['idle']]


class Loader:
    def __init__(self,path):
        self.path=path;self.local=threading.local();self.handles=[];self.lock=threading.Lock()
        self.pool=ThreadPoolExecutor(max_workers=4)
    def image(self,row):
        import openslide
        if not hasattr(self.local,'slide'):
            self.local.slide=openslide.OpenSlide(str(self.path))
            with self.lock:self.handles.append(self.local.slide)
        return core._read_box_rgb(self.local.slide,core._core_box_from_manifest_row(row))
    def batch(self,frame):return list(self.pool.map(self.image,frame.itertuples(index=False)))
    def close(self):
        self.pool.shutdown(wait=True)
        for s in self.handles:s.close()


def encode(row,gpu_uuid=None,batch=8,session=None):
    try:
        return _encode(row,gpu_uuid,batch,session)
    except Exception as ex:
        torch_module=sys.modules.get('torch')
        if torch_module is None or not isinstance(ex,torch_module.OutOfMemoryError):raise
        selected=os.environ.get('CUDA_VISIBLE_DEVICES')
        try:snapshot=gpu_snapshot()
        except Exception:raise ex
        competing=[g for g in snapshot['devices'] if g['uuid']==selected and
                   any(pid!=os.getpid() for pid in g['compute_pids'])]
        if not competing:raise
        atomic_json(WORK/'datasets/features'/row['file_id']/'RESOURCE_RACE.json',dict(
            at=now(),passed=False,reason='CUDA_OOM_with_competing_process_on_selected_GPU',
            error=str(ex),selected_GPU=selected,snapshot=snapshot,
            action='exit_process_and_retry_after_GPU_idle',batch_unchanged=batch))
        raise GPUResourceBusy('Another process occupied the selected GPU during encoding; CUDA process exits before retry') from ex


def open_session(gpu_uuid):
    room()
    candidates=[g for g in idle_gpus() if g['uuid']==gpu_uuid]
    if not candidates:raise GPUResourceBusy('Requested GPU is no longer idle')
    gpu=candidates[0];lease=(WORK/'locks'/('gpu_'+gpu_uuid+'.lock')).open('a')
    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as ex:raise GPUResourceBusy('GPU lease is held') from ex
    if gpu_uuid not in {g['uuid'] for g in idle_gpus()}:raise GPUResourceBusy('GPU became occupied before launch')
    os.environ['CUDA_VISIBLE_DEVICES']=gpu_uuid;os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    checkpoint=BUNDLE/CONFIG['encoder_checkpoint']
    if sha(checkpoint)!=read(WORK/'locks/ACQUISITION_LOCK.json')['encoder_sha256']:raise ValueError('Encoder checkpoint identity mismatch')
    model=core.build_uni2(checkpoint,device)
    return dict(gpu=gpu,lease=lease,device=device,model=model)


def _encode(row,gpu_uuid=None,batch=8,session=None):
    room()
    if batch<1:raise ValueError('Positive batch required')
    acq=WORK/'datasets/acquisition'/row['file_id'];a=read(acq/'COMPLETE.json')
    if not a['passed'] or not reusable(acq/'COMPLETE.json',a['input']):raise ValueError('Acquisition receipt invalid')
    if a['valid_positions']<50:raise ValueError('Fewer than 50 valid patches, local dictionary infeasible')
    checkpoint=BUNDLE/CONFIG['encoder_checkpoint'];expected=read(WORK/'locks/ACQUISITION_LOCK.json')['encoder_sha256']
    # The sealed bundle verification already hashes the encoder. Recheck once per encoder process.
    if sha(checkpoint)!=expected:raise ValueError('Encoder identity mismatch')
    dest=WORK/'datasets/features'/row['file_id'];dest.mkdir(parents=True,exist_ok=True)
    identity=dict(acquisition_receipt_sha256=sha(acq/'COMPLETE.json'),encoder_checkpoint_sha256=expected,
        image_core_sha256=sha(core.__file__),encoder_code_sha256=sha(__file__),batch_size=batch,
        environment_lock_sha256=sha(WORK/'env/local_training/uv.lock'),FP32=True,TF32=False,AMP=False)
    if reusable(dest/'COMPLETE.json',identity):return read(dest/'COMPLETE.json')
    persistent=session is not None
    candidates=[session['gpu']] if persistent else idle_gpus()
    if gpu_uuid:candidates=[g for g in candidates if g['uuid']==gpu_uuid]
    if not candidates:
        atomic_json(dest/'RESOURCE_WAIT.json',dict(at=now(),reason='no_unoccupied_GPU',passed=False,input=identity,other_jobs_untouched=True))
        raise GPUResourceBusy('No unoccupied GPU satisfies the protocol; checkpoint saved without allocating a CUDA context')
    gpu=candidates[0]
    if session is None:
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
        session=open_session(gpu['uuid'])
    import torch
    device=session['device'];model=session['model'];lease=session['lease']
    torch.cuda.reset_peak_memory_stats(device)
    started=time.monotonic()
    frame=pd.read_parquet(acq/'valid_patch_manifest.parquet').sort_values('feature_row',kind='stable').reset_index(drop=True)
    assert frame.feature_row.tolist()==list(range(len(frame)))
    chunk=batch*32;chunks=dest/'chunks';chunks.mkdir(exist_ok=True);loader=Loader(row['path']);produced=0;reused=0
    try:
        for start in range(0,len(frame),chunk):
            room();stop=min(start+chunk,len(frame));inp=dict(identity,start=start,stop=stop)
            stem=f'{start:08d}_{stop:08d}';p=chunks/(stem+'.npy');r=chunks/(stem+'.json')
            if reusable(r,inp):reused+=stop-start;continue
            result=[]
            for begin in range(start,stop,batch):
                ff=frame.iloc[begin:min(begin+batch,stop)]
                result.append(core.infer_rgb_batch(model,loader.batch(ff),device))
            result=np.concatenate(result);tmp=p.with_name(p.name+'.pending')
            with tmp.open('wb') as f:np.save(f,result,allow_pickle=False);f.flush();os.fsync(f.fileno())
            os.replace(tmp,p);atomic_json(r,dict(passed=True,input=inp,artifacts=[artifact(p)],at=now(),gpu_uuid=gpu['uuid']))
            produced+=stop-start;log('encoding_progress',patient_id=row['patient_id'],done=stop,total=len(frame),reused=reused,seconds=time.monotonic()-started)
    finally:loader.close()
    rawpath=dest/'z112.float32.npy';raw=np.lib.format.open_memmap(rawpath,mode='w+',dtype=np.float32,shape=(len(frame),1536))
    for start in range(0,len(frame),chunk):
        stop=min(start+chunk,len(frame));raw[start:stop]=np.load(chunks/f'{start:08d}_{stop:08d}.npy',allow_pickle=False)
    raw.flush()
    # Independent re-open and repeat two complete original-sized batches.
    replay_indices=list(range(min(2*batch,len(frame))))
    second=Loader(row['path']);repeat=[]
    try:
        for start in range(0,len(replay_indices),batch):repeat.append(core.infer_rgb_batch(model,second.batch(frame.iloc[start:start+batch]),device))
    finally:second.close()
    repeat=np.concatenate(repeat);original=np.asarray(raw[:len(repeat)])
    maximum=float(abs(original-repeat).max())
    if not np.allclose(original,repeat,rtol=1e-12,atol=1e-12):raise RuntimeError('Encoder independent replay failed: '+str(maximum))
    normalized=core.normalize_core(raw);normpath=dest/'x112_l2.float64.npy';np.save(normpath,normalized,allow_pickle=False)
    mapping=dest/'feature_mapping.parquet';frame.to_parquet(mapping,index=False,compression='zstd')
    replay=dest/'encoder_replay.json';atomic_json(replay,dict(passed=True,patch_ids=frame.patch_id.iloc[:len(repeat)].tolist(),batch_size=batch,
        max_abs_error=maximum,bitwise_equal=bool(np.array_equal(original,repeat)),original_array_sha256=array_sha(original),repeat_array_sha256=array_sha(repeat),independent_OpenSlide_reopen=True))
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in [rawpath,normpath,mapping,replay]],at=now(),
        patient_id=row['patient_id'],valid_patches=len(frame),new_encoded_patches=produced,reused_patches=reused,
        distinct_rows=core.exact_distinct_rows(normalized),elapsed_seconds=time.monotonic()-started,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,gpu=gpu,torch_version=torch.__version__,cuda_version=torch.version.cuda,
        numerical_precision='FP32 frozen UNI2-h; deterministic algorithms; TF32 and AMP disabled')
    atomic_json(dest/'COMPLETE.json',result)
    if not persistent:
        session.clear();del model;torch.cuda.empty_cache();lease.close()
    return result
