"""Reference full-grid pixel QC with bounded processes and hashed chunk recovery."""
from .runtime import *
single_threads()
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import resource
import time
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from . import image_core as core

_SLIDE=None


def worker_init(path,cpus):
    global _SLIDE
    single_threads()
    os.sched_setaffinity(0,set(cpus))
    import openslide
    _SLIDE=openslide.OpenSlide(str(path))


def measure(task):
    index,row,column,mx,my,dimensions=task
    cx,cy=(column+.5)*112,(row+.5)*112
    box=core.physical_read_box(center_x_um=cx,center_y_um=cy,edge_um=112,mpp_x=mx,mpp_y=my,dimensions=dimensions)
    metrics=None;packed=np.zeros((224,28),np.uint8);error=None
    if box.in_bounds:
        try:
            rgb=core._read_box_rgb(_SLIDE,box)
            metrics,mask=core.measure_image_qc(rgb)
            packed=core.pack_support(mask)
        except Exception as ex:error=repr(ex)
    reasons=core.core_qc_reasons(metrics,in_bounds=box.in_bounds,read_error=error)
    n=int(np.unpackbits(packed,bitorder='little').sum())
    r=dict(index=index,global_grid_row=row,global_grid_column=column,center_x_um=cx,center_y_um=cy,
        center_x_level0_px=box.center_x_level0_px,center_y_level0_px=box.center_y_level0_px,
        core_read_x0_level0_px=box.x0,core_read_y0_level0_px=box.y0,
        core_read_width_level0_px=box.width,core_read_height_level0_px=box.height,
        core_realized_center_error_x_um=box.realized_center_x_um-cx,core_realized_center_error_y_um=box.realized_center_y_um-cy,
        native_mpp_x=mx,native_mpp_y=my,qc_pass=not reasons,qc_exclusion_reasons='|'.join(reasons),
        boundary_type='none' if not reasons else 'missing_image' if error or not box.in_bounds or metrics is None else 'qc_hole',
        raw_support_pixels_0p5um=n,actual_valid_tissue_area_um2=n*.25,
        effective_valid_tissue_area_um2=n*.25 if not reasons else 0.,core_read_error=error)
    for name in core.QC_METRIC_NAMES:r['core_'+name]=getattr(metrics,name) if metrics else None
    return r,packed


def acquire(row,workers=4,chunk=512):
    if not 1<=workers<=32:raise ValueError('CPU worker ceiling exceeded')
    room();started=time.monotonic()
    path=Path(row['path']);st=path.stat()
    source=read(WORK/'receipts/wsi_hashes'/f"{row['file_id']}.json")
    if not source['passed'] or st.st_size!=source['input']['bytes'] or st.st_mtime_ns!=source['input']['mtime_ns']:
        raise ValueError('Raw WSI changed or full-byte integrity receipt unavailable')
    lock=read(WORK/'locks/ACQUISITION_LOCK.json')
    identity=dict(source_sha256=source['sha256'],file_id=row['file_id'],lock_sha256=object_sha(lock),
                  acquisition_code_sha256=sha(__file__),image_core_sha256=sha(core.__file__))
    dest=WORK/'datasets/acquisition'/row['file_id'];dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/'COMPLETE.json'
    if reusable(receipt,identity):
        log('acquisition_reused',patient_id=row['patient_id']);return read(receipt)
    mx,my=float(row['mpp_x']),float(row['mpp_y'])
    if not (0.1<=mx<=1 and 0.1<=my<=1 and abs(mx-my)<=1e-6):raise ValueError('Unverified scale')
    dimensions=(int(row['width']),int(row['height']))
    nr,nc=core.grid_shape(dimensions,mx,my)
    chunks=dest/'chunks';chunks.mkdir(exist_ok=True)
    cpus=sorted(os.sched_getaffinity(0))[:workers]
    os.sched_setaffinity(0,set(cpus))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init,initargs=(path,cpus)) as pool:
        for start in range(0,nr*nc,chunk):
            room();stop=min(nr*nc,start+chunk)
            cid=f'{start:08d}_{stop:08d}';rp=chunks/(cid+'.json')
            inp=dict(identity,start=start,stop=stop)
            if reusable(rp,inp):continue
            tasks=[(i,*divmod(i,nc),mx,my,dimensions) for i in range(start,stop)]
            values=list(pool.map(measure,tasks,chunksize=8))
            f=chunks/(cid+'.parquet');tmp=f.with_name(f.name+'.pending')
            pd.DataFrame([r for r,p in values]).to_parquet(tmp,index=False,compression='zstd');os.replace(tmp,f)
            masks=chunks/(cid+'.npz');tmp=masks.with_name(masks.name+'.pending')
            with tmp.open('wb') as handle:
                np.savez_compressed(handle,packed=np.stack([p for r,p in values]));handle.flush();os.fsync(handle.fileno())
            os.replace(tmp,masks)
            atomic_json(rp,dict(passed=True,input=inp,artifacts=[artifact(f),artifact(masks)],at=now()))
            if start//chunk%8==0:log('pixel_QC_progress',patient_id=row['patient_id'],done=stop,total=nr*nc,seconds=time.monotonic()-started)
    room()
    rawpath=dest/'raw_core_support_global_0p5um.packbits.npy'
    effpath=dest/'effective_core_support_global_0p5um.packbits.npy'
    raw=np.lib.format.open_memmap(rawpath,mode='w+',dtype=np.uint8,shape=(nr*224,nc*28));raw[:]=0
    eff=np.lib.format.open_memmap(effpath,mode='w+',dtype=np.uint8,shape=raw.shape);eff[:]=0
    frames=[]
    for start in range(0,nr*nc,chunk):
        stop=min(nr*nc,start+chunk);cid=f'{start:08d}_{stop:08d}'
        f=pd.read_parquet(chunks/(cid+'.parquet'));frames.append(f)
        with np.load(chunks/(cid+'.npz')) as z:packed=z['packed']
        for k,r in enumerate(f.itertuples()):
            sl=np.s_[r.global_grid_row*224:(r.global_grid_row+1)*224,r.global_grid_column*28:(r.global_grid_column+1)*28]
            raw[sl]=packed[k]
            if r.qc_pass:eff[sl]=packed[k]
    raw.flush();eff.flush();del raw,eff
    f=pd.concat(frames,ignore_index=True)
    assert f['index'].tolist()==list(range(nr*nc))
    f['patient_id']=row['patient_id'];f['wsi_id']=row['slide_id']
    f['patch_id']=[f"{row['slide_id']}|v16grid0|r{r:05d}|c{c:05d}" for r,c in zip(f.global_grid_row,f.global_grid_column)]
    valid=f[f.qc_pass].copy().reset_index(drop=True);valid['feature_row']=np.arange(len(valid));valid['effective_support_pixels']=valid.raw_support_pixels_0p5um
    manifest=dest/'full_grid_core_only_patch_manifest.parquet';f.to_parquet(manifest,index=False,compression='zstd')
    vp=dest/'valid_patch_manifest.parquet';valid.to_parquet(vp,index=False,compression='zstd')
    raster=dest/'support_raster.json'
    atomic_json(raster,dict(schema_version='contextmotifsurv.v16.single_patch_support_raster.1.0.0',origin_um=[0.,0.],
        pixel_size_um=[.5,.5],unpacked_shape=[nr*224,nc*224],packed_shape=[nr*224,nc*28],bitorder='little',
        raw_core_support_sha256=sha(rawpath),effective_core_support_sha256=sha(effpath),
        effective_false_meanings=['background','qc_hole','missing_image'],context_support_or_boundary_used=False))
    reasons=Counter(v for s in f.qc_exclusion_reasons for v in s.split('|') if v)
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in [rawpath,effpath,manifest,vp,raster]],
        patient_id=row['patient_id'],file_id=row['file_id'],nominal_positions=len(f),valid_positions=len(valid),
        effective_area_um2=float(valid.actual_valid_tissue_area_um2.sum()),reason_counts=dict(reasons),
        elapsed_seconds=time.monotonic()-started,peak_coordinator_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        cpu_workers=workers,grid=[nr,nc],pixel_QC_complete=True,encoder_executed=False,
        local_K50_feasible_patch_count=len(valid)>=50,at=now())
    atomic_json(receipt,result);log('pixel_QC_complete',**{k:result[k] for k in ['patient_id','nominal_positions','valid_positions','elapsed_seconds']})
    return result
