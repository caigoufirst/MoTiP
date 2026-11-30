"""Bounded raw-image QC and frozen UNI2-h inference, using reviewed primitives."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,resource,threading,time
import numpy as np
import pandas as pd
from algorithms import encoder_primitives as e
from common import read,write,sha,room,log,receipt_valid,now

def source_identity(slide,root):
    path=Path(slide['path']);stat=path.stat();dest=root/'SOURCE.json'
    identity=dict(path=str(path),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,gdc_md5=slide['gdc_md5'])
    if dest.exists():
        d=read(dest)
        if all(d[k]==v for k,v in identity.items()):return d
        raise RuntimeError('Source stat changed since intake')
    h=hashlib.sha256();m=hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);m.update(b)
    if m.hexdigest()!=slide['gdc_md5']:raise RuntimeError('Source MD5 does not match GDC metadata')
    if (path.stat().st_size,path.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):raise RuntimeError('Source changed while hashing')
    identity.update(sha256=h.hexdigest(),observed_md5=m.hexdigest());write(dest,identity);return identity

def qc(c,slide,root,workers=4):
    import openslide,h5py
    root.mkdir(parents=True,exist_ok=True);source=source_identity(slide,root)
    inputs=dict(source_sha256=source['sha256'],algorithm_sha256=sha(Path(e.__file__)))
    receipt=root/'QC_COMPLETE.json'
    if receipt_valid(receipt,inputs):return read(receipt)
    header=e.slide_header(Path(slide['path']));nr=header['grid_rows'];nc=header['grid_columns'];total=nr*nc
    room(c,2*total*224*28)
    cursor=root/'QC_CURSOR.json';parts=root/'qc_parts';parts.mkdir(exist_ok=True)
    hf=root/'support.h5';begin=0;nvalid=0;start=time.monotonic()
    if cursor.exists():
        state=read(cursor)
        if state['inputs']!=inputs:raise RuntimeError('QC cursor input mismatch')
        begin=state['next_index'];nvalid=state['n_valid']
        for file,digest in state['parts'].items():
            if sha(parts/file)!=digest:raise RuntimeError('QC part receipt mismatch')
    else:state={'parts':{},'support_chunks':[]}
    h=h5py.File(hf,'a');ds=h.get('packbits')
    if ds is None:ds=h.create_dataset('packbits',shape=(0,224,28),maxshape=(None,224,28),dtype='u1',chunks=(16,224,28),compression='gzip',compression_opts=4)
    ds.resize((nvalid,224,28))
    for chunk in state['support_chunks']:
        a=np.ascontiguousarray(ds[chunk['begin']:chunk['end']]);assert hashlib.sha256(a.tobytes()).hexdigest()==chunk['sha256']
    local=threading.local();handles=[];mutex=threading.Lock()
    def measure(index):
        if not hasattr(local,'slide'):
            local.slide=openslide.OpenSlide(slide['path'])
            with mutex:handles.append(local.slide)
        rr,cc=divmod(index,nc);box=e.physical_read_box(center_x_um=(cc+.5)*112,center_y_um=(rr+.5)*112,edge_um=112,
            mpp_x=header['mpp_x'],mpp_y=header['mpp_y'],dimensions=header['dimensions_level0'])
        metrics=None;error=None;mask=np.zeros((224,224),bool)
        if box.in_bounds:
            try:metrics,mask=e.measure_image_qc(e._read_box_rgb(local.slide,box))
            except Exception as ex:error=repr(ex)
        reasons=e.core_qc_reasons(metrics,in_bounds=box.in_bounds,read_error=error)
        row=dict(patient_id=slide['patient_id'],wsi_id=slide['slide_id'],patch_id=f"{slide['slide_id']}|v16grid0|r{rr:05d}|c{cc:05d}",
            global_grid_row=rr,global_grid_column=cc,nominal_index=index,center_x_um=(cc+.5)*112,center_y_um=(rr+.5)*112,
            native_mpp_x=header['mpp_x'],native_mpp_y=header['mpp_y'],qc_pass=not reasons,qc_reasons='|'.join(reasons),read_error=error,
            support_pixels=int(mask.sum()),effective_support_pixels=int(mask.sum()) if not reasons else 0,
            core_read_x0_level0_px=box.x0,core_read_y0_level0_px=box.y0,core_read_width_level0_px=box.width,core_read_height_level0_px=box.height)
        if metrics:row.update(metrics.__dict__)
        return row,e.pack_support(mask) if not reasons else None
    log('QC_START',patient=slide['patient_id'],total=total,resume=begin)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for lo in range(begin,total,256):
                room(c);hi=min(total,lo+256);batch=list(pool.map(measure,range(lo,hi)))
                valid=[m for r,m in batch if r['qc_pass']]
                if valid:
                    block=np.stack(valid);ds.resize((nvalid+len(valid),224,28));ds[nvalid:]=block
                    state['support_chunks'].append(dict(begin=nvalid,end=nvalid+len(valid),sha256=hashlib.sha256(block.tobytes()).hexdigest()))
                nvalid+=len(valid);h.flush()
                name=f'{lo:09d}_{hi:09d}.parquet';tmp=parts/(name+'.pending')
                pd.DataFrame([r for r,m in batch]).to_parquet(tmp,index=False,compression='zstd');tmp.replace(parts/name)
                state['parts'][name]=sha(parts/name);state.update(inputs=inputs,next_index=hi,n_valid=nvalid)
                write(cursor,state)
                if lo%2048==0:log('QC_PROGRESS',patient=slide['patient_id'],done=hi,total=total,valid=nvalid)
    finally:
        h.close()
        for x in handles:x.close()
    full=pd.concat([pd.read_parquet(parts/n) for n in sorted(state['parts'])],ignore_index=True)
    assert len(full)==total and np.array_equal(full.nominal_index,np.arange(total))
    full.to_parquet(root/'all_nominal_QC.parquet',index=False,compression='zstd')
    mapping=full[full.qc_pass].copy().reset_index(drop=True);mapping['feature_row']=np.arange(len(mapping))
    mapping['effective_valid_tissue_area_um2']=mapping.effective_support_pixels*.25
    mapping.to_parquet(root/'feature_mapping.parquet',index=False,compression='zstd')
    with h5py.File(hf,'r') as h,openslide.OpenSlide(slide['path']) as source_slide:
        checks=[]
        for ix in sorted({0,len(mapping)//2,len(mapping)-1}) if len(mapping) else []:
            row=mapping.iloc[ix];box=e.physical_read_box(center_x_um=row.center_x_um,center_y_um=row.center_y_um,edge_um=112,mpp_x=header['mpp_x'],mpp_y=header['mpp_y'],dimensions=header['dimensions_level0'])
            metrics,mask=e.measure_image_qc(e._read_box_rgb(source_slide,box))
            assert not e.core_qc_reasons(metrics) and np.array_equal(h['packbits'][ix],e.pack_support(mask))
            checks.append(dict(feature_row=ix,mask_replay_exact=True))
    files=['support.h5','all_nominal_QC.parquet','feature_mapping.parquet']
    result=dict(passed=True,inputs=inputs,at=now(),patient=slide['patient_id'],slide_id=slide['slide_id'],header=header,
        nominal=total,valid=len(mapping),source_support_pixels=int(mapping.effective_support_pixels.sum()),
        replay=checks,elapsed_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        artifacts={f:sha(root/f) for f in files},pixel_QC_eligible=len(mapping)>=50)
    write(receipt,result);log('QC_COMPLETE',patient=slide['patient_id'],valid=len(mapping));return result

def encode(c,slide,root,model,device,uuid,workers=4,batch_size=32):
    import openslide,torch
    q=read(root/'QC_COMPLETE.json')
    if not q['pixel_QC_eligible']:return dict(passed=False,reason='fewer_than_50_valid_cores')
    mapping=pd.read_parquet(root/'feature_mapping.parquet');n=len(mapping);receipt=root/'ENCODING_COMPLETE.json'
    inputs=dict(qc_sha256=sha(root/'QC_COMPLETE.json'),encoder_sha256=c['protocol']['pretrained_encoder']['sha256'],
        algorithm_sha256=sha(Path(e.__file__)),batch_size=batch_size,precision='float32_no_autocast_no_TF32')
    if receipt_valid(receipt,inputs):return read(receipt)
    room(c,n*1536*4);path=root/'z112.float32.npy';cursor=root/'ENCODER_CURSOR.json';begin=0;chunks=[]
    if cursor.exists():
        state=read(cursor);assert state['inputs']==inputs
        begin=state['next_row'];chunks=state['chunks'];raw=np.load(path,mmap_mode='r+')
        assert raw.shape==(n,1536) and raw.dtype==np.float32
        for x in chunks:assert hashlib.sha256(np.ascontiguousarray(raw[x['begin']:x['end']]).tobytes()).hexdigest()==x['sha256']
    else:raw=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,1536))
    local=threading.local();handles=[];mutex=threading.Lock();start=time.monotonic();torch.cuda.reset_peak_memory_stats(device)
    def decode(row):
        if not hasattr(local,'slide'):
            local.slide=openslide.OpenSlide(slide['path'])
            with mutex:handles.append(local.slide)
        box=e.physical_read_box(center_x_um=row.center_x_um,center_y_um=row.center_y_um,edge_um=112,mpp_x=row.native_mpp_x,mpp_y=row.native_mpp_y,dimensions=q['header']['dimensions_level0'])
        return e._read_box_rgb(local.slide,box)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for lo in range(begin,n,batch_size):
                room(c);hi=min(n,lo+batch_size);images=list(pool.map(decode,mapping.iloc[lo:hi].itertuples(index=False)))
                value=e.infer_rgb_batch(model,images,device);raw[lo:hi]=value;raw.flush()
                chunks.append(dict(begin=lo,end=hi,sha256=hashlib.sha256(value.tobytes()).hexdigest()))
                write(cursor,dict(inputs=inputs,next_row=hi,chunks=chunks,gpu_uuid_at_last_write=uuid))
                if lo%1024==0:log('ENCODE_PROGRESS',patient=slide['patient_id'],done=hi,total=n)
            images=list(pool.map(decode,mapping.iloc[:min(batch_size,n)].itertuples(index=False)))
            replay=e.infer_rgb_batch(model,images,device)
            assert np.array_equal(raw[:len(replay)],replay),'Repeated same-batch frozen encoding must be exact'
    finally:
        for x in handles:x.close()
    result=dict(at=now(),passed=True,inputs=inputs,artifacts={path.name:sha(path)},rows=n,
        same_batch_replay_exact=True,elapsed_seconds=time.monotonic()-start,gpu_uuid=uuid,
        peak_GPU_bytes=torch.cuda.max_memory_allocated(device),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        normalized_features='exact_float64_L2_derived_from_saved_raw_float32; not duplicated on disk')
    write(receipt,result);log('ENCODING_COMPLETE',patient=slide['patient_id'],rows=n);return result

def pilot(c):
    from runtime import enter_cpu,cuda
    enter_cpu(4);root=Path(c['work_root']);assets=Path(c['output_root'])/'features';assets.mkdir(parents=True,exist_ok=True)
    if not read(root/'audit/FRONTEND_FIXTURES.json')['passed']:raise RuntimeError('Frontend fixture gate')
    selected=read(root/'audit/PILOT_SELECTION.json')['patients'];assert len(selected)<=3
    intake=read(root/'audit/SLIDE_INTAKE.json')['slides'];byid={s['slide_id']:s for s in intake}
    records=[];device=None;model=None;uuid=None
    for p in selected:
        candidates=p['ordered_slide_ids'].split('|');result=None
        for sid in candidates:
            s=byid[sid];dest=assets/s['patient_id']/s['slide_id'];q=qc(c,s,dest)
            if not q['pixel_QC_eligible']:continue
            if model is None:
                checkpoint=Path(c['encoder_checkpoint']);assert sha(checkpoint)==c['protocol']['pretrained_encoder']['sha256']
                device,uuid=cuda(c);model=e.build_uni2(checkpoint,device)
            result=encode(c,s,dest,model,device,uuid)
            records.append(dict(patient_id=p['patient_id'],slide_id=sid,feature_root=str(dest),qc=q,encoding=result,
                bytes=sum(f.stat().st_size for f in dest.rglob('*') if f.is_file())))
            break
        if result is None:records.append(dict(patient_id=p['patient_id'],passed=False,reason='all_selected_slides_failed_pixel_QC'))
    good=[r for r in records if 'bytes' in r];n=read(root/'audit/C0_METADATA_SUMMARY.json')['provisional_survival_candidates']
    estimate=max((r['bytes'] for r in good),default=0)*n*1.2
    summary=dict(at=now(),passed=len(good)==len(selected),cases=records,feature_only_conservative_full_cohort_bytes=estimate,
        graph_and_perturbation_storage_not_yet_measured=True,resources=room(c),
        full_cohort_admitted=False,training_started=False)
    write(root/'audit/PILOT_FRONTEND.json',summary)
