"""Independent pixel/support part of X0; no encoding, state assignment or graphs.

Calls the immutable original acquisition task at every canonical nominal core.
This does not admit the failed raw migration gate or the external zero graph.
"""
from runlib import *
import time, resource, traceback

def one(patient):
    import sys
    sys.path.insert(0,str(ROUTE/'src'))
    import numpy as np, pandas as pd, openslide
    from contextmotifsurv_v16.v16_2 import pipeline as original
    r=next(r for r in rows(RUN/'locks/ENGINEERING_10.tsv') if r['patient_id']==patient)
    root=RUN/'datasets/engineering_pixel_QC'/patient;root.mkdir(parents=True,exist_ok=True)
    complete=root/'COMPLETE.json'
    if complete.exists():assert read(complete)['passed'];return read(complete)
    p=Path(r['wsi_path']);s=p.stat();assert (s.st_size,s.st_mtime_ns)==(int(r['size_bytes']),int(r['mtime_ns']))
    h=original.base.slide_header(p);nr,nc=int(h['grid_rows']),int(h['grid_columns']);shape=(nr*224,nc*28)
    for axis in ['x','y']:assert float(h['mpp_'+axis])==float(r['mpp_'+axis])
    free=__import__('shutil').disk_usage(RUN).free;assert free>20_000_000_000+int(np.prod(shape))*2*1.2
    raw=np.lib.format.open_memmap(root/'raw_core_support_global_0p5um.packbits.npy',mode='w+',dtype=np.uint8,shape=shape)
    effective=np.lib.format.open_memmap(root/'effective_core_support_global_0p5um.packbits.npy',mode='w+',dtype=np.uint8,shape=shape)
    raw[:]=0;effective[:]=0;records=[];reasons=__import__('collections').Counter();start=time.monotonic()
    with openslide.OpenSlide(str(p)) as slide:
        original._WORKER_SLIDE=slide
        for index in range(nr*nc):
            rr,cc=divmod(index,nc);d=original._acquisition_task((index,rr,cc,float(h['mpp_x']),float(h['mpp_y']),tuple(h['dimensions_level0'])))
            packed=np.frombuffer(d.pop('packed'),dtype=np.uint8).reshape(224,28);raw[rr*224:(rr+1)*224,cc*28:(cc+1)*28]=packed
            passed=not d['reasons']
            if passed:effective[rr*224:(rr+1)*224,cc*28:(cc+1)*28]=packed
            reasons.update(d['reasons']);box=d['box']
            records.append(dict(patient_id=patient,wsi_id=p.stem,patch_id=original.canonical_patch_id(p.stem,rr,cc),global_grid_row=rr,global_grid_column=cc,qc_pass=passed,qc_exclusion_reasons='|'.join(d['reasons']),read_error=d['read_error'],support_pixels=d['support_pixels'],effective_support_pixels=d['support_pixels'] if passed else 0,center_x_um=d['center_x_um'],center_y_um=d['center_y_um'],core_read_x0_level0_px=box['x0'],core_read_y0_level0_px=box['y0'],core_read_width_level0_px=box['width'],core_read_height_level0_px=box['height'],native_mpp_x=float(h['mpp_x']),native_mpp_y=float(h['mpp_y']),metrics_json=json.dumps(d['metrics'])))
            if index%1000==0:
                js(root/'PROGRESS.json',dict(at=now(),done=index+1,total=nr*nc,valid=sum(x['qc_pass'] for x in records),elapsed_seconds=time.monotonic()-start));log('PIXEL_QC_PROGRESS',patient_id=patient,done=index+1,total=nr*nc)
    raw.flush();effective.flush();frame=pd.DataFrame(records);frame.to_parquet(root/'all_nominal_core_QC.parquet',index=False,compression='zstd')
    selected=frame[frame.qc_pass].copy();selected['feature_row']=np.arange(len(selected));selected.to_parquet(root/'valid_patch_support.parquet',index=False,compression='zstd')
    # Read back fixed first/middle/last valid cores and recompute original QC/support exactly.
    independent=[]
    with openslide.OpenSlide(str(p)) as slide:
        original._WORKER_SLIDE=slide
        for ix in sorted({0,len(selected)//2,len(selected)-1}) if len(selected) else []:
            rr=int(selected.iloc[ix].global_grid_row);cc=int(selected.iloc[ix].global_grid_column);d=original._acquisition_task((rr*nc+cc,rr,cc,float(h['mpp_x']),float(h['mpp_y']),tuple(h['dimensions_level0'])))
            current=np.frombuffer(d['packed'],dtype=np.uint8).reshape(224,28);assert not d['reasons'] and np.array_equal(current,effective[rr*224:(rr+1)*224,cc*28:(cc+1)*28]);independent.append(dict(row=rr,column=cc,packed_support_exact=True))
    s2=p.stat();assert (s.st_size,s.st_mtime_ns)==(s2.st_size,s2.st_mtime_ns)
    result=dict(at=now(),passed=True,patient_id=patient,wsi_path=str(p),MPP=[h['mpp_x'],h['mpp_y']],physical_core_um=112,target_mpp=.5,nominal_cores=len(frame),valid_cores=len(selected),excluded_cores=int((~frame.qc_pass).sum()),read_errors=int(frame.read_error.notna().sum()),frozen_exclusion_counts=dict(reasons),effective_support_pixels=int(frame.effective_support_pixels.sum()),independent_support_replay=independent,elapsed_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,original_acquisition_code_sha256=sha(ROUTE/'src/contextmotifsurv_v16/v16_2/pipeline.py'),frozen_QC_code_sha256=sha(ROUTE/'src/contextmotifsurv_v16/v16_1_single_patch/engineering.py'),patient_source_sha256=read(RUN/'source_hashes'/(patient+'.json'))['sha256'],external_encoder_calls=0,graph_calls=0,raw_chain_gate_passed=False,not_complete_external_original_zero_chain=True,artifacts={x.name:sha(x) for x in root.iterdir() if x.is_file() and x.name not in ['PROGRESS.json','COMPLETE.json']})
    js(complete,result);log('PIXEL_QC_COMPLETE',patient_id=patient,nominal=len(frame),valid=len(selected));return result

def worker(slot):
    for i,r in enumerate(rows(RUN/'locks/ENGINEERING_10.tsv')):
        if i%4==slot:one(r['patient_id'])

def main():
    import subprocess, concurrent.futures as cf
    def invoke(slot):
        code='import sys\nsys.path.insert(0,'+repr(str(RUN/'code'))+')\nfrom engineering_pixel_qc import worker\nworker('+str(slot)+')\n'
        with (RUN/'logs'/('pixel_QC_slot'+str(slot)+'.log')).open('a') as out:
            p=subprocess.Popen(['bash',str(LAUNCHER)],env=dict(os.environ,V16_CPU_AFFINITY=str(8+slot)),stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,text=True);p.communicate(code)
        return dict(slot=slot,cpu=8+slot,exit_code=p.returncode)
    js(RUN/'locks/PIXEL_QC_INDEPENDENT_SCOPE.json',dict(at=now(),case_lock_sha256=sha(RUN/'locks/ENGINEERING_10.tsv'),scope='only independent frozen pixel/support QC; does not bypass raw or downstream graph gates',workers=4,numeric_threads=1,algorithm='original pipeline._acquisition_task, serial per WSI',new_encodings=0,new_graphs=0,source_readonly=True))
    with cf.ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(invoke,range(4)))
    cases=[read(p) for p in (RUN/'datasets/engineering_pixel_QC').glob('*/COMPLETE.json')]
    js(RUN/'results/ENGINEERING10_PIXEL_QC.json',dict(at=now(),passed=len(cases)==10 and all(x['exit_code']==0 for x in out),workers=out,cases=cases,full_original_zero_chain_passed=False,external_encodings=0,external_graphs=0))
if __name__=='__main__':main()
