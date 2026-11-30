#!/usr/bin/env python3
"""Independent all-grid bit accounting and independently reopened image checks."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd
import openslide
from PIL import Image
from scipy.signal import convolve2d


def independent_metrics(rgb):
    v=rgb.astype(np.float32);bright=v.sum(2)/np.float32(3);hi=np.maximum.reduce([v[:,:,j] for j in range(3)])
    lo=np.minimum.reduce([v[:,:,j] for j in range(3)]);sat=(hi-lo)/np.maximum(hi,1)
    mask=(bright<242)&((sat>.045)|(bright<205))&(bright>15)
    gray=.2989*v[:,:,0]+.5870*v[:,:,1]+.1140*v[:,:,2]
    lap=convolve2d(gray,np.array([[0,1,0],[1,-4,1],[0,1,0]],np.float32),mode='same')
    lap[0]=0;lap[-1]=0;lap[:,0]=0;lap[:,-1]=0
    if not mask.any():return np.array([0.,0.,0.,1.,0.]),mask
    b=bright[mask]
    metrics=np.array([mask.mean(),lap[mask].var(),np.quantile(b,.95)-np.quantile(b,.05),
                      (b<35).mean(),((sat[mask]>=.85)&((hi-lo)[mask]>=120)).mean()])
    return metrics,mask


def main():
    rows=read(WORK/'locks/pilot_plan.json')['patients'];checks=[];examples=[];metrics_cols=[
        'core_tissue_fraction','core_focus_laplacian_variance','core_brightness_dynamic_range_p95_p05',
        'core_dark_fraction','core_extreme_chroma_fraction']
    popcount=np.array([i.bit_count() for i in range(256)],np.uint8)
    try:
        for row in rows:
            pid=row['patient_id'];folder=WORK/'datasets/acquisition'/row['file_id'];receipt=read(folder/'COMPLETE.json')
            frame=pd.read_parquet(folder/'full_grid_core_only_patch_manifest.parquet');nr,nc=receipt['grid']
            raw=np.load(folder/'raw_core_support_global_0p5um.packbits.npy',mmap_mode='r')
            eff=np.load(folder/'effective_core_support_global_0p5um.packbits.npy',mmap_mode='r')
            qc=frame.qc_pass.to_numpy().reshape(nr,nc);counts=np.empty((nr,nc),np.int64)
            effective=np.empty_like(counts)
            for r in range(nr):
                rr=raw[r*224:(r+1)*224].reshape(224,nc,28);ee=eff[r*224:(r+1)*224].reshape(224,nc,28)
                counts[r]=popcount[rr].sum((0,2),dtype=np.int64);effective[r]=popcount[ee].sum((0,2),dtype=np.int64)
                if not np.array_equal(ee,rr*qc[r][None,:,None]):raise AssertionError((pid,'every raw/effective packed bit'))
            passed=np.array_equal(counts.ravel(),frame.raw_support_pixels_0p5um) and np.array_equal(effective.ravel()*.25,frame.effective_valid_tissue_area_um2)
            checks.append(dict(patient_id=pid,name='all_grid_independent_popcount_and_QC_support',passed=passed,patches=len(frame)))
            if not passed:raise AssertionError((pid,'all-grid support counts'))
            with openslide.OpenSlide(row['path']) as slide:
                if tuple(slide.dimensions)!=(row['width'],row['height']):raise AssertionError('Original slide header changed')
                chosen=[]
                for valid in [True,False]:
                    subset=frame[frame.qc_pass.eq(valid)&frame.raw_support_pixels_0p5um.gt(0)]
                    chosen+=sorted(subset.index,key=lambda i:object_sha([pid,str(frame.patch_id.iloc[i])]))[:8]
                for index in chosen:
                    f=frame.iloc[index];mx,my=float(row['mpp_x']),float(row['mpp_y'])
                    width,height=round(112/mx),round(112/my)
                    x=round(((int(f.global_grid_column)+.5)*112)/mx-width/2)
                    y=round(((int(f.global_grid_row)+.5)*112)/my-height/2)
                    rgb=np.asarray(slide.read_region((x,y),0,(width,height)).convert('RGB').resize((224,224),resample=Image.Resampling.BILINEAR),np.uint8)
                    m,mask=independent_metrics(rgb);saved=f[metrics_cols].to_numpy(float)
                    metric_match=np.allclose(m,saved,rtol=2e-6,atol=2e-4)
                    pass_qc=bool(m[0]>=.65 and m[1]>=100 and m[2]>=30 and m[3]<=.05 and m[4]<=.05)
                    pixel_match=int(mask.sum())==int(f.raw_support_pixels_0p5um)
                    good=metric_match and pass_qc==bool(f.qc_pass) and pixel_match
                    examples.append(dict(patient_id=pid,patch_id=f.patch_id,passed=good,reopened_RGB_sha256=array_sha(rgb),
                        saved_qc_pass=bool(f.qc_pass),independent_qc_pass=pass_qc,max_metric_error=float(abs(m-saved).max())))
                    if not good:raise AssertionError((pid,f.patch_id,'independent QC',m.tolist(),saved.tolist()))
            checks.append(dict(patient_id=pid,name='independent_original_RGB_QC_reopen',passed=True,patches=len(chosen)))
    except Exception as ex:
        atomic_json(WORK/'audit/PIXEL_SUPPORT_VALIDATION.json',dict(passed=False,checks=checks,examples=examples,error=repr(ex)));raise
    result=dict(passed=True,at=now(),checks=checks,examples=examples,scope='all three locked pilot acquisition grids; not full cohort or model acceptance',
                reference_QC_functions_imported=False,raw_WSI_modified=False,code_sha256=sha(__file__))
    atomic_json(WORK/'audit/PIXEL_SUPPORT_VALIDATION.json',result);log('independent_pixel_support_checks_passed',checks=len(checks),reopened_images=len(examples))


if __name__=='__main__':main()
