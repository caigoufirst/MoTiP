#!/usr/bin/env python3
"""Independent, incremental, read-only verification of completed slice assets.

Only audit files are written. Original receipts, pixels and features are never
rewritten. Unfinished stages remain pending; corruption is isolated by file ID.
"""
from local_method.runtime import *
single_threads()
import csv
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
POP=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)


def ensure(condition,message):
    if not condition:raise ValueError(message)


def inputs_for(row):
    result={};paths=[]
    for kind in ['acquisition','features','local_dictionary','support']:
        p=WORK/'datasets'/kind/row['file_id']/'COMPLETE.json'
        if p.exists():
            r=read(p);result[kind]=r;paths.append(p)
            paths.extend(Path(a['path']) for a in r.get('artifacts',[]))
    feature_dir=WORK/'datasets/features'/row['file_id']
    if 'features' in result:
        for p in sorted((feature_dir/'chunks').glob('*.json')):
            paths.append(p);paths.extend(Path(a['path']) for a in read(p).get('artifacts',[]))
    fingerprints=[]
    for p in paths:
        if p.is_file():
            st=p.stat();fingerprints.append([str(p),st.st_size,st.st_mtime_ns])
        else:fingerprints.append([str(p),None,None])
    return result,dict(receipts={k:object_sha(v) for k,v in result.items()},files=fingerprints,validator_sha256=sha(__file__))


def verify_receipt(row,kind,r):
    ensure(r.get('passed') is True,kind+': completion not passed')
    if 'patient_id' in r:ensure(r['patient_id']==row['patient_id'],kind+': patient identity mismatch')
    expected=(WORK/'datasets'/kind/row['file_id']).resolve()
    ensure(r.get('artifacts'),kind+': no committed artifacts')
    for a in r['artifacts']:
        p=Path(a['path']).resolve()
        ensure(p.is_relative_to(expected),kind+': artifact outside this slide')
        ensure(p.is_file(),kind+': missing artifact '+str(p))
        ensure(p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],kind+': artifact digest mismatch '+str(p))


def validate_one(row,force=False):
    receipts,identity=inputs_for(row)
    key=object_sha(identity);dest=WORK/'audit/feature_integrity'/row['file_id']/(key+'.json')
    if dest.exists() and not force:return read(dest)
    checks=[];measurements={};stage='not_started'
    try:
        for kind,r in receipts.items():verify_receipt(row,kind,r)
        if 'acquisition' not in receipts:
            return dict(file_id=row['file_id'],patient_id=row['patient_id'],status='pending_acquisition',passed=None)
        a=receipts['acquisition'];acq=WORK/'datasets/acquisition'/row['file_id']
        raw_source=read(WORK/'receipts/wsi_hashes'/(row['file_id']+'.json'))
        st=Path(row['path']).stat()
        ensure(raw_source['passed'] and st.st_size==raw_source['input']['bytes'] and st.st_mtime_ns==raw_source['input']['mtime_ns'],'raw WSI identity changed')
        ensure(a['input']['source_sha256']==raw_source['sha256'],'acquisition source digest mismatch')
        ensure(a['input']['lock_sha256']==object_sha(read(WORK/'locks/ACQUISITION_LOCK.json')),'acquisition lock mismatch')
        grid=pd.read_parquet(acq/'full_grid_core_only_patch_manifest.parquet')
        frame=pd.read_parquet(acq/'valid_patch_manifest.parquet').sort_values('feature_row',kind='stable').reset_index(drop=True)
        n=len(frame);nr,nc=a['grid']
        ensure(len(grid)==nr*nc==a['nominal_positions'],'full grid count mismatch')
        ensure(n==a['valid_positions']==int(grid.qc_pass.sum()),'valid patch count mismatch')
        ensure(frame.feature_row.tolist()==list(range(n)) and frame.patch_id.nunique()==n,'patch mapping row identity mismatch')
        ensure(set(frame.patient_id)<={row['patient_id']} and set(frame.wsi_id)<={row['slide_id']},'patient/slide mapping mismatch')
        ensure(frame.qc_pass.all(),'failed QC patch entered feature mapping')
        ensure(np.allclose(frame.center_x_um,(frame.global_grid_column+.5)*112,atol=1e-10,rtol=0),'x coordinate mismatch')
        ensure(np.allclose(frame.center_y_um,(frame.global_grid_row+.5)*112,atol=1e-10,rtol=0),'y coordinate mismatch')
        ensure(np.allclose(frame.native_mpp_x,float(row['mpp_x']),atol=1e-12,rtol=0) and np.allclose(frame.native_mpp_y,float(row['mpp_y']),atol=1e-12,rtol=0),'MPP identity mismatch')
        effective=np.load(acq/'effective_core_support_global_0p5um.packbits.npy',mmap_mode='r')
        ensure(effective.shape==(nr*224,nc*28) and effective.dtype==np.uint8,'support raster shape or dtype mismatch')
        total=0
        for start in range(0,len(effective),224):total+=int(POP[effective[start:start+224]].sum(dtype=np.int64))
        ensure(total==int(frame.effective_support_pixels.sum()),'global support pixel sum mismatch')
        ensure(abs(total*.25-a['effective_area_um2'])<1e-8,'total physical area mismatch')
        for r in frame.itertuples(index=False):
            patch=effective[int(r.global_grid_row)*224:(int(r.global_grid_row)+1)*224,int(r.global_grid_column)*28:(int(r.global_grid_column)+1)*28]
            count=int(POP[patch].sum(dtype=np.int64))
            ensure(count==r.effective_support_pixels and abs(count*.25-r.effective_valid_tissue_area_um2)<1e-8,'patch support/coordinate/area disagreement')
        checks+=['source_identity','acquisition_hashes','patient_slide_mapping','physical_coordinates_MPP','all_valid_patch_support_counts','whole_support_area']
        measurements.update(valid_patches=n,effective_area_um2=a['effective_area_um2'])
        stage='verified_acquisition_pending_encoding'
        if n<50:
            stage='QC_ineligible_fewer_than_50_patches'
        elif 'features' in receipts:
            f=receipts['features'];fd=WORK/'datasets/features'/row['file_id']
            ensure(f['input']['acquisition_receipt_sha256']==sha(acq/'COMPLETE.json'),'feature/acquisition link mismatch')
            ensure(f['input']['encoder_checkpoint_sha256']==read(WORK/'locks/ACQUISITION_LOCK.json')['encoder_sha256'],'frozen encoder identity mismatch')
            ensure(f['input']['environment_lock_sha256']==sha(WORK/'env/local_training/uv.lock'),'encoder environment identity mismatch')
            ensure(f['input']['FP32'] and not f['input']['TF32'] and not f['input']['AMP'],'unregistered precision')
            mapping=pd.read_parquet(fd/'feature_mapping.parquet').sort_values('feature_row',kind='stable').reset_index(drop=True)
            pd.testing.assert_frame_equal(mapping,frame)
            raw=np.load(fd/'z112.float32.npy',mmap_mode='r');x=np.load(fd/'x112_l2.float64.npy',mmap_mode='r')
            ensure(raw.shape==x.shape==(n,1536) and raw.dtype==np.float32 and x.dtype==np.float64,'embedding shape/dtype mismatch')
            maximum=0.
            for start in range(0,n,256):
                z=raw[start:start+256].astype(np.float64);y=x[start:start+256]
                ensure(np.isfinite(z).all() and np.isfinite(y).all(),'nonfinite feature')
                norms=np.sqrt(np.sum(z*z,axis=1));ensure(np.all(norms>0),'zero feature norm')
                expected=z/norms[:,None];maximum=max(maximum,float(abs(y-expected).max()))
                ensure(np.allclose(y,expected,atol=1e-12,rtol=1e-12),'independent normalization disagrees')
            batch=f['input']['batch_size'];chunk=batch*32
            for start in range(0,n,chunk):
                stop=min(start+chunk,n);stem=f'{start:08d}_{stop:08d}'
                cp=fd/'chunks'/(stem+'.json');cr=read(cp)
                ensure(cr.get('passed') and cr['input']==dict(f['input'],start=start,stop=stop),'chunk input identity mismatch')
                ensure(len(cr['artifacts'])==1,'unexpected chunk artifacts')
                artifact_row=cr['artifacts'][0];ap=Path(artifact_row['path'])
                ensure(ap.resolve()==(fd/'chunks'/(stem+'.npy')).resolve(),'chunk path mismatch')
                ensure(sha(ap)==artifact_row['sha256'],'chunk digest mismatch')
                ensure(np.array_equal(np.load(ap,allow_pickle=False),raw[start:stop]),'assembled features differ from committed chunk')
            replay=read(fd/'encoder_replay.json')
            ensure(replay['passed'] and replay['patch_ids']==frame.patch_id.iloc[:len(replay['patch_ids'])].tolist(),'independent re-read receipt identity mismatch')
            checks+=['feature_hashes','finite_1536D','independent_L2_normalization','coordinate_feature_correspondence','all_chunk_hashes_and_assembly','GPU_replay_receipt']
            measurements.update(normalization_max_abs_error=maximum,encoded_patches=n)
            stage='verified_features_pending_local_dictionary'
            if 'local_dictionary' in receipts:
                d=receipts['local_dictionary'];dd=WORK/'datasets/local_dictionary'/row['file_id']
                ensure(d['input']['feature_receipt_sha256']==sha(fd/'COMPLETE.json'),'local dictionary feature link mismatch')
                ensure(d['input']['K']==50 and d['input']['seed']==11 and d['uses_survival_labels'] is False,'local dictionary design mismatch')
                labels=np.load(dd/'labels.npy');centers=np.load(dd/'centers.npy');desc=np.load(dd/'descriptors.npy');dist=np.load(dd/'distances.npy')
                ensure(labels.shape==(n,) and centers.shape==(50,1536) and desc.shape==(50,3072) and dist.shape==(n,),'local dictionary shape mismatch')
                ensure(all(np.isfinite(t).all() for t in [centers,desc,dist]),'nonfinite dictionary feature')
                ensure(np.equal(labels,labels.astype(int)).all() and labels.min()>=0 and labels.max()<50,'invalid cluster labels')
                ensure(len(np.unique(labels))==50,'empty local cluster')
                areas=frame.effective_valid_tissue_area_um2.to_numpy(float)
                for k in range(50):
                    ix=np.flatnonzero(labels==k);mean=np.average(x[ix],axis=0,weights=areas[ix]);sd=np.sqrt(np.average((x[ix]-mean)**2,axis=0,weights=areas[ix]))
                    ensure(np.allclose(desc[k],np.r_[mean,sd],atol=1e-12,rtol=1e-12),'independent descriptor mismatch')
                # Independent assigned-center distance, using direct subtraction rather than norm expansion.
                for start in range(0,n,256):
                    xx=x[start:start+256];cc=centers[labels[start:start+256]]
                    expected=np.sqrt(np.sum((xx-cc)**2,axis=1))
                    ensure(np.allclose(dist[start:start+256],expected,atol=2e-7,rtol=1e-10),'local assigned-center distance mismatch')
                cluster_rows=pd.read_parquet(dd/'local_cluster_rows.parquet')
                ensure(len(cluster_rows)==50 and set(cluster_rows.patient_id)=={row['patient_id']} and set(cluster_rows.wsi_id)=={row['slide_id']},'cluster row identity mismatch')
                ensure(int(cluster_rows.member_count.sum())==n and np.isclose(cluster_rows.effective_area_um2.sum(),areas.sum(),rtol=1e-12),'cluster count/area conservation failure')
                checks+=['local_dictionary_hashes_and_readability','all_member_descriptors_independently_recomputed','cluster_assignment_distance','cluster_patient_mapping_and_area']
                stage='verified_features_and_local_dictionary'
        _,after=inputs_for(row)
        if identity!=after:
            return dict(file_id=row['file_id'],patient_id=row['patient_id'],status='changed_during_check_retry',passed=None)
        result=dict(at=now(),passed=True,status=stage,file_id=row['file_id'],patient_id=row['patient_id'],input=identity,
            checks=checks,measurements=measurements,scope='completed input stages only; no baseline prediction, motif or C6 success implied',full_hash_recheck=True)
    except Exception as ex:
        result=dict(at=now(),passed=False,status='invalid_asset',file_id=row['file_id'],patient_id=row['patient_id'],input=identity,
            error=repr(ex),completed_checks=checks,scope='isolate this slide; do not delete or overwrite its assets')
    if dest.exists():
        # A force audit is preserved as a separate observation.
        dest=dest.with_name(key+'.recheck.'+now().replace(':','-')+'.json')
    atomic_json(dest,result)
    return result


def inventory():
    rows=read(WORK/'locks/pilot_plan.json')['patients']+read(WORK/'locks/FULL_FEATURE_QUEUE.json')['rows']
    ensure(len({r['file_id'] for r in rows})==len(rows),'duplicate queued slide')
    return rows


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--file-id');ap.add_argument('--force',action='store_true');args=ap.parse_args()
    rows=inventory()
    if args.file_id:rows=[r for r in rows if r['file_id']==args.file_id]
    for row in rows:
        result=validate_one(row,force=args.force)
        print(json.dumps({k:result.get(k) for k in ['patient_id','file_id','status','passed','error']},ensure_ascii=False),flush=True)
