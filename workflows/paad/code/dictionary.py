"""Single-slide K50 and strictly scoped patient-weighted SVD32/G20."""
from pathlib import Path
import hashlib,math,time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from algorithms.encoder_primitives import normalize_core,canonical_sample_indices,nearest_centers,all_member_descriptors,exact_distinct_rows
from algorithms.global_primitives import scaler_and_within_residual,project
from algorithms.svd_primitives import _canonicalize_svd_rows,full_svd
from common import read,write,sha,receipt_valid,log,room

def local(c,feature_root):
    root=Path(feature_root);folder=root/'local_K50';folder.mkdir(exist_ok=True)
    encoded=read(root/'ENCODING_COMPLETE.json');assert encoded['passed']
    inputs=dict(encoding_sha256=sha(root/'ENCODING_COMPLETE.json'),mapping_sha256=sha(root/'feature_mapping.parquet'),
        implementation_sha256=sha(Path(__file__)),role='single_slide_label_free')
    receipt=folder/'COMPLETE.json'
    if receipt_valid(receipt,inputs):return read(receipt)
    mapping=pd.read_parquet(root/'feature_mapping.parquet');room(c)
    raw=np.load(root/'z112.float32.npy',mmap_mode='r');x=normalize_core(raw)
    assert x.shape==(len(mapping),1536) and x.dtype==np.float64
    if exact_distinct_rows(x)<50:raise RuntimeError('fewer_than_50_distinct_normalized_features')
    sample=canonical_sample_indices(len(x),cap=20000,seed=11);start=time.monotonic()
    log('K50_START',patient=mapping.patient_id.iloc[0],rows=len(x),fit_rows=len(sample))
    model=KMeans(n_clusters=50,init='k-means++',n_init=20,max_iter=300,tol=1e-4,random_state=11,copy_x=True,algorithm='lloyd')
    with threadpool_limits(limits=1):model.fit(np.ascontiguousarray(x[sample]))
    if model.n_iter_>=300:raise RuntimeError('local_K50_reached_iteration_limit')
    labels,distances=nearest_centers(x,model.cluster_centers_)
    desc,rows=all_member_descriptors(x,labels,mapping.effective_valid_tissue_area_um2.to_numpy(float),k=50)
    assert (np.bincount(labels,minlength=50)>0).all()
    table=pd.DataFrame(rows).assign(patient_id=mapping.patient_id.iloc[0],wsi_id=mapping.wsi_id.iloc[0])
    np.savez_compressed(folder/'dictionary.npz',centers=model.cluster_centers_,labels=labels,distances=distances,descriptors=desc,fit_rows=sample)
    table.to_parquet(folder/'local_cluster_rows.parquet',index=False)
    result=dict(passed=True,inputs=inputs,artifacts={f:sha(folder/f) for f in ['dictionary.npz','local_cluster_rows.parquet']},
        iterations=int(model.n_iter_),seconds=time.monotonic()-start,descriptors='area_weighted_mean_and_SD_3072; mean1536_enters_global_fit')
    write(receipt,result);log('K50_COMPLETE',patient=mapping.patient_id.iloc[0],seconds=result['seconds']);return result

def fit(c,training_records,folder,scope):
    """training_records contains training patients only, checked against frozen scope."""
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    records=sorted(training_records,key=lambda r:r['patient_id'])
    ids=[r['patient_id'] for r in records];assert ids==sorted(set(scope['training_ids']))
    assert not set(ids)&set(scope.get('evaluation_ids',[])) and len(ids)>=2
    inputs=dict(scope=scope,implementation_sha256=sha(Path(__file__)),local_receipts={r['patient_id']:sha(Path(r['feature_root'])/'local_K50/COMPLETE.json') for r in records})
    if receipt_valid(folder/'COMPLETE.json',inputs):return read(folder/'COMPLETE.json')
    tables=[];descriptors=[]
    for r in records:
        root=Path(r['feature_root'])/'local_K50';receipt=read(root/'COMPLETE.json')
        assert receipt_valid(root/'COMPLETE.json',receipt['inputs'])
        tables.append(pd.read_parquet(root/'local_cluster_rows.parquet'))
        with np.load(root/'dictionary.npz') as a:descriptors.append(a['descriptors'][:,:1536])
    frame=pd.concat(tables,ignore_index=True);x=np.concatenate(descriptors)
    assert len(frame)==50*len(ids) and list(frame.patient_id.drop_duplicates())==ids
    weights=np.zeros(len(frame),float)
    for patient in ids:
        take=frame.patient_id.eq(patient).to_numpy();ar=frame.effective_area_um2.to_numpy(float)[take]
        weights[take]=ar/math.fsum(ar)/len(ids)
    assert abs(math.fsum(weights)-1)<1e-12;room(c)
    mean,std,residual,constant,error=scaler_and_within_residual(frame,x,weights)
    start=time.monotonic()
    with threadpool_limits(limits=1):
        _,singular,vt,svd_receipt=full_svd(residual*np.sqrt(weights[:,None]))
        vt=_canonicalize_svd_rows(vt,singular)
        rank=int(np.sum(singular>max(x.shape)*np.finfo(float).eps*singular[0]))
        if rank<32:raise RuntimeError(f'within_slide_residual_rank_below32:{rank}')
        basis=np.ascontiguousarray(vt[:32]);scores=project(x,mean,std,basis)
        model=KMeans(n_clusters=20,init='k-means++',n_init=20,max_iter=300,tol=1e-4,random_state=11,copy_x=True,algorithm='lloyd')
        model.fit(scores,sample_weight=weights)
        labels,distances=nearest_centers(scores,model.cluster_centers_)
    assert len(set(labels))==20
    np.savez_compressed(folder/'G20.npz',mean=mean,std=std,basis=basis,centers=model.cluster_centers_,singular_values=singular,constant_features=constant)
    frame.assign(weight=weights,state=labels,distance=distances).to_parquet(folder/'training_local_assignments.parquet',index=False)
    result=dict(passed=True,inputs=inputs,artifacts={f:sha(folder/f) for f in ['G20.npz','training_local_assignments.parquet']},
        scope=scope,patients=len(ids),rank=rank,residual_mean_max_abs=error,seconds=time.monotonic()-start,
        iterations=int(model.n_iter_),svd=svd_receipt,state_semantics='scope_local_only; no cross_fold or cross_cohort tissue equivalence')
    write(folder/'COMPLETE.json',result);return result

def assign(feature_root,dictionary_folder,dest):
    root=Path(feature_root);dictionary_folder=Path(dictionary_folder);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    receipt=dest/'COMPLETE.json'
    inputs=dict(dictionary_sha256=sha(dictionary_folder/'G20.npz'),encoding_sha256=sha(root/'ENCODING_COMPLETE.json'),implementation_sha256=sha(Path(__file__)))
    if receipt_valid(receipt,inputs):return read(receipt)
    with np.load(dictionary_folder/'G20.npz') as z:state={k:z[k] for k in ['mean','std','basis','centers']}
    raw=np.load(root/'z112.float32.npy',mmap_mode='r');n=len(raw)
    # Keep all G20 distances: global-channel plateau uses the entire sorted gap.
    distances=np.empty((n,20),np.float64)
    for lo in range(0,n,512):
        x=normalize_core(raw[lo:lo+512]);p=project(x,state['mean'],state['std'],state['basis']);centers=state['centers']
        d=np.einsum('ij,ij->i',p,p)[:,None]+np.einsum('ij,ij->i',centers,centers)[None,:]-2*p@centers.T
        np.maximum(d,0,out=d);distances[lo:lo+len(x)]=d
    order=np.argsort(distances,axis=1,kind='stable')
    np.savez_compressed(dest/'assignment.npz',states=order[:,0].astype(np.int32),runner_up=order[:,1].astype(np.int32),squared_distances=distances)
    write(receipt,dict(passed=True,inputs=inputs,artifacts={'assignment.npz':sha(dest/'assignment.npz')},rows=n,
        tie_rule='stable_squared_distance_then_state_index',assignment='direct_normalized_patch_projection; not local_cluster_labels'))
    return read(receipt)
