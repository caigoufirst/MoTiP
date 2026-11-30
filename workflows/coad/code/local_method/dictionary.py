"""Reference K50 and weighted within-WSI PCA32/G20, with explicit train scope."""
from .runtime import *
single_threads()
import time
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from .image_core import canonical_sample_indices,exact_distinct_rows,nearest_centers,all_member_descriptors
from .global_core import training_weights,scaler_and_within_residual,project
from .svd_core import _canonicalize_svd_rows


def fit_local(row):
    room();start=time.monotonic();features=WORK/'datasets/features'/row['file_id'];r=read(features/'COMPLETE.json')
    if not reusable(features/'COMPLETE.json',r['input']):raise ValueError('Feature receipt invalid')
    identity=dict(feature_receipt_sha256=sha(features/'COMPLETE.json'),code_sha256=sha(__file__),seed=11,K=50,
        fit_sample_cap=20000,n_init=20,max_iter=300,tol=1e-4,algorithm='lloyd')
    dest=WORK/'datasets/local_dictionary'/row['file_id'];dest.mkdir(parents=True,exist_ok=True)
    if reusable(dest/'COMPLETE.json',identity):return read(dest/'COMPLETE.json')
    x=np.load(features/'x112_l2.float64.npy',mmap_mode='r',allow_pickle=False)
    frame=pd.read_parquet(features/'feature_mapping.parquet').sort_values('feature_row',kind='stable').reset_index(drop=True)
    if exact_distinct_rows(x)<50:raise ValueError('Less than 50 distinct normalized feature rows')
    sample=canonical_sample_indices(len(x));model=KMeans(n_clusters=50,init='k-means++',n_init=20,max_iter=300,tol=1e-4,random_state=11,copy_x=True,algorithm='lloyd')
    with threadpool_limits(limits=1):model.fit(np.ascontiguousarray(x[sample]))
    labels,distances=nearest_centers(x,model.cluster_centers_)
    descriptors,clusters=all_member_descriptors(x,labels,frame.effective_valid_tissue_area_um2.to_numpy(float),50)
    dictionary_id=object_sha(identity)
    for c in clusters:c.update(patient_id=row['patient_id'],wsi_id=row['slide_id'],local_dictionary_version=dictionary_id,role='training')
    arrays=dict(centers=model.cluster_centers_,labels=labels,distances=distances,descriptors=descriptors,fit_rows=sample)
    paths=[]
    for name,a in arrays.items():
        p=dest/(name+'.npy');np.save(p,a,allow_pickle=False);paths.append(p)
    cp=dest/'local_cluster_rows.parquet';pd.DataFrame(clusters).to_parquet(cp,index=False);paths.append(cp)
    out=dict(passed=True,input=identity,artifacts=[artifact(p) for p in paths],patient_id=row['patient_id'],at=now(),
             iterations=int(model.n_iter_),fit_rows=len(sample),valid_rows=len(x),elapsed_seconds=time.monotonic()-start,
             reached_iteration_cap=bool(model.n_iter_>=300),uses_survival_labels=False,scope='within_one_slide')
    atomic_json(dest/'COMPLETE.json',out);return out


def fit_global(rows,x,training_patients,output,*,purpose='formal_training'):
    """Training-only helper with an enforced formal analysis-lock boundary."""
    room();tr=sorted(set(map(str,training_patients)))
    if purpose=='formal_training':
        lockpath=WORK/'locks/ANALYSIS_LOCK.json'
        if not lockpath.exists():raise RuntimeError('Formal global fitting requires the complete frozen ANALYSIS_LOCK.json')
        lock=read(lockpath)
        permitted={tuple(sorted(scope['training_patient_ids'])) for scope in lock.get('training_scopes',[])}
        if lock.get('frozen') is not True or tuple(tr) not in permitted:
            raise RuntimeError('Training population is not an exact registered scope in the frozen analysis lock')
    elif purpose=='synthetic_validation':
        if any(str(p).startswith('TCGA-') for p in rows.patient_id):raise ValueError('Real cohort patients cannot enter the synthetic fitting bypass')
    else:raise ValueError('Unknown fitting purpose')
    frame=rows.copy();x=np.asarray(x,dtype=np.float64)
    if x.shape!=(len(frame),1536) or not np.isfinite(x).all():raise ValueError('Global dictionary takes only the 1536 descriptor mean columns')
    order=frame.reset_index(drop=True).sort_values(['patient_id','wsi_id','local_dictionary_version','local_id'],kind='stable').index.to_numpy()
    frame=frame.iloc[order].reset_index(drop=True);x=x[order]
    frame['role']=np.where(frame.patient_id.isin(tr),'training','old_reference')
    if not tr or not set(tr).issubset(set(frame.patient_id)):raise ValueError('Training scope mismatch')
    ix,w=training_weights(frame,{p:1 for p in tr},tr)
    mean,std,residual,constant,error=scaler_and_within_residual(frame.iloc[ix].reset_index(drop=True),x[ix],w)
    with threadpool_limits(limits=1):
        _,s,vt=np.linalg.svd(residual*np.sqrt(w[:,None]),full_matrices=False)
        vt=_canonicalize_svd_rows(vt,s)
        rank=int(sum(s>max(residual.shape)*np.finfo(float).eps*s[0]))
        if rank<32:raise RuntimeError('Training descriptor rank below 32')
        basis=vt[:32].copy();scores=project(x,mean,std,basis)
        m=KMeans(n_clusters=20,init='k-means++',n_init=20,max_iter=300,tol=1e-4,random_state=11,copy_x=True,algorithm='lloyd')
        m.fit(np.ascontiguousarray(scores[ix]),sample_weight=w)
    labels,distance=nearest_centers(scores,m.cluster_centers_)
    if np.unique(labels[ix]).size!=20:raise RuntimeError('Empty fitted global state')
    out=writable(output);out.mkdir(parents=True,exist_ok=True)
    vals=dict(mean=mean,std=std,basis=basis,centers=m.cluster_centers_,singular=s,training_rows=ix,training_weights=w)
    p=out/'dictionary.npz';np.savez_compressed(p,**vals)
    atomic_json(out/'FIT.json',dict(passed=True,purpose=purpose,training_patients=tr,training_patient_hash=object_sha(tr),
        test_patients_used_for_fit=False,training_local_rows=len(ix),rank=rank,constant_columns=constant,
        within_WSI_mean_residual_max=error,PCA_fitting='weighted within-WSI residual',assignment='absolute global standardized projection',
        artifacts=[artifact(p)],at=now(),code_sha256=sha(__file__)))
    return vals


def patch_assignment(x,dictionary,verify_distances=True):
    """Current probe representation projects individual L2 patches to frozen G20."""
    x=np.asarray(x);c=dictionary['centers'];n=len(x)
    labels=np.empty(n,np.int32);runner=labels.copy();gap=np.empty(n,float);d2=np.empty((n,20),float)
    norm=np.einsum('ij,ij->i',c,c);maximum=0.
    for start in range(0,n,256):
        stop=min(n,start+256);z=project(x[start:stop],dictionary['mean'],dictionary['std'],dictionary['basis'])
        d=np.einsum('ij,ij->i',z,z)[:,None]+norm[None,:]-2*z@c.T;np.maximum(d,0,out=d)
        if verify_distances:
            direct=np.zeros_like(d,dtype=np.longdouble)
            for j in range(32):
                delta=z[:,j,None].astype(np.longdouble)-c[None,:,j].astype(np.longdouble);direct+=delta*delta
            gamma=72*np.finfo(float).eps/(1-72*np.finfo(float).eps)
            bound=gamma*(np.einsum('ij,ij->i',z,z)[:,None]+norm[None,:]+2*abs(z)@abs(c).T)+np.finfo(float).eps*abs(direct.astype(float))
            if not np.all(abs(d-direct.astype(float))<=bound):raise AssertionError('Full20 distances exceed rounding bound')
            if not np.array_equal(np.argmin(d,axis=1),np.argmin(direct,axis=1)):raise AssertionError('Independent full20 labels disagree')
            maximum=max(maximum,float(abs(d-direct.astype(float)).max()))
        rank=np.argsort(d,axis=1,kind='stable');labels[start:stop]=rank[:,0];runner[start:stop]=rank[:,1]
        gap[start:stop]=d[np.arange(stop-start),rank[:,1]]-d[np.arange(stop-start),rank[:,0]];d2[start:stop]=d
    return dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2,
                independent_longdouble_verified=bool(verify_distances),max_distance_error=maximum)
