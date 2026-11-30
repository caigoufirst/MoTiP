"""Verified, patient-scoped dictionaries and measurement storage for nested fits."""
from pathlib import Path
import gzip,hashlib,json,pickle,time
import numpy as np
import pandas as pd
from common import read,write,sha,receipt_valid,room,log
from dictionary import fit as fit_dictionary
from algorithms.encoder_primitives import normalize_core
from algorithms.global_primitives import project
from graphs import native,open_support

def scope_key(ids):return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:24]

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.pending')
    with gzip.open(tmp,'wb',compresslevel=3) as f:pickle.dump(value,f,protocol=5)
    tmp.replace(path)

def load(path):
    with gzip.open(path,'rb') as f:return pickle.load(f)

def stack(measurements):
    return {k:np.stack([r[k] for r in measurements]) for k in ['area','den','coverage','concentration','valid','empty']}

class Provider:
    def __init__(self,c):
        from release import verify_release
        verify_release(c)
        self.c=c;self.root=Path(c['work_root']);self.assets=Path(c['output_root'])
        self.lock=read(self.root/'locks/ANALYSIS_LOCK.json')
        assert self.lock['formal_training_authorized'] and self.lock['shared_implementation_release_sha256']
        self.clinical=pd.read_csv(self.root/'audit/PATIENTS_FINAL.tsv',sep='\t',keep_default_na=True).set_index('patient_id',drop=False)
        self.records={r['patient_id']:r for r in read(self.root/'audit/COHORT_FEATURES.json')['included']}
        assert sorted(self.records)==self.lock['included_patient_ids'];native(c)
        self.code_identity=self.lock['shared_implementation_code_sha256'];self.verified=set();self.dictionaries={};self.supports={}

    def table(self,ids):return self.clinical.loc[list(ids)].reset_index(drop=True)

    def children(self,ids):
        key=scope_key(ids);scope=self.lock['training_scopes'][key]
        assert sorted(ids)==scope['training_ids']
        if not scope.get('children'):raise RuntimeError('Unregistered deeper training scope requested')
        return scope['children']

    def dictionary(self,ids):
        ids=sorted(ids);key=scope_key(ids)
        assert key in self.lock['training_scopes'] and self.lock['training_scopes'][key]['training_ids']==ids
        if key in self.dictionaries:return self.dictionaries[key]
        folder=self.assets/'training_scopes'/self.code_identity[:16]/key/'dictionary'
        fit_dictionary(self.c,[self.records[p] for p in ids],folder,dict(training_ids=ids,evaluation_ids=[],scope_id=key,analysis_lock_sha256=sha(self.root/'locks/ANALYSIS_LOCK.json')))
        self.dictionaries[key]=folder
        return folder

    def verify_patient(self,patient):
        if patient in self.verified:return
        root=Path(self.records[patient]['feature_root'])
        for name in ['QC_COMPLETE.json','ENCODING_COMPLETE.json']:
            assert receipt_valid(root/name,read(root/name)['inputs']),f'patient input hash failed: {patient}/{name}'
        source=read(root/'SOURCE.json');stat=Path(source['path']).stat()
        assert stat.st_size==source['bytes'] and stat.st_mtime_ns==source['mtime_ns']
        self.verified.add(patient)

    def support(self,patient):
        self.verify_patient(patient)
        if patient not in self.supports:
            for s in self.supports.values():s.handle.close()
            self.supports.clear();source=open_support(self.c,self.records[patient]['feature_root']);source.primitives();self.supports[patient]=source
        return self.supports[patient]

    def labels(self,ids,patient,full_distances=False):
        self.verify_patient(patient)
        dictionary=self.dictionary(ids);root=Path(self.records[patient]['feature_root'])
        with np.load(dictionary/'G20.npz') as a:state={k:a[k] for k in ['mean','std','basis','centers']}
        raw=np.load(root/'z112.float32.npy',mmap_mode='r');labels=np.empty(len(raw),np.int32);runner=labels.copy()
        distance=np.empty((len(raw),20),float) if full_distances else None
        for lo in range(0,len(raw),512):
            z=project(normalize_core(raw[lo:lo+512]),state['mean'],state['std'],state['basis']);centers=state['centers']
            d=np.einsum('ij,ij->i',z,z)[:,None]+np.einsum('ij,ij->i',centers,centers)[None,:]-2*z@centers.T;np.maximum(d,0,out=d)
            order=np.argsort(d,axis=1,kind='stable');labels[lo:lo+len(z)]=order[:,0];runner[lo:lo+len(z)]=order[:,1]
            if full_distances:
                direct=np.zeros_like(d,dtype=np.longdouble)
                for j in range(z.shape[1]):
                    delta=z[:,j,None].astype(np.longdouble)-centers[None,:,j].astype(np.longdouble);direct+=delta*delta
                eps=np.finfo(float).eps;gamma=72*eps/(1-72*eps)
                bound=gamma*(np.einsum('ij,ij->i',z,z)[:,None]+np.einsum('ij,ij->i',centers,centers)[None,:]+2*abs(z)@abs(centers).T)+eps*abs(direct.astype(float))
                assert np.all(abs(d-direct.astype(float))<=bound),'G20_distance_roundoff_bound'
                assert np.array_equal(order[:,:2],np.argsort(direct,axis=1,kind='stable')[:,:2]),'G20_original_or_runner_up_longdouble_disagreement'
                distance[lo:lo+len(z)]=d
        return labels,runner,distance

    def measurement(self,ids,patient):
        dictionary=self.dictionary(ids);key=scope_key(ids);root=Path(self.records[patient]['feature_root'])
        assert patient in self.lock['training_scopes'][key]['measurement_patient_ids']
        out=self.assets/'training_scopes'/self.code_identity[:16]/key/'measurements'/patient;out.mkdir(exist_ok=True,parents=True)
        inputs=dict(dictionary_sha256=sha(dictionary/'G20.npz'),QC_receipt_sha256=sha(root/'QC_COMPLETE.json'),
            encoding_receipt_sha256=sha(root/'ENCODING_COMPLETE.json'),code_identity=self.code_identity)
        if receipt_valid(out/'COMPLETE.json',inputs):return load(out/'features.pkl.gz')
        room(self.c);labels,runner,_=self.labels(ids,patient)
        source=self.support(patient);graph=source.rebuild(labels,'scope_'+key)
        measurements=graph.base_features;dump(out/'features.pkl.gz',measurements)
        np.savez_compressed(out/'patch_states.npz',states=labels,runner_up=runner)
        files=['features.pkl.gz','patch_states.npz']
        if key in {f['scope_id'] for f in self.lock['outer_folds']}:
            from matching import covariates
            dump(out/'all_source_edge_covariates.pkl.gz',covariates(graph,None,self.records[patient]['slide_id']));files.append('all_source_edge_covariates.pkl.gz')
        write(out/'COMPLETE.json',dict(passed=True,inputs=inputs,artifacts={f:sha(out/f) for f in files},
            patient_id=patient,training_ids=sorted(ids),patient_role='training' if patient in ids else 'heldout',
            graph_hash=graph.graph_hash,input_hash=graph.input_hash,performance=graph.performance))
        return measurements

    def measurements(self,ids,patients):return [self.measurement(ids,p) for p in patients]
    def features(self,ids,patients):return stack(self.measurements(ids,patients))

    def record_attempts(self,ids,name,attempts):
        write(self.root/'models'/self.code_identity[:16]/scope_key(ids)/(name+'_ATTEMPTS.json'),
            dict(training_ids=sorted(ids),name=name,attempts=attempts))

    def cached(self,ids,name,build):
        folder=self.root/'models'/self.code_identity[:16]/scope_key(ids);folder.mkdir(exist_ok=True,parents=True)
        path=folder/(name+'.pkl.gz');receipt=folder/(name+'.json')
        inputs=dict(training_ids=sorted(ids),code_identity=self.code_identity,analysis_lock_sha256=sha(self.root/'locks/ANALYSIS_LOCK.json'),name=name)
        if receipt_valid(receipt,inputs):return load(path)
        room(self.c);start=time.monotonic();log('FIT_START',scope=scope_key(ids),name=name,n=len(ids))
        try:
            value=build();value['training_ids']=sorted(ids);value['scope_id']=scope_key(ids)
            dump(path,value);write(receipt,dict(passed=True,inputs=inputs,artifacts={path.name:sha(path)},seconds=time.monotonic()-start))
            log('FIT_COMPLETE',scope=scope_key(ids),name=name,seconds=time.monotonic()-start)
            return value
        except Exception as e:
            write(folder/(name+f'.FAILURE_{time.time_ns()}.json'),dict(inputs=inputs,error=repr(e),seconds=time.monotonic()-start));raise
