"""Immutable training-scope dictionary -> complete patient input provider."""
from .runtime import *
single_threads()
from collections import OrderedDict
import fcntl
import numpy as np
import pandas as pd
from .dictionary import fit_global,patch_assignment
from .graph_build import parents
from .reusable_geometry import patch_pairs,windows_from_cache
from .measurement_binding import coarse_only,bind_coarse
from .full_measurement import measure
from .cohort_scopes import normalized_clinical
from .compact_cache import write as write_compact,load as load_compact


class FeatureProvider:
    def __init__(self,lock_path=None,workers=0):
        self.lock_path=Path(lock_path or WORK/'locks/ANALYSIS_LOCK.json');self.lock=read(self.lock_path)
        if self.lock.get('frozen') is not True or self.lock.get('complete_analysis_lock') is not True:
            raise ValueError('Formal provider requires sealed complete analysis lock')
        for a in self.lock['source_tables']:
            if not Path(a['path']).is_file() or Path(a['path']).stat().st_size!=a['bytes'] or sha(a['path'])!=a['sha256']:
                raise ValueError('Frozen clinical/source table changed: '+a['path'])
        for a in self.lock['implementation_files']:
            if sha(a['path'])!=a['sha256']:raise ValueError('Implementation changed after final analysis seal: '+a['path'])
        gate=read(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json')
        if gate.get('passed') is not True or gate['code']['sha256']!=sha(Path(__file__).with_name('reusable_geometry.py')):
            raise ValueError('Current independent full-graph cache equivalence required')
        self.rows=self.lock['cohort']['selected_slides'];self.rows=sorted(self.rows,key=lambda r:r['patient_id'])
        self.patient_ids=tuple(r['patient_id'] for r in self.rows)
        if list(self.patient_ids)!=self.lock['cohort']['included_patient_ids']:raise ValueError('Locked patient/slide identity mismatch')
        raw=pd.read_csv(WORK/'audit/patient_intake.tsv',sep='\t');raw=raw[raw.patient_id.isin(self.patient_ids)]
        self.patients=normalized_clinical(raw).loc[list(self.patient_ids)]
        self.y=np.array(list(zip(self.patients.event.astype(bool),self.patients.time)),dtype=[('event',bool),('time',float)])
        self.permitted={tuple(sorted(s['training_patient_ids'])) for s in self.lock['training_scopes']}
        self.full_scopes=set(self.lock['full_measurement_scope_ids'])
        compact_gate=read(WORK/'audit/COMPACT_INPUT_VALIDATION.json')
        if not self.lock['storage_policy']['retire_regenerable_deep_graphs'] or not compact_gate['passed'] or compact_gate['provider']['sha256']!=sha(__file__):
            raise ValueError('Current independently validated compact-input storage contract required')
        self.data_cache=OrderedDict();self.dictionary_cache={};self.loaded_clusters=None
        if workers not in range(5):raise ValueError('At most four isolated patient measurement workers per outer fold')
        self.workers=int(workers);self.pool=None

    def batch(self,tr,*,full=False):
        self.dictionary(tr)
        if self.workers<2:
            for i in range(len(self.rows)):
                p=self.physical(tr,i,full=full);yield i,p['summary'],p['receipt']['sha256']
            return
        if self.pool is None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from .provider_pool import initialize
            self.pool=ProcessPoolExecutor(max_workers=self.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(self.lock_path),))
        from .provider_pool import materialize
        for result in self.pool.map(materialize,[(list(map(int,tr)),i,full) for i in range(len(self.rows))],chunksize=1):yield result

    def close(self):
        if self.pool is not None:self.pool.shutdown(wait=True);self.pool=None

    def scope(self,tr):
        ids=tuple(sorted(self.patient_ids[int(i)] for i in tr))
        if len(set(tr))!=len(tr) or ids not in self.permitted:raise ValueError('Unregistered fitting population')
        return object_sha(ids),ids

    def dictionary(self,tr):
        scope,ids=self.scope(tr)
        if scope in self.dictionary_cache:return self.dictionary_cache[scope]
        if self.loaded_clusters is None:
            frames=[];features=[];receipts=[]
            for r in self.rows:
                dd=WORK/'datasets/local_dictionary'/r['file_id'];rp=dd/'COMPLETE.json';receipt=read(rp)
                if not reusable(rp,receipt['input']):raise ValueError('Invalid input K50 dictionary '+r['file_id'])
                f=pd.read_parquet(dd/'local_cluster_rows.parquet');x=np.load(dd/'descriptors.npy')
                if x.shape!=(len(f),3072) or set(f.patient_id)!={r['patient_id']}:raise ValueError('Descriptor identity mismatch')
                frames.append(f);features.append(x[:,:1536]);receipts.append(artifact(rp))
            self.loaded_clusters=(pd.concat(frames,ignore_index=True),np.vstack(features),receipts)
        frame,x,receipts=self.loaded_clusters
        identity=dict(scope_id=scope,training_patient_ids=list(ids),descriptor_receipts=receipts,code_sha256=sha(Path(__file__).with_name('dictionary.py')))
        dictionary_id=object_sha(identity);dest=WORK/'models/dictionaries'/dictionary_id;dest.mkdir(parents=True,exist_ok=True)
        with (dest/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            rp=dest/'COMPLETE.json'
            if reusable(rp,identity):
                with np.load(dest/'dictionary.npz') as z:values={k:z[k] for k in z.files}
            else:
                if rp.exists():raise ValueError('Invalid committed dictionary; isolate before resuming')
                fit_input=dest/'FIT_INPUT.json';fit_record=dest/'FIT.json'
                if fit_input.exists():
                    if read(fit_input)!=clean(identity):raise ValueError('Dictionary checkpoint inputs changed')
                elif fit_record.exists():raise ValueError('Dictionary fit lacks source identity checkpoint')
                else:atomic_json(fit_input,identity)
                if fit_record.exists():
                    record=read(fit_record)
                    valid=record.get('passed') is True and record['purpose']=='formal_training' and record['training_patients']==list(ids) and record['code_sha256']==identity['code_sha256']
                    valid=valid and all(Path(a['path']).is_file() and Path(a['path']).stat().st_size==a['bytes'] and sha(a['path'])==a['sha256'] for a in record['artifacts'])
                    if not valid:raise ValueError('Incomplete or corrupt saved dictionary fit')
                    with np.load(dest/'dictionary.npz') as z:values={k:z[k] for k in z.files}
                else:values=fit_global(frame,x,ids,dest,purpose='formal_training')
                atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(dest/'FIT.json'),artifact(dest/'dictionary.npz')],at=now()))
        result=dict(id=dictionary_id,directory=dest,values=values,scope_id=scope,training_patient_ids=ids)
        self.dictionary_cache[scope]=result;return result

    def physical(self,tr,index,*,full=False):
        scope,ids=self.scope(tr)
        if scope in self.full_scopes:return self._physical_dense(tr,index,full=full)
        if full:raise ValueError('AP/panel input requested outside a registered complete-measurement scope')
        d=self.dictionary(tr);row=self.rows[int(index)];out=WORK/'datasets/compact_backbone_inputs_v2'/d['id']/row['file_id'];out.mkdir(parents=True,exist_ok=True)
        feature=WORK/'datasets/features'/row['file_id'];fr=read(feature/'COMPLETE.json')
        if not reusable(feature/'COMPLETE.json',fr['input']):raise ValueError('Source feature integrity failed')
        ip=dict(dictionary_receipt=artifact(d['directory']/'COMPLETE.json'),feature_receipt=artifact(feature/'COMPLETE.json'),scope_id=scope,
                provider_sha256=sha(__file__),geometry_receipt=artifact(patch_pairs(row)/'COMPLETE.json'),
                storage_contract='deep_backbone_complete_compact_features_v2',compact_code=artifact(Path(__file__).with_name('compact_cache.py')))
        rp=out/'COMPLETE.json'
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if not reusable(rp,ip):
                if rp.exists():raise ValueError('Committed compact model input changed')
                transient=WORK/'datasets/representations'/d['id']/row['file_id'];declaration=transient/'TRANSIENT_DECLARATION.json'
                if transient.exists() and not declaration.exists():raise ValueError('Preexisting non-transient assets cannot be retired')
                if declaration.exists():
                    if read(declaration)['input']!=clean(ip):raise ValueError('Transient cache source changed')
                else:atomic_json(declaration,dict(input=ip,at=now(),declared_before_computation=True,deep_backbone_only=True))
                p=self._physical_dense(tr,index,full=False);summary=p['summary']
                source_receipt=read(p['root']/'measurement/COARSE_COMPLETE.json')
                if not reusable(p['root']/'measurement/COARSE_COMPLETE.json',source_receipt['input']):raise ValueError('Cannot compact an unverified measured graph')
                compact_artifacts=write_compact(summary,p['assignment'],out)
                # This is a historical checksum manifest, explicitly not a
                # promise that reproducible transient files remain present.
                manifest=dict(measured_input=source_receipt,source=ip,graph_receipts=[artifact(p['root']/sub/'COMPLETE.json') for sub in ['parents','windows']],
                              assignment_validation=read(p['root']/'ASSIGNMENT_COMPLETE.json'),independent_recomputation_gate=artifact(WORK/'audit/COMPACT_INPUT_VALIDATION.json'),
                              retired_files_are_transient_not_expected_delivery_assets=True,at=now())
                atomic_json(out/'REGENERATION_MANIFEST.json',manifest)
                atomic_json(rp,dict(passed=True,input=ip,artifacts=compact_artifacts+[artifact(out/'REGENERATION_MANIFEST.json')],at=now(),
                                  all_coarse_coordinates_retained=True,AP_not_consumed_by_this_training_scope=True))
                transient=(WORK/'datasets/representations'/d['id']/row['file_id']).resolve()
                if p['root'].resolve()!=transient or not transient.is_relative_to(WORK/'datasets/representations') or scope in self.full_scopes:raise AssertionError('Transient cache retirement boundary failed')
                shutil.rmtree(transient)
                atomic_json(out/'CACHE_RETIREMENT.json',dict(at=now(),transient_directory=str(transient),removed=True,retained_feature_receipt=artifact(rp),original_source_features_retained=True,
                            authorization='EXPERIMENT_PLAN storage section: new-run reproducible caches after completion receipt, recoverable source and independent replay'))
            summary,states=load_compact(out)
            return dict(root=out,summary=summary,receipt=artifact(rp),dictionary_id=d['id'],kind='compact_backbone_input',assignment=states)

    def _physical_dense(self,tr,index,*,full=False):
        d=self.dictionary(tr);row=self.rows[int(index)];root=WORK/'datasets/representations'/d['id']/row['file_id'];root.mkdir(parents=True,exist_ok=True)
        with (root/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            feature=WORK/'datasets/features'/row['file_id'];fr=read(feature/'COMPLETE.json')
            if not reusable(feature/'COMPLETE.json',fr['input']):raise ValueError('Feature integrity failed '+row['file_id'])
            ip=dict(dictionary_receipt=artifact(d['directory']/'COMPLETE.json'),feature_receipt=artifact(feature/'COMPLETE.json'),
                    code_sha256=sha(Path(__file__).with_name('dictionary.py')))
            rp=root/'ASSIGNMENT_COMPLETE.json';ap=root/'assignment.npz'
            if not reusable(rp,ip):
                if rp.exists():raise ValueError('Assignment receipt invalid; preserve committed assets')
                x=np.load(feature/'x112_l2.float64.npy',mmap_mode='r');values=patch_assignment(x,d['values'],verify_distances=True)
                np.savez_compressed(ap,**{k:v for k,v in values.items() if isinstance(v,np.ndarray)})
                atomic_json(rp,dict(passed=True,input=ip,artifacts=[artifact(ap)],independent_longdouble_verified=values['independent_longdouble_verified'],
                                   max_distance_error=values['max_distance_error'],at=now()))
            with np.load(ap) as z:assignment={k:z[k] for k in z.files}
            task=parents(row,assignment['labels'],root/'parents',d['id'])
            geom=patch_pairs(row);windows_from_cache(task,root/'windows',geom)
            summary=coarse_only(task,root/'windows',root/'measurement')
            receipt=root/'measurement/COARSE_COMPLETE.json'
            if full:
                measure(task,root/'windows',root/'measurement');summary=read(root/'measurement/measurements.json');receipt=root/'measurement/COMPLETE.json'
            return dict(root=root,task=task,summary=summary,receipt=artifact(receipt),assignment=assignment,dictionary_id=d['id'])

    def __call__(self,tr):
        scope,_=self.scope(tr)
        if scope in self.data_cache:
            self.data_cache.move_to_end(scope);return self.data_cache[scope]
        d=self.dictionary(tr);summaries=[];receipts=[]
        for i,summary,receipt in self.batch(tr):
            row=self.rows[i];summaries.append(summary);receipts.append(receipt)
            log('training_scope_physical_inputs',scope=scope,patient_id=row['patient_id'],done=i+1,total=len(self.rows))
        data=bind_coarse(self.patient_ids,self.patients,self.y,summaries,tr,d['id'],receipts)
        data.verify_scope(tr);self.data_cache[scope]=data
        while len(self.data_cache)>2:self.data_cache.popitem(last=False)
        return data

    def full_summaries(self,tr):
        return [summary for _,summary,_ in self.batch(tr,full=True)]
