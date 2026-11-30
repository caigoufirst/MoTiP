"""Immutable patient physical states and exactly identified full-model forwards."""
from .runtime import *
single_threads()
import fcntl
import pickle
import numpy as np
import pandas as pd
from .graph_build import parents
from .reusable_geometry import patch_pairs,windows_from_cache
from .relation_measurement import rewrite_windows,restore_windows
from .measurement_binding import coarse_only
from .full_measurement import measure
from .complete_model import bound_single,forward
from .model_procedure import dump_pickle


class StateStore:
    def __init__(self,provider,tr,index):
        self.provider=provider;self.tr=np.asarray(tr,int);self.index=int(index);self.row=provider.rows[self.index]
        self.base=provider.physical(tr,index,full=True);self.template=provider(tr);self.labels=self.base['assignment']['labels'].astype(np.int32)
        self.frame=pd.read_parquet(self.base['root']/'parents/patch_region_mapping.parquet')
        self.baseline_id=object_sha(dict(patient_id=self.row['patient_id'],wsi_id=self.row['slide_id'],dictionary_id=self.base['dictionary_id'],
                                      labels_sha256=array_sha(self.labels),patch_ids_sha256=array_sha(self.frame.patch_id.to_numpy(str))))
        self.base_state=dict(state_id=self.baseline_id,root=self.base['root'],summary=self.base['summary'],task=self.base['task'],receipt=self.base['receipt'],kind='baseline')
        self.output=WORK/'datasets/physical_states'/self.base['dictionary_id']/self.row['patient_id'];self.output.mkdir(parents=True,exist_ok=True)
        self.code={n:sha(Path(__file__).with_name(n)) for n in ['state_store.py','reusable_geometry.py','geometry_exact.py','relation_measurement.py','measurement_binding.py','full_measurement.py']}

    def identity(self,kind,**operation):
        return dict(original_physical_id=self.baseline_id,patient_id=self.row['patient_id'],wsi_id=self.row['slide_id'],dictionary_id=self.base['dictionary_id'],kind=kind,**operation)

    def tissue(self,indices,new_labels):
        ix=np.asarray(indices,int);values=np.asarray(new_labels,int)
        if ix.shape!=values.shape or len(set(ix))!=len(ix) or (len(ix) and (ix.min()<0 or ix.max()>=len(self.labels))):raise ValueError('Malformed tissue state')
        if np.any((values<0)|(values>=20)):raise ValueError('Replacement state outside local G20')
        actual=values!=self.labels[ix];ix=ix[actual];values=values[actual];order=np.argsort(ix);ix=ix[order];values=values[order]
        if not len(ix):return self.base_state
        ip=self.identity('tissue',indices=ix.tolist(),replacement_labels=values.tolist());sid=object_sha(ip);out=self.output/sid
        def construct():
            labels=self.labels.copy();labels[ix]=values
            task=parents(self.row,labels,out/'parents',self.base['dictionary_id']+'|'+sid)
            windows_from_cache(task,out/'windows',patch_pairs(self.row))
            return task
        return self.materialize(ip,construct)

    def relation(self,operations):
        ops=sorted([dict(a=min(int(q['a']),int(q['b'])),b=max(int(q['a']),int(q['b'])),before=int(q['before']),after=int(q['after'])) for q in operations],
                   key=lambda q:(q['a'],q['b'],q['before'],q['after']))
        if not ops:return self.base_state
        ip=self.identity('relation',operations=ops);sid=object_sha(ip);out=self.output/sid
        def construct():
            if not (out/'parents').exists():(out/'parents').symlink_to(self.base['root']/'parents',target_is_directory=True)
            task=self.base['task'];rewrite_windows(task,self.base['root']/'windows',out/'windows',ops)
            return task
        return self.materialize(ip,construct)

    def materialize(self,identity,construct):
        sid=object_sha(identity);out=self.output/sid;out.mkdir(parents=True,exist_ok=True);rp=out/'STATE_COMPLETE.json'
        ip=dict(physical_identity=identity,code=self.code,baseline_receipt=self.base['receipt'])
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if not reusable(rp,ip):
                if rp.exists():raise ValueError('Committed patient state changed; isolate, do not overwrite')
                task=construct();coarse_only(task,out/'windows',out/'measurement');measure(task,out/'windows',out/'measurement')
                atomic_json(out/'physical_identity.json',identity);atomic_json(out/'task.json',task)
                atomic_json(rp,dict(passed=True,input=ip,artifacts=[artifact(p) for p in [out/'physical_identity.json',out/'task.json',out/'parents/COMPLETE.json',out/'windows/COMPLETE.json',out/'measurement/COMPLETE.json']],
                                   at=now(),survival_forward_computed=False))
        self.verify_measured_state(out)
        return dict(state_id=sid,root=out,summary=read(out/'measurement/measurements.json'),task=read(out/'task.json'),receipt=artifact(rp),kind=identity['kind'])

    @staticmethod
    def verify_measured_state(root):
        # Nested receipt files alone do not prove their recorded data are intact.
        root=Path(root)
        for rp in [root/'parents/COMPLETE.json',root/'windows/COMPLETE.json',root/'measurement/COMPLETE.json',*sorted((root/'windows/chunks').glob('*.json'))]:
            receipt=read(rp)
            if not reusable(rp,receipt['input']):raise ValueError('State artifact integrity failure: '+str(rp))

    def restore(self,state):
        if state['kind']=='baseline':return self.base_state
        ip=self.identity('restore',from_state_id=state['state_id']);sid=object_sha(ip);out=self.output/sid
        def construct():
            if state['kind']=='tissue':
                actual=pd.read_parquet(state['root']/'parents/patch_region_mapping.parquet').final_global_state.to_numpy(np.int32)
                manifest=read(state['root']/'physical_identity.json');ix=np.asarray(manifest['indices'],int)
                if not np.array_equal(actual[ix],manifest['replacement_labels']):raise ValueError('Edited tissue state does not match saved applied mask')
                actual[ix]=self.labels[ix]
                if not np.array_equal(actual,self.labels):raise AssertionError('Actual tissue inverse did not restore original labels')
                task=parents(self.row,actual,out/'parents',self.base['dictionary_id']+'|actual_restore|'+sid)
                windows_from_cache(task,out/'windows',patch_pairs(self.row))
            else:
                if not (out/'parents').exists():(out/'parents').symlink_to(self.base['root']/'parents',target_is_directory=True)
                task=self.base['task'];restore_windows(task,state['root']/'windows',out/'windows')
            return task
        result=self.materialize(ip,construct)
        if object_sha(result['summary'])!=object_sha(self.base['summary']):raise AssertionError('Restored complete physical measurements differ from original')
        return result

    def predict(self,model,state):
        if self.row['patient_id'] in model['training_patient_ids']:raise ValueError('Formal perturbation cannot evaluate a fitted patient')
        self.verify_measured_state(state['root'])
        model_hash=hashlib.sha256(pickle.dumps(model,protocol=5)).hexdigest()
        identity=dict(model_id=model['model_id'],model_parameters_sha256=model_hash,state_receipt=state['receipt'],
                      patient_id=self.row['patient_id'],dictionary_id=self.base['dictionary_id'],original_physical_id=self.baseline_id,
                      forward_code=artifact(Path(__file__).with_name('complete_model.py')))
        out=WORK/'results/forwards'/model['model_id']/self.row['patient_id']/state['state_id'];out.mkdir(parents=True,exist_ok=True);rp=out/'COMPLETE.json'
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            if reusable(rp,identity):
                with (out/'forward.pkl').open('rb') as f:return pickle.load(f)
            if rp.exists():raise ValueError('Committed forward identity/checksum changed')
            attempt=out/'attempts'/(now().replace(':','-')+'.json');atomic_json(attempt,dict(at=now(),input=identity,status='started',logical_state_charge=state['state_id']))
            data=bound_single(self.template,self.index,state['summary'],state['receipt']['sha256'])
            prediction=forward(model,data,[state['summary']],[0]);prediction.update(patient_id=self.row['patient_id'],state_id=state['state_id'],model_id=model['model_id'],dictionary_id=self.base['dictionary_id'],baseline_physical_id=self.baseline_id,
                risk730_supported=model['risk730_supported'],state_receipt=state['receipt'])
            fp=out/'forward.pkl';dump_pickle(fp,prediction)
            atomic_json(out/'prediction.json',dict(patient_id=self.row['patient_id'],state_id=state['state_id'],model_id=model['model_id'],eta=float(prediction['eta'][0]),risk730=float(prediction['risk730'][0]),risk730_supported=model['risk730_supported'],
                        complete_eta_accounting=prediction['complete_eta_accounting'],baseline_physical_id=self.baseline_id,input=identity,at=now()))
            atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(fp),artifact(out/'prediction.json')],at=now()))
            atomic_json(attempt,dict(at=now(),input=identity,status='completed',logical_state_charge=state['state_id'],receipt=artifact(rp)))
            return prediction
