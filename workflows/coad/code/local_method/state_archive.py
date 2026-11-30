"""One compact measurement/edit record per actual state, CT/T read separately.

Archival readouts never select targets, models, patients or thresholds. Existing
verified forwards are reused. No new intervention states are introduced here.
"""
from .runtime import *
single_threads()
import gzip
import pickle
import numpy as np
from .stable_state_store import StateStore
from .response_accounting import account
from .model_identity import fingerprint


def archive_patient(provider,models,fold,index,patient_folder,*,state_output=None,destination=None):
    pid=provider.patient_ids[int(index)];folder=Path(patient_folder);patient_receipt=folder/'PATIENT_COMPLETE.json';r=read(patient_receipt)
    if not reusable(patient_receipt,r['input']):raise ValueError('Completed patient tasks required before archival readouts')
    store=StateStore(provider,fold['train'],index)
    if state_output is not None:store.output=Path(state_output)
    plan=read(r['input']['plan']['path']);target=plan['target'];out=writable(destination or WORK/'results/state_archives'/('fold_'+str(fold['fold']))/pid);out.mkdir(parents=True,exist_ok=True)
    identity=dict(patient_receipt=artifact(patient_receipt),models={k:fingerprint(v) for k,v in models.items()},code=artifact(__file__))
    complete=out/'ARCHIVE_COMPLETE.json'
    if reusable(complete,identity):return read(complete)
    if complete.exists():raise ValueError('Committed state archive changed')
    states=[store.base_state]
    for rp in sorted(store.output.glob('*/STATE_COMPLETE.json')):
        record=read(rp)
        if not reusable(rp,record['input']):raise ValueError('Invalid measured state before archival')
        physical=record['input']['physical_identity']
        if physical['original_physical_id']!=store.baseline_id or physical['patient_id']!=pid:raise ValueError('Wrong patient/baseline in state archive')
        states.append(dict(state_id=rp.parent.name,root=rp.parent,summary=read(rp.parent/'measurement/measurements.json'),task=read(rp.parent/'task.json'),receipt=artifact(rp),kind=physical['kind']))
    baseline={kind:store.predict(model,store.base_state) for kind,model in models.items()};receipts=[]
    for state in states:
        room();sid=state['state_id'];dest=out/'states'/sid;dest.mkdir(parents=True,exist_ok=True);rp=dest/'COMPLETE.json';ip=dict(parent=object_sha(identity),physical_receipt=state['receipt'])
        if reusable(rp,ip):receipts.append(artifact(rp));continue
        if rp.exists():raise ValueError('Committed compact state changed')
        edit=read(state['root']/'physical_identity.json') if state['kind']!='baseline' else dict(kind='baseline',original_physical_id=sid,patient_id=pid,dictionary_id=store.base['dictionary_id'])
        if state['kind']=='tissue':edit=dict(edit,original_labels=store.labels[np.asarray(edit['indices'],int)].tolist())
        atomic_json(dest/'EDIT_RECORD.json',dict(edit=edit,baseline_receipt=store.base_state['receipt'],feature_mapping=artifact(WORK/'datasets/features'/store.row['file_id']/'feature_mapping.parquet'),
            shared_geometry=artifact(WORK/'datasets/patch_geometry_v2'/store.row['file_id']/'COMPLETE.json'),no_shared_assets_copied=True))
        path=dest/'features.pkl.gz';tmp=path.with_name(path.name+'.pending')
        with tmp.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as z:pickle.dump(state['summary'],z,protocol=5)
            raw.flush();os.fsync(raw.fileno())
        os.replace(tmp,path)
        with gzip.open(path,'rb') as z:restored=pickle.load(z)
        if object_sha(restored)!=object_sha(state['summary']):raise AssertionError('Archived full features changed')
        refs=[]
        for kind,model in models.items():
            prediction=store.predict(model,state);account(model,baseline[kind],prediction,store.base['summary'],state['summary'],target,out/'ledgers'/kind/sid)
            refs.append(dict(kind=kind,forward=artifact(WORK/'results/forwards'/model['model_id']/pid/sid/'COMPLETE.json'),ledger=artifact(out/'ledgers'/kind/sid/'COMPLETE.json')))
        atomic_json(dest/'MODEL_READINGS.json',dict(readings=refs,selection_or_primary_analysis_changed=False,archival_readouts_only=True))
        atomic_json(rp,dict(passed=True,input=ip,artifacts=[artifact(dest/n) for n in ('features.pkl.gz','EDIT_RECORD.json','MODEL_READINGS.json')]+[a[key] for a in refs for key in ('forward','ledger')],at=now()))
        receipts.append(artifact(rp))
    atomic_json(complete,dict(passed=True,input=identity,artifacts=receipts,at=now(),unique_physical_states=len(states),CT_T_readouts_for_every_saved_state=True,
        additional_intervention_states_created=False,GPU_used=False,dense_graphs_retained_as_reconstructible_audit_cache=True))
    return read(complete)
