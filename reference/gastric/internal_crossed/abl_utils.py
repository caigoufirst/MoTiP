"""ABL266 shared IO, resource gates and immutable artifact receipts."""
from common import *
import shutil, resource, subprocess, traceback, gc

PLAN=read(RUN/'plan/CONFIG.json')
H=Path(PLAN['historical_run'])
PRIMARY=PLAN['models'][0]['model_identity']
PATIENTS=PLAN['patients']

def arrays(path):
    with np.load(track(path),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def available_memory():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024

def resource_gate(stage,expected_bytes,workers=2,peak_bytes=5*2**30):
    free=shutil.disk_usage(RUN).free;mem=available_memory()
    storage=int(expected_bytes*1.2)+20_000_000_000
    budget=min(int(.8*mem),mem-32*2**30)
    admitted=min(workers,8,max(0,budget//max(1,int(peak_bytes*1.25))))
    result=dict(passed=free>=storage and admitted>=1,at=now(),free_bytes=free,
      expected_remaining_bytes=int(expected_bytes),storage_margin=1.2,reserve_disk_bytes=20_000_000_000,
      required_free_bytes=storage,available_RAM_bytes=mem,memory_budget_bytes=budget,
      minimum_RAM_reserve_bytes=32*2**30,observed_peak_bytes=peak_bytes,peak_safety_multiplier=1.25,
      requested_workers=workers,admitted_workers=admitted,worker_ceiling=8,numeric_threads=1)
    js(OUT/('RESOURCE_GATE_'+stage+'.json'),result)
    assert result['passed'],result
    return result

def file_records(folder,exclude=()):
    return [dict(path=str(p.relative_to(folder)),bytes=p.stat().st_size,sha256=sha(p))
      for p in sorted(Path(folder).rglob('*')) if p.is_file() and str(p.relative_to(folder)) not in exclude and not p.name.endswith('.pending')]

def atomic_receipt(folder,metadata):
    metadata=dict(metadata,artifacts=file_records(folder,('COMPLETE.json',)))
    temp=folder/'COMPLETE.json.pending';js(temp,metadata);temp.replace(folder/'COMPLETE.json')

def verify_receipt(folder):
    folder=Path(folder);r=read(folder/'COMPLETE.json');assert r['passed']
    for f in r['artifacts']:
        p=folder/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256'],str(p)
    return r

def verify_lock():
    lock=read(OUT/'CODE_LOCK.json')
    for name,digest in lock['scientific_files'].items():assert sha(RUN/'code'/name)==digest,('scientific code changed',name)
    for name,digest in read(OUT/'K2_COMPLETE.json')['locks'].items():assert sha(OUT/name)==digest,name

def immutable_history_state(mid,patient,source,mask):
    """Cross-patient reuse is forbidden; labels alone never define reuse."""
    folder=H/'datasets/states'/mid;r=read(folder/'COMPLETE.json');assert r['passed']
    assert r['original_assignment_sha256']==mask['assignment_sha256']
    z=arrays(mask['labels_path']);assert np.array_equal(z['original'],source['labels'])
    assert np.array_equal(z['patch_ids'],source['patch_ids']) and np.array_equal(z['pixels'],source['pixels'])
    assert sha(mask['labels_path'])==mask['labels_sha256'] and ah(z['edited'])==r['labels_hash']
    inp=arrays(folder/'full_inputs.npz');assert np.array_equal(inp['patch_labels'],z['edited'])
    assert mid.startswith(patient+'_') and r['models']==4
    validated=read(H/'results/P5_CASES'/(patient+'.json'))
    assert validated['passed'] and any(x['mask_id']==mid and x['passed'] for x in validated['states'])
    identity=read(folder/'identity.json');assert identity['input_hash']==r['input_hash'] and identity['graph_hash']==r['graph_hash']
    return dict(patient_id=patient,mask_id=mid,passed=True,source_array_sha256=sha(H/'cache'/patient/'source_array_identity.npz'),
       labels_sha256=sha(mask['labels_path']),original_labels_hash=ah(source['labels']),patch_ids_hash=ah(source['patch_ids']),
       pixels_hash=ah(source['pixels']),edited_labels_hash=r['labels_hash'],input_hash=r['input_hash'],graph_hash=r['graph_hash'],
       source_graph_sha256=mask['source_graph_sha256'],geometry_sha256=mask['geometry_sha256'],
       model_lock_sha256=sha(OUT/'MODEL_LOCK.json'),historical_acceptance_sha256=sha(H/'results/P5_CASES'/(patient+'.json')))
