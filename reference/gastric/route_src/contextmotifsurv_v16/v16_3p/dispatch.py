"""P resource freezing and parameter-free Python worker dispatch."""
from pathlib import Path
import os,sys,json,time,subprocess,fcntl
from xml.etree import ElementTree as ET
import pandas as pd
import pyarrow as pa
from .runtime import ROOT,RESULT,MANIFEST,PROVENANCE,LOG,PYTHON,THREAD_ENV,write_json,now
from .graph_opportunities import file_sha256,atomic_table
from ..execution_resources import parse_gpu_xml,choose_idle_gpus,validate_worker_pools

def freeze_devices(allow_resident_Xorg=False):
    """Call only with the actual session authorization; preserve full raw evidence."""
    path=MANIFEST/'inference_config.json'
    if path.exists():
        cfg=json.loads(path.read_text())
        assert cfg['frozen'] is True and cfg['batch']==1 and cfg['allow_resident_Xorg']==allow_resident_Xorg
        assert 1<=len(cfg['GPU_UUIDs'])<=4 and len(set(cfg['GPU_UUIDs']))==len(cfg['GPU_UUIDs'])
        assert cfg['tiles_sha256']==file_sha256(MANIFEST/'tiles.parquet')
        assert cfg['selection_manifests_sha256']==file_sha256(MANIFEST/'selections/selection_manifests.jsonl')
        return cfg
    raw=subprocess.check_output(['nvidia-smi','-q','-x'],text=True);doc=ET.fromstring(raw)
    excluded=[]
    for gpu in doc.findall('gpu'):
        for p in list(gpu.findall('processes/process_info')):
            if allow_resident_Xorg and p.findtext('type')=='G' and p.findtext('process_name')=='/usr/lib/xorg/Xorg':
                excluded.append({'uuid':gpu.findtext('uuid'),'pid':p.findtext('pid'),'type':'G','name':p.findtext('process_name'),'memory':p.findtext('used_memory')})
                gpu.find('processes').remove(p)
    obs={o.uuid:o for o in parse_gpu_xml(ET.tostring(doc,encoding='unicode'))}
    eligible=[]
    for gpu in doc.findall('gpu'):
        uuid=gpu.findtext('uuid');minor=gpu.findtext('minor_number')
        if Path('/dev/nvidia'+minor).exists() and choose_idle_gpus([obs[uuid]],maximum=1):eligible.append(uuid)
    if not eligible:raise RuntimeError('no authorized idle and accessible GPU; no inference started')
    devices=eligible[:4]
    tiles=pd.read_parquet(MANIFEST/'tiles.parquet')
    first=tiles.iloc[0]; neighbors=tiles[(tiles.row_index.eq(first.row_index)&tiles.column_index.eq(first.column_index+1))|
                                       (tiles.column_index.eq(first.column_index)&tiles.row_index.eq(first.row_index+1))]
    assert len(neighbors),'first canonical tile has no selected adjacent tile; record input violation'
    pair=[int(first.tile_ordinal),int(neighbors.iloc[0].tile_ordinal)]
    tiles['gpu_slot']=tiles.tile_ordinal%len(devices)
    tiles.loc[tiles.tile_ordinal.isin(pair),'gpu_slot']=0
    atomic_table(MANIFEST/'tiles.parquet',pa.Table.from_pandas(tiles,preserve_index=False))
    tiling=json.loads((MANIFEST/'tiling.json').read_text());tiling['tiles_with_assignment_sha256']=file_sha256(MANIFEST/'tiles.parquet')
    write_json(MANIFEST/'tiling.json',tiling)
    config={'schema':'v16_3p_inference_config.1','namespace':'v16_3p_br_uncolored_opportunity_v1','frozen':True,'UTC':now(),
      'GPU_UUIDs':devices,'batch':1,'maximum_idle_GPU_authorized':4,'allow_resident_Xorg':allow_resident_Xorg,
      'Xorg_exception_basis':'explicit session user permission' if allow_resident_Xorg else None,
      'tile_assignment':'canonical ordinal modulo actual GPU count, first canonical adjacent pair forced slot0 before inference',
      'first_pair_ordinals':pair,'first_pair_ids':tiles[tiles.tile_ordinal.isin(pair)].tile_id.tolist(),
      'tiles_sha256':file_sha256(MANIFEST/'tiles.parquet'),
      'selection_manifests_sha256':file_sha256(MANIFEST/'selections/selection_manifests.jsonl'),
      'target_mpp':.25,'tile':1024,'overlap':64,'stride':960,'precision':'CUDA float16 autocast',
      'checkpoint_sha256':'356418f19d9d478f164c7a31f85274584fefaa02355815c09f52346c658c8ec4',
      'source_revision':'463c5c44bfdebfbe3943597eaa84daf3f5e26a5f','recovery':'same UUID, batch1, scientific config and canonical tile assignment',
      'per_PID_CPU_affinity_count':1,'library_threads':1,'GPU_workers':len(devices),'CPU_worker_global_cap':32,
      'morphology_texture':'not_computed','real_O':None,'real_F':None,'OF_reason':'cell_dictionary_not_frozen'}
    write_json(path,config)
    write_json(PROVENANCE/'device_freeze.json',{'UTC':now(),'raw_GPU_XML':raw,'explicitly_ignored_resident_Xorg':excluded,
        'eligible_accessible_UUIDs':eligible,'selected_UUIDs':devices,'selection_primitive':'unchanged choose_idle_gpus per physical UUID; maximum4 authorized by latest user'})
    return config

def dispatch(first_pair=False):
    LOG.mkdir(parents=True,exist_ok=True)
    controller_lock=(LOG/"S_controller.lock").open("a")
    fcntl.flock(controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from .runtime_identity import require_runtime
    runtime_id=require_runtime()
    import psutil
    write_json(LOG/"S_controller.json",{"pid":os.getpid(),"create_time":psutil.Process().create_time(),"cwd":str(ROOT),"runtime_id":runtime_id,"UTC":now()})
    config=json.loads((MANIFEST/'inference_config.json').read_text())
    slots=[0] if first_pair else list(range(len(config['GPU_UUIDs'])))
    validate_worker_pools([len(slots),len(slots),1],affinity_count=32)
    original=[]
    for part in os.environ['V16_ORIGINAL_ALLOWED_CPUS'].split(','):
        v=part.split('-');original.extend(range(int(v[0]),int(v[-1])+1))
    assert len(original)>=len(slots)+8
    children=[];logs=[]
    try:
        for slot in slots:
            cpu=original[4+slot];uuid=config['GPU_UUIDs'][slot]
            env=os.environ.copy();env.update({k:'1' for k in THREAD_ENV});env['CUDA_VISIBLE_DEVICES']=uuid
            env['V16_3P_GPU_UUID']=uuid
            log=LOG/'inference'/f'slot{slot}.{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
            stream=log.open('w');p=subprocess.Popen(['python'],executable=str(PYTHON),stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
            code=f'import os\nos.sched_setaffinity(0,[{cpu}])\nfrom contextmotifsurv_v16.v16_3p.runtime import execute\nfrom contextmotifsurv_v16.v16_3p.cells import gpu_worker\nexecute("inference_slot{slot}",lambda:gpu_worker({slot},{first_pair!r}))\n'
            children.append(p);logs.append(str(log))
            p.stdin.write(code.encode());p.stdin.close();stream.close()
        write_json(LOG/'live_inference_workers.json',{'UTC':now(),'first_pair':first_pair,'workers':[{'pid':p.pid,'slot':slot,'GPU_UUID':config['GPU_UUIDs'][slot],'log':log} for p,slot,log in zip(children,slots,logs)]})
        last=0
        while any(p.poll() is None for p in children):
            if time.monotonic()-last>=30:
                done=list((RESULT/'raw_tiles').glob('*/complete.json')) if (RESULT/'raw_tiles').exists() else []
                print(json.dumps({'UTC':now(),'completed_tiles':len(done),'total_tiles':len(pd.read_parquet(MANIFEST/'tiles.parquet')),'process_status':[p.poll() for p in children]}),flush=True)
                last=time.monotonic()
            time.sleep(1)
    except BaseException:
        import psutil
        for p in children:
            if p.poll() is None:
                try:
                    descendants=psutil.Process(p.pid).children(recursive=True)
                    for child in descendants:
                        try:child.terminate()
                        except psutil.NoSuchProcess:pass
                    p.terminate()
                    _,alive=psutil.wait_procs(descendants,timeout=10)
                    for child in alive:
                        try:child.kill()
                        except psutil.NoSuchProcess:pass
                    psutil.wait_procs(alive,timeout=10)
                    p.wait(timeout=30)
                except (psutil.Error,subprocess.TimeoutExpired):
                    if p.poll() is None:p.kill();p.wait(timeout=10)
        raise
    receipt={'UTC':now(),'first_pair':first_pair,'returncodes':[p.returncode for p in children],'logs':logs,'all_workers_finished':True}
    write_json(LOG/f'dispatch_{time.time_ns()}.json',receipt)
    print(json.dumps(receipt),flush=True)
    if any(p.returncode for p in children):raise RuntimeError('inference worker failed; committed tiles retained; inspect logs')
