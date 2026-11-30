"""Frozen-cache cohort execution with explicit immutable inputs and attempts."""
import contextlib
import os
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c
from ..v16_3 import spatial as s

def tasks():
    return pd.read_csv(c.MANIFEST/'tasks_392.tsv',sep='\t',keep_default_na=False)

def latest(task_id):
    for meta in reversed(sorted((c.RESULT/'tasks'/task_id).glob('attempt*/attempt.json'))):
        if c.load_json(meta)['status']=='complete': return meta.parent
    return None

@contextlib.contextmanager
def attempt(task_id):
    parent=c.RESULT/'tasks'/task_id
    parent.mkdir(parents=True,exist_ok=True)
    number=1
    while (parent/f'attempt{number:03d}').exists(): number+=1
    out=parent/f'attempt{number:03d}';out.mkdir()
    meta={'task_id':task_id,'attempt':number,'started_UTC':c.now(),'status':'running','pid':os.getpid(),'scientific_configuration_unchanged':True}
    start=time.monotonic();c.write_json(out/'attempt.json',meta)
    try:
        yield out
        meta['status']='complete'
    except BaseException as e:
        meta.update(status='failed',error=repr(e),traceback=traceback.format_exc());raise
    finally:
        meta.update(finished_UTC=c.now(),wall_seconds=time.monotonic()-start);c.write_json(out/'attempt.json',meta)

def progress(out):
    def report(value): c.write_json(out/'progress.json',{'UTC':c.now(),**value})
    return report

def load_regions(directory):
    directory=Path(directory)
    patch=pd.read_parquet(directory/'patch_region_mapping.parquet')
    return {'patch_region':patch.region_id.to_numpy(np.int32),'patch_labels':patch.final_global_state.to_numpy(np.int32),'patch_mapping':patch,
            'regions':pd.read_parquet(directory/'regions.parquet'),'rag':pd.read_parquet(directory/'region_adjacency.parquet'),'summary':c.load_json(directory/'region_summary.json')}

def prepare(task,out):
    old=task['existing_region_dir']
    if old:
        geo=Path(old)/'geometry'
        prep=s.load_prepared(c.load_json(geo/'geometry_summary.json')['prepared_support_dir'])
        regions=load_regions(old)
        return prep,regions,geo
    ready=c.RESULT/'prepared'/task['wsi_id']
    manifest=pd.read_csv(c.MANIFEST/'cohort_362.tsv',sep='\t')
    row=manifest.set_index('wsi_id').loc[task['wsi_id']]
    frame=pd.read_parquet(row.feature_mapping_path).sort_values('feature_row',kind='stable').reset_index(drop=True)
    assert frame.patient_id.eq(task['patient_id']).all() and frame.wsi_id.eq(task['wsi_id']).all()
    if (ready/'ready.json').exists():
        prep=s.load_prepared(ready)
    else:
        prep=s.prepare_support(row.acquisition_dir,frame,ready)
        s.prepare_edge_clearance(prep,progress=progress(ready))
        c.write_json(ready/'ready.json',{'completed_UTC':c.now(),'wsi_id':task['wsi_id'],'support_only':True})
    patch=pd.read_parquet(row.patch_local_mapping_path)
    joined=frame[['patch_id']].merge(patch[['patch_id','local_id']],on='patch_id',how='left',sort=False,validate='one_to_one')
    assert len(patch)==len(frame) and joined.local_id.notna().all() and np.array_equal(joined.patch_id,frame.patch_id)
    keys=pd.read_parquet(c.ROOT/'results/v16_2f_full_development_G20_v1/inputs/local_cluster_rows.parquet')
    selected=keys.wsi_id.eq(task['wsi_id']).to_numpy()
    assert keys.loc[selected,'local_id'].tolist()==list(range(50))
    assert keys.loc[selected,'role'].eq(task['role']).all()
    labels=np.load(c.ROOT/'results/v16_2i_within_wsi_pca_v1/full/fits/seed011/all_labels.int32.npy',allow_pickle=False)[selected]
    local=joined.local_id.to_numpy(np.int32)
    regions=s.build_regions(prep,labels[local],out/'regions','v16_2i_full_P356_seed011')
    chain=regions['patch_mapping'][['patient_id','wsi_id','patch_id','region_id','final_global_state']].copy()
    chain['local_id']=local;chain['local_dictionary_version']=row.local_dictionary_version
    chain.to_parquet(out/'regions/patch_local_state_region.parquet',index=False)
    return prep,regions,None

def prepare_only(wsi):
    c.assert_authorized()
    row=pd.read_csv(c.MANIFEST/'cohort_362.tsv',sep='\t').set_index('wsi_id').loc[wsi]
    if row.original_fixed_six: return {'wsi_id':wsi,'reused_old':True}
    out=c.RESULT/'prepared'/wsi
    if (out/'ready.json').exists():return {'wsi_id':wsi,'reused_new':True}
    frame=pd.read_parquet(row.feature_mapping_path).sort_values('feature_row',kind='stable').reset_index(drop=True)
    prep=s.prepare_support(row.acquisition_dir,frame,out)
    s.prepare_edge_clearance(prep,progress=progress(out))
    c.write_json(out/'ready.json',{'completed_UTC':c.now(),'wsi_id':wsi,'support_only':True})
    return {'wsi_id':wsi,'prepared':str(out)}

def prepare_pool():
    from . import runtime
    manifest=pd.read_csv(c.MANIFEST/'cohort_362.tsv',sep='\t')
    jobs=[]
    for row in manifest.itertuples():
        if row.original_fixed_six or (c.RESULT/'prepared'/row.wsi_id/'ready.json').exists():continue
        code="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'src'))\nfrom contextmotifsurv_v16.v16_3b import runtime,runner\n"+f"runtime.execute('prepare_{row.wsi_id}',lambda: runner.prepare_only({row.wsi_id!r}))"
        jobs.append(('prepare_'+row.wsi_id,code))
    return runtime.pool(jobs,workers=int(os.environ.get('V16_3B_WORKERS','24')))

def run_task(task_id):
    c.assert_authorized()
    done=latest(task_id)
    if done:return {'task_id':task_id,'reused_new_complete':str(done)}
    selected=tasks().query('task_id == @task_id')
    assert len(selected)==1
    task=selected.iloc[0].to_dict()
    with attempt(task_id) as out:
        c.write_json(out/'inputs.json',task)
        prep,regions,geo=prepare(task,out)
        assert str(prep.frame.patient_id.iloc[0])==task['patient_id']
        assert str(prep.frame.wsi_id.iloc[0])==task['wsi_id']
        from .multi import analyze_geometry
        from .support_sources import SourceDiagnostics
        # Baseline computes sources; local reuses same support sources, shifts
        # have their own original V16-3 acquisition and topology.
        support_key='original' if task['kind']!='shift' else task['variant']
        source_dir=c.RESULT/'support_sources'/task['wsi_id']/support_key
        sources=SourceDiagnostics(prep,output_dir=source_dir)
        result=analyze_geometry(prep,regions,out/'geometry',existing_geometry_dir=geo,support_sources=sources,progress=progress(out))
        c.write_json(out/'geometry/boundary_source_summary.json',sources.finish())
        c.write_json(out/'task_summary.json',{'task':task,'prepared_dir':str(prep.directory),'region_dir':task['existing_region_dir'] or str(out/'regions'),'result':result,'completed_UTC':c.now()})
        return {'task_id':task_id,'output':str(out)}

def run_pool(kind=None,limit=None):
    from . import runtime
    selected=tasks()
    if kind:selected=selected[selected.kind.eq(kind)]
    pending=[t for t in selected.task_id if latest(t) is None]
    if limit is not None:pending=pending[:limit]
    jobs=[]
    for task in pending:
        code="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'src'))\nfrom contextmotifsurv_v16.v16_3b import runtime,runner\n"+f"runtime.execute({task!r},lambda: runner.run_task({task!r}))"
        jobs.append((task,code))
    return runtime.pool(jobs,workers=int(os.environ.get('V16_3B_WORKERS','24')))

def run_ready_pool():
    """Overlap four geometry workers with the existing 24-worker prep pool.

    After that controller exits, use 24 geometry workers. Together with both
    controllers and one independent verifier this remains at most31 processes.
    Local-seed tasks follow their baseline so source caches have one writer.
    """
    from . import runtime
    pending=[t for t in tasks().to_dict('records') if latest(t['task_id']) is None]
    running={};receipts=[]
    while pending or running:
        preparation_finished=bool(list((c.LOG/'resources').glob('prepare_controller*.summary.json')))
        maximum=24 if preparation_finished else 4
        cpus=list(range(1,25)) if preparation_finished else list(range(25,29))
        used={v[2] for v in running.values()}
        for task in list(pending):
            if len(running)>=maximum:break
            wsi=task['wsi_id']
            if task['kind']=='local_seed':
                if latest('baseline/'+wsi) is None:continue
                if any(v[1]['wsi_id']==wsi and v[1]['kind']=='local_seed' for v in running.values()):continue
            elif task['kind']=='baseline' and not task['existing_region_dir']:
                if not (c.RESULT/'prepared'/wsi/'ready.json').exists():continue
            task_id=task['task_id']
            cpu=next((v for v in cpus if v not in used),None)
            if cpu is None:break
            code="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'src'))\nfrom contextmotifsurv_v16.v16_3b import runtime,runner\n"+f"runtime.execute({task_id!r},lambda: runner.run_task({task_id!r}))"
            process,log=runtime.spawn(code,task_id,cpu)
            running[process.pid]=(process,task,cpu,log);used.add(cpu);pending.remove(task)
        for pid,(process,task,cpu,log) in list(running.items()):
            rc=process.poll()
            if rc is not None:
                receipts.append({'task_id':task['task_id'],'pid':pid,'returncode':rc,'log':str(log),'UTC':c.now()})
                del running[pid]
                c.write_json(c.LOG/'geometry_pool_receipts.json',receipts)
                if rc:
                    for other,_,_,_ in running.values():other.terminate()
                    for other,_,_,_ in running.values():other.wait()
                    c.write_json(c.LOG/'geometry_pool_stop.json',{'UTC':c.now(),'failed':task,'terminated':[v[1]['task_id'] for v in running.values()],'pending':[v['task_id'] for v in pending]})
                    raise RuntimeError(f'geometry worker failed: {task_id}; {log}')
        c.write_json(c.LOG/'geometry_pool_status.json',{'UTC':c.now(),'preparation_finished':preparation_finished,'worker_limit':maximum,'complete_this_controller':len(receipts),'pending':len(pending),'running':[{'task_id':v[1]['task_id'],'pid':pid,'cpu':v[2]} for pid,v in running.items()]})
        if pending or running:time.sleep(2)
    return receipts
