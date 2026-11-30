"""Immutable 3B inputs, one full-resolution stream per authorized geometry."""
import contextlib
import os
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c
from .geometry import RetainedBoundaryCache, patch_geometry_v3, candidate_index, interface_metadata, ROLE_NAMES
from ..v16_3 import spatial as s
from ..v16_3b.runner import load_regions

def tasks():return pd.read_csv(c.MANIFEST/'tasks_392.tsv',sep='\t',keep_default_na=False)
def latest(task_id):
    for meta in reversed(sorted((c.RESULT/'tasks'/task_id).glob('attempt*/attempt.json'))):
        if c.load_json(meta)['status']=='complete':return meta.parent
    return None

@contextlib.contextmanager
def attempt(task_id):
    parent=c.RESULT/'tasks'/task_id
    parent.mkdir(parents=True,exist_ok=True)
    number=1
    while (parent/f'attempt{number:03d}').exists():number+=1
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

def run_task(task_id):
    c.assert_authorized()
    done=latest(task_id)
    if done:return {'task_id':task_id,'reused_complete':str(done)}
    task=tasks().set_index('task_id',drop=False).loc[task_id].to_dict()
    with attempt(task_id) as out:
        c.write_json(out/'inputs.json',task)
        geo=out/'geometry';geo.mkdir()
        prior=Path(task['v16_3b_output_dir'])/'geometry'
        prep=s.load_prepared(task['prepared_dir']);regions=load_regions(task['region_dir'])
        assert prep.frame.patient_id.eq(task['patient_id']).all() and prep.frame.wsi_id.eq(task['wsi_id']).all()
        mapping=regions['patch_mapping']
        assert np.array_equal(prep.frame.patch_id,mapping.patch_id)
        sources=RetainedBoundaryCache(prep,task['source_dir'])
        clear=np.load(prep.directory/'strict_over100um_support_clearance.packbits.npy',mmap_mode='r',allow_pickle=False)
        segments=pd.read_parquet(prior/'shared_interface_segments.parquet')
        interfaces=pd.read_parquet(prior/'shared_interface_components.parquet')
        candidates=candidate_index(prep,regions,segments);metadata=interface_metadata(interfaces)
        # Region, RAG, and shared segments are immutable input pointers; only
        # the explicit old-fragment to new-region-pair mapping is materialized.
        fragment=interfaces[['interface_id','region_a','region_b','state_a','state_b']].copy()
        keys=[tuple(sorted((int(a),int(b)))) for a,b in zip(fragment.region_a,fragment.region_b)]
        keymap={pair:i for i,pair in enumerate(sorted(set(keys)))}
        fragment['v3_host_id']=[keymap[pair] for pair in keys]
        fragment.to_parquet(geo/'fragment_to_region_pair_host.parquet',index=False)
        old_stats=pd.read_parquet(prior/'patch_geometry_diagnostics.parquet',
            columns=['patch_id','effective_support_pixels',
                     *[name+'_pixels' for name in (*ROLE_NAMES,'multi_same_region_pair','multi_different_region_pairs')]])
        assert np.array_equal(old_stats.patch_id,prep.frame.patch_id)
        old_store=s.GeometryStore(Path(task['existing_region_dir'])/'geometry',prep) if task['existing_region_dir'] else None
        totals=defaultdict_int();patch_rows=[];replays=[];chunks=[];block_rows=[]
        state=np.zeros((20,5),np.int64);pair=np.zeros((500,3),np.int64)
        replay_indices={0,len(prep.frame)//2,len(prep.frame)-1}
        saved_tokens=[];start=time.monotonic();block_start=start
        old_by_patch={name:old_stats[name+'_pixels'].to_numpy() for name in (*ROLE_NAMES,'multi_same_region_pair','multi_different_region_pairs')}
        for i,row in enumerate(prep.frame.itertuples(index=False)):
            rr,cc=int(row.global_grid_row),int(row.global_grid_column)
            mask=prep.support.patch(rr,cc)
            old_clear=np.unpackbits(clear[rr*s.PX:(rr+1)*s.PX,cc*(s.PX//8):(cc+1)*(s.PX//8)],axis=1,bitorder='little').astype(bool)
            bits=sources.patch_bits(i);retained_clear=(bits&121)==0
            if not np.array_equal((bits==0)&mask,old_clear&mask):raise RuntimeError('original clearance/source mismatch')
            reg,st=int(regions['patch_region'][i]),int(regions['patch_labels'][i])
            res=patch_geometry_v3(mask,rr,cc,reg,st,candidates.get(i,()),metadata,retained_clear,old_clear)
            old=res['old_tokens'];new=res['tokens'];N=int(mask.sum())
            if N!=int(old_stats.effective_support_pixels.iloc[i]):raise RuntimeError('D area changed')
            old_role=s._roles(old);new_role=s._roles(new)
            counts={'pixel_count':N,'old_support_clearance_upper_pixels':int((mask&old_clear).sum()),
                'v3_retained_boundary_clearance_upper_pixels':int((mask&retained_clear).sum()),
                'added_interior_pixels':int(res['added_interior'].sum()),'added_interface_pixels':int(res['added_interface'].sum())}
            for name,role in zip(ROLE_NAMES,(3,4,2,1)):
                counts['old_'+name+'_pixels']=int((old_role==role).sum())
                counts['v3_'+name+'_pixels']=int((new_role==role).sum())
                if counts['old_'+name+'_pixels']!=old_by_patch[name][i]:raise RuntimeError('old role replay disagrees')
            if counts['added_interface_pixels']!=old_by_patch['multi_same_region_pair'][i] or counts['v3_exclusion_multi_pixels']!=old_by_patch['multi_different_region_pairs'][i]:raise RuntimeError('region pair partition mismatch')
            if np.any((old>=10)&(new!=old)) or np.any((new>=10)&(new<100)&~retained_clear):raise RuntimeError('old Core changed or B violated')
            if old_store is not None and not np.array_equal(old_store.patch(i),old):raise RuntimeError('old production token changed')
            if sum(counts['v3_'+name+'_pixels'] for name in ROLE_NAMES)!=N:raise RuntimeError('area conservation')
            for key,value in counts.items():totals[key]+=value
            state[st]+=np.array([N,counts['old_interior_pixels'],counts['v3_interior_pixels'],counts['added_interior_pixels'],counts['v3_retained_boundary_clearance_upper_pixels']])
            for j,tok in enumerate((old,new)):
                vals,num=np.unique(tok[tok>=100],return_counts=True);pair[vals,j]+=num
            if counts['added_interface_pixels']:
                vals,num=np.unique(new[res['added_interface']],return_counts=True);pair[vals,2]+=num
            patch_rows.append({'patch_index':i,'patch_id':str(row.patch_id),'global_grid_row':rr,'global_grid_column':cc,'region_id':reg,'state_id':st,**counts})
            if i in replay_indices:
                name=f'replay_patch_{i:06d}.npz'
                np.savez_compressed(geo/name,tokens=new,old_tokens=old,retained_clear=np.packbits(retained_clear,axis=1,bitorder='little'),old_clear=np.packbits(old_clear,axis=1,bitorder='little'),mask=np.packbits(mask,axis=1,bitorder='little'))
                replays.append({'patch_index':i,'filename':name,'row':rr,'column':cc,'patch_region':reg,'patch_state':st})
            if old_store is not None:saved_tokens.append(new)
            if (i+1)%64==0 or i+1==len(prep.frame):
                end=i+1;begin=(i//64)*64
                if saved_tokens:
                    name=f'tokens_{begin:06d}_{end:06d}.npz';np.savez_compressed(geo/name,tokens=np.stack(saved_tokens));saved_tokens=[]
                    chunks.append({'begin':begin,'end':end,'filename':name})
                block_rows.append({'begin':begin,'end':end,'wall_seconds':time.monotonic()-block_start,'all_support_centers':True});block_start=time.monotonic()
                c.write_json(out/'progress.json',{'UTC':c.now(),'patches_complete':end,'patches_total':len(prep.frame),'elapsed_seconds':time.monotonic()-start})
        summary={'schema_version':'contextmotifsurv.v16.tissue_role_contract_v3.1','status':'complete',**{k:task[k] for k in ('task_id','kind','variant','patient_id','wsi_id','role')},**dict(totals),
          'prepared_support_dir':str(prep.directory),'region_dir':task['region_dir'],'shared_segments_dir':str(prior),'source_dir':task['source_dir'],'n_patches':len(prep.frame),'chunks':chunks,
          'region_count':len(regions['regions']),'rag_edges':len(regions['rag']),'old_fragment_count':len(fragment),'v3_host_count':len(keymap),'radius_um':100,'pixel_um':.5,'area_um2':totals['pixel_count']*.25,
          'old_Core_changed_pixels':0,'unexpected_transition_pixels':0,'D_changed_pixels':0,'original_role_count_differences':0,'original_production_token_differences':0 if old_store else None,
          'all_original_Core_semantics_checked':True,'old_production_all_tokens_checked':old_store is not None,'region_RAG_immutable_reused':True,'wall_seconds':time.monotonic()-start}
        pd.DataFrame(patch_rows).to_parquet(geo/'patch_statistics.parquet',index=False)
        pd.DataFrame(replays).to_csv(geo/'replay_patches.tsv',sep='\t',index=False)
        pd.DataFrame(block_rows).to_parquet(geo/'geometry_block_replay_index.parquet',index=False)
        pd.DataFrame([{'state_id':i,**dict(zip(('tissue_pixels','old_interior_pixels','v3_interior_pixels','added_interior_pixels','v3_retained_boundary_clearance_upper_pixels'),map(int,state[i])))} for i in range(20)]).to_csv(geo/'state_areas.tsv',sep='\t',index=False)
        pd.DataFrame([{'state_a':a,'state_b':b,**dict(zip(('old_interface_pixels','v3_interface_pixels','added_interface_pixels'),map(int,pair[100+20*a+b])))} for a in range(20) for b in range(a+1,20)]).to_csv(geo/'state_pair_areas.tsv',sep='\t',index=False)
        c.write_json(geo/'summary.json',summary);c.write_json(geo/'geometry_summary.json',summary)
        c.write_json(out/'task_summary.json',{'task':task,'task_id':task_id,'prepared_dir':str(prep.directory),'region_dir':task['region_dir'],'geometry_dir':str(geo),'result':summary,'completed_UTC':c.now()})
        return {'task_id':task_id,'output':str(out)}

def defaultdict_int():
    from collections import defaultdict
    return defaultdict(int)

def run_pool(workers=28):
    from . import runtime
    selected=tasks()
    # Fixed 36 go first so full-anchor stability can overlap remaining census.
    selected=selected.assign(priority=selected.existing_region_dir.eq('')).sort_values(['priority','kind','task_id'],kind='stable')
    jobs=[]
    for task in selected.task_id:
        if latest(task):continue
        code="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'src'))\nfrom contextmotifsurv_v16.v16_3c import runtime,runner\n"+f"runtime.execute({task!r},lambda:runner.run_task({task!r}))"
        jobs.append((task,code))
    return runtime.pool(jobs,workers=workers)
