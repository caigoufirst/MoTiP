"""Stratify existing semantic tokens at every original physical anchor."""
import contextlib
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from . import common as c
from ..v16_3 import spatial as s

SETS = ('old_core','v3_core','added_core','added_interior','added_interface','old_core_under_v3')
COUNTS = ('baseline_pixels','supported_pixels','retained_core_pixels','same_role_pixels','same_semantic_pixels')
DESTINATIONS = ('lost_support_pixels','excluded_with_support_pixels','core_role_changed_pixels',
                'same_role_semantic_changed_pixels','same_semantic_pixels')
CATALOG = ([{'semantic_token':10+a,'semantic_role':'interior','state_a':a,'state_b':None} for a in range(20)] +
           [{'semantic_token':100+20*a+b,'semantic_role':'interface','state_a':a,'state_b':b}
            for a in range(20) for b in range(a+1,20)])
TOKEN_INDEX = np.full(500,-1,dtype=np.int16)
for i, item in enumerate(CATALOG): TOKEN_INDEX[item['semantic_token']] = i
LEGAL = np.zeros(500,dtype=bool); LEGAL[[0,1,2]] = True; LEGAL[TOKEN_INDEX>=0] = True

def accumulate(first, second, selection):
    """Return 210 x 5 nested integer counts. No role/semantic rematching."""
    a = np.asarray(first)[selection]; b = np.asarray(second)[selection]
    out = np.zeros((210,5),dtype=np.int64)
    if not len(a): return out
    if a.max()>=500 or b.max()>=500 or np.any(a<0) or np.any(b<0):
        raise ValueError('token outside fixed G20 catalog')
    ix = TOKEN_INDEX[a]
    if np.any(ix<0) or not np.all(LEGAL[b]): raise ValueError('invalid baseline Core/destination token')
    out[:,0] = np.bincount(ix,minlength=210)
    for col, mask in enumerate((b>0,b>=10,((a>=100)==(b>=100)) & (b>=10),a==b),1):
        out[:,col] = np.bincount(ix[mask],minlength=210)
    return out

def load_anchor_support(directory):
    """Read cached support and patch order only; no region/RAG reconstruction."""
    directory=Path(directory)
    meta=c.load_json(directory/'support_preparation.json')
    support=s.PackedSupport.open(meta['acquisition_dir'])
    frame=pd.read_parquet(directory/'valid_patch_support.parquet')
    lookup=np.full(tuple(x//s.PX for x in support.shape),-1,dtype=np.int32)
    lookup[frame.global_grid_row.to_numpy(int),frame.global_grid_column.to_numpy(int)]=np.arange(len(frame))
    return SimpleNamespace(support=support,frame=frame,lookup=lookup,directory=directory)

def latest(task_id):
    for path in reversed(sorted((c.RESULT/'tasks'/task_id).glob('attempt*/attempt.json'))):
        if c.load_json(path)['status']=='complete': return path.parent
    return None

@contextlib.contextmanager
def attempt(task_id):
    parent=c.RESULT/'tasks'/task_id; parent.mkdir(parents=True,exist_ok=True)
    number=1
    while (parent/f'attempt{number:03d}').exists(): number+=1
    out=parent/f'attempt{number:03d}'; out.mkdir()
    meta={'task_id':task_id,'attempt':number,'started_UTC':c.now(),'status':'running',
          'pid':os.getpid(),'scientific_configuration_unchanged':True}
    start=time.monotonic(); c.write_json(out/'attempt.json',meta)
    try:
        yield out
        meta['status']='complete'
    except BaseException as error:
        meta.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        meta.update(finished_UTC=c.now(),wall_seconds=time.monotonic()-start)
        c.write_json(out/'attempt.json',meta)

def rows_for(counts, task):
    rows=[]
    for name in SETS:
        for item, values in zip(CATALOG,counts[name]):
            n,support,core,role,semantic=map(int,values)
            assert n>=support>=core>=role>=semantic>=0
            dest=(n-support,support-core,core-role,role-semantic,semantic)
            row={k:task[k] for k in ('task_id','kind','variant','patient_id','wsi_id','cohort')}
            row.update(set_name=name,**item,**dict(zip(COUNTS,map(int,values))),
                       baseline_area_mm2=n/4e6,zero_denominator=n==0)
            row.update(dict(zip(DESTINATIONS,dest)))
            for key,value in zip(('support_retention','core_retention','same_role_retention','same_semantic_retention'),values[1:]):
                row[key]=float(value/n) if n else None
            for key,value in zip(DESTINATIONS,dest): row[key.removesuffix('_pixels')+'_rate']=value/n if n else None
            row['common_core_conditional_semantic_agreement']=semantic/core if core else None
            rows.append(row)
    return pd.DataFrame(rows)

def run_task(task_id):
    c.assert_authorized()
    prev=latest(task_id)
    if prev is not None: return {'task_id':task_id,'reused_complete':str(prev)}
    task=pd.read_csv(c.MANIFEST/'tasks_30.tsv',sep='\t',keep_default_na=False).set_index('task_id').loc[task_id].to_dict()
    task['task_id']=task_id
    with attempt(task_id) as out:
        c.write_json(out/'inputs.json',task)
        base=load_anchor_support(task['base_prepared_dir']); other=load_anchor_support(task['prepared_dir'])
        for prepared, geometry in ((base,task['base_old_geometry']),(other,task['old_geometry'])):
            mapping=pd.read_parquet(Path(geometry).parent/'patch_region_mapping.parquet',columns=['patch_id','final_global_state'])
            if not np.array_equal(mapping.patch_id,prepared.frame.patch_id): raise AssertionError('frozen patch order mismatch')
            if not mapping.final_global_state.between(0,19).all(): raise AssertionError('not fixed G20 labels')
        stores=[s.GeometryStore(task[key],prep) for key,prep in
                (('base_old_geometry',base),('base_v3_geometry',base),('old_geometry',other),('v3_geometry',other))]
        delta=(np.asarray(base.support.origin)-np.asarray(other.support.origin))/s.UM
        if not np.equal(delta,delta.astype(np.int64)).all(): raise ValueError('non-lattice offset')
        dx,dy=map(int,delta)
        independent={key:np.zeros((210,5),dtype=np.int64) for key in ('old_core','old_core_under_v3','added_core')}
        anchors=0
        for i,row in enumerate(base.frame.itertuples(index=False)):
            rr,cc=int(row.global_grid_row),int(row.global_grid_column)
            mask=base.support.patch(rr,cc)
            ya,xa=rr*s.PX+dy,cc*s.PX+dx
            valid=mask & other.support.read(ya,ya+s.PX,xa,xa+s.PX)
            old_a,new_a=stores[0].patch(i),stores[1].patch(i)
            old_b=stores[2].read(ya,ya+s.PX,xa,xa+s.PX)
            new_b=stores[3].read(ya,ya+s.PX,xa,xa+s.PX)
            if (np.any((old_a>0)!=mask) or np.any((new_a>0)!=mask)
                    or np.any(mask & ((old_b>0)!=valid)) or np.any(mask & ((new_b>0)!=valid))):
                raise AssertionError('cached domain mismatch')
            if np.any((old_a>=10)&(old_a!=new_a)): raise AssertionError('baseline old Core semantics changed')
            anchors+=int(mask.sum())
            original=mask & (old_a>=10)
            added=mask & (new_a>=10) & (old_a<10)
            independent['old_core']+=accumulate(old_a,old_b,original)
            independent['old_core_under_v3']+=accumulate(old_a,new_b,original)
            independent['added_core']+=accumulate(new_a,new_b,added)
            if i%512==0 or i+1==len(base.frame):
                c.write_json(out/'progress.json',{'UTC':c.now(),'patches_complete':i+1,'patches_total':len(base.frame),
                    'original_anchor_pixels':anchors})
        counts={**independent,'v3_core':independent['old_core_under_v3']+independent['added_core']}
        for name in ('added_interior','added_interface'):
            values=independent['added_core'].copy()
            if name=='added_interior': values[20:]=0
            else: values[:20]=0
            counts[name]=values
        frame=rows_for(counts,task)
        receipt=c.load_json(task['source_receipt'])
        comparisons=[]
        for name in SETS:
            for column,total in zip(COUNTS,counts[name].sum(axis=0)):
                expected=int(receipt['sets'][name][column])
                comparisons.append({'set_name':name,'count':column,'observed':int(total),'expected':expected,'passed':int(total)==expected})
        passed=all(x['passed'] for x in comparisons) and anchors==receipt['original_anchor_pixels']
        c.write_json(out/'integer_replay.json',{'passed':passed,'comparisons':comparisons,
            'original_anchor_pixels':anchors,'all_original_anchors_enumerated':True,'anchor_subsampling':False,
            'state_rematching':False,'geometry_recomputed':False,'completed_UTC':c.now()})
        if not passed: raise AssertionError('semantic strata fail original 30-count replay')
        c.write_tsv(out/'semantic_counts.tsv',frame)
    return {'task_id':task_id,'output':str(out),'anchors':anchors}

def run_pool(workers=2, limit=None):
    from . import runtime
    manifest=pd.read_csv(c.MANIFEST/'tasks_30.tsv',sep='\t',keep_default_na=False)
    pending=[tid for tid in manifest.task_id if latest(tid) is None]
    if limit is not None: pending=pending[:limit]
    jobs=[]
    for tid in pending:
        code=("import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()/'src'))\n"
              "from contextmotifsurv_v16.v16_3d import runtime,compute\n"
              f"print(runtime.execute({tid!r},lambda:compute.run_task({tid!r})),flush=True)")
        jobs.append((tid,code))
    return runtime.pool(jobs,workers=workers)

def publish_tables():
    manifest=pd.read_csv(c.MANIFEST/'tasks_30.tsv',sep='\t',keep_default_na=False)
    tables=[]; outputs=[]
    for task in manifest.to_dict('records'):
        out=latest(task['task_id'])
        if out is None: raise FileNotFoundError(task['task_id'])
        task['table_path']=str(out/'semantic_counts.tsv'); outputs.append(task)
        tables.append(pd.read_csv(task['table_path'],sep='\t'))
    c.write_tsv(c.MANIFEST/'tasks_30.tsv',outputs)
    all_rows=pd.concat(tables,ignore_index=True)
    for cohort, group in all_rows.groupby('cohort'):
        c.write_tsv(c.RESULT/f'{cohort}_patient_semantic_counts.tsv',group)
    return outputs
