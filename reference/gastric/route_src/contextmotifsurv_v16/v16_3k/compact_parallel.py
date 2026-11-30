"""Recoverable independent-leaf locus grouping from committed observations.

The producer must be quiescent before this adapter takes over its compact
namespace. Observations are read-only. Existing committed hash partitions are
reused; independent roots/leaves can be dispatched by the registered CPU pool.
No observations are selected, approximated or re-enumerated here.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as c
from .compact import COLUMNS, SCHEMA, _array, _leaf_buckets, _window_locus_components
from .motifs import CONTRACT, VIEWS

LAYOUT = 'v16_3k_independent_leaf_loci_with_final_offsets_v1'


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


@contextmanager
def _lock(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def _paths(out):
    out=Path(out)
    return out,out/'parallel_loci'


def prepare_parallel(out):
    """Metadata-only takeover after every observation and partition is committed.

    Does not create/rewrite observations or partitions. Call only after the old
    producer has stopped and before any complete locus cache has been adopted.
    """
    out,work=_paths(out)
    if (out/'complete.json').exists():
        return {'status':'already_complete','receipt':str(out/'complete.json')}
    if not (out/'partitions.json').exists():
        raise ValueError('Committed partitions.json required; do not stop an unfinished partition writer')
    work.mkdir(exist_ok=True)
    with _lock(work/'controller.lock'):
        contract=c.read_json(out/'contract.json')
        if contract['schema']!=SCHEMA or contract['scientific_contract']!=CONTRACT:
            raise ValueError('Unexpected compact scientific contract')
        windows=pq.read_table(out/'windows.parquet').to_pylist()
        if not windows or any(w['status']!='complete' for w in windows):
            raise ValueError('All persisted windows must be complete')
        conn=sqlite3.connect(f"file:{contract['graph']}?mode=ro",uri=True)
        tables={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        meta=conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone() if 'graph_metadata' in tables else None
        if meta is not None and json.loads(meta[0]).get('expected_windows',len(windows))!=len(windows):
            raise ValueError('Unpersisted expected windows remain unknown')
        conn.close()
        counts=[]; views=Counter(); type_numbers=set(); source_bytes=0
        for ordinal,window in enumerate(windows):
            path=out/'observations'/f'w{ordinal:07d}.parquet'
            receipt_path=path.with_suffix('.json')
            if not path.exists() or not receipt_path.exists():
                raise ValueError(f'Uncommitted observations for window {ordinal}')
            receipt=c.read_json(receipt_path)
            if receipt['window_ordinal']!=ordinal or receipt['window_id']!=window['window_id']:
                raise AssertionError('Window identity mismatch')
            count=int(receipt['observations'])
            parquet=pq.ParquetFile(path)
            if parquet.metadata.num_rows!=count or tuple(parquet.schema_arrow.names)!=COLUMNS:
                raise AssertionError('Observation footer does not match receipt')
            if sum(map(int,receipt['type_counts'].values()))!=count or sum(map(int,receipt['view_counts'].values()))!=count:
                raise AssertionError('Observation receipt count conservation failed')
            counts.append(count); source_bytes+=path.stat().st_size
            views.update({int(k):int(v) for k,v in receipt['view_counts'].items()})
            type_numbers.update(map(int,receipt['type_counts']))
        type_path=out/'types.parquet'
        if not type_path.exists():raise ValueError('The complete observation stage must publish types.parquet before locus takeover')
        types=pq.read_table(type_path,columns=['type_numeric'])['type_numeric'].to_numpy()
        if set(map(int,types))!=type_numbers:raise AssertionError('Published type dictionary does not match committed observations')
        roots=[{'root_index':i,'directory':directory,'rows':int(count)} for i,(directory,count) in enumerate(sorted(c.read_json(out/'partitions.json').items()))]
        if sum(row['rows'] for row in roots)!=sum(counts):
            raise AssertionError('Committed partitions do not conserve all observations')
        identity={'layout':LAYOUT,'contract':contract,'window_counts':counts,'roots':roots}
        registration={'status':'parallel_loci_registered','layout':LAYOUT,'source_signature':_digest(identity),
            'windows':len(windows),'observations':sum(counts),'window_counts':counts,'roots':roots,
            'state_schema':contract['state_schema'],'observed_types':len(type_numbers),
            'views':{VIEWS[k]:n for k,n in sorted(views.items())},
            'observations_compressed_bytes':source_bytes,'reverse_refs_required_data_bytes':8*sum(counts),
            'producer_quiescence_required':True,'observations_recomputed':False,
            'scientific_configuration_changed':False,'UTC':c.now()}
        existing=work/'registration.json'
        if existing.exists():
            saved=c.read_json(existing)
            if saved['source_signature']!=registration['source_signature']:
                raise AssertionError('Takeover source changed; existing staging cannot be mixed')
            return saved
        c.write_json(existing,registration)
        return registration


def prepare_root(out,root_index):
    """Independent exact recursive partition of one committed root bucket."""
    out,work=_paths(out); reg=c.read_json(work/'registration.json')
    row=reg['roots'][int(root_index)]
    path=work/'roots'/f'r{root_index:07d}.json'
    with _lock(path.with_suffix('.lock')):
        if path.exists():
            saved=c.read_json(path)
            if saved['source_signature']!=reg['source_signature'] or saved['root_index']!=int(root_index) or saved['rows']!=row['rows']:
                raise AssertionError('Existing root receipt does not match registered input')
            return saved
        started=time.monotonic()
        leaves=[{'directory':str(directory),'rows':int(count)} for directory,count in _leaf_buckets(row['directory'],row['rows'],8)]
        if sum(leaf['rows'] for leaf in leaves)!=row['rows']:
            raise AssertionError('Root recursion conservation failure')
        receipt={'root_index':int(root_index),'source_signature':reg['source_signature'],'rows':row['rows'],'leaves':leaves,'seconds':time.monotonic()-started,'UTC':c.now()}
        c.write_json(path,receipt)
        return receipt


def plan_leaves(out):
    """Stable task order is independent of worker completion order."""
    out,work=_paths(out); reg=c.read_json(work/'registration.json')
    with _lock(work/'controller.lock'):
        leaves=[]
        for root in reg['roots']:
            path=work/'roots'/f"r{root['root_index']:07d}.json"
            if not path.exists():raise ValueError('Every root must be prepared before the stable leaf plan')
            receipt=c.read_json(path)
            if receipt['source_signature']!=reg['source_signature']:raise AssertionError('Root signature mismatch')
            for leaf in receipt['leaves']:
                leaves.append(dict(leaf,leaf_index=len(leaves),root_index=root['root_index']))
        if sum(leaf['rows'] for leaf in leaves)!=reg['observations']:raise AssertionError('Leaf plan row conservation failure')
        result={'layout':LAYOUT,'source_signature':reg['source_signature'],'leaves':leaves,'observations':reg['observations']}
        result['plan_signature']=_digest(result)
        destination=work/'leaf_plan.json'
        if destination.exists() and c.read_json(destination)!=result:raise AssertionError('Leaf plan changed after publication')
        c.write_json(destination,result)
        return result


def _locus_table(rows,labels,first,counts,windows):
    component=rows[first]; grouped=np.argsort(labels,kind='stable')
    offsets=np.r_[0,np.cumsum(counts)].astype(np.int64)
    coordinates=np.asarray([(w['i'],w['j']) for w in windows],np.int32)
    columns={name:pa.array(component[:,i],type=pa.int32()) for i,name in enumerate(COLUMNS[:6])}
    columns.update({'locus_id':pa.array(np.arange(len(first)),type=pa.int64()),
        'seed_i':pa.array(coordinates[component[:,6],0],type=pa.int32()),
        'seed_j':pa.array(coordinates[component[:,6],1],type=pa.int32()),
        'window_count':pa.array(counts,type=pa.int32()),
        'window_ordinals':pa.LargeListArray.from_arrays(pa.array(offsets),pa.array(rows[grouped,6],type=pa.int32())),
        'observation_ordinals':pa.LargeListArray.from_arrays(pa.array(offsets),pa.array(rows[grouped,7],type=pa.int64()))})
    return pa.table(columns)


def group_leaf(out,leaf_index):
    """Independent bounded CPU job; save local IDs plus complete memberships."""
    out,work=_paths(out); plan=c.read_json(work/'leaf_plan.json'); leaf=plan['leaves'][int(leaf_index)]
    destination=work/'grouped'/f'l{leaf_index:07d}.parquet'; receipt_path=destination.with_suffix('.json')
    with _lock(receipt_path.with_suffix('.lock')):
        if receipt_path.exists():
            saved=c.read_json(receipt_path)
            if saved['plan_signature']!=plan['plan_signature']:raise AssertionError('Grouped leaf plan signature mismatch')
            if destination.exists() or (work/'finalized'/f'l{leaf_index:07d}.json').exists():return saved
            raise ValueError('Committed grouped leaf payload is missing')
        from .compact import LEAF_ROWS
        if leaf['rows']>LEAF_ROWS:raise AssertionError('Leaf exceeds registered engineering memory bound')
        started=time.monotonic()
        blocks=[_array(pq.read_table(file)) for file in sorted(Path(leaf['directory']).glob('part*.parquet'))]
        rows=np.concatenate(blocks);del blocks
        if len(rows)!=leaf['rows']:raise AssertionError('Leaf input row conservation failure')
        windows=pq.read_table(out/'windows.parquet').to_pylist()
        rows,labels,first,counts=_window_locus_components(rows,windows)
        table=_locus_table(rows,labels,first,counts,windows)
        destination.parent.mkdir(parents=True,exist_ok=True);pending=destination.with_suffix('.pending.parquet')
        pq.write_table(table,pending,compression='zstd',compression_level=3,row_group_size=65536);pending.replace(destination)
        receipt={'leaf_index':int(leaf_index),'plan_signature':plan['plan_signature'],'file':str(destination),
            'observations':len(rows),'loci':len(first),'local_id_start':0,'local_id_stop':len(first),
            'compressed_bytes':destination.stat().st_size,'seconds':time.monotonic()-started,'UTC':c.now()}
        c.write_json(receipt_path,receipt)
        return receipt


def prepare_finalization(out):
    """Register final offsets, then initialize reverse refs exactly once.

    Workers may start finalize_leaf only after refs_initialized.json exists.
    Finalization retries never truncate previously written reference mappings.
    """
    out,work=_paths(out); reg=c.read_json(work/'registration.json'); plan=c.read_json(work/'leaf_plan.json')
    with _lock(work/'controller.lock'):
        shards=[];total=0;rows=0
        for leaf in plan['leaves']:
            grouped=work/'grouped'/f"l{leaf['leaf_index']:07d}.json"
            if not grouped.exists():raise ValueError('All independent grouped leaf receipts are required')
            receipt=c.read_json(grouped)
            if receipt['plan_signature']!=plan['plan_signature'] or receipt['observations']!=leaf['rows']:raise AssertionError('Grouped leaf mismatch')
            shards.append({'leaf_index':leaf['leaf_index'],'file':str(out/'loci'/f"l{leaf['leaf_index']:07d}.parquet"),
                'first_locus_id':total,'stop_locus_id':total+receipt['loci'],'loci':receipt['loci'],'observations':receipt['observations']})
            total+=receipt['loci'];rows+=receipt['observations']
        if rows!=reg['observations']:raise AssertionError('Final plan count conservation failure')
        result={'layout':LAYOUT,'plan_signature':plan['plan_signature'],'loci':total,'observations':rows,'locus_shards':shards}
        result['final_signature']=_digest(result)
        destination=work/'final_plan.json'
        if destination.exists() and c.read_json(destination)!=result:raise AssertionError('Final offsets changed')
        c.write_json(destination,result)
        initialized=work/'refs_initialized.json'
        if initialized.exists():
            if c.read_json(initialized)['final_signature']!=result['final_signature']:raise AssertionError('Reverse refs plan mismatch')
        else:
            if list((work/'finalized').glob('*.json')):raise ValueError('Finalized leaves exist without initialized refs receipt')
            refs=out/'window_locus_refs';refs.mkdir(exist_ok=True)
            for ordinal,count in enumerate(reg['window_counts']):
                if count == 0:
                    # A header-only .npy is exact and needs no mmap/msync. This
                    # matters for empty outside-D windows on the shared grid.
                    np.save(refs/f'w{ordinal:07d}.npy',np.empty(0,dtype=np.int64))
                    continue
                array=np.lib.format.open_memmap(refs/f'w{ordinal:07d}.npy',mode='w+',dtype=np.int64,shape=(count,))
                array[:]=-1;array.flush();del array
            c.write_json(initialized,{'final_signature':result['final_signature'],'windows':reg['windows'],'data_bytes':8*reg['observations'],'UTC':c.now()})
        return result


def finalize_leaf(out,leaf_index,discard_staging=True):
    """Independent final ID/refs job; writes disjoint exact observation slots.

    Complete reference files share OS pages, but distinct leaves write disjoint
    int64 entries because each exact group belongs to one hash leaf. The final
    all-window sentinel check detects any missing write. Receipt follows flush.
    """
    out,work=_paths(out); plan=c.read_json(work/'final_plan.json'); shard=plan['locus_shards'][int(leaf_index)]
    ready=c.read_json(work/'refs_initialized.json')
    if ready['final_signature']!=plan['final_signature']:raise AssertionError('Refs not initialized for final plan')
    receipt_path=work/'finalized'/f'l{leaf_index:07d}.json'
    with _lock(receipt_path.with_suffix('.lock')):
        if receipt_path.exists():
            receipt=c.read_json(receipt_path)
            if receipt['final_signature']!=plan['final_signature']:raise AssertionError('Final leaf signature mismatch')
            if receipt['leaf_index']!=int(leaf_index) or receipt['loci']!=shard['loci'] or receipt['observations']!=shard['observations']:
                raise AssertionError('Final leaf receipt cardinality or identity mismatch')
            if not Path(shard['file']).exists():raise ValueError('Committed final locus shard is missing')
            local=work/'grouped'/f'l{leaf_index:07d}.parquet'
            if discard_staging and local.exists():local.unlink()
            return receipt
        started=time.monotonic();local=work/'grouped'/f'l{leaf_index:07d}.parquet'
        table=pq.read_table(local);ids=table['locus_id'].to_numpy()
        if not np.array_equal(ids,np.arange(shard['loci'])):raise AssertionError('Local locus IDs not dense')
        ids=ids+shard['first_locus_id']; table=table.set_column(table.schema.get_field_index('locus_id'),'locus_id',pa.array(ids,type=pa.int64()))
        final=Path(shard['file']);final.parent.mkdir(exist_ok=True);pending=final.with_suffix('.pending.parquet')
        pq.write_table(table,pending,compression='zstd',compression_level=3,row_group_size=65536);pending.replace(final)
        window_lists=table['window_ordinals'].combine_chunks(); observation_lists=table['observation_ordinals'].combine_chunks()
        offsets=window_lists.offsets.to_numpy(); windows=window_lists.values.to_numpy();ordinals=observation_lists.values.to_numpy()
        if not np.array_equal(offsets,observation_lists.offsets.to_numpy()):raise AssertionError('Window and observation memberships misaligned')
        members=np.repeat(ids,np.diff(offsets));order=np.argsort(windows,kind='stable');ordered=windows[order]
        cuts=np.flatnonzero(np.r_[True,ordered[1:]!=ordered[:-1],True])
        touched=0
        for begin,end in zip(cuts[:-1],cuts[1:]):
            selected=order[begin:end];ordinal=int(ordered[begin]);reference=np.load(out/'window_locus_refs'/f'w{ordinal:07d}.npy',mmap_mode='r+')
            prior=reference[ordinals[selected]]
            if np.any((prior!=-1)&(prior!=members[selected])):raise AssertionError('A different leaf already owns an observation slot')
            reference[ordinals[selected]]=members[selected];reference.flush();del reference;touched+=1
        receipt={'leaf_index':int(leaf_index),'final_signature':plan['final_signature'],'file':str(final),
            'loci':shard['loci'],'observations':len(members),'window_reference_files_touched':touched,
            'compressed_bytes':final.stat().st_size,'seconds':time.monotonic()-started,'UTC':c.now()}
        if len(members)!=shard['observations']:raise AssertionError('Final leaf observation count mismatch')
        c.write_json(receipt_path,receipt)
        if discard_staging:local.unlink()
        return receipt


def publish_complete(out):
    """One bounded scan of all reverse refs; publish original reader schema."""
    out,work=_paths(out);reg=c.read_json(work/'registration.json');plan=c.read_json(work/'final_plan.json')
    with _lock(work/'controller.lock'):
        for shard in plan['locus_shards']:
            receipt=c.read_json(work/'finalized'/f"l{shard['leaf_index']:07d}.json")
            if receipt['final_signature']!=plan['final_signature'] or receipt['observations']!=shard['observations'] or receipt['loci']!=shard['loci'] or receipt['leaf_index']!=shard['leaf_index']:raise AssertionError('Final leaf receipt mismatch')
            if pq.ParquetFile(shard['file']).metadata.num_rows!=shard['loci']:raise AssertionError('Final locus shard row count mismatch')
        for ordinal,count in enumerate(reg['window_counts']):
            array=np.load(out/'window_locus_refs'/f'w{ordinal:07d}.npy',mmap_mode='r')
            if len(array)!=count:raise AssertionError('Reverse ref cardinality changed')
            for start in range(0,count,1_000_000):
                block=array[start:start+1_000_000]
                if np.any(block<0) or np.any(block>=plan['loci']):raise AssertionError('Missing or out-of-range locus reference')
            del array
        result={'status':'complete','schema':SCHEMA,'scientific_contract':CONTRACT,'state_schema':reg['state_schema'],
            'windows':reg['windows'],'observations':reg['observations'],'loci':plan['loci'],'observed_types':reg['observed_types'],
            'views':reg['views'],'locus_shards':plan['locus_shards'],'parallel_locus_layout':LAYOUT,
            'observations_retained':'all original committed observations; no recomputation or filtering',
            'Q':'not_measured','primary_host':'primary_context_not_frozen','footprints':'queryable_reference','UTC':c.now()}
        c.write_json(out/'complete.json',result)
        return result
