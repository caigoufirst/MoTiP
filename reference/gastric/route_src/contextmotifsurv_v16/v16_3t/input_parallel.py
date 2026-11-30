"""Ordered tile maps and independent dedup predicates; global decisions stay serial."""
from contextlib import closing
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .compact import restore_raw_table, sha
from .replay import canonical_token_digest
from .cpu_pool import parallel_map
from .execution_policy import MAX_COMPUTE_WORKERS

FIELDS = ('raw_id','tile_id','x_um','y_um','raw_type','type_prob','in_D','contour_area_um2')
_CTX = None


def initialize(ctx, payload):
    global _CTX
    _CTX = ctx


def raw_tile(tile):
    out = _CTX.result_dir/'compact/raw'
    tid = tile['tile_id']
    path, receipt_path = out/(tid+'.parquet'), out/(tid+'.complete.json')
    receipt = json.loads(receipt_path.read_text())
    if receipt['status']!='complete' or receipt['tile']['tile_id']!=tid:
        raise ValueError('raw tile not complete')
    for name,expected in receipt['files'].items():
        if sha(out/name)!=expected:
            raise ValueError('raw inference tile checksum changed: '+str(path))
    table = pq.read_table(path)
    original = restore_raw_table(table,tile) if len(table) else table
    ids = table['raw_id'].to_pylist()
    if ids!=sorted(set(ids)) or len(table)!=receipt['raw_rows']:
        raise ValueError('raw tile identity/order differs')
    columns={key:original[key].to_pylist() if len(table) else [] for key in FIELDS}
    polygons=(original['contour_wkb'].filter(pa.array(original['in_D'].to_numpy())).to_pylist()
              if len(table) else [])
    if not np.array_equal(table['raw_index'].to_numpy(),np.arange(len(table),dtype=np.int64)):
        raise ValueError('production raw index must remain immutable tile-local ordinal')
    # Repeat actual hashes after decoding; never substitute declared receipt SHA.
    hashes={name:sha(out/name) for name in receipt['files']}
    if hashes!=receipt['files']:
        raise ValueError('raw tile changed during decoding')
    return {'columns':columns,'polygons':polygons,'rows':len(table),'tile_id':tid,
            'raw_table_sha256':hashes[tid+'.parquet'],'mask_sha256':hashes[tid+'.masks.npy']}


def raw_input_parallel(ctx, maximum_workers=MAX_COMPUTE_WORKERS):
    from .pipeline import bounded_table, stable
    tiles=pq.read_table(ctx.manifest_dir/'tiles.parquet').to_pylist()
    columns={key:[] for key in FIELDS}
    polygons,tile_index,identities,position=[],[],[],0
    with closing(parallel_map(ctx,'raw_input',__name__+':raw_tile',tiles,
            initializer=__name__+':initialize',maximum_workers=maximum_workers,
            bind_paths=[Path(__file__).with_name('compact.py'),ctx.manifest_dir/'tiles.parquet'])) as results:
        for ordinal,row in enumerate(results):
            tile=tiles[ordinal]
            if row['tile_id']!=tile['tile_id']:
                raise ValueError('parallel raw input tile order changed')
            for key in columns:columns[key].extend(row['columns'][key])
            polygons.extend(row['polygons'])
            tile_index.append({'tile_id':row['tile_id'],'tile_ordinal':int(tile['tile_ordinal']),
                'raw_start':position,'raw_stop':position+row['rows'],'raw_rows':row['rows']})
            position+=row['rows']
            identities.append({key:row[key] for key in ('tile_id','raw_table_sha256','mask_sha256')})
            identities[-1]['raw_rows']=row['rows']
    if len(tile_index)!=len(tiles):raise ValueError('missing raw tile results')
    frame=pd.DataFrame(columns)
    if frame.raw_id.tolist()!=sorted(set(frame.raw_id)):
        raise ValueError('canonical tile order is not global raw ID order')
    bounded_table(ctx,ctx.result_dir/'compact/raw/tile_index.parquet',pa.Table.from_pylist(tile_index))
    from shapely import from_wkb
    geometry=from_wkb(np.asarray(polygons,object))
    return frame,geometry,tile_index,{'raw_ids':stable(frame.raw_id.tolist()),'raw_count':len(frame),'tiles':identities}


def qualified_tile(payload):
    from .pipeline import stable
    tid=payload['tile_id'];out=_CTX.result_dir/'compact'
    receipt=json.loads((out/'raw'/(tid+'.complete.json')).read_text())
    frame=pq.read_table(out/'raw'/(tid+'.parquet')).to_pandas()
    if not len(frame):
        for key in ('token_row','bbox_local','token_grid_bbox'):frame[key]=[]
    subset_set=set(payload['qualified_ids'])
    subset=[raw_id for raw_id in frame.raw_id if raw_id in subset_set]
    if set(subset)!=subset_set:raise ValueError('qualified tile ID partition differs from original raw')
    tokens_path=_CTX.scratch_dir/'raw_tokens'/(tid+'.npy')
    if not tokens_path.exists():
        path=out/'dedup/qualified_token_digests.json'
        if not path.exists():raise ValueError('original token scratch absent before representative digest')
        found=[r for r in json.loads(path.read_text())['tiles'] if r['tile_id']==tid]
        if len(found)!=1 or found[0]['digest']['raw_id_order_sha256']!=stable(subset):
            raise ValueError('retained qualified digest does not bind current node order')
        return found[0]
    tokens=np.load(tokens_path,mmap_mode='r',allow_pickle=False)
    if canonical_token_digest(frame,tokens)!=receipt['raw_token_digest']:
        raise ValueError('original token digest mismatch before qualified subset')
    current=canonical_token_digest(frame,tokens,ordered_ids=subset)
    if receipt.get('qualified_token_digest') not in (None,current):
        raise ValueError('qualified token subset digest changed')
    return {'tile_id':tid,'digest':current}


def representative_digests_parallel(ctx,tile_index,node_ids,maximum_workers=MAX_COMPUTE_WORKERS):
    from .pipeline import bounded_json
    by_tile={row['tile_id']:[] for row in tile_index}
    for raw_id in node_ids:
        parts=raw_id.rsplit(':',2)
        if len(parts)!=3 or parts[0]!=ctx.wsi_id or parts[1] not in by_tile:
            raise ValueError('qualified cell ID does not map to a frozen WSI tile')
        by_tile[parts[1]].append(raw_id)
    payloads=({'tile_id':tile['tile_id'],'qualified_ids':by_tile[tile['tile_id']]} for tile in tile_index)
    with closing(parallel_map(ctx,'representative_digests',__name__+':qualified_tile',payloads,
            initializer=__name__+':initialize',maximum_workers=maximum_workers,
            bind_paths=[Path(__file__).with_name('replay.py')])) as results:
        records=list(results)
    if [r['tile_id'] for r in records]!=[t['tile_id'] for t in tile_index]:
        raise ValueError('qualified digest results differ from canonical tile order')
    bounded_json(ctx,ctx.result_dir/'compact/dedup/qualified_token_digests.json',{
        'status':'complete','rows':sum(r['digest']['rows'] for r in records),
        'representative_order':'canonical graph cell_id order, split by original tile',
        'raw_token_retention':'replay_source_digest_bounded_witnesses','tiles':records})
    return records


def pair_batch(payload):
    from shapely import from_wkb
    rows=[]
    for i,j,a,b,area_a,area_b,wkb_a,wkb_b in payload:
        distance=float(np.linalg.norm(np.asarray(a,np.float64)-np.asarray(b,np.float64)))
        inter=float(from_wkb(wkb_a).intersection(from_wkb(wkb_b)).area)
        union=area_a+area_b-inter
        iou=inter/union if union>0 else 0.
        cm,im=distance<=3.,iou>=.2
        rows.append({'a':i,'b':j,'distance_um':distance,'contour_iou':iou,
            'centroid_match':cm,'iou_match':im,'matching':cm or im,
            'decision':'not_matching','matching_order':-1})
    return rows


def bbox_pair_batch(payload):
    """Exact envelope intersections within one bounded ownership/query block."""
    from shapely import box
    from shapely.strtree import STRtree
    owners, owner_bounds, queries, query_bounds = payload
    tree = STRtree(box(*np.asarray(owner_bounds, np.float64).T))
    query_index, owner_index = tree.query(box(*np.asarray(query_bounds, np.float64).T))
    a = np.asarray(queries, np.int64)[query_index]
    b = np.asarray(owners, np.int64)[owner_index]
    keep = a < b
    return np.column_stack((a[keep], b[keep]))


def _spatial_owner_groups(envelopes, valid, group_size):
    """Partition owners into local 2D groups, independent of original ID order."""
    centers = envelopes[:, :2] * .5 + envelopes[:, 2:] * .5
    pending = [valid] if len(valid) else []
    while pending:
        owners = pending.pop()
        if len(owners) <= group_size:
            yield owners
            continue
        local = centers[owners]
        axis = int(np.argmax(np.ptp(local, axis=0)))
        order = owners[np.argsort(local[:, axis], kind='stable')]
        middle = len(order) // 2
        # A depth-first left/right traversal uses only O(N) index storage.
        pending.extend((order[middle:], order[:middle]))


def candidate_pairs_parallel(ctx, xy, polygons, maximum_workers=MAX_COMPUTE_WORKERS, group_size=512):
    """Original KD pairs plus every original cross-envelope pair, exactly once.

    The parent asks the original global tree one coarse query per owner group.
    Its envelope contains every owner envelope, so its candidate set contains
    every possible owner intersection. Workers refine those candidates against
    at most 512 owner envelopes and 512 query envelopes. Ownership by larger
    original index removes duplicates without changing the global sorted order.
    """
    from scipy.spatial import cKDTree
    from shapely import bounds, box, is_empty, is_missing
    from shapely.strtree import STRtree
    if type(group_size) is not int or not 1 <= group_size <= 512:
        raise ValueError('candidate discovery requires bounded groups of at most 512')
    pairs = set(map(tuple, cKDTree(xy).query_pairs(3., output_type='ndarray'))) if len(xy) else set()
    envelopes = np.asarray(bounds(polygons), np.float64).reshape(-1, 4)
    finite = np.isfinite(envelopes).all(axis=1)
    if np.any(~finite & ~(is_empty(polygons) | is_missing(polygons))):
        raise ValueError('nonempty contour has a nonfinite search envelope')
    valid = np.flatnonzero(finite)
    tree = STRtree(polygons)
    def batches():
        for owners in _spatial_owner_groups(envelopes, valid, group_size):
            owner_bounds = envelopes[owners]
            envelope = box(float(owner_bounds[:, 0].min()), float(owner_bounds[:, 1].min()),
                           float(owner_bounds[:, 2].max()), float(owner_bounds[:, 3].max()))
            queries = tree.query(envelope)
            queries = queries[queries < owners.max()]
            for offset in range(0, len(queries), group_size):
                query = queries[offset:offset + group_size]
                yield owners, owner_bounds, query, envelopes[query]
    with closing(parallel_map(ctx, 'dedup_discovery', __name__ + ':bbox_pair_batch', batches(),
            maximum_workers=maximum_workers)) as results:
        for rows in results:
            pairs.update(map(tuple, rows))
    return pairs


def graph_shard_input(payload):
    """Read one completed graph shard; only the parent reduces ordered outputs."""
    from .pipeline import require_stage
    receipt, version, read_edges = payload
    directory = _CTX.result_dir / 'compact/graph/edge_shards' / receipt['name']
    binding = {'graph_version': version, 'start': receipt['start'], 'end': receipt['end']}
    if (receipt['binding'] != binding
            or sha(directory / 'complete.json') != receipt['complete_sha256']
            or require_stage(directory, binding) is None):
        raise ValueError('parallel graph shard evidence changed before aggregation')
    if not read_edges:
        return {'name': receipt['name']}
    table = pq.read_table(directory / 'edges.parquet')
    mask = table['accepted'].to_numpy()
    accepted = np.column_stack((table['a'].to_numpy()[mask], table['b'].to_numpy()[mask]))
    # The original receipt binds all evidence; verify it still binds the table
    # after decoding before handing scientific values back to the coordinator.
    if sha(directory / 'edges.parquet') != receipt['files']['edges.parquet']:
        raise ValueError('graph shard changed during aggregation read')
    return {'name': receipt['name'], 'accepted': accepted, 'totals': receipt['totals']}


def graph_shards_parallel(ctx, shards, version, *, read_edges=True, maximum_workers=MAX_COMPUTE_WORKERS):
    payloads = ((receipt, version, read_edges) for receipt in shards)
    with closing(parallel_map(ctx, 'graph_reduce' if read_edges else 'graph_resume',
            __name__ + ':graph_shard_input', payloads, initializer=__name__ + ':initialize',
            maximum_workers=maximum_workers, bind_paths=[Path(__file__).with_name('pipeline.py')])) as results:
        for index, row in enumerate(results):
            if row['name'] != shards[index]['name']:
                raise ValueError('graph input shards changed canonical order')
            yield row


def candidate_rows(ctx,pairs,tids,xy,areas,polygons,maximum_workers=MAX_COMPUTE_WORKERS):
    """Global candidate set stays exact; each numerical predicate is independent."""
    def batches():
        batch=[]
        for i,j in sorted(pairs):
            if tids[i]==tids[j]:continue
            batch.append((i,j,xy[i],xy[j],areas[i],areas[j],polygons[i].wkb,polygons[j].wkb))
            if len(batch)==2048:
                yield batch;batch=[]
        if batch:yield batch
    with closing(parallel_map(ctx,'dedup_pairs',__name__+':pair_batch',batches(),
            maximum_workers=maximum_workers)) as results:
        return [row for batch in results for row in batch]
