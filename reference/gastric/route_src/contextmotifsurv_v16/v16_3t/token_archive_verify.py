"""Independent decode, original token hashes, and bounded precision checks."""
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def decode(payload):
    if payload[:8] != b'V16TOK01' or len(payload) < 12:
        raise ValueError('feature block magic mismatch')
    length = struct.unpack('<I', payload[8:12])[0]
    if not 0 < length <= 65536 or 12+length > len(payload):
        raise ValueError('invalid feature block header bound')
    h = json.loads(payload[12:12+length])
    if (h.get('schema') != 'v16_3t_qualified_token_bounded_precision_archive.1'
            or h.get('dimensions') != 1280 or type(h.get('rows')) is not int
            or not 0 < h['rows'] <= 8192 or h.get('dtype') not in ('<f2','<f4')
            or h.get('codec') != 'zstd' or h.get('layout') != 'int64_indices_then_byteplanes'):
        raise ValueError('invalid feature block contract')
    if (h.get('relative_L2_limit') != 0.0005
            or not 0 <= h.get('maximum_per_cell_relative_L2_error',-1) <= 0.0005):
        raise ValueError('unknown or exceeded precision bound')
    width = 2 if h['dtype'] == '<f2' else 4
    n = h['rows']
    expected_size = n*8+n*1280*width
    compressed = payload[12+length:]
    if h.get('raw_bytes') != expected_size or hashlib.sha256(compressed).hexdigest() != h.get('compressed_sha256'):
        raise ValueError('feature block size/checksum mismatch')
    raw = pa.decompress(compressed, decompressed_size=expected_size, codec='zstd', asbytes=True)
    indices = np.frombuffer(raw[:n*8],dtype='<i8').copy()
    planes = np.frombuffer(raw[n*8:],dtype='u1').reshape(width,-1)
    values = planes.T.copy().reshape(-1).view(h['dtype']).reshape(n,1280).astype('<f4')
    if (np.any(np.diff(indices)<=0) or not np.isfinite(values).all()
            or hashlib.sha256(indices.tobytes()).hexdigest()!=h.get('index_sha256')
            or hashlib.sha256(values.tobytes()).hexdigest()!=h.get('float32_sha256')):
        raise ValueError('feature decoding is not bitwise reversible')
    return h,indices,values


def verify(ctx,directory,binding,publish=False):
    from .context import digest
    from .setup import json_artifact
    t0=time.monotonic();directory=Path(directory)
    manifest=directory/'manifest.json'
    info=json.loads(manifest.read_text())
    complete=directory/'complete.json'
    previous=json.loads(complete.read_text()) if complete.exists() else None
    compare_source=previous is None
    if info.get('binding')!=binding or info.get('dimension')!=1280:
        raise ValueError('feature manifest source changed')
    compact=ctx.result_dir/'compact'
    # Rebind without relying on the producer's function or its claimed hashes.
    actual=dict(wsi_id=ctx.wsi_id,policy='v16_3t_qualified_token_bounded_precision_archive.1',
                node_raw_index_sha256=digest(compact/'dedup/node_raw_index.npy'),
                tile_index_sha256=digest(compact/'raw/tile_index.parquet'),
                qualified_token_digests_sha256=digest(compact/'dedup/qualified_token_digests.json'))
    if actual!=binding:raise ValueError('feature input identity changed')
    nodes=np.load(compact/'dedup/node_raw_index.npy',allow_pickle=False)
    if nodes.ndim!=1 or np.any(np.diff(nodes)<=0):raise ValueError('noncanonical nodes')
    tiles=pq.read_table(compact/'raw/tile_index.parquet').to_pylist()
    q=json.loads((compact/'dedup/qualified_token_digests.json').read_text())
    if q.get('status')!='complete' or q['rows']!=len(nodes):raise ValueError('incomplete source digests')
    expected={x['tile_id']:x['digest'] for x in q['tiles']}
    if len(expected)!=len(tiles):raise ValueError('source tile coverage mismatch')
    hashers={x['tile_id']:hashlib.sha256() for x in tiles}
    counts={x['tile_id']:0 for x in tiles}
    ends=np.asarray([x['raw_stop'] for x in tiles],dtype=np.int64)
    position=0;size=0;maximum_relative=0.0;bitwise_equal=True
    for ordinal,row in enumerate(info['blocks']):
        if row['file']!='block_%06d.v16tok'%ordinal:raise ValueError('unexpected block order/path')
        path=directory/row['file']
        if path.is_symlink() or not path.is_file():raise ValueError('unsafe or missing feature block')
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=row['sha256'] or len(payload)!=row['bytes']:
            raise ValueError('stored feature block changed')
        h,index,X=decode(payload)
        if (h['binding']!=binding or h['ordinal']!=ordinal or len(index)!=row['rows']
                or h['dtype']!=row['dtype'] or int(index[0])!=row['first_raw_index']
                or int(index[-1])!=row['last_raw_index']):
            raise ValueError('feature block identity mismatch')
        if not np.array_equal(index,nodes[position:position+len(index)]):
            raise ValueError('features missing, duplicated or reordered relative to graph nodes')
        belongs=np.searchsorted(ends,index,side='right')
        original_block=hashlib.sha256()
        for number in np.unique(belongs):
            tile=tiles[number];sel=belongs==number
            if np.any(index[sel]<tile['raw_start']):raise ValueError('feature node outside source tile')
            tid=tile['tile_id'];counts[tid]+=int(sel.sum())
            if compare_source:
                table=pq.read_table(compact/'raw'/(tid+'.parquet'),columns=['token_row'])
                rows=table['token_row'].to_numpy()[index[sel]-int(tile['raw_start'])]
                original=np.load(ctx.scratch_dir/'raw_tokens'/(tid+'.npy'),mmap_mode='r',allow_pickle=False)
                if original.dtype.str!='<f4' or original.shape!=(tile['raw_rows'],1280):
                    raise ValueError('original source matrix changed')
                source=np.ascontiguousarray(original[rows]);observed=X[sel]
                hashers[tid].update(source.tobytes());original_block.update(source.tobytes())
                with np.errstate(over='ignore',invalid='ignore'):
                    reference=source.astype(h['dtype']).astype('<f4')
                if not np.array_equal(reference.view('u4'),observed.view('u4')):
                    raise ValueError('decoded archive differs from independently rounded source')
                diff=observed.astype(np.float64)-source
                norm=np.sqrt(np.sum(source.astype(np.float64)**2,axis=1))
                err=np.sqrt(np.sum(diff**2,axis=1))/np.maximum(norm,np.finfo(float).tiny)
                observed_max=float(np.max(err));maximum_relative=max(maximum_relative,observed_max)
                if observed_max>0.0005:raise ValueError('per-cell precision bound exceeded')
                bitwise_equal &= np.array_equal(observed.view('u4'),source.view('u4'))
        if compare_source and original_block.hexdigest()!=h['source_float32_sha256']:
            raise ValueError('block source digest differs from original tokens')
        position+=len(index);size+=len(payload)
    if position!=len(nodes) or info['rows']!=position or size!=info['bytes']:
        raise ValueError('feature archive incomplete')
    if set(p.name for p in directory.glob('block_*.v16tok'))!={r['file'] for r in info['blocks']}:
        raise ValueError('unexpected feature blocks')
    for tile in tiles:
        tid=tile['tile_id'];target=expected[tid]
        if counts[tid]!=target['rows'] or (compare_source and hashers[tid].hexdigest()!=target['payload_sha256']):
            raise ValueError('archive source differs from original qualified tokens: '+tid)
    receipt=dict(schema='v16_3t_independent_qualified_token_archive.1',status='complete',passed=True,
                 binding=binding,manifest_sha256=digest(manifest),rows=position,dimensions=1280,
                 bytes=size,original_source_independently_checked=True,
                 all_original_qualified_source_payloads_bitwise_equal=True,
                 decoded_values_bitwise_equal_to_original=bool(bitwise_equal),
                 maximum_per_cell_relative_L2_error=maximum_relative,
                 relative_L2_limit=0.0005,
                 verification_seconds=time.monotonic()-t0)
    if previous is not None:
        old=previous
        if (any(old.get(k)!=receipt[k] for k in ('schema','status','passed','binding','manifest_sha256','rows','dimensions','bytes','original_source_independently_checked','all_original_qualified_source_payloads_bitwise_equal','relative_L2_limit'))
                or not 0<=old.get('maximum_per_cell_relative_L2_error',-1)<=0.0005):
            raise ValueError('feature completion changed')
        return old
    if not publish:raise ValueError('feature completion receipt missing')
    json_artifact(ctx,complete,receipt)
    return receipt
