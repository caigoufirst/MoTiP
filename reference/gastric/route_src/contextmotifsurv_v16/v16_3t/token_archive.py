"""Retain graph-qualified 1280-D tokens for later train-only state fitting.

Binary16 storage is allowed only below a per-cell relative L2 error of 0.0005;
otherwise the entire block keeps float32. No present science consumes this
sidecar. Byte shuffle and Zstandard are lossless after the stated quantization.
The original graph/raw-index mapping supplies cell IDs and parent types.
"""
from pathlib import Path
import hashlib
import json
import struct
import time
import os
import re
import stat

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

POLICY = 'v16_3t_qualified_token_bounded_precision_archive.1'
MAGIC = b'V16TOK01'
DIM = 1280
ROWS = 8192
RELATIVE_L2_LIMIT = 0.0005


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(indices, tokens, binding, ordinal):
    indices = np.ascontiguousarray(indices, dtype='<i8')
    tokens = np.ascontiguousarray(tokens)
    if (tokens.dtype.str != '<f4' or tokens.shape != (len(indices), DIM)
            or not 0 < len(indices) <= ROWS or not np.isfinite(tokens).all()
            or np.any(np.diff(indices) <= 0)):
        raise ValueError('invalid canonical feature block')
    with np.errstate(over='ignore', invalid='ignore'):
        half = tokens.astype('<f2')
        restored = half.astype('<f4')
        delta = restored - tokens
        denom = np.maximum(np.einsum('ij,ij->i',tokens,tokens,dtype=np.float64),np.finfo(float).tiny)
        relative = np.sqrt(np.einsum('ij,ij->i',delta,delta,dtype=np.float64)/denom)
        allowed = bool(np.isfinite(restored).all() and np.max(relative) <= RELATIVE_L2_LIMIT)
        exact = np.array_equal(restored.view('<u4'), tokens.view('<u4'))
    values = half if allowed else tokens
    decoded = restored if allowed else tokens
    shuffled = values.view('u1').reshape(-1, values.dtype.itemsize).T.copy().tobytes()
    index_bytes = indices.tobytes()
    payload = pa.compress(index_bytes + shuffled, codec='zstd', asbytes=True)
    header = dict(schema=POLICY, binding=binding, ordinal=int(ordinal), rows=len(indices),
                  dimensions=DIM, dtype=values.dtype.str, layout='int64_indices_then_byteplanes',
                  codec='zstd', index_sha256=sha(index_bytes),
                  float32_sha256=sha(decoded.tobytes()), source_float32_sha256=sha(tokens.tobytes()),
                  compressed_sha256=sha(payload),
                  raw_bytes=len(index_bytes) + len(shuffled),
                  precision=('exact_binary16' if exact else 'bounded_binary16') if allowed else 'original_binary32',
                  maximum_per_cell_relative_L2_error=float(np.max(relative)) if allowed else 0.0,
                  relative_L2_limit=RELATIVE_L2_LIMIT)
    body = json.dumps(header, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return MAGIC + struct.pack('<I', len(body)) + body + payload, header


def binding_for(ctx):
    from .context import digest
    compact = ctx.result_dir / 'compact'
    return dict(wsi_id=ctx.wsi_id, policy=POLICY,
                node_raw_index_sha256=digest(compact / 'dedup/node_raw_index.npy'),
                tile_index_sha256=digest(compact / 'raw/tile_index.parquet'),
                qualified_token_digests_sha256=digest(compact / 'dedup/qualified_token_digests.json'))


def selected_tiles(ctx):
    """Stream only qualified representatives; check existing original digests."""
    compact = ctx.result_dir / 'compact'
    nodes = np.load(compact / 'dedup/node_raw_index.npy', allow_pickle=False)
    if nodes.ndim != 1 or not np.issubdtype(nodes.dtype, np.integer) or np.any(np.diff(nodes) <= 0):
        raise ValueError('noncanonical graph node raw indices')
    qualified = json.loads((compact / 'dedup/qualified_token_digests.json').read_text())
    if qualified.get('status') != 'complete' or qualified['rows'] != len(nodes):
        raise ValueError('qualified source digest is not complete')
    expected = {r['tile_id']: r['digest'] for r in qualified['tiles']}
    index = pq.read_table(compact / 'raw/tile_index.parquet').to_pylist()
    if len(expected) != len(index):
        raise ValueError('qualified tile coverage differs')
    seen = 0
    for tile in index:
        tid = tile['tile_id']
        left, right = np.searchsorted(nodes, [int(tile['raw_start']), int(tile['raw_stop'])])
        selected = np.asarray(nodes[left:right], dtype='<i8')
        target = expected[tid]
        if target['rows'] != len(selected) or target['shape'] != [len(selected), DIM]:
            raise ValueError('qualified rows or feature dimension changed')
        if not len(selected):
            if target['payload_sha256'] != sha(b''):
                raise ValueError('empty qualified token digest changed')
            continue
        table = pq.read_table(compact / 'raw' / (tid + '.parquet'), columns=['token_row'])
        local = selected - int(tile['raw_start'])
        token_rows = table['token_row'].to_numpy()[local]
        source = ctx.scratch_dir / 'raw_tokens' / (tid + '.npy')
        tokens = np.load(source, mmap_mode='r', allow_pickle=False)
        if tokens.dtype.str != '<f4' or tokens.shape != (int(tile['raw_rows']), DIM):
            raise ValueError('original token matrix differs from registered raw tile')
        X = np.ascontiguousarray(tokens[token_rows])
        if sha(X.tobytes()) != target['payload_sha256']:
            raise ValueError('retained tokens do not equal independently bound originals')
        seen += len(X)
        yield selected, X
    if seen != len(nodes):
        raise ValueError('feature source does not cover every graph node')


def retain(ctx):
    """Idempotent bounded blocks, then an independent full decode before cleanup."""
    from .context import digest
    from .setup import json_artifact
    from .token_archive_verify import verify
    destination = ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1'
    # A killed atomic writer leaves evidence. Move only recognized feature
    # partials from a dead PID, on the same filesystem and through the ledger.
    # No glob deletion and no partial is ever accepted as committed data.
    for path in destination.glob('*.tmp'):
        match = re.fullmatch(r'(block_[0-9]{6}\.v16tok|manifest\.json|complete\.json)\.([0-9]+)\.tmp', path.name)
        if match is None:
            raise ValueError('unknown feature partial; preserve for diagnosis')
        import psutil
        if psutil.pid_exists(int(match[2])):
            raise ValueError('feature partial owner PID still exists')
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError('unsafe feature partial')
        target = path.with_name('retained_' + path.name[:-4] + '_' + digest(path) + '.evidence')
        ctx.budget.rename(path, target)
    binding = binding_for(ctx)
    complete = destination / 'complete.json'
    if complete.exists():
        return verify(ctx, destination, binding)
    started = time.monotonic()
    records = []
    buffers_i, buffers_x, filled = [], [], 0

    def commit():
        nonlocal buffers_i, buffers_x, filled
        indices = np.concatenate(buffers_i)
        X = np.concatenate(buffers_x)
        payload, header = encode(indices, X, binding, len(records))
        path = destination / ('block_%06d.v16tok' % len(records))
        hashed = sha(payload)
        if path.exists():
            # A committed block without a final receipt is reusable only by
            # exact deterministic recomputation. Conflicting evidence stays put.
            if digest(path) != hashed:
                raise ValueError('existing feature block conflicts with original source')
        else:
            with ctx.budget.artifact(path, len(payload) + 65536) as stream:
                stream.write(payload)
        records.append(dict(file=path.name, sha256=hashed, bytes=len(payload),
                            rows=filled, dtype=header['dtype'],
                            first_raw_index=int(indices[0]), last_raw_index=int(indices[-1])))
        buffers_i, buffers_x, filled = [], [], 0

    for indices, X in selected_tiles(ctx):
        offset = 0
        while offset < len(X):
            count = min(ROWS - filled, len(X) - offset)
            buffers_i.append(indices[offset:offset + count])
            buffers_x.append(X[offset:offset + count])
            filled += count
            offset += count
            if filled == ROWS:
                commit()
    if filled:
        commit()
    extras = set(p.name for p in destination.glob('block_*.v16tok')) - {r['file'] for r in records}
    if extras:
        raise ValueError('unexpected feature blocks; preserve and investigate')
    value = dict(schema=POLICY, status='written_pending_independent_decode', binding=binding,
                 dimension=DIM, rows=sum(r['rows'] for r in records), blocks=records,
                 bytes=sum(r['bytes'] for r in records), write_seconds=time.monotonic()-started,
                 parent_types='existing graph-qualified parent mapping, unchanged',
                 PCA_fitted=False, clinical_or_tissue_inputs_used=False,
                 morphology_texture='not_computed_by_this_archive',
                 representation='full1280_no_PCA_bounded_float16_with_float32_fallback',
                 original_scientific_inference_and_graph_unchanged=True,
                 maximum_per_cell_relative_L2_error_allowed=RELATIVE_L2_LIMIT)
    manifest = destination / 'manifest.json'
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if any(old[k] != value[k] for k in ('schema', 'binding', 'dimension', 'rows', 'blocks', 'bytes')):
            raise ValueError('existing feature manifest conflicts')
    else:
        json_artifact(ctx, manifest, value)
    verified = verify(ctx, destination, binding, publish=True)
    verified['operation_seconds'] = time.monotonic()-started
    print(json.dumps({'event':'qualified_token_archive_complete', 'wsi_id':ctx.wsi_id,
                      'rows':value['rows'], 'bytes':value['bytes'],
                      'seconds':verified['operation_seconds']}), flush=True)
    return verified
