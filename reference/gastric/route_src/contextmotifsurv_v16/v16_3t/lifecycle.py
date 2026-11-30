"""Verified publication, exact registered temporary cleanup, and source states."""
from pathlib import Path
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .budget import NS, now
from .context import digest
from .setup import json_artifact
from .replay import canonical_token_digest


def require_br_gate(ctx):
    base = ctx.results_dir / 'verification/TCGA-BR-7703-01Z-00-DX1'
    compact = json.loads((base / 'compact_complete.json').read_text())
    replay = json.loads((base / 'replay_evidence.json').read_text())
    if compact.get('passed') is not True or replay.get('passed') is not True:
        raise ValueError('BR compact/replay independent gate not passed')
    compact_dir = ctx.results_dir / 'wsis/TCGA-BR-7703-01Z-00-DX1/compact'
    if compact['metadata_sha256'] != digest(compact_dir / 'metadata.json'):
        raise ValueError('BR compact metadata changed after independent verification')
    return {'compact_verification_sha256': digest(base / 'compact_complete.json'),
            'replay_verification_sha256': digest(base / 'replay_evidence.json')}


def checkpoint(ctx, **fields):
    path = ctx.manifest_dir / 'checkpoint.json'
    value = json.loads(path.read_text()) if path.exists() else {'wsi_id': ctx.wsi_id, 'patient_id': ctx.patient_id}
    value.update(UTC=now(), **fields)
    json_artifact(ctx, path, value)
    return value


def publish_br(ctx):
    gate = require_br_gate(ctx)
    out = ctx.result_dir / 'compact'
    meta = json.loads((out / 'metadata.json').read_text())
    previous_path = ctx.result_dir / 'complete.json'
    if previous_path.exists():
        previous = validate_completion(ctx)
        if previous.get('reused_BR') is not True or previous.get('independent_verification') != gate:
            raise ValueError('existing BR completion has incompatible regression/replay gates')
        return previous
    value = {'status': 'complete', 'UTC': now(), 'wsi_id': ctx.wsi_id, 'patient_id': ctx.patient_id,
             'reused_BR': True, 'old_assets_readonly': True, 'metadata_sha256': digest(out / 'metadata.json'),
             'raw_count': meta['raw_count'], 'node_count': meta['node_count'], 'edge_count': meta['edge_count'],
             'instance_counts': meta['instance_counts'], 'graph_version': meta['graph_version'],
             'independent_verification': gate, 'raw_token_retention': 'replay_source_digest_bounded_witnesses',
             'old_BR_complete_raw_cache_retained': True, 'O': None, 'F': None,
             'O_F_reason': 'cell_dictionary_not_frozen'}
    json_artifact(ctx, ctx.result_dir / 'complete.json', value)
    checkpoint(ctx, status='complete', detection='old_BR_readonly', dedup='complete', graph='complete',
               instances='complete', independent_verification='complete',
               formal_Q='measured', completion_receipt=str(ctx.result_dir / 'complete.json'))
    return value


def publish_wsi(ctx, verification_path):
    path = Path(verification_path)
    verified = json.loads(path.read_text())
    if verified.get('passed') is not True:
        raise ValueError('independent WSI verification not passed')
    compact = ctx.result_dir / 'compact'
    meta = json.loads((compact / 'metadata.json').read_text())
    if verified.get('metadata_sha256') != digest(compact / 'metadata.json'):
        raise ValueError('independent WSI verification does not bind current metadata')
    for stem in ('state_Q', 'patch_Q'):
        table = pq.read_table(compact / 'Q' / ('partial_' + stem + '.parquet'))
        q = table['partial_Q']
        table = table.set_column(table.schema.get_field_index('Q'), 'Q', q).drop(['partial_Q'])
        table = table.set_column(table.schema.get_field_index('measurement_status'), 'measurement_status',
                                 pa.array(['complete'] * len(table)))
        with ctx.budget.artifact(compact / 'Q' / (stem + '.parquet'), table.nbytes * 3 + 8_000_000) as stream:
            pq.write_table(table, stream, compression='zstd')
    inventory_path = ctx.result_dir / 'verification/compact_content_manifest.json'
    inventory = {'schema': 'v16_3t_completed_compact_content.1', 'UTC': now(),
                 'wsi_id': ctx.wsi_id, 'metadata_sha256': digest(compact / 'metadata.json'),
                 'independent_verification_sha256': digest(path),
                 'files': {str(p.relative_to(compact)): {'sha256': digest(p), 'bytes': p.stat().st_size}
                           for p in sorted(compact.rglob('*')) if p.is_file() and not p.name.endswith('.tmp')}}
    json_artifact(ctx, inventory_path, inventory)
    value = {'status': 'complete', 'UTC': now(), 'wsi_id': ctx.wsi_id, 'patient_id': ctx.patient_id,
             'reused_BR': False, 'metadata_sha256': digest(compact / 'metadata.json'),
             'raw_count': meta['raw_count'], 'node_count': meta['node_count'], 'edge_count': meta['edge_count'],
             'instance_counts': meta['instance_counts'], 'graph_version': meta['graph_version'],
             'independent_verification_path': str(path), 'independent_verification_sha256': digest(path),
             'compact_content_manifest_path': str(inventory_path),
             'compact_content_manifest_sha256': digest(inventory_path),
             'Q_files': {stem: digest(compact / 'Q' / (stem + '.parquet')) for stem in ('state_Q', 'patch_Q')},
             'raw_token_retention': 'replay_source_digest_bounded_witnesses', 'O': None, 'F': None,
             'O_F_reason': 'cell_dictionary_not_frozen'}
    json_artifact(ctx, ctx.result_dir / 'complete.json', value)
    checkpoint(ctx, status='complete', detection='complete', dedup='complete', graph='complete',
               instances='complete', independent_verification='complete', formal_Q='measured',
               completion_receipt=str(ctx.result_dir / 'complete.json'))
    return value


def clean_verified_token_scratch(ctx):
    """Delete only individually registered new-T tokens, after bound validation.

    A pre-deletion receipt makes interruption idempotent. Missing unregistered
    files are failures. No directory recursion, glob deletion, or old paths.
    """
    compact = ctx.result_dir / 'compact'
    require_delivery(ctx)
    complete = json.loads((ctx.result_dir / 'complete.json').read_text())
    if complete.get('status') != 'complete' or complete.get('reused_BR'):
        raise ValueError('cleanup requires completed non-BR T WSI')
    verification = json.loads(Path(complete['independent_verification_path']).read_text())
    if not verification.get('passed') or digest(complete['independent_verification_path']) != complete['independent_verification_sha256']:
        raise ValueError('cleanup verification binding changed')
    gate = json.loads((ctx.result_dir / 'first_tile_replay.json').read_text())
    if not gate.get('passed'):
        raise ValueError('cleanup requires actual first tile replay')
    qualified = json.loads((compact / 'dedup/qualified_token_digests.json').read_text())
    if qualified.get('status') != 'complete':
        raise ValueError('qualified original digests not committed')
    subset_digests = {r['tile_id']: r['digest'] for r in qualified['tiles']}
    from .compact import CompactReader
    reader = CompactReader(compact)
    node_ids = set(reader.load_node_arrays()[0].tolist())
    plan_path = ctx.manifest_dir / 'token_cleanup_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan['complete_sha256'] != digest(ctx.result_dir / 'complete.json'):
            raise ValueError('cleanup plan completion changed')
    else:
        entries = []
        for tile in reader.tile_index:
            tid = tile['tile_id']
            receipt = reader.tile_receipt(tid)
            path = Path(receipt['scratch_tokens']['path'])
            if path.is_symlink() or not path.resolve().is_relative_to(ctx.scratch_dir.resolve() / 'raw_tokens'):
                raise ValueError('unsafe or unregistered cleanup path')
            if path.name != tid + '.npy' or not path.is_file():
                raise ValueError('missing original registered token before cleanup')
            if digest(path) != receipt['scratch_tokens']['file_sha256']:
                raise ValueError('raw token file changed')
            frame = pq.read_table(compact / 'raw' / (tid + '.parquet')).to_pandas()
            tokens = np.load(path, mmap_mode='r', allow_pickle=False)
            if canonical_token_digest(frame, tokens) != receipt['raw_token_digest']:
                raise ValueError('raw numeric digest mismatch before cleanup')
            expected_ids = [raw_id for raw_id in frame.raw_id if raw_id in node_ids]
            if canonical_token_digest(frame, tokens, expected_ids) != subset_digests[tid]:
                raise ValueError('qualified numeric digest mismatch before cleanup')
            del tokens
            stat = path.stat()
            entries.append({'path': str(path), 'bytes': stat.st_size, 'allocated_bytes': stat.st_blocks * 512,
                            'sha256': receipt['scratch_tokens']['file_sha256'],
                            'raw_digest': receipt['raw_token_digest']['sha256'], 'tile_id': tid,
                            'tile_receipt_sha256': digest(compact / 'raw' / (tid + '.complete.json'))})
        plan = {'schema': 'v16_3t_exact_token_cleanup.1', 'UTC': now(), 'status': 'verified_delete_plan',
                'complete_sha256': digest(ctx.result_dir / 'complete.json'),
                'qualified_digest_sha256': digest(compact / 'dedup/qualified_token_digests.json'),
                'first_tile_replay_sha256': digest(ctx.result_dir / 'first_tile_replay.json'), 'entries': entries,
                'scope': 'only exact new-T current-WSI registered raw token paths; no directory cleanup'}
        json_artifact(ctx, plan_path, plan)
    if plan['qualified_digest_sha256'] != digest(compact / 'dedup/qualified_token_digests.json'):
        raise ValueError('qualified digest changed after cleanup plan')
    if plan['first_tile_replay_sha256'] != digest(ctx.result_dir / 'first_tile_replay.json'):
        raise ValueError('first tile replay changed after cleanup plan')
    if complete['metadata_sha256'] != digest(compact / 'metadata.json'):
        raise ValueError('compact metadata changed before cleanup')
    for row in plan['entries']:
        if row['tile_receipt_sha256'] != digest(compact / 'raw' / (row['tile_id'] + '.complete.json')):
            raise ValueError('raw tile receipt changed after cleanup plan')
    freed = 0
    for row in plan['entries']:
        path = Path(row['path'])
        if path.is_symlink() or not path.resolve().is_relative_to(ctx.scratch_dir.resolve() / 'raw_tokens'):
            raise ValueError('cleanup destination changed')
        if path.exists():
            if digest(path) != row['sha256']:
                raise ValueError('token changed after cleanup plan')
            path.unlink()
        freed += row['bytes']
    receipt = {'status': 'complete', 'UTC': now(), 'files': len(plan['entries']), 'logical_bytes_released': freed,
               'plan_sha256': digest(plan_path), 'old_assets_deleted': False,
               'raw_token_retention': 'replay_source_digest_bounded_witnesses',
               'future_replay_must_match_original_digest': True}
    json_artifact(ctx, ctx.manifest_dir / 'token_cleanup_receipt.json', receipt)
    ctx.budget.snapshot()
    return receipt


def clean_verified_graph_scratch(ctx):
    require_delivery(ctx)
    complete = json.loads((ctx.result_dir / 'complete.json').read_text())
    if complete.get('status') != 'complete' or complete.get('reused_BR'):
        raise ValueError('graph cleanup requires completed new-T WSI')
    if complete['metadata_sha256'] != digest(ctx.result_dir / 'compact/metadata.json'):
        raise ValueError('completed metadata changed')
    if digest(complete['independent_verification_path']) != complete['independent_verification_sha256']:
        raise ValueError('independent verification changed')
    tri_path = ctx.result_dir / 'compact/graph/triangulation_complete.json'
    tri = json.loads(tri_path.read_text())
    path = Path(tri['candidate_path'])
    if path.is_symlink() or path.resolve() != (ctx.scratch_dir / 'graph/delaunay_candidates.npy').resolve():
        raise ValueError('unregistered graph cleanup destination')
    plan_path = ctx.manifest_dir / 'graph_cleanup_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan['triangulation_receipt_sha256'] != digest(tri_path) or plan['complete_sha256'] != digest(ctx.result_dir / 'complete.json'):
            raise ValueError('graph cleanup binding changed')
    else:
        if not path.is_file() or digest(path) != tri['candidate_sha256']:
            raise ValueError('candidate scratch missing or changed before cleanup plan')
        plan = {'UTC': now(), 'status': 'verified_delete_plan', 'path': str(path),
                'bytes': path.stat().st_size, 'sha256': tri['candidate_sha256'],
                'triangulation_receipt_sha256': digest(tri_path),
                'complete_sha256': digest(ctx.result_dir / 'complete.json')}
        json_artifact(ctx, plan_path, plan)
    if path.exists():
        if digest(path) != plan['sha256']:
            raise ValueError('candidate scratch changed after cleanup plan')
        path.unlink()
    json_artifact(ctx, ctx.manifest_dir / 'graph_cleanup_receipt.json',
                  {'UTC': now(), 'status': 'complete', 'logical_bytes_released': plan['bytes'],
                   'plan_sha256': digest(plan_path), 'old_assets_deleted': False})


def require_delivery(ctx):
    path = ctx.result_dir / 'verification/delivery_complete.json'
    value = json.loads(path.read_text())
    if not value.get('passed') or value.get('metadata_sha256') != digest(ctx.result_dir / 'compact/metadata.json'):
        raise ValueError('independent delivery verification missing or changed')
    if value.get('atlas_complete_sha256') != digest(ctx.result_dir / 'atlas/complete.json'):
        raise ValueError('atlas changed after independent delivery verification')
    atlas = json.loads((ctx.result_dir / 'atlas/complete.json').read_text())
    if atlas.get('status') != 'complete' or atlas.get('wsi_id') != ctx.wsi_id:
        raise ValueError('atlas completion does not identify this WSI')
    for name, expected in atlas['files'].items():
        if digest(ctx.result_dir / 'atlas' / name) != expected:
            raise ValueError('atlas artifact changed: ' + name)
    if value.get('atlas_selection_sha256') != digest(ctx.result_dir / 'atlas/selection.json'):
        raise ValueError('atlas selection changed after independent delivery verification')
    return value


def validate_completion(ctx, verify_fragments=False):
    """Bind publication to numerical evidence, optionally recheck every fragment.

    The full read is for resuming a completed WSI and its first closure. It is
    never used to rehash the protected historical P/S/G trees.
    """
    complete = json.loads((ctx.result_dir / 'complete.json').read_text())
    compact = ctx.result_dir / 'compact'
    if complete.get('status') != 'complete' or complete.get('wsi_id') != ctx.wsi_id:
        raise ValueError('invalid WSI completion receipt')
    if complete.get('patient_id') != ctx.patient_id or complete['metadata_sha256'] != digest(compact / 'metadata.json'):
        raise ValueError('completed WSI identity or metadata changed')
    if complete.get('reused_BR'):
        if complete.get('independent_verification') != require_br_gate(ctx):
            raise ValueError('BR independent gates changed')
        files = json.loads((compact / 'metadata.json').read_text())['files']
    else:
        path = Path(complete['independent_verification_path'])
        verified = json.loads(path.read_text())
        if digest(path) != complete['independent_verification_sha256'] or verified.get('passed') is not True:
            raise ValueError('completed independent verification changed')
        if verified.get('metadata_sha256') != complete['metadata_sha256']:
            raise ValueError('independent verification no longer binds completed metadata')
        for stem, expected in complete['Q_files'].items():
            if digest(compact / 'Q' / (stem + '.parquet')) != expected:
                raise ValueError('completed Q changed')
        inventory_path = Path(complete['compact_content_manifest_path'])
        if digest(inventory_path) != complete['compact_content_manifest_sha256']:
            raise ValueError('completed fragment manifest changed')
        inventory = json.loads(inventory_path.read_text())
        if inventory['metadata_sha256'] != complete['metadata_sha256'] or inventory['independent_verification_sha256'] != digest(path):
            raise ValueError('fragment manifest independent binding changed')
        files = inventory['files']
    if verify_fragments:
        for name, expected in files.items():
            path = compact / name
            if path.is_symlink() or not path.resolve().is_relative_to(compact.resolve()):
                raise ValueError('unsafe completed fragment path')
            if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
                raise ValueError('completed fragment changed: ' + name)
    return complete


def validate_cleanup(ctx):
    """Independent summary verifier's strict current closure, read-only."""
    from types import SimpleNamespace
    from .verify_summary import verify_completion_closure
    complete = validate_completion(ctx)
    require_delivery(ctx)
    observed = SimpleNamespace(atlas_complete=True, independent_delivery_complete=True,
                               registered_scratch_cleanup_complete=True)
    closure = verify_completion_closure(ctx, ctx.task, observed, True, complete)
    if not closure['fully_delivered']:
        raise ValueError('WSI publication has outstanding delivery or cleanup')
    return closure
