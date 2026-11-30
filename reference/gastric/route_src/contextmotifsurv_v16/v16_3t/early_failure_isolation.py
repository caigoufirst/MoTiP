"""Evidence admission for an independently reviewed pre-edge circle failure."""
from pathlib import Path
import json

from .context import digest
from .budget_inventory import require_no_symlink
from .storage_context import evidence_root

SCHEMA = 'v16_3t_early_delaunay_failure_diagnostic.1'
REVIEW_SCHEMA = 'v16_3t_early_delaunay_failure_independent_review.1'
STAGE = 'early_triangulation_before_edge_filter'


def validate_early_isolation_evidence(ctx, record, diagnostic, review):
    from .early_delaunay_diagnostic import require_early_absence, validate_gate_failure

    if (record.get('failure_stage') != STAGE or diagnostic.get('schema') != SCHEMA
            or diagnostic.get('stage') != STAGE or review.get('schema') != REVIEW_SCHEMA
            or review.get('stage') != STAGE or review.get('formal_Q', 'missing') is not None
            or review.get('global_raw_dedup_independent_verification') != 'not_run'):
        raise ValueError('early isolation requires its explicit stage and independent review')
    if any(diagnostic.get(k) != 'not_run' for k in
           ('graph_filtering', 'instances', 'partial_Q', 'global_raw_dedup_independent_verification')):
        raise ValueError('early failure cannot claim unexecuted downstream measurements')
    for key in ('production_candidates_changed', 'instances_or_Q_recomputed',
                'raw_token_cleanup_performed', 'automatic_WSI_skip_authorized'):
        if diagnostic.get(key) is not False:
            raise ValueError('early failure changed production state: ' + key)
    if (diagnostic.get('new_Delaunay_calls') != 0
            or diagnostic.get('counterfactual_filtered_graph_equal', 'missing') is not None
            or diagnostic.get('requires_separate_independent_review') is not True
            or diagnostic.get('raw_tile_independent_receipts_verified') is not True
            or diagnostic.get('raw_dedup_identity_verified') is not True
            or diagnostic.get('first_tile_replay_preserved') is not True):
        raise ValueError('early diagnostic evidence or unchanged scientific boundary missing')
    absent = require_early_absence(ctx)
    if diagnostic.get('downstream_absent_paths') != absent:
        raise ValueError('early downstream absence contract differs')
    stored = diagnostic.get('stored_graph_binding_sha256', {})
    if stored != diagnostic.get('stored_triangulation_binding_sha256'):
        raise ValueError('early diagnostic binding maps disagree')

    def read(path):
        path = require_no_symlink(path, evidence_root(ctx, path))
        if stored.get(str(path)) != digest(path):
            raise ValueError('required early failure evidence not bound: ' + str(path))
        return json.loads(path.read_text())

    graph = ctx.result_dir / 'compact/graph'
    gate_ref = diagnostic.get('gate_failure', {})
    gate_path = require_no_symlink(gate_ref.get('path', ''), evidence_root(ctx, gate_ref.get('path', '')))
    if (gate_path.parent != graph / 'strict_gate_failures'
            or gate_ref.get('sha256') != stored.get(str(gate_path))):
        raise ValueError('early gate failure must bind this WSI original receipt')
    binding = validate_gate_failure(read(gate_path), ctx.wsi_id)
    tri = read(graph / 'triangulation_complete.json')
    if (tri.get('status') != 'complete' or tri.get('construction') != 'single_whole_WSI_Delaunay'
            or tri.get('global_delaunay_calls') != 1
            or tri.get('binding') != binding.get('qhull_binding')
            or tri['binding'].get('qhull_options') != 'Qbb Qc Qz Q12'
            or diagnostic.get('qhull_binding') != tri['binding']
            or diagnostic.get('points_sha256') != tri['binding'].get('points_sha256')
            or diagnostic.get('node_count') != tri.get('node_count')
            or binding.get('points_sha256') != diagnostic.get('points_sha256')
            or binding.get('node_count') != diagnostic.get('node_count')
            or binding.get('simplices_sha256') != stored.get(str(graph / 'triangulation_simplices.npy'))
            or binding.get('neighbors_sha256') != stored.get(str(graph / 'triangulation_neighbors.npy'))):
        raise ValueError('early triangulation/input identity mismatch')
    cfg = read(ctx.manifest_dir / 'inference_config.json')
    if (cfg.get('wsi_id') != ctx.wsi_id
            or diagnostic.get('config_sha256') != stored.get(str(ctx.manifest_dir / 'inference_config.json'))
            or cfg.get('tiles_sha256') != stored.get(str(ctx.manifest_dir / 'tiles.parquet'))):
        raise ValueError('early raw inputs do not bind frozen WSI configuration')
    dedup = read(ctx.result_dir / 'compact/dedup/complete.json')
    required = {ctx.result_dir / 'compact' / name for name in (
        'raw/tile_index.parquet', 'dedup/complete.json', 'dedup/node_raw_index.npy',
        'dedup/raw_to_representative.npy', 'dedup/candidate_edges.parquet', 'dedup/components.parquet',
        'dedup/qualified_token_digests.json', 'graph/triangulation_complete.json',
        'graph/triangulation_simplices.npy', 'graph/triangulation_neighbors.npy',
        'graph/triangulation_coplanar.npy', 'graph/triangulation_omitted.npy')}
    required.update((ctx.manifest_dir / 'inference_config.json', ctx.manifest_dir / 'tiles.parquet',
                     ctx.result_dir / 'first_tile_replay.json', gate_path))
    candidate = ctx.scratch_dir / 'graph/delaunay_candidates.npy'
    required.add(candidate)
    if (tri.get('candidate_path') != str(candidate) or diagnostic.get('candidate_path') != str(candidate)
            or tri.get('candidate_sha256') != stored.get(str(candidate))
            or diagnostic.get('candidate_sha256') != stored.get(str(candidate))):
        raise ValueError('early candidate scratch identity mismatch')
    if (dedup.get('status') != 'complete'
            or dedup.get('binding', {}).get('scientific_rule') != 'original_P_global_dedup_v1'):
        raise ValueError('early deduplication evidence missing')
    for directory, receipt in ((graph, tri), (ctx.result_dir / 'compact/dedup', dedup)):
        for name, expected in receipt.get('files', {}).items():
            path = require_no_symlink(directory / name, evidence_root(ctx, directory / name))
            if path.parent != directory or stored.get(str(path)) != expected:
                raise ValueError('early array receipt/binding mismatch')
            required.add(path)
    tile_bindings = diagnostic.get('raw_tile_bindings')
    if not isinstance(tile_bindings, list) or not tile_bindings or len(tile_bindings) != cfg.get('tile_count'):
        raise ValueError('early diagnosis must bind every frozen raw tile')
    import pyarrow.parquet as pq
    frozen_ids = pq.read_table(ctx.manifest_dir / 'tiles.parquet', columns=['tile_id'])['tile_id'].to_pylist()
    indexed_ids = pq.read_table(ctx.result_dir / 'compact/raw/tile_index.parquet', columns=['tile_id'])['tile_id'].to_pylist()
    if [item.get('tile_id') for item in tile_bindings] != frozen_ids or indexed_ids != frozen_ids:
        raise ValueError('early raw tile identity/order differs from frozen tile coverage')
    seen = set()
    for item in tile_bindings:
        tid = item['tile_id']
        if Path(tid).name != tid or tid in seen:
            raise ValueError('early raw tile identity duplicated or malformed')
        seen.add(tid)
        expected = {'raw_table': ctx.result_dir / 'compact/raw' / (tid + '.parquet'),
                    'raw_receipt': ctx.result_dir / 'compact/raw' / (tid + '.complete.json'),
                    'mask': ctx.result_dir / 'compact/raw' / (tid + '.masks.npy'),
                    'token': ctx.scratch_dir / 'raw_tokens' / (tid + '.npy')}
        for key, path in expected.items():
            if item.get(key) != {'path': str(path), 'sha256': stored.get(str(path))}:
                raise ValueError('early raw/mask/token binding incomplete or outside WSI')
            required.add(path)
    if not {str(path) for path in required} <= set(stored):
        raise ValueError('early diagnosed input bindings incomplete')
    if diagnostic.get('first_tile_replay_sha256') != stored.get(str(ctx.result_dir / 'first_tile_replay.json')):
        raise ValueError('early replay receipt binding missing')
    verifier = ctx.source_root / 'src/contextmotifsurv_v16/v16_3p/verification.py'
    gate_source = ctx.source_root / 'src/contextmotifsurv_v16/v16_3t/triangulation_gate.py'
    if (binding.get('original_verifier_path') != str(verifier)
            or binding.get('original_verifier_sha256') != digest(verifier)
            or binding.get('T_gate_sha256') != digest(gate_source)):
        raise ValueError('original strict verifier or early gate changed')
    return required
