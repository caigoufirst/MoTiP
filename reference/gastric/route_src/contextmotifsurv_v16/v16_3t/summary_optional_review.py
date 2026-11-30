"""Fixed scientific summary; visual inspection is optional by user revision."""
from pathlib import Path
from collections import Counter
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .budget import NS, now
from .context import digest
from .storage_context import TaskContext
from .setup import json_artifact
from .visual_review import visual_review_status

BR = 'TCGA-BR-7703-01Z-00-DX1'
TOPOLOGIES = ('dyad', 'open_path', 'triangle')


def current_measurement_complete(completion, checkpoint):
    """Published counts are formal only while the current checkpoint allows them.

    Keep old completion/Q artifacts for recovery and provenance. A later failed,
    partial or running checkpoint suppresses their formal cohort contribution
    until successful recovery explicitly restores complete/measured.
    """
    return (isinstance(completion, dict) and completion.get('status') == 'complete'
            and checkpoint.get('status') == 'complete'
            and checkpoint.get('formal_Q') == 'measured')


def save_table(ctx, path, frame):
    table = pa.Table.from_pandas(frame, preserve_index=False)
    with ctx.budget.artifact(path, table.nbytes * 3 + 8_000_000) as stream:
        pq.write_table(table, stream, compression='zstd')


def summarize(ctx=None):
    ctx = ctx or TaskContext.from_wsi(BR)
    tasks = pd.read_csv(ctx.data_root / 'manifests' / NS / 'tasks_356.tsv', sep='\t', keep_default_na=False)
    rows, sources = [], []
    values = np.full((356, 20, 3), np.nan)
    for index, task in enumerate(tasks.to_dict('records')):
        wsi = task['wsi_id']
        task_context = TaskContext(task, ctx.data_root, ctx.source_root)
        result = task_context.result_dir
        checkpoint_path = task_context.manifest_dir / 'checkpoint.json'
        checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {'status': 'not_processed'}
        completion_path = result / 'complete.json'
        complete = json.loads(completion_path.read_text()) if completion_path.exists() else None
        measured = current_measurement_complete(complete, checkpoint)
        if measured and complete['metadata_sha256'] != digest(result / 'compact/metadata.json'):
            raise ValueError('completed WSI metadata changed during summary: ' + wsi)
        if measured and not complete.get('reused_BR'):
            if digest(complete['independent_verification_path']) != complete['independent_verification_sha256']:
                raise ValueError('completed independent verification changed: ' + wsi)
            if not json.loads(Path(complete['independent_verification_path']).read_text()).get('passed'):
                raise ValueError('completed independent verification not passed: ' + wsi)
            for stem, expected in complete['Q_files'].items():
                if digest(result / 'compact/Q' / (stem + '.parquet')) != expected:
                    raise ValueError('completed Q changed: ' + wsi)
        state_areas = pd.read_csv(Path(task['assignment_dir']) / 'state_areas.tsv', sep='\t').set_index('state_id')
        q_lookup = {}
        if measured:
            q_path = result / 'compact/Q/state_Q.parquet'
            q_frame = pd.read_parquet(q_path)
            if len(q_frame) != 60:
                raise ValueError('measured WSI lacks 60 state Q rows')
            for r in q_frame.itertuples(index=False):
                q_lookup[(int(r.raw_tissue_state), r.cell_topology)] = int(r.Q)
        source_status = 'complete' if measured else checkpoint.get('status', 'not_processed')
        for state in range(20):
            present = int(state_areas.loc[state, 'probe_patch_count']) > 0
            for topology_index, topology in enumerate(TOPOLOGIES):
                q = q_lookup.get((state, topology)) if measured else None
                if q is not None:
                    values[index, state, topology_index] = q
                q_status = 'not_measured' if q is None else (
                    'tissue_absent_measured_zero' if not present else
                    'tissue_present_no_topology_opportunity' if q == 0 else
                    'measured_positive_Q_lt_100' if q < 100 else 'measured_Q_ge_100')
                rows.append({'patient_id': task['patient_id'], 'wsi_id': wsi,
                    'development_order': task['development_order'], 'raw_tissue_state': state,
                    'display_state': 'S' + str(state + 1), 'cell_topology': topology,
                    'Q': q, 'O': None, 'F': None, 'Q_status': q_status,
                    'source_status': source_status, 'Q_measured': measured,
                    'tissue_presence_status': 'known_present' if present else 'known_absent',
                    'frozen_patch_count': int(state_areas.loc[state, 'probe_patch_count']),
                    'O_F_reason': 'cell_dictionary_not_frozen', 'fixed_patient_denominator': 356})
        atlas = result / 'atlas/complete.json'
        verification = result / 'verification/delivery_complete.json'
        atlas_complete = atlas.exists() and json.loads(atlas.read_text()).get('status') == 'complete'
        delivery_complete = False
        if verification.exists() and atlas_complete and measured:
            verified = json.loads(verification.read_text())
            delivery_complete = (verified.get('passed') is True
                                 and verified.get('metadata_sha256') == complete['metadata_sha256']
                                 and verified.get('atlas_complete_sha256') == digest(atlas))
        token_cleanup = task_context.manifest_dir / 'token_cleanup_receipt.json'
        graph_cleanup = task_context.manifest_dir / 'graph_cleanup_receipt.json'
        cleanup_complete = measured and (bool(complete.get('reused_BR')) or all(
            p.exists() and json.loads(p.read_text()).get('status') == 'complete' for p in (token_cleanup, graph_cleanup)))
        visual = visual_review_status(task_context)
        visual_complete = visual.get('passed') is True
        computation_complete = measured and atlas_complete and delivery_complete and cleanup_complete
        sources.append({'patient_id': task['patient_id'], 'wsi_id': wsi,
            'development_order': task['development_order'], 'cell_graph_status': source_status,
            'measured_complete': measured, 'atlas_complete': atlas_complete,
            'independent_delivery_complete': delivery_complete, 'registered_scratch_cleanup_complete': cleanup_complete,
            'computation_delivery_complete': computation_complete,
            'visual_review_complete': visual_complete, 'visual_review_status': visual['status'],
            'fully_delivered': computation_complete,
            'visual_review_required_for_completion': False,
            'result_directory': str(result), 'scratch_directory': str(task_context.scratch_dir),
            'tile_count': checkpoint.get('tile_count'), 'completion_receipt': str(completion_path) if measured else None,
            'Q': None, 'O': None, 'F': None, 'patient_all_WSIs_processed': False})
    frame = pd.DataFrame(rows)
    frame['Q'] = pd.array(frame.Q, dtype='Int64')
    if len(frame) != 21_360 or frame[['patient_id', 'raw_tissue_state', 'cell_topology']].duplicated().any():
        raise ValueError('fixed patient/state/topology scope violated')
    save_table(ctx, ctx.results_dir / 'patient_state_topology_Q.parquet', frame)
    save_table(ctx, ctx.results_dir / 'source_356_status.parquet', pd.DataFrame(sources))
    individual, pairs = [], []
    for topology_index, topology in enumerate(TOPOLOGIES):
        for state in range(20):
            q = values[:, state, topology_index]
            individual.append({'raw_tissue_state': state, 'display_state': 'S' + str(state + 1),
                'cell_topology': topology, 'Q_ge_100_patients': int(np.sum(q >= 100)),
                'known_measured_patients': int(np.isfinite(q).sum()),
                'unknown_patients': int(np.isnan(q).sum()), 'fixed_denominator': 356})
            for other in range(state + 1, 20):
                other_q = values[:, other, topology_index]
                pairs.append({'state_a': state, 'state_b': other, 'display_a': 'S' + str(state + 1),
                    'display_b': 'S' + str(other + 1), 'cell_topology': topology,
                    'joint_Q_ge_100_patients': int(np.sum((q >= 100) & (other_q >= 100))),
                    'unknown_patients': int(np.sum(np.isnan(q) | np.isnan(other_q))), 'fixed_denominator': 356})
    save_table(ctx, ctx.results_dir / 'state_Q_ge100_coverage.parquet', pd.DataFrame(individual))
    save_table(ctx, ctx.results_dir / 'state_pair_joint_Q_ge100_coverage.parquet', pd.DataFrame(pairs))
    progress = {'UTC': now(), 'namespace': NS, 'fixed_development_patients': 356,
        'measured_complete_WSIs': sum(r['measured_complete'] for r in sources),
        'atlas_complete_WSIs': sum(r['atlas_complete'] for r in sources),
        'independent_delivery_complete_WSIs': sum(r['independent_delivery_complete'] for r in sources),
        'computation_delivery_complete_WSIs': sum(r['computation_delivery_complete'] for r in sources),
        'visual_review_complete_WSIs': sum(r['visual_review_complete'] for r in sources),
        'fully_delivered_WSIs': sum(r['fully_delivered'] for r in sources),
        'source_status_counts': dict(Counter(r['cell_graph_status'] for r in sources)),
        'Q_rows': len(frame), 'known_Q_rows': int(frame.Q.notna().sum()),
        'formal_O': None, 'formal_F': None, 'raw_token_retention': 'replay_source_digest_bounded_witnesses',
        'raw_token_full_cohort_permanent': False, 'all_complete': all(r['fully_delivered'] for r in sources),
        'completion_policy': 'v16_3t_optional_technical_visual_review.1',
        'actual_image_review_required_for_final_completion': False,
        'formal_Q_requires_current_complete_measured_checkpoint': True,
        'pending_visual_review_does_not_block_continued_computation': True,
        'Q_is_independent_sample_size': False, 'coverage_percentages_do_not_filter_construction': True}
    json_artifact(ctx, ctx.results_dir / 'progress_summary.json', progress)
    return progress
