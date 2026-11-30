"""Explicit, evidence-bound WSI failures; never convert arbitrary errors to skips."""
from pathlib import Path
import json

from .context import digest


class WSIGraphValidationFailure(RuntimeError):
    def __init__(self, record):
        self.record = record
        super().__init__('independently diagnosed strict Delaunay failure: ' + record['wsi_id'])


def _bound(reference, root):
    path = Path(reference['path'])
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('failure evidence outside authorized task root')
    if digest(path) != reference['sha256']:
        raise ValueError('failure evidence changed: ' + str(path))
    return json.loads(path.read_text())


def validate_failure_isolation(ctx, path=None):
    """Return a diagnosed failure only if all evidence still binds this WSI.

    Absence means normal processing. Malformed evidence is an engineering
    failure, not permission to skip. The old raw/graph/partial data are retained.
    """
    path = Path(path or ctx.manifest_dir / 'failure_isolation.json')
    if not path.exists():
        return None
    if path.is_symlink() or not path.resolve().is_relative_to(ctx.manifest_dir.resolve()):
        raise ValueError('unexpected failure-isolation path')
    record = json.loads(path.read_text())
    if (record.get('schema') != 'v16_3t_wsi_failure_isolation.1'
            or record.get('classification') != 'wsi_graph_validation_failure'
            or record.get('wsi_id') != ctx.wsi_id or record.get('status') != 'graph_failed'
            or record.get('formal_Q', 'missing') is not None
            or record.get('continue_other_frozen_WSIs') is not True
            or record.get('scientific_rules_changed') is not False):
        raise ValueError('unsupported WSI failure-isolation policy')
    state = json.loads((ctx.manifest_dir / 'checkpoint.json').read_text())
    if (state.get('wsi_id') != ctx.wsi_id
            or state.get('status') not in ('engineering_failure', 'graph_failed')
            or state.get('formal_Q', 'missing') is not None):
        raise ValueError('failure isolation requires a current failed/null checkpoint')
    if state.get('failure', {}).get('status') in ('token_replay_mismatch', 'storage_budget_block',
                                               'RGB_replay_mismatch', 'input_integrity_failure'):
        raise ValueError('hard-stop failure cannot be isolated as a graph failure')
    for name in ('complete.json', 'compact/Q/state_Q.parquet', 'compact/Q/patch_Q.parquet'):
        if (ctx.result_dir / name).exists():
            raise ValueError('cannot isolate a published formal measurement: ' + name)
    verification = ctx.result_dir / 'verification/wsi_complete.json'
    if verification.exists() and json.loads(verification.read_text()).get('passed'):
        raise ValueError('cannot isolate a passed WSI verification')
    diagnostic = _bound(record['diagnosis'], ctx.provenance_dir)
    review = _bound(record['independent_review'], ctx.provenance_dir)
    supported = ('v16_3t_delaunay_failure_diagnostic.1',
                 'v16_3t_early_delaunay_failure_diagnostic.1')
    if (diagnostic.get('schema') not in supported
            or diagnostic.get('wsi_id') != ctx.wsi_id
            or diagnostic.get('passed_for_diagnosis') is not True
            or diagnostic.get('triangulation_passed') is not False
            or diagnostic.get('production_graph_changed') is not False
            or diagnostic.get('WSI_acceptance_changed') is not False
            or diagnostic.get('formal_Q', 'missing') is not None
            or diagnostic.get('scan', {}).get('strict_positive_count', 0) < 1):
        raise ValueError('no explicit exact strict-Delaunay failure evidence')
    if (review.get('passed') is not True or review.get('wsi_id') != ctx.wsi_id
            or review.get('diagnosis') != record['diagnosis']
            or review.get('strict_failure_independently_confirmed') is not True
            or review.get('continue_other_frozen_WSIs_per_work_order') is not True):
        raise ValueError('independent failure review missing or incompatible')
    if diagnostic['schema'] == 'v16_3t_early_delaunay_failure_diagnostic.1':
        from .early_failure_isolation import validate_early_isolation_evidence
        required_graph = {str(path) for path in validate_early_isolation_evidence(ctx, record, diagnostic, review)}
    else:
        if record.get('failure_stage') not in (None, 'completed_graph_strict_verification'):
            raise ValueError('legacy diagnosis cannot claim an early failure stage')
        required_graph = {str(ctx.result_dir / 'compact' / name) for name in (
            'graph/complete.json', 'graph/triangulation_complete.json', 'metadata.json',
            'graph/triangulation_simplices.npy', 'graph/triangulation_neighbors.npy',
            'dedup/node_raw_index.npy')}
    if not required_graph <= set(diagnostic.get('stored_graph_binding_sha256', {})):
        raise ValueError('diagnosed graph bindings incomplete')
    for group in ('source_binding_sha256', 'stored_graph_binding_sha256'):
        if not isinstance(diagnostic.get(group), dict) or not diagnostic[group]:
            raise ValueError('diagnostic inputs missing: ' + group)
        for name, expected in diagnostic[group].items():
            current = Path(name)
            if current.is_symlink() or digest(current) != expected:
                raise ValueError('diagnosed input changed: ' + name)
    first = json.loads((ctx.result_dir / 'first_tile_replay.json').read_text())
    cfg_path = ctx.manifest_dir / 'inference_config.json'
    cfg = json.loads(cfg_path.read_text())
    if (cfg.get('wsi_id') != ctx.wsi_id or first.get('passed') is not True
            or first.get('binding', {}).get('config_sha256') != digest(cfg_path)
            or any(first.get(k, {}).get('equal') is not True for k in ('RGB', 'tokens'))):
        raise ValueError('WSI feature replay failed; expansion prohibited')
    return record
