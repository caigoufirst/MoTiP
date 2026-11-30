"""Full original 0.5 um anchors for the three fixed developer sentinels.

State/token equalities across old and probe are only frozen-prototype index
correspondences. Region instance numbers are never compared across acquisitions.
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import common as c
from .inputs import resolve_path
from ..v16_3 import spatial as s

PANEL = ('TCGA-3M-AB47', 'TCGA-BR-7703', 'TCGA-CD-8524')
VARIANTS = ('original', 'dx000_dy056', 'dx056_dy000', 'dx056_dy056')
SETS = ('old_baseline_core_to_old', 'old_baseline_core_to_probe',
        'probe_baseline_core_to_probe')
CHANNELS = ('old', 'probe', 'old_to_probe')
COUNTS = ('baseline_pixels', 'supported_pixels', 'retained_core_pixels',
          'same_role_pixels', 'same_semantic_pixels')
FATES = ('lost_support_pixels', 'excluded_with_support_pixels',
         'core_role_changed_pixels', 'same_role_semantic_changed_pixels',
         'same_semantic_pixels')
RETENTIONS = ('support_retention', 'core_retention', 'same_role_retention',
              'same_semantic_retention')
CATALOG = ([{'semantic_token': 10 + a, 'semantic_role': 'interior',
             'state_a': a, 'state_b': None} for a in range(20)] +
           [{'semantic_token': 100 + 20*a + b, 'semantic_role': 'interface',
             'state_a': a, 'state_b': b}
            for a in range(20) for b in range(a+1, 20)])
TOKEN_INDEX = np.full(500, -1, dtype=np.int16)
for _index, _entry in enumerate(CATALOG):
    TOKEN_INDEX[_entry['semantic_token']] = _index
LEGAL = np.zeros(500, dtype=bool)
LEGAL[[0, 1, 2]] = True
LEGAL[TOKEN_INDEX >= 0] = True


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def accumulate(first, second, selection):
    """210 x 5 exact nested counts on one immutable baseline selection."""
    first = np.asarray(first)[selection]
    second = np.asarray(second)[selection]
    result = np.zeros((210, 5), dtype=np.int64)
    if not len(first):
        return result
    if (np.any(first < 0) or np.any(first >= 500)
            or np.any(second < 0) or np.any(second >= 500)):
        raise ValueError('token outside the fixed catalog')
    indices = TOKEN_INDEX[first]
    if np.any(indices < 0) or not np.all(LEGAL[second]):
        raise ValueError('baseline must be Core and destination must be a legal token')
    result[:, 0] = np.bincount(indices, minlength=210)
    masks = (second > 0, second >= 10,
             (second >= 10) & ((first >= 100) == (second >= 100)), first == second)
    for column, selected in enumerate(masks, 1):
        result[:, column] = np.bincount(indices[selected], minlength=210)
    return result


class ChunkTokenStore:
    """Explicit new-cache reader: bounded four-block LRU, half-open rectangles.

    Only tokens are loaded from the registered 64-patch npz blocks; owner arrays
    remain available for instance queries but are not cross-shift identities.
    """
    def __init__(self, directory, prepared, max_blocks=4):
        self.directory = Path(directory)
        self.prepared = prepared
        self.summary = json.loads((self.directory / 'geometry_summary.json').read_text())
        self.chunks = self.summary['chunks']
        self.ends = np.asarray([int(item['end']) for item in self.chunks])
        self.cache = OrderedDict()
        self.max_blocks = int(max_blocks)
        begin = 0
        if self.max_blocks != 4:
            raise ValueError('registered cache size is four blocks per store')
        for item in self.chunks:
            end = int(item['end'])
            if int(item['begin']) != begin or not begin < end <= begin+64:
                raise ValueError('token chunks must cover consecutive blocks of at most 64 patches')
            begin = end
        if begin != len(prepared.frame):
            raise ValueError('complete token cache is required for the 12 panel configurations')

    def patch(self, index):
        index = int(index)
        if not 0 <= index < len(self.prepared.frame):
            raise IndexError(index)
        number = int(np.searchsorted(self.ends, index, side='right'))
        item = self.chunks[number]
        if number not in self.cache:
            with np.load(self.directory / item['filename'], allow_pickle=False) as source:
                value = source['tokens']
            expected = (int(item['end']) - int(item['begin']), s.PX, s.PX)
            if value.shape != expected or value.dtype != np.dtype('uint16'):
                raise ValueError('new token cache shape/dtype mismatch')
            if np.any(value >= len(LEGAL)) or not np.all(LEGAL[value]):
                raise ValueError('new cache contains tokens outside the fixed catalog')
            self.cache[number] = value
            while len(self.cache) > self.max_blocks:
                self.cache.popitem(last=False)
        self.cache.move_to_end(number)
        return self.cache[number][index - int(item['begin'])]

    def read(self, y0, y1, x0, x1):
        if y1 < y0 or x1 < x0:
            raise ValueError('negative rectangle')
        result = np.zeros((y1-y0, x1-x0), dtype=np.uint16)
        height, width = self.prepared.support.shape
        ya, yb = max(0, y0), min(height, y1)
        xa, xb = max(0, x0), min(width, x1)
        if ya >= yb or xa >= xb:
            return result
        for rr in range(ya // s.PX, (yb-1) // s.PX+1):
            for cc in range(xa // s.PX, (xb-1) // s.PX+1):
                index = int(self.prepared.lookup[rr, cc])
                if index < 0:
                    continue
                top, bottom = max(ya, rr*s.PX), min(yb, (rr+1)*s.PX)
                left, right = max(xa, cc*s.PX), min(xb, (cc+1)*s.PX)
                result[top-y0:bottom-y0, left-x0:right-x0] = self.patch(index)[
                    top-rr*s.PX:bottom-rr*s.PX, left-cc*s.PX:right-cc*s.PX]
        return result


def load_anchor_support(directory):
    """Read existing D and patch order; no new region/support construction."""
    directory = resolve_path(directory)
    metadata = json.loads((directory / 'support_preparation.json').read_text())
    support = s.PackedSupport.open(resolve_path(metadata['acquisition_dir']))
    frame = pd.read_parquet(directory / 'valid_patch_support.parquet')
    if frame.patch_id.duplicated().any():
        raise ValueError('duplicate prepared patch id')
    lookup = np.full(tuple(value // s.PX for value in support.shape), -1, dtype=np.int32)
    rr = frame.global_grid_row.to_numpy(int)
    cc = frame.global_grid_column.to_numpy(int)
    if (len(set(zip(rr, cc))) != len(frame) or np.any(rr < 0) or np.any(cc < 0)
            or np.any(rr >= lookup.shape[0]) or np.any(cc >= lookup.shape[1])):
        raise ValueError('invalid prepared patch coordinates')
    lookup[rr, cc] = np.arange(len(frame))
    return SimpleNamespace(directory=directory, support=support, frame=frame, lookup=lookup)


def aligned_labels(task, prepared):
    path = task.get('assignment_path')
    if not path:
        path = Path(task['assignment_dir']) / 'patch_assignments.parquet'
    frame = pd.read_parquet(path, columns=['patch_id', 'old_state', 'probe_state'])
    if (frame.patch_id.duplicated().any() or len(frame) != len(prepared.frame)
            or set(frame.patch_id) != set(prepared.frame.patch_id)):
        raise ValueError('assignment/prepared patch ids differ')
    frame = frame.set_index('patch_id').loc[prepared.frame.patch_id]
    return tuple(frame[column].to_numpy(np.int32) for column in ('old_state', 'probe_state'))


def _state_grid(prepared, labels):
    result = np.full(prepared.lookup.shape, 20, dtype=np.int16)
    selected = prepared.lookup >= 0
    result[selected] = labels[prepared.lookup[selected]]
    return result


def _state_rectangle(grid, y0, x0):
    ys = np.arange(y0, y0+s.PX) // s.PX
    xs = np.arange(x0, x0+s.PX) // s.PX
    in_y, in_x = (ys >= 0) & (ys < grid.shape[0]), (xs >= 0) & (xs < grid.shape[1])
    result = np.full((s.PX, s.PX), 20, dtype=np.int16)
    result[np.ix_(in_y, in_x)] = grid[np.ix_(ys[in_y], xs[in_x])]
    return result


def _set_summary(values):
    n, supported, core, role, semantic = map(int, values)
    if not n >= supported >= core >= role >= semantic >= 0:
        raise AssertionError('nested semantic counts violated')
    result = dict(zip(COUNTS, (n, supported, core, role, semantic)))
    result.update(dict(zip(FATES, (n-supported, supported-core, core-role, role-semantic, semantic))))
    result.update(dict(zip(RETENTIONS, (ratio(value, n) for value in (supported, core, role, semantic)))))
    result.update(baseline_area_mm2=n/4e6, zero_denominator=n == 0,
                  common_core_conditional_semantic_agreement=ratio(semantic, core))
    return result


def compare_full_anchors(base, other, old_base_labels, old_other_labels,
                         probe_base_labels, probe_other_labels,
                         old_base_store, old_other_store, probe_base_store,
                         probe_other_store, progress=None):
    """Enumerate every baseline D center with exact .25 um2 area weight."""
    labels = [np.asarray(value) for value in
              (old_base_labels, old_other_labels, probe_base_labels, probe_other_labels)]
    for value, prepared in zip(labels, (base, other, base, other)):
        if (value.shape != (len(prepared.frame),) or not np.issubdtype(value.dtype, np.integer)
                or np.any(value < 0) or np.any(value >= 20)):
            raise ValueError('one fixed G20 state per prepared patch required')
    old_base_labels, old_other_labels, probe_base_labels, probe_other_labels = labels
    delta = (np.asarray(base.support.origin) - np.asarray(other.support.origin)) / s.UM
    if not np.isfinite(delta).all() or not np.equal(delta, delta.astype(np.int64)).all():
        raise ValueError('original anchors must align exactly to the .5 um lattice')
    dx, dy = map(int, delta)
    grids = [_state_grid(other, value) for value in (old_other_labels, probe_other_labels)]
    counts = {name: np.zeros((210, 5), dtype=np.int64) for name in SETS}
    role_confusions = {name: np.zeros((5, 5), dtype=np.int64) for name in CHANNELS}
    state_confusions = {name: np.zeros((20, 21), dtype=np.int64) for name in CHANNELS}
    role_equal = dict.fromkeys(CHANNELS, 0)
    token_equal = dict.fromkeys(CHANNELS, 0)
    state_equal = dict.fromkeys(CHANNELS, 0)
    total = common = 0
    # Small independent scalar probes are taken from the same streamed blocks;
    # their limited scope is explicit and does not replace full-anchor counts.
    from .comparison_verify import scalar_accumulate
    bounded_checks = []
    check_indices = {0, len(base.frame)//2, len(base.frame)-1}
    for index, row in enumerate(base.frame.itertuples(index=False)):
        rr, cc = int(row.global_grid_row), int(row.global_grid_column)
        mask = base.support.patch(rr, cc)
        y0, x0 = rr*s.PX+dy, cc*s.PX+dx
        support_b = other.support.read(y0, y0+s.PX, x0, x0+s.PX)
        valid = mask & support_b
        old_a, probe_a = old_base_store.patch(index), probe_base_store.patch(index)
        old_b = old_other_store.read(y0, y0+s.PX, x0, x0+s.PX)
        probe_b = probe_other_store.read(y0, y0+s.PX, x0, x0+s.PX)
        if (not np.array_equal(old_a > 0, mask) or not np.array_equal(probe_a > 0, mask)
                or not np.array_equal(old_b > 0, support_b)
                or not np.array_equal(probe_b > 0, support_b)):
            raise AssertionError('same prepared D: old/probe coverage differs at physical centers')
        old_states = _state_rectangle(grids[0], y0, x0)
        probe_states = _state_rectangle(grids[1], y0, x0)
        if np.any(valid & ((old_states == 20) | (probe_states == 20))):
            raise AssertionError('supported destination has no patch state')
        n, m = int(mask.sum()), int(valid.sum())
        if hasattr(row, 'effective_support_pixels') and n != int(row.effective_support_pixels):
            raise AssertionError('cached prepared support area mismatch')
        total += n
        common += m
        sets = ((SETS[0], old_a, old_b, mask & (old_a >= 10)),
                (SETS[1], old_a, probe_b, mask & (old_a >= 10)),
                (SETS[2], probe_a, probe_b, mask & (probe_a >= 10)))
        for name, first, second, selected in sets:
            counts[name] += accumulate(first, second, selected)
        channels = (('old', old_a, old_b, int(old_base_labels[index]), old_states),
                    ('probe', probe_a, probe_b, int(probe_base_labels[index]), probe_states),
                    ('old_to_probe', old_a, probe_b, int(old_base_labels[index]), probe_states))
        for name, first, second, label, target_states in channels:
            first_role, second_role = s._roles(first), s._roles(second)
            role_confusions[name] += np.bincount(
                (first_role[mask]*5+second_role[mask]).astype(int), minlength=25).reshape(5, 5)
            role_equal[name] += int(np.count_nonzero(valid & (first_role == second_role)))
            token_equal[name] += int(np.count_nonzero(valid & (first == second)))
            state_equal[name] += int(np.count_nonzero(valid & (target_states == label)))
            destination = target_states[mask].copy()
            destination[~valid[mask]] = 20
            state_confusions[name][label] += np.bincount(destination, minlength=21)
        if index in check_indices:
            # First/middle/last observed centers, supplemented by fixed lattice
            # points, ensure zeros and supported points both reach the oracle.
            selected_positions = set(np.linspace(0, s.PX*s.PX-1, 41, dtype=int).tolist())
            observed = np.flatnonzero(mask)
            if len(observed):
                selected_positions.update(observed[[0, len(observed)//2, -1]].tolist())
            positions = np.asarray(sorted(selected_positions))
            for name, first, second, selection in sets:
                aa, bb, ss = [value.ravel()[positions] for value in (first, second, selection)]
                expected = scalar_accumulate(aa, bb, ss)
                passed = np.array_equal(accumulate(aa, bb, ss), np.asarray(expected))
                bounded_checks.append({'patch_index': index, 'set_name': name,
                                       'centers': len(positions), 'passed': bool(passed)})
                if not passed:
                    raise AssertionError('independent scalar anchor reduction differs')
        if progress is not None and (index % 256 == 0 or index+1 == len(base.frame)):
            progress({'patches_complete': index+1, 'patches_total': len(base.frame),
                      'original_anchor_pixels': total, 'common_anchor_pixels': common})
    if not total or not common:
        raise ValueError('empty baseline/common observed support: comparison is not evaluable')
    sets = {name: _set_summary(value.sum(axis=0)) for name, value in counts.items()}
    if not np.array_equal(counts[SETS[0]][:, 0], counts[SETS[1]][:, 0]):
        raise AssertionError('old baseline Core denominator changed between methods')
    result = {
        'schema_version': 'contextmotifsurv.v16.v16_3g.anchor_comparison.1',
        'original_anchor_pixels': total, 'original_anchor_area_mm2': total/4e6,
        'common_anchor_pixels': common, 'common_anchor_area_mm2': common/4e6,
        'lost_support_pixels': total-common, 'coverage': ratio(common, total),
        'lost_support_rate': ratio(total-common, total),
        'old_common_anchor_pixels': common, 'probe_common_anchor_pixels': common,
        'same_D_coverage_equal': True, 'offset_x_um': -dx*s.UM, 'offset_y_um': -dy*s.UM,
        'anchor_subsampling': False, 'state_rematching': False, 'pixel_area_um2': s.AREA,
        'sets': sets, 'semantic_counts': {name: value.tolist() for name, value in counts.items()},
        'role_confusion_counts_including_invalid': {name: value.tolist() for name, value in role_confusions.items()},
        'state_confusion_counts_including_invalid_column20': {name: value.tolist() for name, value in state_confusions.items()},
        'bounded_independent_scalar_checks': bounded_checks,
        'fixed_baseline_denominators': True,
        'cross_assignment_equality': 'prototype index correspondence only; patch semantic calibration not established',
        'instance_identity_compared_across_shifts': False,
        'query_scope': 'original 0.5um physical centers only; no arbitrary cell centroid query',
    }
    for name in CHANNELS:
        if int(role_confusions[name].sum()) != total or int(state_confusions[name].sum()) != total:
            raise AssertionError('full D confusion does not conserve area')
        result[name] = {'same_state_anchor_pixels': state_equal[name],
                        'agreement': ratio(state_equal[name], common),
                        'same_role_pixels': role_equal[name],
                        'same_token_pixels': token_equal[name],
                        'role_agreement': ratio(role_equal[name], common),
                        'token_agreement': ratio(token_equal[name], common),
                        'coverage': ratio(common, total)}
    return result


def rows_for(result, task):
    rows = []
    for name in SETS:
        for semantic, values in zip(CATALOG, result['semantic_counts'][name]):
            row = {key: task[key] for key in ('task_id', 'kind', 'variant', 'patient_id', 'wsi_id')}
            row.update(set_name=name, assignment_contract_id=c.ASSIGNMENT_ID,
                       baseline_assignment='probe' if name == SETS[2] else 'old',
                       destination_assignment='old' if name == SETS[0] else 'probe',
                       semantic_identity_kind='frozen_prototype_index_correspondence', **semantic,
                       **_set_summary(values))
            rows.append(row)
    return pd.DataFrame(rows)


def _old_replay(result, task):
    if task['kind'] == 'baseline':
        return {'passed': True, 'scope': 'baseline identity', 'integer_checks': []}
    parent = c.ROOT / 'results/v16_3c_tissue_role_v3_v1/stability' / task['task_id']
    paths = [path for path in sorted(parent.glob('attempt*/attempt.json'))
             if c.load_json(path).get('status') == 'complete']
    if not paths:
        raise FileNotFoundError('missing original full-anchor v3 comparison: '+str(parent))
    source = paths[-1].parent / 'anchor_comparison.json'
    old = c.load_json(source)
    pairs = [(key, result[key], old[key]) for key in ('original_anchor_pixels', 'common_anchor_pixels')]
    pairs.append(('old_state', result['old']['same_state_anchor_pixels'], old['same_state_anchor_pixels']))
    pairs.extend((key, result['old'][new_key], old['v3'][key]) for key, new_key in
                 (('same_role_pixels', 'same_role_pixels'), ('same_semantic_host_pixels', 'same_token_pixels')))
    pairs.extend((key, result['sets'][SETS[0]][key], old['sets']['v3_core'][key]) for key in COUNTS)
    checks = [{'name': key, 'observed': int(a), 'expected': int(b), 'passed': int(a) == int(b)} for key, a, b in pairs]
    confusion = result['role_confusion_counts_including_invalid']['old'] == old['role_confusion_counts_including_invalid']['v3']
    return {'passed': all(item['passed'] for item in checks) and confusion,
            'source_receipt': str(source), 'integer_checks': checks,
            'exact_old_v3_confusion_equal': confusion,
            'scope': 'all original anchors: cached old v3 roles, states, Core and observed D'}


def run_comparison(base_task, shift_task, base_geometry_dir, shift_geometry_dir, output_dir, progress=None):
    """Run one of 3 x (baseline + three shifts), with caller-owned attempt."""
    c.assert_authorized()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (base_task['patient_id'] not in PANEL or shift_task['patient_id'] != base_task['patient_id']
            or shift_task['wsi_id'] != base_task['wsi_id'] or base_task['kind'] != 'baseline'
            or shift_task['variant'] not in VARIANTS):
        raise ValueError('comparison outside the fixed developer panel')
    base = load_anchor_support(base_task['prepared_dir'])
    is_baseline = shift_task['task_id'] == base_task['task_id']
    other = base if is_baseline else load_anchor_support(shift_task['prepared_dir'])
    for task, prepared in ((base_task, base), (shift_task, other)):
        if not prepared.frame.patient_id.eq(task['patient_id']).all() or not prepared.frame.wsi_id.eq(task['wsi_id']).all():
            raise ValueError('prepared role/identity mismatch')
    old_a, probe_a = aligned_labels(base_task, base)
    old_b, probe_b = (old_a, probe_a) if is_baseline else aligned_labels(shift_task, other)
    old_base = s.GeometryStore(base_task['old_v3_geometry'], base)
    old_other = old_base if is_baseline else s.GeometryStore(shift_task['old_v3_geometry'], other)
    probe_base = ChunkTokenStore(base_geometry_dir, base)
    probe_other = probe_base if is_baseline else ChunkTokenStore(shift_geometry_dir, other)
    result = compare_full_anchors(base, other, old_a, old_b, probe_a, probe_b,
                                  old_base, old_other, probe_base, probe_other, progress)
    result.update(task={key: shift_task[key] for key in ('task_id', 'kind', 'variant', 'patient_id', 'wsi_id')},
                  baseline_task_id=base_task['task_id'], completed_UTC=c.now())
    replay = _old_replay(result, shift_task)
    c.write_json(output_dir / 'old_v3_anchor_replay.json', replay)
    if not replay['passed']:
        raise AssertionError('original v3 integer full-anchor replay differs')
    result['old_v3_anchor_replay_passed'] = True
    c.write_json(output_dir / 'inputs.json', {'baseline_task': base_task, 'task': shift_task,
                 'probe_baseline_geometry': str(base_geometry_dir), 'probe_destination_geometry': str(shift_geometry_dir)})
    c.write_json(output_dir / 'anchor_comparison.json', result)
    c.write_tsv(output_dir / 'semantic_counts.tsv', rows_for(result, shift_task))
    return result


def summarize_panel(results, output_dir=None):
    """Each variant has three distinct, equally weighted patients; no pooling."""
    results = list(results)
    observed = [(item['task']['patient_id'], item['task']['variant']) for item in results]
    expected = {(patient, variant) for patient in PANEL for variant in VARIANTS}
    if len(observed) != 12 or set(observed) != expected:
        raise ValueError('exact 3-patient x 4-configuration panel required')
    patient_rows, semantic_tables, core_rows = [], [], []
    for result in results:
        task = result['task']
        for channel in CHANNELS:
            patient_rows.append({**task, 'channel': channel,
                                 **{key: result[key] for key in ('original_anchor_pixels', 'common_anchor_pixels', 'lost_support_pixels', 'coverage', 'lost_support_rate')},
                                 **result[channel]})
        for name in SETS:
            core_rows.append({**task, 'set_name': name, **result['sets'][name]})
        semantic_tables.append(rows_for(result, task))
    patients = pd.DataFrame(patient_rows)
    semantics = pd.concat(semantic_tables, ignore_index=True)
    metrics = ('agreement', 'coverage', 'lost_support_rate', 'role_agreement', 'token_agreement')
    variants = []
    for (variant, channel), group in patients.groupby(['variant', 'channel'], sort=False):
        if len(group) != 3 or set(group.patient_id) != set(PANEL):
            raise AssertionError('one equally weighted value per fixed patient')
        row = {'variant': variant, 'channel': channel, 'patients': 3}
        for metric in metrics:
            values = group[metric].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError('all three patient ratios must be evaluable for stopping rules')
            row.update({metric+'_patient_mean': float(values.mean()),
                        metric+'_patient_min': float(values.min()), metric+'_patient_max': float(values.max())})
        variants.append(row)
    variant_table = pd.DataFrame(variants)
    core_table = pd.DataFrame(core_rows)
    core_summary = []
    for (variant, name), group in core_table.groupby(['variant', 'set_name'], sort=False):
        if len(group) != 3 or set(group.patient_id) != set(PANEL):
            raise AssertionError('Core summary must use the three distinct panel patients')
        row = {'variant': variant, 'set_name': name, 'patients': 3,
               'evaluable_patients': int(group.baseline_pixels.gt(0).sum()),
               'zero_denominator_patients': int(group.baseline_pixels.eq(0).sum())}
        for metric in (*RETENTIONS, 'common_core_conditional_semantic_agreement'):
            values = group[metric].dropna().to_numpy(float)
            row[metric+'_patient_mean'] = float(values.mean()) if len(values) else None
            row[metric+'_evaluable_patients'] = len(values)
        for key in dict.fromkeys((*COUNTS, *FATES)):
            row['pooled_'+key] = int(group[key].sum())
        core_summary.append(row)
    semantic_rows = []
    for (variant, name, token), group in semantics.groupby(['variant', 'set_name', 'semantic_token'], sort=False):
        if len(group) != 3 or set(group.patient_id) != set(PANEL):
            raise AssertionError('complete 210-type patient panel required')
        first = group.iloc[0]
        row = {'variant': variant, 'set_name': name, 'patients': 3,
               **{key: first[key] for key in ('semantic_token', 'semantic_role', 'state_a', 'state_b')},
               'evaluable_patients': int(group.baseline_pixels.gt(0).sum()),
               'zero_denominator_patients': int(group.baseline_pixels.eq(0).sum())}
        for metric in (*RETENTIONS, 'common_core_conditional_semantic_agreement'):
            values = group[metric].dropna().to_numpy(float)
            row[metric+'_patient_mean'] = float(values.mean()) if len(values) else None
            row[metric+'_evaluable_patients'] = len(values)
        # Pooled areas are descriptive counts only, never the patient-equal rate.
        for key in dict.fromkeys((*COUNTS, *FATES)):
            row['pooled_'+key] = int(group[key].sum())
        semantic_rows.append(row)
    gates = []
    for variant in VARIANTS[1:]:
        row = variant_table.loc[variant_table.variant.eq(variant) & variant_table.channel.eq('probe')].iloc[0]
        gates.append({'variant': variant, 'patients': 3,
                      'agreement_patient_mean': float(row.agreement_patient_mean),
                      'coverage_patient_mean': float(row.coverage_patient_mean),
                      'agreement_ge_0p80': bool(row.agreement_patient_mean >= .80),
                      'coverage_ge_0p90': bool(row.coverage_patient_mean >= .90)})
    result = {'schema_version': 'contextmotifsurv.v16.v16_3g.panel_comparison_summary.1',
              'patients': list(PANEL), 'configurations': 12, 'shifts': gates,
              'state_and_coverage_stoplines_passed': all(row['agreement_ge_0p80'] and row['coverage_ge_0p90'] for row in gates),
              'all_same_D_coverage_equal': all(item['same_D_coverage_equal'] for item in results),
              'weighting': 'actual area within each patient; three patients equally weighted within each variant',
              'semantic_empty_baselines': 'NA, retained in catalog; evaluable patient counts reported',
              'instance_identity_compared_across_shifts': False,
              'different_baseline_core_rates_claim_net_improvement': False}
    if output_dir is not None:
        output_dir = Path(output_dir)
        c.write_tsv(output_dir / 'patient_anchor_comparison.tsv', patients)
        c.write_tsv(output_dir / 'variant_patient_equal_comparison.tsv', variant_table)
        c.write_tsv(output_dir / 'patient_core_set_comparison.tsv', core_table)
        c.write_tsv(output_dir / 'variant_patient_equal_core_sets.tsv', pd.DataFrame(core_summary))
        c.write_tsv(output_dir / 'patient_semantic_counts.tsv', semantics)
        c.write_tsv(output_dir / 'variant_patient_equal_semantic.tsv', pd.DataFrame(semantic_rows))
        c.write_json(output_dir / 'panel_comparison_summary.json', result)
    return result
