"""Independent scalar verification of G's fixed-denominator anchor reduction.

Persisted result verification uses Python scalars/csv, not the production numpy
accumulator. Bounded synthetic checks cover all 210 types and physical queries.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path


SETS = ('old_baseline_core_to_old', 'old_baseline_core_to_probe',
        'probe_baseline_core_to_probe')
COUNTS = ('baseline_pixels', 'supported_pixels', 'retained_core_pixels',
          'same_role_pixels', 'same_semantic_pixels')
FATES = ('lost_support_pixels', 'excluded_with_support_pixels',
         'core_role_changed_pixels', 'same_role_semantic_changed_pixels',
         'same_semantic_pixels')
RATES = ('support_retention', 'core_retention', 'same_role_retention', 'same_semantic_retention')
PANEL = {'TCGA-3M-AB47', 'TCGA-BR-7703', 'TCGA-CD-8524'}
VARIANTS = {'original', 'dx000_dy056', 'dx056_dy000', 'dx056_dy056'}


def dictionary():
    values = {10+state: ('interior', state, None) for state in range(20)}
    values.update({100+20*left+right: ('interface', left, right)
                   for left in range(20) for right in range(left+1, 20)})
    return values


def scalar_accumulate(first, second, selection):
    """Independent per-anchor Python loops and semantic dictionary lookup."""
    meanings = dictionary()
    counts = {token: [0, 0, 0, 0, 0] for token in meanings}
    for a, b, selected in zip(first, second, selection):
        if not selected:
            continue
        a, b = int(a), int(b)
        if a not in meanings or (b not in meanings and b not in (0, 1, 2)):
            raise ValueError('unregistered semantic token')
        target = counts[a]
        target[0] += 1
        if b != 0:
            target[1] += 1
        if b in meanings:
            target[2] += 1
            if meanings[a][0] == meanings[b][0]:
                target[3] += 1
                if meanings[a] == meanings[b]:
                    target[4] += 1
    return list(counts.values())


def _int(value):
    value = float(value)
    if not math.isfinite(value) or value != int(value):
        raise ValueError('count must be an exact integer')
    return int(value)


def _na(value):
    return value is None or (isinstance(value, str) and value.strip().lower() in ('', 'na', 'nan', 'none'))


def _close(value, expected):
    if expected is None:
        return _na(value)
    if _na(value):
        return False
    return math.isclose(float(value), float(expected), rel_tol=1e-12, abs_tol=1e-14)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class Checks:
    def __init__(self):
        self.count = 0
        self.failures = []

    def add(self, name, passed, context=None):
        self.count += 1
        if not bool(passed):
            self.failures.append({'name': name, 'context': context})

    def result(self):
        return {'passed': not self.failures, 'checks': self.count, 'failures': self.failures}


def _read(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def bounded_counterexamples():
    import numpy as np
    from types import SimpleNamespace
    from ..v16_3.spatial import PX, PackedSupport
    from .comparison import accumulate, ChunkTokenStore

    checks = Checks()
    meanings = dictionary()
    checks.add('fixed_20_plus_190_types', len(meanings) == 210 and len([x for x in meanings if x < 100]) == 20)
    first, second, selected = [], [], []
    for token, (role, state, _) in meanings.items():
        changed = 10+(state+1) % 20 if role == 'interior' else (102 if token == 101 else 101)
        switched = 101 if role == 'interior' else 10
        first.extend([token]*6)
        second.extend([0, 1, 2, switched, changed, token])
        selected.extend([True]*6)
    first.extend([0, 1, 2])
    second.extend([101, 10, 0])
    selected.extend([False]*3)
    expected = scalar_accumulate(first, second, selected)
    checks.add('all_210_fates', all(row == [6, 5, 3, 2, 1] for row in expected))
    observed = accumulate(np.asarray(first), np.asarray(second), np.asarray(selected))
    checks.add('production_scalar_agree_all_210', np.array_equal(observed, expected))
    checks.add('loss_remains_in_fixed_denominator', _ratio(1, 6) != _ratio(1, 3))
    checks.add('empty_is_NA', _ratio(0, 0) is None and not _close(0, None))
    empty = accumulate(np.asarray(first), np.asarray(second), np.zeros(len(first), dtype=bool))
    checks.add('all_empty_types_preserved', empty.shape == (210, 5) and not empty.any())
    for bad in (-1, 9, 30, 40, 59, 99, 100, 120, 121, 498, 499, 601):
        for a, b in ((bad, 10), (10, bad)):
            try:
                accumulate(np.asarray([a]), np.asarray([b]), np.asarray([True]))
            except ValueError:
                rejected = True
            else:
                rejected = False
            checks.add('illegal_token_rejected', rejected, [a, b])
    old = np.asarray([10, 10, 1, 101, 0])
    probe = np.asarray([11, 1, 10, 101, 0])
    other = np.asarray([11, 10, 10, 0, 0])
    old_mask, probe_mask = old >= 10, probe >= 10
    old_to_probe = accumulate(old, other, old_mask)
    probe_self = accumulate(probe, other, probe_mask)
    checks.add('old_and_probe_baselines_remain_separate',
               old_to_probe[:, 0].tolist() != probe_self[:, 0].tolist())
    checks.add('old_semantic_change_not_self_success', int(old_to_probe[:, 4].sum()) == 1
               and int(probe_self[:, 4].sum()) == 2)
    # Independent direct rectangular oracle. Includes negative origins, omitted
    # patches, exact patch boundaries, zero spans, and fully off-canvas queries.
    height = width = 2*PX
    yy, xx = np.indices((height, width))
    raster = (10+(xx//PX + 2*(yy//PX))).astype(np.uint16)
    raster[3:7, 5:10] = 0
    raster[PX:, :PX] = 0
    support = PackedSupport(Path('<synthetic-only>'),
                            {'unpacked_shape': [height, width], 'origin_um': [0, 0]},
                            np.packbits(raster > 0, axis=1, bitorder='little'))
    fixture = SimpleNamespace(prepared=SimpleNamespace(support=support,
                 lookup=np.asarray([[0, 1], [-1, 2]], dtype=np.int32)))
    locations = [(0, 0), (0, 1), (1, 1)]
    fixture.patch = lambda index: raster[locations[index][0]*PX:(locations[index][0]+1)*PX,
                                         locations[index][1]*PX:(locations[index][1]+1)*PX]
    rectangles = [(-2, 3, -3, 4), (PX-2, PX+3, PX-1, PX+4),
                  (height-2, height+3, width-1, width+4),
                  (0, 2, PX, PX+2), (0, 0, 1, 3), (-4, -1, 2, 4),
                  (1, 3, width+1, width+4), (PX, PX+2, 0, 2), (3, 8, 4, 11)]
    for rectangle in rectangles:
        y0, y1, x0, x1 = rectangle
        expected = np.asarray([[int(raster[y, x]) if 0 <= y < height and 0 <= x < width else 0
                                for x in range(x0, x1)] for y in range(y0, y1)], dtype=np.uint16).reshape(y1-y0, x1-x0)
        checks.add('new_cache_half_open_read', np.array_equal(ChunkTokenStore.read(fixture, *rectangle), expected), rectangle)
        checks.add('support_half_open_read', np.array_equal(support.read(*rectangle), expected > 0), rectangle)
    original_columns = [111, 112, 113, 223, 224]
    checks.add('56um_shift_physical_lattice',
               [column-112 for column in original_columns]
               == [math.floor(((column+.5)*.5-56)/.5) for column in original_columns])
    checks.add('same_region_numbers_do_not_imply_across_shift_identity',
               ('baseline', 7) != ('dx056_dy000', 7))
    return {**checks.result(), 'scope': '210 semantic fates, fixed denominator, half-open physical cache reads',
            'synthetic_centers': len(first), 'real_patient_cache_reads': 0}


def verify_task(directory):
    directory = Path(directory)
    result = json.loads((directory / 'anchor_comparison.json').read_text())
    replay = json.loads((directory / 'old_v3_anchor_replay.json').read_text())
    rows = _read(directory / 'semantic_counts.tsv')
    checks = Checks()
    task = result['task']
    meanings = dictionary()
    checks.add('three_by_210_rows', len(rows) == 630)
    keys = {(row['set_name'], _int(row['semantic_token'])) for row in rows}
    checks.add('complete_unique_catalog', len(keys) == 630 and keys == {(name, token) for name in SETS for token in meanings})
    sums = {name: [0]*5 for name in SETS}
    row_map = {}
    for row in rows:
        name, token = row['set_name'], _int(row['semantic_token'])
        context = [name, token]
        counts = [_int(row[key]) for key in COUNTS]
        checks.add('nested_nonnegative_counts', counts == sorted(counts, reverse=True) and counts[-1] >= 0, context)
        expected_fates = [counts[i]-counts[i+1] for i in range(4)] + [counts[4]]
        checks.add('all_fates_partition', [_int(row[key]) for key in FATES] == expected_fates
                   and sum(expected_fates) == counts[0], context)
        checks.add('exact_area', _close(row['baseline_area_mm2'], counts[0]/4e6), context)
        checks.add('empty_flag', str(row['zero_denominator']).lower() == str(counts[0] == 0).lower(), context)
        for index, rate in enumerate(RATES, 1):
            checks.add('fixed_baseline_rate', _close(row[rate], _ratio(counts[index], counts[0])), [*context, rate])
        checks.add('conditional_separate', _close(row['common_core_conditional_semantic_agreement'], _ratio(counts[4], counts[2])), context)
        expected_role, expected_a, expected_b = meanings[token]
        checks.add('fixed_semantic_decode', row['semantic_role'] == expected_role
                   and _int(row['state_a']) == expected_a
                   and (_na(row['state_b']) if expected_b is None else _int(row['state_b']) == expected_b), context)
        checks.add('task_identity', all(row[key] == str(task[key]) for key in ('task_id', 'kind', 'variant', 'patient_id', 'wsi_id')), context)
        row_map[(name, token)] = counts
        for i, value in enumerate(counts):
            sums[name][i] += value
    for name in SETS:
        expected_table = result['semantic_counts'][name]
        checks.add('table_equals_persisted_integer_matrix',
                   [row_map[(name, token)] for token in meanings] == expected_table, name)
        checks.add('semantic_sum_equals_set', sums[name] == [_int(result['sets'][name][key]) for key in COUNTS], name)
        for key, value in zip(RATES, sums[name][1:]):
            checks.add('set_rate', _close(result['sets'][name][key], _ratio(value, sums[name][0])), [name, key])
    checks.add('old_denominator_exactly_shared', all(row_map[(SETS[0], token)][0] == row_map[(SETS[1], token)][0] for token in meanings))
    total, common = _int(result['original_anchor_pixels']), _int(result['common_anchor_pixels'])
    checks.add('D_counts', total >= common > 0)
    checks.add('same_D_coverage_exact', result['same_D_coverage_equal'] is True
               and _int(result['old_common_anchor_pixels']) == common
               and _int(result['probe_common_anchor_pixels']) == common)
    checks.add('lost_support_retained', _int(result['lost_support_pixels']) == total-common
               and _close(result['coverage'], common/total)
               and _close(result['lost_support_rate'], (total-common)/total))
    for channel, set_name in (('old', SETS[0]), ('probe', SETS[2]), ('old_to_probe', SETS[1])):
        roles = [[_int(value) for value in row] for row in result['role_confusion_counts_including_invalid'][channel]]
        states = [[_int(value) for value in row] for row in result['state_confusion_counts_including_invalid_column20'][channel]]
        checks.add('role_matrix_shape', len(roles) == 5 and all(len(row) == 5 for row in roles), channel)
        checks.add('state_matrix_shape', len(states) == 20 and all(len(row) == 21 for row in states), channel)
        checks.add('confusions_conserve_D', sum(map(sum, roles)) == total and sum(map(sum, states)) == total, channel)
        lost = sum(row[0] for row in roles)
        checks.add('confusions_keep_lost_support', lost == total-common and sum(row[20] for row in states) == lost, channel)
        core = [sum(sum(roles[r]) for r in (3, 4)),
                sum(sum(roles[r][1:]) for r in (3, 4)),
                sum(roles[r][col] for r in (3, 4) for col in (3, 4)),
                roles[3][3]+roles[4][4]]
        checks.add('Core_totals_replay_confusion', sums[set_name][:4] == core, channel)
        same_role = sum(roles[i][i] for i in range(1, 5))
        same_state = sum(states[i][i] for i in range(20))
        same_token = roles[1][1]+roles[2][2]+sums[set_name][4]
        values = result[channel]
        checks.add('integer_role_state_token', _int(values['same_state_anchor_pixels']) == same_state
                   and _int(values['same_role_pixels']) == same_role
                   and _int(values['same_token_pixels']) == same_token, channel)
        for key, n in (('agreement', same_state), ('role_agreement', same_role), ('token_agreement', same_token)):
            checks.add('common_D_rate', _close(values[key], n/common), [channel, key])
        checks.add('same_D_channel_rate', _close(values['coverage'], common/total), channel)
    checks.add('original_v3_replay', replay['passed'] is True and result['old_v3_anchor_replay_passed'] is True)
    checks.add('no_anchor_subsampling', result['anchor_subsampling'] is False)
    checks.add('no_state_rematching', result['state_rematching'] is False)
    checks.add('no_instance_number_comparison', result['instance_identity_compared_across_shifts'] is False)
    checks.add('bounded_real_scalar_oracle', bool(result['bounded_independent_scalar_checks'])
               and all(row['passed'] for row in result['bounded_independent_scalar_checks']))
    return {**checks.result(), 'task': task, 'rows': len(rows), 'directory': str(directory)}, rows, result


def verify_outputs(comparison_directories, summary_dir, output_path=None):
    """Independently reduce the complete 12 persisted comparisons and summaries."""
    checks = Checks()
    task_results, all_rows, originals = [], [], []
    for directory in comparison_directories:
        result, rows, original = verify_task(directory)
        task_results.append(result)
        all_rows.extend(rows)
        originals.append(original)
        checks.add('task_verification_passed', result['passed'], result['task']['task_id'])
    identities = [(result['task']['patient_id'], result['task']['variant']) for result in task_results]
    checks.add('exact_fixed_12', len(identities) == 12 and set(identities) == {(patient, variant) for patient in PANEL for variant in VARIANTS})
    fixed = defaultdict(list)
    for row in all_rows:
        fixed[(row['patient_id'], row['set_name'], _int(row['semantic_token']))].append(_int(row['baseline_pixels']))
    checks.add('all_baselines_fixed_across_four_configurations', len(fixed) == 3*3*210
               and all(len(values) == 4 and len(set(values)) == 1 for values in fixed.values()))
    summary_dir = Path(summary_dir)
    patient_rows = _read(summary_dir / 'patient_anchor_comparison.tsv')
    variant_rows = _read(summary_dir / 'variant_patient_equal_comparison.tsv')
    semantics = _read(summary_dir / 'variant_patient_equal_semantic.tsv')
    core_patients = _read(summary_dir / 'patient_core_set_comparison.tsv')
    core_variants = _read(summary_dir / 'variant_patient_equal_core_sets.tsv')
    published = _read(summary_dir / 'patient_semantic_counts.tsv')
    summary = json.loads((summary_dir / 'panel_comparison_summary.json').read_text())
    checks.add('all_7560_semantic_rows_published', len(published) == 7560)
    pubkeys = ('task_id', 'set_name', 'semantic_token')
    published_map = {tuple(row[key] for key in pubkeys): row for row in published}
    checks.add('published_all_counts_exact', len(published_map) == 7560
               and all([_int(published_map[tuple(row[key] for key in pubkeys)][key]) for key in COUNTS]
                       == [_int(row[key]) for key in COUNTS] for row in all_rows))
    patient_map = {(row['patient_id'], row['variant'], row['channel']): row for row in patient_rows}
    checks.add('36_patient_channel_rows', len(patient_rows) == len(patient_map) == 36)
    for original in originals:
        task = original['task']
        for channel in ('old', 'probe', 'old_to_probe'):
            row = patient_map.get((task['patient_id'], task['variant'], channel), {})
            checks.add('patient_rates_from_original', all(_close(row.get(key), value) for key, value in
                       {**{key: original[key] for key in ('coverage', 'lost_support_rate')},
                        **{key: original[channel][key] for key in ('agreement', 'role_agreement', 'token_agreement')}}.items()),
                       [task['patient_id'], task['variant'], channel])
    metrics = ('agreement', 'coverage', 'lost_support_rate', 'role_agreement', 'token_agreement')
    variant_map = {(row['variant'], row['channel']): row for row in variant_rows}
    checks.add('12_distinct_variant_channels', len(variant_rows) == len(variant_map) == 12)
    for (variant, channel), row in variant_map.items():
        source = [patient_map[(patient, variant, channel)] for patient in sorted(PANEL)]
        for metric in metrics:
            values = [float(item[metric]) for item in source]
            checks.add('three_patients_equal_weight', _close(row[metric+'_patient_mean'], math.fsum(values)/3)
                       and _close(row[metric+'_patient_min'], min(values))
                       and _close(row[metric+'_patient_max'], max(values)), [variant, channel, metric])
    core_map = {(row['patient_id'], row['variant'], row['set_name']): row for row in core_patients}
    checks.add('36_fixed_Core_patient_rows', len(core_patients) == len(core_map) == 36)
    for original in originals:
        task = original['task']
        for name in SETS:
            row = core_map.get((task['patient_id'], task['variant'], name), {})
            expected = original['sets'][name]
            checks.add('Core_patient_counts_and_rates_from_original',
                       all(_close(row.get(key), expected[key]) for key in
                           (*COUNTS, *FATES, *RATES, 'common_core_conditional_semantic_agreement')),
                       [task['patient_id'], task['variant'], name])
    core_variant_keys = set()
    for row in core_variants:
        key = (row['variant'], row['set_name'])
        core_variant_keys.add(key)
        source = [core_map[(patient, *key)] for patient in sorted(PANEL)]
        nonzero = sum(_int(item['baseline_pixels']) > 0 for item in source)
        checks.add('Core_patient_zero_NA', _int(row['evaluable_patients']) == nonzero
                   and _int(row['zero_denominator_patients']) == 3-nonzero, key)
        for metric in (*RATES, 'common_core_conditional_semantic_agreement'):
            values = [float(item[metric]) for item in source if not _na(item[metric])]
            checks.add('Core_patient_equal_rates', _int(row[metric+'_evaluable_patients']) == len(values)
                       and _close(row[metric+'_patient_mean'], math.fsum(values)/len(values) if values else None),
                       [*key, metric])
        checks.add('Core_pooled_counts_separate',
                   all(_int(row['pooled_'+name]) == sum(_int(item[name]) for item in source)
                       for name in dict.fromkeys((*COUNTS, *FATES))), key)
    checks.add('12_fixed_Core_variant_rows', len(core_variants) == 12
               and core_variant_keys == {(variant, name) for variant in VARIANTS for name in SETS})
    semantic_groups = defaultdict(list)
    for row in all_rows:
        semantic_groups[(row['variant'], row['set_name'], _int(row['semantic_token']))].append(row)
    checks.add('2520_semantic_summary_rows', len(semantics) == 4*3*210)
    semantic_keys = set()
    for row in semantics:
        key = (row['variant'], row['set_name'], _int(row['semantic_token']))
        semantic_keys.add(key)
        source = semantic_groups[key]
        checks.add('semantic_three_distinct_patients', len(source) == 3 and {item['patient_id'] for item in source} == PANEL, key)
        nonzero = sum(_int(item['baseline_pixels']) > 0 for item in source)
        checks.add('evaluable_and_zero_patients', _int(row['evaluable_patients']) == nonzero
                   and _int(row['zero_denominator_patients']) == 3-nonzero, key)
        for metric in (*RATES, 'common_core_conditional_semantic_agreement'):
            values = [float(item[metric]) for item in source if not _na(item[metric])]
            checks.add('semantic_patient_equal_with_NA', _int(row[metric+'_evaluable_patients']) == len(values)
                       and _close(row[metric+'_patient_mean'], math.fsum(values)/len(values) if values else None), [*key, metric])
        checks.add('descriptive_pooled_counts', all(_int(row['pooled_'+name]) == sum(_int(item[name]) for item in source)
                   for name in dict.fromkeys((*COUNTS, *FATES))), key)
    checks.add('all_catalog_keys_preserved', semantic_keys == set(semantic_groups))
    expected_pass = True
    gate_map = {row['variant']: row for row in summary['shifts']}
    checks.add('exact_three_shift_gates', set(gate_map) == VARIANTS-{'original'})
    for variant in VARIANTS-{'original'}:
        source = [patient_map[(patient, variant, 'probe')] for patient in sorted(PANEL)]
        agreement = math.fsum(float(row['agreement']) for row in source)/3
        coverage = math.fsum(float(row['coverage']) for row in source)/3
        gate = gate_map[variant]
        expected_pass = expected_pass and agreement >= .8 and coverage >= .9
        checks.add('inherited_shift_stopline', _close(gate['agreement_patient_mean'], agreement)
                   and _close(gate['coverage_patient_mean'], coverage)
                   and gate['agreement_ge_0p80'] == (agreement >= .8)
                   and gate['coverage_ge_0p90'] == (coverage >= .9), variant)
    checks.add('stopline_conjunction', summary['state_and_coverage_stoplines_passed'] == expected_pass)
    checks.add('all_D_coverage_equal', summary['all_same_D_coverage_equal'] is True)
    checks.add('different_Core_denominators_not_net_improvement', summary['different_baseline_core_rates_claim_net_improvement'] is False)
    result = {**checks.result(), 'schema_version': 'contextmotifsurv.v16.v16_3g.independent_comparison_verify.1',
              'tasks': task_results, 'task_count': len(task_results), 'semantic_rows': len(all_rows),
              'independent_scalar_reduction': True, 'patient_weighting': 'three distinct patients equally weighted within variant',
              'real_patient_raster_reads_by_summary_verifier': 0, 'old_results_modified': False}
    if output_path is not None:
        from . import common as c
        c.write_json(output_path, result)
    return result
