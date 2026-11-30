"""Final scalar-only delivery/scope audit for the one authorized G experiment.

No feature, support raster, geometry token, WSI, model array, or history tree is
opened. Hashing is limited to the five small documents registered for protection.
Mathematical reductions are owned by the prior independent verification receipts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import yaml

from . import common as c

PANEL = {'TCGA-3M-AB47', 'TCGA-BR-7703', 'TCGA-CD-8524'}
VARIANTS = {'original', 'dx000_dy056', 'dx056_dy000', 'dx056_dy056'}
CANDIDATE = 'v16_2i_full_P356_seed011'
PROTECTED = {
    'protocol/DEVELOPMENT_CANDIDATE.yaml',
    'protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_REGISTERED.md',
    'protocol/V16_3F_SINGLE_METHOD_WORK_ORDER_DRAFT.md',
    'protocol/V16_3F_TISSUE_MOTIF_OBJECT_SPEC_DRAFT.md',
    'results/v16_3f_tissue_motif_method_design_v1/decisions.json',
}
SCIENTIFIC_NULLS = {'patch_mean_calibration_protocol', 'semantic_validation_protocol',
                    'semantic_tolerance', 'measurement_error_tolerance', 'sufficient_repeat_patient_n'}
TYPES = tuple([f'interior:S{i}' for i in range(20)] +
              [f'interface:S{a}:S{b}' for a in range(20) for b in range(a+1, 20)])
TYPE_PAIRS = {frozenset((a, b)) for a, b in combinations(TYPES, 2)}
SEMANTIC_TOKENS = {10+i for i in range(20)} | {100+20*a+b for a in range(20) for b in range(a+1, 20)}
CORE_SETS = {'old_baseline_core_to_old', 'old_baseline_core_to_probe', 'probe_baseline_core_to_probe'}


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures = []
        self.documents = []

    def check(self, name, value, context=None):
        self.checks += 1
        if not bool(value):
            self.failures.append({'name': name, 'context': context})
        return bool(value)

    def exists(self, path):
        path = Path(path)
        ok = path.is_file() and path.stat().st_size > 0
        self.check('required_product_exists', ok, str(path))
        return ok

    def json(self, path):
        if not self.exists(path):
            return {}
        try:
            value = json.loads(Path(path).read_text())
        except (ValueError, OSError) as error:
            self.check('valid_json', False, {'path': str(path), 'error': repr(error)})
            return {}
        if not isinstance(value, dict):
            self.check('json_object', False, str(path))
            return {}
        return value

    def tsv(self, path):
        if not self.exists(path):
            return []
        with Path(path).open(newline='') as handle:
            return list(csv.DictReader(handle, delimiter='\t'))

    def result(self):
        return {'passed': not self.failures, 'checks': self.checks, 'failures': self.failures}


def _bool(value):
    if value is True or str(value).lower() == 'true':
        return True
    if value is False or str(value).lower() == 'false':
        return False
    raise ValueError('explicit boolean required')


def _int(value):
    x = float(value)
    if not x.is_integer():
        raise ValueError('integer scalar required')
    return int(x)


def _types(audit, path, expected_arms):
    rows = audit.tsv(path)
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('arm')].append(row)
    audit.check('all_Core_arms_retained', set(groups) == set(expected_arms), str(path))
    for arm in expected_arms:
        group = groups[arm]
        audit.check('all_210_Core_types_unique', len(group) == 210
                    and {row['type_id'] for row in group} == set(TYPES), [str(path), arm])
        audit.check('all_Core_fixed_denominator_356', all(_int(row['fixed_denominator']) == 356 for row in group), [str(path), arm])


def _pairs(audit, path, expected_arms):
    rows = audit.tsv(path)
    groups = defaultdict(list)
    for row in rows:
        groups[row.get('arm')].append(row)
    audit.check('all_pair_arms_retained', set(groups) == set(expected_arms), str(path))
    for arm in expected_arms:
        group = groups[arm]
        observed = [frozenset((row['type_a'], row['type_b'])) for row in group]
        audit.check('all_21945_distinct_Core_pairs_unique', len(observed) == 21945 and set(observed) == TYPE_PAIRS, [str(path), arm])
        audit.check('all_pair_fixed_denominator_356', all(_int(row['fixed_denominator']) == 356 for row in group), [str(path), arm])


def _history(audit):
    protection = audit.json(c.RESULT / 'protected_history.json')
    audit.check('exact_five_registered_small_protected_files', set(protection) == PROTECTED)
    receipts = []
    for name in sorted(PROTECTED):
        path = c.ROOT / name
        if audit.exists(path):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            equal = digest == protection.get(name)
            audit.check('historical_document_unchanged', equal, name)
            receipts.append({'path': name, 'sha256': digest, 'matches_registered': equal})
    candidate = yaml.safe_load((c.ROOT / 'protocol/DEVELOPMENT_CANDIDATE.yaml').read_text())
    selected = candidate['development_candidate']
    final = candidate['final_status']
    audit.check('sole_existing_frozen_candidate', selected['candidate_id'] == CANDIDATE
                and selected['selected'] is True and selected['G'] == 20 and selected['P'] == 356
                and selected['representative_seed'] == 11 and selected['PCA'] == 'within_WSI_basis_32')
    audit.check('production_final_acceptance_not_reached', final['selected_G'] is None
                and all(final[key] is False for key in ('final_tissue_dictionary_frozen', 'freeze_a_reached', 'freeze_b_reached', 'analysis_authorized')))
    audit.check('confirmation_sealed_in_candidate', candidate['roles']['confirmation_all_WSI_remain_sealed'] is True)
    previous = audit.json(c.ROOT / 'results/v16_3f_tissue_motif_method_design_v1/decisions.json')
    for section in ('method_proposal', 'future_work_order'):
        audit.check('F_history_still_unadopted_unauthorized',
                    previous.get(section, {}).get('adopted') is False
                    and previous.get(section, {}).get('execution_authorized') is False, section)
    return receipts


def _decisions(audit, decision, gate, expected_conditional):
    expected = {
        'run_id': c.RUN_ID, 'execution_authorized': True, 'execution_complete': True,
        'production_method_adopted': False, 'v3_formally_adopted': False,
        'selected_G': None, 'sole_existing_candidate': CANDIDATE, 'Q100_tested': False,
        'context': 'local structure plus specific state combination', 'Q_min': 100,
        'individual_fraction': .8, 'joint_fraction': .7, 'fixed_development_denominator': 356,
        'E_conditional_population_adopted': False, 'confirmation_all_WSI_sealed': True,
        'started_other_methods': False, 'started_V16_4': False, 'started_Freeze_A_B': False,
        'started_cells_high_order_motif_OQF_null_OS': False, 'prior_failures_preserved': True,
        'stopped_after_delivery': True, 'automatic_next_phase': False,
        'conditional_geometry_status': 'complete' if expected_conditional else 'not_run',
    }
    for key, value in expected.items():
        # Presence is required even for null: omission is not explicit null.
        audit.check('decision_contract_field', key in decision and decision[key] == value, key)
    audit.check('scientific_nulls_remain_unresolved', set(decision.get('scientific_nulls', {})) == SCIENTIFIC_NULLS
                and all(value is None for value in decision.get('scientific_nulls', {}).values()))
    counts = {'assignments_completed': 365, 'initial_geometries_completed': 12,
              'comparisons_completed': 12, 'conditional_geometries_completed': expected_conditional}
    audit.check('decision_completed_counts_match_receipts', decision.get('counts') == counts, counts)
    audit.check('decision_contains_exact_D_gate', decision.get('D_gate') == gate)
    legal = {'probe_did_not_resolve_obstacles', 'necessary_conditions_improved_scientific_adoption_insufficient', 'indeterminate_incomplete'}
    audit.check('bounded_conclusion_vocabulary', decision.get('conclusion') in legal)
    audit.check('completed_delivery_not_indeterminate', decision.get('conclusion') != 'indeterminate_incomplete')
    if not expected_conditional:
        audit.check('failed_D_does_not_claim_all_necessary_stops_pass', decision.get('conclusion') == 'probe_did_not_resolve_obstacles')


def verify():
    """Audit final products and write verification/delivery_verification.json."""
    audit = Audit()
    c.assert_authorized()
    conf = yaml.safe_load(c.CONFIG.read_text())
    audit.check('v3_and_probe_not_formally_adopted_in_registration', conf['v3_formally_adopted'] is False
                and conf['production_method_adopted'] is False and conf['selected_G'] is None)
    history = _history(audit)
    tasks = audit.tsv(c.MANIFEST / 'tasks_365.tsv')
    task_ids = [row['task_id'] for row in tasks]
    audit.check('exact365_unique_tasks', len(tasks) == len(set(task_ids)) == 365)
    base = [row for row in tasks if row['kind'] == 'baseline']
    shifts = [row for row in tasks if row['kind'] == 'shift']
    initial = [row for row in tasks if _bool(row['initial_geometry'])]
    conditional = [row for row in tasks if not _bool(row['initial_geometry'])]
    order = audit.tsv(c.ROOT / 'manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv')
    audit.check('original356_patient_WSI_keys_unchanged', len(base) == 356
                and {(row['patient_id'], row['wsi_id']) for row in base}
                == {(row['patient_id'], row['wsi_id']) for row in order})
    audit.check('initial12_fixed3_by4', len(initial) == 12
                and {(row['patient_id'], row['variant']) for row in initial}
                == {(patient, variant) for patient in PANEL for variant in VARIANTS})
    audit.check('only9_existing_developer_shifts', len(shifts) == 9
                and {(row['patient_id'], row['variant']) for row in shifts}
                == {(patient, variant) for patient in PANEL for variant in VARIANTS-{'original'}})
    audit.check('only353_conditional_baselines', len(conditional) == 353
                and all(row['kind'] == 'baseline' and row['patient_id'] not in PANEL for row in conditional))
    audit.check('all_tasks_training_only', all(row['role'] == 'training' for row in tasks))
    sealed = audit.tsv(c.ROOT / 'manifests/v16_2f_full_development_G20_v1/confirmation_patient_seal.tsv')
    audit.check('no_confirmation_task', not ({row['patient_id'] for row in tasks} & {row['patient_id'] for row in sealed}))
    gate = audit.json(c.RESULT / 'gate_decision.json')
    authorized = gate.get('D_authorized') is True
    expected_conditional = 353 if authorized else 0
    ledger = audit.tsv(c.RESULT / 'task_ledger.tsv')
    ledger_map = {row['task_id']: row for row in ledger}
    audit.check('ledger_all365_unique', len(ledger) == len(ledger_map) == 365 and set(ledger_map) == set(task_ids))
    completed = Counter()
    for task in tasks:
        task_id = task['task_id']
        row = ledger_map.get(task_id, {})
        assignment = Path(task['assignment_dir'])
        receipt = audit.json(assignment / 'attempt.json')
        passed = receipt.get('status') == 'complete' and receipt.get('task_id') == task_id
        audit.check('assignment_complete_bound_task', passed, task_id)
        completed['assignments'] += int(passed)
        for name in ('patch_assignments.parquet', 'assignment_summary.json', 'state_areas.tsv',
                     'state_migration.tsv', 'local_projection_dispersion.tsv'):
            audit.exists(assignment / name)
        audit.check('assignment_ledger_complete', row.get('assignment_status') == 'complete', task_id)
        is_initial = _bool(task['initial_geometry'])
        needs_geometry = is_initial or authorized
        geometry = Path(task['geometry_output_dir'])
        if needs_geometry:
            receipt = audit.json(geometry / 'attempt.json')
            passed = receipt.get('status') == 'complete' and receipt.get('task_id') == task_id
            audit.check('geometry_complete_bound_task', passed, task_id)
            completed['initial_geometries' if is_initial else 'conditional_geometries'] += int(passed)
            verification = audit.json(geometry / 'verification.json')
            audit.check('geometry_necessary_verification_passed', verification.get('passed') is True, task_id)
            summary = audit.json(Path(task['probe_geometry_dir']) / 'geometry_summary.json')
            audit.check('geometry_summary_bound_task', summary.get('task_id') == task_id and summary.get('status') == 'complete', task_id)
            audit.check('only12_full_anchor_caches', summary.get('full_tokens_and_owners_saved') is is_initial
                        and bool(summary.get('chunks')) is is_initial, task_id)
            for name in ('partition_owners.parquet', 'state_areas.tsv', 'state_pair_areas.tsv', 'state_fragmentation.tsv'):
                audit.exists(Path(task['probe_geometry_dir']) / name)
            if is_initial:
                for chunk in summary.get('chunks', []):
                    audit.exists(Path(task['probe_geometry_dir']) / chunk['filename'])
            audit.check('geometry_ledger_complete', row.get('geometry_status') == 'complete', task_id)
        else:
            audit.check('D_not_run_has_no_geometry_directory', not geometry.exists()
                        and not Path(task['probe_geometry_dir']).exists(), task_id)
            audit.check('D_not_run_has_no_geometry_attempt_anywhere', not list(geometry.parent.glob('attempt*/attempt.json')), task_id)
            audit.check('D_not_run_preserved_in_ledger', row.get('geometry_status') == 'not_run', task_id)
        if is_initial:
            directory = c.RESULT / 'comparisons' / task_id / 'attempt001'
            receipt = audit.json(directory / 'attempt.json')
            passed = receipt.get('status') == 'complete' and receipt.get('task_id') == task_id
            audit.check('comparison_complete_bound_task', passed, task_id)
            completed['comparisons'] += int(passed)
            audit.exists(directory / 'anchor_comparison.json')
            audit.exists(directory / 'semantic_counts.tsv')
            replay = audit.json(directory / 'old_v3_anchor_replay.json')
            audit.check('old_v3_replay_preserved', replay.get('passed') is True, task_id)
            audit.check('comparison_ledger_complete', row.get('comparison_status') == 'complete', task_id)
        else:
            audit.check('no_comparison_for_other353', not (c.RESULT / 'comparisons' / task_id).exists(), task_id)
            audit.check('nonpanel_comparison_not_applicable', row.get('comparison_status') == 'not_applicable', task_id)
    audit.check('observed_final_completed_counts', dict(completed) == {'assignments': 365, 'initial_geometries': 12,
                'comparisons': 12, **({'conditional_geometries': 353} if authorized else {})}, dict(completed))
    required_verifications = (
        ('verification/assignment/numeric_verification.json', 'status', 'passed'),
        ('verification/assignment_products/assignment_product_verification.json', 'status', 'passed'),
        ('verification/owner_synthetic.json', 'passed', True),
        ('verification/old_label_owner_bounded.json', 'passed', True),
        ('verification/comparison_bounded.json', 'passed', True),
        ('verification/comparison_products.json', 'passed', True),
        ('verification/gate_verification.json', 'passed', True),
    )
    for relative, key, expected in required_verifications:
        receipt = audit.json(c.RESULT / relative)
        audit.check('prior_independent_verification_passed', receipt.get(key) == expected, relative)
    support = c.RESULT / 'support_summary'
    _types(audit, support / 'core_necessary_support_210.tsv', ('old', 'probe'))
    _pairs(audit, support / 'all_different_core_pairs_21945.tsv', ('old', 'probe'))
    state_rows = audit.tsv(support / 'state_support_20.tsv')
    audit.check('all20_states_both_assignments', len(state_rows) == 40
                and {(row['arm'], _int(row['state_id'])) for row in state_rows}
                == {(arm, state) for arm in ('old', 'probe') for state in range(20)})
    pair_rows = audit.tsv(support / 'state_pair_copresence_190.tsv')
    audit.check('all190_state_pairs_both_assignments', len(pair_rows) == 380
                and {(row['arm'], _int(row['state_a']), _int(row['state_b'])) for row in pair_rows}
                == {(arm, a, b) for arm in ('old', 'probe') for a in range(20) for b in range(a+1, 20)})
    semantic_rows = audit.tsv(c.RESULT / 'comparison/patient_semantic_counts.tsv')
    observed_semantics = {(row['task_id'], row['set_name'], _int(row['semantic_token'])) for row in semantic_rows}
    audit.check('all7560_semantic_rows_and_zero_types_retained', len(semantic_rows) == 7560
                and observed_semantics == {(row['task_id'], name, token) for row in initial for name in CORE_SETS for token in SEMANTIC_TOKENS})
    geometry_summary = c.RESULT / 'geometry_summary' / ('all' if authorized else 'initial')
    _types(audit, geometry_summary / 'old_geometry_core_support_210.tsv', ('old',))
    _pairs(audit, geometry_summary / 'old_geometry_all_different_pairs_21945.tsv', ('old',))
    if authorized:
        _types(audit, geometry_summary / 'probe_geometry_core_support_210.tsv', ('probe',))
        _pairs(audit, geometry_summary / 'probe_geometry_all_different_pairs_21945.tsv', ('probe',))
    geometry_result = audit.json(geometry_summary / 'geometry_aggregate.json')
    audit.check('geometry_scope_matches_actual_work', geometry_result.get('probe_geometry_complete') == 12+expected_conditional
                and geometry_result.get('full356_positionwise_old_new_comparison_claimed') is False
                and geometry_result.get('Q100_tested') is False)
    decisions = audit.json(c.RESULT / 'decisions.json')
    _decisions(audit, decisions, gate, expected_conditional)
    for relative in ('reports/V16_3G_PATCH_ASSIGNMENT_MECHANISM_REPORT.md', 'reports/V16_3G_HANDOFF.md'):
        audit.exists(c.ROOT / relative)
    for relative in ('resource_summary.json', 'assignment_batch_receipt.json', 'initial_geometry_receipt.json',
                     'comparison/panel_comparison_summary.json', 'comparison/patient_core_set_comparison.tsv',
                     'comparison/variant_patient_equal_core_sets.tsv', 'comparison/variant_patient_equal_semantic.tsv',
                     'support_summary/patient_state_migration_400.tsv', 'support_summary/patient_local_projection_dispersion.tsv',
                     'support_summary/all_state_patient_source_concentration.tsv'):
        audit.exists(c.RESULT / relative)
    result = {'schema_version': 'contextmotifsurv.v16.v16_3g.delivery_verification.1',
              'completed_UTC': c.now(), **audit.result(), 'completed_counts': dict(completed),
              'conditional_geometry_authorized': authorized, 'protected_documents': history,
              'protected_document_hash_count': len(history), 'scope': 'completion receipts, fixed scope/ledger, all-type table keys, five small historical documents, scientific decision limits and delivery file existence',
              'feature_WSI_or_raster_payload_reads': 0, 'mathematical_reductions_recomputed': False,
              'historical_tree_or_large_array_rehash': False}
    c.write_json(c.RESULT / 'verification/delivery_verification.json', result)
    return result
