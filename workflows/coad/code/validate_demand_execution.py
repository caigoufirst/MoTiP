#!/usr/bin/env python3
"""Compare the complete original synthetic nested fit with demanded inputs.

Uses synthetic outcomes/counts and the same existing three-pilot engineering
fixture. Does not evaluate a COAD outer test patient or request new encoding.
"""
from local_method.runtime import *
single_threads()
import copy
import pickle
import time
import numpy as np
from measurement_demand import from_blueprint, DemandPlan
from demand_execution import bind_required, empty_summary, install_guards, assert_measured, mark_panel_checkpoints
from validate_complete_training import SyntheticProvider
from local_method.cohort_scopes import split, child_seed
from local_method.complete_model import CompleteModelRunner, forward
from local_method.model_procedure import ProcedureRunner


def synthetic_blueprint(provider, tr, seed):
    scopes, procedures, crossfits = {}, {}, {}
    ids = provider.patient_ids

    def register(rows, reason):
        patients = sorted(ids[int(i)] for i in rows)
        key = object_sha(patients)
        if key not in scopes:
            scopes[key] = dict(scope_id=key, training_rows=list(map(int, rows)), training_patient_ids=patients, uses=[])
        if reason not in scopes[key]['uses']:
            scopes[key]['uses'].append(reason)
        return key

    def fixed(rows, fit_seed, reason):
        register(rows, reason)
        for i, q in enumerate(split(provider.y, rows, fit_seed+7001)):
            register(q['train'], reason+'/CT_generator_'+str(i))

    def procedure(rows, fit_seed):
        key = object_sha(dict(patients=[ids[int(i)] for i in rows], seed=int(fit_seed)))
        if key not in procedures:
            inner = split(provider.y, rows, fit_seed)
            procedures[key] = dict(procedure_id=key, training_rows=list(map(int, rows)),
                                  training_scope_id=register(rows, 'procedure'), fit_seed=int(fit_seed),
                                  inner=[dict(train=q['train'].tolist(), validation=q['validation'].tolist(), fit_seed=child_seed(fit_seed, i)) for i, q in enumerate(inner)])
            fixed(rows, fit_seed, 'procedure/'+key+'/full')
            for i, q in enumerate(inner):
                fixed(q['train'], child_seed(fit_seed, i), 'procedure/'+key+'/tuning_'+str(i))
        return key

    def crossfit(rows, fit_seed):
        key = procedure(rows, fit_seed)
        if key not in crossfits:
            crossfits[key] = dict(procedure_id=key, crossfit_procedure_ids=[procedure(q['train'], q['fit_seed']) for q in procedures[key]['inner']])
        return key

    p = crossfit(tr, seed)
    children = [crossfit(q['train'], q['fit_seed']) for q in procedures[p]['inner']]
    return dict(patient_ids=ids, training_scopes=list(scopes.values()), procedures=list(procedures.values()),
                crossfits=list(crossfits.values()), outer=[dict(train=list(map(int, tr)), test=sorted(set(range(len(ids)))-set(tr)),
                fold=-1, fit_seed=seed, procedure_id=p, motif_inner_procedure_ids=children)])


class SyntheticDemandProvider(SyntheticProvider):
    def __init__(self, plan):
        super().__init__()
        self.demand_plan = plan
        self.physical_requests = []

    def __call__(self, tr):
        key = tuple(sorted(map(int, tr)))
        self.requests.append(key)
        if key not in self.cache:
            rows = self.demand_plan.rows(tr)
            self.cache[key] = bind_required(self, tr, ((i, self.summaries[i], 'synthetic_'+self.patient_ids[i]) for i in rows),
                                           'SYNTHETIC_DICTIONARY_'+object_sha(key), purpose='synthetic_validation')
        return self.cache[key]

    def physical(self, tr, index, full=False):
        self.demand_plan.require(tr, [index])
        self.physical_requests.append((tuple(map(int, tr)), int(index)))
        return super().physical(tr, index, full)

    def full_summaries(self, tr):
        needed = set(self.demand_plan.rows(tr))
        return [m if i in needed else empty_summary() for i, m in enumerate(self.summaries)]


def compare_numeric(a, b, path, compared):
    """Compare all fit quantities, excluding explicit provenance differences.

Only full_logH contains non-consumed global row padding in persisted bundles;
the adapter marks those rows and returns NaN instead of invented predictions.
"""
    skip = {'at', 'input', 'procedure_id', 'coarse_model_id', 'coarse_CT_procedure', 'crossfit_scopes',
            'measurement_ids', 'measured_rows', 'measurement_demand_identity'}
    if isinstance(a, dict):
        for k in a:
            if k in skip:
                continue
            if k not in b:
                raise AssertionError('Missing value '+path+'/'+str(k))
            if k == 'full_logH':
                mask = np.isfinite(b[k])
                np.testing.assert_allclose(np.asarray(a[k])[mask], np.asarray(b[k])[mask], rtol=1e-11, atol=1e-12)
                compared.append(path+'/'+str(k))
            else:
                compare_numeric(a[k], b[k], path+'/'+str(k), compared)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare_numeric(x, y, path+'/'+str(i), compared)
    elif isinstance(a, np.ndarray):
        if a.dtype.names or not np.issubdtype(a.dtype, np.number):
            np.testing.assert_array_equal(a, b, err_msg=path)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12, err_msg=path, equal_nan=True)
        compared.append(path)
    elif hasattr(a, '__dict__'):
        compare_numeric(vars(a), vars(b), path, compared)
    elif isinstance(a, (float, np.floating)):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12, err_msg=path, equal_nan=True)
        compared.append(path)
    else:
        assert a == b, (path, a, b)


def main():
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {26 if 26 in cpus else cpus[-1]})
    os.nice(10)
    started = time.monotonic()
    checks = []
    lock = read(WORK/'locks/ANALYSIS_LOCK.json')
    manifest = from_blueprint(lock['scope_blueprint'])
    audited = read(WORK/'audit/MEASUREMENT_TASK_AUDIT_V1.json')
    audited_rows = {r['scope_id']: r['measurement_rows'] for r in audited['scopes']}
    assert {r['scope_id']: r['measurement_rows'] for r in manifest['scopes']} == audited_rows
    assert manifest['required_scope_patient_tasks'] == 108407 and len(manifest['scopes']) == 800
    checks.append(dict(name='independently_derive_all_800_scope_consumers_and_108407_tasks', passed=True))
    original = SyntheticProvider()
    tr, te, seed = np.arange(96), np.arange(96, 120), 2026103001
    plan = DemandPlan(from_blueprint(synthetic_blueprint(original, tr, seed)))
    assert len(plan.scopes) == 160
    version = object_sha(dict(validator=artifact(__file__), adapter=artifact(WORK/'code/demand_execution.py'), demand=artifact(WORK/'code/measurement_demand.py')))
    out = WORK/'datasets/demand_execution_validation'/version
    computation_input = dict(adapter=artifact(WORK/'code/demand_execution.py'), demand=artifact(WORK/'code/measurement_demand.py'),
                             synthetic_provider=artifact(WORK/'code/validate_complete_training.py'), training_rows=tr.tolist(), seed=seed)
    existing = [p.parent for p in (WORK/'datasets/demand_execution_validation').glob('*/COMPUTATION_INPUT.json') if read(p) == computation_input]
    if len(existing) > 1:
        raise ValueError('Ambiguous validated computation cache')
    if existing:
        out = existing[0]
    out.mkdir(parents=True, exist_ok=True)
    if not (out/'COMPUTATION_INPUT.json').exists():
        atomic_json(out/'COMPUTATION_INPUT.json', computation_input)
    baseline_version = object_sha(dict(validator=artifact(WORK/'code/validate_complete_training.py'), implementation=artifact(WORK/'code/local_method/complete_model.py')))
    base = WORK/'datasets/complete_training_validation'/baseline_version
    baseline_paths = []
    for candidate in (base/'complete/outer').glob('*/models.pkl'):
        record = read(candidate.parent/'COMPLETE.json')
        if all(sha(WORK/'code/local_method'/name) == digest for name, digest in record['input']['code'].items()):
            baseline_paths.append(candidate)
    assert len(baseline_paths) == 1
    baseline_path = baseline_paths[0]
    r = read(baseline_path.parent/'COMPLETE.json')
    assert reusable(baseline_path.parent/'COMPLETE.json', r['input'])
    with baseline_path.open('rb') as handle:
        baseline = pickle.load(handle)
    install_guards()
    provider = SyntheticDemandProvider(plan)
    for e in plan.scopes.values():
        a, b = original(e['training_rows']), provider(e['training_rows'])
        rr = e['measurement_rows']
        assert a.coarse_keys == b.coarse_keys
        for name in ('coarse', 'area_counts', 'area_totals', 'coverage', 'concentration', 'valid_fraction', 'root_empty'):
            np.testing.assert_array_equal(getattr(a, name)[rr], getattr(b, name)[rr])
        assert all(b.measurement_ids[i] == a.measurement_ids[i] for i in rr)
    checks.append(dict(name='all_160_synthetic_scope_bindings_bitwise_equal_on_every_consumed_row', passed=True))
    probe = next(e for e in plan.scopes.values() if len(e['measurement_rows']) < 120)
    missing = next(i for i in range(120) if i not in probe['measurement_rows'])
    try:
        assert_measured(provider(probe['training_rows']), [missing])
        raise AssertionError('Unmeasured prediction was accepted')
    except ValueError:
        checks.append(dict(name='unmeasured_prediction_rejected', passed=True))
    try:
        rows = probe['measurement_rows'][:-1]
        bind_required(provider, probe['training_rows'], ((i, provider.summaries[i], 'synthetic_'+provider.patient_ids[i]) for i in rows), 'test', purpose='synthetic_validation')
        raise AssertionError('Missing required input was accepted')
    except ValueError:
        checks.append(dict(name='missing_required_input_not_zero_filled', passed=True))
    mark_panel_checkpoints(plan)
    runner = CompleteModelRunner(provider, out/'complete')
    runner.backbone = ProcedureRunner(provider, out/'backbones')
    log('demand_validation_nested_fit_started', output=str(out), required_tasks=plan.manifest['required_scope_patient_tasks'])
    models = runner.fit_outer(tr, seed, -1)
    comparisons = []
    for kind in ('CT', 'T'):
        for field in ('backbone', 'increment', 'panel', 'selection'):
            compare_numeric(baseline[kind][field], models[kind][field], kind+'/'+field, comparisons)
        before = forward(baseline[kind], original(tr), original.summaries, te)
        after = forward(models[kind], provider(tr), provider.full_summaries(tr), te)
        compare_numeric(before, after, kind+'/heldout_forward', comparisons)
        checks.append(dict(name=kind+'_all_model_parameters_panel_selection_contributions_and_heldout_predictions_equal', passed=True))
    base_procedures = {}
    for p in (base/'backbones').glob('*/model.pkl'):
        with p.open('rb') as handle:
            m = pickle.load(handle)
        if m['input']['code']['model_procedure.py'] != sha(WORK/'code/local_method/model_procedure.py'):
            continue
        base_procedures[(tuple(m['training_rows']), int(m['fit_seed']), m['kind'])] = m
    count = 0
    for p in (out/'backbones').glob('*/model.pkl'):
        with p.open('rb') as handle:
            m = pickle.load(handle)
        old = base_procedures[(tuple(m['training_rows']), int(m['fit_seed']), m['kind'])]
        for field in ('scores', 'selection', 'bundle'):
            compare_numeric(old[field], m[field], 'nested/'+str(count)+'/'+field, comparisons)
        count += 1
    assert count == len(base_procedures) == 26
    checks.append(dict(name='all_26_selected_CT_T_procedures_every_inner_score_and_bundle_equal', passed=True))
    saved = artifact(runner.output/'outer'/object_sha(models['CT']['input'])/'models.pkl')
    runner.fit_outer(tr, seed, -1)
    assert artifact(saved['path']) == saved
    checks.append(dict(name='completed_synthetic_model_resume_preserves_exact_file', passed=True))
    assert {tuple(sorted(r)) for r in provider.requests} == set(plan.by_rows)
    result = dict(passed=True, at=now(), checks=checks, elapsed_seconds=time.monotonic()-started,
                  numeric_fields_compared=len(comparisons), selected_procedures_compared=count,
                  formal_COAD_fits=0, real_outer_test_results_used=False, synthetic_patients=120,
                  baseline=artifact(baseline_path), output=str(out), adapter=artifact(WORK/'code/demand_execution.py'),
                  demand_code=artifact(WORK/'code/measurement_demand.py'), validator=artifact(__file__),
                  analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'), required_production_tasks=manifest['required_scope_patient_tasks'])
    atomic_json(out/'COMPLETE.json', result)
    atomic_json(WORK/'audit/DEMAND_EXECUTION_VALIDATION.json', dict(result, immutable_receipt=artifact(out/'COMPLETE.json')))
    log('demand_execution_validation_passed', checks=len(checks), numeric_fields=len(comparisons), seconds=result['elapsed_seconds'])


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        import traceback
        atomic_json(WORK/'audit/DEMAND_EXECUTION_VALIDATION.json', dict(passed=False, at=now(), error=repr(exc), traceback=traceback.format_exc()))
        raise
