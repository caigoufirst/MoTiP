"""Continue only an unchanged, independently confirmed early circle failure.

The controller's scientific worker has already exited. Diagnosis and a second
exact review run serially in the controller; they create no worker pool and
never alter points, graph topology, feature bytes or the scientific verifier.
"""
from pathlib import Path
from datetime import datetime
import ast
import functools
import hashlib
import json
import time

POLICY = 'v16_3t_reviewed_scientific_failure_continue.1'
_INSTALLED = None


def read(path):
    return json.loads(Path(path).read_text())


def worker_report_from_checkpoint(state):
    if (state.get('status') != 'engineering_failure'
            or state.get('formal_Q', 'missing') is not None
            or state.get('failure', {}).get('status') != 'engineering_failure'):
        return None
    try:
        call = ast.parse(state['failure']['error'], mode='eval').body
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != 'WorkerFailure' or len(call.args) != 1 or call.keywords):
            return None
        text = ast.literal_eval(call.args[0])
        if not isinstance(text, str) or not text.startswith('worker failed: '):
            return None
        return json.loads(text[len('worker failed: '):])
    except (KeyError, TypeError, ValueError, SyntaxError):
        return None


def circle_report(report, wsi_id):
    if not isinstance(report, dict):
        return False
    exc = report.get('exception', {})
    if (report.get('label') != 'pipeline' or report.get('returncode') != 1
            or report.get('stdout_errors') != [] or exc.get('label') != 'pipeline'
            or exc.get('wsi_id') != wsi_id or exc.get('pid') != report.get('pid')
            or type(report.get('pid')) is not int or exc.get('exception_type') != 'AssertionError'):
        return False
    try:
        call = ast.parse(exc['error'], mode='eval').body
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != 'AssertionError' or len(call.args) != 1 or call.keywords):
            return False
        value = ast.literal_eval(call.args[0])
        return value == 'strict local empty-circle violation' or (
            isinstance(value, tuple) and len(value) == 3 and value[0] == 'exact local empty-circle violation')
    except (KeyError, TypeError, ValueError, SyntaxError):
        return False


def select_gate(ctx, report):
    """Bind the actual worker error and its current persisted gate receipt."""
    from .budget_inventory import require_no_symlink
    from .early_delaunay_diagnostic import validate_gate_failure, require_early_absence
    if not circle_report(report, ctx.wsi_id):
        return None
    log = require_no_symlink(Path(report['log']), ctx.log_dir)
    if log.parent != ctx.log_dir / 'stdout' or not log.name.startswith(ctx.wsi_id + '.pipeline.'):
        raise ValueError('scientific failure log belongs to another WSI or stage')
    structured = require_no_symlink(log.with_suffix('.error.json'), ctx.log_dir)
    if read(structured) != report['exception']:
        raise ValueError('scientific failure worker identity/evidence changed')
    if log.stat().st_size > 120_000_000:
        raise ValueError('scientific failure log exceeds its original finite bound')
    text = log.read_bytes()
    if (b'require_strict_triangulation' not in text
            or b'independent_local_delaunay' not in text):
        raise ValueError('circle assertion did not originate in the original early gate')
    require_early_absence(ctx)
    failed_at = datetime.fromisoformat(report['exception']['UTC'])
    matches = []
    for path in sorted((ctx.result_dir / 'compact/graph/strict_gate_failures').glob('*.json')):
        require_no_symlink(path, ctx.result_dir)
        gate = read(path)
        if gate.get('error') != report['exception']['error']:
            continue
        age = (failed_at - datetime.fromisoformat(gate['UTC'])).total_seconds()
        if not 0 <= age <= 300:
            continue
        validate_gate_failure(gate, ctx.wsi_id)
        matches.append(path)
    if len(matches) != 1:
        raise ValueError('missing or ambiguous original early circle failure receipt')
    return matches[0]


def check_closed_failure(ctx, report):
    from . import controller_resident as controller
    from .context import digest
    from .setup import json_artifact
    from .lifecycle import checkpoint
    from .failure_isolation import validate_failure_isolation
    from .early_delaunay_diagnostic import save_early_diagnosis
    from .early_delaunay_review import save_review
    gate = select_gate(ctx, report)
    if gate is None:
        raise ValueError('unsupported scientific-failure classification')
    if controller.GPU_RESIDENTS is not None:
        from .gpu_boundary_bridge import require_completed
        require_completed(controller.GPU_RESIDENTS)
    if ctx.budget._read()['reservations']:
        raise ValueError('science isolation requires all scientific writers closed')
    return gate


def isolate(ctx, report):
    """Diagnose/review serially, then use the unchanged isolation validator."""
    from . import controller_resident as controller
    from .setup import json_artifact
    from .lifecycle import checkpoint
    from .early_delaunay_diagnostic import save_early_diagnosis
    from .early_delaunay_review import save_review
    gate = check_closed_failure(ctx, report)
    directory = ctx.provenance_dir / 'engineering/science_failure_continue' / (ctx.wsi_id + '_' + str(time.time_ns()))
    prior = read(ctx.manifest_dir / 'checkpoint.json')
    if prior.get('wsi_id') != ctx.wsi_id or prior.get('formal_Q') == 'measured':
        raise ValueError('cannot isolate an unrelated or measured WSI')
    json_artifact(ctx, directory / 'previous_checkpoint.json', prior)
    json_artifact(ctx, directory / 'worker_failure.json', report)
    original_error = controller.WorkerFailure(report)
    checkpoint(ctx, status='engineering_failure', formal_Q=None,
               failure={'status':'engineering_failure', 'wsi_id':ctx.wsi_id,
                        'error':repr(original_error), 'worker_report':report},
               science_failure_review='running')
    print(json.dumps({'stage':'automatic_science_failure_review', 'wsi_id':ctx.wsi_id,
                      'policy':POLICY, 'gate':str(gate)}), flush=True)
    ref = save_early_diagnosis(ctx, gate, Path(__file__))
    review = save_review(ctx, ref['path'], ref['sha256'])
    return admit_reviewed(ctx, report, ref, review, directory)


def admit_reviewed(ctx, report, ref, review, directory):
    """Prior reviewed evidence still passes the full original validator."""
    from . import controller_resident as controller
    from .context import digest
    from .setup import json_artifact
    from .lifecycle import checkpoint
    from .failure_isolation import validate_failure_isolation
    gate = check_closed_failure(ctx, report)
    diagnosis = read(ref['path'])
    if (digest(ref['path']) != ref['sha256']
            or diagnosis.get('gate_failure') != {'path':str(gate), 'sha256':digest(gate)}
            or digest(review['path']) != review['sha256']):
        raise ValueError('reviewed evidence does not bind this current worker failure')
    directory = Path(directory)
    if not directory.is_relative_to(ctx.provenance_dir / 'engineering'):
        raise ValueError('failure admission evidence outside engineering provenance')
    isolation = {'schema':'v16_3t_wsi_failure_isolation.1', 'UTC_epoch':time.time(),
        'classification':'wsi_graph_validation_failure', 'wsi_id':ctx.wsi_id,
        'status':'graph_failed', 'formal_Q':None, 'continue_other_frozen_WSIs':True,
        'scientific_rules_changed':False, 'failure_stage':'early_triangulation_before_edge_filter',
        'raw_tokens_retained':True, 'diagnosis':{'path':ref['path'], 'sha256':ref['sha256']},
        'independent_review':{'path':review['path'], 'sha256':review['sha256']},
        'graph_filtering':'not_run', 'instances':'not_run', 'partial_Q':'not_run',
        'global_raw_dedup_independent_verification':'not_run',
        'work_order_basis':'User 2026-09-28: restart; continue subsequent WSIs after scientific failure',
        'automatic_classification_policy':POLICY, 'no_topology_repair_or_acceptance_relaxation':True}
    candidate = ctx.manifest_dir / ('failure_isolation.' + str(time.time_ns()) + '.candidate.json')
    canonical = ctx.manifest_dir / 'failure_isolation.json'
    if canonical.exists():
        raise ValueError('existing failure isolation must be resumed, never overwritten')
    json_artifact(ctx, candidate, isolation)
    if validate_failure_isolation(ctx, candidate) != isolation:
        raise ValueError('failure isolation did not pass unchanged evidence admission')
    ctx.budget.rename(candidate, canonical)
    checkpoint(ctx, status='graph_failed', formal_Q=None, graph='not_complete',
               instances='not_run', independent_verification='failed', retained_for_diagnosis=True,
               science_failure_review='independently_confirmed')
    inventory = ctx.budget.seal_failed_result(ctx)
    json_artifact(ctx, directory / 'admission.json', {'policy':POLICY, 'passed':True,
        'wsi_id':ctx.wsi_id, 'formal_Q':None, 'diagnosis':ref, 'review':review,
        'isolation_sha256':digest(canonical), 'failed_inventory':inventory,
        'scientific_rules_changed':False, 'GPU_residents_retained':controller.GPU_RESIDENTS is not None})
    return isolation


def install(expected, enabled=True):
    global _INSTALLED
    actual = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if expected != actual or type(enabled) is not bool:
        raise ValueError('science failure continuation binding/selection changed')
    if _INSTALLED is not None:
        if _INSTALLED != enabled:
            raise ValueError('cannot change live scientific failure policy')
        return
    from . import controller_resident as controller
    from .failure_isolation import WSIGraphValidationFailure, validate_failure_isolation
    if enabled:
        original_process = controller.process_wsi
        original_validate = controller.validate_failure_isolation
        def validate(ctx):
            record = original_validate(ctx)
            # Crash after canonical isolation, before inventory commit: finish
            # that same admission without rerunning or modifying the result.
            if record is not None and record.get('automatic_classification_policy') == POLICY:
                budget = ctx.budget
                if str(ctx.result_dir) not in budget._read().get('failed_result_inventory', {}):
                    budget.seal_failed_result(ctx)
            return record
        @functools.wraps(original_process)
        def process(ctx):
            state_path = ctx.manifest_dir / 'checkpoint.json'
            state = read(state_path) if state_path.exists() else {}
            report = worker_report_from_checkpoint(state)
            if circle_report(report, ctx.wsi_id):
                raise WSIGraphValidationFailure(isolate(ctx, report))
            try:
                return original_process(ctx)
            except controller.WorkerFailure as error:
                if not circle_report(error.report, ctx.wsi_id):
                    raise
                raise WSIGraphValidationFailure(isolate(ctx, error.report)) from error
        controller.validate_failure_isolation = validate
        controller.process_wsi = process
    _INSTALLED = enabled
