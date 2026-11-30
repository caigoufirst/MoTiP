"""Resume isolated recovery after the historical overflow routing collision.

The production two-root verifier remains unchanged. Recovery has one registered
output root; the two historical roots are independently verified read-only
inputs. Numerical work, cleanup checks and all scientific gates are unchanged.
"""
from pathlib import Path
from types import SimpleNamespace
import copy
import fcntl
import os
import runpy
import subprocess
import traceback

from . import recovery_parallel_20261002 as parallel
base = parallel.base
EVIDENCE = base.ROOT / 'storage_recovery_20261002'
POLICY = EVIDENCE / 'storage_contract.json'
HISTORICAL_OVERFLOW = Path('/data/yixuandai/contextmotifsurv_v16_3t_overflow')
_INSTALLED = None
_ORIGINAL_RESOLVER = None


def bindings():
    names = ('verify_summary.py', 'lifecycle.py', 'token_archive_verify.py',
             'recovery_storage_20261002.py')
    paths = [Path(__file__).with_name(name) for name in names]
    paths += [base.ROUTE / 'scripts/v16_3t_storage_recovery_20261002.py',
              base.ROUTE / 'scripts/v16_3t_storage_recovery_start_20261002.sh']
    return {**parallel.bindings(), **{str(path): base.sha(path) for path in paths}}


def recovery_ids():
    plan = base.read(base.ROOT / 'plan.json')
    return sorted({row['wsi_id'] for row in plan['full_rerun_scope']} | set(parallel.repair_ids()))


def validate_contract(value):
    expected = dict(schema='v16_3t_isolated_recovery_storage.1', namespace=base.NS,
        recovery_root=str(base.ROOT), historical_primary=str(base.ORIGINAL),
        historical_overflow=str(HISTORICAL_OVERFLOW),
        plan_sha256=base.sha(base.ROOT / 'plan.json'),
        output_roots=[str(base.ROOT)], historical_roots_read_only=True,
        actual_capacity_floor_bytes=50_000_000_000, project_quota_bytes=None,
        permitted_wsis=recovery_ids())
    if value != expected:
        raise ValueError('isolated recovery storage contract changed')
    return expected


def storage_paths(ctx, task):
    from .verify_summary import _unaliased_path, _storage_record_bytes
    # Every original caller retains its original verifier and two-root rules.
    if Path(ctx.data_root) != base.ROOT:
        return _ORIGINAL_RESOLVER(ctx, task)
    expected, policy_sha = _INSTALLED
    if bindings() != expected or base.sha(POLICY) != policy_sha:
        raise ValueError('recovery storage verifier or contract binding changed')
    import json
    policy = validate_contract(json.loads(_storage_record_bytes(_unaliased_path(POLICY))))
    primary = _unaliased_path(Path(policy['recovery_root']))
    wsi = task['wsi_id']
    if (not isinstance(wsi, str) or Path(wsi).name != wsi
            or wsi not in policy['permitted_wsis'] or getattr(ctx, 'wsi_id', wsi) != wsi):
        raise ValueError('WSI is outside the frozen isolated recovery scope')
    directory = _unaliased_path(primary / 'results' / base.NS / 'wsis' / wsi)
    scratch = _unaliased_path(primary / 'scratch' / base.NS / wsi)
    manifest = _unaliased_path(primary / 'manifests' / base.NS / 'wsis' / wsi)
    for name, actual in (('result_dir', directory), ('scratch_dir', scratch), ('manifest_dir', manifest)):
        if Path(getattr(ctx, name, actual)) != actual:
            raise ValueError('recovery context differs from independently resolved paths')
    # No second recovery output root or legacy route can override this contract.
    if ((manifest / 'storage_route.json').exists()
            or (primary / 'manifests' / base.NS / 'storage_policy_v2.json').exists()):
        raise ValueError('unexpected legacy route inside isolated recovery')
    # An old overflow result is permitted only as an originally registered
    # historical input. Its own original alias/duplicate checks still execute.
    old = _ORIGINAL_RESOLVER(SimpleNamespace(data_root=base.ORIGINAL), task)
    return dict(result_dir=directory, scratch_dir=scratch, manifest_dir=manifest,
        root_id='isolated_recovery', policy_sha256=policy_sha, route_sha256=None,
        historical_result_dir=old['result_dir'], historical_route_sha256=old['route_sha256'])


def install(expected, policy_sha):
    global _INSTALLED, _ORIGINAL_RESOLVER
    if bindings() != expected or base.sha(POLICY) != policy_sha:
        raise ValueError('storage recovery source/contract binding changed')
    if _INSTALLED is not None:
        if _INSTALLED != (expected, policy_sha):
            raise ValueError('process cannot change recovery storage binding')
        return
    parallel.install(parallel.bindings(), 'repair')
    from . import verify_summary
    _ORIGINAL_RESOLVER = verify_summary.independent_storage_paths
    _INSTALLED = (expected, policy_sha)
    verify_summary.independent_storage_paths = storage_paths
    from ..v16_3p.runtime import PYTHON
    original_popen = subprocess.Popen
    class BoundPopen(original_popen):
        def __init__(self, args, *a, **kw):
            selected = args == ['python'] and kw.get('executable') == str(PYTHON)
            super().__init__(args, *a, **kw)
            if selected:
                code = ('from contextmotifsurv_v16.v16_3t.recovery_storage_20261002 import install as _storage_install\n'
                        f'_storage_install({expected!r}, {policy_sha!r})\n')
                try:
                    self.stdin.write(code if kw.get('text') else code.encode())
                    self.stdin.flush()
                except BaseException:
                    self.terminate(); self.wait(timeout=10)
                    raise
    subprocess.Popen = BoundPopen
    if os.sched_getaffinity(0) == {31}:
        base.write(EVIDENCE / 'child_install' / (str(os.getpid()) + '.json'),
            dict(UTC=base.now(), pid=os.getpid(), sources=expected, storage_contract_sha256=policy_sha,
                 role='repair', affinity=[31], GPU_visible=os.environ.get('CUDA_VISIBLE_DEVICES', '')))


def initialize():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    value = dict(schema='v16_3t_isolated_recovery_storage.1', namespace=base.NS,
        recovery_root=str(base.ROOT), historical_primary=str(base.ORIGINAL),
        historical_overflow=str(HISTORICAL_OVERFLOW),
        plan_sha256=base.sha(base.ROOT / 'plan.json'), output_roots=[str(base.ROOT)],
        historical_roots_read_only=True, actual_capacity_floor_bytes=50_000_000_000,
        project_quota_bytes=None, permitted_wsis=recovery_ids())
    validate_contract(value)
    if POLICY.exists():
        validate_contract(base.read(POLICY))
    else:
        base.write(POLICY, value)
    install(bindings(), base.sha(POLICY))


def preflight():
    from .lifecycle import validate_cleanup
    wsi = 'TCGA-VQ-A8PB-01Z-00-DX1'
    ctx = base.RecoveryContext.from_wsi(wsi)
    failure = base.read(parallel.EVIDENCE / 'failure.json')
    if (failure['error'] != "ValueError('unregistered or duplicate WSI assets on the other storage root')"
            or base.read(parallel.EVIDENCE / 'progress.json')['wsi_id'] != wsi):
        raise ValueError('continuation is limited to the reviewed storage collision')
    import psutil
    old = base.read(parallel.EVIDENCE / 'started.json')
    try:
        proc = psutil.Process(old['pid'])
        if proc.create_time() == old['create_time'] and proc.status() != psutil.STATUS_ZOMBIE:
            raise ValueError('previous repair writer is still alive')
    except psutil.NoSuchProcess:
        pass
    tests = []
    try:
        _ORIGINAL_RESOLVER(ctx, ctx.task)
    except ValueError as error:
        if str(error) != 'unregistered or duplicate WSI assets on the other storage root':
            raise
        tests.append('original_failure_reproduced_without_mutation')
    else:
        raise ValueError('reviewed storage collision no longer reproduces')
    assert storage_paths(ctx, ctx.task)['historical_result_dir'].is_relative_to(HISTORICAL_OVERFLOW)
    tests.append('registered_historical_overflow_separated_from_recovery_output')
    assert validate_cleanup(ctx)['fully_delivered']
    tests.append('unchanged_full_cleanup_and_delivery_verifier_passed')
    for field, wrong in (('output_roots', [str(HISTORICAL_OVERFLOW)]),
                         ('historical_roots_read_only', False), ('actual_capacity_floor_bytes', 0),
                         ('plan_sha256', '0' * 64)):
        mutated = copy.deepcopy(base.read(POLICY)); mutated[field] = wrong
        try:
            validate_contract(mutated)
        except ValueError:
            tests.append('reject_' + field)
        else:
            raise AssertionError('invalid storage contract accepted')
    try:
        storage_paths(ctx, {**ctx.task, 'wsi_id': '../outside'})
    except ValueError:
        tests.append('reject_escaping_WSI_identity')
    else:
        raise AssertionError('unsafe WSI accepted')
    shifted = SimpleNamespace(data_root=base.ROOT, wsi_id=wsi,
        result_dir=HISTORICAL_OVERFLOW / 'results' / base.NS / 'wsis' / wsi)
    try:
        storage_paths(shifted, ctx.task)
    except ValueError:
        tests.append('reject_context_redirect_to_original')
    else:
        raise AssertionError('original output redirect accepted')
    historical = _ORIGINAL_RESOLVER(SimpleNamespace(data_root=base.ORIGINAL), ctx.task)
    assert storage_paths(SimpleNamespace(data_root=base.ORIGINAL), ctx.task) == historical
    tests.append('original_two_root_verifier_behavior_preserved')
    base.write(EVIDENCE / 'tests.json', dict(UTC=base.now(), passed=True, tests=tests,
        sources=bindings(), storage_contract_sha256=base.sha(POLICY),
        failed_attempt_preserved=str(parallel.EVIDENCE / 'failure.json')))


def helpers():
    return runpy.run_path(str(base.ROUTE / 'scripts/v16_3t_uniform_batch4_run_20261002.py'),
                         run_name='storage_recovery_helpers')


def complete_one(wsi, original_failure):
    from .lifecycle import validate_completion, validate_cleanup, checkpoint
    ctx = base.RecoveryContext.from_wsi(wsi)
    with parallel.wsi_lock(wsi):
        if not (ctx.result_dir / 'topology_repair.json').exists():
            if original_failure:
                base.copy_failed_batch4(ctx)
                graph = base.original_paths(wsi)[1] / 'compact/graph'
            else:
                record = base.read(ctx.manifest_dir / 'checkpoint.json')
                if (record.get('status') != 'graph_failed'
                        or record.get('independent_exact_failure_review', {}).get('passed') is not True):
                    raise ValueError('new repair requires independently confirmed strict scientific failure')
                graph = ctx.result_dir / 'compact/graph'
            base.repair_triangulation(ctx, graph)
        required = [ctx.result_dir / 'complete.json',
            ctx.result_dir / 'verification/delivery_complete.json',
            ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json',
            ctx.manifest_dir / 'token_cleanup_receipt.json',
            ctx.manifest_dir / 'graph_cleanup_receipt.json']
        if all(path.exists() for path in required):
            validate_completion(ctx, verify_fragments=True)
            closure = validate_cleanup(ctx)
            from .token_archive import binding_for
            from .token_archive_verify import verify
            archive = ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1'
            checked = verify(ctx, archive, binding_for(ctx))
            if checked.get('passed') is not True:
                raise ValueError('retained feature archive failed independent revalidation')
            base.write(EVIDENCE / 'closures' / (wsi + '.json'), dict(UTC=base.now(),
                wsi_id=wsi, closure=closure, feature_verification=checked,
                source_bindings=bindings(), prior_scientific_artifacts_recomputed=False))
            checkpoint(ctx, status='complete', formal_Q='measured', batch4_recovery='fully_verified')
            row = parallel.resident.completed_record(ctx)
        else:
            row = parallel.process(ctx, redetect=False)
        contract = helpers()['contract'](base.read(ctx.manifest_dir / 'inference_config.json'))
        if contract != base.read(base.ROOT / 'plan.json')['target_scientific_configuration']:
            raise ValueError('repaired WSI differs from uniform batch4 contract')
        return row


def repair():
    preflight()
    ids = parallel.repair_ids()
    done = []
    def one(wsi, original):
        base.write(EVIDENCE / 'progress.json', dict(UTC=base.now(), phase='scientific_repair',
            wsi_id=wsi, original_completed=sum(x['wsi_id'] in ids for x in done),
            original_total=len(ids), additional_completed=sum(x['wsi_id'] not in ids for x in done)))
        row = complete_one(wsi, original)
        done.append(row)
        base.write(EVIDENCE / 'index.json', dict(UTC=base.now(), completed=len(done),
            original_completed=sum(x['wsi_id'] in ids for x in done), original_total=len(ids), results=done))
    for wsi in ids:
        one(wsi, True)
    # Only completed failure records are admitted; main still owns later WSIs.
    for wsi in base.read(base.ROOT / 'rerun_index.json')['failures']:
        one(wsi, False)
    base.write(EVIDENCE / 'repair_complete.json', dict(UTC=base.now(), passed=True,
        original_completed=len(ids), additional_completed=len(done) - len(ids),
        index_sha256=base.sha(EVIDENCE / 'index.json'), sources=bindings()))
    base.write(EVIDENCE / 'progress.json', dict(UTC=base.now(), phase='waiting_for_original_reruns',
        original_completed=len(ids), original_total=len(ids), additional_completed=len(done) - len(ids)))


def finalize():
    # One automatic continuation, exclusively after all 14 reruns have terminal
    # records and the old controller has stopped at its known failed child join.
    previous = base.read(base.ROOT / 'rerun_index.json')
    expected_ids = {x['wsi_id'] for x in base.read(base.ROOT / 'plan.json')['full_rerun_scope']}
    records = {x['wsi_id']: x for x in previous['results']}
    if (len(records) != 14 or set(records) != expected_ids
            or any(x['status'] not in ('complete', 'graph_failed') for x in records.values())
            or base.read(base.ROOT / 'progress.json')['phase'] != 'waiting_for_parallel_repair'):
        raise ValueError('old main did not reach the reviewed 14-WSI repair-join boundary')
    stopped = base.read(parallel.EVIDENCE / 'controller_finished.json')
    failed = base.read(parallel.EVIDENCE / 'controller_failure.json')
    if (stopped.get('success') is not False or 'parallel_scientific_repair' not in failed.get('error', '')
            or 'unregistered or duplicate WSI assets on the other storage root' not in failed.get('error', '')):
        raise ValueError('old main stopped for an unreviewed reason; no automatic continuation')
    with (base.ROOT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof = base.read(EVIDENCE / 'repair_complete.json')
        if proof.get('passed') is not True or proof['index_sha256'] != base.sha(EVIDENCE / 'index.json'):
            raise ValueError('recovered repair queue lacks a successful bound index')
        repaired = {x['wsi_id']: x for x in base.read(EVIDENCE / 'index.json')['results']}
        for wsi in previous['failures']:
            if wsi not in repaired:
                repaired[wsi] = complete_one(wsi, False)
        completed = []
        for wsi in expected_ids:
            completed.append(parallel.process(base.RecoveryContext.from_wsi(wsi), redetect=False))
        for wsi in parallel.repair_ids():
            repaired[wsi] = parallel.process(base.RecoveryContext.from_wsi(wsi), redetect=False)
        entry = helpers()
        value = entry['effective_index'](entry['inventory'](),
            base.read(base.ROOT / 'plan.json')['target_scientific_configuration'], completed, list(repaired.values()))
        base.write(base.ROOT / 'repair_index.json', dict(UTC=base.now(), completed=len(repaired),
            total=len(repaired), results=list(repaired.values())))
        base.write(base.ROOT / 'progress.json', dict(UTC=base.now(), phase='complete', WSIs=value['WSIs'],
            full_reruns=14, repaired_failures=len(repaired)))
        base.write(base.ROOT / 'complete.json', dict(UTC=base.now(), status='complete', passed=True,
            WSIs=356, effective_index_sha256=base.sha(base.ROOT / 'effective_wsi_index.json')))
        base.write(EVIDENCE / 'complete.json', dict(UTC=base.now(), passed=True, sources=bindings(),
            final_completion_sha256=base.sha(base.ROOT / 'complete.json')))


def run(mode):
    import psutil
    if mode not in ('repair', 'finalize') or os.sched_getaffinity(0) != {30} or os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('storage continuation requires CPU 30, no GPU and an explicit mode')
    initialize()
    with (EVIDENCE / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.write(EVIDENCE / (mode + '_started.json'), dict(UTC=base.now(), pid=os.getpid(),
            create_time=psutil.Process().create_time(), mode=mode, sources=bindings()))
        try:
            {'repair': repair, 'finalize': finalize}[mode]()
        except BaseException as error:
            base.write(EVIDENCE / (mode + '_failure.json'), dict(UTC=base.now(), error=repr(error),
                traceback=traceback.format_exc(), automatic_retry=False))
            raise
