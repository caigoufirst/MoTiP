"""One WSI in flight, fixed 356 order, verified checkpoints and bounded writers."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import textwrap

import psutil

from .context import DATA_ROOT, SOURCE_ROOT, digest
from .storage_context import TaskContext, admit_wsi
from .budget import NS, BoundedFile, StorageBudgetBlock, now
from .registry import register
from .setup import json_artifact
from .setup_efficient import freeze_wsi
from .failure_isolation import validate_failure_isolation, WSIGraphValidationFailure
from .lifecycle import (require_br_gate, checkpoint, publish_br, publish_wsi,
                        clean_verified_token_scratch, clean_verified_graph_scratch,
                        validate_completion, require_delivery, validate_cleanup)

BR = 'TCGA-BR-7703-01Z-00-DX1'
GPUS = ['GPU-d238aaab-92aa-eb26-0087-5d3c9df1f5a1',
        'GPU-a16d770d-d592-376a-4049-4a9ff40750e9',
        'GPU-10b9c9f9-3b7b-e9a7-7c2f-d5dccab682f1',
        'GPU-b36e1e80-a05e-2063-0658-7b84a35ba2f2']
OWNED_WORKERS = []
GPU_RESIDENTS = None
WSI_TIMER = None


def release_gpu_residents(abort=False):
    global GPU_RESIDENTS
    if GPU_RESIDENTS is not None:
        GPU_RESIDENTS.close(abort=abort)
        GPU_RESIDENTS = None


class WorkerFailure(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__('worker failed: ' + json.dumps(report))


def launch(ctx, label, code, cpu, gpu='', *, pass_fds=()):
    from ..v16_3p.runtime import PYTHON
    path = ctx.log_dir / 'stdout' / (ctx.wsi_id + '.' + label + '.' + str(time.time_ns()) + '.log')
    reservation = ctx.budget.acquire('stdout_' + label, 128_000_000)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = BoundedFile(path, 120_000_000)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, V16_3P_GPU_UUID=gpu,
               V16_3T_WSI=ctx.wsi_id, V16_3T_DATA_ROOT=str(ctx.data_root))
    tmp = ctx.scratch_dir / 'runtime'
    tmp.mkdir(parents=True, exist_ok=True)
    env['TMPDIR'] = str(tmp)
    process = subprocess.Popen(['python'], executable=str(PYTHON), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                               cwd=ctx.source_root, pass_fds=pass_fds)
    error_path = path.with_suffix('.error.json')
    guarded = ('try:\n' + textwrap.indent(code, '    ') + '\n'
               'except BaseException as _worker_error:\n'
               '    import json,traceback\n'
               '    from contextmotifsurv_v16.v16_3t.budget import atomic_json,now\n'
               '    atomic_json(' + repr(str(error_path)) + ', {"UTC":now(),"pid":os.getpid(),'
               '"wsi_id":' + repr(ctx.wsi_id) + ',"label":' + repr(label) + ','
               '"exception_type":type(_worker_error).__name__,"error":repr(_worker_error)})\n'
               '    raise\n')
    process.stdin.write(('import os,sys\nos.sched_setaffinity(0,[' + str(cpu) + '])\nsys.path.insert(0,"src")\n' + guarded).encode())
    process.stdin.close()
    OWNED_WORKERS.append({'pid': process.pid, 'create_time': psutil.Process(process.pid).create_time(),
                          'label': label, 'wsi_id': ctx.wsi_id, 'GPU_UUID': gpu, 'started_UTC': now()})
    errors = []
    def drain():
        try:
            while True:
                block = process.stdout.read(65536)
                if not block: break
                stream.write(block)
                stream.flush()
        except BaseException as exc:
            errors.append(repr(exc))
            process.terminate()
        finally:
            stream.close()
    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    return {'process': process, 'thread': thread, 'log': path, 'errors': errors,
            'reservation': reservation, 'label': label, 'create_time': psutil.Process(process.pid).create_time(),
            'error_path': error_path}


def finish_workers(ctx, workers):
    active = list(workers)
    reports = []
    try:
        while active:
            if GPU_RESIDENTS is not None:
                GPU_RESIDENTS.check()
            for job in list(active):
                rc = job['process'].poll()
                if rc is None: continue
                job['thread'].join(timeout=10)
                job['process'].stdout.close()
                ctx.budget.release(job['reservation'], 'complete' if rc == 0 else 'failed_retained')
                active.remove(job)
                report = {'label': job['label'], 'pid': job['process'].pid,
                          'returncode': rc, 'log': str(job['log']), 'stdout_errors': job['errors'], 'UTC': now()}
                if job['error_path'].exists():
                    structured = json.loads(job['error_path'].read_text())
                    if (structured['pid'] != job['process'].pid or structured['label'] != job['label']
                            or structured['wsi_id'] != ctx.wsi_id):
                        raise ValueError('worker exception record identity mismatch')
                    report['exception'] = structured
                reports.append(report)
                print(json.dumps(report), flush=True)
                if rc != 0 or job['errors']:
                    raise WorkerFailure(report)
            if active:
                time.sleep(1)
    finally:
        # Only this controller's exact child processes; no foreign jobs touched.
        for job in active:
            process = job['process']
            if process.poll() is None:
                try:
                    parent = psutil.Process(process.pid)
                    if parent.create_time() == job['create_time']:
                        children = parent.children(recursive=True)
                        for child in children: child.terminate()
                        process.terminate()
                        gone, alive = psutil.wait_procs(children, timeout=10)
                        for child in alive: child.kill()
                except psutil.NoSuchProcess:
                    pass
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=10)
            job['thread'].join(timeout=10)
            ctx.budget.release(job['reservation'], 'failed_retained')
    return reports


def run_cpu(ctx, task):
    if GPU_RESIDENTS is not None:
        GPU_RESIDENTS.check()
    if WSI_TIMER is None:
        return _run_cpu(ctx, task)
    with WSI_TIMER.phase('CPU_' + task):
        return _run_cpu(ctx, task)


def _run_cpu(ctx, task):
    code = ('from contextmotifsurv_v16.v16_3t.storage_context import TaskContext\n'
            'from contextmotifsurv_v16.v16_3t.efficiency_metrics import ProfiledContext\n'
            'from contextmotifsurv_v16.v16_3t.efficient_runtime import execute\n'
            f'ctx=ProfiledContext(TaskContext.from_wsi({ctx.wsi_id!r}))\n')
    if task == 'pipeline':
        code += 'from contextmotifsurv_v16.v16_3t.pipeline import run_compact_graph_pipeline\nexecute(ctx,"pipeline",lambda:run_compact_graph_pipeline(ctx,parallel_cpu=True))'
    elif task == 'verify':
        code += ('from contextmotifsurv_v16.v16_3t.verification_parallel import verify_wsi\n'
                 'from contextmotifsurv_v16.v16_3t.setup import json_artifact\n'
                 'def emit(name,value):\n'
                 '    json_artifact(ctx,ctx.result_dir/"verification"/(name+".json"),value)\n'
                 '    print(name,value.get("passed"),flush=True)\n'
                 'execute(ctx,"independent_verify",lambda:verify_wsi(ctx,emit))')
    elif task == 'atlas':
        code += 'from contextmotifsurv_v16.v16_3t.atlas_parallel import render_atlas\nexecute(ctx,"atlas",lambda:render_atlas(ctx))'
    elif task == 'verify_delivery':
        code += 'from contextmotifsurv_v16.v16_3t.verify_delivery import verify_wsi_delivery\nexecute(ctx,"verify_delivery",lambda:verify_wsi_delivery(ctx))'
    elif task == 'summary':
        code += ('from contextmotifsurv_v16.v16_3t.summary import summarize\n'
                 'from contextmotifsurv_v16.v16_3t.verify_summary import verify_summary\n'
                 'execute(ctx,"summary",lambda:(summarize(ctx),verify_summary(ctx)))')
    else:
        raise ValueError(task)
    return finish_workers(ctx, [launch(ctx, task, code, 5)])


def guard_inference_workers(ctx, new_processes):
    """Count this user's route Python processes before adding a complete pool.

    The controller lock prevents another T controller from admitting workers.
    Other route pools, including monitoring helpers, count toward the same 48.
    """
    if type(new_processes) is not int or not 0 <= new_processes <= 48:
        raise ValueError('invalid planned worker count')
    observed = []
    root = ctx.source_root.resolve()
    for process in psutil.process_iter():
        try:
            if process.uids().real != os.getuid():
                continue
            name, command = process.name(), process.cmdline()
            if 'python' not in name.lower() and not (command and 'python' in Path(command[0]).name.lower()):
                continue
            if not Path(process.cwd()).resolve().is_relative_to(root):
                continue
            observed.append({'pid': process.pid, 'create_time': process.create_time(),
                             'name': name, 'cmdline': command, 'affinity': process.cpu_affinity()})
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as exc:
            raise RuntimeError('cannot audit route worker capacity') from exc
    if len(observed) + new_processes > 48:
        raise RuntimeError('route worker limit exceeded: ' + str(len(observed) + new_processes))
    return {'UTC': now(), 'existing_route_python_processes': observed,
            'planned_additional_processes': new_processes, 'worker_limit': 48,
            'controller_counted': any(p['pid'] == os.getpid() for p in observed)}


def detection_worker_entry(ctx):
    """Preserve started WSI bindings; opt fresh WSIs into the reviewed runner."""
    from importlib import import_module
    overflow = getattr(ctx, 'bulk_root', ctx.data_root) != ctx.data_root
    recovery = import_module('.inference_parallel_recovery_v2', __package__)
    runners = {
        'parallel_runner_efficient.json': ('inference_parallel_efficient', False),
        'parallel_runner_spill_efficient.json': ('inference_parallel_spill_efficient', True),
        'parallel_runner_streaming.json': ('inference_parallel_streaming', False),
        'parallel_runner_spill_streaming.json': ('inference_parallel_spill_streaming', True),
        'parallel_runner_official.json': ('inference_parallel_official', False),
        'parallel_runner_spill_official.json': ('inference_parallel_spill_official', True),
        'parallel_runner.json': ('inference_parallel', False),
        'parallel_runner_spill.json': ('inference_parallel_spill', True),
        'parallel_runner_lean.json': ('inference_parallel_lean', False),
        'parallel_runner_spill_lean.json': ('inference_parallel_spill_lean', True),
        'parallel_runner_batch4.json': ('inference_parallel_batch4', False),
        'parallel_runner_spill_batch4.json': ('inference_parallel_spill_batch4', True),
    }
    markers = [name for name in runners
               if (ctx.manifest_dir / name).exists()
               or (ctx.manifest_dir / name).is_symlink()]
    recovery_bound = any(path.exists() or path.is_symlink()
                         for path in ctx.manifest_dir.glob('parallel_runner_recovery*'))
    if len(markers) > 1:
        raise ValueError('multiple inference runner bindings must not be merged')
    intents = ctx.manifest_dir / 'parallel_verified_tiles'
    if markers:
        module_name, bound_overflow = runners[markers[0]]
        if bound_overflow != overflow:
            raise ValueError('existing runner cannot be moved to another disk')
        runner = import_module('.' + module_name, __package__)
        runner.require_parallel_runner(ctx)  # Invalid identity must never fall back.
        selected_module = recovery.select_worker_module(ctx, module_name)
        if selected_module != module_name:
            module_name = selected_module
            runner = recovery
    else:
        recovery.select_worker_module(ctx, None)
        if intents.exists() and any(intents.iterdir()):
            raise ValueError('parallel tile intents exist without their frozen runner')
        previous = [ctx.result_dir / 'compact/raw', ctx.scratch_dir / 'raw_tokens',
                    ctx.scratch_dir / 'failures']
        started = (ctx.result_dir / 'first_tile_replay.json').exists() or any(
            p.exists() and any(p.iterdir()) for p in previous)
        if started and overflow:
            raise ValueError('overflow tile evidence requires its frozen runner')
        config = json.loads((ctx.manifest_dir/'inference_config.json').read_text())
        batch = config['batch']
        if config.get('execution_policy') not in (None, 'official_cellvit_cupy_batch4_two_cohorts_v1'):
            raise ValueError('unknown inference execution policy must not fall back')
        official = config.get('execution_policy') == 'official_cellvit_cupy_batch4_two_cohorts_v1'
        from .streaming_commit import POLICY as COMMIT_POLICY
        from .efficient_commit import POLICY as EFFICIENT_COMMIT_POLICY
        if config.get('commit_policy') not in (None, COMMIT_POLICY, EFFICIENT_COMMIT_POLICY):
            raise ValueError('unknown commit policy must not fall back')
        streaming = config.get('commit_policy') == COMMIT_POLICY
        efficient = config.get('commit_policy') == EFFICIENT_COMMIT_POLICY
        if (streaming or efficient) and (not official or batch != 4):
            raise ValueError('streaming commit requires the frozen official batch4 policy')
        if batch not in (1,4) or (started and batch != 1):
            raise ValueError('batch4 evidence requires its explicit unchanged runner')
        module_name = (('inference_parallel_spill_efficient' if overflow else 'inference_parallel_efficient') if efficient and not started else
                       ('inference_parallel_spill_streaming' if overflow else 'inference_parallel_streaming') if streaming and not started else
                       ('inference_parallel_spill_official' if overflow else 'inference_parallel_official') if official and not started else
                       'inference' if started else
                       ('inference_parallel_spill_batch4' if overflow else 'inference_parallel_batch4') if batch == 4 else
                       ('inference_parallel_spill_lean' if overflow else 'inference_parallel_lean'))
        runner = None if started else import_module('.' + module_name, __package__)
    parallel = runner is not None
    additional = 12 if parallel else 8
    admission = guard_inference_workers(ctx, additional)
    if parallel and not markers:
        runner.freeze_parallel_runner(ctx)
    json_artifact(ctx, ctx.provenance_dir / 'worker_admission' / ctx.wsi_id /
                  (str(time.time_ns()) + '.json'), {**admission, 'parallel_runner': module_name if parallel else False,
                  'recovery_amendment': recovery_bound,
                  'one_WSI_in_flight': True, 'per_process_affinity_cpus': 1,
                  'library_threads': 1, 'per_PID_CPU_percent_strictly_below': 200})
    return module_name, 'gpu_worker_parallel' if parallel else 'gpu_worker', additional


def require_resume_boundary_audit(ledger):
    """Require the exact fresh audit returned by controller startup.

    The terminal fast path trusts completed/failed inventories only after the
    allocator has re-observed every immutable root and reconciled cached/full
    usage while no writer reservation exists.  A saved ledger read is not a
    substitute for this call-local return value.
    """
    if not isinstance(ledger, dict) or ledger.get('reservations') != {}:
        raise ValueError('resume boundary audit must return a quiescent ledger')
    events = [row for row in ledger.get('history', [])
              if row.get('event') == 'full_WSI_boundary_audit'
              and row.get('wsi_id') == 'controller_resume']
    if not events:
        raise ValueError('fresh controller-resume boundary audit is missing')
    event = events[-1]
    sealed = ledger.get('sealed_wsi_inventory', {})
    failed = ledger.get('failed_result_inventory', {})
    if (event.get('sealed_roots') != len(sealed)
            or event.get('failed_result_roots', len(failed)) != len(failed)):
        raise ValueError('resume boundary audit inventory counts differ')
    return event


def resume_terminal_state(ctx, ledger):
    """Classify one previously terminal WSI from a fresh audited inventory.

    This is deliberately narrower than ``process_wsi``.  It never turns file
    existence into completion: a complete skip needs the immutable seal,
    current measured checkpoint, closure identity, and fresh hashes of the four
    small closure gates.  A failed skip needs the separately inventoried failed
    root and the unchanged independent failure-isolation validator.

    ``None`` means the original processing/repair path must run.
    """
    require_resume_boundary_audit(ledger)
    root = str(ctx.result_dir)
    seals = ledger.get('sealed_wsi_inventory', {})
    failed_roots = ledger.get('failed_result_inventory', {})
    sealed, failed = seals.get(root), failed_roots.get(root)
    if sealed is not None and failed is not None:
        raise ValueError('one WSI cannot be both complete-sealed and failed-inventoried')

    checkpoint_path = ctx.manifest_dir / 'checkpoint.json'
    if sealed is not None:
        if not checkpoint_path.is_file() or checkpoint_path.is_symlink():
            return None
        checkpoint_value = json.loads(checkpoint_path.read_text())
        if checkpoint_value.get('wsi_id') != ctx.wsi_id:
            raise ValueError('sealed WSI checkpoint identity changed')
        if (checkpoint_value.get('status') != 'complete'
                or checkpoint_value.get('formal_Q') != 'measured'):
            return None

        closure_path = ctx.manifest_dir / 'delivery_closure.json'
        if not closure_path.is_file() or closure_path.is_symlink():
            raise ValueError('sealed WSI lacks its canonical delivery closure')
        closure_sha = digest(closure_path)
        if (sealed.get('closure_receipt') != str(closure_path)
                or sealed.get('closure_receipt_sha256') != closure_sha):
            raise ValueError('sealed inventory no longer binds the delivery closure')
        closure = json.loads(closure_path.read_text())
        if (closure.get('schema') != 'v16_3t_wsi_seal_closure.1'
                or closure.get('status') != 'complete'
                or closure.get('wsi_id') != ctx.wsi_id):
            raise ValueError('invalid sealed WSI closure identity')
        paths = {
            'complete_sha256': ctx.result_dir / 'complete.json',
            'metadata_sha256': ctx.result_dir / 'compact/metadata.json',
            'atlas_complete_sha256': ctx.result_dir / 'atlas/complete.json',
            'delivery_complete_sha256': ctx.result_dir / 'verification/delivery_complete.json',
        }
        for key, path in paths.items():
            if path.is_symlink() or not path.is_file() or closure.get(key) != digest(path):
                raise ValueError('sealed WSI small closure gate changed: ' + key)
        complete = json.loads(paths['complete_sha256'].read_text())
        atlas = json.loads(paths['atlas_complete_sha256'].read_text())
        delivery = json.loads(paths['delivery_complete_sha256'].read_text())
        if (complete.get('status') != 'complete' or complete.get('wsi_id') != ctx.wsi_id
                or complete.get('patient_id') != ctx.patient_id
                or bool(complete.get('reused_BR')) != bool(closure.get('reused_BR'))
                or complete.get('metadata_sha256') != closure['metadata_sha256']):
            raise ValueError('sealed WSI completion gate changed')
        if atlas.get('status') != 'complete' or atlas.get('wsi_id') != ctx.wsi_id:
            raise ValueError('sealed WSI atlas gate changed')
        if (delivery.get('passed') is not True or delivery.get('wsi_id') != ctx.wsi_id
                or delivery.get('metadata_sha256') != closure['metadata_sha256']
                or delivery.get('atlas_complete_sha256') != closure['atlas_complete_sha256']):
            raise ValueError('sealed WSI delivery gate changed')
        independent = closure.get('independent_closure', {})
        if (independent.get('fully_delivered') is not True
                or any(independent.get(key) is not True
                       for key in ('atlas_complete', 'delivery_complete', 'cleanup_complete'))):
            raise ValueError('sealed WSI closure is not computationally complete')
        if not complete.get('reused_BR'):
            for kind in ('token', 'graph'):
                path = ctx.manifest_dir / (kind + '_cleanup_receipt.json')
                if (path.is_symlink() or not path.is_file()
                        or closure.get(kind + '_cleanup_receipt_sha256') != digest(path)
                        or json.loads(path.read_text()).get('status') != 'complete'):
                    raise ValueError('sealed WSI cleanup gate changed: ' + kind)
        return {'kind': 'complete', 'wsi_id': ctx.wsi_id, 'value': complete,
                'closure_sha256': closure_sha, 'checkpoint_sha256': digest(checkpoint_path),
                'seal_stat_digest': sealed.get('stat_digest')}

    if failed is None:
        return None
    if (failed.get('schema') != 'v16_3t_failed_result_inventory.1'
            or failed.get('status') != 'graph_failed'
            or failed.get('formal_Q', 'missing') is not None
            or failed.get('scientific_complete') is not False
            or failed.get('wsi_id') != ctx.wsi_id):
        raise ValueError('invalid failed-result inventory entry during resume')
    isolated = validate_failure_isolation(ctx)
    if isolated is None:
        raise ValueError('failed-result inventory lacks canonical isolation evidence')
    isolation_path = ctx.manifest_dir / 'failure_isolation.json'
    reference = failed.get('references', {}).get('failure_isolation', {})
    if (reference.get('path') != str(isolation_path)
            or reference.get('sha256') != digest(isolation_path)):
        raise ValueError('failed-result inventory no longer binds failure isolation')
    return {'kind': 'graph_failed', 'wsi_id': ctx.wsi_id, 'record': isolated,
            'checkpoint_sha256': digest(checkpoint_path),
            'failed_stat_digest': failed.get('stat_digest')}


def resume_terminal_prefix(contexts, ledger):
    """Consume only the fixed-order terminal prefix; leave first active unchanged."""
    receipts, failures, skipped = [], [], []
    first_nonterminal = None
    for ctx in contexts:
        state = resume_terminal_state(ctx, ledger)
        if state is None:
            first_nonterminal = ctx.wsi_id
            break
        if state['kind'] == 'complete':
            receipts.append({'wsi_id': ctx.wsi_id, 'status': state['value']['status']})
        else:
            record = {**state['record'], 'resume_existing_terminal': True,
                      'error': 'previously independently diagnosed strict Delaunay failure: ' + ctx.wsi_id}
            failures.append(record)
        skipped.append({key: state.get(key) for key in
                        ('kind', 'wsi_id', 'closure_sha256', 'checkpoint_sha256',
                         'seal_stat_digest', 'failed_stat_digest') if state.get(key) is not None})
    return {'consumed': len(skipped), 'receipts': receipts, 'failures': failures,
            'skipped': skipped, 'first_nonterminal_wsi': first_nonterminal}


def process_wsi(ctx):
    global GPU_RESIDENTS
    from .verification import verify_tile_coverage
    complete_path = ctx.result_dir / 'complete.json'
    if complete_path.exists():
        complete = validate_completion(ctx, verify_fragments=True)
        if not (ctx.result_dir / 'atlas/complete.json').exists():
            run_cpu(ctx, 'atlas')
        if not (ctx.result_dir / 'verification/delivery_complete.json').exists():
            run_cpu(ctx, 'verify_delivery')
        require_delivery(ctx)
        if not complete.get('reused_BR') and not (ctx.manifest_dir / 'token_cleanup_receipt.json').exists():
            clean_verified_token_scratch(ctx)
        if not complete.get('reused_BR') and not (ctx.manifest_dir / 'graph_cleanup_receipt.json').exists():
            clean_verified_graph_scratch(ctx)
        validate_cleanup(ctx)
        checkpoint(ctx, status='complete', formal_Q='measured')
        return complete
    cfg = freeze_wsi(ctx, GPUS)
    if cfg['T_inference_implementation_sha256'] != digest(Path(__file__).with_name('inference.py')):
        raise ValueError('inference implementation changed after freeze')
    coverage = verify_tile_coverage(ctx)
    if not coverage['passed']:
        raise ValueError('real D coverage failed')
    json_artifact(ctx, ctx.result_dir / 'verification/coverage.json', coverage)
    # Previous WSI's original GPU PIDs remain resident through all CPU work
    # and next-WSI admission. Hand off only immediately before new inference.
    release_gpu_residents()
    worker_module, worker_function, _ = detection_worker_entry(ctx)
    checkpoint(ctx, status='detection_running', detection='running')
    from .gpu_residency import ResidentGroup
    GPU_RESIDENTS = ResidentGroup(ctx, launch)
    GPU_RESIDENTS.start(cfg, worker_module, worker_function)
    if WSI_TIMER is None:
        GPU_RESIDENTS.wait_detected()
    else:
        with WSI_TIMER.phase('detection_workers'):
            identities = GPU_RESIDENTS.wait_detected()
        WSI_TIMER.value['detection_workers'] = identities
    checkpoint(ctx, status='graph_pipeline_running', detection='complete', dedup='running')
    run_cpu(ctx, 'pipeline')
    checkpoint(ctx, status='independent_verification_running', dedup='complete', graph='complete', instances='complete')
    run_cpu(ctx, 'verify')
    value = publish_wsi(ctx, ctx.result_dir / 'verification/wsi_complete.json')
    run_cpu(ctx, 'atlas')
    run_cpu(ctx, 'verify_delivery')
    clean_verified_token_scratch(ctx)
    clean_verified_graph_scratch(ctx)
    validate_cleanup(ctx)
    return value


def close_wsi(ctx):
    """Make an independently checked, external immutable-results closure."""
    if GPU_RESIDENTS is not None:
        GPU_RESIDENTS.check()
    complete = validate_completion(ctx, verify_fragments=True)
    closure = validate_cleanup(ctx)
    value = {'schema': 'v16_3t_wsi_seal_closure.1', 'status': 'complete', 'UTC': now(),
             'wsi_id': ctx.wsi_id, 'reused_BR': bool(complete.get('reused_BR')),
             'complete_sha256': digest(ctx.result_dir / 'complete.json'),
             'metadata_sha256': digest(ctx.result_dir / 'compact/metadata.json'),
             'atlas_complete_sha256': digest(ctx.result_dir / 'atlas/complete.json'),
             'delivery_complete_sha256': digest(ctx.result_dir / 'verification/delivery_complete.json'),
             'independent_closure': closure}
    if not complete.get('reused_BR'):
        for kind in ('token', 'graph'):
            value[kind + '_cleanup_receipt_sha256'] = digest(ctx.manifest_dir / (kind + '_cleanup_receipt.json'))
    path = ctx.manifest_dir / 'delivery_closure.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if {k: v for k, v in value.items() if k != 'UTC'} != {k: v for k, v in previous.items() if k != 'UTC'}:
            raise ValueError('previous WSI closure changed')
    else:
        json_artifact(ctx, path, value)
    budget = ctx.budget
    # Policy activation is an explicit quiescent engineering cutover, never an
    # automatic switch while older workers use another accounting protocol.
    if hasattr(budget, 'seal_policy_enabled') and budget.seal_policy_enabled():
        if budget.sealed_wsi(ctx.result_dir) is None:
            budget.seal_completed_wsi(ctx.result_dir, path)
    if hasattr(budget, 'full_audit_wsi_boundary'):
        budget.full_audit_wsi_boundary(ctx.wsi_id)
    run_cpu(ctx, 'summary')
    from .delivery import generate_progress
    print(json.dumps(generate_progress(ctx)), flush=True)
    return value


def stop_audit(ctx):
    """Observe only this controller's tracked children and descendants."""
    release_gpu_residents(abort=True)
    observed, live = [], []
    for item in OWNED_WORKERS:
        entry = dict(item)
        try:
            process = psutil.Process(item['pid'])
            same = process.create_time() == item['create_time']
            entry.update(same_process_alive=same, current_status=process.status() if same else 'PID_reused')
            if same:
                live.append(entry)
        except psutil.NoSuchProcess:
            entry['same_process_alive'] = False
        observed.append(entry)
    descendants = [{'pid': p.pid, 'create_time': p.create_time(), 'name': p.name(), 'cmdline': p.cmdline()}
                   for p in psutil.Process().children(recursive=True)]
    if descendants:
        live.extend(descendants)
    value = {'schema': 'v16_3t_controller_owned_stop_audit.1', 'UTC': now(),
             'passed': not live, 'own_workers_stopped': not live,
             'controller_pid': os.getpid(), 'controller_create_time': psutil.Process().create_time(),
             'controller_alive_during_publication': True,
             'tracked_workers': observed, 'live_owned_worker_processes': live,
             'foreign_processes_signaled': False}
    path = ctx.provenance_dir / 'process_stop' / ('controller_' + str(time.time_ns()) + '.json')
    json_artifact(ctx, path, value)
    if live:
        raise RuntimeError('controller has live owned workers at terminal publication')
    return path


def archive_previous_failure_stop(ctx):
    """Keep the prior terminal failure before an explicitly requested resume."""
    source = ctx.results_dir / 'stop_receipt.json'
    if not source.exists():
        return
    value = json.loads(source.read_text())
    if value.get('status') == 'complete' or value.get('objective_complete') is True:
        raise ValueError('fixed task already complete; no automatic new production')
    if source.is_symlink():
        raise ValueError('unexpected terminal receipt symlink')
    directory = ctx.provenance_dir / 'resumed_failure_stops' / str(time.time_ns())
    destination = directory / 'stop_receipt.json'
    with ctx.budget.reserve(str(destination), source.stat().st_size + 65536):
        directory.mkdir(parents=True, exist_ok=False)
        expected = digest(source)
        source.replace(destination)
        if digest(destination) != expected:
            raise ValueError('archived failure receipt changed')
    json_artifact(ctx, directory / 'resume.json', {'UTC': now(), 'prior_stop_sha256': expected,
        'prior_status': value.get('status'), 'same_authorized_work_order': True,
        'existing_WSI_scientific_parameters_changed': False,
        'fresh_WSIs_use_explicit_official_CuPy_version': True, 'prior_failure_evidence_retained': True})


def run():
    try:
        return _run()
    finally:
        release_gpu_residents(abort=True)


def _run():
    global WSI_TIMER
    from ..v16_3p.runtime import configure
    limits = configure()
    ctx = TaskContext.from_wsi(BR)
    register(ctx.data_root, ctx.source_root)
    lock_path = ctx.data_root / 'manifests' / NS / 'controller.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx.budget.reconcile_dead_reservations()
        archive_previous_failure_stop(ctx)
        resume_ledger = ctx.budget.full_audit_wsi_boundary('controller_resume')
        resume_audit = require_resume_boundary_audit(resume_ledger)
        require_br_gate(ctx)
        br_terminal = resume_terminal_state(ctx, resume_ledger)
        if br_terminal is None:
            publish_br(ctx)
            process_wsi(ctx)
            close_wsi(ctx)
            br_skipped = False
        elif br_terminal['kind'] == 'complete':
            br_skipped = True
        else:
            raise ValueError('BR cannot resume as an isolated graph failure')
        frozen = json.loads((ctx.data_root / 'manifests' / NS / 'frozen_inputs.json').read_text())
        started = now()
        order = frozen['production_order'][1:]
        prefix = resume_terminal_prefix((TaskContext.from_wsi(wsi_id) for wsi_id in order), resume_ledger)
        receipts = list(prefix['receipts'])
        failures = list(prefix['failures'])
        remaining = order[prefix['consumed']:]
        json_artifact(ctx, ctx.provenance_dir / 'controller_resume' / (str(time.time_ns()) + '.json'), {
            'schema': 'v16_3t_controller_terminal_prefix_resume.1', 'UTC': now(),
            'status': 'complete', 'boundary_audit': resume_audit,
            'BR_terminal_skip': br_skipped, 'terminal_prefix': prefix['skipped'],
            'terminal_prefix_count': prefix['consumed'],
            'first_nonterminal_wsi': prefix['first_nonterminal_wsi'],
            'original_processing_path_retained_from_first_nonterminal': True,
            'scientific_rules_changed': False, 'summary_republished_for_unchanged_prefix': False})
        for wsi_id in remaining:
            task = TaskContext.from_wsi(wsi_id)
            from .wsi_timing import WSITiming
            WSI_TIMER = WSITiming(task)
            json_artifact(ctx, ctx.results_dir / 'controller_checkpoint.json', {
                'status': 'running', 'started_UTC': started, 'UTC': now(), 'pid': os.getpid(),
                'create_time': psutil.Process().create_time(), 'current_wsi': wsi_id,
                'completed_new_WSIs': len(receipts), 'failed_new_WSIs': len(failures),
                'one_WSI_in_flight': True, 'production_order': frozen['production_order']})
            print(json.dumps({'stage': 'start_wsi', 'wsi_id': wsi_id,
                              'development_order': task.task['development_order'], 'UTC': now()}), flush=True)
            try:
                task = admit_wsi(task)
                isolated = validate_failure_isolation(task)
                if isolated is not None:
                    raise WSIGraphValidationFailure(isolated)
                value = process_wsi(task)
                with WSI_TIMER.phase('closure_seal_and_summary'):
                    close_wsi(task)
                WSI_TIMER.finish('complete')
                WSI_TIMER = None
                receipts.append({'wsi_id': wsi_id, 'status': value['status']})
            except WSIGraphValidationFailure as exc:
                WSI_TIMER.finish('graph_failed', str(exc))
                WSI_TIMER = None
                record = {**exc.record, 'UTC': now(), 'error': str(exc)}
                failures.append(record)
                stage_state = ({'graph': 'not_complete', 'instances': 'not_run',
                                'graph_filtering': 'not_run', 'partial_Q': 'not_run',
                                'graph_validation': 'strict_empty_circle_failed_before_edge_filter'}
                               if record.get('failure_stage') == 'early_triangulation_before_edge_filter'
                               else {'graph_validation': 'strict_empty_circle_failed'})
                checkpoint(task, status='graph_failed', formal_Q=None,
                           independent_verification='failed', failure=record,
                           retained_for_diagnosis=True, **stage_state)
                json_artifact(task, task.manifest_dir / 'failures' / ('failure_' + str(time.time_ns()) + '.json'), record)
                run_cpu(ctx, 'summary')
                from .delivery import generate_progress
                print(json.dumps(generate_progress(ctx)), flush=True)
                print(json.dumps({'stage': 'isolated_WSI_failure_continue_fixed_order',
                                  'wsi_id': wsi_id, 'formal_Q': None, 'UTC': now()}), flush=True)
                continue
            except BaseException as exc:
                release_gpu_residents(abort=True)
                if WSI_TIMER is not None:
                    WSI_TIMER.finish('failed', repr(exc))
                    WSI_TIMER = None
                error = repr(exc)
                worker_exception = exc.report.get('exception', {}) if isinstance(exc, WorkerFailure) else {}
                reason = ('storage_budget_block' if isinstance(exc, StorageBudgetBlock)
                          or worker_exception.get('exception_type') == 'StorageBudgetBlock' else 'engineering_failure')
                # A first-tile feature replay discrepancy prevents further expansion.
                failure_reports = list((task.log_dir / 'inference' / task.wsi_id).glob('*/receipt.json'))
                if any('token_replay_mismatch' in p.read_text() for p in failure_reports):
                    reason = 'token_replay_mismatch'
                record = {'wsi_id': wsi_id, 'status': reason, 'error': error, 'traceback': traceback.format_exc(), 'UTC': now()}
                failures.append(record)
                checkpoint(task, status=reason, formal_Q=None, failure=record)
                json_artifact(task, task.manifest_dir / 'failures' / ('failure_' + str(time.time_ns()) + '.json'), record)
                # Actual capacity/replay failures are work-order stop branches.
                # A shared implementation failure also needs same-config repair
                # before expanding; it is never silently labeled a patient failure.
                json_artifact(ctx, ctx.results_dir / 'controller_checkpoint.json', {
                    'status': reason, 'started_UTC': started, 'UTC': now(), 'current_wsi': wsi_id,
                    'completed_new_WSIs': len(receipts), 'failures': failures,
                    'same_task_resume': 'bash scripts/run_python_v16_3p.sh < scripts/v16_3t_run.py'})
                # Refresh truthful status and preserve a terminal failure receipt.
                # If reporting itself fails, retain that error without hiding the
                # original worker failure or claiming shutdown was verified.
                try:
                    run_cpu(ctx, 'summary')
                    from .delivery import finalize
                    finalize(ctx, reason, reason=error, stop_audit_factory=lambda: stop_audit(ctx))
                except Exception as publication_error:
                    print(json.dumps({'failure_publication_error': repr(publication_error),
                                      'original_failure': record}), flush=True)
                raise
        json_artifact(ctx, ctx.results_dir / 'controller_checkpoint.json', {
            'status': 'fixed_scope_processed_with_failures' if failures else 'all_computation_complete_delivery_pending', 'UTC': now(),
            'completed_new_WSIs': len(receipts), 'failures': failures})
        run_cpu(ctx, 'summary')
        from .delivery import finalize
        final_status = 'engineering_failure' if failures else 'complete'
        final_reason = 'fixed scope processed; diagnosed WSI graph failures remain formal_Q=null' if failures else None
        final = finalize(ctx, final_status, reason=final_reason, stop_audit_factory=lambda: stop_audit(ctx))
        json_artifact(ctx, ctx.results_dir / 'controller_checkpoint.json', {
            'status': 'fixed_scope_processed_with_failures' if failures else 'complete',
            'UTC': now(), 'completed_new_WSIs': len(receipts), 'failures': failures,
            'stop_receipt': str(ctx.results_dir / 'stop_receipt.json'),
            'controller_final_exit_audit_pending': True})
    return receipts
