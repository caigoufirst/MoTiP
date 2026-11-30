"""Concurrent disjoint rerun/repair queues with bounded CPU partitions.

Only scheduling changes. All numerical work uses the already bound recovery
and resident implementations. Original scientific outputs remain read-only.
"""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os
import runpy
import subprocess
import time

from . import recovery_resident_20261002 as resident
base = resident.base
EVIDENCE = base.ROOT / 'parallel_repair'
CPUS = {'main': set(range(6, 30)), 'repair': set(range(54, 70))}
LIMITS = {'main': 24, 'repair': 16}
_ROLE = None
_LOCKED = set()
_LOCK_FDS = {}


def bindings():
    paths = [Path(__file__), base.ROUTE / 'scripts/v16_3t_uniform_batch4_run_20261002.py']
    paths += [Path(__file__).with_name(name + '.py') for name in
              ('cpu_pool', 'graph_parallel', 'instances_parallel', 'execution_policy')]
    return {**resident.bindings(), **{str(p): base.sha(p) for p in paths}}


def repair_ids():
    plan = base.read(base.ROOT / 'plan.json')
    reruns = {r['wsi_id'] for r in plan['full_rerun_scope']}
    ids = [r['wsi_id'] for r in plan['failures'] if r['wsi_id'] not in reruns]
    if len(ids) != 9 or len(set(ids)) != 9 or set(ids) & reruns:
        raise ValueError('parallel repair requires nine disjoint original batch4 failures')
    return ids


def install(expected, role):
    global _ROLE
    if bindings() != expected or role not in LIMITS:
        raise ValueError('parallel recovery source/role binding changed')
    if _ROLE is not None:
        if _ROLE != role:
            raise ValueError('a process cannot change its recovery queue')
        return
    resident.install(resident.bindings())
    from . import cpu_pool, graph_parallel, instances_parallel, execution_policy
    host_cpus = graph_parallel._allowed_cpus()
    if not set(range(70)).issubset(host_cpus):
        raise ValueError('reviewed CPU partitions are not available')
    for module in (cpu_pool, graph_parallel, instances_parallel):
        module._allowed_cpus = lambda: set(CPUS[role])
    # The original validator counts ALL task processes. Its affinity bound is
    # the host allowance; each queue's worker placement is restricted above.
    original_validate = execution_policy.validate_worker_pools
    def validate(sizes, affinity_count):
        if affinity_count == len(CPUS[role]):
            affinity_count = len(host_cpus)
        return original_validate(sizes, affinity_count)
    execution_policy.validate_worker_pools = validate
    for module, name in ((cpu_pool, 'parallel_map'), (graph_parallel, 'compute_pending_edge_shards'),
                         (instances_parallel, 'compute_pending_instance_shards')):
        original = getattr(module, name)
        def limited(*args, _original=original, **kwargs):
            kwargs['maximum_workers'] = min(kwargs.get('maximum_workers', 46), LIMITS[role])
            return _original(*args, **kwargs)
        setattr(module, name, limited)
    if role == 'repair':
        from . import controller, controller_resident
        for module in (controller, controller_resident):
            original = module.launch
            def launch(ctx, label, code, cpu, gpu='', _original=original, **kwargs):
                if gpu:
                    raise ValueError('parallel repair is CPU-only')
                return _original(ctx, label, code, 31 if cpu == 5 else cpu, gpu, **kwargs)
            module.launch = launch
    os.environ['V16_3T_RECOVERY_QUEUE'] = role
    from ..v16_3p.runtime import PYTHON
    original_popen = subprocess.Popen
    class ParallelPopen(original_popen):
        def __init__(self, args, *a, **kw):
            selected = args == ['python'] and kw.get('executable') == str(PYTHON)
            child_role = kw.get('env', os.environ).get('V16_3T_RECOVERY_QUEUE', role)
            if selected:
                kw['pass_fds'] = tuple(sorted(set(kw.get('pass_fds', ())) | set(_LOCK_FDS.values())))
            super().__init__(args, *a, **kw)
            if selected:
                prefix = ('from contextmotifsurv_v16.v16_3t.recovery_parallel_20261002 import install as _parallel_install\n'
                          f'_parallel_install({expected!r}, {child_role!r})\n')
                try:
                    self.stdin.write(prefix if kw.get('text') else prefix.encode())
                    self.stdin.flush()
                except BaseException:
                    self.terminate(); self.wait(timeout=10)
                    raise
    subprocess.Popen = ParallelPopen
    _ROLE = role


@contextmanager
def wsi_lock(wsi):
    if wsi in _LOCKED:
        yield
        return
    directory = EVIDENCE / 'locks'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (wsi + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _LOCKED.add(wsi)
        _LOCK_FDS[wsi] = lock.fileno()
        try:
            yield
        finally:
            _LOCKED.remove(wsi)
            del _LOCK_FDS[wsi]


def process(ctx, redetect=True):
    from .lifecycle import validate_completion, validate_cleanup
    with wsi_lock(ctx.wsi_id):
        path = ctx.manifest_dir / 'checkpoint.json'
        if path.exists() and base.read(path).get('batch4_recovery') == 'fully_verified':
            validate_completion(ctx, verify_fragments=True)
            validate_cleanup(ctx)
            archive = base.read(ctx.result_dir / 'cell_features/token1280_bounded_fp16_v1/complete.json')
            if archive.get('passed') is not True or archive.get('dimensions') != 1280:
                raise ValueError('completed repair lacks verified full features')
            return resident.completed_record(ctx)
        return resident.process(ctx, redetect=redetect)


def repair_main():
    import psutil
    import traceback
    if _ROLE != 'repair' or os.environ.get('CUDA_VISIBLE_DEVICES') or os.sched_getaffinity(0) != {30}:
        raise ValueError('repair coordinator requires CPU 30 and no GPU')
    ids = repair_ids()
    entry = runpy.run_path(str(base.ROUTE / 'scripts/v16_3t_uniform_batch4_run_20261002.py'), run_name='parallel_helpers')
    contract = entry['contract']
    target = base.read(base.ROOT / 'plan.json')['target_scientific_configuration']
    done = []
    base.write(EVIDENCE / 'started.json', dict(UTC=base.now(), pid=os.getpid(),
        create_time=psutil.Process().create_time(), sources=bindings(), repair_ids=ids,
        maximum_compute_workers=16, task_Python_limit=48, GPU_required=False))
    try:
        for wsi in ids:
            ctx = base.RecoveryContext.from_wsi(wsi)
            with wsi_lock(wsi):
                def progress(stage):
                    base.write(EVIDENCE / 'progress.json', dict(UTC=base.now(), wsi_id=wsi,
                        phase=stage, completed=len(done), total=len(ids)))
                progress('copy_retained_batch4_inputs')
                if not (ctx.result_dir / 'topology_repair.json').exists():
                    base.copy_failed_batch4(ctx)
                    progress('exact_topology_repair')
                    base.repair_triangulation(ctx, base.original_paths(wsi)[1] / 'compact/graph')
                if contract(base.read(ctx.manifest_dir / 'inference_config.json')) != target:
                    raise ValueError('repair configuration differs from common batch4 contract')
                progress('graph_Q_features_and_independent_validation')
                row = process(ctx, redetect=False)
                done.append(row)
                base.write(EVIDENCE / 'index.json', dict(UTC=base.now(), completed=len(done), total=len(ids), results=done))
                progress('WSI_complete')
        base.write(EVIDENCE / 'complete.json', dict(UTC=base.now(), passed=True, completed=len(done),
            index_sha256=base.sha(EVIDENCE / 'index.json'), source_bindings=bindings()))
    except BaseException as error:
        base.write(EVIDENCE / 'failure.json', dict(UTC=base.now(), error=repr(error), traceback=traceback.format_exc()))
        raise


def abort_job(job):
    import psutil
    try:
        parent = psutil.Process(job['process'].pid)
        if parent.create_time() != job['create_time']:
            raise ValueError('repair child identity changed')
        owned = parent.children(recursive=True) + [parent]
        for child in owned:
            try: child.terminate()
            except psutil.NoSuchProcess: pass
        _, alive = psutil.wait_procs(owned, timeout=10)
        for child in alive:
            child.kill()
        psutil.wait_procs(alive, timeout=10)
    except psutil.NoSuchProcess:
        pass


def run():
    """Run the unchanged rerun loop; join repairs before its automatic repair loop."""
    from . import controller_resident as controller
    resident.install_controller()
    base.process = process
    entry = runpy.run_path(str(base.ROUTE / 'scripts/v16_3t_uniform_batch4_run_20261002.py'), run_name='parallel_main')
    main = entry['main']
    original_progress = entry['progress']
    ctx = base.RecoveryContext.from_wsi(repair_ids()[0])
    job = None
    joined = False
    def progress(phase, **values):
        nonlocal job, joined
        if phase == 'uniform_batch4_rerun' and job is None:
            os.environ['V16_3T_RECOVERY_QUEUE'] = 'repair'
            try:
                import psutil
                code = ('from contextmotifsurv_v16.v16_3t.gpu_residency import protect_parent\n'
                        f'protect_parent({os.getpid()}, {psutil.Process().create_time()!r})\n'
                        'from contextmotifsurv_v16.v16_3t.recovery_parallel_20261002 import repair_main\nrepair_main()\n')
                job = controller.launch(ctx, 'parallel_scientific_repair', code, 30)
            finally:
                os.environ['V16_3T_RECOVERY_QUEUE'] = 'main'
        if phase == 'exact_scientific_repair' and not joined:
            original_progress('waiting_for_parallel_repair', **values)
            try:
                controller.finish_workers(ctx, [job])
            finally:
                joined = True
            complete = base.read(EVIDENCE / 'complete.json')
            if complete.get('passed') is not True or complete['index_sha256'] != base.sha(EVIDENCE / 'index.json'):
                raise ValueError('parallel repair join lacks a bound successful index')
        original_progress(phase, **values)
    main.__globals__['progress'] = progress
    success = False
    try:
        main()
        success = True
    finally:
        if job is not None and not joined:
            abort_job(job)
            try: controller.finish_workers(ctx, [job])
            except BaseException: pass
        resident.close(success=success)
        base.write(EVIDENCE / 'controller_finished.json', dict(UTC=base.now(), success=success))


def fixture_worker(value):
    """Resource-only CPU fixture, never reads scientific inputs."""
    import psutil
    if isinstance(value, dict):
        release = Path(value['release'])
        if not release.resolve().is_relative_to(EVIDENCE):
            raise ValueError('fixture release outside evidence root')
        deadline = time.monotonic() + 120
        while not release.exists():
            if time.monotonic() > deadline:
                raise TimeoutError('CPU fixture release unavailable')
            time.sleep(.05)
        value = value['value']
    return dict(value=value * value, role=_ROLE, cpu=psutil.Process().cpu_affinity(),
                worker_limit=LIMITS[_ROLE], allowed=sorted(CPUS[_ROLE]), pid=os.getpid(),
                command=psutil.Process().cmdline())
