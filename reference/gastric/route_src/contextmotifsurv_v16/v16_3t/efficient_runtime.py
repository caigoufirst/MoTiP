"""Explicit, process-local engineering backend for the versioned CPU entry.

Original source files and numerical kernels remain unchanged. This installer is
called only by the new entry and its owned children; it never touches a live old
process. All added backend sources enter each worker's execution binding.
"""
from pathlib import Path
import importlib
import json
import os
import subprocess
import sys
import threading

import psutil

_INSTALLED = False
_PACKAGE = 'contextmotifsurv_v16.v16_3t'
BACKEND_FILES = ('efficient_runtime.py', 'efficient_worker_logs.py',
                 'efficient_cpu_pool.py', 'efficiency_metrics.py')


def backend_bindings():
    from .context import digest
    return {str(Path(__file__).with_name(name)): digest(Path(__file__).with_name(name))
            for name in BACKEND_FILES}


def bootstrap_code(ticket=None):
    staged = os.environ.get('V16_EFFICIENCY_STAGED')
    prefix = ''
    if staged:
        # Isolated /tmp fixtures opt in explicitly. Production launch unsets it.
        prefix = (f'import {_PACKAGE} as _eff_package\n'
                  f'_eff_package.__path__.insert(0,{staged!r})\n')
    return prefix + (f'from {_PACKAGE}.efficient_runtime import install\n'
                     f'install({ticket!r})\n')


def _launch_worker(ctx, attempt, spec_path, spec_sha, assignment, index, points_fd, lock_fd,
                   stdout_lifecycle=None, *, worker_module):
    from ..v16_3p.runtime import PYTHON, THREAD_ENV
    from .efficient_worker_logs import group_for
    from .pipeline import read_json
    count = len(read_json(spec_path)['workers'])
    group = group_for(ctx, attempt, count, stdout_bytes=8_000_000 if stdout_lifecycle is None else None)
    ticket = group.ticket(index)
    directory = Path(attempt) / ('worker' + str(index))
    job = {'reservation': None, 'process': None, 'thread': None, 'stream': None,
           'output_error': None, 'index': index, 'log_group': group}
    group.register(job)
    try:
        stream = job['stream'] = (stdout_lifecycle.open_log(directory / 'stdout.log')
                                  if stdout_lifecycle is not None else group.stdout(index))
        env = os.environ.copy()
        env.update({name: '1' for name in THREAD_ENV})
        env.update(CUDA_VISIBLE_DEVICES='', V16_3P_GPU_UUID='', PYTHONDONTWRITEBYTECODE='1')
        descriptors = [points_fd, lock_fd, *(row['fd'] for row in ticket['files'].values())]
        process = job['process'] = subprocess.Popen(['python'], executable=str(PYTHON),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, cwd=ctx.source_root, pass_fds=descriptors)
        job['create_time'] = psutil.Process(process.pid).create_time()

        def drain():
            try:
                while True:
                    block = process.stdout.read(65536)
                    if not block:
                        break
                    stream.write(block)
                    stream.flush()
            except BaseException as error:
                job['output_error'] = repr(error)
                if process.poll() is None:
                    process.terminate()

        job['thread'] = threading.Thread(target=drain, daemon=True)
        job['thread'].start()
        code = ('import os,sys\nos.sched_setaffinity(0,[' + str(assignment['cpu']) + '])\n'
                "sys.path.insert(0,'src')\n" + bootstrap_code(ticket) +
                f'from {worker_module} import _worker\n' +
                '_worker(' + ','.join(repr(v) for v in (str(spec_path), spec_sha, index, points_fd)) + ')\n')
        process.stdin.write(code.encode())
        process.stdin.close()
        return job
    except BaseException:
        group.failed = True
        process = job['process']
        if process is not None:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            if process.stdin is not None:
                process.stdin.close()
        if job['thread'] is not None:
            job['thread'].join(timeout=10)
        if job['stream'] is not None and not (job['thread'] and job['thread'].is_alive()):
            job['stream'].close()
        if process is not None and process.stdout is not None:
            process.stdout.close()
        raise


def install(ticket=None):
    global _INSTALLED
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    from . import efficient_worker_logs as logs
    if _INSTALLED:
        if ticket is not None:
            logs.adopt_ticket(ticket)
        return
    from .efficiency_metrics import ProfiledContext, snapshot
    from . import graph_parallel, graph_parallel_spill, instances_parallel
    for module in (graph_parallel, graph_parallel_spill, instances_parallel):
        original_binding = module._source_bindings

        def binding(ctx, _original=original_binding):
            return {**_original(ctx), 'efficient_backend': backend_bindings()}

        module._source_bindings = binding
        original_json = module.bounded_json

        def bounded_json(ctx, path, value, _original=original_json):
            if Path(path).name == 'resources.summary.json':
                value = {**value, 'engineering_timings': snapshot()}
            return _original(logs.control_context(ctx, path), path, value)

        module.bounded_json = bounded_json
        module.GraphMonitor = logs.GraphMonitor
        original_context = module.TaskContext

        class Context:
            @staticmethod
            def from_wsi(*args, _original=original_context, **kwargs):
                return ProfiledContext(_original.from_wsi(*args, **kwargs))

        module.TaskContext = Context
        original_close = module._close_job

        def close(ctx, job, abort=False, _original=original_close):
            result = _original(ctx, job, abort=abort)
            group = job.get('log_group')
            if group is not None:
                group.failed |= bool(abort or job.get('output_error'))
                if (len(group.jobs) == group.count and all(j['process'] is not None
                        and j['process'].poll() is not None
                        and (j['thread'] is None or not j['thread'].is_alive()) for j in group.jobs)):
                    group.close()
            return result

        module._close_job = close
        name = module.__name__
        original_launch = module._launch_worker

        def launch(*args, _name=name, _original=original_launch, **kwargs):
            from .bounded_lifecycle import supported
            if not supported(args[0]):
                return _original(*args, **kwargs)
            return _launch_worker(*args, worker_module=_name, **kwargs)

        module._launch_worker = launch
    from . import efficient_cpu_pool
    sys.modules[_PACKAGE + '.cpu_pool'] = efficient_cpu_pool
    setattr(importlib.import_module(_PACKAGE), 'cpu_pool', efficient_cpu_pool)
    # Modules imported before backend selection may hold a from-import binding.
    for name in ('input_parallel', 'verification_parallel', 'atlas_parallel'):
        module = sys.modules.get(_PACKAGE + '.' + name)
        if module is not None and hasattr(module, 'parallel_map'):
            module.parallel_map = efficient_cpu_pool.parallel_map
    from . import input_parallel
    from .execution_policy import MAX_COMPUTE_WORKERS
    original_digests = input_parallel.representative_digests_parallel

    def representative_digests(ctx, tile_index, node_ids, maximum_workers=MAX_COMPUTE_WORKERS):
        # The original implementation passes a generator to parallel_map. Its
        # exact length is already known here; keep the generator and all science
        # unchanged while avoiding a full pool for a small WSI.
        workers, _ = efficient_cpu_pool.stage_capacity('representative_digests', tile_index, maximum_workers)
        return original_digests(ctx, tile_index, node_ids, maximum_workers=workers)

    input_parallel.parallel_map = efficient_cpu_pool.parallel_map
    input_parallel.representative_digests_parallel = representative_digests
    _INSTALLED = True
    if ticket is not None:
        logs.adopt_ticket(ticket)


def run(function):
    """Always close parent-funded control files after original child cleanup."""
    install()
    from .efficient_worker_logs import close_groups
    error = None
    try:
        return function()
    except BaseException as caught:
        error = caught
        raise
    finally:
        try:
            close_groups(error)
        except BaseException as cleanup:
            if error is not None:
                error.add_note('parent-funded worker log cleanup: ' + repr(cleanup))
            else:
                raise


def execute(ctx, label, function):
    from .runtime import execute as original_execute
    return original_execute(ctx, label, lambda: run(function))
