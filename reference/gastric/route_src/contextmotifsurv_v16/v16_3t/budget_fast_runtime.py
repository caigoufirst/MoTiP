"""Process-local selection for a new entry and all its parameterless children.

An explicit, hash-bound stdin preface propagates the allocator to GPU helpers
as well as CPU workers. It adds no process, edits no active source and never
sets a global interpreter/site hook. Numerical call sites are unchanged.
"""
from pathlib import Path
import hashlib
import os
import subprocess

FILES = ('locked_metadata_budget.py', 'closed_metadata_budget.py',
         'cpu_credit_window.py', 'budget_fast_runtime.py', 'gpu_continuity.py',
         'gpu_transition_bridge.py')
_INSTALLED = False
_MODE = None
_CPU_INSTALLED = False
_CONTROLLER_INSTALLED = False


def bindings():
    return {str(Path(__file__).with_name(name)): hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in FILES}


def preface(expected, mode='fast'):
    # Staging is only for /tmp fixtures and never present in a production spec.
    staged = os.environ.get('V16_BUDGET_FAST_STAGED')
    prefix = "import sys\nsys.path.insert(0,'src')\n"
    if staged:
        prefix += ("import contextmotifsurv_v16.v16_3t as _budget_package\n"
                   f"_budget_package.__path__.insert(0,{staged!r})\n")
    return prefix + ('from contextmotifsurv_v16.v16_3t.budget_fast_runtime import install\n'
                     f'install({expected!r},{mode!r})\n')


def install(expected, mode='fast'):
    global _INSTALLED, _MODE
    if bindings() != expected:
        raise ValueError('versioned budget backend changed before child startup')
    if mode not in ('fast','original') or _INSTALLED and mode != _MODE:
        raise ValueError('unknown or changed process-local budget mode')
    if _INSTALLED:
        return
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    from . import multiroot_budget, efficient_runtime
    from .closed_metadata_budget import ClosedMetadataBudget
    if mode == 'fast':
        multiroot_budget.MultiRootStorageBudget = ClosedMetadataBudget
    from .gpu_continuity import install as install_GPU
    install_GPU()
    original_install = efficient_runtime.install
    original_bindings = efficient_runtime.backend_bindings

    def cpu_install(ticket=None):
        result = original_install(ticket)
        if mode == 'fast':
            install_cpu()
        return result

    efficient_runtime.install = cpu_install
    efficient_runtime.backend_bindings = lambda: {**original_bindings(), **expected, 'budget_engineering_mode': mode}
    original_popen = subprocess.Popen
    from ..v16_3p.runtime import PYTHON
    program = preface(expected, mode)

    class BoundBudgetPopen(original_popen):
        def __init__(self, args, *a, **kw):
            selected = (args == ['python'] and kw.get('executable') == str(PYTHON))
            if selected and kw.get('stdin') != subprocess.PIPE:
                raise ValueError('owned parameterless Python requires its explicit stdin program')
            super().__init__(args, *a, **kw)
            if selected:
                try:
                    self.stdin.write(program if kw.get('text') or kw.get('universal_newlines') else program.encode())
                    self.stdin.flush()
                except BaseException:
                    self.terminate()
                    self.wait(timeout=10)
                    raise

    subprocess.Popen = BoundBudgetPopen
    _MODE = mode
    _INSTALLED = True


def install_cpu():
    global _CPU_INSTALLED
    if _CPU_INSTALLED:
        return
    from . import cpu_write_batch, graph_parallel, graph_parallel_spill, instances_parallel
    from .cpu_credit_window import WindowedCPUWriteBatch, worker_credit_window
    cpu_write_batch.CPUWriteBatch = WindowedCPUWriteBatch
    for module in (graph_parallel, graph_parallel_spill, instances_parallel):
        original = module._worker

        def worker(*args, _original=original, **kwargs):
            with worker_credit_window():
                return _original(*args, **kwargs)

        module._worker = worker
    _CPU_INSTALLED = True


def install_controller():
    global _CONTROLLER_INSTALLED
    if _CONTROLLER_INSTALLED:
        return
    from . import controller_resident
    original = controller_resident.close_wsi

    def close(ctx):
        value = original(ctx)
        # Summary has exited, log drainers and bounded writers are closed.
        if _MODE == 'fast':
            ctx.budget.seal_closed_metadata(ctx.wsi_id)
        return value

    controller_resident.close_wsi = close
    _CONTROLLER_INSTALLED = True
