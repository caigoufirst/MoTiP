"""Hash-bound window selection and propagation to owned stdin children."""
from pathlib import Path
import hashlib
import os

FILES = ('gpu_credit_window.py', 'gpu_window_runtime.py')
_INSTALLED = False


def bindings():
    return {str(Path(__file__).with_name(name)):
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in FILES}


def install(expected):
    global _INSTALLED
    if bindings() != expected:
        raise ValueError('GPU window sources changed before process startup')
    if _INSTALLED:
        return
    from . import budget_fast_runtime as budget, plan_guard_runtime as plan, efficient_commit
    if budget._INSTALLED:
        raise ValueError('GPU window must be selected before allocator installation')
    plan.install(plan.bindings())
    from .gpu_credit_window import WindowedTileGuard, gpu_credit_window
    from . import inference_parallel_efficient as primary, inference_parallel_spill_efficient as spill
    class Primary(WindowedTileGuard, efficient_commit.PrimaryGroupBudget):
        pass
    class Spill(WindowedTileGuard, efficient_commit.SpillGroupBudget):
        pass
    efficient_commit.PrimaryGroupBudget, efficient_commit.SpillGroupBudget = Primary, Spill
    for module in (primary, spill):
        original = module.gpu_worker_parallel
        def worker(*args, _original=original, **kwargs):
            with gpu_credit_window():
                return _original(*args, **kwargs)
        module.gpu_worker_parallel = worker
    original_bindings, original_preface = budget.bindings, budget.preface
    budget.bindings = lambda: {**original_bindings(), **expected}
    def preface(all_expected, mode='fast'):
        if mode != 'fast':
            raise ValueError('GPU window requires the closed-metadata allocator')
        code = "import sys\nsys.path.insert(0,'src')\n"
        staged = os.environ.get('V16_GPU_WINDOW_STAGED')
        if staged:
            code += ("import contextmotifsurv_v16.v16_3t as _window_package\n"
                     f"_window_package.__path__.insert(0,{staged!r})\n")
        return code + ('from contextmotifsurv_v16.v16_3t.gpu_window_runtime import install as _install_window\n'
                       f'_install_window({expected!r})\n') + original_preface(all_expected, mode)
    budget.preface = preface
    _INSTALLED = True
