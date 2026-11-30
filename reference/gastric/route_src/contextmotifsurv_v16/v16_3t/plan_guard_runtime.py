"""Explicit hash-bound selection for a new process and its owned children."""
from pathlib import Path
import hashlib
import os

FILES = ('plan_scoped_guard.py', 'plan_guard_runtime.py')
_INSTALLED = False


def bindings():
    return {str(Path(__file__).with_name(name)):
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in FILES}


def install(expected):
    global _INSTALLED
    if bindings() != expected:
        raise ValueError('finite-plan budget sources changed before process startup')
    if _INSTALLED:
        return
    from . import budget_fast_runtime as budget, efficient_commit, cpu_write_batch
    if budget._INSTALLED:
        raise ValueError('finite-plan guard must be selected before allocator installation')
    from .plan_scoped_guard import ScopedTileGuard, ScopedCPUWriteBatch

    class PrimaryGroupBudget(ScopedTileGuard, efficient_commit.PrimaryGroupBudget):
        pass

    class SpillGroupBudget(ScopedTileGuard, efficient_commit.SpillGroupBudget):
        pass

    efficient_commit.PrimaryGroupBudget = PrimaryGroupBudget
    efficient_commit.SpillGroupBudget = SpillGroupBudget
    original_cpu = budget.install_cpu

    def cpu_install():
        original_cpu()
        cpu_write_batch.CPUWriteBatch = ScopedCPUWriteBatch

    budget.install_cpu = cpu_install
    original_bindings, original_preface = budget.bindings, budget.preface
    budget.bindings = lambda: {**original_bindings(), **expected}

    def preface(all_expected, mode='fast'):
        if mode != 'fast':
            raise ValueError('finite-plan guard requires the closed-metadata allocator')
        code = "import sys\nsys.path.insert(0,'src')\n"
        staged = os.environ.get('V16_PLAN_GUARD_STAGED')
        if staged:
            code += ("import contextmotifsurv_v16.v16_3t as _plan_package\n"
                     f"_plan_package.__path__.insert(0,{staged!r})\n")
        code += ('from contextmotifsurv_v16.v16_3t.plan_guard_runtime import install as _install_plan\n'
                 f'_install_plan({expected!r})\n')
        return code + original_preface(all_expected, mode)

    budget.preface = preface
    _INSTALLED = True
