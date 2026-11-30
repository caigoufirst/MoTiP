"""Explicit version-bound WSI history proof, inherited by stdin children."""
from pathlib import Path
import hashlib

FILES = ('history_epoch_budget.py', 'history_epoch_runtime.py')
_INSTALLED = False
_ENABLED = None


def bindings():
    return {str(Path(__file__).with_name(name)):
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in FILES}


def install(expected, enabled=True):
    global _INSTALLED, _ENABLED
    if bindings() != expected or type(enabled) is not bool:
        raise ValueError('historical epoch source/selection changed')
    if _INSTALLED:
        if enabled != _ENABLED:
            raise ValueError('cannot switch a live historical proof protocol')
        return
    from . import budget_fast_runtime as budget
    if budget._INSTALLED:
        raise ValueError('historical proof must precede allocator installation')
    if enabled:
        from . import context, history_epoch_budget as epoch
        original = context.TaskContext.budget
        def scoped_budget(ctx):
            return epoch.bind(original.__get__(ctx, type(ctx)), ctx.wsi_id)
        context.TaskContext.budget = property(scoped_budget)
        epoch.install()
    original_bindings, original_preface = budget.bindings, budget.preface
    budget.bindings = lambda: {**original_bindings(), **expected}
    def preface(all_expected, mode='fast'):
        if mode != 'fast':
            raise ValueError('historical proof requires current guarded capacity backend')
        prefix = "import sys\nsys.path.insert(0,'src')\n"
        prefix += ('from contextmotifsurv_v16.v16_3t.history_epoch_runtime import install as _history_epoch\n'
                   f'_history_epoch({expected!r},{enabled!r})\n')
        return prefix + original_preface(all_expected, mode)
    budget.preface = preface
    _INSTALLED, _ENABLED = True, enabled
