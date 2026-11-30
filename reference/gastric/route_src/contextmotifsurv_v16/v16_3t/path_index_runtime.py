"""Version-bound pure path indexing, inherited by every parameterless child."""
from pathlib import Path
import hashlib
import importlib

FILES = ('immutable_path_index.py', 'path_index_runtime.py', 'history_route_reuse.py')
_INSTALLED = False
_ENABLED = None
_HISTORY_REUSE = None
MODULES = ('budget_inventory', 'budget_history_patch', 'failed_result_inventory',
           'multiroot_budget', 'closed_metadata_budget', 'cpu_write_batch',
           'efficient_tile_budget', 'plan_scoped_guard')


def bindings():
    return {str(Path(__file__).with_name(name)):
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in FILES}


def install(expected, enabled=True, history_reuse=True):
    global _INSTALLED, _ENABLED, _HISTORY_REUSE
    if bindings() != expected or type(enabled) is not bool or type(history_reuse) is not bool:
        raise ValueError('immutable path index source/selection changed')
    if _INSTALLED:
        if enabled != _ENABLED or history_reuse != _HISTORY_REUSE:
            raise ValueError('cannot switch a live immutable path protocol')
        return
    from . import budget_fast_runtime as budget
    from .immutable_path_index import ORIGINAL, require_unsealed
    if budget._INSTALLED:
        raise ValueError('path indexing must precede allocator installation')
    modules = [importlib.import_module('.' + name, __package__) for name in MODULES]
    for module in modules:
        previous = getattr(module, 'require_unsealed', None)
        if previous is not None and previous is not ORIGINAL:
            raise ValueError('unexpected preexisting immutable path adapter: ' + module.__name__)
    if enabled:
        for module in modules:
            if getattr(module, 'require_unsealed', None) is ORIGINAL:
                module.require_unsealed = require_unsealed
    if history_reuse:
        from .history_route_reuse import install as history_install
        history_install()
    original_bindings, original_preface = budget.bindings, budget.preface
    budget.bindings = lambda: {**original_bindings(), **expected}

    def preface(all_expected, mode='fast'):
        if mode != 'fast':
            raise ValueError('path index requires the current actual-capacity backend')
        prefix = "import sys\nsys.path.insert(0,'src')\n"
        prefix += ('from contextmotifsurv_v16.v16_3t.path_index_runtime import install as _path_index\n'
                   f'_path_index({expected!r},{enabled!r},{history_reuse!r})\n')
        return prefix + original_preface(all_expected, mode)

    budget.preface = preface
    _INSTALLED, _ENABLED, _HISTORY_REUSE = True, enabled, history_reuse
