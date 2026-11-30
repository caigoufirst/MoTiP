"""Explicit version-bound group publication selection, including stdin children."""
from pathlib import Path
import hashlib
import os

FILES = ('group_publish_budget.py', 'group_publish_runtime.py')
_INSTALLED = False
_ENABLED = None


def bindings():
    return {str(Path(__file__).with_name(name)):
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in FILES}


def install(expected, enabled=True):
    global _INSTALLED, _ENABLED
    if bindings() != expected or type(enabled) is not bool:
        raise ValueError('group publication source/selection changed')
    if _INSTALLED:
        if enabled != _ENABLED:
            raise ValueError('cannot switch a live group publication protocol')
        return
    from . import budget_fast_runtime as budget, disk_space_runtime as disk, efficient_commit
    if budget._INSTALLED:
        raise ValueError('group publication must be selected before allocator installation')
    disk.install(disk.bindings(), True)
    if enabled:
        from .group_publish_budget import GroupPublishGuard

        class Primary(GroupPublishGuard, efficient_commit.PrimaryGroupBudget):
            pass

        class Spill(GroupPublishGuard, efficient_commit.SpillGroupBudget):
            pass

        efficient_commit.PrimaryGroupBudget, efficient_commit.SpillGroupBudget = Primary, Spill
    original_bindings, original_preface = budget.bindings, budget.preface
    budget.bindings = lambda: {**original_bindings(), **expected}

    def preface(all_expected, mode='fast'):
        if mode != 'fast':
            raise ValueError('group publication requires the current actual-capacity backend')
        code = "import sys\nsys.path.insert(0,'src')\n"
        code += ('from contextmotifsurv_v16.v16_3t.group_publish_runtime import install as _install_group\n'
                 f'_install_group({expected!r},{enabled!r})\n')
        return code + original_preface(all_expected, mode)

    budget.preface = preface
    _INSTALLED, _ENABLED = True, enabled
