"""WSI-scoped historical-root proof; current write targets remain live checked.

Only exact unchanged inventory/policy inputs under the owned allocator lock can
reuse a proof. The proof is local to one process/thread and WSI, crosses budget
instances, and is discarded on any change or error. Full boundary audits always
bypass it. Out-of-contract external history mutations are detected at a boundary
rather than necessarily on the next unrelated batch.
"""
from copy import deepcopy
import os
import re
import threading
import time

from .budget_history_patch import WSI_PATTERN
from .efficiency_metrics import record
from .locked_metadata_budget import LockedMetadataBudget
from .disk_available_budget import DiskAvailableBudget
from .plan_scoped_guard import _inputs

POLICY = 'v16_3t_exact_inventory_WSI_history_epoch.1'
_LOCAL = threading.local()
_ORIGINAL = LockedMetadataBudget._memoized_roots
_BOUNDARY = DiskAvailableBudget.full_audit_wsi_boundary
_INSTALLED = False


def invalidate():
    _LOCAL.proof = None


def bind(budget, wsi):
    if not isinstance(wsi, str) or not re.fullmatch(WSI_PATTERN, wsi):
        raise ValueError('historical proof requires exact WSI identity')
    budget._history_epoch_wsi = wsi
    return budget


def _scope(budget, build):
    owner = (os.getpid(), threading.get_ident())
    wsi = getattr(budget, '_history_epoch_wsi', None)
    if (getattr(budget, '_metadata_owner', None) != owner
            or not isinstance(wsi, str) or not re.fullmatch(WSI_PATTERN, wsi)):
        return None
    return (owner, wsi, str(budget.data_root), str(budget.source_root),
            str(budget.OVERFLOW), str(budget.ledger_path), str(budget.lock_path),
            getattr(build, '__func__', build))


def memoized_roots(self, ledger, build):
    scope = _scope(self, build)
    if scope is None or getattr(_LOCAL, 'boundary_depth', 0):
        invalidate()
        return _ORIGINAL(self, ledger, build)
    start = time.monotonic()
    inputs = _inputs(ledger)
    previous = getattr(_LOCAL, 'proof', None)
    if previous is not None and previous[0] == scope and previous[1] == inputs:
        roots = deepcopy(previous[2])
        record('history_epoch_hit', time.monotonic() - start)
        return roots
    # Clear before validating: a failed mutation and later reversion cannot
    # resurrect an earlier proof, including one in the same-lock memo.
    invalidate()
    memo = self._memo()
    if memo is not None:
        memo.pop('immutable_roots', None)
    roots = _ORIGINAL(self, ledger, build)
    _LOCAL.proof = (scope, deepcopy(inputs), deepcopy(roots))
    record('history_epoch_miss', time.monotonic() - start)
    return roots


def full_audit_wsi_boundary(self, wsi_id):
    invalidate()
    depth = getattr(_LOCAL, 'boundary_depth', 0)
    _LOCAL.boundary_depth = depth + 1
    try:
        return _BOUNDARY(self, wsi_id)
    finally:
        _LOCAL.boundary_depth = depth
        invalidate()


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    if (LockedMetadataBudget._memoized_roots is not _ORIGINAL
            or DiskAvailableBudget.full_audit_wsi_boundary is not _BOUNDARY):
        raise ValueError('unexpected historical proof or boundary adapter')
    LockedMetadataBudget._memoized_roots = memoized_roots
    DiskAvailableBudget.full_audit_wsi_boundary = full_audit_wsi_boundary
    _INSTALLED = True
