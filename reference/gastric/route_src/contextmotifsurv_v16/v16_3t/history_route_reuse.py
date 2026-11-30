"""Reuse historical routes only within one read-only immutable-root build.

The owned shared lock, current ledger validation and every immutable root's
own path checks remain. Current write targets never use this short-lived cache.
An absent route is not cached. Nothing survives return, failure or lock release.
"""
import os
import threading
import time
from .closed_metadata_budget import ClosedMetadataBudget
from .locked_metadata_budget import LockedMetadataBudget
from .efficiency_metrics import record

POLICY = 'v16_3t_owned_history_build_route_reuse.1'
_BUILD = ClosedMetadataBudget._build_immutable
_ROUTE = LockedMetadataBudget._route_root
_ATTR = '_path_index_history_route_proof'
_INSTALLED = False


def build_immutable(self, ledger):
    owner = (os.getpid(), threading.get_ident())
    if getattr(self, '_metadata_owner', None) != owner:
        return _BUILD(self, ledger)
    previous = getattr(self, _ATTR, None)
    if previous is not None:
        return _BUILD(self, ledger)
    setattr(self, _ATTR, (owner, {}))
    started = time.monotonic()
    try:
        return _BUILD(self, ledger)
    finally:
        setattr(self, _ATTR, previous)
        record('history_build_scoped_seconds', time.monotonic() - started)


def route_root(self, wsi):
    owner = (os.getpid(), threading.get_ident())
    proof = getattr(self, _ATTR, None)
    active = (proof is not None and proof[0] == owner
              and getattr(self, '_metadata_owner', None) == owner)
    if active and wsi in proof[1]:
        record('history_build_route_reuse', 0)
        return proof[1][wsi]
    root = _ROUTE(self, wsi)
    # The original implementation only memoizes an existing, validated route.
    memo = self._memo()
    if active and memo is not None and ('route', wsi) in memo:
        proof[1][wsi] = root
        record('history_build_route_unique', 0)
    return root


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    if (ClosedMetadataBudget._build_immutable is not _BUILD
            or LockedMetadataBudget._route_root is not _ROUTE):
        raise ValueError('unexpected preexisting historical route adapter')
    ClosedMetadataBudget._build_immutable = build_immutable
    LockedMetadataBudget._route_root = route_root
    _INSTALLED = True
