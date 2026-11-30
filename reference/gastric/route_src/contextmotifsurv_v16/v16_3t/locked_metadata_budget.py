"""Reuse immutable metadata only during one owned shared-lock acquisition.

No ledger, reservation, free-space, active-file stat or inventory result is
cached. Mutable path checks and alternate-root conflict checks still run.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import re
import threading
import time

from .multiroot_budget import MultiRootStorageBudget as OriginalBudget, ROUTE_SCHEMA
from .budget_history_patch import WSI_PATTERN
from .budget_inventory import require_no_symlink
from .multiroot_budget import _regular
from .budget import NS
from .efficiency_metrics import record
from .failed_result_inventory import (INVENTORY_KEY as FAILED_KEY, ENTRY_SCHEMA as FAILED_ENTRY,
    POLICY_KEY as FAILED_POLICY_KEY, POLICY_SCHEMA as FAILED_POLICY)


class LockedMetadataBudget(OriginalBudget):
    @contextmanager
    def locked(self):
        owner = (os.getpid(), threading.get_ident())
        if getattr(self, '_metadata_owner', None) == owner:
            raise RuntimeError('nested shared-budget lock is not supported')
        with super().locked():
            self._metadata_owner, self._metadata_memo = owner, {}
            try:
                yield
            finally:
                self._metadata_memo.clear()
                self._metadata_owner = None

    def _memo(self):
        if getattr(self, '_metadata_owner', None) == (os.getpid(), threading.get_ident()):
            return self._metadata_memo
        return None

    def _policy(self):
        memo = self._memo()
        if memo is not None and 'policy' in memo:
            record('policy_same_lock_hit', 0)
            return deepcopy(memo['policy'])
        start = time.monotonic()
        value = super()._policy()
        record('policy_read_validate', time.monotonic() - start)
        if memo is not None:
            memo['policy'] = deepcopy(value)
        return value

    def _route_root(self, wsi):
        # Cache the validated immutable JSON, not path existence or conflicts.
        if not re.fullmatch(WSI_PATTERN, wsi):
            raise ValueError('invalid WSI path identity')
        path = require_no_symlink(self.directory / 'wsis' / wsi / 'storage_route.json', self.data_root)
        alternate = (self.OVERFLOW / 'results' / NS / 'wsis' / wsi,
                     self.OVERFLOW / 'scratch' / NS / wsi)
        if not path.exists():
            if any(p.exists() or p.is_symlink() for p in alternate):
                raise ValueError('overflow WSI exists without its immutable routing record')
            return self.data_root  # An absent route is NEVER memoized.
        _regular(path)
        memo = self._memo()
        key = ('route', wsi)
        if memo is not None and key in memo:
            root = memo[key]
            record('route_same_lock_hit', 0)
        else:
            start = time.monotonic()
            row = json.loads(path.read_text())
            root = {'primary': self.data_root, 'overflow': self.OVERFLOW}.get(row.get('root_id'))
            if (root is None or row.get('schema') != ROUTE_SCHEMA or row.get('wsi_id') != wsi
                    or row.get('namespace') != NS
                    or row.get('result_dir') != str(root / 'results' / NS / 'wsis' / wsi)
                    or row.get('scratch_dir') != str(root / 'scratch' / NS / wsi)
                    or row.get('policy_sha256') != self._policy()[1]):
                raise ValueError('invalid or changed per-WSI storage route')
            record('route_read_validate', time.monotonic() - start)
            if memo is not None:
                memo[key] = root
        if root == self.data_root and any(p.exists() or p.is_symlink() for p in alternate):
            raise ValueError('primary WSI route conflicts with overflow assets')
        if root == self.OVERFLOW:
            for previous in (self.data_root / 'results' / NS / 'wsis' / wsi,
                             self.data_root / 'scratch' / NS / wsi):
                require_no_symlink(previous, self.data_root)
                if previous.exists() and (not previous.is_dir() or any(previous.iterdir())):
                    raise ValueError('overflow WSI route would split existing primary assets')
        return root

    def _memoized_roots(self, ledger, build):
        memo = self._memo()
        fields = ('sealed_wsi_inventory', 'failed_result_inventory',
                  'failed_result_inventory_policy', 'closed_metadata_inventory',
                  'multi_root_storage_policy')
        inputs = {key: ledger.get(key) for key in fields}
        previous = None if memo is None else memo.get('immutable_roots')
        if previous is not None and previous[0] == inputs:
            record('immutable_roots_same_lock_hit', 0)
            return deepcopy(previous[1])
        start = time.monotonic()
        roots = build(ledger)
        record('immutable_roots_validate', time.monotonic() - start)
        if memo is not None:
            memo['immutable_roots'] = (deepcopy(inputs), deepcopy(roots))
        return roots

    def _all_immutable(self, ledger):
        return self._memoized_roots(ledger, self._build_result_roots)

    def _build_result_roots(self, ledger):
        # Exact routed result/WSI directories cannot contain one another.
        # Validate the same paths and failed-entry fields, then check duplicate
        # canonical roots in linear time rather than comparing every pair.
        failed = ledger.get(FAILED_KEY, {})
        if failed and ledger.get(FAILED_POLICY_KEY, {}).get('schema') != FAILED_POLICY:
            raise ValueError('failed-result inventory not adopted')
        roots = {}
        for rows, is_failed in ((ledger.get('sealed_wsi_inventory', {}), False), (failed, True)):
            for root, value in rows.items():
                directory = self._result_directory(root)
                if str(directory) != root or root in roots:
                    raise ValueError('immutable result roots must be distinct canonical paths')
                if is_failed and (value.get('schema') != FAILED_ENTRY or value.get('formal_Q','missing') is not None
                        or value.get('status') != 'graph_failed' or value.get('scientific_complete') is not False
                        or value.get('wsi_id') != directory.name or value.get('category') != 'permanent'):
                    raise ValueError('invalid failed-result inventory entry')
                roots[root] = value
        return roots
