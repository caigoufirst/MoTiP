"""Finite-plan immutability admission, without per-file historical path walks.

The original allocator validates all immutable roots at admission and release.
While a plan is open, every file still rereads the ledger under the shared
lock, checks the unchanged inventory values and validates its own reservation,
route, device and regular unshared paths. An actual inventory change requires
one full revalidation; invalid or newly sealed plans fail closed.
No reservation, usage scan, fsync, atomic rename or scientific kernel changes.
"""
from copy import deepcopy
import os
import threading
import time

from .budget_inventory import require_unsealed
from .cpu_credit_window import WindowedCPUWriteBatch
from .efficiency_metrics import record

POLICY = 'v16_3t_finite_plan_immutable_admission.1'
FIELDS = ('sealed_wsi_inventory', 'failed_result_inventory',
          'failed_result_inventory_policy', 'closed_metadata_inventory',
          'multi_root_storage_policy')


def _inputs(ledger):
    return {name: ledger.get(name) for name in FIELDS}


def _locked(parent):
    owner = (os.getpid(), threading.get_ident())
    if getattr(parent, '_metadata_owner', None) != owner:
        raise ValueError('finite-plan proof requires the owned shared metadata lock')
    return owner


class PlanAdmission:
    """One proof for exactly the canonical and temporary paths of one plan."""
    def __init__(self, parent, ledger, paths, immutable):
        self.owner = _locked(parent)
        self.parent = parent
        self.paths = frozenset(paths)
        if not self.paths:
            raise ValueError('empty immutable admission is forbidden')
        require_unsealed(self.paths, immutable)
        self.inputs = deepcopy(_inputs(ledger))
        record('plan_immutable_admission', 0)

    def require(self, parent, ledger, paths):
        start = time.monotonic()
        if parent is not self.parent or _locked(parent) != self.owner:
            raise ValueError('finite-plan proof belongs to another owner or allocator')
        if any(path not in self.paths for path in paths):
            raise ValueError('path outside immutable admission')
        current = _inputs(ledger)
        if self.inputs != current:
            # Explicit optional visual review can legitimately uncache/recache
            # unrelated historical metadata while another WSI is running.
            # Revalidate on that event, never on every unchanged file commit.
            for name in ('failed_result_inventory_policy', 'multi_root_storage_policy'):
                if self.inputs[name] != current[name]:
                    raise ValueError('immutable inventory changed with allocator policy during finite plan')
            try:
                immutable = parent._all_immutable(ledger)
                require_unsealed(self.paths, immutable)
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                raise ValueError('immutable inventory changed and invalidated finite plan') from error
            self.inputs = deepcopy(current)
            record('plan_immutable_inventory_refresh', 0)
        record('plan_immutable_guard', time.monotonic() - start)


class ScopedTileGuard:
    """Mixin ahead of either original PrimaryGroupBudget or SpillGroupBudget."""
    def _guard_locked(self, paths, group, *, ledger=None, immutable=None):
        _locked(self.parent)
        if ledger is None:
            ledger = self.parent._read()
        proof = getattr(self, '_plan_immutable_admission', None)
        if proof is None:
            # The original _Entry passes a freshly validated map only during
            # plan admission. Never create a proof lazily from a file commit.
            if immutable is None or self.claimed or self.active:
                raise ValueError('tile plan was not admitted before writing')
            targets = [target for path, row in self.plan.items()
                       for target in (path, row['temporary'])]
            proof = self._plan_immutable_admission = PlanAdmission(
                self.parent, ledger, targets, immutable)
        proof.require(self.parent, ledger, paths)
        # Only the all-history overlap traversal is discharged by the proof.
        # The inherited guard retains every current-target/owner/device check.
        return super()._guard_locked(paths, group, ledger=ledger, immutable={})


class ScopedCPUWriteBatch(WindowedCPUWriteBatch):
    """Keep the existing four-plan, finite non-recyclable CPU credit window."""
    def _guard_locked(self, paths):
        self._owner()
        _locked(self.parent)
        ledger = self.parent._read()
        proof = getattr(self, '_plan_immutable_admission', None)
        if proof is None:
            if set(paths) != set(self.plan) or self.claimed or self.active:
                raise ValueError('CPU plan was not admitted before writing')
            immutable = self.parent._all_immutable(ledger)
            targets = [target for path, row in self.plan.items()
                       for target in (path, row['temporary'])]
            proof = self._plan_immutable_admission = PlanAdmission(
                self.parent, ledger, targets, immutable)
        proof.require(self.parent, ledger,
                      [target for path in paths for target in (path, self.plan[path]['temporary'])])
        # Same local checks as CPUWriteBatch._guard_locked. Fresh ledger and
        # exact label, byte limit, PID/create-time, category and physical scope
        # are checked on BOTH open and rename. No accounting credit is cached.
        for path in paths:
            row = self.plan[path]
            expected = self.groups[row['group']]
            saved = ledger['reservations'].get(self.reservations.get(row['group']))
            if (saved is None or saved.get('pid') != self.owner_pid
                    or saved.get('process_create_time') != self.owner_created
                    or any(saved.get(k) != expected[k] for k in (
                        'label', 'maximum_bytes', 'category', 'root', 'filesystem_device', 'primary_bulk'))
                    or saved.get('path') != expected['label']):
                raise ValueError('CPU batch parent reservation disappeared or changed')
            for target in (path, row['temporary']):
                self.parent.resolve_path(target, row['category'])
                self.parent._require_mutable_storage_metadata([target])
                self._regular_or_absent(target)
            if self.parent._scope(path, row['category']) != row['scope']:
                raise ValueError('CPU batch route/filesystem scope changed')
