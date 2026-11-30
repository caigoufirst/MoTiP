"""Four original GPU commit plans under finite, non-recyclable credit.

Only admission frequency changes. Exact original file bounds, atomic commits,
fresh reservation/path guards and independent scientific verification remain.
History proofs live at most one window, never across its full closing scan.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
import os
import threading

from .budget import StorageBudgetBlock
from .budget_transaction import acquire_many, release_many
from .cpu_write_batch import BudgetContextProxy
from .plan_scoped_guard import _inputs, _locked
from .efficiency_metrics import record

POLICY = 'v16_3t_four_commit_gpu_credit_window.1'
MAX_PLANS = 4
MAX_WINDOW_BYTES = 512 << 20
_CURRENT = ContextVar('v16_gpu_credit_window', default=None)


class GPUCreditWindow:
    def __init__(self):
        self.owner = (os.getpid(), threading.get_ident())
        self.parent = self.identity = self.active = None
        self.keys, self.maxima, self.spent = {}, {}, {}
        self.paths = set()
        self.plans = 0
        self.proof_inputs = self.roots = None

    def _owner(self):
        if self.owner != (os.getpid(), threading.get_ident()):
            raise ValueError('GPU credit belongs to another process/thread')

    def close(self, error=None):
        self._owner()
        if self.active is not None:
            raise RuntimeError('open GPU plan/writer; keep reservation for recovery')
        if self.keys:
            # Original full active-use scan and immutable-root validation.
            release_many(self.parent, self.keys.values(), 'failed_retained' if error else 'complete')
        self.parent = self.identity = None
        self.keys, self.maxima, self.spent = {}, {}, {}
        self.paths.clear()
        self.plans = 0
        self.proof_inputs = self.roots = None

    def attach(self, batch):
        self._owner()
        if self.active is not None:
            raise ValueError('concurrent GPU write plans are forbidden')
        progress = [p for p in batch.plan if p.name == 'checkpoint.json'
                    and p.parent.parent == batch.ctx.log_dir / 'inference' / batch.ctx.wsi_id]
        if len(progress) != 1:
            raise ValueError('one exact current-slot checkpoint required')
        scopes = ({g: (str(r['scope']), r['category'], str(r['root']), r['device'])
                   for g, r in batch.groups.items()} if hasattr(batch, 'groups') else
                  {g: (str(p), g, str(batch.ctx.data_root), batch.device)
                   for g, p in batch.scopes.items()})
        identity = (str(batch.parent.ledger_path), str(batch.ctx.result_dir),
                    str(batch.ctx.scratch_dir), str(batch.ctx.manifest_dir), str(progress[0]), scopes)
        needed = dict(batch.maxima)
        # The checkpoint may be overwritten, but its FULL bound is spent again.
        scientific_paths = set(batch.plan) - set(progress)
        if self.identity == identity and self.paths.intersection(scientific_paths):
            raise ValueError('scientific destination repeated inside GPU window')
        fits = (self.keys and self.identity == identity and self.plans < MAX_PLANS
                and all(g in self.maxima and self.spent[g] + n <= self.maxima[g]
                        for g, n in needed.items()))
        if not fits:
            self.close()
            self.parent, self.identity = batch.parent, identity
            factor = max(1, min(MAX_PLANS, MAX_WINDOW_BYTES // sum(needed.values())))
            maxima = {g: n * factor for g, n in needed.items()}
            def acquire(values):
                return acquire_many(self.parent, [(scopes[g][0], n, scopes[g][1])
                                                   for g, n in values.items()])
            try:
                keys = acquire(maxima)
            except StorageBudgetBlock:
                if factor == 1:
                    raise
                maxima = needed
                keys = acquire(maxima)
                record('gpu_window_single_plan_budget_fallback', 0)
            self.keys, self.maxima = dict(zip(maxima, keys)), dict(maxima)
            self.spent = {g: 0 for g in maxima}
            record('gpu_window_admission', 0)
        for g, amount in needed.items():
            self.spent[g] += amount  # Never refund after commit, failure or unlink.
        self.paths.update(scientific_paths)
        self.plans += 1
        # The original per-file guard must compare against the REAL reservation.
        batch.parent = self.parent
        batch.reservations, batch.maxima = dict(self.keys), dict(self.maxima)
        self.active = batch
        record('gpu_window_original_plan', 0)

    def immutable(self, ledger):
        self._owner()
        _locked(self.parent)
        current = _inputs(ledger)
        if self.proof_inputs != current:
            if self.proof_inputs is not None:
                for name in ('multi_root_storage_policy', 'failed_result_inventory_policy'):
                    if self.proof_inputs[name] != current[name]:
                        raise ValueError('allocator policy changed inside GPU window')
            self.roots = self.parent._all_immutable(ledger)
            self.proof_inputs = deepcopy(current)
            record('gpu_window_history_validation', 0)
        else:
            record('gpu_window_history_reuse', 0)
        return self.roots

    def detach(self, batch, error):
        self._owner()
        if self.active is not batch or batch.active:
            raise RuntimeError('GPU window has a different plan or open writer')
        self.active = None
        if error or self.plans == MAX_PLANS:
            self.close(error)


class WindowedTileGuard:
    """Mixin before the existing ScopedTileGuard and original group allocator."""
    def __enter__(self):
        self.window = _CURRENT.get()
        if self.window is None:
            return super().__enter__()
        if self.started or self.closed:
            raise ValueError('GPU plan cannot be reused')
        self.started = True
        try:
            self.window.attach(self)
            with self.parent.locked():
                ledger = self.parent._read()
                roots = self.window.immutable(ledger)
                for path, row in self.plan.items():
                    self._guard_locked([path, row['temporary']], row.get('group', row['category']),
                                       ledger=ledger, immutable=roots)
            return BudgetContextProxy(self.ctx, self)
        except BaseException as error:
            if self.window.active is self:
                self.window.detach(self, error)
            self.closed = True
            raise

    def __exit__(self, kind, value, tb):
        if self.window is None:
            return super().__exit__(kind, value, tb)
        self.window._owner()
        if self.active:
            raise RuntimeError('open GPU artifact; credit retained for recovery')
        failure = value
        if failure is None and (self.failed or set(self.plan) != self.committed):
            failure = ValueError('GPU plan failed or omitted planned artifacts')
        self.window.detach(self, failure)
        self.closed = True
        if value is None and failure is not None:
            raise failure
        return False


@contextmanager
def gpu_credit_window():
    if _CURRENT.get() is not None:
        raise ValueError('nested GPU windows are forbidden')
    window = GPUCreditWindow()
    token = _CURRENT.set(window)
    failure = None
    try:
        yield window
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            window.close(failure)
        except BaseException as cleanup:
            if failure is None:
                raise
            failure.add_note('GPU credit cleanup retained evidence: ' + repr(cleanup))
        finally:
            _CURRENT.reset(token)
