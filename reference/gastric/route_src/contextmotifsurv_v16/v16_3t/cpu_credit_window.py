"""At most four original CPU write plans under finite, non-recyclable credit.

Original scientific shard functions, files and per-file commit guards remain
unchanged. Windows belong to one worker; no writable descriptor is shared.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import os

from .cpu_write_batch import CPUWriteBatch as OriginalBatch, BudgetContextProxy
from .budget_transaction import acquire_many, release_many
from .budget import StorageBudgetBlock
from .efficiency_metrics import record

MAX_PLANS = 4
MAX_WINDOW_BYTES = 128 << 20
_CURRENT = ContextVar('v16_cpu_credit_window', default=None)


class CreditWindow:
    def __init__(self):
        self.owner = os.getpid()
        self.parent = self.context_identity = None
        self.groups, self.keys, self.spent = {}, {}, {}
        self.paths = set()
        self.plans = 0
        self.active = None
        self.failed = False

    def close(self, error=None):
        if os.getpid() != self.owner:
            raise ValueError('CPU credit belongs to another worker')
        if self.active is not None:
            raise RuntimeError('open CPU batch/writer; credit retained until owner recovery')
        if self.keys:
            release_many(self.parent, self.keys.values(), 'failed_retained' if error or self.failed else 'complete')
        self.groups, self.keys, self.spent = {}, {}, {}
        self.paths.clear()
        self.plans = 0
        self.parent = self.context_identity = None
        self.failed = False

    def attach(self, batch):
        if os.getpid() != self.owner or self.active is not None:
            raise ValueError('only one owning CPU write plan can consume window credit')
        identity = (str(batch.parent.ledger_path), str(batch.ctx.result_dir), str(batch.ctx.scratch_dir),
                    str(batch.ctx.manifest_dir), str(batch.ctx.log_dir))
        needed = {key: row['maximum_bytes'] for key, row in batch.groups.items()}
        fits = (self.keys and self.context_identity == identity and self.plans < MAX_PLANS
                and not self.paths.intersection(batch.plan)
                and all(key in self.groups and self.spent[key] + amount <= self.groups[key]['maximum_bytes']
                        for key, amount in needed.items()))
        if not fits:
            self.close()
            self.parent, self.context_identity = batch.parent, identity
            groups = deepcopy(batch.groups)
            total = sum(needed.values())
            factor = min(MAX_PLANS, MAX_WINDOW_BYTES // total)
            # A large original plan stays a standalone original-size batch.
            factor = max(1, factor)
            for row in groups.values():
                row['maximum_bytes'] *= factor
            def acquire(rows):
                return acquire_many(self.parent, [(r['label'], r['maximum_bytes'], r['category'])
                                                 for r in rows.values()])
            try:
                keys = acquire(groups)
            except StorageBudgetBlock:
                if factor == 1:
                    raise
                # No ledger transaction committed on failed admission. Never
                # relax a quota to obtain the optional look-ahead credit.
                groups = deepcopy(batch.groups)
                keys = acquire(groups)
                record('cpu_window_single_plan_budget_fallback', 0)
            self.groups, self.keys = groups, dict(zip(groups, keys))
            self.spent = {key: 0 for key in groups}
            record('cpu_window_admission', 0)
        for key, amount in needed.items():
            self.spent[key] += amount  # No refund after commit, error or unlink.
        self.plans += 1
        self.paths.update(batch.plan)
        batch.groups, batch.reservations = deepcopy(self.groups), dict(self.keys)
        self.active = batch
        record('cpu_window_original_plan', 0)

    def detach(self, batch, error):
        if self.active is not batch or os.getpid() != self.owner:
            raise ValueError('CPU credit window owner/active batch changed')
        if batch.active:
            raise RuntimeError('CPU batch has open writers; reservation retained')
        self.active = None
        self.failed |= bool(error)
        if error or self.plans == MAX_PLANS:
            self.close(error)


class WindowedCPUWriteBatch(OriginalBatch):
    def __enter__(self):
        self.window = _CURRENT.get()
        if self.window is None:
            return super().__enter__()
        if self.started or self.closed:
            raise ValueError('CPU batch cannot be reused')
        self.started = True
        try:
            self.window.attach(self)
            with self.parent.locked():
                self._guard_locked(self.plan)
            return BudgetContextProxy(self.ctx, self)
        except BaseException as error:
            if self.window.active is self:
                self.window.detach(self, error)
            self.closed = True
            raise

    def __exit__(self, kind, value, tb):
        if self.window is None:
            return super().__exit__(kind, value, tb)
        self._owner()
        if self.active:
            raise RuntimeError('CPU batch has open writers; reservations retained')
        failure = value
        if failure is None and (self.failed or set(self.plan) != self.committed):
            failure = ValueError('CPU batch failed or omitted planned artifacts')
        self.window.detach(self, failure)
        self.closed = True
        if value is None and failure is not None:
            raise failure
        return False


@contextmanager
def worker_credit_window():
    if _CURRENT.get() is not None:
        raise ValueError('nested CPU credit windows are forbidden')
    window = CreditWindow()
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
            failure.add_note('CPU credit window cleanup retained evidence: ' + repr(cleanup))
        finally:
            _CURRENT.reset(token)
