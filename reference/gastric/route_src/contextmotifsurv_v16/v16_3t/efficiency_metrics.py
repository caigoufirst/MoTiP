"""Bounded per-process engineering timings; never changes scientific values."""
from contextlib import contextmanager
import time

_SECONDS = {}
_CALLS = {}


def record(name, seconds):
    _SECONDS[name] = _SECONDS.get(name, 0.0) + seconds
    _CALLS[name] = _CALLS.get(name, 0) + 1


@contextmanager
def measure(name):
    start = time.monotonic()
    try:
        yield
    finally:
        record(name, time.monotonic() - start)


def snapshot():
    return {'wall_seconds': dict(_SECONDS), 'calls': dict(_CALLS),
            'nested_timings_are_not_additive': True}


def instrument_budget(budget):
    """Instrument one allocator instance, preserving its class and all guards."""
    if getattr(budget, '_efficiency_instrumented', False) or not callable(getattr(budget, 'locked', None)):
        return budget
    original_lock = budget.locked

    @contextmanager
    def locked():
        start = time.monotonic()
        with original_lock():
            acquired = time.monotonic()
            record('budget_lock_wait', acquired - start)
            try:
                yield
            finally:
                record('budget_lock_held', time.monotonic() - acquired)

    budget.locked = locked
    for method, label in (('_usage', 'inventory_scan'), ('_read', 'ledger_read_validate'),
                          ('_save', 'ledger_save_sync')):
        original = getattr(budget, method, None)
        if original is not None:
            def timed(*args, _original=original, _label=label, **kwargs):
                with measure(_label):
                    return _original(*args, **kwargs)
            setattr(budget, method, timed)
    budget._efficiency_instrumented = True
    return budget


class ProfiledContext:
    """Reuse the allocator object, never its ledger or active-file inventory.

    A worker's root/allocator policy is fixed for its lifetime. Every allocator
    operation still reads and validates current metadata under the original
    lock; allocator policy migration is only allowed at a quiescent boundary.
    """
    def __init__(self, context):
        self._context = context
        self._budget = None

    @property
    def budget(self):
        if self._budget is None:
            self._budget = instrument_budget(self._context.budget)
        return self._budget

    def __getattr__(self, name):
        return getattr(self._context, name)
