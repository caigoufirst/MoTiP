"""Finite CPU output plans under the unchanged shared storage ledger.

Each owning worker reserves full cumulative bounds once per root/category/scope.
An artifact never returns local credit. Real inventory scans still occur at
acquire/release; atomic commits retain the original locked mutability checks.
"""
from contextlib import contextmanager
from pathlib import Path
import io
import os
import stat

import psutil

from .budget import BoundedFile, StorageBudgetBlock
from .budget_inventory import require_unsealed
from .multiroot_budget import MultiRootStorageBudget
from .budget_transaction import acquire_many, release_many


class BudgetContextProxy:
    def __init__(self, context, budget):
        self._context, self.budget = context, budget

    def __getattr__(self, name):
        return getattr(self._context, name)


class ExclusiveBoundedFile(BoundedFile):
    """The original bounded writer, with exclusive creation of atomic partials."""
    def __init__(self, path, maximum_bytes):
        io.BufferedWriter.__init__(self, io.FileIO(path, 'xb'))
        self.maximum_bytes = int(maximum_bytes)


class CPUWriteBatch:
    def __init__(self, ctx, plan):
        self.ctx, self.parent = ctx, ctx.budget
        if not isinstance(self.parent, MultiRootStorageBudget):
            raise ValueError('CPU batch requires the adopted MultiRoot shared ledger')
        self.owner_pid = os.getpid()
        self.owner_created = psutil.Process().create_time()
        self.plan, self.groups, self.reservations = {}, {}, {}
        self.claimed, self.active, self.committed = set(), set(), set()
        self.started = self.closed = self.failed = False
        for name, (category, maximum) in plan.items():
            if type(maximum) is not int or maximum <= 0 or category not in ('permanent', 'scratch'):
                raise ValueError('positive integer finite child bound/category required')
            path = self.parent.resolve_path(name, category)
            # CPU call sites may name only this WSI's results/scratch or its
            # own control records; never a source file, policy, route or root.
            if not any(path != base and path.is_relative_to(base) for base in (
                    ctx.result_dir, ctx.scratch_dir, ctx.manifest_dir, ctx.log_dir)):
                raise ValueError('CPU batch path outside current task outputs')
            if path in self.plan:
                raise ValueError('duplicate CPU batch path')
            scope = self.parent._scope(path, category)
            root = Path(scope['root'])
            fs = os.statvfs(root)
            block = max(4096, fs.f_frsize, fs.f_bsize)
            rounded = ((maximum + block - 1) // block) * block
            missing = sum(not p.exists() for p in path.parents if p.is_relative_to(root))
            charged = rounded + max(8192, block) * (missing + 1)
            temporary = path.with_name(path.name + '.' + str(self.owner_pid) + '.tmp')
            self._regular_or_absent(path)
            self._regular_or_absent(temporary)
            if temporary.exists():
                raise ValueError('existing atomic partial must be retained')
            group = (scope['root'], category, scope['primary_bulk'])
            self.groups.setdefault(group, dict(label=str(path), maximum_bytes=0,
                category=category, root=scope['root'], filesystem_device=scope['filesystem_device'],
                primary_bulk=scope['primary_bulk']))['maximum_bytes'] += charged
            self.plan[path] = dict(category=category, maximum_bytes=maximum,
                file_charged_bound=rounded, charged_bound=charged, temporary=temporary,
                scope=scope, group=group)
        if not self.plan:
            raise ValueError('empty CPU batch plan')
        if set(self.plan) & {row['temporary'] for row in self.plan.values()}:
            raise ValueError('CPU batch canonical and temporary paths overlap')

    @staticmethod
    def _regular_or_absent(path):
        try:
            value = path.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISREG(value.st_mode) or value.st_nlink != 1:
            raise ValueError('CPU batch requires regular unshared files: ' + str(path))

    def _owner(self):
        if os.getpid() != self.owner_pid or not self.started or self.closed:
            raise ValueError('CPU batch outside its owning active worker')

    def _guard_locked(self, paths):
        self._owner()
        ledger = self.parent._read()
        immutable = self.parent._all_immutable(ledger)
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
                require_unsealed([target], immutable)
                self._regular_or_absent(target)
            if self.parent._scope(path, row['category']) != row['scope']:
                raise ValueError('CPU batch route/filesystem scope changed')

    def __enter__(self):
        if self.started or self.closed:
            raise ValueError('CPU batch cannot be reused')
        self.started = True
        try:
            keys = acquire_many(self.parent, [(row['label'],row['maximum_bytes'],row['category'])
                                              for row in self.groups.values()])
            self.reservations.update(zip(self.groups, keys))
            with self.parent.locked():
                self._guard_locked(self.plan)
            return BudgetContextProxy(self.ctx, self)
        except BaseException as error:
            self._release('failed_retained', error)
            self.closed = True
            raise

    def _release(self, status, original_error=None):
        self._owner()
        try:
            release_many(self.parent, self.reservations.values(), status)
            self.reservations.clear()
        except BaseException as error:
            if original_error is not None:
                original_error.add_note('CPU batch release failed: ' + repr(error))
            else:
                raise RuntimeError('CPU batch release failed: ' + repr(error)) from error

    def __exit__(self, kind, value, tb):
        self._owner()
        if self.active:
            raise RuntimeError('CPU batch has open writers; reservations retained')
        failure = value
        if failure is None and (self.failed or set(self.plan) != self.committed):
            failure = ValueError('CPU batch failed or omitted planned artifacts')
        self._release('failed_retained' if failure else 'complete', failure)
        self.closed = True
        if value is None and failure is not None:
            raise failure
        return False

    @contextmanager
    def artifact(self, path, maximum_bytes, category='permanent'):
        self._owner()
        path = self.parent.resolve_path(path, category)
        row = self.plan.get(path)
        if (row is None or category != row['category'] or type(maximum_bytes) is not int
                or not 0 < maximum_bytes <= row['maximum_bytes']):
            self.failed = True
            raise StorageBudgetBlock('artifact outside finite CPU path/category/byte plan')
        if path in self.claimed:
            self.failed = True
            raise ValueError('CPU batch path may be consumed only once')
        temporary = row['temporary']
        with self.parent.locked():
            self._guard_locked([path])
            if path in self.claimed:
                self.failed = True
                raise ValueError('CPU batch path may be consumed only once')
            if temporary.exists():
                raise ValueError('existing CPU atomic partial must be retained')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.parent.stat().st_dev != row['scope']['filesystem_device']:
                self.failed = True
                raise ValueError('CPU batch target directory filesystem changed')
            self.claimed.add(path)
            stream = ExclusiveBoundedFile(temporary, maximum_bytes)
            self.active.add(path)
        try:
            with stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            observed = temporary.lstat()
            if (observed.st_dev != row['scope']['filesystem_device']
                    or max(observed.st_size, observed.st_blocks * 512) > row['file_charged_bound']):
                raise StorageBudgetBlock('CPU allocated file exceeds reserved child extent/device')
            with self.parent.locked():
                self._guard_locked([path])
                temporary.replace(path)
                self.committed.add(path)
        except BaseException:
            self.failed = True
            raise
        finally:
            # A failed close must not turn a still-open writer into released
            # credit. Batch exit retains its reservation until recovery.
            if stream.closed:
                self.active.remove(path)

    def resolve_path(self, *args, **kwargs):
        return self.parent.resolve_path(*args, **kwargs)

    def root_for(self, *args, **kwargs):
        return self.parent.root_for(*args, **kwargs)

    def acquire(self, *args, **kwargs):
        raise ValueError('CPU batch forbids nested or unscoped writes/reservations')

    reserve = release = rename = delete = write = acquire
