"""Bounded four-tile staging, with ordered publication under a fresh guard.

Numerical kernels, serialization, hashes, per-file fsync and receipts are the
original ones. An artifact inside this adapter is STAGED, not published, until
the group exits successfully. Complete receipts follow their data; checkpoint
is last. The first-tile replay continues to use the original file protocol.
"""
from contextlib import contextmanager
from pathlib import Path
import os
import stat
import threading
import time

from .budget import BoundedFile, StorageBudgetBlock
from .budget_inventory import stamp
from .cpu_write_batch import BudgetContextProxy
from .efficiency_metrics import record
from .gpu_credit_window import _CURRENT
from .plan_scoped_guard import _locked

POLICY = 'v16_3t_four_tile_staged_ordered_publication.1'
MAX_FILES = 21
MAX_DIRECTORIES = 4


def _identity(value):
    return value.st_dev, value.st_ino, value.st_mode


def _optional_stamp(path):
    try:
        return stamp(path.lstat())
    except FileNotFoundError:
        return None


class GroupPublishGuard:
    """Mixin before WindowedTileGuard, used only by finite GPU group writers."""
    def __init__(self, ctx, items, payloads, first_replay, *, attempt):
        super().__init__(ctx, items, payloads, first_replay, attempt=attempt)
        self._group_owner = (os.getpid(), threading.get_ident())
        self._group_enabled = first_replay is None and _CURRENT.get() is not None
        self._group_order = []
        for item in items:
            tid = item['tile']['tile_id']
            raw = ctx.result_dir / 'compact/raw' / tid
            self._group_order.extend([
                ctx.manifest_dir / 'parallel_verified_tiles' / (tid + '.json'),
                raw.with_suffix('.parquet'), raw.with_suffix('.masks.npy'),
                ctx.scratch_dir / 'raw_tokens' / (tid + '.npy'),
                raw.with_suffix('.complete.json')])
        self._group_order.append(Path(attempt) / 'checkpoint.json')
        if self._group_enabled and (
                not 1 <= len(items) <= 4 or len(self._group_order) > MAX_FILES
                or len(set(self._group_order)) != len(self._group_order)
                or set(self._group_order) != set(self.plan)):
            raise ValueError('group publication requires the exact original finite tile plan')
        self._group_streams, self._group_initial, self._group_ready = {}, {}, {}
        self._group_destinations, self._group_directories = {}, {}
        self._group_written = []

    def _owner(self):
        if (os.getpid(), threading.get_ident()) != self._group_owner:
            raise ValueError('group writer belongs to another process/thread')
        if not self.started or self.closed:
            raise ValueError('group writer is outside its active lifetime')

    def _directory(self, path):
        """Retain a bounded parent FD, so rename never follows a new alias."""
        directory = path.parent
        if directory not in self._group_directories:
            if len(self._group_directories) == MAX_DIRECTORIES:
                raise ValueError('too many parent directories for an original tile group')
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                observed = os.fstat(fd)
                if _identity(observed) != _identity(directory.lstat()):
                    raise ValueError('group parent directory changed during admission')
                self._group_directories[directory] = (fd, _identity(observed))
            except BaseException:
                os.close(fd)
                raise
        return self._group_directories[directory][0]

    def _check_directories(self):
        for directory, (fd, identity) in self._group_directories.items():
            if (_identity(os.fstat(fd)) != identity
                    or _identity(directory.lstat()) != identity):
                raise ValueError('group parent directory was replaced')

    def _close_handles(self, error=None):
        """Never release reservations while any file descriptor can write."""
        failure = None
        for path, stream in self._group_streams.items():
            if not stream.closed:
                try:
                    stream.close()
                except BaseException as close_error:
                    failure = failure or close_error
            if stream.closed:
                self.active.discard(path)
        for directory, (fd, _) in list(self._group_directories.items()):
            try:
                os.close(fd)
            except OSError as close_error:
                failure = failure or close_error
            else:
                del self._group_directories[directory]
        if failure is not None:
            if error is not None:
                error.add_note('group descriptor cleanup: ' + repr(failure))
            else:
                raise failure
        if any(not stream.closed for stream in self._group_streams.values()):
            # WindowedTileGuard will refuse detach as well.
            self.active.update(p for p, s in self._group_streams.items() if not s.closed)
            raise RuntimeError('group still has an open writer; retain its reservation')

    def __enter__(self):
        if not self._group_enabled:
            return super().__enter__()
        if self.started or self.closed:
            raise ValueError('group budget cannot be reused')
        self.started = True
        self.window = _CURRENT.get()
        started = time.monotonic()
        try:
            self.window.attach(self)
            with self.parent.locked():
                ledger = self.parent._read()
                roots = self.window.immutable(ledger)
                for path in self._group_order:
                    row = self.plan[path]
                    self._guard_locked([path, row['temporary']], row.get('group', row['category']),
                                       ledger=ledger, immutable=roots)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    directory = self._directory(path)
                    self._group_destinations[path] = _optional_stamp(path)
                    fd = os.open(row['temporary'].name,
                                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 0o666, dir_fd=directory)
                    try:
                        stream = BoundedFile(fd, row['maximum_bytes'])
                    except BaseException:
                        os.close(fd)
                        raise
                    self._group_streams[path] = stream
                    observed = os.fstat(stream.fileno())
                    if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1:
                        raise ValueError('group temporary is not a regular unshared file')
                    self._group_initial[path] = _identity(observed)
                self._check_directories()
            record('group_stage_admission', time.monotonic() - started)
            return BudgetContextProxy(self.ctx, self)
        except BaseException as error:
            self.failed = True
            self._close_handles(error)
            if self.window.active is self:
                self.window.detach(self, error)
            self.closed = True
            raise

    @contextmanager
    def artifact(self, path, maximum_bytes, category='permanent'):
        if not self._group_enabled:
            with super().artifact(path, maximum_bytes, category) as stream:
                yield stream
            return
        self._owner()
        path = Path(os.path.abspath(path))
        row = self.plan.get(path)
        if (row is None or row['category'] != category or type(maximum_bytes) is not int
                or not 0 < maximum_bytes <= row['maximum_bytes']):
            raise StorageBudgetBlock('staged artifact outside exact path/category/byte plan')
        if (self.active or path in self.claimed or len(self._group_written) == len(self._group_order)
                or self._group_order[len(self._group_written)] != path):
            raise ValueError('staged artifacts require the original sequential publication order')
        stream = self._group_streams[path]
        if stream.closed:
            raise ValueError('staged artifact was already closed')
        stream.maximum_bytes = maximum_bytes  # Keep the original per-call bound.
        self.claimed.add(path)
        self.active.add(path)
        try:
            with stream:
                yield stream
                stream.flush()
                sync_start = time.monotonic()
                os.fsync(stream.fileno())
                record('group_file_fsync', time.monotonic() - sync_start)
                observed = os.fstat(stream.fileno())
                if (_identity(observed) != self._group_initial[path] or observed.st_nlink != 1
                        or not stat.S_ISREG(observed.st_mode)):
                    raise ValueError('staged descriptor identity changed')
                if max(observed.st_size, observed.st_blocks * 512) > row['file_charged_bound']:
                    raise StorageBudgetBlock('staged allocated bytes exceed original allowance')
                self._group_ready[path] = stamp(observed)
            self._group_written.append(path)
        except BaseException:
            self.failed = True
            raise
        finally:
            if stream.closed:
                self.active.discard(path)

    def _publish(self):
        self._owner()
        if (self.failed or self.active or self._group_written != self._group_order
                or set(self._group_ready) != set(self.plan)
                or any(not stream.closed for stream in self._group_streams.values())):
            raise ValueError('cannot publish a missing, failed or open staged artifact')
        started = time.monotonic()
        with self.parent.locked():
            _locked(self.parent)
            ledger = self.parent._read()
            roots = self.window.immutable(ledger)
            self._check_directories()
            for path in self._group_order:
                row = self.plan[path]
                self._guard_locked([path, row['temporary']], row.get('group', row['category']),
                                   ledger=ledger, immutable=roots)
                if (_optional_stamp(path) != self._group_destinations[path]
                        or _optional_stamp(row['temporary']) != self._group_ready[path]):
                    raise ValueError('staged file or destination changed before publication')
            # Several atomic renames, NOT an atomic multi-file transaction.
            # Each complete receipt follows its intent and three data files.
            for path in self._group_order:
                row = self.plan[path]
                fd, identity = self._group_directories[path.parent]
                if _identity(path.parent.lstat()) != identity:
                    raise ValueError('publication parent changed')
                if stamp(os.stat(row['temporary'].name, dir_fd=fd, follow_symlinks=False)) != self._group_ready[path]:
                    raise ValueError('temporary changed during ordered publication')
                os.replace(row['temporary'].name, path.name, src_dir_fd=fd, dst_dir_fd=fd)
                self.committed.add(path)
                record('group_published_file', 0)
            self._check_directories()
        record('group_ordered_publication', time.monotonic() - started)

    def __exit__(self, kind, value, tb):
        if not self._group_enabled:
            return super().__exit__(kind, value, tb)
        failure = value
        if failure is None:
            try:
                self._publish()
            except BaseException as error:
                failure = error
                self.failed = True
        try:
            self._close_handles(failure)
        except BaseException as error:
            if failure is None:
                failure = error
            else:
                failure.add_note('group cleanup retained reservation: ' + repr(error))
        try:
            result = super().__exit__(type(failure) if failure else kind, failure, tb)
        except BaseException as error:
            if failure is not None:
                failure.add_note('group exit cleanup: ' + repr(error))
                raise failure
            raise
        if value is None and failure is not None:
            raise failure
        return result
