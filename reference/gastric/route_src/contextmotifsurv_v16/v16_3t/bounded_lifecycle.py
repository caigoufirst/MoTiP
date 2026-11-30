"""Finite owner-local log/summary reservations with immediately readable logs.

Only lifecycle metadata under the current log root is admitted. Live logs are
exclusive bounded canonical files; atomic summaries retain CPUWriteBatch's
normal per-file guards. The complete cumulative credit is held until every
opened stream is closed and its inode and physical extent are checked.
"""
import os

from .budget import StorageBudgetBlock
from .cpu_write_batch import CPUWriteBatch, ExclusiveBoundedFile
from .multiroot_budget import MultiRootStorageBudget


def supported(ctx):
    """Legacy/mock allocators keep their existing lifecycle implementation."""
    return isinstance(ctx.budget, MultiRootStorageBudget)


class LifecycleLogFile(ExclusiveBoundedFile):
    """A caught bound/write failure must still fail the containing lifecycle."""
    def __init__(self, path, maximum_bytes, lifecycle):
        self.lifecycle = lifecycle
        super().__init__(path, maximum_bytes)

    def write(self, data):
        try:
            return super().write(data)
        except BaseException:
            self.lifecycle.failed = True
            raise

    def truncate(self, size=None):
        try:
            return super().truncate(size)
        except BaseException:
            self.lifecycle.failed = True
            raise

    def flush(self):
        try:
            return super().flush()
        except BaseException:
            self.lifecycle.failed = True
            raise

    def close(self):
        try:
            return super().close()
        except BaseException:
            self.lifecycle.failed = True
            raise


class BoundedLifecycle(CPUWriteBatch):
    def __init__(self, ctx, plan):
        super().__init__(ctx, plan)
        if any(row['category'] != 'permanent' or not path.is_relative_to(ctx.log_dir)
               or path == ctx.log_dir for path, row in self.plan.items()):
            raise ValueError('lifecycle plan admits only exact current-log-root files')
        self.live_streams = {}

    def open_log(self, path):
        """Open an exact planned path without hiding or truncating prior logs."""
        self._owner()
        path = self.parent.resolve_path(path, 'permanent')
        row = self.plan.get(path)
        if row is None or path in self.claimed:
            self.failed = True
            raise ValueError('log outside unused finite lifecycle plan')
        with self.parent.locked():
            self._guard_locked([path])
            if path.exists() or row['temporary'].exists():
                raise ValueError('existing lifecycle log/partial must be retained')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.parent.stat().st_dev != row['scope']['filesystem_device']:
                raise ValueError('lifecycle log target filesystem changed')
            stream = LifecycleLogFile(path, row['maximum_bytes'], self)
            identity = os.fstat(stream.fileno())
            self.claimed.add(path)
            self.active.add(path)
            self.live_streams[path] = (stream, (identity.st_dev, identity.st_ino))
            return stream

    def __exit__(self, kind, value, tb):
        self._owner()
        if any(not stream.closed for stream, _ in self.live_streams.values()):
            raise RuntimeError('lifecycle has open log streams; reservations retained')
        # Guard each real, closed log before releasing any credit. Summary
        # failure does not discard an already visible log or its failed tmp.
        with self.parent.locked():
            for path, (_, identity) in self.live_streams.items():
                self._guard_locked([path])
                observed = path.lstat()
                row = self.plan[path]
                if (observed.st_dev, observed.st_ino) != identity:
                    raise ValueError('lifecycle log identity changed; reservation retained')
                if max(observed.st_size, observed.st_blocks * 512) > row['file_charged_bound']:
                    raise StorageBudgetBlock('lifecycle log allocation exceeds bound; reservation retained')
                if row['temporary'].exists():
                    raise ValueError('unexpected lifecycle partial; reservation retained')
                self.active.discard(path)
                self.committed.add(path)
        return super().__exit__(kind, value, tb)
