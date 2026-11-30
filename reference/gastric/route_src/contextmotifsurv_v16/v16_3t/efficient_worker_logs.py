"""Parent-funded, bounded worker control files; science artifacts are untouched.

The parent retains the full reservation until all children/drains are reaped.
Children receive only their own already-open file descriptors. Resource records
are engineering evidence, not scientific completion markers. A truncated record
or a failed child can never make its stage complete.
"""
from contextlib import contextmanager
from pathlib import Path
import io
import json
import os
import stat
import time

import psutil

from .budget import BoundedFile, StorageBudgetBlock
from .bounded_lifecycle import BoundedLifecycle, LifecycleLogFile
from .cpu_write_batch import CPUWriteBatch, BudgetContextProxy
from .graph_parallel import GraphMonitor as OriginalGraphMonitor
from .efficiency_metrics import snapshot

RESOURCE_BYTES = 16_000_000
RECORD_BYTES = 1_000_000
_GROUPS = {}
_CHILD = None


class PreparedLifecycle(BoundedLifecycle):
    """One guard snapshot to open a finite plan before child launch."""
    def prepare_logs(self):
        self._owner()
        if self.live_streams or self.claimed:
            raise ValueError('worker logs may be prepared only once')
        with self.parent.locked():
            self._guard_locked(self.plan)
            for path, row in self.plan.items():
                if path.exists() or row['temporary'].exists():
                    raise ValueError('prior worker log or partial must be preserved')
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.parent.stat().st_dev != row['scope']['filesystem_device']:
                    raise ValueError('worker log filesystem changed')
                stream = LifecycleLogFile(path, row['maximum_bytes'], self)
                observed = os.fstat(stream.fileno())
                self.claimed.add(path)
                self.active.add(path)
                self.live_streams[path] = (stream, (observed.st_dev, observed.st_ino))

    def __exit__(self, kind, value, tb):
        self._owner()
        if any(not stream.closed for stream, _ in self.live_streams.values()):
            raise RuntimeError('live worker log descriptors; reservation retained')
        with self.parent.locked():
            self._guard_locked(self.live_streams)
            for path, (_, identity) in self.live_streams.items():
                observed, row = path.lstat(), self.plan[path]
                if (observed.st_dev, observed.st_ino) != identity:
                    raise ValueError('worker log identity changed; reservation retained')
                if max(observed.st_size, observed.st_blocks * 512) > row['file_charged_bound']:
                    raise StorageBudgetBlock('worker log extent exceeds parent reservation')
                if row['temporary'].exists():
                    raise ValueError('unexpected worker log partial; reservation retained')
                self.active.discard(path)
                self.committed.add(path)
        return CPUWriteBatch.__exit__(self, kind, value, tb)


class WorkerLogGroup:
    def __init__(self, ctx, attempt, count, *, stdout_bytes=None, records=True):
        self.ctx, self.attempt, self.count = ctx, Path(attempt), count
        self.jobs, self.closed, self.failed = [], False, False
        self.owner_pid = os.getpid()
        self.owner_created = psutil.Process().create_time()
        if type(count) is not int or not 1 <= count <= 46:
            raise ValueError('finite worker log group required')
        if not self.attempt.is_relative_to(ctx.log_dir) or self.attempt == ctx.log_dir:
            raise ValueError('worker log group outside current log root')
        plan = {}
        for index in range(count):
            directory = self.attempt / ('worker' + str(index))
            bounds = {'resources.jsonl': RESOURCE_BYTES, 'resources.summary.json': 64_000}
            if stdout_bytes is not None:
                bounds['stdout.log'] = stdout_bytes
            if records:
                bounds.update({'checkpoint.json': RECORD_BYTES, 'receipt.json': RECORD_BYTES})
            plan.update({directory / name: ('permanent', bound) for name, bound in bounds.items()})
        self.lifecycle = PreparedLifecycle(ctx, plan)
        self.lifecycle.__enter__()
        try:
            self.lifecycle.prepare_logs()
        except BaseException as error:
            for stream, _ in self.lifecycle.live_streams.values():
                stream.close()
            self.lifecycle.__exit__(type(error), error, error.__traceback__)
            raise

    def stdout(self, index):
        return self.lifecycle.live_streams[self.attempt / ('worker' + str(index)) / 'stdout.log'][0]

    def ticket(self, index):
        if self.closed or os.getpid() != self.owner_pid or not 0 <= index < self.count:
            raise ValueError('invalid worker log ticket owner/index')
        directory = self.attempt / ('worker' + str(index))
        files = {}
        for path, (stream, identity) in self.lifecycle.live_streams.items():
            if path.parent == directory and path.name != 'stdout.log':
                files[str(path)] = {'fd': stream.fileno(), 'device': identity[0], 'inode': identity[1],
                                   'maximum_bytes': self.lifecycle.plan[path]['maximum_bytes']}
        return {'schema': 'v16_3t_parent_funded_worker_logs.1', 'parent_pid': self.owner_pid,
                'parent_create_time': self.owner_created, 'wsi_id': self.ctx.wsi_id,
                'directory': str(directory), 'files': files}

    def register(self, job):
        self.jobs.append(job)

    def close(self, error=None):
        if self.closed:
            return
        if os.getpid() != self.owner_pid:
            raise ValueError('worker log group belongs to its parent process')
        for job in self.jobs:
            process, thread = job.get('process'), job.get('thread')
            if process is not None and process.poll() is None:
                raise RuntimeError('worker still alive; complete parent credit retained')
            if thread is not None and thread.is_alive():
                raise RuntimeError('stdout drain still alive; complete parent credit retained')
        for stream, _ in self.lifecycle.live_streams.values():
            if not stream.closed:
                stream.close()
        failure = error or (RuntimeError('worker launch/exit failed') if self.failed else None)
        self.lifecycle.__exit__(type(failure) if failure else None, failure,
                                failure.__traceback__ if failure else None)
        self.closed = True


def group_for(ctx, attempt, count, **kwargs):
    key = str(Path(attempt))
    if key not in _GROUPS:
        _GROUPS[key] = WorkerLogGroup(ctx, attempt, count, **kwargs)
    group = _GROUPS[key]
    if group.closed or group.count != count or group.ctx.wsi_id != ctx.wsi_id:
        raise ValueError('worker log group changed within an attempt')
    return group


def close_groups(error=None):
    errors = []
    for key, group in list(_GROUPS.items()):
        try:
            group.close(error)
        except BaseException as caught:
            errors.append(repr(caught))
        if group.closed:
            del _GROUPS[key]
    if errors:
        raise RuntimeError('worker log cleanup: ' + '; '.join(errors))


class BorrowedBoundedFile(BoundedFile):
    def __init__(self, descriptor, maximum_bytes):
        io.BufferedWriter.__init__(self, io.FileIO(os.dup(descriptor), 'wb', closefd=True))
        self.maximum_bytes = maximum_bytes


class _Buffer(io.BytesIO):
    def __init__(self, maximum):
        super().__init__()
        self.maximum = maximum

    def write(self, data):
        if self.tell() + len(data) > self.maximum:
            raise StorageBudgetBlock('worker record exceeds its finite byte bound')
        return super().write(data)


class BorrowedLogs:
    def __init__(self, ticket):
        if ticket.get('schema') != 'v16_3t_parent_funded_worker_logs.1':
            raise ValueError('invalid inherited worker log schema')
        parent = psutil.Process(ticket['parent_pid'])
        if os.getppid() != parent.pid or parent.create_time() != ticket['parent_create_time']:
            raise ValueError('inherited worker log parent identity differs')
        self.ticket, self.owner, self.opened = ticket, os.getpid(), set()
        self.directory = Path(ticket['directory'])
        self.files = {Path(path): row for path, row in ticket['files'].items()}
        if (not self.files or any(path.parent != self.directory or path.name not in {
                'resources.jsonl', 'resources.summary.json', 'checkpoint.json', 'receipt.json'} for path in self.files)
                or len({row['fd'] for row in self.files.values()}) != len(self.files)):
            raise ValueError('worker log ticket must contain unique exact control files')
        for path, row in self.files.items():
            if type(row['maximum_bytes']) is not int or not 0 < row['maximum_bytes'] <= RESOURCE_BYTES:
                raise ValueError('invalid inherited log byte limit')
            self._check(path)

    def _check(self, path):
        if os.getpid() != self.owner:
            raise ValueError('worker log capability belongs to one process')
        row = self.files[path]
        observed = os.fstat(row['fd'])
        actual = path.lstat()
        if (not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1 or observed.st_uid != os.getuid()
                or (observed.st_dev, observed.st_ino) != (row['device'], row['inode'])
                or (actual.st_dev, actual.st_ino) != (row['device'], row['inode'])
                or observed.st_size > row['maximum_bytes']):
            raise ValueError('inherited worker log inode/type/size differs')
        return row

    def validate_context(self, ctx):
        if self.ticket['wsi_id'] != ctx.wsi_id or not self.directory.is_relative_to(ctx.log_dir):
            raise ValueError('inherited worker log context differs')

    def open_log(self, path):
        path = Path(path)
        row = self._check(path)
        if path.name != 'resources.jsonl' or path in self.opened:
            raise ValueError('worker may open its resource stream only once')
        self.opened.add(path)
        return BorrowedBoundedFile(row['fd'], row['maximum_bytes'])

    @contextmanager
    def artifact(self, path, maximum_bytes, category='permanent'):
        path = Path(path)
        row = self._check(path)
        if (path.name == 'resources.jsonl' or category != 'permanent' or type(maximum_bytes) is not int
                or not 0 < maximum_bytes <= row['maximum_bytes']):
            raise StorageBudgetBlock('worker control write outside inherited plan')
        stream = _Buffer(maximum_bytes)
        try:
            yield stream
            payload = stream.getvalue()
            self._check(path)
            offset = 0
            while offset < len(payload):
                count = os.pwrite(row['fd'], payload[offset:], offset)
                if count <= 0:
                    raise OSError('short worker record write')
                offset += count
            os.ftruncate(row['fd'], len(payload))
            os.fsync(row['fd'])
        finally:
            stream.close()

    def __exit__(self, *args):
        # The owning parent verifies physical extents and releases the credit.
        return False


def adopt_ticket(ticket):
    global _CHILD
    if _CHILD is not None:
        raise ValueError('worker control capability already installed')
    _CHILD = BorrowedLogs(ticket)


def control_context(ctx, path):
    if _CHILD is not None and Path(path) in _CHILD.files:
        _CHILD.validate_context(ctx)
        return BudgetContextProxy(ctx, _CHILD)
    return ctx


class GraphMonitor(OriginalGraphMonitor):
    def __enter__(self):
        if _CHILD is None:
            return super().__enter__()
        _CHILD.validate_context(self.ctx)
        self.lifecycle = _CHILD
        self.writer_ctx = BudgetContextProxy(self.ctx, _CHILD)
        self.stream = _CHILD.open_log(self.path)
        try:
            self.sample()
            import threading
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self.stream.close()
            raise
