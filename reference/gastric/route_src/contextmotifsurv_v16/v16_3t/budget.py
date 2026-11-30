"""Locked pre-write reservations, including incomplete files and source additions.

Reservations are conservative: bytes already written by active writers are also
counted against their reservation until its release. No old assets are deleted.
"""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
import fcntl
import json
import os
import time
import uuid
import io

NS = 'v16_3t_development_cell_graphs_2tb_v1'
HARD = 2_000_000_000_000
PERMANENT = 1_500_000_000_000
SCRATCH = 200_000_000_000
METADATA_MARGIN = 32_000_000


class BoundedFile(io.BufferedWriter):
    """Enforce a reservation at the actual write, before exceeding its extent."""
    def __init__(self, path, maximum_bytes):
        super().__init__(io.FileIO(path, 'wb'))
        self.maximum_bytes = int(maximum_bytes)

    def write(self, data):
        if self.tell() + len(data) > self.maximum_bytes:
            raise StorageBudgetBlock('write exceeds pre-reserved artifact bound')
        return super().write(data)

    def truncate(self, size=None):
        size = self.tell() if size is None else size
        if size > self.maximum_bytes:
            raise StorageBudgetBlock('truncate exceeds pre-reserved artifact bound')
        return super().truncate(size)


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False,
                  default=lambda obj: obj.item() if hasattr(obj, 'item') else str(obj))
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


class StorageBudgetBlock(RuntimeError):
    pass


def tree_bytes(root):
    """Conservatively charge allocated blocks or logical size, whichever larger."""
    root = Path(root)
    total = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in files:
            path = Path(directory) / name
            try:
                stat = path.lstat()
            except FileNotFoundError:
                # An active writer may atomically rename its reserved temporary
                # file during this inventory. Its *full* maximum reservation is
                # still charged until release() inventories the committed name.
                # A vanished entry cannot increase storage. Metadata has its
                # separately maintained 32 MB margin in every quota decision.
                continue
            if path.is_symlink():
                raise ValueError('new task tree contains an unregistered symlink: ' + str(path))
            total += max(stat.st_size, stat.st_blocks * 512)
    return total


class StorageBudget:
    def __new__(cls, data_root, source_root):
        # Quiescent engineering cutover keeps TaskContext and frozen inference
        # identity unchanged. The marker is adopted only after all old writers
        # stop; every subsequent context uses the same rolled ledger protocol.
        if cls is StorageBudget:
            ledger = Path(data_root) / 'manifests' / NS / 'storage_budget.json'
            if ledger.exists():
                value = json.loads(ledger.read_text())
                if 'multi_root_storage_policy' in value:
                    from .multiroot_budget import MultiRootStorageBudget
                    MultiRootStorageBudget.validate_marker(value)
                    return object.__new__(MultiRootStorageBudget)
                if 'single_pass_inventory_policy' in value:
                    from .single_pass_budget import SinglePassStorageBudget
                    SinglePassStorageBudget._validate_policy(value)
                    if value.get('history_rollover', {}).get('schema') != 'v16_3t_history_rollover.1':
                        raise ValueError('single-pass accounting requires the adopted history protocol')
                    return object.__new__(SinglePassStorageBudget)
                failure_policy = value.get('failed_result_inventory_policy')
                if failure_policy is not None or value.get('failed_result_inventory'):
                    if (not isinstance(failure_policy, dict)
                            or failure_policy.get('schema') != 'v16_3t_failed_result_inventory_policy.1'
                            or value.get('history_rollover', {}).get('schema') != 'v16_3t_history_rollover.1'):
                        raise ValueError('invalid failed-result accounting cutover marker')
                    from .failed_result_inventory import FailedResultStorageBudget
                    return object.__new__(FailedResultStorageBudget)
                if value.get('history_rollover', {}).get('schema') == 'v16_3t_history_rollover.1':
                    from .budget_history_patch import RolledStorageBudget
                    return object.__new__(RolledStorageBudget)
        return object.__new__(cls)

    def __init__(self, data_root, source_root):
        self.data_root = Path(data_root).resolve()
        self.source_root = Path(source_root).resolve()
        allowed = Path('/data01/yixuandai').resolve()
        if not self.data_root.is_relative_to(allowed):
            raise ValueError('all T bulk output must be under user-authorized /data01/yixuandai')
        self.user_root = allowed
        self.scratch_root = self.data_root / 'scratch' / NS
        self.directory = self.data_root / 'manifests' / NS
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.directory / 'storage_budget.json'
        self.lock_path = self.directory / 'storage_budget.lock'

    def source_bytes(self):
        # All namespace code/report/entry files are new, and charged in full.
        paths = set(self.source_root.glob('scripts/*v16_3t*'))
        paths.update(self.source_root.glob('reports/V16_3T_2TB_*'))
        paths.update(self.source_root.glob('protocol/*V16_3T_2TB*'))
        paths.update(self.source_root.glob('manifests/' + NS + '/**/*'))
        paths.update(self.source_root.glob('src/contextmotifsurv_v16/v16_3t/**/*'))
        # Conservatively include full current navigation rather than just growth.
        paths.add(self.source_root / 'AGENTS.md')
        return sum(max(p.stat().st_size, p.stat().st_blocks * 512)
                   for p in paths if p.is_file())

    def usage(self):
        scratch = tree_bytes(self.scratch_root) if self.scratch_root.exists() else 0
        all_data = tree_bytes(self.user_root)
        source = self.source_bytes()
        return {'permanent_bytes': all_data - scratch + source,
                'scratch_bytes': scratch, 'total_bytes': all_data + source,
                'source_bytes': source, 'data_bytes': all_data,
                'filesystem_available_bytes': os.statvfs(self.data_root).f_bavail * os.statvfs(self.data_root).f_frsize}

    @contextmanager
    def locked(self):
        with self.lock_path.open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _read(self):
        if self.ledger_path.exists():
            return json.loads(self.ledger_path.read_text())
        return {'schema': 'v16_3t_storage_budget.1', 'namespace': NS,
                'data_root': str(self.data_root), 'hard_limit_bytes': HARD,
                'permanent_target_bytes': PERMANENT, 'scratch_envelope_bytes': SCRATCH,
                'headroom_bytes': 300_000_000_000, 'metadata_margin_bytes': METADATA_MARGIN,
                'reservations': {}, 'history': [], 'peak_total_bytes': 0,
                'accounting': 'max(logical,allocated) per file; includes failures, temp commits, source and logs'}

    def snapshot(self):
        with self.locked():
            ledger = self._read()
            ledger['usage'] = self.usage()
            ledger['UTC'] = now()
            ledger['peak_total_bytes'] = max(ledger['peak_total_bytes'], ledger['usage']['total_bytes'])
            atomic_json(self.ledger_path, ledger)
            return ledger

    def reconcile_dead_reservations(self):
        """Explicit resume audit, retaining all incomplete/failed bytes on disk."""
        import psutil
        with self.locked():
            ledger = self._read()
            for key, row in list(ledger['reservations'].items()):
                alive = False
                try:
                    alive = psutil.Process(row['pid']).create_time() == row['process_create_time']
                except psutil.NoSuchProcess:
                    pass
                if not alive:
                    del ledger['reservations'][key]
                    ledger['history'].append({'UTC': now(), 'event': 'dead_writer_reservation_reconciled',
                                               'id': key, 'reservation': row,
                                               'failed_files_deleted': False})
            ledger['usage'] = self.usage()
            atomic_json(self.ledger_path, ledger)
            return ledger

    @contextmanager
    def artifact(self, path, maximum_bytes, category='permanent'):
        """Bounded atomic file writer; temporary extent is reserved before open.

        Existing committed copies are included by usage(); a concurrent atomic
        replacement therefore needs an additional full-file reservation.
        """
        path = Path(path).resolve()
        if not path.is_relative_to(self.data_root):
            raise ValueError('artifact outside authorized data root')
        if path.is_relative_to(self.scratch_root) != (category == 'scratch'):
            raise ValueError('artifact category/path mismatch')
        with self.reserve(str(path), int(maximum_bytes) + 4096, category):
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
            with BoundedFile(temp, maximum_bytes) as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(path)

    def acquire(self, label, maximum_bytes, category='permanent'):
        maximum_bytes = int(maximum_bytes)
        if category not in ('permanent', 'scratch') or maximum_bytes <= 0:
            raise ValueError('positive reservation and permanent/scratch category required')
        import psutil
        with self.locked():
            ledger = self._read()
            usage = self.usage()
            active = ledger['reservations']
            totals = {c: sum(r['maximum_bytes'] for r in active.values() if r['category'] == c)
                      for c in ('permanent', 'scratch')}
            total_reserved = sum(totals.values())
            required = maximum_bytes + METADATA_MARGIN
            limit = PERMANENT if category == 'permanent' else SCRATCH
            violations = []
            if usage[category + '_bytes'] + totals[category] + required > limit:
                violations.append(category + '_allocation')
            if usage['total_bytes'] + total_reserved + required > HARD:
                violations.append('hard_total')
            if total_reserved + required > usage['filesystem_available_bytes']:
                violations.append('actual_filesystem_available')
            if violations:
                event = {'UTC': now(), 'event': 'reservation_blocked', 'label': label,
                         'maximum_bytes': maximum_bytes, 'category': category,
                         'reasons': violations, 'usage': usage}
                ledger['history'].append(event)
                atomic_json(self.ledger_path, ledger)
                raise StorageBudgetBlock(json.dumps(event))
            key = uuid.uuid4().hex
            active[key] = {'label': label, 'maximum_bytes': maximum_bytes,
                           'category': category, 'pid': os.getpid(),
                           'process_create_time': psutil.Process().create_time(), 'UTC': now()}
            ledger['usage'] = usage
            ledger['history'].append({'UTC': now(), 'event': 'reserve', 'id': key, **active[key]})
            atomic_json(self.ledger_path, ledger)
            return key

    def release(self, key, status='complete'):
        with self.locked():
            ledger = self._read()
            reservation = ledger['reservations'].pop(key)
            usage = self.usage()
            ledger['history'].append({'UTC': now(), 'event': 'release', 'id': key,
                                      'status': status, 'reservation': reservation, 'usage': usage})
            ledger['usage'] = usage
            ledger['peak_total_bytes'] = max(ledger['peak_total_bytes'], usage['total_bytes'])
            atomic_json(self.ledger_path, ledger)
            if usage['total_bytes'] > HARD or usage['scratch_bytes'] > SCRATCH or usage['permanent_bytes'] > PERMANENT:
                raise StorageBudgetBlock('actual task usage violates allocation')

    @contextmanager
    def reserve(self, label, maximum_bytes, category='permanent'):
        key = self.acquire(label, maximum_bytes, category)
        try:
            yield key
        except BaseException:
            self.release(key, 'failed_retained')
            raise
        else:
            self.release(key)

    def write(self, path, maximum_bytes, callback, category='permanent'):
        path = Path(path).resolve()
        if not path.is_relative_to(self.data_root):
            raise ValueError('budget writer destination outside task data root')
        expected = path.is_relative_to(self.scratch_root)
        if expected != (category == 'scratch'):
            raise ValueError('scratch category must match scratch path')
        with self.reserve(str(path), maximum_bytes, category):
            path.parent.mkdir(parents=True, exist_ok=True)
            return callback(path)
