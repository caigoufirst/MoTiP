"""Explicit storage-only context for primary-first, whole-WSI placement.

Scientific TaskContext and existing receipts remain unchanged. Import/lookup is
read-only; only the controller's admission function creates an immutable route.
"""
from pathlib import Path
import json
import os
import stat

from .budget import NS, HARD, METADATA_MARGIN, now
from .budget_inventory import require_no_symlink
from .context import TaskContext as ScientificTaskContext, DATA_ROOT, digest

PRIMARY_ROOT = DATA_ROOT
OVERFLOW_ROOT = Path('/data/yixuandai/contextmotifsurv_v16_3t_overflow')
POLICY_SCHEMA = 'v16_3t_storage_policy.2'
ROUTE_SCHEMA = 'v16_3t_storage_route.1'
FLOOR = 50_000_000_000


def policy_path(primary):
    return Path(primary) / 'manifests' / NS / 'storage_policy_v2.json'


def read_policy(primary):
    primary = Path(primary)
    path = policy_path(primary)
    if not path.exists():
        return None
    require_no_symlink(path, primary)
    observed = path.lstat()
    if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1:
        raise ValueError('storage policy must be an unshared regular file')
    policy = json.loads(path.read_text())
    if (policy.get('schema') != POLICY_SCHEMA
            or policy.get('primary_root') != str(primary)
            or primary != PRIMARY_ROOT
            or policy.get('overflow_root') != str(OVERFLOW_ROOT)
            or policy.get('primary_bulk_floor_bytes') != FLOOR
            or policy.get('hard_limit_bytes') != HARD
            or policy.get('control_metadata_may_use_headroom') is not True
            or policy.get('whole_WSI_route') is not True
            or type(policy.get('primary_wsi_admission_margin_bytes')) is not int
            or policy['primary_wsi_admission_margin_bytes'] < FLOOR):
        raise ValueError('unauthorized or changed storage placement policy')
    return policy


def read_route(primary, wsi_id):
    primary = Path(primary)
    if not wsi_id or Path(wsi_id).name != wsi_id or wsi_id in ('.', '..'):
        raise ValueError('invalid WSI storage identity')
    path = primary / 'manifests' / NS / 'wsis' / wsi_id / 'storage_route.json'
    policy = read_policy(primary)
    alternate = [OVERFLOW_ROOT / 'results' / NS / 'wsis' / wsi_id,
                 OVERFLOW_ROOT / 'scratch' / NS / wsi_id]
    if not path.exists():
        if any(p.exists() or p.is_symlink() for p in alternate):
            raise ValueError('overflow WSI assets exist without immutable storage route')
        return None
    require_no_symlink(path, primary)
    observed = path.lstat()
    if not stat.S_ISREG(observed.st_mode) or observed.st_nlink != 1:
        raise ValueError('storage route must be an unshared regular file')
    row = json.loads(path.read_text())
    if (policy is None or row.get('schema') != ROUTE_SCHEMA
            or row.get('namespace') != NS or row.get('wsi_id') != wsi_id
            or row.get('root_id') not in ('primary', 'overflow')
            or row.get('policy_sha256') != digest(policy_path(primary))):
        raise ValueError('invalid or changed immutable WSI storage route')
    root = primary if row['root_id'] == 'primary' else OVERFLOW_ROOT
    expected = {'result_dir': root / 'results' / NS / 'wsis' / wsi_id,
                'scratch_dir': root / 'scratch' / NS / wsi_id}
    for key, value in expected.items():
        if row.get(key) != str(value):
            raise ValueError('WSI route path does not match authorized root: ' + key)
        require_no_symlink(value, root)
    if root == primary and any(p.exists() or p.is_symlink() for p in alternate):
        raise ValueError('primary route conflicts with overflow WSI assets')
    if root != primary:
        old = [primary / 'results' / NS / 'wsis' / wsi_id,
               primary / 'scratch' / NS / wsi_id]
        if any(p.exists() and any(p.iterdir()) for p in old):
            raise ValueError('WSI assets split across roots without migration')
    return row


class TaskContext(ScientificTaskContext):
    def __post_init__(self):
        super().__post_init__()
        row = read_route(self.data_root, self.wsi_id)
        object.__setattr__(self, '_storage_route', row)

    @property
    def bulk_root(self):
        return OVERFLOW_ROOT if self._storage_route and self._storage_route['root_id'] == 'overflow' else self.data_root

    @property
    def result_dir(self):
        return self.bulk_root / 'results' / NS / 'wsis' / self.wsi_id

    @property
    def scratch_dir(self):
        return self.bulk_root / 'scratch' / NS / self.wsi_id


def storage_binding(ctx):
    row = read_route(ctx.data_root, ctx.wsi_id)
    if row is None:
        raise ValueError('versioned storage runner requires a frozen route')
    if row != ctx._storage_route:
        raise ValueError('storage route changed after context construction')
    marker = ctx.budget._read().get('multi_root_storage_policy')
    if not marker or marker.get('policy_sha256') != digest(policy_path(ctx.data_root)):
        raise ValueError('storage runner policy has not been adopted by the shared allocator')
    route = ctx.manifest_dir / 'storage_route.json'
    from . import multiroot_budget
    return {'policy_path': str(policy_path(ctx.data_root)),
            'policy_sha256': digest(policy_path(ctx.data_root)),
            'route_path': str(route), 'route_sha256': digest(route),
            'storage_context_sha256': digest(__file__),
            'multiroot_budget_sha256': digest(multiroot_budget.__file__)}


def evidence_root(ctx, path):
    """Read-only evidence guard for primary controls and this WSI's bulk root."""
    path = Path(os.path.abspath(path))
    bulk = getattr(ctx, 'bulk_root', ctx.data_root)
    if path.is_relative_to(ctx.data_root):
        require_no_symlink(path, ctx.data_root)
        return ctx.data_root
    if bulk != ctx.data_root and any(path.is_relative_to(root) for root in
                                    (ctx.result_dir, ctx.scratch_dir)):
        require_no_symlink(path, bulk)
        return bulk
    raise ValueError('evidence outside this WSI authorized roots')


def choose_root(started, available, reserved, n_patches, policy):
    estimate = max(int(policy['primary_wsi_admission_margin_bytes']), int(n_patches) * 2_000_000)
    fits = available - reserved - estimate - METADATA_MARGIN >= FLOOR
    return ('primary' if started or fits else 'overflow'), estimate, fits


def admit_wsi(ctx):
    """Choose placement before first output; never move a started WSI.

    The extra 50 GB or 2 MB per optical patch is a conservative forecast, not
    a scientific output cap. Per-write filesystem checks remain authoritative.
    """
    budget = ctx.budget
    if 'multi_root_storage_policy' not in budget._read():
        return ctx
    from .setup import json_artifact
    policy = read_policy(ctx.data_root)
    existing = read_route(ctx.data_root, ctx.wsi_id)
    if existing:
        return TaskContext(ctx.task, ctx.data_root, ctx.source_root)
    old_roots = [ctx.data_root / 'results' / NS / 'wsis' / ctx.wsi_id,
                 ctx.data_root / 'scratch' / NS / ctx.wsi_id]
    started = any(p.exists() and any(p.iterdir()) for p in old_roots)
    started |= (ctx.manifest_dir / 'inference_config.json').exists()
    with budget.locked():
        ledger = budget._read()
        fs = os.statvfs(ctx.data_root)
        available = fs.f_bavail * fs.f_frsize
        device = ctx.data_root.stat().st_dev
        reserved = sum(r['maximum_bytes'] for r in ledger['reservations'].values()
                       if r.get('filesystem_device', device) == device)
    root_id, estimate, fits = choose_root(started, available, reserved, ctx.task['n_patches'], policy)
    root = ctx.data_root if root_id == 'primary' else OVERFLOW_ROOT
    row = {'schema': ROUTE_SCHEMA, 'namespace': NS, 'UTC': now(),
           'wsi_id': ctx.wsi_id, 'root_id': root_id,
           'result_dir': str(root / 'results' / NS / 'wsis' / ctx.wsi_id),
           'scratch_dir': str(root / 'scratch' / NS / ctx.wsi_id),
           'policy_sha256': digest(policy_path(ctx.data_root)),
           'selection_reason': 'retain_started_primary' if started else ('primary_has_forecast_headroom' if fits else 'primary_near_reserve_floor'),
           'primary_available_bytes_at_admission': available,
           'primary_reserved_bytes_at_admission': reserved,
           'admission_estimate_bytes': estimate,
           'estimate_is_guaranteed_upper_bound': False,
           'existing_data_moved': False}
    path = ctx.manifest_dir / 'storage_route.json'
    # One controller lock serializes admission. Concurrent callers may read but
    # cannot allocate; reject an unexpected route instead of replacing it.
    if path.exists():
        raise ValueError('WSI route appeared during serialized admission')
    json_artifact(ctx, path, row)
    return TaskContext(ctx.task, ctx.data_root, ctx.source_root)
