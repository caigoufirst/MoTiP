"""Explicit visual-review writes beside cached completed WSI metadata.

Use only in a resource-admitted review process with the current hash-bound
budget backend installed. This module neither inspects images nor grants a
review. It calls the original author-attestation writer unchanged. A crash
leaves this one manifest fully scanned, never an understated cached byte sum.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import hashlib
import os
import re
import stat
import uuid

import psutil

from . import visual_review
from .budget import now
from .budget_inventory import encoded, require_no_symlink, stamp
from .budget_history_patch import inventory_with_directories
from .closed_metadata_budget import (ClosedMetadataBudget, INVENTORY_KEY,
                                     no_writable_handles, sha)
from .failed_result_inventory import INVENTORY_FIELDS

WINDOWS = 'explicit_visual_review_cache_windows'
SCHEMA = 'v16_3t_explicit_visual_review_cache_window.1'


def _review_path(relative):
    return (relative.parts[0] == 'visual_review_attempts'
            or len(relative.parts) == 1 and
            (relative.name == 'visual_review.json'
             or re.fullmatch(r'visual_review\.json\.[0-9]+\.tmp', relative.name)))


def _protected_digest(root):
    """Preserve every non-review descendant, including control/science receipts."""
    digest = hashlib.sha256()
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        names.sort()
        for name in dirs + names:
            path = Path(directory) / name
            relative = path.relative_to(root)
            value = path.lstat()
            if (not (stat.S_ISDIR(value.st_mode) or stat.S_ISREG(value.st_mode))
                    or stat.S_ISREG(value.st_mode) and value.st_nlink != 1):
                raise ValueError('review manifest contains nonregular/shared entry: ' + str(path))
            if not _review_path(relative):
                digest.update(encoded([str(relative), stamp(value)]) + b'\n')
        if Path(directory) == root:
            dirs[:] = [name for name in dirs if name != 'visual_review_attempts']
    return digest.hexdigest()


def _context(ctx):
    budget = ctx.budget
    if not isinstance(budget, ClosedMetadataBudget):
        raise ValueError('explicit review requires the current hash-bound budget backend')
    root = budget.directory / 'wsis' / ctx.wsi_id
    if ctx.manifest_dir != root:
        raise ValueError('review manifest does not match the budget WSI')
    require_no_symlink(root, budget.data_root)
    budget._quiescent_host()  # Namespace check only; no global quiescence needed.
    return budget, root


def _require_no_target_reservations(ledger, root):
    for row in ledger['reservations'].values():
        label = Path(row['label'])
        if label.is_absolute() and (label.is_relative_to(root) or root.is_relative_to(label)):
            raise ValueError('review target still has an outstanding writer reservation')


def _save_transition(budget, ledger, event, ticket, **details):
    ledger['history'].append(dict(UTC=now(), event=event, window=ticket['id'],
        wsi_id=ticket['wsi_id'], root=ticket['root'], helper_sha256=ticket['helper_sha256'], **details))
    # One live scan, with all unrelated reservations retained. Comparing two
    # whole-project scans while production is writing would be invalid.
    usage = budget._usage(ledger)
    ledger['usage'] = usage
    budget._save(ledger, usage)  # Original quota/physical-space/metadata preflight.


def _begin(budget, root, wsi):
    name = str(root)
    with budget.locked():
        ledger = budget._read()
        if name in ledger.get(WINDOWS, {}):
            raise ValueError('another or interrupted review window exists; recover explicitly')
        saved = ledger.get(INVENTORY_KEY, {}).get(name)
        if saved is None:
            return None  # BR/uncached metadata retains its original write behavior.
        budget._all_immutable(ledger)
        _require_no_target_reservations(ledger, root)
        no_writable_handles([root])
        current = inventory_with_directories(root)
        if (any(current[key] != saved[key] for key in INVENTORY_FIELDS)
                or sha(root / 'checkpoint.json') != saved['checkpoint_sha256']
                or sha(root / 'delivery_closure.json') != saved['closure_sha256']):
            raise ValueError('cached metadata changed before explicit visual review')
        ticket = dict(schema=SCHEMA, id=uuid.uuid4().hex, UTC=now(),
            pid=os.getpid(), create_time=psutil.Process().create_time(), wsi_id=wsi,
            root=name, previous_inventory=deepcopy(saved),
            protected_stat_digest=_protected_digest(root),
            helper_sha256=sha(__file__), original_review_sha256=sha(visual_review.__file__))
        del ledger[INVENTORY_KEY][name]
        ledger.setdefault(WINDOWS, {})[name] = ticket
        _save_transition(budget, ledger, 'explicit_visual_review_uncache', ticket)
        return ticket


def _finish(budget, root, ticket, *, recovered=False):
    name = str(root)
    with budget.locked():
        ledger = budget._read()
        if ledger.get(WINDOWS, {}).get(name) != ticket or name in ledger.get(INVENTORY_KEY, {}):
            raise ValueError('explicit review window ownership/inventory changed')
        if ticket['schema'] != SCHEMA or ticket['root'] != name:
            raise ValueError('invalid explicit review window')
        _require_no_target_reservations(ledger, root)
        no_writable_handles([root])
        saved = ticket['previous_inventory']
        if (sha(root / 'checkpoint.json') != saved['checkpoint_sha256']
                or sha(root / 'delivery_closure.json') != saved['closure_sha256']
                or _protected_digest(root) != ticket['protected_stat_digest']):
            raise ValueError('non-review metadata changed; leave manifest uncached for diagnosis')
        proposed = budget._collect(ledger, [ticket['wsi_id']])
        ledger[INVENTORY_KEY][name] = proposed[name]
        del ledger[WINDOWS][name]
        if not ledger[WINDOWS]:
            del ledger[WINDOWS]
        _save_transition(budget, ledger, 'explicit_visual_review_recache', ticket,
            recovered_dead_owner=recovered, charged_bytes=proposed[name]['charged_bytes'],
            stat_digest=proposed[name]['stat_digest'], scientific_control_unchanged=True)


class _ReviewBudget:
    def __init__(self, budget, root):
        self._budget, self._root = budget, root

    def artifact(self, path, maximum_bytes, category='permanent'):
        path = Path(os.path.abspath(path))
        if (category != 'permanent' or not path.is_relative_to(self._root)
                or path == self._root or not _review_path(path.relative_to(self._root))):
            raise ValueError('review writer may only publish original visual-review receipts')
        return self._budget.artifact(path, maximum_bytes, category)


class _ReviewContext:
    def __init__(self, ctx, budget, root):
        self._ctx = ctx
        self.budget = _ReviewBudget(budget, root)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


@contextmanager
def _review_window(ctx):
    budget, root = _context(ctx)
    ticket = _begin(budget, root, ctx.wsi_id)
    try:
        yield _ReviewContext(ctx, budget, root)
    except BaseException as original:
        if ticket is not None:
            try:
                _finish(budget, root, ticket)
            except BaseException as cleanup:
                original.add_note('review cache remains fully scanned; explicit recovery required: ' + repr(cleanup))
        raise
    else:
        if ticket is not None:
            _finish(budget, root, ticket)


def record_visual_review(ctx, *, author, reviewed_images, observations, review_method,
                         direct_image_inspection_performed, technical_visual_review_passed,
                         review_UTC, tool_evidence=None):
    """Same original attestation contract; no automatic image inspection or pass."""
    with _review_window(ctx) as review_ctx:
        return visual_review.record_visual_review(review_ctx, author=author,
            reviewed_images=reviewed_images, observations=observations, review_method=review_method,
            direct_image_inspection_performed=direct_image_inspection_performed,
            technical_visual_review_passed=technical_visual_review_passed,
            review_UTC=review_UTC, tool_evidence=tool_evidence)


def recover_interrupted_review_cache(ctx):
    """Explicit dead-owner recovery; no image-review receipt is created or changed.

    Use the original dead-reservation reconciliation first if any target write
    reservation remains. Protected metadata changes require diagnosis, not this
    recovery. Never steal a live owner's window or clean up its files.
    """
    budget, root = _context(ctx)
    with budget.locked():
        ticket = deepcopy(budget._read().get(WINDOWS, {}).get(str(root)))
    if ticket is None:
        raise ValueError('no interrupted explicit review window')
    try:
        if psutil.Process(ticket['pid']).create_time() == ticket['create_time']:
            raise ValueError('review window owner is still alive')
    except psutil.NoSuchProcess:
        pass
    _finish(budget, root, ticket, recovered=True)
    return {'recovered': True, 'wsi_id': ctx.wsi_id, 'image_review_claimed': False}
