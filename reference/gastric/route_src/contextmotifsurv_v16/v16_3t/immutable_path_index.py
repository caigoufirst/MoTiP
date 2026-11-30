"""Exact lexical ancestor/descendant checks over the current immutable roots.

Only the pure path comparison is indexed. The caller must still validate the
current inventory, reservation, route and filesystem objects under its lock.
The cache key contains every current root name; addition/removal/rename cannot
reuse a different index. Values are not cached as proof of inventory validity.
"""
from functools import lru_cache
from itertools import chain
from pathlib import Path
import time

from .budget_inventory import require_unsealed as ORIGINAL
from .efficiency_metrics import record

POLICY = 'v16_3t_exact_immutable_path_index.1'
_END = object()
_MISSING = object()


@lru_cache(maxsize=4)
def _index(roots):
    started = time.monotonic()
    tree = {}
    for root in roots:
        path, node = Path(root), tree
        # The anchor distinguishes relative '.', '/', and POSIX '//'.
        for part in (path.anchor, *path.parts):
            node = node.setdefault(part, {})
        node[_END] = True
    record('immutable_path_index_build', time.monotonic() - started)
    return tree


def _overlaps(path, tree):
    path, node = Path(path), tree
    for part in (path.anchor, *path.parts):
        if _END in node:
            return True
        if part not in node:
            return False
        node = node[part]
    # A terminal is equality; remaining descendants mean path is their ancestor.
    return bool(node)


def require_unsealed(paths, seals):
    started = time.monotonic()
    try:
        if type(seals) is not dict:
            # Preserve legacy iterator/custom-container semantics.
            return ORIGINAL(paths, seals)
        paths = iter(paths)
        first = next(paths, _MISSING)
        if first is _MISSING or not seals:
            return
        targets = chain((first,), paths)
        roots = tuple(seals)
        if any(type(root) is not str for root in roots):
            return ORIGINAL(targets, seals)
        before = _index.cache_info().hits
        tree = _index(roots)
        if _index.cache_info().hits > before:
            record('immutable_path_index_reuse', 0)
        for path in targets:
            if _overlaps(path, tree):
                raise ValueError('write/delete/rename overlaps immutable sealed WSI: ' + str(path))
    finally:
        record('immutable_path_index_guard', time.monotonic() - started)
