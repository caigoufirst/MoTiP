"""Reuse ledger metadata only inside one held lock, with all path guards intact."""
import os

from . import inference_parallel_lean as primary
from . import inference_parallel_spill_lean as spill
from .budget_inventory import require_no_symlink, require_unsealed
from .budget_transaction import acquire_many
from .cpu_write_batch import BudgetContextProxy


class _Entry:
    def __enter__(self):
        if self.started or self.closed:
            raise ValueError('tile budget cannot be reused')
        self.started = True
        try:
            if hasattr(self, 'groups'):
                groups = list(self.groups)
                requests = [(str(self.groups[g]['scope']), self.maxima[g],
                             self.groups[g]['category']) for g in groups]
            else:
                groups = ['permanent', 'scratch']
                requests = [(str(self.scopes[g]), self.maxima[g], g) for g in groups]
            self.reservations.update(zip(groups, acquire_many(self.parent, requests)))
            with self.parent.locked():
                ledger = self.parent._read()
                immutable = self.parent._all_immutable(ledger)
                for path, row in self.plan.items():
                    self._guard_locked([path, row['temporary']], row.get('group', row['category']),
                                       ledger=ledger, immutable=immutable)
            return BudgetContextProxy(self.ctx, self)
        except BaseException as error:
            self._release('failed_retained', error)
            self.closed = True
            raise


class PrimaryTileBudget(_Entry, primary.TileWriteBudget):
    def _guard_locked(self, paths, category, *, ledger=None, immutable=None):
        if os.getpid() != self.owner_pid or not self.started or self.closed:
            raise ValueError('tile allocation is outside its owning active process')
        if ledger is None:
            ledger = self.parent._read()
        saved = ledger['reservations'].get(self.reservations.get(category))
        if (saved is None or saved['pid'] != self.owner_pid or saved['category'] != category
                or saved['maximum_bytes'] != self.maxima[category]
                or saved.get('process_create_time') != self.owner_create_time):
            raise ValueError('tile parent reservation disappeared or changed')
        device = self.ctx.data_root.stat().st_dev
        if device != self.device:
            raise ValueError('tile reservation filesystem changed')
        if hasattr(self.parent, 'root_for') and (saved.get('root') != str(self.ctx.data_root)
                or saved.get('filesystem_device') != device
                or saved.get('path') != str(self.scopes[category])):
            raise ValueError('tile reservation root, device or scope changed')
        if immutable is None:
            immutable = self.parent._all_immutable(ledger)
        for path in paths:
            require_no_symlink(path, self.ctx.data_root)
            if hasattr(self.parent, 'resolve_path') and self.parent.resolve_path(path, category) != path:
                raise ValueError('tile path changed its physical route/category')
            require_unsealed([path], immutable)
            self._regular_or_absent(path)


class SpillTileBudget(_Entry, spill.TileWriteBudget):
    def _guard_locked(self, paths, group, *, ledger=None, immutable=None):
        if os.getpid() != self.owner_pid or not self.started or self.closed:
            raise ValueError('tile allocation is outside its owning active process')
        if ledger is None:
            ledger = self.parent._read()
        definition = self.groups[group]
        category, root = definition['category'], definition['root']
        saved = ledger['reservations'].get(self.reservations.get(group))
        if (saved is None or saved['pid'] != self.owner_pid or saved['category'] != category
                or saved['maximum_bytes'] != self.maxima[group]
                or saved['process_create_time'] != self.owner_create_time
                or saved['filesystem_device'] != definition['device']
                or saved['root'] != str(root) or saved['path'] != str(definition['scope'])):
            raise ValueError('tile parent reservation disappeared or changed')
        if root.stat().st_dev != definition['device']:
            raise ValueError('tile reservation filesystem changed')
        if immutable is None:
            immutable = self.parent._all_immutable(ledger)
        for path in paths:
            if (self.parent.resolve_path(path, category) != path or self.parent.root_for(path) != root
                    or self.parent.category_for(path) != category):
                raise ValueError('tile path changed its physical root/category')
            require_unsealed([path], immutable)
            self._regular_or_absent(path)
