"""Explicitly adopted inventories for closed, completed-WSI control trees.

The new ledger marker rejects old allocators. Active trees and all scratch
remain fully scanned; immutable descendants get a full stat audit at every
existing WSI boundary. Scientific completion is never inferred by this module.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import re
import stat

import psutil

from .locked_metadata_budget import LockedMetadataBudget, OriginalBudget
from .multiroot_budget import POLICY_KEY, POLICY_SCHEMA as OLD_SCHEMA
from .budget import NS, now
from .budget_history_patch import WSI_PATTERN, inventory_with_directories
from .budget_inventory import require_no_symlink, require_unsealed, stamp
from .failed_result_inventory import INVENTORY_FIELDS
from .single_pass_budget import ACCOUNTING_FIELDS

SCHEMA = 'v16_3t_multi_root_closed_metadata_policy.1'
INVENTORY_KEY = 'closed_metadata_inventory'
ENTRY_SCHEMA = 'v16_3t_closed_completed_wsi_metadata.1'
LOG_KINDS = ('cpu_pool', 'parallel_graph', 'parallel_instances', 'inference')
BR = 'TCGA-BR-7703-01Z-00-DX1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def no_writable_handles(roots):
    """Boundary-only host /proc check, including shared writable mappings.

    No live FD is closed or process signalled. The project permits only Python
    writers; unrelated same-user sshd may be non-dumpable and is not a project
    writer. Inaccessible same-user Python fails closed. The API contract forbids
    external raw writes and also requires zero live reservations at admission.
"""
    roots = tuple(map(Path, roots))
    if not roots:
        return
    def covered(value):
        value = value.removesuffix(' (deleted)')
        return value.startswith('/') and any(Path(value).is_relative_to(root) for root in roots)
    for process in psutil.process_iter():
        try:
            if process.uids().real != os.getuid() or 'python' not in process.name().lower():
                continue
            base = Path('/proc') / str(process.pid)
            for fd in (base / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if not covered(target):
                        continue
                    info = (base / 'fdinfo' / fd.name).read_text()
                    flags = next(int(line.split()[1], 8) for line in info.splitlines() if line.startswith('flags:'))
                    if flags & os.O_ACCMODE in (os.O_WRONLY, os.O_RDWR):
                        raise ValueError('metadata writer still open: PID %s FD %s' % (process.pid, fd.name))
                except FileNotFoundError:
                    continue
            for line in (base / 'maps').read_text().splitlines():
                fields = line.split(None, 5)
                if len(fields) == 6 and fields[1][1:4] == 'w-s' and covered(fields[5]):
                    raise ValueError('shared writable metadata mapping still alive: PID ' + str(process.pid))
        except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
            continue
        except (psutil.AccessDenied, PermissionError) as error:
            raise RuntimeError('cannot prove metadata writers are closed in host namespace: PID %s %s: %r' %
                               (process.pid, process.name(), error)) from error


class ClosedMetadataBudget(LockedMetadataBudget):
    @classmethod
    def validate_marker(cls, ledger):
        marker = ledger.get(POLICY_KEY)
        if isinstance(marker, dict) and marker.get('schema') == SCHEMA:
            if (marker.get('closed_metadata_inventory') is not True
                    or marker.get('active_entries_statted_each_call') is not True
                    or marker.get('scratch_cached') is not False
                    or marker.get('full_boundary_stat_audit_required') is not True
                    or marker.get('old_allocators_rejected') is not True
                    or not isinstance(ledger.get(INVENTORY_KEY), dict)):
                raise ValueError('invalid closed-metadata policy')
            super().validate_marker({**ledger, POLICY_KEY: {**marker, 'schema': OLD_SCHEMA}})
            return marker
        if ledger.get(INVENTORY_KEY):
            raise ValueError('closed metadata inventory lacks its fail-closed policy')
        return super().validate_marker(ledger)

    def _allowed_roots(self, wsi):
        if not re.fullmatch(WSI_PATTERN, wsi) or wsi == BR:
            raise ValueError('only completed development WSI metadata; shared BR context excluded')
        return (self.directory / 'wsis' / wsi,
                *(self.data_root / 'logs' / NS / kind / wsi for kind in LOG_KINDS))

    def _build_immutable(self, ledger):
        roots = self._build_result_roots(ledger)
        if ledger.get(INVENTORY_KEY):
            self.validate_marker(ledger)
        for name, value in ledger.get(INVENTORY_KEY, {}).items():
            path = require_no_symlink(name, self.data_root)
            wsi = value.get('wsi_id', '')
            result = str(self._route_root(wsi) / 'results' / NS / 'wsis' / wsi)
            seal = ledger.get('sealed_wsi_inventory', {}).get(result)
            if (path not in self._allowed_roots(wsi) or str(path) != name
                    or value.get('schema') != ENTRY_SCHEMA or seal is None
                    or value.get('result_root') != result
                    or value.get('result_stat_digest') != seal.get('stat_digest')
                    or value.get('category') != 'permanent'
                    or value.get('writers_closed_checked') is not True
                    or type(value.get('charged_bytes')) is not int or value['charged_bytes'] < 0):
                raise ValueError('closed metadata must bind an unchanged completed result seal')
            # These exact manifest/WSI and log-kind/WSI roots are disjoint
            # from routed results and from each other by construction.
            if name in roots:
                raise ValueError('duplicate immutable metadata root')
            roots[name] = value
        return roots

    def _all_immutable(self, ledger):
        return self._memoized_roots(ledger, self._build_immutable)

    def _admit_label(self, ledger, label, category):
        # Legacy inference log writers use a finite pathless label. Resolve its
        # WSI before admission so that it cannot reopen an inventoried log tree.
        scope = super()._admit_label(ledger, label, category)
        if (ledger.get(INVENTORY_KEY) and scope.get('audited_scope') == 'logs/inference'):
            wsi = os.environ.get('V16_3T_WSI', '')
            if not re.fullmatch(WSI_PATTERN, wsi):
                raise ValueError('pathless inference log requires exact owning WSI')
            require_unsealed([self.data_root / 'logs' / NS / 'inference' / wsi], self._all_immutable(ledger))
        return scope

    def _check_metadata(self, ledger):
        for root, saved in ledger.get(INVENTORY_KEY, {}).items():
            wsi = saved['wsi_id']
            manifest = self.directory / 'wsis' / wsi
            if (sha(manifest / 'checkpoint.json') != saved['checkpoint_sha256']
                    or sha(manifest / 'delivery_closure.json') != saved['closure_sha256']):
                raise ValueError('closed WSI control evidence changed: ' + wsi)
            current = inventory_with_directories(root)
            if any(current[key] != saved[key] for key in INVENTORY_FIELDS):
                raise ValueError('closed metadata descendant changed: ' + root)

    def _usage(self, ledger, *, full=False):
        if full:
            self._check_metadata(ledger)
        return super()._usage(ledger, full=full)

    def _quiescent_host(self, *, old_allocators_stopped=False, bridge=None):
        if self.data_root == OriginalBudget.PRIMARY:
            if os.readlink('/proc/self/ns/pid') != 'pid:[4026531836]':
                raise ValueError('metadata adoption requires the verified host PID namespace')
        if old_allocators_stopped:
            # A verified transition bridge only holds CUDA and writes already
            # allocated fixed-size records; it never reads/writes the ledger.
            allowed = {} if bridge is None else {row['pid']:row for row in bridge.nonallocators()}
            for process in psutil.process_iter():
                try:
                    if process.pid == os.getpid() or process.uids().real != os.getuid():
                        continue
                    if process.pid in allowed and process.create_time() == allowed[process.pid]['create_time']:
                        continue
                    if 'python' in process.name().lower() and Path(process.cwd()).is_relative_to(self.source_root):
                        raise ValueError('another route Python prevents allocator cutover: ' + str(process.pid))
                except psutil.NoSuchProcess:
                    continue
                except psutil.AccessDenied as error:
                    raise RuntimeError('cannot establish all old allocators stopped') from error

    def _collect(self, ledger, wsis):
        proposed = deepcopy(ledger.get(INVENTORY_KEY, {}))
        pending = []
        for wsi in sorted(set(wsis)):
            if wsi == BR:
                continue
            paths = self._allowed_roots(wsi)
            result = self._route_root(wsi) / 'results' / NS / 'wsis' / wsi
            seal = ledger.get('sealed_wsi_inventory', {}).get(str(result))
            if seal is None:
                raise ValueError('metadata caching requires an existing completed result seal')
            self._check_seal_references(result, seal)
            state = json.loads((paths[0] / 'checkpoint.json').read_text())
            if (state.get('wsi_id') != wsi or state.get('status') != 'complete'
                    or state.get('formal_Q') != 'measured'):
                raise ValueError('WSI control checkpoint is not completed/measured')
            common = dict(schema=ENTRY_SCHEMA, wsi_id=wsi, category='permanent',
                result_root=str(result), result_stat_digest=seal['stat_digest'],
                checkpoint_sha256=sha(paths[0] / 'checkpoint.json'),
                closure_sha256=sha(paths[0] / 'delivery_closure.json'), writers_closed_checked=True)
            for path in paths:
                if str(path) in proposed or not path.exists():
                    continue
                require_no_symlink(path, self.data_root)
                pending.append((path, common))
        no_writable_handles([path for path, _ in pending])
        for path, common in pending:
            before = stamp(path.lstat())
            for directory, dirs, names in os.walk(path, followlinks=False):
                for name in dirs + names:
                    child = Path(directory) / name
                    value = child.lstat()
                    if (not (stat.S_ISDIR(value.st_mode) or stat.S_ISREG(value.st_mode))
                            or stat.S_ISREG(value.st_mode) and value.st_nlink != 1):
                        raise ValueError('nonregular/shared metadata cannot be cached: ' + str(child))
            inventory = inventory_with_directories(path)
            if before != stamp(path.lstat()):
                raise ValueError('metadata tree changed during closure inventory')
            proposed[str(path)] = {**inventory, **common, 'root_stamp': before, 'UTC': now()}
        no_writable_handles([path for path, _ in pending])
        return proposed

    def adopt_closed_metadata_quiescent(self, *, bridge=None):
        """Initial cutover only: every old controller/allocator must be gone."""
        self._quiescent_host(old_allocators_stopped=True, bridge=bridge)
        with self.locked():
            ledger = self._read()
            if ledger['reservations']:
                raise ValueError('metadata policy adoption requires zero live reservations')
            if ledger[POLICY_KEY]['schema'] == SCHEMA:
                raise ValueError('metadata policy already adopted; do not repeat cutover')
            old_full, old_cached = self._usage(ledger, full=True), self._usage(ledger)
            marker = {**ledger[POLICY_KEY], 'schema': SCHEMA,
                'closed_metadata_inventory': True, 'active_entries_statted_each_call': True,
                'scratch_cached': False, 'full_boundary_stat_audit_required': True,
                'old_allocators_rejected': True, 'metadata_adoption_UTC': now()}
            wsis = [Path(root).name for root in ledger.get('sealed_wsi_inventory', {})]
            inventories = self._collect(ledger, wsis)
            candidate = {**ledger, POLICY_KEY: marker, INVENTORY_KEY: inventories}
            new_full, new_cached = self._usage(candidate, full=True), self._usage(candidate)
            if any(any(item[key] != old_full[key] for key in ACCOUNTING_FIELDS)
                   for item in (old_cached, new_full, new_cached)):
                raise ValueError('metadata adoption requires exact old/new full/cached five-account equality')
            candidate['history'].append({'UTC': now(), 'event': 'closed_metadata_policy_adoption',
                'roots': len(inventories), 'five_accounts_equal': True, 'scientific_results_changed': False})
            candidate['usage'] = new_full
            self._save(candidate, new_full)
            return candidate

    def seal_closed_metadata(self, wsi):
        """Call after original delivery, summary and child/writer cleanup."""
        self._quiescent_host()
        with self.locked():
            ledger = self._read()
            if ledger[POLICY_KEY]['schema'] != SCHEMA or ledger['reservations']:
                raise ValueError('closed metadata requires adopted policy and quiescent writers')
            proposed = self._collect(ledger, [wsi])
            if proposed == ledger[INVENTORY_KEY]:
                return ledger
            full = self._usage(ledger, full=True)
            candidate = {**ledger, INVENTORY_KEY: proposed}
            cached = self._usage(candidate)
            if any(full[key] != cached[key] for key in ACCOUNTING_FIELDS):
                raise ValueError('closed metadata/full inventory mismatch')
            candidate['history'].append({'UTC': now(), 'event': 'closed_WSI_metadata_inventory',
                'wsi_id': wsi, 'five_accounts_equal': True, 'roots': len(proposed)})
            candidate['usage'] = full
            self._save(candidate, full)
            return candidate

    def rollback_closed_metadata_quiescent(self, *, bridge=None):
        self._quiescent_host(old_allocators_stopped=True, bridge=bridge)
        with self.locked():
            ledger = self._read()
            if ledger['reservations'] or ledger[POLICY_KEY]['schema'] != SCHEMA:
                raise ValueError('rollback requires adopted policy and zero writers')
            full, cached = self._usage(ledger, full=True), self._usage(ledger)
            if any(full[key] != cached[key] for key in ACCOUNTING_FIELDS):
                raise ValueError('rollback accounting mismatch')
            candidate = deepcopy(ledger)
            candidate.setdefault('retired_closed_metadata_inventories', []).append(candidate.pop(INVENTORY_KEY))
            candidate[POLICY_KEY]['schema'] = OLD_SCHEMA
            for key in ('closed_metadata_inventory', 'active_entries_statted_each_call', 'scratch_cached',
                        'full_boundary_stat_audit_required', 'old_allocators_rejected', 'metadata_adoption_UTC'):
                candidate[POLICY_KEY].pop(key, None)
            OriginalBudget.validate_marker.__func__(type(self), candidate)
            old = self._usage(candidate)
            if any(full[key] != old[key] for key in ACCOUNTING_FIELDS):
                raise ValueError('old allocator rollback byte accounting differs')
            candidate['history'].append({'UTC': now(), 'event': 'closed_metadata_quiescent_rollback',
                'scientific_files_changed': False, 'inventories_retained': True})
            candidate['usage'] = full
            self._save(candidate, full)
            return candidate
