"""Actual filesystem capacity, without project-wide or category byte quotas.

Existing routes, finite write reservations, atomic files and science seals stay
binding. Project totals are explicitly unknown, never fabricated as zero.
Old allocators reject the new marker; adoption requires quiescent writers.
"""
from copy import deepcopy
from itertools import islice
import json
import os
import psutil
import time

from .closed_metadata_budget import ClosedMetadataBudget, SCHEMA as LEGACY_SCHEMA, INVENTORY_KEY
from .multiroot_budget import POLICY_KEY, PRIMARY_FLOOR
from .single_pass_budget import ACCOUNTING_FIELDS
from .budget import StorageBudgetBlock, now
from .budget_history_patch import inventory_with_directories
from .failed_result_inventory import INVENTORY_FIELDS
from .efficiency_metrics import record

POLICY = 'v16_3t_actual_filesystem_capacity_only.1'
SCHEMA = 'v16_3t_multi_root_actual_filesystem_capacity.1'


class DiskAvailableBudget(ClosedMetadataBudget):
    @classmethod
    def validate_marker(cls, ledger):
        marker = ledger.get(POLICY_KEY, {})
        if marker.get('schema') != SCHEMA:
            # Read-only compatibility for explicit quiescent adoption. _usage
            # and all admissions reject a missing new marker.
            return super().validate_marker(ledger)
        if (marker.get('capacity_policy') != POLICY or marker.get('project_quota_bytes') is not None
                or marker.get('category_quotas_enforced') is not False
                or marker.get('active_entries_statted_each_call') is not False
                or marker.get('project_usage_scans_enabled') is not False
                or marker.get('legacy_route_policy_is_identity_only') is not True):
            raise ValueError('invalid actual-capacity policy')
        legacy = {**marker, 'schema': LEGACY_SCHEMA, 'active_entries_statted_each_call': True}
        super().validate_marker({**ledger, POLICY_KEY: legacy})
        return marker

    def _usage(self, ledger, *, full=False):
        started = time.monotonic()
        marker = self.validate_marker(ledger)
        if marker.get('schema') != SCHEMA:
            raise ValueError('actual-capacity allocator requires explicit adoption')
        # No walk, glob, result-directory scan or source-tree byte accounting.
        devices = {}
        for root in (*self.bulk_roots, self.source_root):
            device, available = self._filesystem(root)
            row = devices.setdefault(str(device), {'available_bytes': available, 'roots': []})
            row['available_bytes'] = min(row['available_bytes'], available)
            row['roots'].append(str(root))
        primary_device, available = self._filesystem(self.data_root)
        record('filesystem_capacity_query', time.monotonic() - started)
        return {**dict.fromkeys(ACCOUNTING_FIELDS), 'measurement': POLICY,
                'project_usage_measured': False, 'project_usage_scan_performed': False,
                'filesystem_available_bytes': available, 'primary_filesystem_device': primary_device,
                'filesystem_available_by_device': devices, 'observed_UTC': now()}

    def _preflight(self, usage, reservations, extra=None, *, metadata_bytes=0):
        if usage.get('measurement') != POLICY or usage.get('project_usage_measured') is not False:
            raise ValueError('fresh actual filesystem observation required')
        if type(metadata_bytes) is not int or metadata_bytes < 0:
            raise ValueError('invalid metadata bound')
        devices = usage['filesystem_available_by_device']
        primary = str(usage['primary_filesystem_device'])
        reserved = dict.fromkeys(devices, 0)
        for row in list(reservations.values()) + ([] if extra is None else [extra]):
            device = str(row.get('filesystem_device', ''))
            amount = row.get('maximum_bytes')
            if device not in reserved or type(amount) is not int or amount <= 0:
                raise ValueError('reservation lacks a valid device/finite extent')
            reserved[device] += amount
        reserved[primary] += metadata_bytes
        # Admissions cover all still-open promises on the SAME device. Several
        # paths on one filesystem never multiply the space reported by statvfs.
        failures = []
        if extra is not None:
            for device, amount in reserved.items():
                if amount > devices[device]['available_bytes']:
                    failures.append('actual_filesystem_available:' + device)
            if extra.get('primary_bulk') and reserved[primary] + PRIMARY_FLOOR > devices[primary]['available_bytes']:
                failures.append('primary_bulk_50GB_floor')
        elif metadata_bytes > devices[primary]['available_bytes']:
            # Releases/recovery must not be blocked by already-consumed credit;
            # their own bounded atomic ledger update still needs actual space.
            failures.append('actual_metadata_filesystem_available')
        if failures:
            raise StorageBudgetBlock(json.dumps(dict(reasons=failures,reserved_by_device=reserved,
                                                     usage=usage,metadata_bytes=metadata_bytes)))

    def release(self, key, status='complete'):
        with self.locked():
            ledger = self._read()
            reservation = ledger['reservations'].pop(key)
            usage = self._usage(ledger)
            ledger['history'].append(dict(UTC=now(),event='release',id=key,status=status,
                                          reservation=reservation,usage=usage))
            ledger['usage'] = usage
            self._save(ledger, usage)

    def snapshot(self):
        with self.locked():
            ledger = self._read()
            usage = self._usage(ledger)
            ledger['usage'], ledger['UTC'] = usage, now()
            self._save(ledger, usage)
            return ledger

    def adopt_actual_capacity_quiescent(self, *, authorization, bridge=None):
        if not isinstance(authorization, str) or not authorization.strip():
            raise ValueError('explicit user capacity-policy instruction required')
        self._quiescent_host(old_allocators_stopped=True, bridge=bridge)
        with self.locked():
            ledger = self._read()
            if ledger['reservations']:
                raise ValueError('all old writer reservations must be reconciled first')
            if ledger[POLICY_KEY]['schema'] == SCHEMA:
                return ledger
            if ledger[POLICY_KEY]['schema'] != LEGACY_SCHEMA:
                raise ValueError('expected the current closed-metadata allocator')
            candidate = deepcopy(ledger)
            candidate['retired_project_quota_policy'] = {
                'UTC': now(), 'user_instruction': authorization,
                'legacy_marker': deepcopy(ledger[POLICY_KEY]),
                'last_inventory_is_historical_not_current': True,
                'last_usage': ledger.get('usage'), 'peak_total_bytes': ledger.get('peak_total_bytes'),
                'limits': {k: ledger.get(k) for k in ('hard_limit_bytes','permanent_target_bytes',
                                                    'scratch_envelope_bytes','headroom_bytes')}}
            candidate[POLICY_KEY].update(schema=SCHEMA,capacity_policy=POLICY,project_quota_bytes=None,
                category_quotas_enforced=False,active_entries_statted_each_call=False,
                project_usage_scans_enabled=False,legacy_route_policy_is_identity_only=True)
            for key in ('hard_limit_bytes','permanent_target_bytes','scratch_envelope_bytes','headroom_bytes','peak_total_bytes'):
                candidate[key] = None
            candidate['accounting'] = 'actual filesystem free space minus concurrent finite write reservations; no project quota'
            candidate['history'].append(dict(UTC=now(),event='user_removed_project_byte_quotas',
                policy=POLICY,scientific_files_changed=False,legacy_routes_preserved=True))
            usage = self._usage(candidate)
            candidate['usage'] = usage
            self._save(candidate, usage)
            return candidate

    def seal_closed_metadata(self, wsi):
        self._quiescent_host()
        with self.locked():
            ledger = self._read()
            if ledger[POLICY_KEY]['schema'] != SCHEMA or ledger['reservations']:
                raise ValueError('closed metadata requires no live write reservations')
            proposed = self._collect(ledger, [wsi])
            if proposed == ledger[INVENTORY_KEY]:
                return ledger
            candidate = {**ledger, INVENTORY_KEY: proposed}
            self._all_immutable(candidate)
            candidate['history'].append(dict(UTC=now(),event='closed_WSI_metadata_inventory',
                wsi_id=wsi,roots=len(proposed),project_quota_audit=False))
            usage = self._usage(candidate)
            candidate['usage'] = usage
            self._save(candidate, usage)
            return candidate

    def full_audit_wsi_boundary(self, wsi_id):
        """Keep immutable-result integrity checks; do not total project usage."""
        with self.locked():
            ledger = self._read()
            if ledger['reservations']:
                raise ValueError('boundary integrity check requires no live writers')
            self._all_immutable(ledger)
            for roots, check in ((ledger.get('sealed_wsi_inventory',{}),self._check_seal_references),
                                 (ledger.get('failed_result_inventory',{}),self._check_failed_references)):
                for root, saved in roots.items():
                    check(root,saved)
                    current=inventory_with_directories(root)
                    if any(saved[k]!=current[k] for k in INVENTORY_FIELDS):
                        raise ValueError('immutable descendant changed: '+root)
            self._check_metadata(ledger)
            usage=self._usage(ledger)
            # Keep the controller's event API; explicit fields retire quota
            # accounting without weakening its immutable-result resume gate.
            ledger['history'].append(dict(UTC=now(),event='full_WSI_boundary_audit',
                wsi_id=str(wsi_id),project_quota_audit=False,project_usage_scan_performed=False,
                audit_scope='immutable_results_and_metadata_only',immutable_integrity_checked=True,
                sealed_roots=len(ledger.get('sealed_wsi_inventory',{})),
                failed_result_roots=len(ledger.get('failed_result_inventory',{})),
                failed_results_count_as_complete=False))
            ledger['usage']=usage
            self._save(ledger,usage)
            return ledger


def release_many(parent, keys, status='complete'):
    if not isinstance(parent, DiskAvailableBudget):
        # Installed runtimes only pass the new class. Tests/maintenance must
        # explicitly use their original allocator, never silently mix markers.
        raise ValueError('disk-capacity release requires its adopted allocator')
    keys=list(islice(keys,9))
    if not keys:return
    if len(keys)>8 or len(set(keys))!=len(keys) or status not in ('complete','failed_retained'):
        raise ValueError('invalid finite release')
    pid,created=os.getpid(),psutil.Process().create_time()
    with parent.locked():
        ledger=parent._read()
        for key in keys:
            row=ledger['reservations'][key]
            if row['pid']!=pid or row['process_create_time']!=created:
                raise ValueError('release belongs to another process')
        usage=parent._usage(ledger)
        for key in keys:
            row=ledger['reservations'].pop(key)
            ledger['history'].append(dict(UTC=now(),event='release',id=key,status=status,
                                          reservation=row,usage=usage))
        ledger['usage']=usage
        parent._save(ledger,usage)
