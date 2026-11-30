"""Opt-in single traversal of all active data and its scratch subset.

No active stat/size cache or accounting delta is introduced. Every call still
stats every active entry; only the previously adopted immutable result roots
may use their verified inventories. Importing this module adopts no policy.
"""
from pathlib import Path
import os
import stat

from .budget import now
from .budget_history_patch import SEAL_POLICY_SCHEMA, ROLLOVER_SCHEMA
from .budget_inventory import overlap, stamp
from .failed_result_inventory import (FailedResultStorageBudget, POLICY_KEY as FAILED_POLICY_KEY,
                                       POLICY_SCHEMA as FAILED_POLICY_SCHEMA)

POLICY_KEY = "single_pass_inventory_policy"
POLICY_SCHEMA = "v16_3t_single_pass_inventory_policy.1"
ACCOUNTING_FIELDS = ("permanent_bytes", "scratch_bytes", "total_bytes", "source_bytes", "data_bytes")


def scan_data_and_scratch(user_root, scratch_root, immutable, *, quiescent=False):
    """Return data/scratch charges from one no-follow stat per visited entry.

    Both roots must be absolute normalized paths. Scratch is a strict subtree;
    no immutable root may intersect it. A live disappearing entry is covered by
    its writer's full outstanding reservation, as in the original scanner.
    """
    root, scratch = os.fspath(user_root), os.fspath(scratch_root)
    if (not Path(root).is_absolute() or not Path(scratch).is_absolute()
            or os.path.normpath(root) != root or os.path.normpath(scratch) != scratch
            or root == scratch or not Path(scratch).is_relative_to(root)):
        raise ValueError("scratch must be a strict normalized subtree of the data inventory")
    for sealed in immutable:
        if not Path(sealed).is_relative_to(root) or overlap(sealed, scratch):
            raise ValueError("immutable inventory may not cover or overlap scratch")
    try:
        initial = os.stat(root, follow_symlinks=False)
    except FileNotFoundError:
        if quiescent:
            raise ValueError("data root disappeared during quiescent scan: " + root)
        return 0, 0
    if not stat.S_ISDIR(initial.st_mode):
        raise ValueError("inventory root is not a real directory: " + root)
    data, scratch_bytes = max(initial.st_size, initial.st_blocks * 512), 0
    stack = [(root, False)]
    while stack:
        directory, in_scratch = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        observed = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        if quiescent:
                            raise ValueError("file disappeared during quiescent scan: " + entry.path)
                        continue
                    child_scratch = in_scratch or entry.path == scratch
                    is_directory = stat.S_ISDIR(observed.st_mode)
                    if entry.path == scratch and not is_directory:
                        raise ValueError("scratch inventory root is not a real directory: " + entry.path)
                    if not is_directory and not stat.S_ISREG(observed.st_mode):
                        raise ValueError("nonregular file in T data tree: " + entry.path)
                    saved = immutable.get(entry.path)
                    if saved is not None:
                        if not is_directory or stamp(observed) != saved["root_stamp"]:
                            raise ValueError("immutable result directory changed; audit required")
                        charged = int(saved["charged_bytes"])
                    else:
                        charged = max(observed.st_size, observed.st_blocks * 512)
                        if is_directory:
                            stack.append((entry.path, child_scratch))
                    data += charged
                    if child_scratch:
                        scratch_bytes += charged
        except FileNotFoundError:
            if quiescent:
                raise ValueError("directory disappeared during quiescent scan: " + directory)
    return data, scratch_bytes


class SinglePassStorageBudget(FailedResultStorageBudget):
    """Same write guards, quotas, history, inventories and boundary auditing."""

    def _read(self):
        ledger = super()._read()
        marker = ledger.get(POLICY_KEY)
        if marker is not None:
            self._validate_policy(ledger)
        return ledger

    @staticmethod
    def _validate_policy(ledger):
        marker = ledger.get(POLICY_KEY)
        failed, sealed = ledger.get(FAILED_POLICY_KEY), ledger.get("seal_policy")
        history = ledger.get("history_rollover")
        if (not isinstance(marker, dict) or marker.get("schema") != POLICY_SCHEMA
                or marker.get("active_entries_statted_each_call") is not True
                or marker.get("scratch_cached") is not False
                or marker.get("directory_blocks_accounted") is not True
                or not isinstance(failed, dict) or failed.get("schema") != FAILED_POLICY_SCHEMA
                or not isinstance(sealed, dict) or sealed.get("schema") != SEAL_POLICY_SCHEMA
                or sealed.get("directory_blocks_accounted") is not True
                or not isinstance(history, dict) or history.get("schema") != ROLLOVER_SCHEMA):
            raise ValueError("single-pass policy requires unchanged adopted result inventories and full active stats")

    def _single_pass_usage(self, ledger, *, full=False):
        immutable = self._all_immutable(ledger)
        data, scratch = scan_data_and_scratch(self.user_root, self.scratch_root,
            {} if full else immutable, quiescent=full)
        # Keep the original source file selection/follow semantics unchanged.
        source = self.source_bytes()
        source += sum(max(p.stat().st_size, p.stat().st_blocks * 512) for p in
                      [self.source_root / "src/contextmotifsurv_v16/v16_3t",
                       *self.source_root.glob("src/contextmotifsurv_v16/v16_3t/**/*")]
                      if p.is_dir())
        fs = os.statvfs(self.data_root)
        return {"permanent_bytes": data - scratch + source, "scratch_bytes": scratch,
                "total_bytes": data + source, "source_bytes": source, "data_bytes": data,
                "filesystem_available_bytes": fs.f_bavail * fs.f_frsize}

    def _usage(self, ledger, *, full=False):
        if POLICY_KEY not in ledger:
            return super()._usage(ledger, full=full)
        self._validate_policy(ledger)
        return self._single_pass_usage(ledger, full=full)

    def adopt_single_pass_policy_quiescent(self):
        """Caller must stop the controller and all writers before this cutover."""
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("single-pass adoption requires every writer and monitor stopped")
            if POLICY_KEY in ledger:
                self._validate_policy(ledger)
                return ledger
            marker = {"schema": POLICY_SCHEMA, "UTC": now(),
                "active_entries_statted_each_call": True, "scratch_cached": False,
                "directory_blocks_accounted": True, "single_observation_data_and_scratch": True,
                "previous_completed_and_failed_inventories_unchanged": True,
                "full_boundary_stat_audit_required": True,
                "all_old_allocators_stopped_before_adoption": True}
            candidate = {**ledger, POLICY_KEY: marker}
            self._validate_policy(candidate)
            previous_full = super()._usage(ledger, full=True)
            previous_cached = super()._usage(ledger)
            current_full = self._single_pass_usage(ledger, full=True)
            current_cached = self._single_pass_usage(ledger)
            if any(any(item[key] != previous_full[key] for key in ACCOUNTING_FIELDS)
                   for item in (previous_cached, current_full, current_cached)):
                raise ValueError("single-pass adoption requires exact old/new and full/cached byte equality")
            ledger[POLICY_KEY] = marker
            ledger["history"].append({"UTC": now(), "event": "quiescent_single_pass_inventory_adoption",
                "schema": POLICY_SCHEMA, "old_new_five_accounting_fields_equal": True})
            ledger["usage"] = current_full
            self._save(ledger, current_full)
            return ledger
