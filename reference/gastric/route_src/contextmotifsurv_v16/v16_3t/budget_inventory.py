"""Opt-in budget draft: cache only fully audited, immutable WSI directories.

NOT installed by TaskContext and NOT interchangeable with a running old writer.
The controller must quiesce all old allocators, adopt this allocator, route every
write/delete/rename through the guarded APIs, and fully audit at WSI boundaries.
Until that cutover, importing this module does not alter any active budget file.

The accounting rule and limits remain those of budget.py. Active directories,
failed temporary files, logs, metadata and small source additions are scanned on
every decision. Only explicitly sealed result directories are replaced by a
cached byte sum. A root stat is a cheap warning, NOT a recursive immutability
proof; mandatory boundary scans verify every sealed descendant's stat digest.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import stat
import time
import uuid

from .budget import (StorageBudget, StorageBudgetBlock, BoundedFile, NS, HARD,
                     PERMANENT, SCRATCH, METADATA_MARGIN, now)

SCHEMA = "v16_3t_sealed_inventory_budget_draft.1"
MAX_RECENT_EVENTS = 32


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def file_charge(value):
    return max(int(value.st_size), int(value.st_blocks) * 512)


def stamp(value):
    return [int(value.st_dev), int(value.st_ino), int(value.st_mode),
            int(value.st_size), int(value.st_blocks), int(value.st_mtime_ns),
            int(value.st_ctime_ns), int(value.st_nlink)]


def overlap(a, b):
    a, b = Path(a), Path(b)
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def require_no_symlink(path, root):
    """Check lexical paths before resolving; symlink aliases cannot evade seals."""
    path, root = Path(os.path.abspath(path)), Path(os.path.abspath(root))
    if not path.is_relative_to(root):
        raise ValueError("path outside user-authorized root")
    for part in (root, *reversed([p for p in path.parents if p != root and p.is_relative_to(root)]), path):
        try:
            observed = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(observed.st_mode):
            raise ValueError("symlink path is not permitted in T inventory: " + str(part))
    return path


def inspect_tree(root, *, sealed=None, allow_disappearing=True):
    """One traversal, including failure files; optional immutable subtree cache.

    A disappearing active file can be an atomic rename. All such writers must
    retain their complete pre-write reservation until release's locked scan.
    A quiescent seal/audit rejects disappearing files instead of skipping them.
    """
    root = Path(root)
    sealed = {} if sealed is None else sealed
    result = {"charged_bytes": 0, "logical_bytes": 0, "allocated_bytes": 0,
              "files": 0, "directories": 0, "stat_calls": 0, "cached_roots": 0}
    digest = hashlib.sha256()

    def visit(path):
        try:
            observed = path.lstat()
        except FileNotFoundError:
            if allow_disappearing:
                return
            raise ValueError("file changed during quiescent inventory: " + str(path))
        result["stat_calls"] += 1
        if stat.S_ISLNK(observed.st_mode):
            raise ValueError("inventory symlink is not permitted: " + str(path))
        saved = sealed.get(str(path))
        if saved is not None:
            if not stat.S_ISDIR(observed.st_mode) or stamp(observed) != saved["root_stamp"]:
                raise ValueError("sealed directory root changed; full audit required: " + str(path))
            for key in ("charged_bytes", "logical_bytes", "allocated_bytes", "files", "directories"):
                result[key] += int(saved[key])
            result["cached_roots"] += 1
            digest.update(encoded([str(path.relative_to(root)), "sealed", saved["stat_digest"]]) + b"\n")
            return
        relative = str(path.relative_to(root))
        digest.update(encoded([relative, stamp(observed)]) + b"\n")
        if stat.S_ISDIR(observed.st_mode):
            result["directories"] += 1
            try:
                names = sorted(entry.name for entry in os.scandir(path))
            except FileNotFoundError:
                if allow_disappearing:
                    return
                raise
            for name in names:
                visit(path / name)
        elif stat.S_ISREG(observed.st_mode):
            result["files"] += 1
            result["charged_bytes"] += file_charge(observed)
            result["logical_bytes"] += int(observed.st_size)
            result["allocated_bytes"] += int(observed.st_blocks) * 512
        else:
            raise ValueError("nonregular file in T data inventory: " + str(path))

    if root.exists():
        visit(root)
    result["stat_digest"] = digest.hexdigest()
    return result


def proposed_seal(root, closure_receipt, reservations):
    """Read-only seal proposal; caller holds shared allocator lock/quiescence."""
    root, closure_receipt = Path(root), Path(closure_receipt)
    for row in reservations.values():
        if not row.get("paths"):
            raise ValueError("unscoped writer prevents sealing")
        if any(overlap(root, p) for p in row["paths"]):
            raise ValueError("active writer overlaps proposed seal")
    if not root.is_dir() or not closure_receipt.is_file() or not closure_receipt.is_relative_to(root):
        raise ValueError("closure receipt must be an existing file inside the completed WSI")
    with closure_receipt.open("rb") as stream:
        receipt_bytes = stream.read()
    receipt = json.loads(receipt_bytes)
    if receipt.get("status") != "complete":
        raise ValueError("cannot seal an incomplete WSI delivery")
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in files:
            p = Path(directory) / name
            s = p.lstat()
            if stat.S_ISLNK(s.st_mode) or (stat.S_ISREG(s.st_mode) and s.st_nlink != 1):
                raise ValueError("seal requires regular files without hardlink/symlink aliases")
            if name.endswith(".tmp"):
                raise ValueError("unresolved atomic temporary prevents WSI sealing: " + str(p))
    before = stamp(root.lstat())
    value = inspect_tree(root, allow_disappearing=False)
    after = stamp(root.lstat())
    if before != after:
        raise ValueError("directory changed while preparing seal")
    return {**value, "root_stamp": after, "category": "permanent", "sealed_UTC": now(),
            "closure_receipt": str(closure_receipt),
            "closure_receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
            "proof": "all descendant path/stat entries; existing scientific delivery binds content",
            "immutability_requirement": "all future mutation APIs reject this directory and descendants"}


def require_unsealed(paths, seals):
    for path in paths:
        for sealed in seals:
            if overlap(path, sealed):
                raise ValueError("write/delete/rename overlaps immutable sealed WSI: " + str(path))


def preflight(usage, reservations, maximum_bytes=0, category="permanent", *, metadata_bytes=0):
    """Pure conservative admission check; already-written live bytes count twice."""
    reserved = {key: sum(int(r["maximum_bytes"]) for r in reservations.values() if r["category"] == key)
                for key in ("permanent", "scratch")}
    reserved[category] += int(maximum_bytes)
    violations = []
    if usage["permanent_bytes"] + reserved["permanent"] + metadata_bytes > PERMANENT:
        violations.append("permanent_target")
    if usage["scratch_bytes"] + reserved["scratch"] > SCRATCH:
        violations.append("scratch_envelope")
    if usage["total_bytes"] + sum(reserved.values()) + metadata_bytes > HARD:
        violations.append("hard_2TB_total")
    if sum(reserved.values()) + metadata_bytes > usage["filesystem_available_bytes"]:
        violations.append("actual_filesystem_available")
    if violations:
        raise StorageBudgetBlock(json.dumps({"reasons": violations, "usage": usage,
                                            "reserved": reserved, "metadata_bytes": metadata_bytes}))


class InventoryStorageBudget(StorageBudget):
    """Reviewable alternative allocator; deliberate explicit offline cutover.

    Same lock as budget.py, separate authoritative ledger/history. Old classes
    do not inspect seals, so controller/TaskContext must switch ALL writers at
    once after shutdown. Generic reservations require explicit destination
    scopes, including monitor/stdout/temp/attempt-metadata. Scopes may be narrow
    directories. Relative text labels alone are rejected instead of bypassing
    seals. ``write(callback)`` is intentionally disabled: use bounded artifact.
    """
    def __init__(self, data_root, source_root):
        super().__init__(data_root, source_root)
        self.legacy_ledger = self.ledger_path
        self.ledger_path = self.directory / "storage_budget_inventory_v1.json"
        self.history_path = self.directory / "storage_budget_inventory_v1.events.jsonl"

    def _read(self):
        if not self.ledger_path.exists():
            raise RuntimeError("inventory allocator is not adopted; active budget.py remains unchanged")
        value = json.loads(self.ledger_path.read_text())
        if value.get("schema") != SCHEMA or value.get("data_root") != str(self.data_root):
            raise ValueError("incompatible inventory ledger")
        return value

    def _usage(self, ledger, *, full=False, quiescent=False):
        seals = ledger.get("seals", {})
        data = inspect_tree(self.user_root, sealed={} if full else seals, allow_disappearing=not quiescent)
        scratch = inspect_tree(self.scratch_root, allow_disappearing=not quiescent)
        source = self.source_bytes()
        fs = os.statvfs(self.data_root)
        return {"permanent_bytes": data["charged_bytes"] - scratch["charged_bytes"] + source,
                "scratch_bytes": scratch["charged_bytes"], "total_bytes": data["charged_bytes"] + source,
                "source_bytes": source, "data_bytes": data["charged_bytes"],
                "filesystem_available_bytes": fs.f_bavail * fs.f_frsize,
                "scan_stat_calls": data["stat_calls"] + scratch["stat_calls"],
                "sealed_roots_skipped": data["cached_roots"]}

    def usage(self):
        # Public read is locked; internal callers use _usage to avoid nested flock.
        with self.locked():
            return self._usage(self._read())

    def _commit(self, ledger, event, usage):
        """Charge JSONL append + entire ledger atomic copy before either write.

        History is append-only and ledger keeps 32 small recent events. A kill
        between append and atomic commit can leave an orphan history event; the
        atomic ledger is authoritative, and all orphan/tail bytes remain charged.
        A leading newline permits the next event after a partially written tail.
        """
        event = {"event_id": uuid.uuid4().hex, "UTC": now(), **event}
        ledger["revision"] = int(ledger.get("revision", 0)) + 1
        event["ledger_revision"] = ledger["revision"]
        ledger["recent_events"] = (ledger.get("recent_events", []) + [event])[-MAX_RECENT_EVENTS:]
        ledger["usage"] = usage
        ledger["UTC"] = now()
        ledger["peak_total_bytes"] = max(ledger.get("peak_total_bytes", 0), usage["total_bytes"])
        payload = encoded(ledger) + b"\n"
        history = b"\n" + encoded(event) + b"\n"
        # The margin is explicit unconsumed engineering slack, never permission
        # to exceed hard/permanent/scratch limits. Reject oversized ledger first.
        metadata_extent = len(payload) + len(history) + 16384
        if metadata_extent > METADATA_MARGIN:
            raise StorageBudgetBlock("inventory metadata exceeds 32 MB reserved transaction envelope")
        preflight(usage, ledger["reservations"], metadata_bytes=metadata_extent)
        with self.history_path.open("ab", buffering=0) as stream:
            stream.write(history)
            os.fsync(stream.fileno())
        temporary = self.ledger_path.with_name(self.ledger_path.name + "." + str(os.getpid()) + ".tmp")
        with BoundedFile(temporary, len(payload) + 4096) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.ledger_path)
        return ledger

    def adopt_quiescent_legacy(self, *, all_writers_switched, controller_pid):
        """Must run after old workers stop; does not edit/erase their old ledger."""
        if all_writers_switched is not True:
            raise ValueError("all process writers must switch before inventory adoption")
        with self.locked():
            if self.ledger_path.exists():
                raise ValueError("inventory already adopted; use full_audit or snapshot")
            legacy = json.loads(self.legacy_ledger.read_text()) if self.legacy_ledger.exists() else {}
            if legacy.get("reservations"):
                raise ValueError("legacy reservations still exist; quiesce and reconcile first")
            ledger = {"schema": SCHEMA, "namespace": NS, "data_root": str(self.data_root),
                      "hard_limit_bytes": HARD, "permanent_target_bytes": PERMANENT,
                      "scratch_envelope_bytes": SCRATCH, "headroom_bytes": 300_000_000_000,
                      "reservations": {}, "seals": {}, "revision": 0, "recent_events": [],
                      "cutover": {"controller_pid": int(controller_pid), "UTC": now(),
                                  "legacy_ledger": str(self.legacy_ledger), "all_writers_switched": True},
                      "accounting": "active full scan plus immutable WSI cached stat inventory; max(logical,allocated)"}
            usage = self._usage(ledger, full=True, quiescent=True)
            return self._commit(ledger, {"event": "quiescent_adoption"}, usage)

    def _paths(self, label, category, paths):
        if paths is None and Path(label).is_absolute():
            paths = [label]
        if not paths:
            raise ValueError("inventory allocator requires explicit paths for every reservation")
        if len(paths) > 64 or len(str(label)) > 4096:
            raise ValueError("reservation scope/label exceeds bounded metadata contract")
        resolved = [str(require_no_symlink(p, self.data_root)) for p in paths]
        for path in resolved:
            if Path(path).is_relative_to(self.scratch_root) != (category == "scratch"):
                raise ValueError("reservation category does not match destination")
        return resolved

    def acquire(self, label, maximum_bytes, category="permanent", *, paths=None):
        import psutil
        maximum_bytes = int(maximum_bytes)
        if category not in ("permanent", "scratch") or maximum_bytes <= 0:
            raise ValueError("positive permanent/scratch reservation required")
        paths = self._paths(label, category, paths)
        with self.locked():
            ledger = self._read()
            require_unsealed(paths, ledger["seals"])
            usage = self._usage(ledger)
            preflight(usage, ledger["reservations"], maximum_bytes, category,
                      metadata_bytes=METADATA_MARGIN)
            key = uuid.uuid4().hex
            ledger["reservations"][key] = {"label": str(label), "paths": paths,
                "maximum_bytes": maximum_bytes, "category": category, "pid": os.getpid(),
                "process_create_time": psutil.Process().create_time(), "UTC": now()}
            self._commit(ledger, {"event": "reserve", "reservation_id": key,
                         "category": category, "maximum_bytes": maximum_bytes, "paths": paths}, usage)
            return key

    def release(self, key, status="complete"):
        with self.locked():
            ledger = self._read()
            reservation = ledger["reservations"][key]
            # Writer is closed/committed now. Locked inventory sees its final
            # destination; all other growing files retain their reservations.
            usage = self._usage(ledger)
            del ledger["reservations"][key]
            self._commit(ledger, {"event": "release", "reservation_id": key,
                                  "status": status, "paths": reservation["paths"]}, usage)

    @contextmanager
    def reserve(self, label, maximum_bytes, category="permanent", *, paths=None):
        key = self.acquire(label, maximum_bytes, category, paths=paths)
        try:
            yield key
        except BaseException:
            self.release(key, "failed_retained")
            raise
        else:
            self.release(key)

    @contextmanager
    def artifact(self, path, maximum_bytes, category="permanent"):
        path = require_no_symlink(path, self.data_root)
        with self.reserve(str(path), int(maximum_bytes) + 8192, category, paths=[path]) as key:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + str(os.getpid()) + "." + key + ".tmp")
            with BoundedFile(temporary, maximum_bytes) as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            with self.locked():
                ledger = self._read()
                if key not in ledger["reservations"]:
                    raise ValueError("writer lost its active reservation")
                require_unsealed([path], ledger["seals"])
                require_no_symlink(path, self.data_root)
                temporary.replace(path)

    def write(self, path, maximum_bytes, callback, category="permanent"):
        raise ValueError("unbounded callback API disabled; use artifact(path,bound) file object")

    def assert_mutation_allowed(self, paths):
        """Required before registered deletion/rename; do not expose raw unlink."""
        paths = [require_no_symlink(p, self.data_root) for p in paths]
        with self.locked():
            require_unsealed(paths, self._read()["seals"])

    def delete_registered(self, path, expected_sha256):
        """Optional cleanup hook; caller still provides lifecycle verification."""
        path = require_no_symlink(path, self.data_root)
        with self.locked():
            ledger = self._read()
            require_unsealed([path], ledger["seals"])
            if any(any(overlap(path, p) for p in r["paths"]) for r in ledger["reservations"].values()):
                raise ValueError("cannot delete a live writer destination")
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    h.update(block)
            if h.hexdigest() != expected_sha256:
                raise ValueError("registered cleanup digest mismatch")
            before = file_charge(path.lstat())
            path.unlink()
            usage = self._usage(ledger)
            self._commit(ledger, {"event": "registered_delete", "path": str(path),
                                  "previous_charged_bytes": before}, usage)

    def seal_wsi(self, directory, closure_receipt):
        directory = require_no_symlink(directory, self.data_root)
        expected = self.data_root / "results" / NS / "wsis"
        if directory.parent != expected or directory.is_relative_to(self.scratch_root):
            raise ValueError("only an entire direct completed WSI result directory may be sealed")
        with self.locked():
            ledger = self._read()
            if str(directory) in ledger["seals"]:
                raise ValueError("WSI is already sealed; no silent unseal or reseal")
            require_unsealed([directory], ledger["seals"])
            proposal = proposed_seal(directory, closure_receipt, ledger["reservations"])
            ledger["seals"][str(directory)] = proposal
            usage = self._usage(ledger)
            self._commit(ledger, {"event": "seal_WSI", "directory": str(directory),
                                  "charged_bytes": proposal["charged_bytes"],
                                  "stat_digest": proposal["stat_digest"]}, usage)
            return proposal

    def full_audit(self, *, boundary_wsi):
        """Mandatory quiescent WSI boundary scan, independent of cached totals."""
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("WSI boundary full audit requires all writers closed")
            checked = {}
            for path, saved in ledger["seals"].items():
                actual = inspect_tree(path, allow_disappearing=False)
                if any(actual[k] != saved[k] for k in ("charged_bytes", "logical_bytes", "allocated_bytes",
                                                       "files", "directories", "stat_digest")):
                    raise ValueError("immutable WSI descendant changed: " + path)
                checked[path] = actual["stat_digest"]
            usage = self._usage(ledger, full=True, quiescent=True)
            cached = self._usage(ledger, full=False, quiescent=True)
            for key in ("permanent_bytes", "scratch_bytes", "total_bytes", "source_bytes", "data_bytes"):
                if usage[key] != cached[key]:
                    raise ValueError("cached/full budget inventory mismatch: " + key)
            ledger["last_full_audit"] = {"UTC": now(), "boundary_wsi": str(boundary_wsi),
                                         "sealed_roots": len(checked), "stat_digests": checked,
                                         "full_scan_stat_calls": usage["scan_stat_calls"]}
            return self._commit(ledger, {"event": "full_boundary_audit", "boundary_wsi": str(boundary_wsi),
                                         "sealed_roots": len(checked)}, usage)

    def snapshot(self):
        with self.locked():
            ledger = self._read()
            usage = self._usage(ledger)
            return self._commit(ledger, {"event": "snapshot"}, usage)

    def reconcile_dead_reservations(self):
        import psutil
        with self.locked():
            ledger = self._read()
            dead = []
            for key, row in list(ledger["reservations"].items()):
                try:
                    alive = psutil.Process(row["pid"]).create_time() == row["process_create_time"]
                except psutil.NoSuchProcess:
                    alive = False
                if not alive:
                    dead.append(key)
                    del ledger["reservations"][key]
            usage = self._usage(ledger)
            return self._commit(ledger, {"event": "dead_writer_reconcile", "reservation_ids": dead,
                                         "failed_files_deleted": False}, usage)
