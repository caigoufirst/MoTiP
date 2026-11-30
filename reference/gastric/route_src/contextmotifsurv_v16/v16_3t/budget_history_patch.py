"""Bounded history with separately adopted immutable WSI inventory caching.

``RolledStorageBudget`` preserves the existing ledger name and public calls.
``budget.StorageBudget`` dispatches through the migrated ledger marker without
changing frozen TaskContext. WSI sealing is a separate, explicit quiescent
adoption; loading this module never enables it or changes a live ledger.

History events are never dropped: JSONL archive shards are at most 1,000,000
bytes and the ledger retains the last 32 events. Archives append before atomic
ledger commit. An interrupted append is preserved as an explicitly excluded
orphan span on recovery, rather than being truncated or silently accepted.

Only completed results/NS/wsis/WSI trees may be sealed, after all atlas/delivery
writes. Every artifact/write admission rejects overlapping sealed paths under
the shared lock. Pathless reservations use a finite audited log/runtime label
allowlist; the legacy BR raw exporter is deliberately rejected once seals exist.
Direct raw opens below sealed trees are outside this supported writer contract.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import uuid

from .budget import (StorageBudget as LegacyStorageBudget, StorageBudgetBlock,
                     BoundedFile, NS, HARD, PERMANENT, SCRATCH, METADATA_MARGIN, now)
from .budget_inventory import (encoded, inspect_tree, proposed_seal,
                               require_no_symlink, require_unsealed, stamp, preflight)

HISTORY_SHARD_BYTES = 1_000_000
RECENT_EVENTS = 32
ROLLOVER_SCHEMA = "v16_3t_history_rollover.1"
SEAL_POLICY_SCHEMA = "v16_3t_completed_wsi_seal_policy.1"
CLOSURE_SCHEMA = "v16_3t_wsi_seal_closure.1"
WSI_PATTERN = r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-[A-Z0-9]{3}-[A-Z0-9]{2}-[A-Z0-9]{3}"
CPU_TASK_PATTERN = r"(?:pipeline|independent_verify|atlas|verify_delivery|summary)"
# Exact audited call sites; labels confer no permission to arbitrary paths.
# Scientific results always require artifact(path), including replay reports.
GENERIC_LABELS = (
    (r"stdout_(?:infer_slot[0-3]|pipeline|verify|atlas|verify_delivery|summary)", "permanent", "logs/stdout"),
    (r"monitor_" + CPU_TASK_PATTERN, "permanent", "logs/resources"),
    (r"monitor_inference/" + WSI_PATTERN + r"/slot[0-3]_[0-9]+", "permanent", "logs/resources"),
    (r"monitor_postprocess/" + WSI_PATTERN + r"/slot[0-3]_[0-9]+", "permanent", "logs/resources"),
    (r"postprocessor_stdout_slot[0-3]_[0-9]+", "permanent", "logs/inference"),
    (r"attempt_metadata_" + CPU_TASK_PATTERN, "permanent", "logs/attempts"),
    (r"slot[0-3]_[0-9]+_logs", "permanent", "logs/inference"),
    (r"slot[0-3]_[0-9]+_runtime_temp", "scratch", "scratch/WSI/slot"),
    (r"independent_verify_(?:inputs|replay|wsi|compact)", "permanent", "results/NS/verification"),
    (r"independent_BR_atlas_small_review", "permanent", "results/NS/verification/BR"),
    (r"BR_replay_reference_receipts_and_failure_witnesses", "permanent", "results/NS/replay"),
    (r"BR_replay_libraries_temporary_files", "scratch", "scratch/BR-replay"),
    (r"freeze_356_inputs_and_navigation", "permanent", "manifests/provenance/source-navigation"),
    (r"T_delivery_source_report_mirrors", "permanent",
     "source/reports/V16_3T_2TB_DEVELOPMENT_CELL_GRAPH_REPORT.md and V16_3T_2TB_HANDOFF.md"),
    (r"replay_[0-9]+_metadata", "permanent", "provenance/replay/WSI/attempt"),
    (r"replay_[0-9]+_temporary", "scratch", "scratch/WSI/replay_runtime/attempt"),
    (r"monitor_" + WSI_PATTERN + r"/replay_[0-9]+", "permanent", "logs/resources"),
    (r"monitor_query/(?:cell|instance_members|instance_id|cell_instances)", "permanent", "logs/resources"),
)


def generic_scope(label, category):
    for pattern, required_category, scope in GENERIC_LABELS:
        if re.fullmatch(pattern, str(label)) and category == required_category:
            return scope
    raise ValueError("unscoped reservation is not an audited label/category: " + str(label))


def history_name(index):
    return "history.%08d.jsonl" % int(index)


def prepare_history(directory, history, pointer):
    """Pure plan over existing archive bytes; no files changed here."""
    directory = Path(directory)
    old = dict(pointer or {})
    retained = int(old.get("retained_events", 0))
    if retained > len(history):
        raise ValueError("history tail shrank without archiving")
    if pointer is not None and hashlib.sha256(encoded(history[:retained])).hexdigest() != old["retained_sha256"]:
        raise ValueError("retained history prefix changed without archiving")
    incoming = history[retained:]
    event_count = int(old.get("committed_events", 0))
    orphan_ranges = list(old.get("orphan_ranges", []))
    sequence = event_count
    transaction = uuid.uuid4().hex
    active = int(old.get("active_shard", 0))
    committed = int(old.get("active_committed_bytes", 0))
    existing = directory / history_name(active)
    payload = existing.read_bytes() if existing.exists() else b""
    if len(payload) > HISTORY_SHARD_BYTES:
        raise ValueError("history shard exceeds 1,000,000-byte contract")
    expected = old.get("active_sha256", hashlib.sha256(b"").hexdigest())
    if len(payload) < committed or hashlib.sha256(payload[:committed]).hexdigest() != expected:
        raise ValueError("committed history archive prefix changed")
    # Successful normal commits need only one <=1 MB archive read. Directory
    # enumeration happens only during migration or interrupted-append recovery.
    later = []
    if directory.exists():
        next_path = directory / history_name(active + 1)
        if pointer is None or len(payload) != committed or next_path.exists():
            later = sorted(p for p in directory.glob("history.*.jsonl")
                           if int(p.name.split(".")[1]) > active)
    recovering = len(payload) != committed or bool(later)
    if recovering:
        if len(payload) > committed:
            orphan_ranges.append({"name": existing.name, "start": committed, "stop": len(payload),
                                  "sha256": hashlib.sha256(payload[committed:]).hexdigest(),
                                  "reason": "archive_append_not_committed_in_atomic_ledger"})
        for path in later:
            content = path.read_bytes()
            if len(content) > HISTORY_SHARD_BYTES:
                raise ValueError("orphan history shard exceeds maximum extent")
            orphan_ranges.append({"name": path.name, "start": 0, "stop": len(content),
                                  "sha256": hashlib.sha256(content).hexdigest(),
                                  "reason": "archive_shard_not_committed_in_atomic_ledger"})
        active = max([active] + [int(p.name.split(".")[1]) for p in later]) + 1
        payload, committed = b"", 0
    # Each tuple contains the entire expected old prefix plus bounded append.
    plans = []
    base = payload[:committed]
    append = bytearray()
    for event in incoming:
        line = encoded({"event_sequence": sequence, "transition_id": transaction, "event": event}) + b"\n"
        if len(line) > HISTORY_SHARD_BYTES:
            raise StorageBudgetBlock("one history event exceeds 1 MB; no silent truncation")
        if len(base) + len(append) + len(line) > HISTORY_SHARD_BYTES:
            if append:
                plans.append({"name": history_name(active), "expected_prefix": base, "append": bytes(append)})
            active += 1
            base, append = b"", bytearray()
        append.extend(line)
        sequence += 1
    if append:
        plans.append({"name": history_name(active), "expected_prefix": base, "append": bytes(append)})
    final_payload = base + bytes(append)
    result = {"schema": ROLLOVER_SCHEMA, "shard_maximum_bytes": HISTORY_SHARD_BYTES,
              "archive_directory": str(directory), "active_shard": active,
              "active_committed_bytes": len(final_payload),
              "active_sha256": hashlib.sha256(final_payload).hexdigest(),
              "committed_events": sequence, "retained_events": min(RECENT_EVENTS, len(history)),
              "retained_sha256": hashlib.sha256(encoded(history[-RECENT_EVENTS:])).hexdigest(),
              "orphan_ranges": orphan_ranges,
              "interpretation": "sequence events through active committed prefix, excluding recorded orphan byte spans"}
    return plans, result, history[-RECENT_EVENTS:]


def commit_history(directory, plans):
    """Caller pre-reserved all append bytes, ledger temporary and metadata."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        path = directory / plan["name"]
        old = path.read_bytes() if path.exists() else b""
        if old != plan["expected_prefix"]:
            raise ValueError("history file changed between preflight and append")
        if len(old) + len(plan["append"]) > HISTORY_SHARD_BYTES:
            raise StorageBudgetBlock("history append would exceed 1 MB")
        with path.open("ab", buffering=0) as stream:
            written = stream.write(plan["append"])
            if written != len(plan["append"]):
                raise OSError("short history archive append retained for recovery")
            os.fsync(stream.fileno())


def tree_bytes_with_seals(root, seals, *, directory_blocks=False, quiescent=False):
    """One no-follow stat per entry; all unsealed descendants are still visited.

    DirEntry's cached stat avoids Path construction and a second symlink stat.
    Live atomic-renamed entries stay covered by full writer reservations; a
    boundary scan rejects disappearance. No unsealed size/stat cache is used.
    """
    root = os.fspath(root)
    try:
        observed = os.stat(root, follow_symlinks=False)
    except FileNotFoundError:
        return 0

    def directory_charge(path, value):
        if not stat.S_ISDIR(value.st_mode):
            raise ValueError("inventory root/subdirectory is not a real directory: " + path)
        saved = seals.get(path)
        if saved is not None:
            if stamp(value) != saved["root_stamp"]:
                raise ValueError("sealed result directory changed; audit required")
            return int(saved["charged_bytes"]), True
        return (max(value.st_size, value.st_blocks * 512) if directory_blocks else 0), False

    total, skipped = directory_charge(root, observed)
    stack = [] if skipped else [root]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        value = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        if quiescent:
                            raise ValueError("file disappeared during quiescent scan: " + entry.path)
                        continue
                    if stat.S_ISDIR(value.st_mode):
                        charged, skip = directory_charge(entry.path, value)
                        total += charged
                        if not skip:
                            stack.append(entry.path)
                    elif stat.S_ISREG(value.st_mode):
                        total += max(value.st_size, value.st_blocks * 512)
                    else:
                        raise ValueError("nonregular file in T data tree: " + entry.path)
        except FileNotFoundError:
            if quiescent:
                raise ValueError("directory disappeared during quiescent scan: " + directory)
    return total


def inventory_with_directories(root):
    """Boundary-only detailed stat digest plus actual directory allocation."""
    value = inspect_tree(root, allow_disappearing=False)
    directory_bytes = 0
    for directory, _, _ in os.walk(root, followlinks=False):
        observed = Path(directory).lstat()
        directory_bytes += max(observed.st_size, observed.st_blocks * 512)
    value["file_charged_bytes"] = value["charged_bytes"]
    value["directory_charged_bytes"] = directory_bytes
    value["charged_bytes"] += directory_bytes
    return value


class RolledStorageBudget(LegacyStorageBudget):
    """Backward-compatible calls with bounded history and optional WSI seals."""
    def _read(self):
        value = super()._read()
        if value.get("history_rollover", {}).get("schema") != ROLLOVER_SCHEMA:
            raise RuntimeError("history not migrated; run migrate_history_quiescent before cutover")
        return value

    def _usage(self, ledger, *, full=False):
        seals = {} if full else ledger.get("sealed_wsi_inventory", {})
        dirs = ledger.get("seal_policy", {}).get("directory_blocks_accounted", False)
        scratch = tree_bytes_with_seals(self.scratch_root, {}, directory_blocks=dirs, quiescent=full)
        data = tree_bytes_with_seals(self.user_root, seals, directory_blocks=dirs, quiescent=full)
        source = self.source_bytes()
        if dirs:
            # Only new namespace source directories; pre-existing shared source
            # parents are not claimed as T growth. Every T file remains charged.
            source += sum(max(p.stat().st_size, p.stat().st_blocks * 512) for p in
                          [self.source_root / "src/contextmotifsurv_v16/v16_3t",
                           *self.source_root.glob("src/contextmotifsurv_v16/v16_3t/**/*")]
                          if p.is_dir())
        fs = os.statvfs(self.data_root)
        return {"permanent_bytes": data - scratch + source, "scratch_bytes": scratch,
                "total_bytes": data + source, "source_bytes": source, "data_bytes": data,
                "filesystem_available_bytes": fs.f_bavail * fs.f_frsize}

    def usage(self):
        with self.locked():
            return self._usage(self._read())

    def _save(self, ledger, usage):
        directory = self.directory / "budget_history_v1"
        plans, pointer, recent = prepare_history(directory, ledger.get("history", []), ledger.get("history_rollover"))
        ledger["history_rollover"] = pointer
        ledger["history"] = recent
        payload = (json.dumps(ledger, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        append_bytes = sum(len(p["append"]) + 4096 for p in plans)
        transaction_bytes = len(payload) + append_bytes + 16384
        if transaction_bytes > METADATA_MARGIN:
            raise StorageBudgetBlock("history/ledger transaction exceeds explicit 32 MB metadata envelope")
        preflight(usage, ledger.get("reservations", {}), metadata_bytes=transaction_bytes)
        commit_history(directory, plans)
        temporary = self.ledger_path.with_name(self.ledger_path.name + "." + str(os.getpid()) + ".tmp")
        with BoundedFile(temporary, len(payload) + 4096) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.ledger_path)

    def migrate_history_quiescent(self):
        """Preserve legacy events into 1 MB shards; requires zero live writers."""
        with self.locked():
            ledger = LegacyStorageBudget._read(self)
            if ledger.get("reservations"):
                raise ValueError("cannot migrate history while any old writer reservation exists")
            if ledger.get("history_rollover"):
                raise ValueError("history already migrated; do not repeat cutover")
            ledger.setdefault("sealed_wsi_inventory", {})
            ledger["history"].append({"UTC": now(), "event": "quiescent_history_rollover_adoption",
                                       "all_old_workers_must_be_stopped": True})
            usage = self._usage(ledger, full=True)
            ledger["usage"] = usage
            self._save(ledger, usage)
            return ledger

    def _admit_label(self, ledger, label, category):
        seals = ledger.get("sealed_wsi_inventory", {})
        if Path(label).is_absolute():
            path = require_no_symlink(label, self.data_root)
            if path.is_relative_to(self.scratch_root) != (category == "scratch"):
                raise ValueError("reservation category/path mismatch")
            require_unsealed([path], seals)
            return {"path": str(path)}
        if seals or ledger.get("seal_policy"):
            return {"audited_scope": generic_scope(label, category)}
        return {"audited_scope": "legacy_history_only_unscoped"}

    def acquire(self, label, maximum_bytes, category="permanent"):
        import psutil
        maximum_bytes = int(maximum_bytes)
        if category not in ("permanent", "scratch") or maximum_bytes <= 0:
            raise ValueError("positive reservation and permanent/scratch category required")
        with self.locked():
            ledger = self._read()
            scope = self._admit_label(ledger, label, category)
            usage = self._usage(ledger)
            try:
                preflight(usage, ledger["reservations"], maximum_bytes, category, metadata_bytes=METADATA_MARGIN)
            except StorageBudgetBlock:
                ledger["history"].append({"UTC": now(), "event": "reservation_blocked", "label": str(label),
                    "maximum_bytes": maximum_bytes, "category": category, "usage": usage})
                self._save(ledger, usage)
                raise
            key = uuid.uuid4().hex
            ledger["reservations"][key] = {"label": str(label), "maximum_bytes": maximum_bytes,
                 "category": category, "pid": os.getpid(), "process_create_time": psutil.Process().create_time(),
                 "UTC": now(), **scope}
            ledger["usage"] = usage
            ledger["history"].append({"UTC": now(), "event": "reserve", "id": key, **ledger["reservations"][key]})
            self._save(ledger, usage)
            return key

    def release(self, key, status="complete"):
        with self.locked():
            ledger = self._read()
            reservation = ledger["reservations"].pop(key)
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "release", "id": key, "status": status,
                                      "reservation": reservation, "usage": usage})
            ledger["usage"] = usage
            ledger["peak_total_bytes"] = max(ledger.get("peak_total_bytes", 0), usage["total_bytes"])
            self._save(ledger, usage)

    def snapshot(self):
        with self.locked():
            ledger = self._read()
            usage = self._usage(ledger)
            ledger["usage"], ledger["UTC"] = usage, now()
            ledger["peak_total_bytes"] = max(ledger.get("peak_total_bytes", 0), usage["total_bytes"])
            self._save(ledger, usage)
            return ledger

    def reconcile_dead_reservations(self):
        import psutil
        with self.locked():
            ledger = self._read()
            for key, row in list(ledger["reservations"].items()):
                try:
                    alive = psutil.Process(row["pid"]).create_time() == row["process_create_time"]
                except psutil.NoSuchProcess:
                    alive = False
                if not alive:
                    del ledger["reservations"][key]
                    ledger["history"].append({"UTC": now(), "event": "dead_writer_reservation_reconciled",
                         "id": key, "reservation": row, "failed_files_deleted": False})
            usage = self._usage(ledger)
            ledger["usage"] = usage
            self._save(ledger, usage)
            return ledger

    @contextmanager
    def artifact(self, path, maximum_bytes, category="permanent"):
        path = require_no_symlink(path, self.data_root)
        if path.is_relative_to(self.scratch_root) != (category == "scratch"):
            raise ValueError("artifact category/path mismatch")
        missing_directories = sum(not p.exists() for p in path.parents if p.is_relative_to(self.data_root))
        with self.reserve(str(path), int(maximum_bytes) + 8192 * (missing_directories + 1), category):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
            with BoundedFile(temporary, maximum_bytes) as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            with self.locked():
                ledger = self._read()
                require_no_symlink(path, self.data_root)
                require_unsealed([path], ledger.get("sealed_wsi_inventory", {}))
                temporary.replace(path)

    def write(self, path, maximum_bytes, callback, category="permanent"):
        with self.locked():
            ledger = self._read()
            if ledger.get("seal_policy") or ledger.get("sealed_wsi_inventory"):
                raise ValueError("callback writes disabled with WSI seals; use bounded artifact(path)")
        path = require_no_symlink(path, self.data_root)
        if path.is_relative_to(self.scratch_root) != (category == "scratch"):
            raise ValueError("write category/path mismatch")
        with self.reserve(str(path), maximum_bytes, category):
            # The reservation prevents policy adoption after this second locked
            # check; closing the check/acquire race also protects legacy users.
            with self.locked():
                ledger = self._read()
                if ledger.get("seal_policy") or ledger.get("sealed_wsi_inventory"):
                    raise ValueError("callback writes disabled with WSI seals; use bounded artifact(path)")
            path.parent.mkdir(parents=True, exist_ok=True)
            return callback(path)

    def adopt_seal_policy_quiescent(self):
        """Separate opt-in after caller audits/stops every production writer."""
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("seal policy adoption requires every writer/monitor stopped")
            if ledger.get("sealed_wsi_inventory"):
                raise ValueError("existing older seals require explicit migration and full audit")
            if ledger.get("seal_policy"):
                if ledger["seal_policy"]["schema"] != SEAL_POLICY_SCHEMA:
                    raise ValueError("unknown seal policy")
                return ledger
            ledger["seal_policy"] = {"schema": SEAL_POLICY_SCHEMA, "UTC": now(),
                "directory_blocks_accounted": True, "callback_writes_disabled": True,
                "boundary_full_audit_required": True,
                "pathless_labels": [{"pattern": p, "category": c, "scope": s} for p, c, s in GENERIC_LABELS],
                "replay_wsi_reports_only_in_active_provenance": True,
                "accounting": "max(logical,allocated) per file and directory; full active tree plus immutable sealed roots"}
            usage = self._usage(ledger, full=True)
            ledger["history"].append({"UTC": now(), "event": "quiescent_seal_policy_adoption",
                                       "schema": SEAL_POLICY_SCHEMA})
            ledger["usage"] = usage
            self._save(ledger, usage)
            return ledger

    def sealed_wsi(self, directory):
        directory = require_no_symlink(directory, self.data_root)
        with self.locked():
            value = self._read().get("sealed_wsi_inventory", {}).get(str(directory))
            if value is not None:
                self._check_seal_references(directory, value)
            return value

    def seal_policy_enabled(self):
        with self.locked():
            policy = self._read().get("seal_policy")
            if policy and policy.get("schema") != SEAL_POLICY_SCHEMA:
                raise ValueError("unknown seal policy")
            return bool(policy)

    def _check_seal_references(self, directory, saved):
        if stamp(Path(directory).lstat()) != saved["root_stamp"]:
            raise ValueError("sealed root changed; full audit required")
        for key in ("closure_receipt",):
            path = require_no_symlink(saved[key], self.data_root)
            if hashlib.sha256(path.read_bytes()).hexdigest() != saved[key + "_sha256"]:
                raise ValueError("sealed closure receipt changed")
        for name, item in saved.get("external_cleanup_receipts", {}).items():
            path = require_no_symlink(item["path"], self.data_root)
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("sealed external cleanup receipt changed: " + name)

    def seal_completed_wsi(self, directory, closure_receipt):
        directory = require_no_symlink(directory, self.data_root)
        if directory.parent != self.data_root / "results" / NS / "wsis":
            raise ValueError("only a complete results/NS/wsis/WSI directory may be sealed")
        with self.locked():
            ledger = self._read()
            if ledger.get("seal_policy", {}).get("schema") != SEAL_POLICY_SCHEMA:
                raise ValueError("completed WSI seal policy not explicitly adopted")
            if ledger["reservations"]:
                raise ValueError("sealing requires all writers and monitors stopped")
            seals = ledger.setdefault("sealed_wsi_inventory", {})
            require_unsealed([directory], seals)
            wsi = directory.name
            manifest = self.directory / "wsis" / wsi
            closure_receipt = require_no_symlink(closure_receipt, self.data_root)
            if closure_receipt != manifest / "delivery_closure.json":
                raise ValueError("seal closure must be exact WSI manifest/delivery_closure.json")
            closure_bytes = closure_receipt.read_bytes()
            closure = json.loads(closure_bytes)
            if (closure.get("schema") != CLOSURE_SCHEMA or closure.get("status") != "complete"
                    or closure.get("wsi_id") != wsi):
                raise ValueError("invalid completed WSI seal closure")
            bindings = {"complete_sha256": directory / "complete.json",
                        "metadata_sha256": directory / "compact/metadata.json",
                        "atlas_complete_sha256": directory / "atlas/complete.json",
                        "delivery_complete_sha256": directory / "verification/delivery_complete.json"}
            for key, path in bindings.items():
                if closure.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError("WSI seal closure binding changed: " + key)
            complete = json.loads(bindings["complete_sha256"].read_text())
            atlas = json.loads(bindings["atlas_complete_sha256"].read_text())
            delivery = json.loads(bindings["delivery_complete_sha256"].read_text())
            if (complete.get("status") != "complete" or atlas.get("status") != "complete"
                    or delivery.get("passed") is not True):
                raise ValueError("WSI completion/atlas/delivery gates must pass before seal")
            if (complete.get("wsi_id") != wsi or atlas.get("wsi_id") != wsi
                    or complete.get("metadata_sha256") != closure["metadata_sha256"]
                    or delivery.get("metadata_sha256") != closure["metadata_sha256"]
                    or delivery.get("atlas_complete_sha256") != closure["atlas_complete_sha256"]):
                raise ValueError("WSI closure gate identities/content bindings disagree")
            if bool(closure.get("reused_BR")) != bool(complete.get("reused_BR")):
                raise ValueError("closure BR reuse mismatch")
            external = {}
            if not complete.get("reused_BR"):
                for kind in ("token", "graph"):
                    path = manifest / (kind + "_cleanup_receipt.json")
                    payload = path.read_bytes()
                    if (json.loads(payload).get("status") != "complete" or
                            hashlib.sha256(payload).hexdigest() != closure.get(kind + "_cleanup_receipt_sha256")):
                        raise ValueError("unverified registered scratch cleanup before seal: " + kind)
                    external[kind] = {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}
            # Existing helper proves regular files, no unresolved .tmp/hardlink,
            # and complete receipt. The external closure adds stronger gates.
            proposal = proposed_seal(directory, directory / "complete.json", {})
            proposal.update(inventory_with_directories(directory))
            if stamp(directory.lstat()) != proposal["root_stamp"]:
                raise ValueError("directory changed during seal inventory")
            proposal.update(closure_receipt=str(closure_receipt),
                closure_receipt_sha256=hashlib.sha256(closure_bytes).hexdigest(),
                external_cleanup_receipts=external, seal_policy_schema=SEAL_POLICY_SCHEMA)
            seals[str(directory)] = proposal
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "seal_complete_WSI", "directory": str(directory),
                                     "charged_bytes": proposal["charged_bytes"], "stat_digest": proposal["stat_digest"]})
            ledger["usage"] = usage
            self._save(ledger, usage)
            return proposal

    def full_audit_wsi_boundary(self, wsi_id):
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("full WSI-boundary audit requires quiescent writers")
            for root, saved in ledger.get("sealed_wsi_inventory", {}).items():
                self._check_seal_references(root, saved)
                current = inventory_with_directories(root)
                for key in ("charged_bytes", "logical_bytes", "allocated_bytes", "files", "directories", "stat_digest",
                            "directory_charged_bytes", "file_charged_bytes"):
                    if saved[key] != current[key]:
                        raise ValueError("sealed descendant inventory mismatch: " + root)
            full, cached = self._usage(ledger, full=True), self._usage(ledger)
            for key in ("permanent_bytes", "scratch_bytes", "total_bytes", "source_bytes", "data_bytes"):
                if full[key] != cached[key]:
                    raise ValueError("cached/full boundary inventory mismatch")
            ledger["history"].append({"UTC": now(), "event": "full_WSI_boundary_audit",
                                      "wsi_id": str(wsi_id), "sealed_roots": len(ledger.get("sealed_wsi_inventory", {}))})
            ledger["usage"] = full
            self._save(ledger, full)
            return ledger
