"""Explicit WSI-boundary storage spillover with one ledger and global quota.

The scientific namespace and primary manifests are unchanged. Adoption requires
quiescent writers. Only the dedicated overflow tree is added to accounting;
existing /data assets are never scanned or admitted as new task output.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import uuid

from .budget import BoundedFile, StorageBudgetBlock, HARD, PERMANENT, SCRATCH, METADATA_MARGIN, NS, now
from .budget_history_patch import (CLOSURE_SCHEMA, SEAL_POLICY_SCHEMA, WSI_PATTERN,
    generic_scope, prepare_history, commit_history, inventory_with_directories)
from .budget_inventory import require_no_symlink, require_unsealed, proposed_seal, stamp, overlap
from .failed_result_inventory import (POLICY_KEY as FAILED_POLICY_KEY,
    POLICY_SCHEMA as FAILED_POLICY_SCHEMA, INVENTORY_KEY, ENTRY_SCHEMA,
    INVENTORY_FIELDS, _failure_inventory, _sha)
from .single_pass_budget import SinglePassStorageBudget, ACCOUNTING_FIELDS, scan_data_and_scratch

POLICY_KEY = "multi_root_storage_policy"
POLICY_SCHEMA = "v16_3t_multi_root_storage_policy.1"
ROUTE_SCHEMA = "v16_3t_storage_route.1"
PRIMARY = Path("/data01/yixuandai/project/routes/contextmotifsurv_v1_6")
OVERFLOW = Path("/data/yixuandai/contextmotifsurv_v16_3t_overflow")
PRIMARY_FLOOR = 50_000_000_000


def _regular(path):
    try:
        value = Path(path).lstat()
    except FileNotFoundError:
        return
    if stat.S_ISREG(value.st_mode) and value.st_nlink != 1:
        raise ValueError("shared hardlink is not permitted: " + str(path))
    if not (stat.S_ISDIR(value.st_mode) or stat.S_ISREG(value.st_mode)):
        raise ValueError("only regular files and directories are permitted: " + str(path))


class MultiRootStorageBudget(SinglePassStorageBudget):
    PRIMARY = PRIMARY
    OVERFLOW = OVERFLOW

    def __init__(self, data_root, source_root):
        super().__init__(data_root, source_root)
        if self.data_root != self.PRIMARY:
            raise ValueError("multi-root ledger must retain the exact primary root")
        self.bulk_roots = (self.data_root, self.OVERFLOW)
        self.scratch_roots = tuple(root / "scratch" / NS for root in self.bulk_roots)

    @classmethod
    def validate_marker(cls, ledger):
        value = ledger.get(POLICY_KEY)
        if (not isinstance(value, dict) or value.get("schema") != POLICY_SCHEMA
                or value.get("primary_root") != str(cls.PRIMARY)
                or value.get("overflow_root") != str(cls.OVERFLOW)
                or value.get("primary_bulk_floor_bytes") != PRIMARY_FLOOR
                or value.get("policy_path") != str(cls.PRIMARY / "manifests" / NS / "storage_policy_v2.json")
                or not re.fullmatch(r"[0-9a-f]{64}", str(value.get("policy_sha256", "")))
                or value.get("one_shared_ledger") is not True):
            raise ValueError("invalid multi-root storage adoption marker")
        SinglePassStorageBudget._validate_policy(ledger)
        return value

    def _policy(self):
        path = require_no_symlink(self.directory / "storage_policy_v2.json", self.data_root)
        _regular(path)
        payload = path.read_bytes()
        value = json.loads(payload)
        if (value.get("schema") != "v16_3t_storage_policy.2"
                or value.get("primary_root") != str(self.data_root)
                or value.get("overflow_root") != str(self.OVERFLOW)
                or value.get("primary_bulk_floor_bytes") != PRIMARY_FLOOR
                or value.get("hard_limit_bytes") != HARD
                or type(value.get("primary_wsi_admission_margin_bytes")) is not int
                or value["primary_wsi_admission_margin_bytes"] < PRIMARY_FLOOR
                or value.get("control_metadata_may_use_headroom") is not True
                or value.get("whole_WSI_route") is not True):
            raise ValueError("storage policy differs from the authorized two-root policy")
        return value, hashlib.sha256(payload).hexdigest()

    def _read(self):
        ledger = super()._read()
        if POLICY_KEY in ledger:
            marker = self.validate_marker(ledger)
            if marker["policy_sha256"] != self._policy()[1]:
                raise ValueError("adopted storage policy changed")
        return ledger

    def root_for(self, path):
        path = Path(path)
        if not path.is_absolute():
            raise ValueError("absolute budget paths are required")
        path = Path(os.path.abspath(path))
        for root in self.bulk_roots:
            if path.is_relative_to(root):
                require_no_symlink(path, root)
                return root
        raise ValueError("path outside exact primary/overflow output roots")

    def category_for(self, path):
        path = Path(os.path.abspath(path))
        self.root_for(path)
        return "scratch" if any(path.is_relative_to(root) for root in self.scratch_roots) else "permanent"

    def _route_root(self, wsi):
        if not re.fullmatch(WSI_PATTERN, wsi):
            raise ValueError("invalid WSI path identity")
        route_path = require_no_symlink(self.directory / "wsis" / wsi / "storage_route.json", self.data_root)
        alternate = (self.OVERFLOW / "results" / NS / "wsis" / wsi,
                     self.OVERFLOW / "scratch" / NS / wsi)
        if not route_path.exists():
            if any(p.exists() or p.is_symlink() for p in alternate):
                raise ValueError("overflow WSI exists without its immutable routing record")
            return self.data_root
        _regular(route_path)
        row = json.loads(route_path.read_text())
        root = {"primary": self.data_root, "overflow": self.OVERFLOW}.get(row.get("root_id"))
        if (root is None or row.get("schema") != ROUTE_SCHEMA or row.get("wsi_id") != wsi
                or row.get("namespace") != NS
                or row.get("result_dir") != str(root / "results" / NS / "wsis" / wsi)
                or row.get("scratch_dir") != str(root / "scratch" / NS / wsi)
                or row.get("policy_sha256") != self._policy()[1]):
            raise ValueError("invalid or changed per-WSI storage route")
        if root == self.data_root and any(p.exists() or p.is_symlink() for p in alternate):
            raise ValueError("primary WSI route conflicts with overflow assets")
        if root == self.OVERFLOW:
            for previous in (self.data_root / "results" / NS / "wsis" / wsi,
                             self.data_root / "scratch" / NS / wsi):
                require_no_symlink(previous, self.data_root)
                if previous.exists() and (not previous.is_dir() or any(previous.iterdir())):
                    raise ValueError("overflow WSI route would split existing primary assets")
        return root

    def resolve_path(self, path, category=None):
        root = self.root_for(path)
        path = require_no_symlink(path, root)
        _regular(path)
        if category is not None and (category not in ("permanent", "scratch") or self.category_for(path) != category):
            raise ValueError("budget category/path mismatch")
        result_base = root / "results" / NS / "wsis"
        scratch_base = root / "scratch" / NS
        archive_base = root / "provenance" / NS / "engineering/graph_parallel_partial_shards"
        matched = False
        for base in (result_base, scratch_base, archive_base):
            if path.is_relative_to(base) and path != base:
                name = path.relative_to(base).parts[0]
                if re.fullmatch(WSI_PATTERN, name):
                    if self._route_root(name) != root:
                        raise ValueError("WSI write root disagrees with its immutable route")
                    matched = True
                elif root == self.OVERFLOW:
                    raise ValueError("overflow writes require an exact routed WSI")
        if root == self.OVERFLOW and not matched:
            raise ValueError("overflow admits only routed WSI results, scratch and graph partial archives")
        return path

    def _result_directory(self, directory):
        directory = self.resolve_path(directory, "permanent")
        if directory != self._route_root(directory.name) / "results" / NS / "wsis" / directory.name:
            raise ValueError("expected the exact routed WSI result directory")
        return directory

    def _all_immutable(self, ledger):
        completed = ledger.get("sealed_wsi_inventory", {})
        failed = ledger.get(INVENTORY_KEY, {})
        if failed and ledger.get(FAILED_POLICY_KEY, {}).get("schema") != FAILED_POLICY_SCHEMA:
            raise ValueError("failed-result inventory not adopted")
        roots = {}
        for root, value in completed.items():
            self._result_directory(root)
            require_unsealed([root], roots)
            roots[root] = value
        for root, value in failed.items():
            directory = self._result_directory(root)
            if (value.get("schema") != ENTRY_SCHEMA or value.get("formal_Q", "missing") is not None
                    or value.get("status") != "graph_failed" or value.get("scientific_complete") is not False
                    or value.get("wsi_id") != directory.name or value.get("category") != "permanent"):
                raise ValueError("invalid failed-result inventory entry")
            require_unsealed([root], roots)
            roots[root] = value
        return roots

    @staticmethod
    def _filesystem(path):
        path = Path(path)
        while not path.exists():
            if path == path.parent:
                raise ValueError("no existing filesystem ancestor")
            path = path.parent
        observed = path.stat()
        fs = os.statvfs(path)
        return int(observed.st_dev), int(fs.f_bavail * fs.f_frsize)

    def _usage(self, ledger, *, full=False):
        if POLICY_KEY not in ledger:
            return super()._usage(ledger, full=full)
        self.validate_marker(ledger)
        immutable = self._all_immutable(ledger)
        data = scratch = 0
        for tree, scratch_root in ((self.user_root, self.scratch_roots[0]),
                                   (self.OVERFLOW, self.scratch_roots[1])):
            selected = {} if full else {k: v for k, v in immutable.items() if Path(k).is_relative_to(tree)}
            charged, temporary = scan_data_and_scratch(tree, scratch_root, selected, quiescent=full)
            data += charged
            scratch += temporary
        source = self.source_bytes()
        source += sum(max(p.stat().st_size, p.stat().st_blocks * 512) for p in
            [self.source_root / "src/contextmotifsurv_v16/v16_3t",
             *self.source_root.glob("src/contextmotifsurv_v16/v16_3t/**/*")] if p.is_dir())
        devices = {}
        for path in (*self.bulk_roots, self.source_root):
            device, available = self._filesystem(path)
            row = devices.setdefault(str(device), {"available_bytes": available, "roots": []})
            row["available_bytes"] = min(row["available_bytes"], available)
            row["roots"].append(str(path))
        primary_device, available = self._filesystem(self.data_root)
        return {"permanent_bytes": data - scratch + source, "scratch_bytes": scratch,
            "total_bytes": data + source, "source_bytes": source, "data_bytes": data,
            "filesystem_available_bytes": available, "primary_filesystem_device": primary_device,
            "filesystem_available_by_device": devices}

    def _preflight(self, usage, reservations, extra=None, *, metadata_bytes=0):
        rows = list(reservations.values()) + ([] if extra is None else [extra])
        by_category = {c: sum(int(r["maximum_bytes"]) for r in rows if r["category"] == c)
                       for c in ("permanent", "scratch")}
        failures = []
        if usage["permanent_bytes"] + by_category["permanent"] + metadata_bytes > PERMANENT:
            failures.append("permanent_target")
        if usage["scratch_bytes"] + by_category["scratch"] > SCRATCH:
            failures.append("scratch_envelope")
        if usage["total_bytes"] + sum(by_category.values()) + metadata_bytes > HARD:
            failures.append("hard_2TB_total")
        devices = usage["filesystem_available_by_device"]
        primary_device = str(usage["primary_filesystem_device"])
        reserved = {device: 0 for device in devices}
        for row in rows:
            device = str(row.get("filesystem_device", ""))
            if device not in reserved:
                raise ValueError("reservation lacks a known target filesystem")
            reserved[device] += int(row["maximum_bytes"])
        reserved[primary_device] += int(metadata_bytes)
        for device, count in reserved.items():
            if count > devices[device]["available_bytes"]:
                failures.append("actual_filesystem_available:" + device)
        # Existing reservations were admitted before writing. Do not block a
        # release or ledger recovery merely because another user consumed disk.
        if extra is not None and extra.get("primary_bulk"):
            if reserved[primary_device] + PRIMARY_FLOOR > devices[primary_device]["available_bytes"]:
                failures.append("primary_bulk_50GB_floor")
        if failures:
            raise StorageBudgetBlock(json.dumps({"reasons": failures, "usage": usage,
                "reserved_by_device": reserved, "metadata_bytes": metadata_bytes}))

    def _scope(self, path, category):
        path = self.resolve_path(path, category)
        root = self.root_for(path)
        device, _ = self._filesystem(root)
        bulk = root == self.data_root and (overlap(path, root / "results" / NS / "wsis")
                                         or overlap(path, self.scratch_roots[0]))
        return {"path": str(path), "root": str(root), "filesystem_device": device, "primary_bulk": bulk}

    def _require_mutable_storage_metadata(self, paths, *, destructive=False):
        policy = self.directory / "storage_policy_v2.json"
        for path in map(Path, paths):
            if path == policy or (path.parent == policy.parent and path.name.startswith(policy.name + ".")):
                raise ValueError("the adopted storage policy is immutable")
            route = path.parent / "storage_route.json"
            if (path.parent.parent == self.directory / "wsis"
                    and (path == route or path.name.startswith(route.name + ".")) and route.exists()):
                raise ValueError("an assigned WSI storage route is immutable")
            if destructive and (policy.is_relative_to(path) or any(
                    item.is_relative_to(path) for item in (self.directory / "wsis").glob("*/storage_route.json"))):
                raise ValueError("cannot move/remove an ancestor of immutable storage metadata")

    def _admit_label(self, ledger, label, category):
        if Path(label).is_absolute():
            row = self._scope(label, category)
            self._require_mutable_storage_metadata([row["path"]])
            require_unsealed([row["path"]], self._all_immutable(ledger))
            return row
        scope = generic_scope(label, category)
        if category == "scratch":
            match = re.fullmatch(r"slot([0-3])_[0-9]+_runtime_temp", str(label))
            if match:
                wsi = os.environ.get("V16_3T_WSI", "")
                if not re.fullmatch(WSI_PATTERN, wsi) or self._route_root(wsi) != self.data_root:
                    raise ValueError("legacy slot temporary requires its original primary WSI")
                frozen = json.loads((self.directory / "frozen_inputs.json").read_text())
                tasks = [row for row in frozen["tasks"] if row.get("wsi_id") == wsi and row.get("kind") == "baseline"]
                if len(tasks) != 1:
                    raise ValueError("legacy slot temporary requires one frozen development baseline")
                path = self.scratch_roots[0] / wsi / ("slot" + match[1])
                if os.environ.get("TMPDIR") != str(path):
                    raise ValueError("legacy slot temporary differs from its actual TMPDIR")
            elif label == "BR_replay_libraries_temporary_files":
                wsi = "TCGA-BR-7703-01Z-00-DX1"
                if self._route_root(wsi) != self.data_root:
                    raise ValueError("legacy BR replay must retain primary scratch")
                path = self.scratch_roots[0] / wsi / "replay" / str(os.getpid())
            else:
                raise ValueError("multi-root temporary reservations require an absolute scratch path")
            row = self._scope(path, category)
            require_unsealed([path], self._all_immutable(ledger))
            return {**row, "audited_scope": scope}
        if label == "freeze_356_inputs_and_navigation":
            raise ValueError("multi-root policy cannot repeat original input registration")
        root = self.source_root if label == "T_delivery_source_report_mirrors" else self.data_root
        device, _ = self._filesystem(root)
        return {"audited_scope": scope, "root": str(root), "filesystem_device": device, "primary_bulk": False}

    def acquire(self, label, maximum_bytes, category="permanent"):
        import psutil
        if type(maximum_bytes) is not int or maximum_bytes <= 0 or category not in ("permanent", "scratch"):
            raise ValueError("positive integer reservation and permanent/scratch category required")
        with self.locked():
            ledger = self._read()
            if POLICY_KEY not in ledger:
                raise ValueError("multi-root writes require explicit quiescent adoption")
            scope = self._admit_label(ledger, label, category)
            usage = self._usage(ledger)
            row = {"label": str(label), "maximum_bytes": maximum_bytes, "category": category,
                "pid": os.getpid(), "process_create_time": psutil.Process().create_time(), "UTC": now(), **scope}
            self._preflight(usage, ledger["reservations"], row, metadata_bytes=METADATA_MARGIN)
            key = uuid.uuid4().hex
            ledger["reservations"][key] = row
            ledger["usage"] = usage
            ledger["history"].append({"UTC": now(), "event": "reserve", "id": key, **row})
            self._save(ledger, usage)
            return key

    def _save(self, ledger, usage):
        if POLICY_KEY not in ledger:
            return super()._save(ledger, usage)
        directory = self.directory / "budget_history_v1"
        plans, pointer, recent = prepare_history(directory, ledger.get("history", []), ledger.get("history_rollover"))
        ledger["history_rollover"], ledger["history"] = pointer, recent
        payload = (json.dumps(ledger, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        transaction_bytes = len(payload) + sum(len(p["append"]) + 4096 for p in plans) + 16384
        if transaction_bytes > METADATA_MARGIN:
            raise StorageBudgetBlock("history/ledger transaction exceeds its 32 MB envelope")
        self._preflight(usage, ledger.get("reservations", {}), metadata_bytes=transaction_bytes)
        commit_history(directory, plans)
        temporary = self.ledger_path.with_name(self.ledger_path.name + "." + str(os.getpid()) + ".tmp")
        require_no_symlink(temporary, self.data_root)
        _regular(temporary)
        with BoundedFile(temporary, len(payload) + 4096) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.ledger_path)

    @contextmanager
    def artifact(self, path, maximum_bytes, category="permanent"):
        path = self.resolve_path(path, category)
        root = self.root_for(path)
        fs = os.statvfs(root)
        block = max(4096, fs.f_frsize, fs.f_bsize)
        missing = sum(not parent.exists() for parent in path.parents if parent.is_relative_to(root))
        charged = ((int(maximum_bytes) + block - 1) // block) * block
        with self.reserve(str(path), charged + max(8192, block) * (missing + 1), category):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
            self.resolve_path(temporary, category)
            if temporary.exists():
                raise ValueError("existing atomic partial must be retained")
            with BoundedFile(temporary, maximum_bytes) as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            observed = temporary.lstat()
            if max(observed.st_size, observed.st_blocks * 512) > charged:
                raise StorageBudgetBlock("artifact allocated bytes exceed its reservation")
            with self.locked():
                ledger = self._read()
                self.resolve_path(path, category)
                self.resolve_path(temporary, category)
                self._require_mutable_storage_metadata([path, temporary])
                require_unsealed([path, temporary], self._all_immutable(ledger))
                temporary.replace(path)

    def write(self, *args, **kwargs):
        raise ValueError("multi-root callback writes are disabled; use artifact")

    def require_mutable_paths(self, paths):
        with self.locked():
            ledger = self._read()
            resolved = [self.resolve_path(path) for path in paths]
            self._require_mutable_storage_metadata(resolved)
            require_unsealed(resolved, self._all_immutable(ledger))
            return resolved

    def delete(self, path):
        with self.locked():
            ledger = self._read()
            path = self.resolve_path(path)
            self._require_mutable_storage_metadata([path], destructive=True)
            require_unsealed([path], self._all_immutable(ledger))
            path.unlink()
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "guarded_delete", "path": str(path)})
            ledger["usage"] = usage
            self._save(ledger, usage)

    def rename(self, source, destination):
        with self.locked():
            ledger = self._read()
            source, destination = self.resolve_path(source), self.resolve_path(destination)
            self._require_mutable_storage_metadata([source, destination], destructive=True)
            require_unsealed([source, destination], self._all_immutable(ledger))
            if self.category_for(source) != self.category_for(destination):
                raise ValueError("rename cannot move bytes between categories")
            if self._filesystem(source)[0] != self._filesystem(destination.parent)[0]:
                raise ValueError("cross-filesystem rename forbidden; retain partials on their original device")
            if destination.exists():
                raise ValueError("rename destination already exists; do not replace evidence")
            source.replace(destination)
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "guarded_rename", "source": str(source),
                                      "destination": str(destination)})
            ledger["usage"] = usage
            self._save(ledger, usage)

    def sealed_wsi(self, directory):
        directory = self._result_directory(directory)
        with self.locked():
            value = self._read().get("sealed_wsi_inventory", {}).get(str(directory))
            if value is not None:
                self._check_seal_references(directory, value)
            return value

    def failed_result(self, directory):
        directory = self._result_directory(directory)
        with self.locked():
            value = self._read().get(INVENTORY_KEY, {}).get(str(directory))
            if value is not None:
                self._check_failed_references(directory, value)
            return value

    def adopt_multi_root_policy_quiescent(self, policy_path):
        """Retain old inventories; account explicitly for the empty new root."""
        policy_path = require_no_symlink(policy_path, self.data_root)
        if policy_path != self.directory / "storage_policy_v2.json":
            raise ValueError("policy must be in the primary namespace manifest")
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("multi-root adoption requires every writer/monitor stopped")
            if POLICY_KEY in ledger:
                return ledger
            policy, policy_sha = self._policy()
            require_no_symlink(self.OVERFLOW, self.OVERFLOW)
            if not self.OVERFLOW.is_dir():
                raise ValueError("overflow root must be created under the prior engineering reservation")
            for _, _, files in os.walk(self.OVERFLOW, followlinks=False):
                if files:
                    raise ValueError("initial overflow must contain only empty directories")
            for roots, check in ((ledger.get("sealed_wsi_inventory", {}), self._check_seal_references),
                                 (ledger.get(INVENTORY_KEY, {}), self._check_failed_references)):
                for root, saved in roots.items():
                    check(root, saved)
                    current = inventory_with_directories(root)
                    if any(saved[key] != current[key] for key in INVENTORY_FIELDS):
                        raise ValueError("immutable result changed before storage adoption")
            old_full, old_cached = super()._usage(ledger, full=True), super()._usage(ledger)
            if any(old_full[k] != old_cached[k] for k in ACCOUNTING_FIELDS):
                raise ValueError("old full/cached accounting differs")
            marker = {"schema": POLICY_SCHEMA, "UTC": now(), "primary_root": str(self.data_root),
                "overflow_root": str(self.OVERFLOW), "primary_bulk_floor_bytes": PRIMARY_FLOOR,
                "policy_path": str(policy_path), "policy_sha256": policy_sha,
                "one_shared_ledger": True, "all_old_allocators_stopped_before_adoption": True}
            candidate = {**ledger, POLICY_KEY: marker}
            new_full, new_cached = self._usage(candidate, full=True), self._usage(candidate)
            added_data, added_scratch = scan_data_and_scratch(self.OVERFLOW, self.scratch_roots[1], {}, quiescent=True)
            expected = {"source_bytes": 0, "data_bytes": added_data, "total_bytes": added_data,
                        "scratch_bytes": added_scratch, "permanent_bytes": added_data - added_scratch}
            if any(new_full[k] != new_cached[k] or new_full[k] - old_full[k] != expected[k] for k in ACCOUNTING_FIELDS):
                raise ValueError("multi-root accounting differs beyond explicitly charged empty-root directories")
            ledger[POLICY_KEY] = {**marker, "adoption_old_usage": old_full,
                "adoption_new_usage_before_commit": new_full, "empty_overflow_directory_delta": expected}
            ledger["history"].append({"UTC": now(), "event": "quiescent_multi_root_storage_adoption",
                "old_full_cached_equal": True, "new_full_cached_equal": True,
                "explicit_directory_delta": expected, "existing_assets_moved": False})
            ledger["usage"] = new_full
            self._save(ledger, new_full)
            return ledger

    def seal_completed_wsi(self, directory, closure_receipt):
        directory = self._result_directory(directory)
        with self.locked():
            ledger = self._read()
            if ledger.get("seal_policy", {}).get("schema") != SEAL_POLICY_SCHEMA:
                raise ValueError("completed WSI seal policy not explicitly adopted")
            if ledger["reservations"]:
                raise ValueError("sealing requires all writers and monitors stopped")
            seals = ledger.setdefault("sealed_wsi_inventory", {})
            require_unsealed([directory], self._all_immutable(ledger))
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

    def seal_failed_result(self, ctx):
        """Initial admission validates the exact diagnosed failure and inputs."""
        from .failure_isolation import validate_failure_isolation
        if Path(ctx.data_root) != self.data_root or Path(ctx.source_root) != self.source_root:
            raise ValueError("failure context does not belong to this allocator")
        directory = self._result_directory(ctx.result_dir)
        if (not re.fullmatch(WSI_PATTERN, directory.name)
                or directory.name != ctx.wsi_id
                or Path(ctx.manifest_dir) != self.directory / "wsis" / ctx.wsi_id):
            raise ValueError("only one exact frozen WSI result root may be failure-sealed")
        with self.locked():
            ledger = self._read()
            if ledger.get(FAILED_POLICY_KEY, {}).get("schema") != FAILED_POLICY_SCHEMA:
                raise ValueError("failed-result inventory policy not explicitly adopted")
            if ledger["reservations"]:
                raise ValueError("failure inventory admission requires every writer/monitor stopped")
            require_unsealed([directory], self._all_immutable(ledger))
            isolation = validate_failure_isolation(ctx)
            if isolation is None or isolation.get("raw_tokens_retained") is not True:
                raise ValueError("independent failure isolation and retained raw tokens required")
            isolation_path = require_no_symlink(ctx.manifest_dir / "failure_isolation.json", self.data_root)
            refs = {"failure_isolation": {"path": str(isolation_path), "sha256": _sha(isolation_path)},
                    "diagnosis": isolation["diagnosis"], "independent_review": isolation["independent_review"]}
            proposal = _failure_inventory(directory)
            proposal.update(schema=ENTRY_SCHEMA, category="permanent", failure_inventory_UTC=now(),
                wsi_id=ctx.wsi_id, status="graph_failed", formal_Q=None, scientific_complete=False,
                tmp_remnants_retained=True, scratch_tokens_remain_uncached=True, references=refs)
            self._check_failed_references(directory, proposal)
            ledger.setdefault(INVENTORY_KEY, {})[str(directory)] = proposal
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "inventory_immutable_failed_WSI_results",
                "directory": str(directory), "charged_bytes": proposal["charged_bytes"],
                "status": "graph_failed", "formal_Q": None, "stat_digest": proposal["stat_digest"]})
            ledger["usage"] = usage
            self._save(ledger, usage)
            return proposal
