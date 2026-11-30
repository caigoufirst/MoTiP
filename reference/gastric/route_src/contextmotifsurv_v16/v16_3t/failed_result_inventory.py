"""Opt-in byte inventory for immutable, independently diagnosed failed results.

Importing this module changes no live ledger or TaskContext dispatch. Adoption
and each inventory admission require no live reservations. Failed results remain
graph_failed/Q=null and are never entered into the completed WSI inventory.
Scratch is deliberately not cached. Direct filesystem writes bypass this API,
as with the existing completed-result policy, and must remain prohibited.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import stat

from .budget import BoundedFile, NS, now
from .budget_history_patch import (RolledStorageBudget, SEAL_POLICY_SCHEMA, WSI_PATTERN,
                                   tree_bytes_with_seals, inventory_with_directories)
from .budget_inventory import require_no_symlink, require_unsealed, stamp

POLICY_KEY = "failed_result_inventory_policy"
INVENTORY_KEY = "failed_result_inventory"
POLICY_SCHEMA = "v16_3t_failed_result_inventory_policy.1"
ENTRY_SCHEMA = "v16_3t_failed_result_inventory.1"
INVENTORY_FIELDS = ("charged_bytes", "logical_bytes", "allocated_bytes", "files", "directories",
                    "stat_digest", "directory_charged_bytes", "file_charged_bytes")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _failure_inventory(root):
    """All bytes, including failed .tmp remnants; reject mutable alias paths."""
    root = Path(root)
    before = stamp(root.lstat())
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            value = path.lstat()
            if stat.S_ISLNK(value.st_mode):
                raise ValueError("failed inventory cannot contain symlink aliases")
            if stat.S_ISREG(value.st_mode) and value.st_nlink != 1:
                raise ValueError("failed inventory cannot contain hardlink aliases")
            if not (stat.S_ISREG(value.st_mode) or stat.S_ISDIR(value.st_mode)):
                raise ValueError("failed inventory requires regular files/directories")
    value = inventory_with_directories(root)
    if stamp(root.lstat()) != before:
        raise ValueError("failed root changed during inventory")
    value["root_stamp"] = before
    return value


class FailedResultStorageBudget(RolledStorageBudget):
    """Separate failed-result cache; all original quotas/history remain active."""

    def _read(self):
        value = super()._read()
        policy = value.get(POLICY_KEY)
        if policy is not None and policy.get("schema") != POLICY_SCHEMA:
            raise ValueError("unknown failed-result inventory policy")
        if value.get(INVENTORY_KEY) and policy is None:
            raise ValueError("failed-result inventory exists without explicit adoption")
        return value

    def _all_immutable(self, ledger):
        completed = ledger.get("sealed_wsi_inventory", {})
        failed = ledger.get(INVENTORY_KEY, {})
        if failed and ledger.get(POLICY_KEY, {}).get("schema") != POLICY_SCHEMA:
            raise ValueError("failed-result cache not explicitly adopted")
        roots = dict(completed)
        for root, value in failed.items():
            path = Path(root)
            if path.parent != self.data_root / "results" / NS / "wsis":
                raise ValueError("failed-result cache may only cover a complete WSI results directory")
            if (value.get("schema") != ENTRY_SCHEMA or value.get("formal_Q", "missing") is not None
                    or value.get("status") != "graph_failed" or value.get("scientific_complete") is not False
                    or value.get("wsi_id") != path.name or value.get("category") != "permanent"):
                raise ValueError("invalid failed-result cache entry")
            require_unsealed([path], roots)
            roots[root] = value
        return roots

    def _usage(self, ledger, *, full=False):
        if not ledger.get(POLICY_KEY) and not ledger.get(INVENTORY_KEY):
            return super()._usage(ledger, full=full)
        immutable = {} if full else self._all_immutable(ledger)
        dirs = ledger.get("seal_policy", {}).get("directory_blocks_accounted", False)
        if not dirs:
            raise ValueError("failed-result inventory requires directory-block accounting")
        scratch = tree_bytes_with_seals(self.scratch_root, {}, directory_blocks=True, quiescent=full)
        data = tree_bytes_with_seals(self.user_root, immutable, directory_blocks=True, quiescent=full)
        source = self.source_bytes()
        source += sum(max(p.stat().st_size, p.stat().st_blocks * 512) for p in
                      [self.source_root / "src/contextmotifsurv_v16/v16_3t",
                       *self.source_root.glob("src/contextmotifsurv_v16/v16_3t/**/*")]
                      if p.is_dir())
        fs = os.statvfs(self.data_root)
        return {"permanent_bytes": data - scratch + source, "scratch_bytes": scratch,
                "total_bytes": data + source, "source_bytes": source, "data_bytes": data,
                "filesystem_available_bytes": fs.f_bavail * fs.f_frsize}

    def _admit_label(self, ledger, label, category):
        if Path(label).is_absolute():
            path = require_no_symlink(label, self.data_root)
            require_unsealed([path], self._all_immutable(ledger))
        # Original finite pathless-label scopes only cover logs, runtime scratch,
        # global verification/provenance and navigation, never wsis/WSI results.
        return super()._admit_label(ledger, label, category)

    @contextmanager
    def artifact(self, path, maximum_bytes, category="permanent"):
        path = require_no_symlink(path, self.data_root)
        if path.is_relative_to(self.scratch_root) != (category == "scratch"):
            raise ValueError("artifact category/path mismatch")
        missing = sum(not p.exists() for p in path.parents if p.is_relative_to(self.data_root))
        with self.reserve(str(path), int(maximum_bytes) + 8192 * (missing + 1), category):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
            with BoundedFile(temporary, maximum_bytes) as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            with self.locked():
                ledger = self._read()
                require_no_symlink(path, self.data_root)
                require_unsealed([path, temporary], self._all_immutable(ledger))
                temporary.replace(path)

    def write(self, path, maximum_bytes, callback, category="permanent"):
        with self.locked():
            ledger = self._read()
            require_unsealed([require_no_symlink(path, self.data_root)], self._all_immutable(ledger))
            if ledger.get(POLICY_KEY) or ledger.get(INVENTORY_KEY):
                raise ValueError("callback writes disabled with failed-result inventory; use artifact")
        return super().write(path, maximum_bytes, callback, category)

    def require_mutable_paths(self, paths):
        with self.locked():
            ledger = self._read()
            resolved = [require_no_symlink(path, self.data_root) for path in paths]
            require_unsealed(resolved, self._all_immutable(ledger))
        return resolved

    def delete(self, path):
        """Explicit guarded single-file deletion; never an automatic cleanup."""
        with self.locked():
            ledger = self._read()
            path = require_no_symlink(path, self.data_root)
            require_unsealed([path], self._all_immutable(ledger))
            path.unlink()
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "guarded_delete", "path": str(path)})
            ledger["usage"] = usage
            self._save(ledger, usage)

    def rename(self, source, destination):
        """Guard both sides of a same-category rename under the shared lock."""
        with self.locked():
            ledger = self._read()
            source = require_no_symlink(source, self.data_root)
            destination = require_no_symlink(destination, self.data_root)
            require_unsealed([source, destination], self._all_immutable(ledger))
            if source.is_relative_to(self.scratch_root) != destination.is_relative_to(self.scratch_root):
                raise ValueError("rename cannot move bytes between budget categories")
            source.replace(destination)
            usage = self._usage(ledger)
            ledger["history"].append({"UTC": now(), "event": "guarded_rename", "source": str(source),
                                       "destination": str(destination)})
            ledger["usage"] = usage
            self._save(ledger, usage)

    def adopt_failed_result_policy_quiescent(self):
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("failed-result policy adoption requires every writer/monitor stopped")
            if (ledger.get("seal_policy", {}).get("schema") != SEAL_POLICY_SCHEMA
                    or ledger["seal_policy"].get("directory_blocks_accounted") is not True):
                raise ValueError("failed-result policy requires prior completed-results accounting policy")
            if ledger.get(POLICY_KEY):
                return ledger
            ledger[POLICY_KEY] = {"schema": POLICY_SCHEMA, "UTC": now(),
                "scratch_cached": False, "failed_tmp_remnants_retained": True,
                "scientific_completion_inferred": False, "full_boundary_stat_audit_required": True,
                "all_old_allocators_stopped_before_adoption": True}
            ledger[INVENTORY_KEY] = {}
            usage = self._usage(ledger, full=True)
            ledger["history"].append({"UTC": now(), "event": "quiescent_failed_result_inventory_adoption",
                                       "schema": POLICY_SCHEMA})
            ledger["usage"] = usage
            self._save(ledger, usage)
            return ledger

    def seal_failed_result(self, ctx):
        """Initial admission validates the exact diagnosed failure and inputs."""
        from .failure_isolation import validate_failure_isolation
        if Path(ctx.data_root) != self.data_root or Path(ctx.source_root) != self.source_root:
            raise ValueError("failure context does not belong to this allocator")
        directory = require_no_symlink(ctx.result_dir, self.data_root)
        if (directory.parent != self.data_root / "results" / NS / "wsis"
                or not re.fullmatch(WSI_PATTERN, directory.name)
                or directory.name != ctx.wsi_id
                or Path(ctx.manifest_dir) != self.directory / "wsis" / ctx.wsi_id):
            raise ValueError("only one exact frozen WSI result root may be failure-sealed")
        with self.locked():
            ledger = self._read()
            if ledger.get(POLICY_KEY, {}).get("schema") != POLICY_SCHEMA:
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

    def _check_failed_references(self, directory, saved):
        directory = Path(directory)
        if stamp(directory.lstat()) != saved["root_stamp"]:
            raise ValueError("failed-result root changed; full audit required")
        if (saved.get("schema") != ENTRY_SCHEMA or saved.get("status") != "graph_failed"
                or saved.get("formal_Q", "missing") is not None or saved.get("scientific_complete") is not False
                or saved.get("wsi_id") != directory.name):
            raise ValueError("failed result must never become scientific completion")
        refs = saved["references"]
        values = {}
        for key in ("failure_isolation", "diagnosis", "independent_review"):
            ref = refs[key]
            path = require_no_symlink(ref["path"], self.data_root)
            if _sha(path) != ref["sha256"]:
                raise ValueError("failed-result reference changed: " + key)
            values[key] = json.loads(path.read_text())
        isolation, diagnosis, review = [values[k] for k in ("failure_isolation", "diagnosis", "independent_review")]
        if (isolation.get("wsi_id") != directory.name or isolation.get("classification") != "wsi_graph_validation_failure"
                or isolation.get("status") != "graph_failed" or isolation.get("formal_Q", "missing") is not None
                or isolation.get("diagnosis") != refs["diagnosis"] or isolation.get("independent_review") != refs["independent_review"]
                or diagnosis.get("triangulation_passed") is not False or diagnosis.get("formal_Q", "missing") is not None
                or review.get("passed") is not True or review.get("diagnosis") != refs["diagnosis"]):
            raise ValueError("failed-result scientific evidence no longer binds failed/null status")
        state = json.loads((self.directory / "wsis" / directory.name / "checkpoint.json").read_text())
        if state.get("wsi_id") != directory.name or state.get("formal_Q", "missing") is not None or state.get("status") not in ("graph_failed", "engineering_failure"):
            raise ValueError("failed-result checkpoint no longer failed/null")
        if state.get("failure", {}).get("status") in ("token_replay_mismatch", "storage_budget_block",
                                                     "RGB_replay_mismatch", "input_integrity_failure"):
            raise ValueError("hard-stop checkpoint cannot be reclassified by failed-result inventory")
        for name in ("complete.json", "compact/Q/state_Q.parquet", "compact/Q/patch_Q.parquet"):
            if (directory / name).exists():
                raise ValueError("failed result contains formal completed measurement")
        verification = directory / "verification/wsi_complete.json"
        if verification.exists() and json.loads(verification.read_text()).get("passed"):
            raise ValueError("failed result unexpectedly contains passed final verification")

    def failed_result(self, directory):
        directory = require_no_symlink(directory, self.data_root)
        with self.locked():
            saved = self._read().get(INVENTORY_KEY, {}).get(str(directory))
            if saved is not None:
                self._check_failed_references(directory, saved)
            return saved

    def full_audit_wsi_boundary(self, wsi_id):
        with self.locked():
            ledger = self._read()
            if ledger["reservations"]:
                raise ValueError("full boundary audit requires quiescent writers")
            self._all_immutable(ledger)
            for roots, check in ((ledger.get("sealed_wsi_inventory", {}), self._check_seal_references),
                                 (ledger.get(INVENTORY_KEY, {}), self._check_failed_references)):
                for root, saved in roots.items():
                    check(root, saved)
                    current = inventory_with_directories(root)
                    if any(saved[key] != current[key] for key in INVENTORY_FIELDS):
                        raise ValueError("immutable descendant inventory mismatch: " + root)
            full, cached = self._usage(ledger, full=True), self._usage(ledger)
            for key in ("permanent_bytes", "scratch_bytes", "total_bytes", "source_bytes", "data_bytes"):
                if full[key] != cached[key]:
                    raise ValueError("cached/full boundary inventory mismatch")
            ledger["history"].append({"UTC": now(), "event": "full_WSI_boundary_audit",
                "wsi_id": str(wsi_id), "sealed_roots": len(ledger.get("sealed_wsi_inventory", {})),
                "failed_result_roots": len(ledger.get(INVENTORY_KEY, {})), "failed_results_count_as_complete": False})
            ledger["usage"] = full
            self._save(ledger, full)
            return ledger
