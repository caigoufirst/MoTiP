"""Read-only exact Q source membership; no cell carrier is implied."""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .catalogue import NAMESPACE, SUPPORT_ROLE

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results" / NAMESPACE


class SourceMembershipQuery:
    """D -> actual parent -> every Q motif that contains that parent.

    The factorized atom relation is lossless: an atom has exactly one parent,
    and an instance includes all source atoms of every participating parent.
    No owner selection, nearest-instance assignment, or cell counting occurs.
    """
    def __init__(self, catalogue_dir, component_support):
        self.out = Path(catalogue_dir)
        self.summary = json.loads((self.out / "complete.json").read_text())
        self.state = json.loads((self.out / "state.json").read_text())
        if self.summary["status"] != "complete" or self.summary["namespace"] != NAMESPACE:
            raise ValueError("Complete Q catalogue required")
        self.support = component_support
        self.parent_ids = np.load(self.out / "parent_ids.npy", mmap_mode="r")
        self.parent_positions = {int(p): i for i, p in enumerate(self.parent_ids)}
        self.atom_ids = np.load(self.out / "atom_ids.npy", mmap_mode="r")
        self.atom_parent_ids = np.load(self.out / "atom_parent_ids.npy", mmap_mode="r")
        self.atom_positions = {int(a): i for i, a in enumerate(self.atom_ids)}
        self.types = {int(r["type_numeric"]): r for r in pq.read_table(self.out / "types.parquet").to_pylist()}
        for name in ("instance_parent_offsets", "instance_parents", "parent_instance_offsets", "parent_instances",
                     "parent_atom_offsets", "parent_atoms", "parent_type_offsets", "parent_types", "type_parent_offsets",
                     "type_parents", "instance_types", "instance_keys"):
            setattr(self, name, np.load(self.out / (name + ".npy"), mmap_mode="r"))
        self.shards = self.summary["instance_shards"]
        self.shard_starts = np.asarray([s["first_instance_id"] for s in self.shards], np.int64)
        self._shard_cache = lru_cache(maxsize=2)(lambda path: pq.read_table(path))

    def close(self):
        self._shard_cache.cache_clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _slice(offsets, values, position):
        start, stop = map(int, offsets[position:position + 2])
        return values[start:stop]

    def get_instance(self, instance_id):
        iid = int(instance_id)
        if not 0 <= iid < self.summary["instances"]:
            raise KeyError(iid)
        serial = int(np.searchsorted(self.shard_starts, iid, side="right")) - 1
        shard = self.shards[serial]
        return self._shard_cache(shard["file"]).slice(iid - shard["first_instance_id"], 1).to_pylist()[0]

    def get_instance_parent_ids(self, instance_id):
        iid = int(instance_id)
        if not 0 <= iid < self.summary["instances"]:
            raise KeyError(iid)
        return self._slice(self.instance_parent_offsets, self.instance_parents, iid)

    def get_parent_instance_ids(self, parent_id):
        return self._slice(self.parent_instance_offsets, self.parent_instances, self.parent_positions[int(parent_id)])

    def get_parent_atom_ids(self, parent_id):
        return self._slice(self.parent_atom_offsets, self.parent_atoms, self.parent_positions[int(parent_id)])

    def get_parent_type_ids(self, parent_id):
        return self._slice(self.parent_type_offsets, self.parent_types, self.parent_positions[int(parent_id)])

    def get_type_parent_ids(self, type_numeric):
        numeric = int(type_numeric)
        if numeric not in self.types:
            raise KeyError(numeric)
        return self._slice(self.type_parent_offsets, self.type_parents, numeric)

    def get_atom_parent_id(self, atom_id):
        return int(self.atom_parent_ids[self.atom_positions[int(atom_id)]])

    def get_atom_instance_ids(self, atom_id):
        return self.get_parent_instance_ids(self.get_atom_parent_id(atom_id))

    def iter_instance_atom_ids(self, instance_id):
        for parent in self.get_instance_parent_ids(instance_id):
            yield from map(int, self.get_parent_atom_ids(parent))

    def query_grid(self, x_px, y_px):
        if not math.isfinite(float(x_px)) or not math.isfinite(float(y_px)):
            raise ValueError("Finite global coordinates required")
        x, y = math.floor(x_px), math.floor(y_px)
        base = {"catalogue_namespace": NAMESPACE, "support_role": SUPPORT_ROLE,
                "membership_kind": "source_membership", "cell_carrier_defined": False,
                "unique_cell_host_status": "cell_carrier_not_defined", "host": None,
                "D_pixel_px": [x, y], "memberships": []}
        try:
            parent = int(self.support.read_global(y, y + 1, x, x + 1)[0, 0])
        except (OSError, ValueError, KeyError) as error:
            return dict(base, status="input_unknown", reason=str(error), parent_id=None)
        if parent < 0:
            return dict(base, status="invalid_support", reason="point_outside_frozen_optical_D", parent_id=None)
        if parent not in self.parent_positions:
            return dict(base, status="input_unknown", reason="actual_D_parent_missing_from_Q", parent_id=parent)
        members = []
        for iid in self.get_parent_instance_ids(parent):
            iid = int(iid)
            numeric = int(self.instance_types[iid])
            typ = self.types[numeric]
            members.append({"instance_id": iid, "instance_key": str(self.instance_keys[iid]),
                "type_key": typ["type_key"], "type_numeric": numeric, "shape": typ["shape"],
                "node_count": typ["node_count"], "parent_ids": list(map(int, self.get_instance_parent_ids(iid))),
                "query_parent_id": parent, "membership_kind": "source_membership", "support_role": SUPPORT_ROLE})
        members.sort(key=lambda row: row["instance_key"])
        return dict(base, status="complete" if members else "source_unassigned", parent_id=parent,
                    node_id=parent, memberships=members)

    def query_source_memberships(self, x_um, y_um):
        return self.query_grid(2 * float(x_um), 2 * float(y_um))

    source_membership = query_source_memberships
    query_memberships = query_source_memberships


@lru_cache(maxsize=3)
def open_query(wsi_id, result_root=None):
    from ..v16_3o.geometry_support import ParentSupport
    root = RESULT if result_root is None else Path(result_root)
    folder = root / "slides" / str(wsi_id) / "catalogue"
    state = json.loads((folder / "state.json").read_text())
    if str(state["task"]["wsi_id"]) != str(wsi_id):
        raise ValueError("Q source identity mismatch")
    return SourceMembershipQuery(folder, ParentSupport(state["task"]))


def query_source_memberships(wsi_id, x_um, y_um, result_root=None):
    if not math.isfinite(float(x_um)) or not math.isfinite(float(y_um)):
        raise ValueError("Finite global micrometre coordinates required")
    try:
        result = open_query(str(wsi_id), None if result_root is None else str(result_root)).query_source_memberships(x_um, y_um)
    except (FileNotFoundError, OSError, ValueError, KeyError) as error:
        result = {"status": "input_unknown", "reason": str(error), "memberships": [], "host": None,
                  "support_role": SUPPORT_ROLE, "cell_carrier_defined": False,
                  "unique_cell_host_status": "cell_carrier_not_defined", "catalogue_namespace": NAMESPACE}
    return dict(result, wsi_id=str(wsi_id), x_um=float(x_um), y_um=float(y_um))


source_membership = query_source_memberships
query_memberships = query_source_memberships


def query_unique_cell_host(wsi_id, x_um, y_um, result_root=None):
    result = query_source_memberships(wsi_id, x_um, y_um, result_root)
    if result["status"] not in ("invalid_support", "input_unknown"):
        result["status"] = "cell_carrier_not_defined"
    return result
