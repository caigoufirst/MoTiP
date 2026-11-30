"""Read-only exact cell and induced-instance queries over the compact store.

No WSI pixel read, model forward, detection, graph construction or state fitting
is performed. Cell masks remain exact, including holes and original shape.
"""
from pathlib import Path
import base64
import hashlib
import json

import numpy as np
import pyarrow as pa

from .compact import CompactReader, TOPOLOGIES
from .context import PatchStateOracle
from .replay import canonical_json, file_hash


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.dtype == bool and value.ndim == 2:
            packed = np.packbits(value.ravel(), bitorder="little")
            return {"encoding": "base64_packbits_little", "shape": list(value.shape),
                    "dtype": "bool", "order": "C", "true_pixels": int(value.sum()),
                    "data": base64.b64encode(packed.tobytes()).decode("ascii"),
                    "unpacked_uint8_sha256": hashlib.sha256(value.astype(np.uint8).tobytes()).hexdigest()}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"encoding": "hex", "bytes": len(value), "data": value.hex()}
    return value


class Query:
    def __init__(self, context):
        self.ctx = context
        self.directory = context.result_dir / "compact"
        self.reader = CompactReader(self.directory)
        complete = json.loads((context.result_dir / "complete.json").read_text())
        if complete.get("status") != "complete" or complete["metadata_sha256"] != file_hash(self.directory / "metadata.json"):
            raise ValueError("queries require a verified complete WSI with unchanged metadata")
        if self.reader.metadata["wsi_id"] != context.wsi_id:
            raise ValueError("compact WSI identity mismatch")
        self.oracle = PatchStateOracle(context)
        self.ids, self.points = self.reader.load_node_arrays()
        self.provenance = {"wsi_id": context.wsi_id, "patient_id": context.patient_id,
                           "graph_version": self.reader.metadata["graph_version"],
                           "metadata_sha256": complete["metadata_sha256"],
                           "source_complete_sha256": file_hash(context.result_dir / "complete.json"),
                           "raw_token_retention": "replay_source_digest_bounded_witnesses",
                           "O": None, "F": None, "O_F_reason": "cell_dictionary_not_frozen"}

    def cell(self, cell_id, *, allow_raw=True):
        """Return exact raw fields, original binary mask, source and graph role."""
        if not cell_id.startswith(self.ctx.wsi_id + ":"):
            raise ValueError("cell ID belongs to a different WSI")
        try:
            value = self.reader.cell(cell_id)
            value["qualified_graph_node"] = True
        except KeyError:
            if not allow_raw:
                raise
            raw_ids, _ = self.reader.load_raw_arrays()
            index = int(np.searchsorted(raw_ids, cell_id))
            if not 0 <= index < len(raw_ids) or raw_ids[index] != cell_id:
                raise KeyError(cell_id)
            value = self.reader.raw_cell(index)
            value.update(cell_id=cell_id, cell_index=None, qualified_graph_node=False)
        raw_ids, _ = self.reader.load_raw_arrays()
        representative = value["representative_raw_index"]
        value["representative_raw_id"] = str(raw_ids[representative]) if representative >= 0 else None
        owner, status = self.oracle.query_points(value["x_um"], value["y_um"])
        value["source_patch_id"] = str(self.oracle.patch_ids[int(owner)]) if int(status) == 0 else None
        value["source_raw_state"] = int(self.oracle.states[int(owner)]) if int(status) == 0 else None
        value["source_host_status"] = ("assigned", "invalid_support", "input_unknown")[int(status)]
        value["tile_source"] = self.reader.tile_receipt(value["tile_id"])["tile"]
        value["mask_semantics"] = "original exact nuclear instance mask, holes retained"
        value["token_values"] = None
        value["token_access"] = "replay_wsi.replay_cell; no implicit GPU work in query"
        value["provenance"] = self.provenance
        return value

    def _decorate(self, row, shard, ordinal, include_cells):
        value = {**row, "query_location": {"shard": shard, "topology_row": int(ordinal)},
                 "provenance": self.provenance}
        members = [int(value[k]) for k in ("a", "b", "c") if int(value[k]) >= 0]
        topology = value["cell_topology"]
        if topology == "open_path":
            center = int(value["enumeration_center"])
            value["path_center_index"] = center
            value["path_center_cell_id"] = str(self.ids[center])
            value["member_roles"] = ["center" if i == center else "endpoint" for i in members]
        else:
            value["path_center_index"] = value["path_center_cell_id"] = None
            value["member_roles"] = ["dyad_member" if topology == "dyad" else "triangle_member"] * len(members)
        if include_cells:
            value["cells"] = [self.cell(cid, allow_raw=False) for cid in value["cell_ids"]]
        return value

    def _shard(self, center):
        found = [s["name"] for s in self.reader.metadata["instance_shards"] if s["start"] <= center < s["end"]]
        if len(found) != 1:
            raise KeyError("enumeration center absent from fixed shards")
        return found[0]

    def instance_by_members(self, topology, cell_ids, *, include_cells=True):
        """Resolve one persisted instance by its unordered set and topology."""
        if topology not in TOPOLOGIES:
            raise ValueError("topology must be dyad/open_path/triangle")
        ids = list(cell_ids)
        if len(ids) != (2 if topology == "dyad" else 3) or len(set(ids)) != len(ids):
            raise ValueError("wrong number of distinct members")
        members = np.sort([self.reader.cell(cid)["cell_index"] for cid in ids])
        neighbors = [set(map(int, self.reader.indices[self.reader.indptr[i]:self.reader.indptr[i + 1]])) for i in members]
        degrees = [sum(j in neighbors[k] for j in members if j != i) for k, i in enumerate(members)]
        expected_degrees = {"dyad": [1, 1], "open_path": [1, 1, 2], "triangle": [2, 2, 2]}[topology]
        if sorted(degrees) != expected_degrees:
            raise KeyError("members do not form requested connected induced topology")
        center = int(members[degrees.index(2)]) if topology == "open_path" else int(members[0])
        shard = self._shard(center)
        wanted = np.r_[members, -1] if topology == "dyad" else members
        for name, kind, table in self.reader.iter_instance_parts(shard):
            if kind != topology:
                continue
            rows = np.column_stack([table[k].to_numpy() for k in ("a", "b", "c")])
            found = np.flatnonzero(np.all(rows == wanted, axis=1))
            if len(found) != 1:
                raise KeyError("instance absent/duplicate in authoritative persisted minimal records")
            ordinal = int(found[0])
            row = self.reader.reconstruct_instances(table.slice(ordinal, 1), topology, self.oracle)[0]
            return self._decorate(row, name, ordinal, include_cells)
        raise KeyError("instance topology shard absent")

    def instance_by_id(self, opportunity_id, *, topology=None, shard=None, include_cells=True):
        """Find a frozen hashed ID; optional topology/shard reduces read work.

        Hash IDs are not invertible. Without a location hint, this streams all
        existing minimal members, computing IDs only, and returns the exact hit.
        It does not generate a replacement catalogue or save a large hash index.
        """
        if not opportunity_id.startswith("opp_") or len(opportunity_id) != 68:
            raise ValueError("expected original opp_ SHA256 ID")
        if topology is not None and topology not in TOPOLOGIES:
            raise ValueError("invalid topology hint")
        for name, kind, table in self.reader.iter_instance_parts(shard):
            if topology is not None and topology != kind:
                continue
            arrays = [table[k].to_numpy() for k in ("a", "b", "c")]
            for ordinal, members in enumerate(zip(*arrays)):
                ids = [str(self.ids[int(i)]) for i in members if int(i) >= 0]
                digest = "opp_" + hashlib.sha256(canonical_json([self.provenance["graph_version"], kind, ids])).hexdigest()
                if digest == opportunity_id:
                    row = self.reader.reconstruct_instances(table.slice(ordinal, 1), kind, self.oracle)[0]
                    return self._decorate(row, name, ordinal, include_cells)
        raise KeyError(opportunity_id)

    def instances_for_cell(self, cell_id, *, topology=None, limit=None, include_cells=False):
        """Stream authoritative minimal rows incident to a qualified node."""
        if topology is not None and topology not in TOPOLOGIES:
            raise ValueError("invalid topology")
        if limit is not None and limit < 0:
            raise ValueError("nonnegative limit required")
        index = self.reader.cell(cell_id)["cell_index"]
        count = 0
        for name, kind, table in self.reader.iter_instance_parts():
            if topology is not None and topology != kind:
                continue
            members = np.column_stack([table[k].to_numpy() for k in ("a", "b", "c")])
            for ordinal in np.flatnonzero(np.any(members == index, axis=1)):
                if limit is not None and count >= limit:
                    return
                row = self.reader.reconstruct_instances(table.slice(int(ordinal), 1), kind, self.oracle)[0]
                yield self._decorate(row, name, ordinal, include_cells)
                count += 1


def run_request(ctx, request, emit):
    """Dispatch one explicit JSON request; emit individual NDJSON records."""
    query = Query(ctx)
    mode = request["mode"]
    details = bool(request.get("include_cells", True))
    if mode == "cell":
        emit({"record": "cell", "value": query.cell(request["cell_id"])})
    elif mode == "instance_members":
        emit({"record": "instance", "value": query.instance_by_members(request["topology"], request["cell_ids"], include_cells=details)})
    elif mode == "instance_id":
        emit({"record": "instance", "value": query.instance_by_id(request["opportunity_id"], topology=request.get("topology"),
                                                                   shard=request.get("shard"), include_cells=details)})
    elif mode == "cell_instances":
        limit = request.get("limit")
        count = 0
        for row in query.instances_for_cell(request["cell_id"], topology=request.get("topology"), limit=limit,
                                             include_cells=bool(request.get("include_cells", False))):
            emit({"record": "instance", "value": row})
            count += 1
        emit({"record": "query_receipt", "returned": count, "requested_limit": limit,
              "full_incident_query": limit is None, "provenance": query.provenance})
    else:
        raise ValueError("mode must be cell, instance_members, instance_id or cell_instances")
