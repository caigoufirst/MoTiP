"""Complete induced point motifs and exact, factored source-region support.

No SQLite database is opened here. O is read only through its committed
Parquet catalogue. Source support is provenance, never a cell carrier.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

NAMESPACE = "v16_3q_region_point_motif_v1"
GRAPH_CONTRACT = "radius_224um_point_proximity_v1"
REPRESENTATIVE_CONTRACT = "region_nearest_area_centroid_D_pixel_v1"
SCHEMA = "q_complete_induced_point_motifs_source_union_v1"
SUPPORT_ROLE = "source_region_union"


def json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def object_key(prefix, value):
    return prefix + hashlib.sha256(json_text(value).encode()).hexdigest()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def write_table(path, rows, schema=None):
    path = Path(path)
    pending = path.with_suffix(".pending.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), pending, compression="zstd")
    pending.replace(path)


def write_array(path, array):
    path = Path(path)
    pending = path.with_suffix(".pending.npy")
    with pending.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def shape_for_bits(bits, order):
    count = sum(bits)
    if order == 2:
        return "dyad" if count == 1 else "disconnected"
    return "triangle" if count == 3 else "open_path" if count == 2 else "disconnected"


def roles_for_bits(bits, order):
    degrees = [0] * order
    for (a, b), edge in zip(itertools.combinations(range(order), 2), bits):
        degrees[a] += int(edge)
        degrees[b] += int(edge)
    shape = shape_for_bits(bits, order)
    return (["dyad_endpoint"] * 2 if shape == "dyad" else
            ["triangle_vertex"] * 3 if shape == "triangle" else
            ["path_center" if degree == 2 else "path_endpoint" for degree in degrees])


@lru_cache(maxsize=32768)
def canonical_type(states, edge_bits, state_schema):
    """Canonicalize colors and all pair relations together; never rename S."""
    states, edge_bits = tuple(map(int, states)), tuple(map(int, edge_bits))
    order = len(states)
    if order not in (2, 3) or len(edge_bits) != order * (order - 1) // 2:
        raise ValueError("Only full two/three-node relation matrices are supported")
    if any(s < 0 or s >= 20 for s in states) or any(b not in (0, 1) for b in edge_bits):
        raise ValueError("Frozen G20 colors and binary point relations required")
    pairs = tuple(itertools.combinations(range(order), 2))
    maps = dict(zip(pairs, edge_bits))
    variants = []
    for permutation in itertools.permutations(range(order)):
        colors = tuple(states[i] for i in permutation)
        bits = tuple(maps[tuple(sorted((permutation[a], permutation[b])))] for a, b in pairs)
        variants.append((colors, bits))
    colors, bits = min(variants)
    shape = shape_for_bits(bits, order)
    if shape == "disconnected":
        raise ValueError("Disconnected node sets are not catalogue instances")
    payload = {"namespace": NAMESPACE, "graph_contract": GRAPH_CONTRACT,
               "representative_contract": REPRESENTATIVE_CONTRACT, "radius_um": 224,
               "state_schema": str(state_schema), "node_count": order, "shape": shape,
               "states": list(colors), "roles": roles_for_bits(bits, order),
               "pair_relations": [[a, b, "point_proximity" if edge else "none"]
                                  for (a, b), edge in zip(pairs, bits)]}
    return {"type_key": object_key("qtype_", payload), "node_count": order,
            "shape": shape, "canonical_json": json_text(payload)}


def iter_induced_tuples(node_ids, edge_pairs):
    """Each dyad once; open path by unique center; triangle by minimum ID."""
    ids = sorted(map(int, node_ids))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate node ID")
    adjacency = {node: set() for node in ids}
    pairs = set()
    for a, b in edge_pairs:
        a, b = sorted((int(a), int(b)))
        if a == b or a not in adjacency or b not in adjacency or (a, b) in pairs:
            raise ValueError("Graph is not a simple graph on all registered nodes")
        pairs.add((a, b))
        adjacency[a].add(b)
        adjacency[b].add(a)
    for pair in sorted(pairs):
        yield pair, "dyad"
    for center in ids:
        for a, b in itertools.combinations(sorted(adjacency[center]), 2):
            joined = b in adjacency[a]
            if not joined or center < a and center < b:
                yield tuple(sorted((a, center, b))), "triangle" if joined else "open_path"


INSTANCE_SCHEMA = pa.schema([
    ("instance_id", pa.int64()), ("instance_key", pa.string()), ("type_key", pa.string()),
    ("patient_id", pa.string()), ("wsi_id", pa.string()), ("shape", pa.string()), ("node_count", pa.int32()),
    ("parent_ids", pa.list_(pa.int64())), ("node_ids", pa.list_(pa.int64())), ("node_keys", pa.list_(pa.string())),
    ("states", pa.list_(pa.int32())), ("roles", pa.list_(pa.string())),
    ("representatives_px", pa.list_(pa.list_(pa.int64()))), ("representatives_um", pa.list_(pa.list_(pa.float64()))),
    ("edge_keys", pa.list_(pa.string())), ("pair_relations_json", pa.string()), ("edge_bits", pa.list_(pa.int8())),
    ("point_centroid_um", pa.list_(pa.float64())), ("point_bbox_um", pa.list_(pa.float64())),
    ("edge_distances_um", pa.list_(pa.float64())), ("pair_distances_um", pa.list_(pa.float64())),
    ("pair_distance_sq_px", pa.list_(pa.int64())), ("max_pair_distance_um", pa.float64()),
    ("angles_deg", pa.list_(pa.float64())), ("angle_status", pa.string()),
    ("source_area_px", pa.int64()), ("source_area_um2", pa.float64()),
    ("source_bbox_px", pa.list_(pa.int64())), ("source_atom_count", pa.int64()),
    ("support_role", pa.string()), ("cell_carrier_defined", pa.bool_()), ("unique_cell_host_status", pa.string()),
    ("o_typed_union_locus_ids", pa.list_(pa.int64())), ("o_typed_union_locus_keys", pa.list_(pa.string())),
    ("o_correspondence_status", pa.string())])
TYPE_SCHEMA = pa.schema([("type_numeric", pa.int64()), ("type_key", pa.string()),
    ("node_count", pa.int32()), ("shape", pa.string()), ("canonical_json", pa.string())])
DYAD_SCHEMA = pa.schema([("o_pair_key", pa.string()), ("a", pa.int64()), ("b", pa.int64()),
    ("old_C", pa.bool_()), ("old_P", pa.bool_()), ("q_edge", pa.bool_()), ("edge_key", pa.string()),
    ("distance_sq_px", pa.int64()), ("distance_um", pa.float64()),
    ("C_locus_ids", pa.list_(pa.int64())), ("P_locus_ids", pa.list_(pa.int64())),
    ("C_locus_keys", pa.list_(pa.string())), ("P_locus_keys", pa.list_(pa.string())),
    ("C_window_ordinals", pa.list_(pa.int32())), ("P_window_ordinals", pa.list_(pa.int32())),
    ("C_window_ids", pa.list_(pa.string())), ("P_window_ids", pa.list_(pa.string())),
    ("o_input_status", pa.string()), ("observation_meaning", pa.string())])
TRIAD_SCHEMA = pa.schema([("o_locus_id", pa.int64()), ("o_locus_key", pa.string()), ("o_type_key", pa.string()),
    ("parent_ids", pa.list_(pa.int64())), ("o_relation_map_json", pa.string()),
    ("o_window_ordinals", pa.list_(pa.int32())), ("o_window_ids", pa.list_(pa.string())),
    ("q_shape", pa.string()), ("q_edge_bits", pa.list_(pa.int8())), ("q_pair_relations_json", pa.string()),
    ("q_instance_key", pa.string()), ("q_type_key", pa.string()), ("o_input_status", pa.string())])


def _distance_sq(nodes, a, b):
    return ((int(nodes[a]["rep_x_px"]) - int(nodes[b]["rep_x_px"])) ** 2 +
            (int(nodes[a]["rep_y_px"]) - int(nodes[b]["rep_y_px"])) ** 2)


def _instance_key(task, graph_receipt, parents):
    return object_key("qinstance_", [NAMESPACE, graph_receipt["graph_asset_version"], str(task["wsi_id"]), list(parents)])


def _old_maps(reader, nodes, edges, task, graph_receipt, out):
    """Old window witnesses are annotations; they do not define new edges."""
    dyads = {}
    triads = defaultdict(list)
    triad_rows = []
    triad_transitions = Counter()
    for old in reader.iter_loci():
        parents = tuple(map(int, old["region_ids"]))
        if any(parent not in nodes for parent in parents):
            raise ValueError("O/Q parent identity mismatch")
        if len(parents) == 2 and old["view"] in ("contact_only", "proximity_only"):
            pair = tuple(sorted(parents))
            row = dyads.setdefault(pair, {"C": [], "P": []})
            row["C" if old["view"] == "contact_only" else "P"].append(old)
        elif len(parents) == 3 and old["view"] == "typed_union":
            triads[parents].append({"locus_id": int(old["locus_id"]), "locus_key": old["locus_key"]})
            bits = [int(pair in edges) for pair in itertools.combinations(parents, 2)]
            shape = shape_for_bits(bits, 3)
            qtype = None if shape == "disconnected" else canonical_type(
                tuple(int(nodes[p]["state"]) for p in parents), tuple(bits), task["state_schema"])["type_key"]
            old_shape = "triangle" if sum(relation != "none" for _, _, relation in old["relation_map"]) == 3 else "open_path"
            triad_transitions[(old_shape, shape)] += 1
            triad_rows.append({"o_locus_id": int(old["locus_id"]), "o_locus_key": old["locus_key"],
                "o_type_key": old["type_key"], "parent_ids": parents,
                "o_relation_map_json": json_text(old["relation_map"]),
                "o_window_ordinals": old["window_ordinals"],
                "o_window_ids": [reader.windows[int(i)]["window_id"] for i in old["window_ordinals"]],
                "q_shape": shape, "q_edge_bits": bits,
                "q_pair_relations_json": json_text([[a, b, "point_proximity" if bit else "none"]
                    for (a, b), bit in zip(itertools.combinations(parents, 2), bits)]),
                "q_instance_key": None if shape == "disconnected" else _instance_key(task, graph_receipt, parents),
                "q_type_key": qtype, "o_input_status": "complete"})
    pair_rows = []
    for pair, observed in sorted(dyads.items()):
        a, b = pair
        squared = _distance_sq(nodes, a, b)
        row = {"o_pair_key": object_key("opair_", [str(task["wsi_id"]), a, b]), "a": a, "b": b,
               "old_C": bool(observed["C"]), "old_P": bool(observed["P"]), "q_edge": pair in edges,
               "edge_key": edges[pair]["edge_key"] if pair in edges else None,
               "distance_sq_px": squared, "distance_um": math.sqrt(squared) / 2,
               "o_input_status": "complete", "observation_meaning": "observed_somewhere_in_O_windows_not_bridge_truth"}
        for relation in ("C", "P"):
            row[relation + "_locus_ids"] = sorted(int(r["locus_id"]) for r in observed[relation])
            row[relation + "_locus_keys"] = sorted(r["locus_key"] for r in observed[relation])
            ordinals = sorted({int(i) for r in observed[relation] for i in r["window_ordinals"]})
            row[relation + "_window_ordinals"] = ordinals
            row[relation + "_window_ids"] = [reader.windows[i]["window_id"] for i in ordinals]
        pair_rows.append(row)
    write_table(out / "o_dyad_pairs_to_q.parquet", pair_rows, DYAD_SCHEMA)
    lookup = {(r["a"], r["b"]): r for r in pair_rows}
    reverse_rows = []
    for (a, b), edge in sorted(edges.items()):
        row = lookup.get((a, b))
        reverse_rows.append(row if row else {"o_pair_key": object_key("opair_", [str(task["wsi_id"]), a, b]),
            "a": a, "b": b, "old_C": False, "old_P": False, "q_edge": True, "edge_key": edge["edge_key"],
            "distance_sq_px": int(edge["distance_sq_px"]), "distance_um": math.sqrt(int(edge["distance_sq_px"])) / 2,
            **{name: [] for name in ("C_locus_ids", "P_locus_ids", "C_locus_keys", "P_locus_keys",
                                     "C_window_ordinals", "P_window_ordinals", "C_window_ids", "P_window_ids")},
            "o_input_status": "complete", "observation_meaning": "not_observed_in_O_windows_not_proven_noncontact"})
    write_table(out / "edge_O_annotations.parquet", reverse_rows, DYAD_SCHEMA)
    write_table(out / "o_triad_loci_to_q.parquet", triad_rows, TRIAD_SCHEMA)
    summary = {"O_dyad_unique_parent_pairs": len(pair_rows), "O_C_pairs": sum(r["old_C"] for r in pair_rows),
        "O_P_pairs": sum(r["old_P"] for r in pair_rows), "O_C_and_P_pairs": sum(r["old_C"] and r["old_P"] for r in pair_rows),
        "O_C_pairs_retained_Q": sum(r["old_C"] and r["q_edge"] for r in pair_rows),
        "O_P_pairs_retained_Q": sum(r["old_P"] and r["q_edge"] for r in pair_rows),
        "Q_edges": len(edges), "Q_edges_no_O_C_P_witness": sum(not r["old_C"] and not r["old_P"] for r in reverse_rows),
        "O_typed_union_triad_loci": len(triad_rows), "O_typed_union_triad_parent_sets": len(triads),
        "triad_transition_locus_denominator": [{"O_shape": a, "Q_shape": b, "loci": count}
            for (a, b), count in sorted(triad_transitions.items())],
        "interpretation": "same_parent_same_S_representation_change_not_accuracy_or_stability"}
    return triads, summary


def _source_parents(nodes, atoms):
    mapping = defaultdict(list)
    lookup = {}
    for atom in atoms:
        aid, parent = int(atom["atom_id"]), int(atom["region_id"])
        if aid in lookup or parent not in nodes or not atom["input_complete"]:
            raise ValueError("Source atom identity or complete-input requirement failed")
        lookup[aid] = atom
        mapping[parent].append(aid)
    if set(mapping) != set(nodes):
        raise ValueError("Every parent must have positive exact D source atoms")
    for parent, ids in mapping.items():
        ids.sort()
        if sum(int(lookup[aid]["area_px"]) for aid in ids) != int(nodes[parent]["area_px"]):
            raise AssertionError("Parent/atom area conservation failed")
    return dict(mapping), lookup


def _instance_row(instance_id, parents, shape, nodes, edges, task, graph_receipt, parent_atoms, atoms, old_triads):
    pairs = tuple(itertools.combinations(parents, 2))
    bits = tuple(int(pair in edges) for pair in pairs)
    states = tuple(int(nodes[p]["state"]) for p in parents)
    type_record = canonical_type(states, bits, task["state_schema"])
    if type_record["shape"] != shape:
        raise AssertionError("Enumerator and full induced structure disagree")
    coords = [[int(nodes[p]["rep_x_px"]), int(nodes[p]["rep_y_px"])] for p in parents]
    physical = [[(x + .5) / 2, (y + .5) / 2] for x, y in coords]
    squared = [_distance_sq(nodes, a, b) for a, b in pairs]
    distances = [math.sqrt(value) / 2 for value in squared]
    angles = []
    angle_status = "not_applicable_dyad"
    if len(parents) == 3:
        cross = ((coords[1][0] - coords[0][0]) * (coords[2][1] - coords[0][1]) -
                 (coords[1][1] - coords[0][1]) * (coords[2][0] - coords[0][0]))
        angle_status = "collinear_degenerate" if cross == 0 else "nondegenerate"
        for i in range(3):
            others = [j for j in range(3) if i != j]
            u = [coords[others[0]][k] - coords[i][k] for k in (0, 1)]
            v = [coords[others[1]][k] - coords[i][k] for k in (0, 1)]
            dot = u[0] * v[0] + u[1] * v[1]
            norm = math.sqrt((u[0] ** 2 + u[1] ** 2) * (v[0] ** 2 + v[1] ** 2))
            if not norm:
                raise AssertionError("Distinct parent points must have distinct coordinates")
            angles.append(math.degrees(math.acos(max(-1., min(1., dot / norm)))))
    aids = [aid for parent in parents for aid in parent_atoms[parent]]
    boxes = [atoms[aid] for aid in aids]
    bbox = [min(int(a["x0_px"]) for a in boxes), min(int(a["y0_px"]) for a in boxes),
            max(int(a["x1_px"]) for a in boxes), max(int(a["y1_px"]) for a in boxes)]
    area = sum(int(nodes[p]["area_px"]) for p in parents)
    old = sorted(old_triads.get(parents, ()), key=lambda r: r["locus_id"]) if len(parents) == 3 else []
    row = {"instance_id": instance_id, "instance_key": _instance_key(task, graph_receipt, parents),
        "type_key": type_record["type_key"], "patient_id": str(task["patient_id"]), "wsi_id": str(task["wsi_id"]),
        "shape": shape, "node_count": len(parents), "parent_ids": list(parents), "node_ids": list(parents),
        "node_keys": [nodes[p]["node_key"] for p in parents], "states": states, "roles": roles_for_bits(bits, len(parents)),
        "representatives_px": coords, "representatives_um": physical,
        "edge_keys": [edges[pair]["edge_key"] for pair in pairs if pair in edges],
        "pair_relations_json": json_text([[a, b, "point_proximity" if bit else "none"] for (a, b), bit in zip(pairs, bits)]),
        "edge_bits": bits, "point_centroid_um": [sum(p[k] for p in physical) / len(parents) for k in (0, 1)],
        "point_bbox_um": [min(p[0] for p in physical), min(p[1] for p in physical),
                          max(p[0] for p in physical), max(p[1] for p in physical)],
        "edge_distances_um": [distance for distance, bit in zip(distances, bits) if bit],
        "pair_distances_um": distances, "pair_distance_sq_px": squared, "max_pair_distance_um": max(distances),
        "angles_deg": angles, "angle_status": angle_status, "source_area_px": area, "source_area_um2": area / 4,
        "source_bbox_px": bbox, "source_atom_count": len(aids), "support_role": SUPPORT_ROLE,
        "cell_carrier_defined": False, "unique_cell_host_status": "cell_carrier_not_defined",
        "o_typed_union_locus_ids": [r["locus_id"] for r in old], "o_typed_union_locus_keys": [r["locus_key"] for r in old],
        "o_correspondence_status": "not_applicable_dyad" if len(parents) == 2 else "observed_in_O" if old else "none_observed_in_complete_O"}
    return row, type_record


def _csr(out, prefix, ordered_keys, mapping, value_name):
    offsets = np.r_[0, np.cumsum([len(mapping.get(key, ())) for key in ordered_keys], dtype=np.int64)]
    values = np.fromiter((value for key in ordered_keys for value in mapping.get(key, ())), dtype=np.int64)
    write_array(out / (prefix + "_offsets.npy"), offsets)
    write_array(out / (value_name + ".npy"), values)


def _build_catalogue_records(task, node_rows, edge_rows, graph_receipt, atom_rows, old_reader, out,
                             binding, stop_after_shards=None, shard_rows=8192):
    """Shared persistence engine; record injection permits isolated recovery fixtures."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "complete.json"
    if complete.exists():
        result = json.loads(complete.read_text())
        if result["binding"] != binding:
            raise ValueError("Existing catalogue belongs to different graph/input/code")
        return result
    state = {"schema": SCHEMA, "binding": binding, "shard_rows": int(shard_rows),
             "task": dict(task), "graph_receipt": graph_receipt}
    state_path = out / "state.json"
    if state_path.exists() and json.loads(state_path.read_text()) != state:
        raise ValueError("Catalogue recovery configuration differs")
    write_json(state_path, state)
    nodes = {int(r["node_id"]): r for r in node_rows}
    if len(nodes) != len(node_rows):
        raise ValueError("Duplicate Q node")
    edges = {tuple(sorted((int(r["a"]), int(r["b"])))): r for r in edge_rows}
    if len(edges) != len(edge_rows):
        raise ValueError("Duplicate Q edge")
    if graph_receipt["status"] != "complete":
        raise ValueError("Complete persisted all-parent graph must precede motif enumeration")
    parent_atoms, atoms = _source_parents(nodes, atom_rows)
    old_triads, comparison = _old_maps(old_reader, nodes, edges, task, graph_receipt, out)
    (out / "instances").mkdir(exist_ok=True)
    started, records, observed_types, shape_counts, shards = time.monotonic(), [], {}, Counter(), []
    def commit(rows):
        serial = len(shards)
        destination = out / "instances" / f"i{serial:07d}.parquet"
        receipt_path = destination.with_suffix(".json")
        logical_hash = object_key("", rows)
        record = {"file": str(destination), "first_instance_id": rows[0]["instance_id"],
                  "stop_instance_id": rows[-1]["instance_id"] + 1, "rows": len(rows),
                  "logical_sha256": logical_hash, "binding": binding}
        if receipt_path.exists():
            saved = json.loads(receipt_path.read_text())
            if any(saved.get(k) != v for k, v in record.items()) or not destination.exists() or digest(destination) != saved["sha256"]:
                raise AssertionError("Committed instance shard differs from deterministic recovery")
            record = saved
        else:
            write_table(destination, rows, INSTANCE_SCHEMA)
            record["sha256"] = digest(destination)
            write_json(receipt_path, record)
        shards.append(record)
        write_json(out / "progress.json", {"stage": "complete_induced_instances", "committed_instances": record["stop_instance_id"], "shards": len(shards)})
    count = 0
    for instance_id, (parents, shape) in enumerate(iter_induced_tuples(nodes, edges)):
        row, typ = _instance_row(instance_id, parents, shape, nodes, edges, task, graph_receipt, parent_atoms, atoms, old_triads)
        records.append(row)
        observed_types[typ["type_key"]] = typ
        shape_counts[shape] += 1
        count += 1
        if len(records) >= shard_rows:
            commit(records)
            records = []
            if stop_after_shards is not None and len(shards) >= stop_after_shards:
                return {"status": "fixture_interrupted", "committed_shards": len(shards)}
    if records:
        commit(records)
        if stop_after_shards is not None and len(shards) >= stop_after_shards:
            return {"status": "fixture_interrupted", "committed_shards": len(shards)}
    # All secondary indices are deterministically rebuilt from committed shards.
    types = [dict(type_numeric=i, **observed_types[key]) for i, key in enumerate(sorted(observed_types))]
    write_table(out / "types.parquet", types, TYPE_SCHEMA)
    type_numeric = {r["type_key"]: r["type_numeric"] for r in types}
    parents = sorted(nodes)
    parent_instances, parent_types, type_parents, type_counts = defaultdict(list), defaultdict(set), defaultdict(set), Counter()
    instance_parents, instance_types, instance_keys = {}, [], []
    reverse_triads = []
    for shard in shards:
        for batch in pq.ParquetFile(shard["file"]).iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                iid, numeric = int(row["instance_id"]), type_numeric[row["type_key"]]
                if iid != len(instance_types):
                    raise AssertionError("Instance IDs must be dense and ordered")
                instance_parents[iid] = row["parent_ids"]
                instance_types.append(numeric)
                instance_keys.append(row["instance_key"])
                type_counts[numeric] += 1
                for parent in row["parent_ids"]:
                    parent_instances[parent].append(iid)
                    parent_types[parent].add(numeric)
                    type_parents[numeric].add(parent)
                if row["node_count"] == 3:
                    reverse_triads.append({"instance_id": iid, "instance_key": row["instance_key"], "type_key": row["type_key"],
                        "parent_ids": row["parent_ids"], "shape": row["shape"],
                        "o_locus_ids": row["o_typed_union_locus_ids"], "o_locus_keys": row["o_typed_union_locus_keys"],
                        "o_correspondence_status": row["o_correspondence_status"]})
    write_array(out / "parent_ids.npy", np.asarray(parents, np.int64))
    write_array(out / "atom_ids.npy", np.asarray(sorted(atoms), np.int64))
    write_array(out / "atom_parent_ids.npy", np.asarray([int(atoms[a]["region_id"]) for a in sorted(atoms)], np.int64))
    write_array(out / "instance_types.npy", np.asarray(instance_types, np.int64))
    write_array(out / "instance_keys.npy", np.asarray(instance_keys, dtype="<U74"))
    _csr(out, "instance_parent", range(count), instance_parents, "instance_parents")
    _csr(out, "parent_instance", parents, parent_instances, "parent_instances")
    _csr(out, "parent_atom", parents, parent_atoms, "parent_atoms")
    _csr(out, "parent_type", parents, {p: sorted(v) for p, v in parent_types.items()}, "parent_types")
    _csr(out, "type_parent", range(len(types)), {t: sorted(v) for t, v in type_parents.items()}, "type_parents")
    support_rows = []
    for typ in types:
        numeric = typ["type_numeric"]
        regions = sorted(type_parents[numeric])
        aids = sorted(aid for parent in regions for aid in parent_atoms[parent])
        area = sum(int(nodes[parent]["area_px"]) for parent in regions)
        if area != sum(int(atoms[aid]["area_px"]) for aid in aids) or area > sum(int(r["area_px"]) for r in nodes.values()):
            raise AssertionError("Type source union area conservation failed")
        support_rows.append({"type_numeric": numeric, "type_key": typ["type_key"], "shape": typ["shape"],
            "patient_id": str(task["patient_id"]), "wsi_id": str(task["wsi_id"]), "input_status": "complete",
            "presence": True, "instance_count": type_counts[numeric], "participating_region_count": len(regions),
            "parent_ids": regions, "atom_ids": aids, "source_area_px": area, "source_area_um2": area / 4,
            "support_role": SUPPORT_ROLE, "cell_carrier_defined": False, "unique_cell_host_status": "cell_carrier_not_defined"})
    support_schema = pa.schema([("type_numeric", pa.int64()), ("type_key", pa.string()), ("shape", pa.string()),
        ("patient_id", pa.string()), ("wsi_id", pa.string()), ("input_status", pa.string()), ("presence", pa.bool_()),
        ("instance_count", pa.int64()), ("participating_region_count", pa.int64()), ("parent_ids", pa.list_(pa.int64())),
        ("atom_ids", pa.list_(pa.int64())), ("source_area_px", pa.int64()), ("source_area_um2", pa.float64()),
        ("support_role", pa.string()), ("cell_carrier_defined", pa.bool_()), ("unique_cell_host_status", pa.string())])
    write_table(out / "type_source_support.parquet", support_rows, support_schema)
    reverse_schema = pa.schema([("instance_id", pa.int64()), ("instance_key", pa.string()), ("type_key", pa.string()),
        ("parent_ids", pa.list_(pa.int64())), ("shape", pa.string()), ("o_locus_ids", pa.list_(pa.int64())),
        ("o_locus_keys", pa.list_(pa.string())), ("o_correspondence_status", pa.string())])
    write_table(out / "q_triad_instances_to_o.parquet", reverse_triads, reverse_schema)
    comparison["Q_triad_instances"] = len(reverse_triads)
    comparison["Q_triad_instances_no_O_correspondence"] = sum(not r["o_locus_ids"] for r in reverse_triads)
    write_json(out / "representation_change_summary.json", comparison)
    adjacency_degree = Counter(p for pair in edges for p in pair)
    wedges = sum(degree * (degree - 1) // 2 for degree in adjacency_degree.values())
    if shape_counts["dyad"] != len(edges) or wedges != shape_counts["open_path"] + 3 * shape_counts["triangle"]:
        raise AssertionError("Dyad/wedge induced enumeration identities failed")
    result = {"status": "complete", "schema": SCHEMA, "namespace": NAMESPACE, "binding": binding,
        "wsi_id": str(task["wsi_id"]), "patient_id": str(task["patient_id"]), "nodes": len(nodes), "edges": len(edges),
        "instances": count, "types": len(types), "shape_counts": dict(shape_counts), "center_neighbor_pairs": wedges,
        "source_atoms": len(atoms), "source_area_px": sum(int(a["area_px"]) for a in atoms.values()),
        "instance_parent_references": sum(map(len, instance_parents.values())), "instance_shards": shards,
        "source_support_factorization": "instance -> participating parents -> all O atoms; reverse atom -> parent -> instances",
        "support_role": SUPPORT_ROLE, "cell_carrier_defined": False, "unique_cell_host_status": "cell_carrier_not_defined",
        "Q": None, "O": None, "F": None, "real_cell_measurement_status": "outside_this_authorized_task",
        "representation_change": comparison, "seconds": time.monotonic() - started}
    write_json(complete, result)
    return result


def build_catalogue(task, graph_dir, out_dir=None, *, stop_after_shards=None, shard_rows=8192):
    """Require a complete persisted Q graph; never reads old SQLite or WSI."""
    from ..v16_3o.compact import CompactReader
    graph_dir = Path(graph_dir)
    out = Path(out_dir) if out_dir is not None else graph_dir / "catalogue"
    graph_path = graph_dir / "graph_complete.json"
    graph_receipt = json.loads(graph_path.read_text())
    if graph_receipt.get("status") != "complete":
        raise ValueError("Q graph not complete")
    task = dict(task)
    task.setdefault("state_schema", str(task["dictionary_id"]) + "|" + str(task["state_assignment_id"]))
    o_directory = Path(task["o_output_dir"])
    if not (o_directory / "support/complete.json").is_file():
        raise ValueError("O source support is incomplete")
    paths = {"graph_receipt": graph_path, "nodes": graph_dir / "nodes.parquet", "edges": graph_dir / "edges.parquet",
             "source_atoms": o_directory / "support/atoms.parquet", "O_complete": o_directory / "compact/complete.json",
             "catalogue_code": Path(__file__)}
    binding = {"sha256": {name: digest(path) for name, path in paths.items()},
               "config_hash": graph_receipt["config_hash"], "input_hash": graph_receipt["input_hash"],
               "state_schema": task["state_schema"], "graph_asset_version": graph_receipt["graph_asset_version"]}
    return _build_catalogue_records(task, pq.read_table(paths["nodes"]).to_pylist(), pq.read_table(paths["edges"]).to_pylist(),
        graph_receipt, pq.read_table(paths["source_atoms"]).to_pylist(), CompactReader(o_directory / "compact"), out,
        binding, stop_after_shards=stop_after_shards, shard_rows=shard_rows)


def aggregate_catalogues(tasks, result_root):
    """All observed types x exactly the three fixed complete sources, including zeros."""
    tasks = [dict(task) for task in tasks]
    if len(tasks) != 3 or len({str(t["wsi_id"]) for t in tasks}) != 3 or len({str(t["patient_id"]) for t in tasks}) != 3:
        raise ValueError("Aggregation requires the fixed three independent baseline sources")
    result_root = Path(result_root)
    out = result_root / "catalogue"
    out.mkdir(parents=True, exist_ok=True)
    type_records, measured, summaries = {}, {}, []
    for task in tasks:
        folder = result_root / "slides" / str(task["wsi_id"]) / "catalogue"
        receipt = json.loads((folder / "complete.json").read_text())
        if receipt["status"] != "complete":
            raise ValueError("Incomplete source cannot be treated as an absence")
        summaries.append(receipt)
        for row in pq.read_table(folder / "types.parquet").to_pylist():
            key = row["type_key"]
            record = {k: v for k, v in row.items() if k != "type_numeric"}
            if key in type_records and type_records[key] != record:
                raise AssertionError("Cross-source type identity conflict")
            type_records[key] = record
        measured[str(task["wsi_id"])] = {r["type_key"]: r for r in pq.read_table(folder / "type_source_support.parquet").to_pylist()}
    rows, type_rows = [], []
    for numeric, key in enumerate(sorted(type_records)):
        typ = type_records[key]
        counts = []
        for task in tasks:
            row = measured[str(task["wsi_id"])].get(key)
            count = 0 if row is None else int(row["instance_count"])
            counts.append(count)
            rows.append({"type_key": key, "type_numeric": numeric, "shape": typ["shape"], "node_count": typ["node_count"],
                "patient_id": str(task["patient_id"]), "wsi_id": str(task["wsi_id"]), "source_status": "complete",
                "presence": bool(count), "instance_count": count,
                "participating_region_count": 0 if row is None else int(row["participating_region_count"]),
                "source_area_px": 0 if row is None else int(row["source_area_px"]),
                "source_area_um2": 0. if row is None else float(row["source_area_um2"]),
                "observed_source_denominator": 3, "development_source_denominator": 356,
                "support_role": SUPPORT_ROLE, "cell_carrier_defined": False,
                "Q": None, "O": None, "F": None})
        type_rows.append(dict(type_numeric=numeric, **typ, presence_sources=sum(c > 0 for c in counts),
                              observed_source_denominator=3, instance_count=sum(counts)))
    aggregate_type_schema = pa.schema(list(TYPE_SCHEMA) + [("presence_sources", pa.int64()),
        ("observed_source_denominator", pa.int64()), ("instance_count", pa.int64())])
    source_schema = pa.schema([("type_key", pa.string()), ("type_numeric", pa.int64()), ("shape", pa.string()),
        ("node_count", pa.int32()), ("patient_id", pa.string()), ("wsi_id", pa.string()), ("source_status", pa.string()),
        ("presence", pa.bool_()), ("instance_count", pa.int64()), ("participating_region_count", pa.int64()),
        ("source_area_px", pa.int64()), ("source_area_um2", pa.float64()), ("observed_source_denominator", pa.int64()),
        ("development_source_denominator", pa.int64()), ("support_role", pa.string()), ("cell_carrier_defined", pa.bool_()),
        ("Q", pa.float64()), ("O", pa.float64()), ("F", pa.float64())])
    write_table(out / "types.parquet", type_rows, aggregate_type_schema)
    write_table(out / "type_sources_fixed_3.parquet", rows, source_schema)
    summary = {"status": "complete", "sources_complete": 3, "other_development_sources_not_processed": 353,
        "types": len(type_rows), "type_source_rows": len(rows), "instances": sum(s["instances"] for s in summaries),
        "shape_counts": dict(sum((Counter(s["shape_counts"]) for s in summaries), Counter())),
        "type_presence_sources": dict(Counter(r["presence_sources"] for r in type_rows)),
        "support_role": SUPPORT_ROLE, "cell_carrier_defined": False, "unique_cell_host_status": "cell_carrier_not_defined",
        "source_support_area_is_Q": False, "formal_adoption": False, "selected_G": None, "slides": summaries}
    write_json(out / "complete.json", summary)
    return summary
