"""Independent review of early strict-Delaunay failures, never admission itself.

Exact witnesses use a permutation expansion of the original 4x4 lifted-point
determinant, independent of the diagnostic's translated incircle formula.
"""
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import ast
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from .budget import now
from .verification import independent_token_digest

SCHEMA = "v16_3t_early_delaunay_failure_diagnostic.1"


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def determinant(matrix):
    """Small exact determinant by all permutations, with no numeric filter."""
    size = len(matrix)
    total = Fraction(0)
    for perm in permutations(range(size)):
        inversions = sum(perm[i] > perm[j] for i in range(size) for j in range(i + 1, size))
        term = Fraction(-1 if inversions % 2 else 1)
        for i, column in enumerate(perm):
            term *= matrix[i][column]
        total += term
    return total


def exact_lifted_sign(points):
    if np.asarray(points).shape != (4, 2):
        raise ValueError("four two-dimensional coordinates required")
    rows = [[Fraction(float(v)) for v in p] for p in points]
    lifted = [[x, y, x * x + y * y, Fraction(1)] for x, y in rows]
    orient = determinant([[*rows[i], Fraction(1)] for i in (0, 1, 2)])
    other = determinant([[*rows[i], Fraction(1)] for i in (0, 1, 3)])
    det = determinant(lifted)
    signed = det * orient
    return {"lifted_4x4_determinant": str(det), "orientation_3x3": str(orient),
            "opposing_orientation_3x3": str(other), "signed_exact": str(signed),
            "strict_positive": signed > 0, "opposite_sides": orient * other < 0}


def review_witness(points, ids, triangles, neighbors, witness):
    vertices = list(map(int, witness["vertices"]))
    a, b, c, d = vertices
    if len(set(vertices)) != 4 or not all(0 <= i < len(points) for i in vertices):
        raise ValueError("invalid witness node indices")
    first, second = map(int, witness["simplex_rows"])
    if first == second or not 0 <= min(first, second) <= max(first, second) < len(triangles):
        raise ValueError("invalid witness simplex rows")
    if set(map(int, triangles[first])) != {a, b, c} or set(map(int, triangles[second])) != {a, b, d}:
        raise ValueError("witness does not bind two stored neighboring triangles")
    slot1 = int(np.flatnonzero(triangles[first] == c)[0])
    slot2 = int(np.flatnonzero(triangles[second] == d)[0])
    if neighbors[first, slot1] != second or neighbors[second, slot2] != first:
        raise ValueError("witness neighbor incidence mismatch")
    if witness["cell_ids"] != np.asarray(ids)[vertices].tolist():
        raise ValueError("witness raw/node IDs changed")
    if not np.array_equal(np.asarray(witness["points_um"], np.float64), points[vertices]):
        raise ValueError("witness binary64 coordinates changed")
    exact = exact_lifted_sign(points[vertices])
    if not exact["strict_positive"] or not exact["opposite_sides"]:
        raise ValueError("independent exact determinant does not prove strict failure")
    return {"vertices": vertices, "simplex_rows": [first, second], "cell_ids": witness["cell_ids"],
            "exact_independent": exact, "passed": True}


def checked_file(path, expected, allowed_root=None):
    path = Path(path)
    if allowed_root is not None and not path.resolve().is_relative_to(Path(allowed_root).resolve()):
        raise ValueError("review evidence outside allowed root")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("review evidence contains symlink alias")
    if sha(path) != expected:
        raise ValueError("review evidence SHA mismatch: " + str(path))
    return path


def review_early(ctx, diagnosis_path, diagnosis_sha256):
    diagnosis_path = checked_file(diagnosis_path, diagnosis_sha256, ctx.provenance_dir)
    report = json.loads(diagnosis_path.read_text())
    if (report.get("schema") != SCHEMA or report.get("stage") != "early_triangulation_before_edge_filter"
            or report.get("wsi_id") != ctx.wsi_id or report.get("passed_for_diagnosis") is not True
            or report.get("triangulation_passed") is not False or report.get("formal_Q", "missing") is not None
            or report.get("production_graph_changed") is not False or report.get("WSI_acceptance_changed") is not False):
        raise ValueError("not an explicit early, unchanged, failed/null diagnosis")
    out = ctx.result_dir / "compact"
    for relative in ("complete.json", "verification/wsi_complete.json", "compact/metadata.json", "compact/graph/complete.json",
                     "compact/graph/edges.npy", "compact/graph/csr_indptr.npy", "compact/graph/csr_indices.npy",
                     "compact/graph/strict_triangulation_verified.json", "compact/graph/edge_shards",
                     "compact/instances", "compact/Q"):
        if (ctx.result_dir / relative).exists():
            raise ValueError("downstream result already exists: " + relative)
    bindings = report["stored_triangulation_binding_sha256"]
    required = [out / "graph/triangulation_complete.json", out / "graph/triangulation_simplices.npy",
                out / "graph/triangulation_neighbors.npy", out / "raw/tile_index.parquet",
                out / "dedup/node_raw_index.npy", out / "dedup/complete.json"]
    if not all(str(path) in bindings for path in required):
        raise ValueError("incomplete early triangulation bindings")
    for name, expected in bindings.items():
        from .storage_context import evidence_root
        checked_file(name, expected, evidence_root(ctx, name))
    for name, expected in report["source_binding_sha256"].items():
        checked_file(name, expected)
    gate = report["gate_failure"]
    gate_path = checked_file(gate["path"], gate["sha256"], evidence_root(ctx, gate["path"]))
    if gate_path.parent != out / "graph/strict_gate_failures":
        raise ValueError("early gate failure path is not this WSI")
    gate_record = json.loads(gate_path.read_text())
    if (gate_record.get("schema") != "v16_3t_strict_triangulation_gate_failure.1"
            or gate_record.get("wsi_id") != ctx.wsi_id or gate_record.get("passed") is not False
            or gate_record.get("status") != "failed" or gate_record.get("exception_type") != "AssertionError"
            or gate_record.get("formal_Q", "missing") is not None):
        raise ValueError("not an original early strict-verifier assertion")
    call = ast.parse(gate_record["error"], mode="eval").body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "AssertionError" or len(call.args) != 1:
        raise ValueError("invalid strict assertion representation")
    assertion = ast.literal_eval(call.args[0])
    if not (assertion == "strict local empty-circle violation" or
            isinstance(assertion, tuple) and assertion[0] == "exact local empty-circle violation"):
        raise ValueError("non-circle engineering failure")
    tri_receipt = json.loads((out / "graph/triangulation_complete.json").read_text())
    if tri_receipt["binding"]["qhull_options"] != "Qbb Qc Qz Q12":
        raise ValueError("wrong frozen Qhull configuration")
    for name, expected in tri_receipt["files"].items():
        checked_file(out / "graph" / name, expected, ctx.result_dir)
    gb = gate_record["binding"]
    if (gb["qhull_binding"] != tri_receipt["binding"] or
            gb["simplices_sha256"] != sha(out / "graph/triangulation_simplices.npy") or
            gb["neighbors_sha256"] != sha(out / "graph/triangulation_neighbors.npy")):
        raise ValueError("early gate and persisted triangulation differ")
    candidate_path = checked_file(tri_receipt["candidate_path"], tri_receipt["candidate_sha256"], ctx.scratch_dir)
    if candidate_path.resolve() != (ctx.scratch_dir / "graph/delaunay_candidates.npy").resolve():
        raise ValueError("unexpected candidate cache path")
    cfg_path = ctx.manifest_dir / "inference_config.json"
    cfg = json.loads(cfg_path.read_text())
    if sha(cfg_path) != report["config_sha256"]:
        raise ValueError("diagnosis config SHA differs")
    tiles = pd.read_parquet(ctx.manifest_dir / "tiles.parquet")
    if cfg["wsi_id"] != ctx.wsi_id or sha(ctx.manifest_dir / "tiles.parquet") != cfg["tiles_sha256"]:
        raise ValueError("frozen task/tile identity mismatch")
    index = pd.read_parquet(out / "raw/tile_index.parquet")
    if index.tile_id.tolist() != tiles.tile_id.tolist() or len(index) != cfg["tile_count"]:
        raise ValueError("incomplete canonical raw tile index")
    raw_refs = {row["tile_id"]: row for row in report["raw_tile_bindings"]}
    if len(raw_refs) != len(index) or set(raw_refs) != set(index.tile_id):
        raise ValueError("incomplete diagnostic raw bindings")
    ids, point_parts, rows_seen = [], [], 0
    for tile in index.itertuples(index=False):
        refs = raw_refs[tile.tile_id]
        table_path = out / "raw" / (tile.tile_id + ".parquet")
        receipt_path = out / "raw" / (tile.tile_id + ".complete.json")
        for key, path in (("raw_table", table_path), ("raw_receipt", receipt_path)):
            if Path(refs[key]["path"]) != path:
                raise ValueError("raw evidence path mismatch")
            checked_file(path, refs[key]["sha256"], ctx.result_dir)
        receipt = json.loads(receipt_path.read_text())
        if receipt["status"] != "complete" or receipt["binding"]["config_sha256"] != sha(cfg_path):
            raise ValueError("uncommitted or incompatible raw tile")
        frame = pd.read_parquet(table_path, columns=["raw_id", "raw_index", "x_um", "y_um"])
        if not np.array_equal(frame.raw_index, np.arange(len(frame))) or len(frame) != tile.raw_rows:
            raise ValueError("raw local index binding mismatch")
        if tile.raw_start != rows_seen or tile.raw_stop != rows_seen + len(frame):
            raise ValueError("raw global offset mismatch")
        rows_seen += len(frame)
        ids.extend(frame.raw_id.tolist())
        point_parts.append(frame[["x_um", "y_um"]].to_numpy(np.float64))
    if ids != sorted(set(ids)):
        raise ValueError("raw IDs are not unique canonical order")
    node_raw = np.load(out / "dedup/node_raw_index.npy", allow_pickle=False)
    if node_raw.dtype.kind not in "iu" or np.any(node_raw < 0) or np.any(node_raw >= rows_seen) or np.any(np.diff(node_raw) <= 0):
        raise ValueError("invalid node/raw index")
    points = np.concatenate(point_parts)[node_raw]
    node_ids = np.asarray(ids, str)[node_raw]
    point_sha = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    if point_sha != report["points_sha256"] or point_sha != tri_receipt["binding"]["points_sha256"] or point_sha != gb["points_sha256"]:
        raise ValueError("raw-derived node coordinate SHA mismatch")
    if stable(node_ids.tolist()) != report["node_ids_sha256"]:
        raise ValueError("raw-derived node ID SHA mismatch")
    triangles = np.load(out / "graph/triangulation_simplices.npy", allow_pickle=False)
    neighbors = np.load(out / "graph/triangulation_neighbors.npy", allow_pickle=False)
    if triangles.shape != neighbors.shape or triangles.shape[1] != 3:
        raise ValueError("invalid stored triangle shape")
    if not np.array_equal(np.unique(triangles), np.arange(len(points))):
        raise ValueError("stored triangulation omits raw-derived nodes")
    candidate = np.load(candidate_path, allow_pickle=False)
    derived = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [0, 2]], triangles[:, [1, 2]]]), axis=1), axis=0)
    if not np.array_equal(derived, candidate) or len(candidate) != tri_receipt["candidate_count"]:
        raise ValueError("stored candidates differ from complete simplex edge union")
    witnesses = report["scan"]["violations"]
    if not witnesses or len(witnesses) != report["scan"]["strict_positive_count"]:
        raise ValueError("strict positive witness count mismatch")
    checks = [review_witness(points, node_ids, triangles, neighbors, w) for w in witnesses]
    first_path = ctx.result_dir / "first_tile_replay.json"
    first = json.loads(first_path.read_text())
    if sha(first_path) != report["first_tile_replay_sha256"]:
        raise ValueError("diagnosis first tile replay SHA differs")
    first_id = tiles.iloc[0].tile_id
    first_receipt_path = out / "raw" / (first_id + ".complete.json")
    first_receipt = json.loads(first_receipt_path.read_text())
    if (first.get("passed") is not True or first["tile_id"] != first_id
            or first["tile_receipt_sha256"] != sha(first_receipt_path)
            or first["binding"] != first_receipt["binding"] or first["binding"]["config_sha256"] != sha(cfg_path)
            or any(first[k].get("equal") is not True or first[k].get("mismatching_bytes") != 0
                   for k in (["RGB", "tokens"] + (["token_map"] if first_receipt["raw_rows"] == 0 else [])))):
        raise ValueError("first-tile replay evidence does not bind committed raw data")
    token = first_receipt["scratch_tokens"]
    token_path = checked_file(token["path"], token["file_sha256"], ctx.scratch_dir)
    frame = pd.read_parquet(out / "raw" / (first_id + ".parquet"))
    tokens = np.load(token_path, allow_pickle=False)
    if independent_token_digest(frame, tokens) != first_receipt["raw_token_digest"]["sha256"]:
        raise ValueError("first-tile original token numerical digest mismatch")
    if sha(diagnosis_path) != diagnosis_sha256:
        raise ValueError("diagnosis changed during review")
    return {"schema": "v16_3t_early_delaunay_failure_independent_review.1", "UTC": now(), "passed": True,
            "wsi_id": ctx.wsi_id, "diagnosis": {"path": str(diagnosis_path), "sha256": diagnosis_sha256},
            "strict_failure_independently_confirmed": True, "stage": report["stage"],
            "continue_other_frozen_WSIs_per_work_order": True,
            "positive_witnesses_independently_checked": checks, "raw_rows_bound": rows_seen,
            "node_count": len(points), "points_sha256": point_sha, "all_stored_candidates_rederived": True,
            "first_tile_original_tokens_verified": True, "first_tile_replay_sha256": sha(first_path),
            "first_tile_replay_scope": "existing production forward evidence; no review model forward",
            "global_raw_dedup_independent_verification": "not_run", "all_incircle_signs_rescanned_by_review": False,
            "production_graph_changed": False, "WSI_acceptance_changed": False, "formal_Q": None,
            "new_Delaunay_calls": 0, "new_model_forward_calls": 0, "failure_isolation_written": False,
            "implementation_sha256": sha(Path(__file__))}


def save_review(ctx, path, expected):
    result = review_early(ctx, path, expected)
    destination = ctx.provenance_dir / "engineering/continuation_20260917" / ("early_delaunay_review_" + str(time.time_ns())) / "review.json"
    data = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
    with ctx.budget.artifact(destination, len(data) + 4096) as stream:
        stream.write(data)
    return {"passed": True, "path": str(destination), "sha256": sha(destination)}
