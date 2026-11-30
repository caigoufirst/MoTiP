"""Read-only early strict-circle diagnosis; no legacy graph or acceptance writes.

The entry requires an actual bound early-gate AssertionError. Metadata, filtered
edges, instances and Q must not exist. No Qhull call or topology repair occurs.
"""
from pathlib import Path
import ast
import hashlib
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .budget import NS, now
from .context import digest
from .budget_inventory import require_no_symlink
from .storage_context import evidence_root
from .setup import json_artifact
from .verification import IndependentPatchD, independent_token_digest, stable
from .delaunay_diagnostic import scan_shared_edges

SCHEMA = "v16_3t_early_delaunay_failure_diagnostic.1"
STAGE = "early_triangulation_before_edge_filter"


def require_early_absence(ctx):
    relative = ("complete.json", "verification/wsi_complete.json", "compact/metadata.json",
                "compact/graph/complete.json", "compact/graph/edges.npy", "compact/graph/csr_indptr.npy",
                "compact/graph/csr_indices.npy", "compact/graph/strict_triangulation_verified.json",
                "compact/graph/edge_shards", "compact/instances", "compact/Q")
    for name in relative:
        if (ctx.result_dir / name).exists() or (ctx.result_dir / name).is_symlink():
            raise ValueError("early diagnosis cannot consume downstream graph/instance/Q output: " + name)
    return list(relative)


def validate_gate_failure(gate, wsi_id):
    if (gate.get("schema") != "v16_3t_strict_triangulation_gate_failure.1"
            or gate.get("wsi_id") != wsi_id or gate.get("status") != "failed"
            or gate.get("passed") is not False or gate.get("exception_type") != "AssertionError"
            or gate.get("formal_Q", "missing") is not None
            or gate.get("automatic_WSI_skip_authorized") is not False
            or gate.get("production_topology_changed") is not False or gate.get("new_Delaunay_calls") != 0):
        raise ValueError("not a recorded unchanged early strict-verifier failure")
    try:
        call = ast.parse(gate["error"], mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "AssertionError" or len(call.args) != 1 or call.keywords:
            raise ValueError("unexpected exception representation")
        arg = ast.literal_eval(call.args[0])
    except (SyntaxError, TypeError, KeyError, ValueError) as error:
        raise ValueError("gate did not record an original strict empty-circle assertion") from error
    valid = arg == "strict local empty-circle violation" or (
        isinstance(arg, tuple) and len(arg) == 3 and arg[0] == "exact local empty-circle violation")
    trace = gate.get("traceback", "")
    if not valid or "independent_local_delaunay" not in trace or "strict" not in trace:
        raise ValueError("non-circle gate failure is an engineering error")
    return gate["binding"]


def require_input_sha(path, expected=None):
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError("early diagnostic input SHA changed: " + str(path))
    return actual


def diagnose_early(ctx, gate_failure_path):
    started = time.monotonic()
    absent = require_early_absence(ctx)
    graph_dir = ctx.result_dir / "compact/graph"
    gate_path = require_no_symlink(gate_failure_path, evidence_root(ctx, gate_failure_path))
    if gate_path.parent != graph_dir / "strict_gate_failures":
        raise ValueError("gate evidence must be the actual WSI early-gate failure")
    stored, sources = {}, {}
    def bind(path, expected=None, target=stored):
        path = require_no_symlink(path, evidence_root(ctx, path))
        actual = require_input_sha(path, expected)
        target[str(path)] = actual
        return {"path": str(path), "sha256": actual}
    def read(path, expected=None):
        bind(path, expected)
        return json.loads(Path(path).read_text())
    gate = read(gate_path)
    gb = validate_gate_failure(gate, ctx.wsi_id)
    tri_path = graph_dir / "triangulation_complete.json"
    tri_receipt = read(tri_path)
    if (tri_receipt.get("status") != "complete" or tri_receipt.get("construction") != "single_whole_WSI_Delaunay"
            or tri_receipt.get("global_delaunay_calls") != 1
            or tri_receipt["binding"].get("qhull_options") != "Qbb Qc Qz Q12"
            or gb.get("qhull_binding") != tri_receipt["binding"]):
        raise ValueError("early triangulation does not bind frozen one-call Qhull")
    required_arrays = {"triangulation_" + key + ".npy" for key in ("simplices", "neighbors", "coplanar", "omitted")}
    if not required_arrays <= set(tri_receipt["files"]):
        raise ValueError("triangulation evidence incomplete")
    for name, expected in tri_receipt["files"].items():
        bind(graph_dir / name, expected)
    for key in ("simplices", "neighbors"):
        if gb.get(key + "_sha256") != stored[str(graph_dir / ("triangulation_" + key + ".npy"))]:
            raise ValueError("gate/triangulation array mismatch")
    verifier = Path(gb["original_verifier_path"])
    expected_verifier = ctx.source_root / "src/contextmotifsurv_v16/v16_3p/verification.py"
    if verifier != expected_verifier or digest(verifier) != gb["original_verifier_sha256"]:
        raise ValueError("original strict verifier identity changed")
    gate_source = ctx.source_root / "src/contextmotifsurv_v16/v16_3t/triangulation_gate.py"
    if digest(gate_source) != gb["T_gate_sha256"]:
        raise ValueError("early gate implementation changed")
    cfg_path = ctx.manifest_dir / "inference_config.json"
    cfg = read(cfg_path)
    if cfg.get("wsi_id") != ctx.wsi_id or cfg.get("patient_id") != ctx.patient_id:
        raise ValueError("per-WSI inference config identity differs")
    manifests = ctx.data_root / "manifests" / NS
    registration = read(manifests / "registration.json")
    frozen_path = manifests / "frozen_inputs.json"
    frozen = read(frozen_path, cfg["frozen_inputs_sha256"])
    if stored[str(frozen_path)] != registration["frozen_inputs_sha256"]:
        raise ValueError("global frozen input registration differs")
    frozen_rows = [r for r in frozen["tasks"] if r["wsi_id"] == ctx.wsi_id]
    if len(frozen_rows) != 1:
        raise ValueError("missing or ambiguous frozen input identity")
    for item in frozen_rows[0]["input_files"].values():
        sources[item["path"]] = require_input_sha(item["path"], item["sha256"])
    bind(ctx.manifest_dir / "wsi_header.json", cfg["header_sha256"])
    inference_source = ctx.source_root / "src/contextmotifsurv_v16/v16_3t/inference.py"
    sources[str(inference_source)] = require_input_sha(inference_source, cfg["T_inference_implementation_sha256"])
    sources[str(verifier)] = gb["original_verifier_sha256"]
    sources[str(gate_source)] = gb["T_gate_sha256"]
    for name in ("verification.py", "delaunay_diagnostic.py"):
        source = Path(__file__).with_name(name)
        sources[str(source)] = digest(source)
    tiles_path = ctx.manifest_dir / "tiles.parquet"
    bind(tiles_path, cfg["tiles_sha256"])
    tiles = pq.read_table(tiles_path).to_pylist()
    if not tiles or len(tiles) != cfg["tile_count"] or tiles[0]["tile_id"] != cfg["first_positive_D_tile_id"]:
        raise ValueError("frozen tile count/first identity changed")
    index_path = ctx.result_dir / "compact/raw/tile_index.parquet"
    bind(index_path)
    index = pq.read_table(index_path).to_pylist()
    if [x["tile_id"] for x in tiles] != [x["tile_id"] for x in index]:
        raise ValueError("incomplete canonical raw tile coverage")
    dedup_dir = ctx.result_dir / "compact/dedup"
    dedup = read(dedup_dir / "complete.json")
    if dedup.get("status") != "complete" or dedup["binding"].get("scientific_rule") != "original_P_global_dedup_v1":
        raise ValueError("deduplication checkpoint is absent or changed")
    for name, expected in dedup["files"].items(): bind(dedup_dir / name, expected)
    required_dedup = {"node_raw_index.npy", "raw_to_representative.npy", "candidate_edges.parquet", "components.parquet"}
    if not required_dedup <= set(dedup["files"]):
        raise ValueError("deduplication array identity incomplete")
    qualified = read(dedup_dir / "qualified_token_digests.json")
    if qualified.get("status") != "complete" or [x["tile_id"] for x in qualified["tiles"]] != [x["tile_id"] for x in index]:
        raise ValueError("representative token digest identity incomplete")
    raw_frames, raw_bindings, raw_identity_tiles = [], [], []
    position = 0
    for tile, ix in zip(tiles, index):
        tid = tile["tile_id"]
        receipt_path = ctx.result_dir / "compact/raw" / (tid + ".complete.json")
        receipt = read(receipt_path)
        if receipt.get("status") != "complete" or receipt.get("tile") != tile:
            raise ValueError("raw tile receipt differs from canonical tile")
        iv = receipt.get("independent_raw_verification", {})
        if iv.get("passed") is not True or iv.get("all_masks_RGB_crops_IDs_affines_ROIs_and_raw_qualification_verified") is not True:
            raise ValueError("raw tile lacks its original independent numerical audit")
        if receipt.get("binding", {}).get("config_sha256") != stored[str(cfg_path)]:
            raise ValueError("raw tile produced under a different frozen config")
        for name, expected in receipt["files"].items(): bind(receipt_path.parent / name, expected)
        raw_path = receipt_path.parent / (tid + ".parquet")
        mask_path = receipt_path.parent / (tid + ".masks.npy")
        if any(str(p) not in stored for p in (raw_path, mask_path)):
            raise ValueError("raw/mask hash absent from tile receipt")
        frame = pq.read_table(raw_path).to_pandas()
        if (len(frame) != receipt["raw_rows"] or ix["raw_start"] != position or ix["raw_rows"] != len(frame)
                or ix["raw_stop"] != position + len(frame)
                or not np.array_equal(frame.raw_index.to_numpy(), np.arange(len(frame)))):
            raise ValueError("raw local/global indexing changed")
        position += len(frame)
        token_path = Path(receipt["scratch_tokens"]["path"])
        if token_path != ctx.scratch_dir / "raw_tokens" / (tid + ".npy"):
            raise ValueError("raw token path is not current WSI scratch")
        token_binding = bind(token_path, receipt["scratch_tokens"]["file_sha256"])
        tokens = np.load(token_path, mmap_mode="r", allow_pickle=False)
        if independent_token_digest(frame, tokens) != receipt["raw_token_digest"]["sha256"]:
            raise ValueError("canonical raw token identity changed")
        raw_frames.append(frame[["raw_id", "x_um", "y_um", "raw_type", "in_D"]])
        raw_bindings.append({"tile_id": tid, "raw_table": {"path": str(raw_path), "sha256": stored[str(raw_path)]},
            "raw_receipt": {"path": str(receipt_path), "sha256": stored[str(receipt_path)]},
            "mask": {"path": str(mask_path), "sha256": stored[str(mask_path)]}, "token": token_binding})
        raw_identity_tiles.append({"tile_id": tid, "raw_rows": len(frame),
                                  "raw_table_sha256": stored[str(raw_path)], "mask_sha256": stored[str(mask_path)]})
    raw = pd.concat(raw_frames, ignore_index=True)
    ids = raw.raw_id.astype(str).to_numpy()
    if ids.tolist() != sorted(set(ids)) or len(raw) != dedup["raw_count"]:
        raise ValueError("canonical raw identities changed")
    raw_identity = {"raw_ids": stable(ids.tolist()), "raw_count": len(raw), "tiles": raw_identity_tiles}
    if stable(raw_identity) != dedup["binding"]["raw_identity"]:
        raise ValueError("dedup no longer bound to these exact raw inputs")
    mapping = np.load(dedup_dir / "raw_to_representative.npy", mmap_mode="r", allow_pickle=False)
    nodes = np.load(dedup_dir / "node_raw_index.npy", mmap_mode="r", allow_pickle=False)
    if (mapping.shape != (len(raw),) or mapping.dtype.kind not in "iu"
            or np.any(mapping < -1) or np.any(mapping >= len(raw))
            or not np.array_equal(mapping >= 0, raw.in_D.to_numpy())
            or nodes.ndim != 1 or nodes.dtype.kind not in "iu"
            or not np.array_equal(nodes, np.flatnonzero((mapping == np.arange(len(raw))) & raw.raw_type.isin([1, 2, 3, 5]).to_numpy()))):
        raise ValueError("qualified node identity differs from persisted representative mapping")
    points = raw[["x_um", "y_um"]].to_numpy(np.float64)[nodes]
    ids = ids[nodes]
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points) or not raw.in_D.to_numpy()[nodes].all():
        raise ValueError("qualified node coordinates/eligibility invalid")
    point_sha = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    if (point_sha != gb["points_sha256"] or point_sha != tri_receipt["binding"]["points_sha256"]
            or len(points) != gb["node_count"] or len(points) != tri_receipt["node_count"]
            or len(points) != dedup["node_count"] or qualified["rows"] != len(points)):
        raise ValueError("early point identity changed")
    selected = set(ids)
    for tile, q in zip(raw_bindings, qualified["tiles"]):
        frame = pq.read_table(tile["raw_table"]["path"]).to_pandas()
        tokens = np.load(tile["token"]["path"], mmap_mode="r", allow_pickle=False)
        subset = [v for v in frame.raw_id if v in selected]
        if independent_token_digest(frame, tokens, subset) != q["digest"]["sha256"]:
            raise ValueError("qualified representative token order/content changed")
    replay_path = ctx.result_dir / "first_tile_replay.json"
    replay = read(replay_path)
    if (replay.get("status") != "complete" or replay.get("passed") is not True or replay.get("tile_id") != tiles[0]["tile_id"]
            or replay.get("binding", {}).get("config_sha256") != stored[str(cfg_path)]
            or replay.get("tile_receipt_sha256") != raw_bindings[0]["raw_receipt"]["sha256"]):
        raise ValueError("first tile replay identity changed")
    for name in ["RGB", "tokens"] + (["token_map"] if index[0]["raw_rows"] == 0 else []):
        if replay.get(name, {}).get("equal") is not True or replay[name].get("mismatching_bytes") != 0:
            raise ValueError("first tile replay mismatch")
    tri = np.load(graph_dir / "triangulation_simplices.npy", mmap_mode="r", allow_pickle=False)
    near = np.load(graph_dir / "triangulation_neighbors.npy", mmap_mode="r", allow_pickle=False)
    coplanar = np.load(graph_dir / "triangulation_coplanar.npy", allow_pickle=False)
    omitted = np.load(graph_dir / "triangulation_omitted.npy", allow_pickle=False)
    if (any(a.dtype.kind not in "iu" for a in (tri, near, coplanar, omitted))
            or tri.shape != (tri_receipt["simplex_count"], 3) or near.shape != tri.shape
            or len(coplanar) != tri_receipt["coplanar_count"] or len(omitted) != tri_receipt["omitted_count"]):
        raise ValueError("triangulation array dtype/shape/count changed")
    if len(omitted):
        raise ValueError("omitted nodes are not an exact-circle failure")
    candidates_path = Path(tri_receipt["candidate_path"])
    if candidates_path != ctx.scratch_dir / "graph/delaunay_candidates.npy":
        raise ValueError("candidate path is not this WSI scratch")
    candidate = bind(candidates_path, tri_receipt["candidate_sha256"])
    pairs = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [0, 2]], tri[:, [1, 2]]]), axis=1), axis=0)
    saved_pairs = np.load(candidates_path, mmap_mode="r", allow_pickle=False)
    if saved_pairs.dtype.kind not in "iu" or not np.array_equal(pairs, saved_pairs) or len(pairs) != tri_receipt["candidate_count"]:
        raise ValueError("saved Delaunay candidate edges differ from stored simplices")
    scan = scan_shared_edges(points, tri, near)
    if scan["strict_positive_count"] < 1 or scan["triangulation_passed"] is not False:
        raise ValueError("strict gate failure not confirmed on unchanged inputs")
    oracle = IndependentPatchD(ctx.task)
    oracle.verify_inputs()
    for path in (oracle.bits_path, oracle.meta_path, oracle.assignment_path, oracle.manifest_path):
        sources[str(path)] = digest(path)
    if np.any(oracle.query(points)[1]):
        raise ValueError("qualified graph nodes outside exact source D")
    for row in scan["violations"]:
        indices = row["vertices"]
        row.update(cell_ids=ids[indices].tolist(), points_um=points[indices].tolist(),
            points_binary64_hex=[[float(v).hex() for v in p] for p in points[indices]],
            stored_triangles=tri[row["simplex_rows"]].tolist())
    for path, expected in {**stored, **sources}.items():
        if digest(path) != expected: raise ValueError("input changed during early diagnosis: " + path)
    require_early_absence(ctx)
    return {"schema": SCHEMA, "stage": STAGE, "UTC": now(), "wsi_id": ctx.wsi_id,
        "passed_for_diagnosis": True, "triangulation_passed": False, "formal_Q": None, "O": None, "F": None,
        "gate_failure": {"path": str(gate_path), "sha256": stored[str(gate_path)]},
        "points_sha256": point_sha, "node_ids_sha256": stable(ids.tolist()), "node_count": len(points),
        "simplex_count": len(tri), "scan": scan, "qhull_binding": tri_receipt["binding"],
        "candidate_path": candidate["path"], "candidate_sha256": candidate["sha256"],
        "first_tile_replay_sha256": stored[str(replay_path)], "config_sha256": stored[str(cfg_path)],
        "stored_graph_binding_sha256": stored, "stored_triangulation_binding_sha256": stored,
        "source_binding_sha256": sources, "raw_tile_bindings": raw_bindings,
        "downstream_absent_paths": absent, "graph_filtering": "not_run", "instances": "not_run", "partial_Q": "not_run",
        "global_raw_dedup_independent_verification": "not_run", "raw_tile_independent_receipts_verified": True,
        "raw_dedup_identity_verified": True, "first_tile_replay_preserved": True,
        "counterfactual_filtered_graph_equal": None, "production_graph_changed": False, "production_candidates_changed": False,
        "WSI_acceptance_changed": False, "instances_or_Q_recomputed": False, "raw_token_cleanup_performed": False,
        "new_Delaunay_calls": 0, "automatic_WSI_skip_authorized": False, "requires_separate_independent_review": True,
        "wall_seconds": time.monotonic() - started}


def save_early_diagnosis(ctx, gate_failure_path, script_path):
    value = diagnose_early(ctx, gate_failure_path)
    value["implementation_sha256"] = {str(p): digest(p) for p in
        (Path(__file__), Path(script_path), Path(__file__).with_name("delaunay_diagnostic.py"), Path(__file__).with_name("verification.py"))}
    path = ctx.provenance_dir / "engineering" / ("early_delaunay_" + ctx.wsi_id + "_" + str(time.time_ns())) / "diagnosis.json"
    json_artifact(ctx, path, value)
    return {"path": str(path), "sha256": digest(path), "schema": SCHEMA,
            "passed_for_diagnosis": True, "triangulation_passed": False, "strict_positive_count": value["scan"]["strict_positive_count"]}
