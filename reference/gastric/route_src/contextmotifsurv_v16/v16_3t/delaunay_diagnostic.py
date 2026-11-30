"""Read-only diagnosis of stored Qhull output; never a WSI acceptance path.

The long-double filter only chooses arithmetic. Every positive or uncertain
incircle is checked on the exact binary64 inputs with Fraction arithmetic.
An optional single-edge counterfactual establishes downstream graph impact
without replacing any stored triangulation, candidate, edge, instance or Q.
"""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pyarrow.parquet as pq

from .budget import now
from .verification import IndependentPatchD, sha, stable
from ..v16_3p.verification import segment_slow_oracle


def exact_predicate(points, vertices):
    aa, bb, cc, dd = [[Fraction(float(v)) for v in point]
                      for point in np.asarray(points)[list(vertices)]]
    orient = (bb[0] - aa[0]) * (cc[1] - aa[1]) - (bb[1] - aa[1]) * (cc[0] - aa[0])
    other = (bb[0] - aa[0]) * (dd[1] - aa[1]) - (bb[1] - aa[1]) * (dd[0] - aa[0])
    ax, ay = aa[0] - dd[0], aa[1] - dd[1]
    bx, by = bb[0] - dd[0], bb[1] - dd[1]
    cx, cy = cc[0] - dd[0], cc[1] - dd[1]
    det = ((ax * ax + ay * ay) * (bx * cy - by * cx)
           - (bx * bx + by * by) * (ax * cy - ay * cx)
           + (cx * cx + cy * cy) * (ax * by - ay * bx))
    signed = det * orient
    return {"fraction_determinant": str(det), "fraction_orientation": str(orient),
            "fraction_other_orientation": str(other), "fraction_signed": str(signed),
            "sign": (signed > 0) - (signed < 0), "opposite_sides": orient * other < 0,
            "radial_squared_intrusion_um2": float(det / orient) if orient else None}


def scan_shared_edges(points, simplices, neighbors):
    """Reconstruct incidence independently; retain every exact positive sign."""
    points = np.asarray(points, np.float64)
    tri, near = np.asarray(simplices, np.int64), np.asarray(neighbors, np.int64)
    n, nt = len(points), len(tri)
    assert tri.shape == (nt, 3) and near.shape == tri.shape
    assert np.all((tri >= 0) & (tri < n))
    assert np.all(np.diff(np.sort(tri, axis=1), axis=1) > 0)
    assert len(np.unique(np.sort(tri, axis=1), axis=0)) == nt
    assert np.array_equal(np.unique(tri), np.arange(n))
    pairs = np.sort(np.concatenate([tri[:, [1, 2]], tri[:, [0, 2]], tri[:, [0, 1]]]), axis=1)
    owners, slots = np.tile(np.arange(nt), 3), np.repeat(np.arange(3), nt)
    opposing = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    codes = pairs[:, 0] * n + pairs[:, 1]
    order = np.argsort(codes, kind="stable")
    codes, pairs = codes[order], pairs[order]
    owners, slots, opposing = owners[order], slots[order], opposing[order]
    starts = np.r_[0, 1 + np.flatnonzero(codes[1:] != codes[:-1])]
    counts = np.diff(np.r_[starts, len(codes)])
    assert np.all((counts == 1) | (counts == 2))
    hull, shared = starts[counts == 1], starts[counts == 2]
    assert np.all(near[owners[hull], slots[hull]] == -1)
    assert np.array_equal(near[owners[shared], slots[shared]], owners[shared + 1])
    assert np.array_equal(near[owners[shared + 1], slots[shared + 1]], owners[shared])
    violations, exact_count, uncertain_count, cocircular = [], 0, 0, 0
    for begin in range(0, len(shared), 65536):
        loc = shared[begin:begin + 65536]
        vertices = np.column_stack([pairs[loc], opposing[loc], opposing[loc + 1]])
        q = points[vertices].astype(np.longdouble)
        ab, ac, ad = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]
        orient = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        other = ab[:, 0] * ad[:, 1] - ab[:, 1] * ad[:, 0]
        v = q[:, :3] - q[:, 3, None, :]
        x, y = v[:, :, 0], v[:, :, 1]
        z = x * x + y * y
        terms = np.column_stack([z[:, 0] * x[:, 1] * y[:, 2], -z[:, 0] * y[:, 1] * x[:, 2],
                                 -z[:, 1] * x[:, 0] * y[:, 2], z[:, 1] * y[:, 0] * x[:, 2],
                                 z[:, 2] * x[:, 0] * y[:, 1], -z[:, 2] * y[:, 0] * x[:, 1]])
        det = terms.sum(axis=1)
        eps = np.finfo(np.longdouble).eps
        bound = 512 * eps * np.maximum(1, np.abs(terms).sum(axis=1))
        obound = 512 * eps * np.maximum(1, np.abs(ab[:, 0] * ac[:, 1]) + np.abs(ab[:, 1] * ac[:, 0]))
        dbound = 512 * eps * np.maximum(1, np.abs(ab[:, 0] * ad[:, 1]) + np.abs(ab[:, 1] * ad[:, 0]))
        uncertain = (np.abs(det) <= bound) | (np.abs(orient) <= obound) | (np.abs(other) <= dbound)
        uncertain_count += int(uncertain.sum())
        assert np.all(orient[~uncertain] * other[~uncertain] < 0)
        for k in np.flatnonzero(uncertain | (det * orient > 0)):
            exact = exact_predicate(points, vertices[k])
            assert exact["opposite_sides"], "neighbor triangles overlap or are degenerate"
            exact_count += 1
            cocircular += int(exact["sign"] == 0)
            if exact["sign"] > 0:
                location = loc[k]
                violations.append({"vertices": vertices[k].tolist(),
                    "simplex_rows": [int(owners[location]), int(owners[location + 1])],
                    "longdouble_determinant": str(det[k]), "longdouble_orientation": str(orient[k]),
                    "arithmetic_bound": str(bound[k]), "determinant_over_bound": str(abs(det[k]) / bound[k]),
                    "arithmetic_uncertain": bool(uncertain[k]), "exact": exact})
    return {"shared_edges_checked": len(shared), "hull_edges_checked": len(hull),
            "all_node_incidence_and_stored_neighbors_equal": True,
            "arithmetic_uncertain_edges": uncertain_count, "fraction_recomputations": exact_count,
            "exact_cocircular_edges": cocircular, "strict_positive_count": len(violations),
            "triangulation_passed": not violations, "violations": violations,
            "arithmetic_filter": "512 longdouble eps absolute-term sum; no acceptance tolerance"}


def single_flip_evidence(points, tri, near, violation):
    """Only the two counterfactual triangle tuples exist; no array is mutated."""
    a, b, c, d = violation["vertices"]
    old = set(violation["simplex_rows"])
    new = [(a, c, d), (b, c, d)]
    old_pairs = {tuple(sorted(e)) for row in old for e in combinations(map(int, tri[row]), 2)}
    new_pairs = {tuple(sorted(e)) for row in new for e in combinations(row, 2)}
    assert old_pairs - new_pairs == {(a, b)}
    assert new_pairs - old_pairs == {tuple(sorted((c, d)))}
    checks = []
    for u, v in sorted(new_pairs):
        opposing = []
        for triangle in new:
            if u in triangle and v in triangle:
                opposing.extend(set(triangle) - {u, v})
        if len(opposing) == 1:
            outside = []
            for row in old:
                if u in tri[row] and v in tri[row]:
                    slot = next(k for k in range(3) if tri[row, k] not in (u, v))
                    adjacent = int(near[row, slot])
                    assert adjacent >= 0 and adjacent not in old
                    outside = list(set(map(int, tri[adjacent])) - {u, v})
            assert len(outside) == 1
            opposing += outside
        assert len(opposing) == 2
        predicate = exact_predicate(points, [u, v, *opposing])
        checks.append({"edge": [u, v], "opposing": opposing, "exact": predicate})
    return {"counterfactual_only": True, "stored_arrays_changed": False,
            "new_triangle_tuples": [list(row) for row in new],
            "removed_candidate": [a, b], "added_candidate": sorted([c, d]),
            "five_neighbor_checks": checks,
            "all_five_strict_legal": all(x["exact"]["opposite_sides"] and x["exact"]["sign"] < 0 for x in checks)}


def fixtures():
    points = np.asarray([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    tri = np.asarray([[0, 1, 2], [0, 2, 3]])
    near = np.asarray([[-1, 1, -1], [-1, -1, 0]])
    equal = scan_shared_edges(points, tri, near)
    assert equal["triangulation_passed"] and equal["exact_cocircular_edges"] == 1
    legal = points.copy(); legal[3] = [0., 1.1]
    assert scan_shared_edges(legal, tri, near)["triangulation_passed"]
    wrong = points.copy(); wrong[3] = [0., .9]
    assert scan_shared_edges(wrong, tri, near)["strict_positive_count"] == 1
    broken = near.copy(); broken[0, 1] = -1
    try:
        scan_shared_edges(points, tri, broken)
    except AssertionError:
        pass
    else:
        raise AssertionError("corrupt neighbors accepted")
    return {"passed": True, "exact_cocircular_accepted": True, "strict_legal_accepted": True,
            "strict_positive_rejected": True, "corrupt_neighbors_rejected": True}


def diagnose(ctx):
    started = time.monotonic()
    out = ctx.result_dir / "compact"
    graph_dir = out / "graph"
    graph = json.loads((graph_dir / "complete.json").read_text())
    receipt = json.loads((graph_dir / "triangulation_complete.json").read_text())
    assert receipt == graph["triangulation"]
    named = [graph_dir / "complete.json", graph_dir / "triangulation_complete.json",
             out / "metadata.json", out / "raw/tile_index.parquet", out / "dedup/node_raw_index.npy",
             graph_dir / "edges.npy", graph_dir / "csr_indptr.npy", graph_dir / "csr_indices.npy"]
    named += [graph_dir / name for name in receipt["files"]]
    before = {str(path): sha(path) for path in named}
    for name, expected in receipt["files"].items():
        assert before[str(graph_dir / name)] == expected
    for name, expected in graph["files"].items():
        assert sha(graph_dir / name) == expected
    ids, parts = [], []
    for tile in pq.read_table(out / "raw/tile_index.parquet").to_pylist():
        if not tile["raw_rows"]:
            continue
        table = pq.read_table(out / "raw" / (tile["tile_id"] + ".parquet"), columns=["raw_id", "x_um", "y_um"])
        ids.extend(table["raw_id"].to_pylist())
        parts.append(np.column_stack([table["x_um"].to_numpy(), table["y_um"].to_numpy()]))
    raw_index = np.load(out / "dedup/node_raw_index.npy", mmap_mode="r")
    points = np.concatenate(parts)[raw_index]
    ids = np.asarray(ids, str)[raw_index]
    assert ids.tolist() == sorted(set(ids))
    point_sha = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    assert point_sha == receipt["binding"]["points_sha256"] == graph["binding"]["points_sha256"]
    assert stable(ids.tolist()) == graph["binding"]["node_ids_sha256"]
    tri = np.load(graph_dir / "triangulation_simplices.npy", mmap_mode="r")
    near = np.load(graph_dir / "triangulation_neighbors.npy", mmap_mode="r")
    edges = np.load(graph_dir / "edges.npy", mmap_mode="r")
    scan = scan_shared_edges(points, tri, near)
    oracle = IndependentPatchD(ctx.task)
    source_sha = {str(p): sha(p) for p in (oracle.bits_path, oracle.meta_path, oracle.assignment_path)}
    for row in scan["violations"]:
        vertices = row["vertices"]
        row.update(cell_ids=ids[vertices].tolist(), points_um=points[vertices].tolist(),
                   points_binary64_hex=[[float(v).hex() for v in p] for p in points[vertices]],
                   stored_triangles=tri[row["simplex_rows"]].tolist())
        paths = []
        for label, edge in (("stored_diagonal", vertices[:2]), ("counterfactual_diagonal", sorted(vertices[2:]))):
            a, b = edge
            okay, intervals = segment_slow_oracle(points[a], points[b], lambda x, y: bool(oracle.grid_D(x, y)))
            endpoints = oracle.query(points[[a, b]])
            delta = points[a] - points[b]
            distance = float(delta[0] * delta[0] + delta[1] * delta[1])
            paths.append({"label": label, "edge": edge, "distance_sq_um2": distance,
                "path_pass": okay, "would_pass_fixed_edge_predicate": distance <= 2500 and okay,
                "endpoint_patch_ordinals": endpoints[0].tolist(), "endpoint_status": endpoints[1].tolist(),
                "interval_count": len(intervals), "background_interval_count": sum(not z[4] for z in intervals),
                "all_exact_intervals": [{"t_start": str(lo), "t_stop": str(hi), "x_px": x, "y_px": y, "D": valid}
                                        for lo, hi, x, y, valid in intervals],
                "stored_accepted_edge": bool(np.any(np.all(edges == edge, axis=1)))})
        row["diagonal_D_paths"] = paths
        found = []
        for shard in graph["edge_shards"]:
            path = graph_dir / "edge_shards" / shard["name"] / "edges.parquet"
            table = pq.read_table(path, filters=[("a", "==", vertices[0]), ("b", "==", vertices[1])])
            if table.num_rows:
                evidence = json.loads((path.parent / "complete.json").read_text())
                assert sha(path.parent / "complete.json") == shard["complete_sha256"]
                assert sha(path) == evidence["files"]["edges.parquet"]
                found += table.to_pylist()
                row["source_candidate_file"] = str(path)
                row["source_candidate_sha256"] = sha(path)
        assert len(found) == 1
        row["source_candidate"] = found[0]
        assert found[0]["path_pass"] == paths[0]["path_pass"]
        assert found[0]["bg_interval_count"] == paths[0]["background_interval_count"]
        if len(scan["violations"]) == 1:
            row["single_flip"] = single_flip_evidence(points, tri, near, row)
    counterfactual_equal = (len(scan["violations"]) == 1 and scan["violations"][0]["single_flip"]["all_five_strict_legal"]
        and all(not x["would_pass_fixed_edge_predicate"] and not x["stored_accepted_edge"]
                for x in scan["violations"][0]["diagonal_D_paths"]))
    after = {str(path): sha(path) for path in named}
    assert before == after
    return {"schema": "v16_3t_delaunay_failure_diagnostic.1", "UTC": now(), "wsi_id": ctx.wsi_id,
        "passed_for_diagnosis": True, "triangulation_passed": scan["triangulation_passed"],
        "source_original_strict_empty_circle_passed": scan["triangulation_passed"], "scan": scan,
        "node_count": len(points), "simplex_count": len(tri), "points_sha256": point_sha,
        "node_ids_sha256": graph["binding"]["node_ids_sha256"], "qhull_binding": receipt["binding"],
        "source_binding_sha256": source_sha, "stored_graph_binding_sha256": before,
        "stored_graph_evidence_unchanged_after_diagnosis": before == after,
        "counterfactual_filtered_graph_equal": counterfactual_equal,
        "counterfactual_equal_basis": "sole bad diagonal; five exact legal neighbors after hypothetical flip; both diagonals fail exact D",
        "production_graph_changed": False, "production_candidates_changed": False, "new_Delaunay_calls": 0,
        "instances_or_Q_recomputed": False, "formal_Q": None, "O": None, "F": None,
        "raw_token_cleanup_performed": False, "WSI_acceptance_changed": False,
        "interpretation": "diagnostic evidence only; strict verification remains failed and formal Q stays null",
        "wall_seconds": time.monotonic() - started}


def save_diagnosis(ctx, script_path):
    directory = ctx.provenance_dir / "engineering" / ("delaunay_" + ctx.wsi_id + "_" + str(time.time_ns()))
    value = diagnose(ctx)
    value["fixtures"] = fixtures()
    value["implementation_sha256"] = {str(Path(__file__)): sha(Path(__file__)), str(script_path): sha(script_path)}
    path = directory / "diagnosis.json"
    data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    with ctx.budget.artifact(path, len(data) + 65536) as stream:
        stream.write(data)
    return {"path": str(path), "sha256": sha(path), "passed_for_diagnosis": value["passed_for_diagnosis"],
            "triangulation_passed": value["triangulation_passed"],
            "strict_positive_count": value["scan"]["strict_positive_count"],
            "counterfactual_filtered_graph_equal": value["counterfactual_filtered_graph_equal"],
            "implementation_sha256": value["implementation_sha256"]}
