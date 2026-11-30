"""Independent bounded V16-3L geometry/enumeration/support verification."""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from pathlib import Path
import json
import math
import tempfile
import hashlib

import numpy as np
import pandas as pd

from .v16_3l_geometry import (ParentSupport, build_window, enumerate_window, LocalMembership,
                            _nearest_complete_families, VIEWS)
from .v16_3k.verify import (direct_window_oracle, compare_window_result, _fixture_cases, _raster,
                          brute_graphlets, semantic_key, _merged_true_boundary, _direct_boundary_vector_distance)
from .v16_3l_runtime import write_json, RESULT, MANIFEST, now


def _assert_enumeration(graph):
    """Compare structural center/edge invariants with the permutation key."""
    rows = enumerate_window(graph)
    expected = brute_graphlets(graph["nodes"], graph["states"], {(e["a"], e["b"]): e for e in graph["edges"]})
    actual = {}
    canonical_to_semantic = {}
    semantic_to_canonical = {}
    for row in rows.itertuples(index=False):
        ids = tuple(json.loads(row.parent_ids_json))
        relation_map = {(a, b): relation for a, b, relation in json.loads(row.relation_map_json) if relation != "none"}
        semantic = semantic_key(ids, graph["states"], relation_map, row.view)
        if (row.view, ids) in actual:
            raise AssertionError("duplicate induced occurrence")
        actual[(row.view, ids)] = semantic
        if canonical_to_semantic.setdefault(row.type_key, semantic) != semantic:
            raise AssertionError("canonical key merges distinct concrete colored structures")
        if semantic_to_canonical.setdefault(semantic, row.type_key) != row.type_key:
            raise AssertionError("canonical key splits one colored structure")
        if row.footprint_area_px != sum(graph["nodes"][i] for i in ids):
            raise AssertionError("factorized footprint area differs from disjoint parent union")
    if actual != expected:
        raise AssertionError("independent induced enumeration differs")
    return len(rows)


def _pixel_tie_coverage(labels, graph):
    """All closest unit-square witnesses occur in a stored continuous family."""
    x0, y0, _, _ = graph["box_px"]
    for edge in graph["edges"]:
        if edge["relation"] != "P":
            continue
        witness = json.loads(edge["witness_json"])
        aa = np.argwhere(labels == edge["a"])
        bb = np.argwhere(labels == edge["b"])
        best = None
        nearest = []
        for ay, ax in aa:
            for by, bx in bb:
                dx = max(abs(int(ax) - int(bx)) - 1, 0)
                dy = max(abs(int(ay) - int(by)) - 1, 0)
                distance = dx * dx + dy * dy
                if best is None or distance < best:
                    best, nearest = distance, []
                if distance == best:
                    nearest.append((int(ax) + x0, int(ay) + y0, int(bx) + x0, int(by) + y0))
        if best != edge["distance_sq"]:
            raise AssertionError("unit-square distance differs")
        for ax, ay, bx, by in nearest:
            # The unit-square pair must be contained by some closest family.
            # This covers the complete closest continuum of that square pair.
            if not any(f["a_rect"][0] <= ax and ax + 1 <= f["a_rect"][2]
                       and f["a_rect"][1] <= ay and ay + 1 <= f["a_rect"][3]
                       and f["b_rect"][0] <= bx and bx + 1 <= f["b_rect"][2]
                       and f["b_rect"][1] <= by and by + 1 <= f["b_rect"][3]
                       for f in witness["closest_families_px"]):
                raise AssertionError("missing closest closed-square source family")


def _adapter_fixture(directory):
    """A real packed raster exercises absolute shift and D-only parent writes."""
    directory = Path(directory)
    acquisition = directory / "acquisition"
    parent = directory / "parents"
    acquisition.mkdir(parents=True)
    parent.mkdir()
    mask = np.zeros((448, 448), bool)
    mask[0, 0] = True
    mask[100, 100] = True  # two disconnected D islands, same patch and parent
    mask[0, 224] = True  # small independent same-S parent retained
    mask[225, 225] = True
    np.save(acquisition / "effective_core_support_global_0p5um.packbits.npy", np.packbits(mask, axis=1, bitorder="little"))
    write_json(acquisition / "support_raster.json", {"bitorder": "little", "pixel_size_um": [.5, .5],
                                                     "unpacked_shape": list(mask.shape), "origin_um": [56., 56.]})
    frame = pd.DataFrame([
        {"patch_index": 0, "patch_id": "a", "global_grid_row": 0, "global_grid_column": 0, "region_id": 0, "final_global_state": 2},
        {"patch_index": 1, "patch_id": "b", "global_grid_row": 0, "global_grid_column": 1, "region_id": 1, "final_global_state": 2},
        {"patch_index": 2, "patch_id": "c", "global_grid_row": 1, "global_grid_column": 1, "region_id": 2, "final_global_state": 14},
    ])
    frame.to_parquet(parent / "patch_region_mapping.parquet", index=False)
    frame[["region_id", "final_global_state"]].to_parquet(parent / "regions.parquet", index=False)
    task = {"acquisition_dir": str(acquisition), "parent_patch_mapping": str(parent / "patch_region_mapping.parquet"),
            "parent_region_dir": str(parent), "task_id": "synthetic/shift"}
    support = ParentSupport(task)
    labels, patches = support.read_window((0, 0, 896, 896))
    assert np.count_nonzero(labels >= 0) == 4
    assert labels[112, 112] == labels[212, 212] == 0 and labels[113, 113] == -1
    assert labels[112, 336] == 1 and labels[337, 337] == 2
    assert patches[212, 212] == 0
    crop, _ = support.read_window((336, 112, 337, 113))
    assert crop.tolist() == [[1]]  # no closed outside branch imported
    return {"D_pixels": 4, "parent_count": 3, "origin_px": list(support.origin_px)}


def synthetic_verification(output_path=None):
    checks = []
    for name, pixels, box, states in _fixture_cases():
        arr = _raster(pixels, box)
        got = build_window(arr, states, box)
        expected = direct_window_oracle(arr, states, box)
        differences = compare_window_result(expected, got)
        if differences:
            raise AssertionError((name, differences))
        n = _assert_enumeration(got)
        _pixel_tie_coverage(arr, got)
        checks.append({"name": name, "passed": True, "occurrences": n})
    # Parent merging turns a K inter-island pair into internal support and can
    # change a union P relation to C.  The new graph is explicitly rebuilt.
    pixels = {(0, 0): 0, (5, 0): 0, (6, 0): 1, (10, 0): 2}
    arr = _raster(pixels, (0, 0, 12, 2))
    merged = build_window(arr, {0: 2, 1: 14, 2: 16}, (0, 0, 12, 2))
    assert merged["nodes"][0] == 2 and all(e["a"] != e["b"] for e in merged["edges"])
    assert next(e for e in merged["edges"] if (e["a"], e["b"]) == (0, 1))["relation"] == "C"
    rows = enumerate_window(merged)
    assert len(rows[(rows.view == "typed_union") & (rows.node_count == 3)]) == 1
    assert rows[(rows.view == "typed_union") & (rows.node_count == 3)].iloc[0]["shape"] == "triangle"
    assert len(rows[(rows.view == "proximity_only") & (rows.node_count == 3)]) == 1
    assert rows[(rows.view == "proximity_only") & (rows.node_count == 3)].iloc[0]["shape"] == "open_path"
    checks.append({"name": "parent_internal_island_C_priority_and_induced_change", "passed": True})
    query = LocalMembership(arr, rows)
    assert len(query.at_square(0, 0)) > 1
    for row in rows.itertuples(index=False):
        assert np.count_nonzero(query.footprint(row.occurrence_key)) == row.footprint_area_px
    assert sum(bool(query.at_square(y, x)) for y, x in np.argwhere(arr >= 0)) == np.count_nonzero(arr >= 0)
    checks.append({"name": "factorized_exact_union_and_multiple_membership_no_opportunity_copy", "passed": True})
    # One-pixel A island creates a P relation unavailable to its other island.
    arr = _raster({(0, 0): 0, (400, 0): 0, (625, 0): 1}, (0, 0, 627, 2))
    graph = build_window(arr, {0: 2, 1: 14}, (0, 0, 627, 2))
    assert graph["edges"][0]["distance_sq"] == 224 ** 2
    arr[0, 400] = -1
    assert not build_window(arr, {0: 2, 1: 14}, (0, 0, 627, 2))["edges"]
    checks.append({"name": "tiny_island_decides_P_at_exact_threshold", "passed": True})
    # A's two contacts use different disconnected fragments.
    arr = _raster({(0, 0): 1, (1, 0): 0, (10, 0): 0, (11, 0): 2}, (0, 0, 13, 2))
    graph = build_window(arr, {0: 2, 1: 14, 2: 16}, (0, 0, 13, 2))
    contacts = [e for e in graph["edges"] if e["relation"] == "C"]
    assert len(contacts) == 2
    contact_paths = enumerate_window(graph)
    assert len(contact_paths[(contact_paths.view == "contact_only") & (contact_paths.node_count == 3)]) == 1
    checks.append({"name": "same_parent_two_incident_contacts_distinct_D_fragments", "passed": True})
    # Complete tie source families include all rectangles, independent of
    # representative endpoints.  The long vertical face has continuous ties.
    arr = _raster({(0, 0): 0, (0, 1): 0, (4, 0): 1, (4, 1): 1,
                   (0, 10): 0, (4, 10): 1}, (0, 0, 6, 12))
    graph = build_window(arr, {0: 2, 1: 14}, (0, 0, 6, 12))
    _pixel_tie_coverage(arr, graph)
    witness = json.loads(graph["edges"][0]["witness_json"])
    assert witness["tie"] and len(witness["closest_families_px"]) == 2
    checks.append({"name": "all_discrete_and_continuous_closest_witness_families", "passed": True})
    # Exhaust all three-edge assignments and two concrete states per vertex;
    # role invariants expose color-permutation or path-center mistakes.
    canonical_to_semantic, semantic_to_canonical = {}, {}
    observed = 0
    for states in product((2, 14), repeat=3):
        for codes in product(("none", "C", "P"), repeat=3):
            edges = [{"a": a, "b": b, "relation": relation} for (a, b), relation in zip(combinations(range(3), 2), codes) if relation != "none"]
            graph = {"nodes": {0: 2, 1: 3, 2: 4}, "states": dict(enumerate(states)), "edges": edges,
                     "completeness": {"status": "complete", "unknown_pairs": 0}}
            observed += _assert_enumeration(graph)
            for row in enumerate_window(graph).itertuples(index=False):
                actual = tuple(json.loads(row.parent_ids_json))
                rel = {(a, b): relation for a, b, relation in json.loads(row.relation_map_json) if relation != "none"}
                sem = semantic_key(actual, graph["states"], rel, row.view)
                assert canonical_to_semantic.setdefault(row.type_key, sem) == sem
                assert semantic_to_canonical.setdefault(sem, row.type_key) == row.type_key
    checks.append({"name": "all_216_colored_three_node_relation_inputs_independent_enumeration", "passed": True,
                   "occurrences": observed, "distinct_types": len(canonical_to_semantic)})
    with tempfile.TemporaryDirectory(prefix="v16_3l_verify_") as directory:
        fixture = _adapter_fixture(directory)
    checks.append({"name": "packed_parent_adapter_preserves_same_patch_islands_small_parent_and_shift", "passed": True, **fixture})
    result = {"status": "passed", "checks": checks, "check_count": len(checks),
              "scientific_adoption": False, "QOF": "not_measured",
              "oracle": "direct exposed-unit-boundary distances and independent structural role enumeration"}
    write_json(output_path or RESULT / "verification" / "geometry_synthetic.json", result)
    return result


def verify_real_window(graph_path, output_path=None):
    """Every actual pair: direct exposed boundaries, plus independent graphlets."""
    graph_path = Path(graph_path)
    graph = json.loads(graph_path.read_text())
    labels = np.load(graph_path.parent / "parent_labels.npy", allow_pickle=False)
    graph["nodes"] = {int(k): int(v) for k, v in graph["nodes"].items()}
    graph["states"] = {int(k): int(v) for k, v in graph["states"].items()}
    box = graph["box_px"]
    boundaries = {rid: _merged_true_boundary(labels == rid, box) for rid in graph["nodes"]}
    actual_edges = {(e["a"], e["b"]): e for e in graph["edges"]}
    errors = []
    direct = {}
    for a, b in combinations(sorted(graph["nodes"]), 2):
        # Count shared unit faces directly, with no run coalescing.
        count = int(np.count_nonzero(((labels[:, :-1] == a) & (labels[:, 1:] == b)) |
                                    ((labels[:, :-1] == b) & (labels[:, 1:] == a))))
        count += int(np.count_nonzero(((labels[:-1, :] == a) & (labels[1:, :] == b)) |
                                     ((labels[:-1, :] == b) & (labels[1:, :] == a))))
        if count:
            direct[(a, b)] = ("C", count, 0, None)
        else:
            distance, witness = _direct_boundary_vector_distance(boundaries[a], boundaries[b])
            if distance <= 224 ** 2:
                direct[(a, b)] = ("P", None, distance, witness)
    if set(direct) != set(actual_edges):
        errors.append("edge_pair_set")
    for pair, (relation, length, distance, witness) in direct.items():
        edge = actual_edges.get(pair)
        if edge is None:
            continue
        if (edge["relation"], edge["length_px"], edge["distance_sq"]) != (relation, length, distance):
            errors.append("pair:" + str(pair))
        if witness is not None and tuple(json.loads(edge["witness_json"])["endpoints_px"]) != tuple(witness):
            errors.append("witness:" + str(pair))
    n = _assert_enumeration(graph)
    saved = pd.read_parquet(graph_path.parent / "occurrences.parquet")
    assert len(saved) == n
    regenerated = enumerate_window(graph, graph["state_schema"])
    columns = list(regenerated.columns)
    assert saved[columns].sort_values("occurrence_key").reset_index(drop=True).equals(regenerated.sort_values("occurrence_key").reset_index(drop=True))
    assert graph["state_schema"] == graph["dictionary_id"] + "|" + graph["state_assignment_id"]
    for row in saved.itertuples(index=False):
        area = int(np.count_nonzero(np.isin(labels, json.loads(row.parent_ids_json))))
        if area != row.footprint_area_px:
            errors.append("footprint:" + row.occurrence_key)
    result = {"status": "passed" if not errors else "failed", "graph_path": str(graph_path),
              "node_count": len(graph["nodes"]), "pairs": math.comb(len(graph["nodes"]), 2),
              "edge_count": len(direct), "occurrences": n, "errors": errors,
              "oracle": "all directly exposed boundary segment pairs; independent structural invariant motif enumeration; raster footprint union"}
    if output_path:
        write_json(output_path, result)
    if errors:
        raise AssertionError(result)
    return result


def verify_selection_and_freeze_oracles():
    """Reproduce fixed rank-third/hash selection from the six copied K tables."""
    selected = pd.read_csv(MANIFEST / "windows_36.tsv", sep="\t")
    pools = pd.read_csv(MANIFEST / "selection_pools.tsv", sep="\t").set_index("patient_id")
    lock = json.loads((MANIFEST / "window_lock.json").read_text())
    for name, expected in lock["sha256"].items():
        assert hashlib.sha256((MANIFEST / name).read_bytes()).hexdigest() == expected
    patient_results = []
    oracle_rows = []
    for patient in sorted(selected.patient_id.unique()):
        arms = {}
        for arm in ("old", "G"):
            frame = pd.read_csv(MANIFEST / f"baseline_K_windows_{patient}_{arm}.tsv", sep="\t")
            assert not frame[["i", "j"]].duplicated().any()
            assert not frame.window_id.duplicated().any()
            arms[arm] = frame.set_index(["i", "j"])
            assert len(frame) == pools.loc[patient, arm + "_persisted"]
        common = []
        for ij in sorted(set(arms["old"].index) & set(arms["G"].index)):
            a, b = arms["old"].loc[ij], arms["G"].loc[ij]
            assert [a[key] for key in ("x0", "y0", "x1", "y1")] == [b[key] for key in ("x0", "y0", "x1", "y1")]
            if a.status == b.status == "complete":
                pairs = int(json.loads(a.completeness_json)["node_pairs"])
                digest = hashlib.sha256(f"v16_3l|{patient}|{ij[0]},{ij[1]}".encode()).hexdigest()
                common.append({"i": ij[0], "j": ij[1], "pairs": pairs, "digest": digest, "row": a})
        assert len(common) == pools.loc[patient, "common_complete"]
        eligible = sorted((r for r in common if r["pairs"] > 0), key=lambda r: (r["pairs"], r["digest"]))
        assert len(eligible) == pools.loc[patient, "eligible_old_positive_node_pairs"]
        assert len(common) - len(eligible) == pools.loc[patient, "excluded_old_zero_node_pairs"]
        bounds = (0, len(eligible) // 3, 2 * len(eligible) // 3, len(eligible))
        for index, stratum in enumerate(("low", "medium", "high")):
            candidates = eligible[bounds[index]:bounds[index + 1]]
            chosen = sorted(candidates, key=lambda r: r["digest"])[:4]
            saved = selected[(selected.patient_id == patient) & (selected.stratum == stratum)]
            assert set(zip(saved.i, saved.j)) == {(r["i"], r["j"]) for r in chosen}
            assert len(candidates) == pools.loc[patient, stratum + "_pool"]
            for r in chosen:
                s = saved[(saved.i == r["i"]) & (saved.j == r["j"])].iloc[0]
                assert s.selection_sha256 == r["digest"] and s.old_K_node_pairs == r["pairs"]
                assert [s[key + "_px"] for key in ("x0", "y0", "x1", "y1")] == [r["row"][key] for key in ("x0", "y0", "x1", "y1")]
        first = selected[selected.patient_id == patient].sort_values("selection_sha256").iloc[0]
        for arm in ("old", "G"):
            for variant in ("original", "dx056_dy056"):
                path = RESULT / "windows" / first.window_id / arm / variant / "graph.json"
                oracle_rows.append({"patient_id": patient, "window_id": first.window_id, "arm": arm, "variant": variant,
                                    "selection_sha256": first.selection_sha256, "graph_path": str(path)})
        patient_results.append({"patient_id": patient, "common_complete": len(common), "eligible": len(eligible),
                                "selected": int((selected.patient_id == patient).sum()), "oracle_position": first.window_id})
    verification_dir = RESULT / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    oracle_path = verification_dir / "real_oracle_manifest_12.tsv"
    oracle_frame = pd.DataFrame(oracle_rows)
    if oracle_path.exists():
        assert pd.read_csv(oracle_path, sep="\t").equals(oracle_frame)
    else:
        oracle_frame.to_csv(oracle_path, sep="\t", index=False)
    result = {"status": "passed", "UTC": now(), "patients": patient_results, "positions": len(selected),
              "oracles": len(oracle_rows), "oracle_selection": "smallest frozen selection_sha256 per patient, both arms, original and dx056_dy056",
              "oracle_manifest_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
              "only_frozen_L_copies_read": True, "K_tables_reopened": False, "result_based_oracle_reselection": False}
    write_json(verification_dir / "selection_reproduction.json", result)
    return result


def verify_frozen_real_oracles():
    rows = pd.read_csv(RESULT / "verification" / "real_oracle_manifest_12.tsv", sep="\t")
    result_rows = []
    for row in rows.itertuples(index=False):
        target = RESULT / "verification" / "real_oracles" / (row.window_id + "__" + row.arm + "__" + row.variant + ".json")
        if target.exists():
            saved = json.loads(target.read_text())
            assert saved["status"] == "passed"
        else:
            saved = verify_real_window(row.graph_path, target)
        result_rows.append(saved)
        print(json.dumps({"real_oracle": row.graph_path, "status": saved["status"], "pairs": saved["pairs"]}), flush=True)
    summary = {"status": "passed", "windows": len(result_rows), "pairs": sum(r["pairs"] for r in result_rows),
               "edges": sum(r["edge_count"] for r in result_rows), "occurrences": sum(r["occurrences"] for r in result_rows), "results": result_rows}
    write_json(RESULT / "verification" / "real_oracle_summary.json", summary)
    return summary


def verify_persisted_source_oracles():
    """Verify the same preselected windows' saved source joins and view edges."""
    rows = pd.read_csv(RESULT / "verification" / "real_oracle_manifest_12.tsv", sep="\t")
    receipts = []
    for row in rows.itertuples(index=False):
        source_dir = Path(row.graph_path).parent
        directory = RESULT / "diagnostics/windows" / row.window_id / row.arm / row.variant
        graph = json.loads(Path(row.graph_path).read_text())
        annotated = json.loads((directory / "edges.json").read_text())
        source_meta = json.loads((directory / "source_metadata.json").read_text())
        sources = {int(k): v for k, v in source_meta["sources"].items()}
        labels = np.load(source_dir / "parent_labels.npy", allow_pickle=False)
        patches = np.load(source_dir / "patch_labels.npy", allow_pickle=False)
        optical = np.load(directory / "source_labels.npy", allow_pickle=False)
        assert np.array_equal(optical >= 0, labels >= 0)
        assert set(np.unique(optical[optical >= 0])) == set(sources)
        original_edges = {edge["edge_key"]: edge for edge in graph["edges"]}
        edges = {edge["edge_key"]: edge for edge in annotated["edges"]}
        assert set(original_edges) == set(edges)
        x0, y0, _, _ = graph["box_px"]
        for key, edge in edges.items():
            assert {name: edge[name] for name in original_edges[key]} == original_edges[key]
            diag = edge["source_diagnostic"]
            assert diag["source_scope"] == source_meta["source_scope"]
            witness = json.loads(edge["witness_json"])
            if edge["relation"] == "P":
                points = [witness["endpoints_px"][:2], witness["endpoints_px"][2:]]
                for parent, (x, y) in zip((edge["a"], edge["b"]), points):
                    expected = set()
                    for yy in (y - 1, y):
                        for xx in (x - 1, x):
                            iy, ix = yy - y0, xx - x0
                            if 0 <= iy < labels.shape[0] and 0 <= ix < labels.shape[1] and labels[iy, ix] == parent:
                                expected.add((xx, yy, int(optical[iy, ix]), int(patches[iy, ix])))
                    got = {(p["square_x_px"], p["square_y_px"], p["source_id"], p["patch_index"])
                           for p in diag["representative_endpoint_support_squares"][str(parent)]}
                    assert got == expected and expected
                    assert {point[2] for point in expected} == set(diag["representative_source_ids"][str(parent)])
                assert len(diag["closest_family_sources"]) == len(witness["closest_families_px"])
                for parent in (edge["a"], edge["b"]):
                    family_sources = set().union(*(set(family["sources"][str(parent)]["source_ids"]) for family in diag["closest_family_sources"]))
                    assert family_sources == set(diag["all_closest_source_ids"][str(parent)])
                    assert set(diag["representative_source_ids"][str(parent)]) <= family_sources
                ablation = diag["without_global_singletons"]
                if row.variant == "original":
                    assert ablation["status"] == "measured"
                    distance = ablation["distance_sq_px"]
                    assert distance is None or distance >= edge["distance_sq"]
                    expected_relation = "empty_support" if distance is None else "P" if distance <= 224 ** 2 else "none"
                    assert expected_relation == ablation["relation"]
                    assert ablation["depends_on_singletons_for_P_existence"] == (expected_relation != "P")
                else:
                    assert ablation["status"] == "NA_no_global_K_component_identity"
            else:
                units = []
                for group in diag["contact_source_segments"]:
                    assert group["length_px"] == len(group["segments_px"])
                    for sx, sy, ex, ey in group["segments_px"]:
                        assert abs(ex - sx) + abs(ey - sy) == 1
                        if sx == ex:
                            squares = ((sx - 1, sy), (sx, sy))
                        else:
                            squares = ((sx, sy - 1), (sx, sy))
                        actual = {int(labels[y - y0, x - x0]): (int(optical[y - y0, x - x0]), int(patches[y - y0, x - x0]))
                                  for x, y in squares}
                        assert actual[edge["a"]] == (group["source_a"], group["patch_a"])
                        assert actual[edge["b"]] == (group["source_b"], group["patch_b"])
                        units.append((sx, sy, ex, ey))
                assert len(units) == len(set(units)) == edge["length_px"]
                assert tuple(diag["representative_contact_unit_px"]) == min(units)
        occurrences = pd.read_parquet(source_dir / "occurrences.parquet")
        triples = occurrences[occurrences.node_count == 3].set_index("occurrence_key")
        incidence = pd.read_parquet(directory / "motif_incident.parquet")
        assert set(incidence.occurrence_key) == set(triples.index)
        for occurrence in incidence.itertuples(index=False):
            production = triples.loc[occurrence.occurrence_key]
            incident = json.loads(occurrence.incident_json)
            allowed_keys = set(json.loads(production.edge_keys_json))
            assert len(incident["nodes"]) == 3
            for node in incident["nodes"]:
                parent = node["parent_region_id"]
                expected = {key for key in allowed_keys if parent in (edges[key]["a"], edges[key]["b"])}
                assert {entry["edge_key"] for entry in node["incident"]} == expected
                for entry in node["incident"]:
                    assert entry["representative_source_ids"] == edges[entry["edge_key"]]["source_diagnostic"]["representative_source_ids"][str(parent)]
                    if production.view == "contact_only":
                        assert entry["relation"] == "C"
                    elif production.view == "proximity_only":
                        assert entry["relation"] == "P"
        receipts.append({"window_id": row.window_id, "arm": row.arm, "variant": row.variant, "status": "passed",
                         "edges": len(edges), "triple_occurrences": len(incidence), "source_components": len(sources)})
    result = {"status": "passed", "windows": len(receipts), "edges": sum(r["edges"] for r in receipts),
              "triple_occurrences": sum(r["triple_occurrences"] for r in receipts), "results": receipts,
              "checks": "production geometry unchanged; exact closed-square endpoints; source/patch joins; contact unit segments; all-tie family joins; view-specific incident edges; singleton diagnostic status"}
    write_json(RESULT / "verification" / "source_oracle_summary.json", result)
    return result


def verify_geometry_patch_bounds():
    """Pure table audit of every fixed box and acquisition patch-grid phase."""
    tasks = pd.read_csv(MANIFEST / "inputs_24.tsv", sep="\t")
    windows = pd.read_csv(MANIFEST / "windows_36.tsv", sep="\t")
    rows = []
    for task in tasks.to_dict("records"):
        metadata = json.loads((Path(task["acquisition_dir"]) / "support_raster.json").read_text())
        origin = np.asarray(metadata["origin_um"], float) * 2
        assert np.array_equal(origin, origin.astype(np.int64))
        ox, oy = map(int, origin)
        assert metadata["pixel_size_um"] == [.5, .5]
        height, width = map(int, metadata["unpacked_shape"])
        assert height % 224 == width % 224 == 0
        patch = pd.read_parquet(task["parent_patch_mapping"], columns=["global_grid_row", "global_grid_column", "region_id"])
        assert not patch[["global_grid_row", "global_grid_column"]].duplicated().any()
        assert patch.global_grid_row.between(0, height // 224 - 1).all()
        assert patch.global_grid_column.between(0, width // 224 - 1).all()
        px0 = ox + patch.global_grid_column.to_numpy(np.int64) * 224
        py0 = oy + patch.global_grid_row.to_numpy(np.int64) * 224
        for window in windows[windows.patient_id == task["patient_id"]].to_dict("records"):
            x0, y0, x1, y1 = (int(window[key]) for key in ("x0_px", "y0_px", "x1_px", "y1_px"))
            assert (x1 - x0, y1 - y0) == (896, 896)
            first_col, last_col = (x0 - ox) // 224, (x1 - ox - 1) // 224
            first_row, last_row = (y0 - oy) // 224, (y1 - oy - 1) // 224
            # Infinite nominal grid count is conservative even outside image.
            nominal = (last_col - first_col + 1) * (last_row - first_row + 1)
            in_image_cols = max(0, min(width // 224 - 1, last_col) - max(0, first_col) + 1)
            in_image_rows = max(0, min(height // 224 - 1, last_row) - max(0, first_row) + 1)
            in_image = in_image_rows * in_image_cols
            hit = (px0 < x1) & (px0 + 224 > x0) & (py0 < y1) & (py0 + 224 > y0)
            qualified = int(hit.sum())
            path = RESULT / "windows" / window["window_id"] / task["arm"] / task["variant"] / "graph.json"
            graph = json.loads(path.read_text())
            positive = int(graph["intersecting_positive_D_patches"])
            parents = len(graph["nodes"])
            assert parents <= positive <= qualified <= in_image <= nominal <= 25
            rows.append({"window_id": window["window_id"], "task_id": task["task_id"], "patient_id": task["patient_id"],
                         "arm": task["arm"], "variant": task["variant"], "origin_x_px": ox, "origin_y_px": oy,
                         "x0_px": x0, "y0_px": y0, "x1_px": x1, "y1_px": y1,
                         "patch_size_px": 224, "window_size_px": 896,
                         "total_grid_patches_pos_area": nominal, "in_image_grid_patches_pos_area": in_image,
                         "qualified_parent_mapping_patches_pos_area": qualified,
                         "positive_D_patches": positive, "parent_count": parents,
                         "qualified_intersecting_patches_without_local_D": qualified - positive,
                         "all_counts_le_25": True, "exact_nonoverlap_grid_verified": True})
    assert len(rows) == 288
    frame = pd.DataFrame(rows)
    path = RESULT / "verification" / "geometry_patch_bound_288.tsv"
    frame.to_csv(path, sep="\t", index=False)
    result = {"status": "passed", "graphs": len(rows), "all_counts_le_25": True,
              "maximum_total_grid_patches_pos_area": int(frame.total_grid_patches_pos_area.max()),
              "maximum_qualified_parent_mapping_patches_pos_area": int(frame.qualified_parent_mapping_patches_pos_area.max()),
              "maximum_positive_D_patches": int(frame.positive_D_patches.max()), "maximum_parent_count": int(frame.parent_count.max()),
              "rows_with_qualified_intersecting_patch_but_no_local_D": int((frame.qualified_intersecting_patches_without_local_D > 0).sum()),
              "method": "exact half-open box intersection against unique nonoverlapping 224-pixel patch grid, frozen acquisition origin and parent patch mapping",
              "nominal_grid_count_includes_unqualified_or_outside_image_cells": True,
              "new_D_raster_reads": 0, "new_graphs_or_scientific_results": 0, "per_graph_counts": str(path)}
    write_json(path.with_suffix(".json"), result)
    return result
