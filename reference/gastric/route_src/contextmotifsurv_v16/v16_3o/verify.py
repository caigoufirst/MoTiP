"""Independent O audits of inputs, enumeration, spatial grouping and support.

Production arrays are read only.  The oracles use direct source-patch joins,
structural role invariants, ordinary graph traversal, and binary block unions;
they do not reuse production numeric enumeration, spatial CC or atom unions.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import ndimage

from . import common as c
from ..v16_3l_geometry import ParentSupport as LParentSupport
from ..v16_3k.verify import semantic_key as _source_semantic_key, brute_graphlets

VIEWS = ("contact_only", "proximity_only", "typed_union")
VERIFY = c.RESULT / "verification"
LRESULT = c.ROOT / "results/v16_3l_semantic_region_local_motif_v1"
CANONICAL_FIRST_RULE = "lexicographically first (a,b,c,view,relation_code,seed_i,seed_j) among all loci with window_count>1 in each WSI; no replacement based on size or outcome"


def semantic_key(ids, states, relations, view):
    return _source_semantic_key(ids, states, {p: r for p, r in relations.items() if r != "none"}, view)


def _load(path):
    return json.loads(Path(path).read_text())


def _save(name, result):
    c.write_json(VERIFY / name, {"UTC": c.now(), **result})
    return result


def _tasks():
    c.check_lock()
    return pd.read_csv(c.MANIFEST / "tasks_3.tsv", sep="\t", keep_default_na=False).to_dict("records")


def _directory(task):
    return c.RESULT / "configurations" / task["task_id"]


def _connection(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _type_semantic(record):
    payload = json.loads(record["canonical_json"])
    states = dict(enumerate(payload["states"]))
    rel = {tuple(pair): ("none", "C", "P")[code]
           for pair, code in zip(payload["pair_order"], payload["edge_codes"]) if code}
    result = semantic_key(tuple(states), states, rel, payload["view"])
    assert result is not None
    assert payload["shape"] == result[2]
    return result


def _numeric_semantic(code):
    # Direct inverse of the published on-disk representation, independent of
    # compact.decode_type / canonical_lookup / type_record.
    view, rest = divmod(int(code), 1_000_000)
    assert 0 <= view <= 2
    count = 3 if rest >= 300_000 else 2
    if count == 3:
        rest -= 300_000
    colors, relations = divmod(rest, 27)
    if count == 2:
        colors = [colors // 20, colors % 20]
        edgecodes = [relations]
    else:
        colors = [colors // 400, colors // 20 % 20, colors % 20]
        edgecodes = [relations // 9, relations // 3 % 3, relations % 3]
    assert all(0 <= s < 20 for s in colors)
    assert all(0 <= e <= 2 for e in edgecodes)
    states = dict(enumerate(colors))
    rel = {p: ("none", "C", "P")[e] for p, e in zip(itertools.combinations(states, 2), edgecodes) if e}
    return semantic_key(tuple(states), states, rel, VIEWS[view])


def _decoded_relations(row):
    ids = (int(row[0]), int(row[1])) + (() if int(row[2]) < 0 else (int(row[2]),))
    code, relations = int(row[4]), {}
    for pair in itertools.combinations(ids, 2):
        relations[pair] = ("none", "C", "P")[code % 3]
        code //= 3
    assert not code
    return ids, relations


def _independent_components(coordinates):
    unseen = set(coordinates)
    components = []
    while unseen:
        seed = min(unseen)
        unseen.remove(seed)
        component, queue = {seed}, [seed]
        while queue:
            i, j = queue.pop()
            for other in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if other in unseen:
                    unseen.remove(other)
                    component.add(other)
                    queue.append(other)
        components.append(component)
    return components


def freeze_independent_selection():
    target = c.MANIFEST / "independent_connectivity_selection.json"
    rule = {"rule": CANONICAL_FIRST_RULE, "fixed_in_agent_dispatch_before_selected_loci_inspected": True,
            "rule_file_written_after_graph_production_started": True,
            "unit": "each of the three registered baseline WSI", "absent": "NA, no replacement",
            "oracle": "448 by 448 binary support union blocks and positive-edge boundary DSU; never full WSI bbox"}
    if target.exists():
        assert _load(target) == rule
    else:
        c.write_json(target, rule)


def verify_fixtures():
    freeze_independent_selection()
    # These already independently validated the frozen L numeric geometry.
    # Rerunning just their small synthetic fixtures writes solely to O.
    from ..v16_3l_verify import synthetic_verification
    geometric = synthetic_verification(VERIFY / "geometry_synthetic.json")
    from .compact import iter_numeric_window, type_record, _window_locus_components
    type_to_semantic, semantic_to_type = {}, {}
    total = 0
    for colors in itertools.product((2, 14), repeat=3):
        states = dict(enumerate(colors))
        for codes in itertools.product(("none", "C", "P"), repeat=3):
            relations = dict(zip(itertools.combinations(states, 2), codes))
            expected = brute_graphlets(states, states, {p: r for p, r in relations.items() if r != "none"})
            blocks = list(iter_numeric_window(states, relations))
            array = np.concatenate(blocks) if blocks else np.empty((0, 8), np.int64)
            actual = {}
            for row in array:
                ids, observed_relations = _decoded_relations(row)
                sem = semantic_key(ids, states, observed_relations, VIEWS[int(row[3])])
                key = VIEWS[int(row[3])], ids
                assert key not in actual
                actual[key] = sem
                assert _numeric_semantic(row[5]) == sem
                record = type_record(int(row[5]), "independent_fixture_schema")
                assert _type_semantic(record) == sem
                assert type_to_semantic.setdefault(int(row[5]), sem) == sem
                assert semantic_to_type.setdefault(sem, int(row[5])) == int(row[5])
            assert actual == expected
            total += len(array)
    # Same view relation map joins, diagonal/disconnected windows split, and
    # an ignored P edge does not split a contact-only observation.
    coords = [(0, 0), (1, 0), (2, 1), (6, 6), (7, 6), (6, 7)]
    windows = [{"i": i, "j": j} for i, j in coords]
    rows = []
    for k in range(len(coords)):
        rows.append([0, 1, 2, 0, 4, 300000, k, 0])
    rows.append([0, 1, 2, 2, 22, 2300000, 0, 1])
    rows = np.asarray(rows, np.int64)
    ordered, labels, first, counts = _window_locus_components(rows, windows)
    actual = [{tuple(row[:5]) + tuple(coords[int(row[6])]) for row in ordered[labels == label]}
              for label in range(len(first))]
    expected = [{(0, 1, 2, 0, 4) + p for p in group} for group in _independent_components(coords)]
    expected.append({(0, 1, 2, 2, 22, 0, 0)})
    assert {frozenset(x) for x in actual} == {frozenset(x) for x in expected}
    # Two disconnected islands in one block, plus a joining pixel in the next
    # block, exercises binary support joining across parent and cell borders.
    blockmap = {(0, 0): np.array([[1, 1], [0, 1]], bool),
                (1, 0): np.array([[1, 0], [0, 0]], bool),
                (0, 1): np.array([[0, 1], [1, 0]], bool)}
    union = np.zeros((4, 4), bool)
    for (i, j), value in blockmap.items():
        union[j * 2:j * 2 + 2, i * 2:i * 2 + 2] = value
    expected_cc = ndimage.label(union)[1]
    result = _binary_block_components(((i, j, blockmap[i, j]) for i, j in sorted(blockmap, key=lambda p: (p[1], p[0]))))
    assert result["components"] == expected_cc and result["area_px"] == int(union.sum())
    return _save("independent_fixtures.json", {"status": "passed", "L_geometry_checks": geometric["check_count"],
        "all_colored_relation_inputs": 216, "numeric_observations": total,
        "distinct_numeric_types": len(type_to_semantic), "locus_partition_fixture": "passed",
        "binary_block_connectivity_fixture": result, "real_QOF": "not_measured"})


def verify_inputs():
    freeze_independent_selection()
    tasks = _tasks()
    assert len(tasks) == 3 and {t["patient_id"] for t in tasks} == set(c.PANEL)
    windows = pd.read_csv(c.MANIFEST / "windows_all.tsv", sep="\t")
    results = []
    for task in tasks:
        assert (task["variant"], task["arm"], task["role"], task["kind"]) == ("original", "G", "training", "baseline")
        assert task["dictionary_id"] == "v16_2i_full_P356_seed011"
        assert task["state_assignment_id"] == "patch_to_frozen_seed11_prototype_probe_v1"
        support = LParentSupport(task)
        frame = support.frame.set_index("patch_id", verify_integrity=True)
        prepared = pd.read_parquet(Path(task["prepared_dir"]) / "valid_patch_support.parquet").set_index("patch_id", verify_integrity=True)
        assigned = pd.read_parquet(task["assignment_path"]).set_index("patch_id", verify_integrity=True)
        assert set(frame.index) == set(prepared.index) == set(assigned.index)
        assigned, prepared = assigned.loc[frame.index], prepared.loc[frame.index]
        assert np.array_equal(frame.final_global_state, assigned.probe_state)
        for field in ("global_grid_row", "global_grid_column", "effective_support_pixels"):
            assert np.array_equal(frame[field], prepared[field])
        assert set(frame.patient_id) == {task["patient_id"]} and set(frame.wsi_id) == {task["wsi_id"]}
        assert int(prepared.effective_support_pixels.sum()) == int(task["support_pixels"])
        assert support.origin_px == (0, 0)
        independent_area = Counter()
        minx = miny = 10 ** 18
        maxx = maxy = -10 ** 18
        # No source-row/feature-row substitution: every patch is addressed by
        # its mapping's physical grid and joined by patch_id.
        for patch_id, row in frame.iterrows():
            rr, cc = int(row.global_grid_row), int(row.global_grid_column)
            pixels = support.support.patch(rr, cc)
            area = int(pixels.sum())
            assert area == int(prepared.loc[patch_id, "effective_support_pixels"])
            independent_area[int(row.region_id)] += area
            yy, xx = np.nonzero(pixels)
            if len(xx):
                minx, miny = min(minx, cc * 224 + int(xx.min())), min(miny, rr * 224 + int(yy.min()))
                maxx, maxy = max(maxx, cc * 224 + int(xx.max()) + 1), max(maxy, rr * 224 + int(yy.max()) + 1)
        regions = support.regions.set_index("region_id", verify_integrity=True)
        assert independent_area == {int(k): int(v) for k, v in regions.effective_support_pixels.items()}
        bbox = [minx, miny, maxx, maxy]
        assert bbox == json.loads(task["support_bbox_px_json"])
        # Strict positive overlap: -224+448*i < xmax and 672+448*i > xmin.
        imin, imax = (minx - 672) // 448 + 1, (maxx + 223) // 448
        jmin, jmax = (miny - 672) // 448 + 1, (maxy + 223) // 448
        expected = {(i, j) for i in range(imin, imax + 1) for j in range(jmin, jmax + 1)}
        actual = windows[windows.task_id == task["task_id"]]
        assert len(actual) == len(expected) == int(task["expected_windows"])
        assert not actual[["i", "j"]].duplicated().any()
        assert set(zip(actual.i, actual.j)) == expected
        for axis, index in (("x", "i"), ("y", "j")):
            assert np.array_equal(actual[axis + "0_px"], -224 + 448 * actual[index])
            assert np.array_equal(actual[axis + "1_px"], 672 + 448 * actual[index])
        results.append({"patient_id": task["patient_id"], "wsi_id": task["wsi_id"], "patches": len(frame),
                        "parents": len(regions), "support_area_px": sum(independent_area.values()),
                        "support_bbox_px": bbox, "windows": len(actual), "all_patch_exact_D_area_checked": True})
    assert sum(r["parents"] for r in results) == 3814
    assert sum(r["windows"] for r in results) == 14096
    return _save("independent_inputs.json", {"status": "passed", "results": results,
        "primary_key": "patch_id; physical raster grid independently checked", "no_upstream_recompute": True})


def _read_graph(conn, window_id):
    record = conn.execute("SELECT graph_json,status FROM windows WHERE window_id=?", (window_id,)).fetchone()
    assert record is not None and record["status"] == "complete"
    graph = json.loads(record["graph_json"])
    graph["nodes"] = {int(k): int(v) for k, v in graph["nodes"].items()}
    graph["states"] = {int(k): int(v) for k, v in graph["states"].items()}
    return graph


def _array(path):
    table = pq.read_table(path)
    columns = ("a", "b", "c", "view", "relation_code", "type_numeric", "window_ordinal", "observation_ordinal")
    return np.column_stack([table[k].to_numpy() for k in columns]).astype(np.int64, copy=False)


def verify_graph_catalogue(task_id):
    task = next(t for t in _tasks() if t["task_id"] == task_id)
    directory = _directory(task)
    out = directory / "compact"
    summary = _load(out / "complete.json")
    windows = pq.read_table(out / "windows.parquet").to_pylist()
    assert summary["status"] == "complete" and len(windows) == int(task["expected_windows"])
    types = {int(r["type_numeric"]): r for r in pq.read_table(out / "types.parquet").to_pylist()}
    semantics = {n: _type_semantic(record) for n, record in types.items()}
    assert len(semantics) == len(set(semantics.values()))
    for n, record in types.items():
        assert _numeric_semantic(n) == semantics[n]
        payload = json.loads(record["canonical_json"])
        assert payload["contract"] == c.RUN_ID and payload["graph_contract"] == "same_arm_parent_exact_D_C_P_v1"
        assert record["type_key"] == "type_" + hashlib.sha256(record["canonical_json"].encode()).hexdigest()
    n_loci = int(summary["loci"])
    identities = np.full((n_loci, 6), -1, np.int64)
    expected_counts = np.zeros(n_loci, np.int64)
    # Locus grouping/connectedness is independently traversed before checking
    # all observations against these complete relation identities.
    @lru_cache(maxsize=32)
    def refs(ordinal):
        return np.load(out / "window_locus_refs" / f"w{ordinal:07d}.npy", mmap_mode="r")
    canonical_first = None
    loci_seen = 0
    for shard in summary["locus_shards"]:
        for batch in pq.ParquetFile(shard["file"]).iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                lid = int(row["locus_id"])
                assert lid == loci_seen
                loci_seen += 1
                identities[lid] = [row[k] for k in ("a", "b", "c", "view", "relation_code", "type_numeric")]
                ordinals, occurrences = row["window_ordinals"], row["observation_ordinals"]
                assert len(ordinals) == len(occurrences) == row["window_count"] > 0
                assert len(set(ordinals)) == len(ordinals)
                coords = [(int(windows[w]["i"]), int(windows[w]["j"])) for w in ordinals]
                assert len(_independent_components(coords)) == 1
                assert min(coords) == (row["seed_i"], row["seed_j"])
                expected_counts[lid] = len(ordinals)
                for ordinal, occurrence in zip(ordinals, occurrences):
                    assert 0 <= ordinal < len(windows)
                    mapping = refs(ordinal)
                    assert 0 <= occurrence < len(mapping) and int(mapping[occurrence]) == lid
                if row["window_count"] > 1:
                    key = tuple(int(row[k]) for k in ("a", "b", "c", "view", "relation_code", "seed_i", "seed_j"))
                    if canonical_first is None or key < canonical_first[0]:
                        canonical_first = (key, lid)
    assert loci_seen == n_loci
    counts = np.zeros(n_loci, np.int64)
    type_counts, relation_counts = Counter(), Counter()
    total_nodes = total_pairs = 0
    prior_i, prior_column, current_column = None, {}, {}
    previous_j, previous_map = None, None
    conn = _connection(directory / "graph.sqlite")
    actual_windows = [dict(r) for r in conn.execute("SELECT window_id,i,j,x0,y0,x1,y1,status FROM windows ORDER BY i,j")]
    assert actual_windows == [{k: w[k] for k in actual_windows[0]} for w in windows]
    for ordinal, window in enumerate(windows):
        graph = _read_graph(conn, window["window_id"])
        assert graph["completeness"]["unknown_pairs"] == 0 and len(graph["nodes"]) <= 16
        assert graph["support_area_px"] == sum(graph["nodes"].values())
        assert graph["intersecting_positive_D_patches"] <= 16
        edges = {(int(e["a"]), int(e["b"])): e for e in graph["edges"]}
        pairs = dict(((r["a"], r["b"]), r["relation"]) for r in conn.execute("SELECT a,b,relation FROM pair_decisions WHERE window_id=?", (window["window_id"],)))
        assert set(pairs) == set(itertools.combinations(sorted(graph["nodes"]), 2))
        assert len(pairs) == graph["completeness"]["node_pairs"]
        assert all(rel == edges[p]["relation"] if p in edges else rel == "none" for p, rel in pairs.items())
        sql_nodes = dict(conn.execute("SELECT region_id,area_px FROM window_nodes WHERE window_id=?", (window["window_id"],)))
        assert sql_nodes == graph["nodes"]
        relation_counts.update(pairs.values())
        total_nodes += len(graph["nodes"])
        total_pairs += len(pairs)
        array = _array(out / "observations" / f"w{ordinal:07d}.parquet")
        mapping = refs(ordinal)
        assert len(array) == len(mapping) and len(array) <= 2040
        assert np.array_equal(array[:, 7], np.arange(len(array)))
        assert np.all(array[:, 6] == ordinal)
        assert np.all((mapping >= 0) & (mapping < n_loci))
        assert np.array_equal(array[:, :6], identities[mapping])
        counts += np.bincount(mapping, minlength=n_loci)
        observed, current_map = {}, {}
        for row, lid in zip(array, mapping):
            ids, rel = _decoded_relations(row)
            assert tuple(sorted(set(ids))) == ids and set(ids) <= set(graph["nodes"])
            view = VIEWS[int(row[3])]
            allowed = {"C"} if view == "contact_only" else {"P"} if view == "proximity_only" else {"C", "P"}
            assert rel == {p: pairs[p] if pairs[p] in allowed else "none" for p in itertools.combinations(ids, 2)}
            sem = semantic_key(ids, graph["states"], rel, view)
            assert sem is not None and sem == semantics[int(row[5])]
            key = (view, ids)
            assert key not in observed
            observed[key] = sem
            current_map[tuple(map(int, row[:5]))] = int(lid)
            type_counts[int(row[5])] += 1
        expected = brute_graphlets(graph["nodes"], graph["states"], edges)
        assert observed == expected, (window["window_id"], "independent_full_subset_completeness")
        i, j = window["i"], window["j"]
        if i != prior_i:
            prior_column = current_column if prior_i is not None and i == prior_i + 1 else {}
            current_column, previous_j, previous_map, prior_i = {}, None, None, i
        neighbors = [prior_column.get(j, {})]
        if previous_j is not None and j == previous_j + 1:
            neighbors.append(previous_map)
        for neighbor in neighbors:
            for group in current_map.keys() & neighbor.keys():
                assert current_map[group] == neighbor[group], "adjacent identical groups wrongly split into different loci"
        current_column[j] = current_map
        previous_j, previous_map = j, current_map
        if ordinal % 200 == 0:
            c.write_json(VERIFY / (task["patient_id"] + "_progress.json"), {"stage": "all_graph_observations_loci", "windows": ordinal + 1, "total": len(windows)})
    conn.close()
    assert np.array_equal(counts, expected_counts)
    assert int(counts.sum()) == int(summary["observations"])
    assert set(type_counts) == set(types)
    selected = {"rule": CANONICAL_FIRST_RULE, "locus_id": canonical_first[1], "canonical_tuple": canonical_first[0]} if canonical_first else {"rule": CANONICAL_FIRST_RULE, "status": "NA_no_cross_window_locus"}
    return _save(task["patient_id"] + "_catalogue.json", {"status": "passed", "task_id": task_id,
        "windows": len(windows), "parent_observations": total_nodes, "pairs": total_pairs,
        "relations": dict(relation_counts), "observations": int(counts.sum()), "loci": n_loci,
        "types": len(types), "independent_enumeration": "all graph node subsets in all three views",
        "locus_checks": "every observation belongs exactly once; full identities; four-neighbor connected and maximal",
        "fixed_connectivity_oracle": selected})


def verify_L_regression(task_id):
    task = next(t for t in _tasks() if t["task_id"] == task_id)
    directory = _directory(task)
    conn = _connection(directory / "graph.sqlite")
    windows = pq.read_table(directory / "compact/windows.parquet").to_pylist()
    ordinals = {w["window_id"]: k for k, w in enumerate(windows)}
    selected = pd.read_csv(c.MANIFEST / "regression_windows_36.tsv", sep="\t")
    selected = selected[selected.patient_id == task["patient_id"]]
    support = LParentSupport(task)
    counter, rows = Counter(), []
    types = {r["type_numeric"]: r for r in pq.read_table(directory / "compact/types.parquet").to_pylist()}
    for row in selected.to_dict("records"):
        old_dir = LRESULT / "windows" / row["window_id"] / "G/original"
        old = _load(old_dir / "graph.json")
        new = _read_graph(conn, row["window_id"])
        old["nodes"] = {int(k): int(v) for k, v in old["nodes"].items()}
        old["states"] = {int(k): int(v) for k, v in old["states"].items()}
        for field in ("nodes", "states", "box_px", "junctions", "completeness", "support_area_px"):
            assert old[field] == new[field], (row["window_id"], field)
        def clean_edges(graph):
            return [{k: json.loads(v) if k == "witness_json" else v for k, v in e.items() if k != "edge_key"} for e in graph["edges"]]
        assert clean_edges(old) == clean_edges(new), (row["window_id"], "exact_distance_all_witness_families")
        labels, patch_labels = support.read_window(new["box_px"])
        assert np.array_equal(labels, np.load(old_dir / "parent_labels.npy", allow_pickle=False))
        assert np.array_equal(patch_labels, np.load(old_dir / "patch_labels.npy", allow_pickle=False))
        saved = pd.read_parquet(old_dir / "occurrences.parquet")
        expected = {(r.view, tuple(json.loads(r.parent_ids_json))): (_type_semantic({"canonical_json": r.canonical_json}), int(r.footprint_area_px))
                    for r in saved.itertuples(index=False)}
        actual = {}
        array = _array(directory / "compact/observations" / f"w{ordinals[row['window_id']]:07d}.parquet")
        for record in array:
            ids, _ = _decoded_relations(record)
            area = int(np.count_nonzero(np.isin(labels, ids)))
            assert area == sum(new["nodes"][p] for p in ids)
            actual[(VIEWS[int(record[3])], ids)] = (_type_semantic(types[int(record[5])]), area)
        assert actual == expected
        counter.update({"windows": 1, "parent_observations": len(new["nodes"]), "C": new["completeness"]["C"], "P": new["completeness"]["P"],
                        "observations": len(array), "union_triads": int(np.count_nonzero((array[:, 3] == 2) & (array[:, 2] >= 0)))})
        rows.append({"window_id": row["window_id"], "status": "passed", "all_witnesses_equal": True, "exact_D_area_equal": True})
    conn.close()
    return _save(task["patient_id"] + "_L_regression.json", {"status": "passed", "counts": dict(counter), "rows": rows})


def _binary_block_components(blocks):
    """Independent binary union connectivity, bounded by one row of borders.

    Each block already selects the full union of all participating parents.
    This does not use production equal-parent fragments or their edge table.
    """
    parents = []
    count = area = 0
    previous_j, previous_i = None, None
    previous_bottom, current_bottom = {}, {}
    right = None
    def root(a):
        while parents[a] != a:
            parents[a] = parents[parents[a]]
            a = parents[a]
        return a
    def join(left, other):
        nonlocal count
        good = (left > 0) & (other > 0)
        for a, b in set(zip(map(int, left[good]), map(int, other[good]))):
            a, b = root(a - 1), root(b - 1)
            if a != b:
                parents[b] = a
                count -= 1
    blocks_seen = 0
    for i, j, mask in blocks:
        if j != previous_j:
            previous_bottom = current_bottom if previous_j is not None and j == previous_j + 1 else {}
            current_bottom, previous_i, right, previous_j = {}, None, None, j
        labels, n = ndimage.label(mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int8))
        offset = len(parents)
        parents.extend(range(offset, offset + n))
        labels = labels.astype(np.int64)
        labels[labels > 0] += offset
        count += n
        area += int(np.count_nonzero(mask))
        if previous_i is not None and i == previous_i + 1 and right is not None:
            join(right, labels[:, 0])
        if i in previous_bottom:
            join(previous_bottom[i], labels[0, :])
        right = labels[:, -1].copy()
        current_bottom[i] = labels[-1, :].copy()
        previous_i = i
        blocks_seen += 1
    return {"area_px": area, "components": count, "blocks": blocks_seen, "local_binary_components": len(parents)}


def verify_support(task_id):
    task = next(t for t in _tasks() if t["task_id"] == task_id)
    directory = _directory(task)
    out, compact = directory / "support", directory / "compact"
    summary = _load(out / "complete.json")
    compact_summary = _load(compact / "complete.json")
    atoms = pq.read_table(out / "atoms.parquet").to_pylist()
    atom_by_key = {(int(r["region_id"]), int(r["cell_i"]), int(r["cell_j"])): int(r["atom_id"]) for r in atoms}
    assert len(atom_by_key) == len(atoms)
    assert [r["atom_id"] for r in atoms] == list(range(len(atoms)))
    area = np.asarray([a["area_px"] for a in atoms], np.int64)
    assert np.all(area > 0) and int(area.sum()) == int(task["support_pixels"])
    windows = pq.read_table(compact / "windows.parquet").to_pylist()
    ordinal_by_ij = {(int(w["i"]), int(w["j"])): k for k, w in enumerate(windows)}
    assert all(w["status"] == "complete" for w in windows)
    for atom in atoms:
        assert atom["input_complete"]
        assert all((i, j) in ordinal_by_ij for i in (atom["cell_i"] - 1, atom["cell_i"])
                   for j in (atom["cell_j"] - 1, atom["cell_j"]))
    lo = np.load(out / "locus_atom_offsets.npy", mmap_mode="r")
    ao = np.load(out / "atom_locus_offsets.npy", mmap_mode="r")
    n_loci, n_links = int(compact_summary["loci"]), int(lo[-1])
    assert len(lo) == n_loci + 1 and len(ao) == len(atoms) + 1
    assert int(ao[-1]) == n_links and lo[0] == ao[0] == 0
    assert np.all(np.diff(lo) > 0) and np.all(np.diff(ao) >= 0)
    la = np.memmap(out / "locus_atoms.i32", mode="r", dtype=np.int32, shape=(n_links,)) if n_links else np.empty(0, np.int32)
    al = np.memmap(out / "atom_loci.i64", mode="r", dtype=np.int64, shape=(n_links,)) if n_links else np.empty(0, np.int64)
    footprint_area = np.load(out / "footprint_area_px.npy", mmap_mode="r")
    footprint_components = np.load(out / "footprint_components.npy", mmap_mode="r")
    footprint_bbox = np.load(out / "footprint_bbox_px.npy", mmap_mode="r")
    locus_types = np.load(out / "locus_type_numeric.npy", mmap_mode="r")
    assert len(footprint_area) == len(footprint_components) == len(locus_types) == n_loci
    forward_counts = np.zeros(len(atoms), np.int64)
    selected = _load(VERIFY / (task["patient_id"] + "_catalogue.json"))["fixed_connectivity_oracle"]
    fixed_locus = None
    # Re-derive every forward footprint from original window ordinals and
    # participating parent IDs; compare exact sets, area and bounding box.
    for shard in compact_summary["locus_shards"]:
        for batch in pq.ParquetFile(shard["file"]).iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                lid = int(row["locus_id"])
                ids = [int(row["a"]), int(row["b"])] + ([] if row["c"] < 0 else [int(row["c"])])
                expected = set()
                for ordinal in row["window_ordinals"]:
                    window = windows[ordinal]
                    for rid in ids:
                        for i in (window["i"], window["i"] + 1):
                            for j in (window["j"], window["j"] + 1):
                                atom_id = atom_by_key.get((rid, i, j))
                                if atom_id is not None:
                                    expected.add(atom_id)
                got = la[int(lo[lid]):int(lo[lid + 1])]
                assert np.array_equal(got, np.asarray(sorted(expected), np.int32))
                assert int(footprint_area[lid]) == int(area[got].sum())
                boxes = np.asarray([[atoms[k][field] for field in ("x0_px", "y0_px", "x1_px", "y1_px")] for k in got], np.int64)
                assert np.array_equal(footprint_bbox[lid], [boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])
                assert int(locus_types[lid]) == int(row["type_numeric"])
                forward_counts[got] += 1
                for aid in got:
                    reverse = al[int(ao[aid]):int(ao[aid + 1])]
                    position = np.searchsorted(reverse, lid)
                    assert position < len(reverse) and reverse[position] == lid
                if selected.get("locus_id") == lid:
                    fixed_locus = row
    assert np.array_equal(forward_counts, np.diff(ao))
    groups = {(view, order): Counter() for view in VIEWS for order in (2, 3)}
    type_counts = defaultdict(Counter)
    for atom in atoms:
        aid, weight = int(atom["atom_id"]), int(atom["area_px"])
        ids = al[int(ao[aid]):int(ao[aid + 1])]
        assert np.all(np.diff(ids) > 0)
        assert np.all((ids >= 0) & (ids < n_loci))
        multiplicity = Counter(map(int, locus_types[ids]))
        for typ, n in multiplicity.items():
            type_counts[typ]["union_area_px"] += weight
            type_counts[typ]["within_type_single_locus_area_px" if n == 1 else "same_type_multi_locus_area_px"] += weight
        for view_index, view in enumerate(VIEWS):
            for order in (2, 3):
                chosen = {typ: n for typ, n in multiplicity.items() if typ // 1_000_000 == view_index and
                          (3 if typ % 1_000_000 >= 300_000 else 2) == order}
                n = sum(chosen.values())
                pattern = "none" if n == 0 else "single" if n == 1 else "multi"
                groups[view, order][pattern] += weight
                if any(n > 1 for n in chosen.values()):
                    groups[view, order]["same_type_multiple_loci"] += weight
                if len(chosen) > 1:
                    groups[view, order]["different_type_conflict"] += weight
                for typ in chosen:
                    if pattern == "single":
                        type_counts[typ]["group_single_hit_area_px"] += weight
                    if len(chosen) > 1:
                        type_counts[typ]["different_type_conflict_area_px"] += weight
    for row in pq.read_table(out / "engineering_selection_summary.parquet").to_pylist():
        expected = groups[row["view"], row["node_count"]]
        for field in ("none", "single", "multi", "unknown", "same_type_multiple_loci", "different_type_conflict"):
            assert row[field] == expected[field], (row["view"], row["node_count"], field)
        assert sum(expected[k] for k in ("none", "single", "multi", "unknown")) == int(task["support_pixels"])
    for row in pq.read_table(out / "type_support_summary.parquet").to_pylist():
        expected = type_counts[row["type_numeric"]]
        for field in ("union_area_px", "group_single_hit_area_px", "within_type_single_locus_area_px",
                      "same_type_multi_locus_area_px", "different_type_conflict_area_px", "unknown_area_px"):
            assert row[field] == expected[field], (row["type_numeric"], field)
        assert expected["union_area_px"] <= int(task["support_pixels"])
    # Exact aggregate atoms must recover source areas for every whole parent.
    source_regions = pd.read_parquet(Path(task["parent_region_dir"]) / "regions.parquet")
    parent_areas = Counter()
    for atom in atoms:
        parent_areas[atom["region_id"]] += atom["area_px"]
    assert parent_areas == {int(r.region_id): int(r.effective_support_pixels) for r in source_regions.itertuples(index=False)}
    fragments = pq.read_table(out / "fragments.parquet").to_pylist()
    fragment_areas = Counter()
    fragment_counts = Counter()
    for f in fragments:
        fragment_areas[f["atom_id"]] += f["area_px"]
        fragment_counts[f["atom_id"]] += 1
    assert all(fragment_areas[a["atom_id"]] == a["area_px"] and fragment_counts[a["atom_id"]] == a["fragment_count"] for a in atoms)
    panel = _verify_panel_memberships(task, directory, atoms, atom_by_key, windows, ao, al, locus_types)
    physical = _verify_fixed_locus_union(task, directory, fixed_locus, selected, atoms, la, lo, footprint_area, footprint_components)
    return _save(task["patient_id"] + "_support.json", {"status": "passed", "task_id": task_id,
        "D_area_px": int(area.sum()), "atoms": len(atoms), "loci": n_loci, "exact_transpose_pairs": n_links,
        "all_forward_locus_atom_sets_independently_rederived": True,
        "all_type_support_unions_and_six_group_accounts": "passed",
        "panel_full_positive_D": panel, "fixed_cross_window_locus_union": physical,
        "primary_context": "not_frozen", "real_QOF": "not_measured"})


def _verify_panel_memberships(task, directory, atoms, atom_by_key, windows, ao, al, locus_types):
    from .compact_support import CompactMembershipQuery
    from .geometry_support import ParentSupport
    from .membership import selection_manifest
    support = ParentSupport(task)
    query = CompactMembershipQuery(directory / "graph.sqlite", directory / "compact", support, directory / "support")
    selection_rules = {(view, order): selection_manifest("independent_" + view + str(order),
                        rules=[{"view": view, "node_count": order}], wsi_id=task["wsi_id"])
                       for view in VIEWS for order in (2, 3)}
    empty = selection_manifest("independent_empty", wsi_id=task["wsi_id"])
    ordinal_by_ij = {(w["i"], w["j"]): k for k, w in enumerate(windows)}
    panel = pd.read_csv(c.MANIFEST / "regression_windows_36.tsv", sep="\t")
    panel = panel[panel.patient_id == task["patient_id"]]
    cells = set()
    for row in panel.itertuples(index=False):
        cells.update((i, j) for i in (row.i, row.i + 1) for j in (row.j, row.j + 1))
    @lru_cache(maxsize=48)
    def window_memberships(ordinal):
        array = _array(directory / "compact/observations" / f"w{ordinal:07d}.parquet")
        refs = np.load(directory / "compact/window_locus_refs" / f"w{ordinal:07d}.npy", mmap_mode="r")
        result = defaultdict(set)
        for row, lid in zip(array, refs):
            for rid in (row[0], row[1], row[2]):
                if rid >= 0:
                    result[int(rid)].add(int(lid))
        return result
    saved_groups = {(int(r["atom_id"]), r["view"], int(r["node_count"])): r
                    for r in pq.read_table(directory / "support/engineering_atom_groups.parquet").to_pylist()}
    totals = Counter()
    rows, receipts = [], []
    for i, j in sorted(cells):
        x0, y0 = -224 + 448 * i, -224 + 448 * j
        labels = support.read_window((x0, y0, x0 + 448, y0 + 448))[0]
        ids, numbers = np.unique(labels[labels >= 0], return_counts=True)
        for rid, weight in zip(ids, numbers):
            rid, weight = int(rid), int(weight)
            aid = atom_by_key[rid, i, j]
            atom = atoms[aid]
            assert atom["area_px"] == weight
            covering = [ordinal_by_ij[wi, wj] for wi in (i - 1, i) for wj in (j - 1, j)]
            expected = set().union(*(window_memberships(w).get(rid, set()) for w in covering))
            got = set(map(int, al[int(ao[aid]):int(ao[aid + 1])]))
            assert expected == got
            # A parent x cell class is membership-constant for every one of its
            # positive D squares. Its exact raster area proves full-D coverage;
            # point calls validate the physical-to-class API and half-open floor.
            y, x = map(int, np.argwhere(labels == rid)[0])
            xp, yp = x0 + x, y0 + y
            for dx, dy in ((0., 0.), (.125, .125), (.499999, .499999)):
                q = query.query_memberships(xp * .5 + dx, yp * .5 + dy)
                assert q["status"] == "complete" and q["region_id"] == rid
                assert {m["locus_id"] for m in q["memberships"]} == expected
                totals["physical_query_calls"] += 1
            assert query.query_selected_primary_host(xp * .5 + .125, yp * .5 + .125)["status"] == "primary_context_not_frozen"
            assert query.query_selected_primary_host(xp * .5 + .125, yp * .5 + .125, empty)["status"] == "unassigned"
            for vi, view in enumerate(VIEWS):
                for order in (2, 3):
                    chosen = [lid for lid in expected if int(locus_types[lid]) // 1_000_000 == vi and
                              (3 if int(locus_types[lid]) % 1_000_000 >= 300_000 else 2) == order]
                    pattern = "none" if not chosen else "single" if len(chosen) == 1 else "multi"
                    saved = saved_groups[aid, view, order]
                    assert saved["pattern"] == pattern and saved["locus_count"] == len(chosen) and saved["area_px"] == weight
                    type_counts = Counter(int(locus_types[lid]) for lid in chosen)
                    assert saved["type_count"] == len(type_counts)
                    assert dict(zip(saved["type_numeric"], saved["type_locus_counts"])) == type_counts
                    assert saved["same_type_multiple_loci"] == any(n > 1 for n in type_counts.values())
                    assert saved["different_type_conflict"] == (len(type_counts) > 1)
                    host = query.query_selected_primary_host(xp * .5 + .125, yp * .5 + .125, selection_rules[view, order])
                    assert host["status"] == {"none": "unassigned", "single": "assigned", "multi": "ambiguous"}[pattern]
                    assert {m["locus_id"] for m in host["memberships"]} == set(chosen)
                    totals["host_query_calls"] += 1
            rows.append({"cell_i": i, "cell_j": j, "parent_id": rid, "atom_id": aid,
                         "all_positive_D_squares": weight, "memberships": len(expected), "status": "passed"})
            totals["positive_D_squares"] += weight
            totals["parent_cell_classes"] += 1
        # Left and upper cell boundary points including arbitrary fractional
        # coordinates are checked against a direct one-square source lookup.
        for x, y in ((x0, y0), (x0 + 448, y0 + 224), (x0 + 224, y0 + 448)):
            for dx in (-.000001, 0., .000001):
                px, py = x * .5 + dx, y * .5 + .125
                gx, gy = math.floor(px * 2), math.floor(py * 2)
                actual_parent = int(support.read_global(gy, gy + 1, gx, gx + 1)[0, 0])
                got = query.query_memberships(px, py)
                assert got["status"] == ("invalid_support" if actual_parent < 0 else "complete")
                assert got["region_id"] == (None if actual_parent < 0 else actual_parent)
                totals["half_open_boundary_calls"] += 1
    for point in ((-.125, -.125), (-1000.125, 0.), (support.shape[1] * .5 + .125, support.shape[0] * .5 + .125)):
        assert query.query_memberships(*point)["status"] == "invalid_support"
        assert query.query_selected_primary_host(*point, empty)["status"] == "invalid_support"
        assert query.query_selected_primary_host(*point)["status"] == "invalid_support"
    pd.DataFrame(rows).to_csv(VERIFY / (task["patient_id"] + "_panel_parent_cell_oracle.tsv"), sep="\t", index=False)
    query.conn.close()
    return {"status": "passed", "fixed_positions": len(panel), "distinct_anchor_cells": len(cells),
            **dict(totals), "proof_scope": "all positive D squares in union of 12 fixed windows, compressed by exact parent x anchor cell; not point sampling alone"}


def _verify_fixed_locus_union(task, directory, locus, selected, atoms, la, lo, areas, components):
    if locus is None:
        assert selected.get("status") == "NA_no_cross_window_locus"
        return selected
    lid = int(locus["locus_id"])
    atom_ids = la[int(lo[lid]):int(lo[lid + 1])]
    by_cell = defaultdict(set)
    for aid in atom_ids:
        atom = atoms[aid]
        by_cell[atom["cell_i"], atom["cell_j"]].add(atom["region_id"])
    support = LParentSupport(task)
    def blocks():
        for i, j in sorted(by_cell, key=lambda p: (p[1], p[0])):
            x0, y0 = -224 + 448 * i, -224 + 448 * j
            labels = support.read_window((x0, y0, x0 + 448, y0 + 448))[0]
            yield i, j, np.isin(labels, sorted(by_cell[i, j]))
    result = _binary_block_components(blocks())
    assert result["area_px"] == int(areas[lid]) and result["components"] == int(components[lid])
    from .compact import CompactReader
    public = CompactReader(directory / "compact").get_locus(lid)
    return {"status": "passed", **selected, "locus_key": public["locus_key"], "window_count": locus["window_count"],
            **result, "oracle": "binary union per exact cell; scipy four-connectivity then direct positive boundary joins", "dense_full_bbox_allocated": False}


def verify_summary():
    inputs = _load(VERIFY / "independent_inputs.json")
    fixtures = _load(VERIFY / "independent_fixtures.json")
    assert inputs["status"] == fixtures["status"] == "passed"
    results, regression = [], Counter()
    for task in _tasks():
        patient = task["patient_id"]
        catalogue = _load(VERIFY / (patient + "_catalogue.json"))
        support = _load(VERIFY / (patient + "_support.json"))
        saved_regression = _load(VERIFY / (patient + "_L_regression.json"))
        assert catalogue["status"] == support["status"] == saved_regression["status"] == "passed"
        regression.update(saved_regression["counts"])
        results.append({"patient_id": patient, "catalogue": catalogue, "support": support})
    assert regression == {"windows": 36, "parent_observations": 124, "C": 113, "P": 72, "observations": 888, "union_triads": 289}
    extras = {}
    for name in ("independent_opportunities", "atlas_catalogue_delivery"):
        path = VERIFY / (name + ".json")
        if path.exists():
            extras[name] = _load(path)
            assert extras[name]["status"] == "passed"
    return _save("independent_complete.json", {"status": "passed", "inputs": inputs,
        "fixtures": fixtures, "L36_regression": dict(regression), "results": results,
        "additional_delivery_checks": extras, "old_namespaces_read_only": True,
        "no_upstream_or_K_runner": True, "real_QOF": "not_measured"})


def main(stage="fixtures", task_id=None):
    if stage == "fixtures":
        return verify_fixtures()
    if stage == "inputs":
        return verify_inputs()
    if stage == "catalogue":
        return verify_graph_catalogue(task_id)
    if stage == "regression":
        return verify_L_regression(task_id)
    if stage == "support":
        return verify_support(task_id)
    if stage == "summary":
        return verify_summary()
    if stage in ("opportunities", "delivery"):
        from .delivery_verify import opportunities, verify_delivery
        return opportunities() if stage == "opportunities" else verify_delivery()
    raise ValueError(stage)
