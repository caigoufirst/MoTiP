"""Induced typed graphlets and spatial loci for the registered V16-3O parent graph.

This module consumes *persisted complete windows*.  It does not construct edges,
select states, or pool relations between windows.  All coordinates in SQLite
are integer units of 0.5 micrometres.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sqlite3
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

CONTRACT = "v16_3o_fixed_baseline_motif_catalogue_v1"
VIEWS = ("contact_only", "proximity_only", "typed_union")
RELATION_CODES = {"none": 0, "C": 1, "P": 2}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _key(prefix, value):
    return prefix + hashlib.sha256(_json(value).encode()).hexdigest()


@lru_cache(maxsize=32768)
def _canonical_cached(states, edge_codes, view, state_schema):
    n = len(states)
    pairs = tuple(itertools.combinations(range(n), 2))
    rel = dict(zip(pairs, edge_codes))
    representations = []
    for order in itertools.permutations(range(n)):
        colors = tuple(states[i] for i in order)
        codes = tuple(rel[tuple(sorted((order[a], order[b])))] for a, b in pairs)
        representations.append((colors, codes))
    colors, codes = min(representations)
    degrees = [0] * n
    for (a, b), code in zip(pairs, codes):
        if code:
            degrees[a] += 1
            degrees[b] += 1
    edge_count = sum(bool(code) for code in codes)
    shape = "dyad" if n == 2 else "triangle" if edge_count == 3 else "open_path"
    roles = ["center" if degree == 2 else "endpoint" for degree in degrees] if shape == "open_path" else [shape + "_vertex"] * n
    payload = {
        "contract": CONTRACT,
        "graph_contract": "same_arm_parent_exact_D_C_P_v1",
        "window_contract": "448um_step224um_global_baseline_grid_v1",
        "state_schema": state_schema,
        "view": view,
        "node_count": n,
        "shape": shape,
        "states": list(colors),
        "roles": roles,
        "pair_order": [list(pair) for pair in pairs],
        "edge_codes": list(codes),
        "edge_code_dictionary": {"0": "none", "1": "C", "2": "P"},
        "induced_relative_to_view": True,
    }
    encoded = _json(payload)
    return ("type_" + hashlib.sha256(encoded.encode()).hexdigest(), shape, encoded)


def canonical_type(nodes, relations, view, state_schema="unspecified_state_assignment"):
    """Return a node-relabeling invariant type without renaming a state.

    ``nodes`` maps actual integer node IDs to fixed integer S labels. Relations
    maps sorted node pairs to C/P/none and must already describe the view.
    """
    if view not in VIEWS or len(nodes) not in (2, 3):
        raise ValueError("Expected one registered view and two or three nodes")
    ordered = sorted(nodes)
    allowed = {"C"} if view == "contact_only" else {"P"} if view == "proximity_only" else {"C", "P"}
    codes = []
    for a, b in itertools.combinations(ordered, 2):
        relation = relations.get((a, b), relations.get((b, a), "none"))
        if relation not in RELATION_CODES:
            raise ValueError("Unknown relations cannot define an induced graphlet")
        codes.append(RELATION_CODES[relation] if relation in allowed else 0)
    n = len(ordered)
    if sum(bool(code) for code in codes) < n - 1:
        raise ValueError("Graphlet must be connected in its specified view")
    key, shape, encoded = _canonical_cached(tuple(int(nodes[node]) for node in ordered), tuple(codes), view, str(state_schema))
    return {"type_key": key, "view": view, "node_count": n, "shape": shape, "canonical_json": encoded}


def iter_window_graphlets(nodes, relations, view, state_schema="unspecified_state_assignment"):
    """Yield every connected induced two/three-node set once in one view.

    Wedges enumerate triples without constructing all n-choose-3 sets: a path
    is emitted at its unique center and a triangle only at its smallest node.
    The entry point requires a complete relation map (absent means proven none).
    """
    if view not in VIEWS:
        raise ValueError(view)
    allowed = {"C"} if view == "contact_only" else {"P"} if view == "proximity_only" else {"C", "P"}
    adjacency = {node: set() for node in nodes}
    for (a, b), relation in relations.items():
        if a == b or a not in nodes or b not in nodes:
            raise ValueError("Edges must refer to distinct in-window nodes")
        if relation not in RELATION_CODES:
            raise ValueError("Cannot enumerate a window containing unknown relations")
        if relation in allowed:
            adjacency[a].add(b)
            adjacency[b].add(a)

    def emit(actual_nodes):
        actual_nodes = tuple(sorted(actual_nodes))
        view_relations = {}
        for a, b in itertools.combinations(actual_nodes, 2):
            relation = relations.get((a, b), relations.get((b, a), "none"))
            view_relations[(a, b)] = relation if relation in allowed else "none"
        type_record = canonical_type({node: nodes[node] for node in actual_nodes}, view_relations, view, state_schema)
        return {**type_record, "region_ids": actual_nodes,
                "relation_map": [[a, b, relation] for (a, b), relation in view_relations.items()]}

    for a in sorted(adjacency):
        for b in sorted(adjacency[a]):
            if a < b:
                yield emit((a, b))
    for center in sorted(adjacency):
        for a, b in itertools.combinations(sorted(adjacency[center]), 2):
            if b in adjacency[a] and center != min(a, b, center):
                continue
            yield emit((a, center, b))


def ensure_schema(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS motif_types(
      type_key TEXT PRIMARY KEY, view TEXT NOT NULL, node_count INTEGER NOT NULL,
      shape TEXT NOT NULL, canonical_json TEXT NOT NULL, observed INTEGER NOT NULL DEFAULT 1);
    CREATE TABLE IF NOT EXISTS window_graphlet_observations(
      observation_key TEXT PRIMARY KEY, window_id TEXT NOT NULL, view TEXT NOT NULL,
      type_key TEXT NOT NULL, node_count INTEGER NOT NULL, region_ids_json TEXT NOT NULL,
      relation_map_json TEXT NOT NULL, group_key TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS observations_group ON window_graphlet_observations(group_key,window_id);
    CREATE INDEX IF NOT EXISTS observations_window ON window_graphlet_observations(window_id);
    CREATE INDEX IF NOT EXISTS observations_type ON window_graphlet_observations(type_key);
    CREATE TABLE IF NOT EXISTS loci(
      locus_key TEXT PRIMARY KEY, type_key TEXT NOT NULL, view TEXT NOT NULL,
      node_count INTEGER NOT NULL, region_ids_json TEXT NOT NULL, relation_map_json TEXT NOT NULL,
      window_count INTEGER NOT NULL, observation_count INTEGER NOT NULL,
      footprint_status TEXT NOT NULL DEFAULT 'queryable_reference', footprint_area_px INTEGER,
      footprint_components INTEGER);
    CREATE INDEX IF NOT EXISTS loci_type ON loci(type_key);
    CREATE TABLE IF NOT EXISTS locus_windows(
      locus_key TEXT NOT NULL, window_id TEXT NOT NULL, PRIMARY KEY(locus_key,window_id));
    CREATE INDEX IF NOT EXISTS locus_windows_window ON locus_windows(window_id,locus_key);
    CREATE TABLE IF NOT EXISTS locus_observations(
      locus_key TEXT NOT NULL, observation_key TEXT NOT NULL, PRIMARY KEY(locus_key,observation_key));
    CREATE TABLE IF NOT EXISTS locus_regions(
      locus_key TEXT NOT NULL, region_id INTEGER NOT NULL, PRIMARY KEY(locus_key,region_id));
    CREATE INDEX IF NOT EXISTS locus_regions_region ON locus_regions(region_id,locus_key);
    CREATE TABLE IF NOT EXISTS motif_run_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    """)


def aggregate_loci(conn):
    """Aggregate observations by actual nodes/view-map and anchor four-neighbors.

    Memory is bounded by the observations of one actual region-set/map group.
    Adjacent windows with a changed relation ignored by a view stay together.
    """
    for table in ("locus_observations", "locus_windows", "locus_regions", "loci"):
        conn.execute("DELETE FROM " + table)
    query = """SELECT o.group_key,o.observation_key,o.window_id,o.type_key,o.view,
        o.node_count,o.region_ids_json,o.relation_map_json,w.i,w.j
        FROM window_graphlet_observations o JOIN windows w USING(window_id)
        ORDER BY o.group_key,w.i,w.j"""
    locus_count = 0
    cursor = conn.execute(query)
    for group_key, group in itertools.groupby(cursor, key=lambda row: row[0]):
        rows = list(group)
        by_anchor = {(row[8], row[9]): row for row in rows}
        if len(by_anchor) != len(rows):
            raise ValueError("Duplicate graphlet observation at one physical anchor")
        unseen = set(by_anchor)
        while unseen:
            seed = min(unseen)
            unseen.remove(seed)
            stack, component = [seed], []
            while stack:
                anchor = stack.pop()
                component.append(by_anchor[anchor])
                i, j = anchor
                for other in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if other in unseen:
                        unseen.remove(other)
                        stack.append(other)
            row = component[0]
            locus_key = _key("locus_", [CONTRACT, group_key, seed])
            conn.execute("INSERT INTO loci(locus_key,type_key,view,node_count,region_ids_json,relation_map_json,window_count,observation_count) VALUES(?,?,?,?,?,?,?,?)",
                         (locus_key, row[3], row[4], row[5], row[6], row[7], len(component), len(component)))
            conn.executemany("INSERT INTO locus_windows VALUES(?,?)", [(locus_key, item[2]) for item in component])
            conn.executemany("INSERT INTO locus_observations VALUES(?,?)", [(locus_key, item[1]) for item in component])
            conn.executemany("INSERT INTO locus_regions VALUES(?,?)", [(locus_key, node) for node in json.loads(row[6])])
            locus_count += 1
        if locus_count % 1000 == 0:
            conn.commit()
    conn.commit()
    return locus_count


def enumerate_database(db_path, task_meta):
    """Enumerate a persisted graph database, then create traceable locus tables.

    Safe re-entry removes only this module's derived tables and reproduces stable
    IDs. Incomplete windows are preserved in the graph and never treated as zero.
    """
    conn = sqlite3.connect(str(db_path), timeout=120)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA temp_store=FILE")
    ensure_schema(conn)
    for table in ("locus_observations", "locus_windows", "locus_regions", "loci", "window_graphlet_observations", "motif_types"):
        conn.execute("DELETE FROM " + table)
    task_key = str(task_meta.get("task_id", task_meta.get("task_key", Path(db_path).parent.name)))
    arm = str(task_meta.get("arm", "unspecified_arm"))
    state_schema = str(task_meta.get("state_schema", arm + ":frozen_seed11_dictionary:existing_assignment"))
    region_keys = {row[0]: row[1] for row in conn.execute("SELECT region_id,region_key FROM regions")}
    summaries = {view: {"observations": 0, "dyads": 0, "open_paths": 0, "triangles": 0} for view in VIEWS}
    window_count = 0
    unknown_windows = conn.execute("SELECT COUNT(*) FROM windows WHERE status!='complete' OR status IS NULL").fetchone()[0]
    windows = conn.execute("SELECT window_id,i,j FROM windows WHERE status='complete' ORDER BY i,j").fetchall()
    conn.commit()  # The complete input graph exists on disk before any enumeration.
    seen_types = set()
    pending = []
    for window_id, _, _ in windows:
        nodes = dict(conn.execute("SELECT r.region_id,r.state FROM window_nodes n JOIN regions r USING(region_id) WHERE n.window_id=? AND n.area_px>0", (window_id,)))
        relations = {(a, b): relation for a, b, relation in conn.execute("SELECT a,b,relation FROM edges WHERE window_id=?", (window_id,))}
        if any(relation not in ("C", "P", "none") for relation in relations.values()):
            raise ValueError("A supposedly complete graph contains unknown edges")
        for view in VIEWS:
            for item in iter_window_graphlets(nodes, relations, view, state_schema):
                type_key = item["type_key"]
                if type_key not in seen_types:
                    conn.execute("INSERT OR IGNORE INTO motif_types VALUES(?,?,?,?,?,1)", (type_key, view, item["node_count"], item["shape"], item["canonical_json"]))
                    seen_types.add(type_key)
                actual_keys = [region_keys[node] for node in item["region_ids"]]
                actual_map = [[region_keys[a], region_keys[b], relation] for a, b, relation in item["relation_map"]]
                group_key = _key("group_", [CONTRACT, task_key, arm, view, actual_keys, actual_map])
                observation_key = _key("observation_", [group_key, window_id])
                pending.append((observation_key, window_id, view, type_key, item["node_count"], _json(item["region_ids"]), _json(item["relation_map"]), group_key))
                summaries[view]["observations"] += 1
                summaries[view][{"dyad": "dyads", "open_path": "open_paths", "triangle": "triangles"}[item["shape"]]] += 1
                if len(pending) >= 2000:
                    conn.executemany("INSERT INTO window_graphlet_observations VALUES(?,?,?,?,?,?,?,?)", pending)
                    pending.clear()
        if pending:
            conn.executemany("INSERT INTO window_graphlet_observations VALUES(?,?,?,?,?,?,?,?)", pending)
            pending.clear()
        window_count += 1
        if window_count % 100 == 0:
            conn.commit()
    conn.commit()
    locus_count = aggregate_loci(conn)
    result = {"contract": CONTRACT, "task_id": task_key, "state_schema": state_schema,
              "complete_windows_enumerated": window_count, "incomplete_windows_not_enumerated": unknown_windows,
              "types_observed": len(seen_types), "loci": locus_count, "views": summaries,
              "Q": "not_measured", "primary_context_status": "primary_context_not_frozen"}
    conn.execute("INSERT OR REPLACE INTO motif_run_metadata VALUES('enumeration',?)", (_json(result),))
    conn.commit()
    conn.close()
    return result


def iter_theoretical_types(states, state_schema, forbid_same_state_contact=True):
    """Yield encodable types separately from observed types, without S selection.

    A true positive-length same-S contact cannot join distinct global 4-connected
    regions; optional filtering records this physical constraint, not prevalence.
    No type produced here asserts a measured observation or positive footprint.
    """
    seen = set()
    for view in VIEWS:
        allowed = (0, 1) if view == "contact_only" else (0, 2) if view == "proximity_only" else (0, 1, 2)
        for n in (2, 3):
            pairs = tuple(itertools.combinations(range(n), 2))
            for codes in itertools.product(allowed, repeat=len(pairs)):
                if sum(bool(code) for code in codes) < n - 1:
                    continue
                for colors in itertools.product(tuple(states), repeat=n):
                    if forbid_same_state_contact and any(code == 1 and colors[a] == colors[b] for (a, b), code in zip(pairs, codes)):
                        continue
                    type_key, shape, canonical_json = _canonical_cached(tuple(colors), tuple(codes), view, str(state_schema))
                    if type_key in seen:
                        continue
                    seen.add(type_key)
                    yield {"type_key": type_key, "view": view, "node_count": n, "shape": shape,
                           "canonical_json": canonical_json, "observed": False,
                           "status": "theoretically_encodable_not_asserted_observed"}
