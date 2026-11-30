"""Registered O baseline parent graphs; independent of every historical runner.

The exact geometry is L's frozen ParentSupport/build_window implementation.
Each graph is committed in its own SQLite transaction before downstream
enumeration; task merging requires all manifest windows, including empty ones.
"""
from __future__ import annotations

import itertools
import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c
from .motifs import CONTRACT, _json, _key

GRAPH_CONTRACT = "same_arm_parent_exact_D_C_P_v1"
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS regions(
 region_id INTEGER PRIMARY KEY,region_key TEXT UNIQUE NOT NULL,state INTEGER NOT NULL,area_px INTEGER);
CREATE TABLE IF NOT EXISTS windows(
 window_id TEXT PRIMARY KEY,i INTEGER NOT NULL,j INTEGER NOT NULL,
 x0 INTEGER NOT NULL,y0 INTEGER NOT NULL,x1 INTEGER NOT NULL,y1 INTEGER NOT NULL,
 status TEXT NOT NULL,graph_json TEXT,UNIQUE(i,j));
CREATE TABLE IF NOT EXISTS window_nodes(
 window_id TEXT NOT NULL,region_id INTEGER NOT NULL,area_px INTEGER NOT NULL,
 PRIMARY KEY(window_id,region_id));
CREATE TABLE IF NOT EXISTS edges(
 window_id TEXT NOT NULL,a INTEGER NOT NULL,b INTEGER NOT NULL,relation TEXT NOT NULL,
 length_px INTEGER,distance_sq INTEGER,witness_json TEXT NOT NULL,edge_key TEXT NOT NULL,
 PRIMARY KEY(window_id,a,b));
CREATE TABLE IF NOT EXISTS pair_decisions(
 window_id TEXT NOT NULL,a INTEGER NOT NULL,b INTEGER NOT NULL,relation TEXT NOT NULL,
 decision TEXT NOT NULL,PRIMARY KEY(window_id,a,b));
CREATE TABLE IF NOT EXISTS junction_events(
 junction_key TEXT PRIMARY KEY,x_px INTEGER,y_px INTEGER,region_ids_json TEXT);
CREATE TABLE IF NOT EXISTS junction_windows(
 junction_key TEXT,window_id TEXT,PRIMARY KEY(junction_key,window_id));
CREATE TABLE IF NOT EXISTS graph_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
"""


def task_directory(task_id):
    return c.RESULT / "configurations" / str(task_id)


def registered_inputs(task_id=None):
    c.check_lock()
    tasks = pd.read_csv(c.MANIFEST / "tasks_3.tsv", sep="\t", keep_default_na=False)
    windows = pd.read_csv(c.MANIFEST / "windows_all.tsv", sep="\t", keep_default_na=False)
    if task_id is None:
        return tasks, windows
    found = tasks[tasks.task_id.eq(task_id)]
    if len(found) != 1:
        raise ValueError("Task must occur exactly once in the registered three baselines")
    task = found.iloc[0].to_dict()
    selected = windows[windows.task_id.eq(task_id)].sort_values(["i", "j"])
    if not len(selected) or selected.window_id.duplicated().any():
        raise ValueError("The canonical task window manifest is missing or duplicated")
    return task, selected.to_dict("records")


def _connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=120)
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA temp_store=FILE")
    con.executescript(SCHEMA_SQL)
    return con


def _regions(support, task):
    regions = []
    for row in support.regions.to_dict("records"):
        rid = int(row["region_id"])
        # Input registration independently verifies exact D areas; no area is
        # used to remove a parent or alter its identity.
        area = row.get("effective_support_pixels", row.get("D_area_px", row.get("area_px", row.get("support_pixels"))))
        if area is None:
            raise ValueError("Complete frozen parent table lacks its exact D support area")
        regions.append((rid, _key("parent_", [CONTRACT, task["task_id"], rid]),
                        support.states[rid], int(area)))
    return regions


def build_graph(task, window, support):
    """Build a complete registered window without enumerating observations."""
    from ..v16_3l_geometry import build_window
    box = tuple(int(window[name]) for name in ("x0_px", "y0_px", "x1_px", "y1_px"))
    labels, patches = support.read_window(box)
    positive_patches = len(np.unique(patches[patches >= 0]))
    positive_parents = len(np.unique(labels[labels >= 0]))
    if positive_patches > 16 or positive_parents > 16:
        raise ValueError("O baseline coordinates violate the exact sixteen patch/parent upper bound")
    if labels.shape != (896, 896):
        raise ValueError("O window is not the frozen 448 um square")
    graph = build_window(labels, support.states, box)
    complete = graph["completeness"]
    if complete["status"] != "complete" or complete["unknown_pairs"]:
        raise ValueError("No unknown relation may be published as a complete O graph")
    if complete["node_pairs"] != math.comb(len(graph["nodes"]), 2):
        raise AssertionError("Parent pair completeness failed")
    graph.update({"contract": CONTRACT, "graph_contract": GRAPH_CONTRACT,
                  "task_id": str(task["task_id"]), "window_id": str(window["window_id"]),
                  "patient_id": str(task["patient_id"]), "wsi_id": str(task["wsi_id"]),
                  "arm": str(task["arm"]), "variant": str(task["variant"]),
                  "dictionary_id": str(task["dictionary_id"]),
                  "state_assignment_id": str(task["state_assignment_id"]),
                  "state_schema": str(task["dictionary_id"]) + "|" + str(task["state_assignment_id"]),
                  "i": int(window["i"]), "j": int(window["j"]),
                  "node_keys": {r: _key("parent_", [CONTRACT, task["task_id"], r]) for r in graph["nodes"]},
                  "support_area_px": int(np.count_nonzero(labels >= 0)),
                  "intersecting_positive_D_patches": positive_patches,
                  "all_subset_upper_bound": 3 * (math.comb(positive_parents, 2) + math.comb(positive_parents, 3)),
                  "support_ref": {"acquisition_dir": str(task["acquisition_dir"]),
                                  "parent_patch_mapping": str(task["parent_patch_mapping"]),
                                  "box_px": list(box), "materialized_repeated_raster": False}})
    for edge in graph["edges"]:
        edge["edge_key"] = _key("edge_", [CONTRACT, task["task_id"], window["window_id"], edge["a"], edge["b"]])
    if sum(graph["nodes"].values()) != graph["support_area_px"]:
        raise AssertionError("Complete graph node support does not conserve window D")
    return graph


def persist_graph(con, task, graph):
    """The complete graph, all pair decisions and witnesses commit together."""
    wid = graph["window_id"]
    relations = {(e["a"], e["b"]): e["relation"] for e in graph["edges"]}
    with con:
        for table in ("window_nodes", "edges", "pair_decisions", "junction_windows"):
            con.execute("DELETE FROM " + table + " WHERE window_id=?", (wid,))
        con.executemany("INSERT INTO window_nodes VALUES(?,?,?)", [(wid, int(r), int(area)) for r, area in graph["nodes"].items()])
        con.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)",
                        [(wid, e["a"], e["b"], e["relation"], e["length_px"], e["distance_sq"], e["witness_json"], e["edge_key"]) for e in graph["edges"]])
        con.executemany("INSERT INTO pair_decisions VALUES(?,?,?,?,?)",
                        [(wid, a, b, relations.get((a, b), "none"),
                          "positive_D_contact" if relations.get((a, b)) == "C" else
                          "no_contact_exact_closed_D_distance_le_112um" if relations.get((a, b)) == "P" else
                          "no_contact_complete_bbox_or_exact_distance_exclusion_gt_112um")
                         for a, b in itertools.combinations(sorted(graph["nodes"]), 2)])
        for event in graph["junctions"]:
            key = _key("junction_", [CONTRACT, task["task_id"], event["x_px"], event["y_px"], list(event["region_ids"])])
            con.execute("INSERT OR IGNORE INTO junction_events VALUES(?,?,?,?)",
                        (key, event["x_px"], event["y_px"], _json(event["region_ids"])))
            con.execute("INSERT OR IGNORE INTO junction_windows VALUES(?,?)", (key, wid))
        con.execute("UPDATE windows SET status='complete',graph_json=? WHERE window_id=?", (_json(graph), wid))


def graph_shard(task_id, shard_index, shard_count=8):
    from ..v16_3l_geometry import ParentSupport
    task, all_windows = registered_inputs(task_id)
    windows = all_windows[shard_index::shard_count]
    out = task_directory(task_id) / "graph_shards" / f"s{shard_index:03d}"
    receipt = out / "complete.json"
    if receipt.exists():
        result = c.read_json(receipt)
        if result["expected_windows"] != len(windows) or result["shard_count"] != shard_count:
            raise ValueError("Existing checkpoint has a different graph partition")
        return result
    started = time.monotonic()
    support = ParentSupport(task)
    con = _connect(out / "graph.sqlite")
    with con:
        con.executemany("INSERT OR IGNORE INTO regions VALUES(?,?,?,?)", _regions(support, task))
        con.executemany("INSERT OR IGNORE INTO windows VALUES(?,?,?,?,?,?,?,?,?)",
                        [(w["window_id"], int(w["i"]), int(w["j"]), int(w["x0_px"]), int(w["y0_px"]), int(w["x1_px"]), int(w["y1_px"]), "unknown", None) for w in windows])
    for ordinal, window in enumerate(windows):
        if con.execute("SELECT status FROM windows WHERE window_id=?", (window["window_id"],)).fetchone()[0] == "complete":
            continue
        try:
            graph = build_graph(task, window, support)
            persist_graph(con, task, graph)
        except BaseException as exc:
            with con:
                con.execute("UPDATE windows SET status='failed' WHERE window_id=?", (window["window_id"],))
            c.write_json(out / "failure.json", {"window_id": window["window_id"], "error": repr(exc), "UTC": c.now()})
            raise
        if ordinal % 25 == 0:
            c.write_json(out / "progress.json", {"task_id": task_id, "shard_index": shard_index,
                         "processed_shard_ordinal": ordinal + 1, "expected_windows": len(windows),
                         "wall_seconds": time.monotonic() - started, "UTC": c.now()})
    counts = dict(con.execute("SELECT status,COUNT(*) FROM windows GROUP BY status"))
    if counts != {"complete": len(windows)}:
        raise AssertionError("Graph shard completion excludes missing/failed windows")
    con.close()
    result = {"status": "complete", "task_id": task_id, "shard_index": shard_index,
              "shard_count": shard_count, "expected_windows": len(windows),
              "graph": str(out / "graph.sqlite"), "wall_seconds": time.monotonic() - started, "UTC": c.now()}
    c.write_json(receipt, result)
    return result


def merge_graph(task_id, shard_count=8):
    task, windows = registered_inputs(task_id)
    out = task_directory(task_id)
    receipt = out / "graph_complete.json"
    if receipt.exists():
        return c.read_json(receipt)
    destination = out / "graph.sqlite"
    pending = out / "graph.pending.sqlite"
    if pending.exists():
        pending.unlink()  # Only incomplete O merge output; complete shard checkpoints stay.
    con = _connect(pending)
    with con:
        for shard_index in range(shard_count):
            shard_dir = out / "graph_shards" / f"s{shard_index:03d}"
            shard = c.read_json(shard_dir / "complete.json")
            if shard["status"] != "complete" or shard["shard_count"] != shard_count:
                raise ValueError("Cannot merge missing or incompatible complete graph shards")
            source = sqlite3.connect(f"file:{shard_dir / 'graph.sqlite'}?mode=ro", uri=True)
            try:
                for table in ("regions", "windows", "window_nodes", "edges", "pair_decisions", "junction_events", "junction_windows"):
                    width = len(source.execute("PRAGMA table_info(" + table + ")").fetchall())
                    insert = "INSERT OR IGNORE" if table in ("regions", "junction_events") else "INSERT"
                    cursor = source.execute("SELECT * FROM " + table)
                    while batch := cursor.fetchmany(1000):
                        con.executemany(insert + " INTO " + table + " VALUES(" + ",".join("?" for _ in range(width)) + ")", batch)
            finally:
                source.close()
        actual = con.execute("SELECT window_id FROM windows WHERE status='complete' ORDER BY i,j").fetchall()
        if [r[0] for r in actual] != [w["window_id"] for w in windows]:
            raise AssertionError("Merged complete windows do not equal the frozen canonical range")
        contract = {"contract": CONTRACT, "graph_contract": GRAPH_CONTRACT,
                    "task": task, "expected_windows": len(windows), "max_nodes": 16,
                    "distance_threshold_um": 112, "pixel_um": .5,
                    "geometry_source": "v16_3l_geometry.ParentSupport/build_window unchanged numerical rules"}
        con.execute("INSERT OR REPLACE INTO graph_metadata VALUES('contract',?)", (_json(contract),))
    rows = []
    for wid, encoded in con.execute("SELECT window_id,graph_json FROM windows ORDER BY i,j"):
        graph = json.loads(encoded)
        rows.append({"task_id": task_id, "window_id": wid, "status": "complete",
                     "i": graph["i"], "j": graph["j"], "parent_nodes": len(graph["nodes"]),
                     "node_pairs": graph["completeness"]["node_pairs"],
                     "C": graph["completeness"]["C"], "P": graph["completeness"]["P"],
                     "none": graph["completeness"]["bbox_excluded"] + graph["completeness"]["exact_distance_excluded"],
                     "D_area_px": graph["support_area_px"], "junctions": len(graph["junctions"]),
                     "all_subset_upper_bound": graph["all_subset_upper_bound"]})
    ledger = pd.DataFrame(rows)
    pair_count = con.execute("SELECT COUNT(*) FROM pair_decisions").fetchone()[0]
    if pair_count != int(ledger.node_pairs.sum()):
        raise AssertionError("Merged pair decisions are incomplete")
    result = {"status": "complete", "contract": CONTRACT, "graph_contract": GRAPH_CONTRACT,
              "task_id": task_id, "expected_windows": len(windows), "complete_windows": len(rows),
              "parent_count": con.execute("SELECT COUNT(*) FROM regions").fetchone()[0],
              "parent_node_observations": int(ledger.parent_nodes.sum()),
              "C": int(ledger.C.sum()), "P": int(ledger.P.sum()), "none": int(ledger.none.sum()),
              "pair_decisions": pair_count, "junction_window_observations": int(ledger.junctions.sum()),
              "junction_events": con.execute("SELECT COUNT(*) FROM junction_events").fetchone()[0],
              "empty_D_windows": int(ledger.D_area_px.eq(0).sum()),
              "single_parent_windows": int(ledger.parent_nodes.eq(1).sum()),
              "no_edge_windows": int((ledger.C + ledger.P).eq(0).sum()),
              "max_parent_nodes": int(ledger.parent_nodes.max()),
              "exact_observation_upper_bound": int(ledger.all_subset_upper_bound.sum()),
              "unknown_windows": 0, "graph": str(destination), "UTC": c.now()}
    con.execute("INSERT OR REPLACE INTO graph_metadata VALUES('completion',?)", (_json(result),))
    con.commit()
    con.close()
    ledger.to_parquet(out / "window_graph_ledger.parquet", index=False)
    pending.replace(destination)
    c.write_json(receipt, result)
    return result


def enumerate_task(task_id):
    from .compact import enumerate_compact
    task, windows = registered_inputs(task_id)
    out = task_directory(task_id)
    graph = c.read_json(out / "graph_complete.json")
    if graph["complete_windows"] != len(windows) or graph["unknown_windows"]:
        raise ValueError("Full task graph completion is required before O enumeration")
    return enumerate_compact(out / "graph.sqlite", task, out / "compact")


def driver(stage="all", workers=8, shard_count=8):
    from . import runtime
    tasks, _ = registered_inputs()
    task_ids = tasks.task_id.tolist()
    if stage in ("graphs", "all"):
        jobs = []
        for task_id in task_ids:
            for shard in range(shard_count):
                name = f"graph/{task_id}/s{shard:03d}"
                code = ("from contextmotifsurv_v16.v16_3o.runtime import execute\n"
                        "from contextmotifsurv_v16.v16_3o.graph_runner import graph_shard\n"
                        f"execute({name!r},lambda:graph_shard({task_id!r},{shard},{shard_count}))")
                jobs.append((name, code))
        receipts = runtime.pool(jobs, workers=workers)
        if any(row["returncode"] for row in receipts):
            raise RuntimeError("O graph attempt failed; complete checkpoints retained for same-configuration recovery")
        graph_summaries = [merge_graph(task_id, shard_count) for task_id in task_ids]
        c.write_json(c.RESULT / "graphs_complete.json", {"status": "complete", "tasks": graph_summaries,
                     "complete_windows": sum(row["complete_windows"] for row in graph_summaries), "UTC": c.now()})
    if stage in ("catalogue", "all"):
        jobs = []
        for task_id in task_ids:
            name = "catalogue/" + task_id
            code = ("from contextmotifsurv_v16.v16_3o.runtime import execute\n"
                    "from contextmotifsurv_v16.v16_3o.graph_runner import enumerate_task\n"
                    f"execute({name!r},lambda:enumerate_task({task_id!r}))")
            jobs.append((name, code))
        receipts = runtime.pool(jobs, workers=min(workers, 3))
        if any(row["returncode"] for row in receipts):
            raise RuntimeError("O catalogue attempt failed; complete checkpoints retained for same-configuration recovery")
        summaries = [c.read_json(task_directory(task_id) / "compact" / "complete.json") for task_id in task_ids]
        c.write_json(c.RESULT / "catalogues_complete.json", {"status": "complete", "tasks": summaries,
                     "windows": sum(row["windows"] for row in summaries),
                     "observations": sum(row["observations"] for row in summaries),
                     "loci": sum(row["loci"] for row in summaries), "UTC": c.now()})
    return {"status": "complete", "stage": stage, "tasks": task_ids}
