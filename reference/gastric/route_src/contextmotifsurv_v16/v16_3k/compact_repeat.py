"""Exact baseline-fixed repetition without expanding D by motif membership.

The physical overlay is region x common-window-grid cell (an ``atom``), not an
instance raster.  Atom-pair areas and moments plus the independently saved
atom/locus incidence are a lossless factorization of every many-to-many
instance overlap.  Complete type sets, including simultaneous same and other
types, are reduced separately; no selected primary host is introduced.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np

from . import common as c
from .compact import VIEWS
from .membership import STEP_PX
from .repeat import CATEGORIES, FAMILIES

SCHEMA = "v16_3k_exact_atom_factorized_repetition_v1"


def _json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _family(numeric):
    numeric = np.asarray(numeric)
    return (numeric // 1_000_000) * 2 + ((numeric % 1_000_000) >= 300_000)


def _schema(conn):
    conn.executescript("""
    CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE atoms(side TEXT,atom_id INTEGER,region_id INTEGER,cell_i INTEGER,cell_j INTEGER,
      area_px INTEGER,x_moment2 INTEGER,y_moment2 INTEGER,input_status TEXT,
      PRIMARY KEY(side,atom_id));
    CREATE TABLE atom_overlap(baseline_atom INTEGER,target_atom INTEGER,target_status TEXT,
      area_px INTEGER,x_moment2 INTEGER,y_moment2 INTEGER,
      PRIMARY KEY(baseline_atom,target_atom,target_status));
    CREATE INDEX atom_overlap_target ON atom_overlap(target_atom,baseline_atom);
    CREATE TABLE type_signatures(side TEXT,signature_id INTEGER,signature_hash TEXT,
      type_numeric_blob BLOB,counts_json TEXT,PRIMARY KEY(side,signature_id),UNIQUE(side,signature_hash));
    CREATE TABLE atom_signatures(side TEXT,atom_id INTEGER,signature_id INTEGER,PRIMARY KEY(side,atom_id));
    CREATE TABLE signature_overlap(baseline_signature INTEGER,target_signature INTEGER,target_status TEXT,
      area_px INTEGER,PRIMARY KEY(baseline_signature,target_signature,target_status));
    CREATE TABLE membership_retention(view TEXT,node_count INTEGER,baseline_type TEXT,
      category TEXT,area_px INTEGER,PRIMARY KEY(view,node_count,baseline_type,category));
    CREATE TABLE membership_multiplicity(view TEXT,node_count INTEGER,baseline_instances INTEGER,
      target_instances INTEGER,target_status TEXT,area_px INTEGER,
      PRIMARY KEY(view,node_count,baseline_instances,target_instances,target_status));
    CREATE TABLE region_overlap(baseline_region INTEGER,target_region INTEGER,area_px INTEGER,
      PRIMARY KEY(baseline_region,target_region));
    CREATE TABLE window_region_overlap(window_id TEXT,baseline_region INTEGER,target_region INTEGER,
      area_px INTEGER,PRIMARY KEY(window_id,baseline_region,target_region));
    CREATE TABLE graph_edge_retention(window_id TEXT,a INTEGER,b INTEGER,baseline_relation TEXT,
      baseline_states_json TEXT,target_relations_json TEXT,mapped_target_pairs INTEGER,
      target_same_colored_relation INTEGER,input_status TEXT);
    CREATE TABLE window_type_retention(window_id TEXT,view TEXT,node_count INTEGER,type_key TEXT,
      baseline_observations INTEGER,target_observations INTEGER,target_input_status TEXT,
      PRIMARY KEY(window_id,type_key));
    """)


def _cell_status(query, i, j):
    windows = query._covering_windows(i, j)
    return "complete" if len(windows) == 4 and all(w["status"] == "complete" for w in windows) else "input_unknown"


def _save_atoms(conn, side, query):
    if query.factorization is None:
        raise ValueError("The repetition panel requires measured exact support atoms")
    rows = []
    for atom in query.atoms:
        rows.append((side, int(atom["atom_id"]), int(atom["region_id"]), int(atom["cell_i"]),
                     int(atom["cell_j"]), int(atom["area_px"]), int(atom["x_moment2"]),
                     int(atom["y_moment2"]), _cell_status(query, atom["cell_i"], atom["cell_j"])))
    conn.executemany("INSERT INTO atoms VALUES(?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()


def _save_type_signatures(conn, side, query):
    """Complete sets and multiplicities, once per atom, never once per D pixel."""
    by_hash = {}
    atom_rows = []
    # The numeric catalog is finite under the fixed two/three-node, G20
    # contract. Binning by its actually observed dictionary bounds memory
    # independently of how many nested locus instances cover one atom.
    catalog = np.asarray(sorted(query.reader.types), np.int32)
    catalog_families = _family(catalog)
    for serial, atom in enumerate(query.atoms):
        ids = query.get_atom_loci(atom["atom_id"])
        histogram = np.zeros(len(catalog), np.int64)
        for begin in range(0, len(ids), 1_000_000):
            numeric = np.asarray(query.locus_type_numeric[ids[begin:begin + 1_000_000]], dtype=np.int32)
            indices = np.searchsorted(catalog, numeric)
            if np.any(indices >= len(catalog)) or np.any(catalog[indices] != numeric):
                raise AssertionError("Atom membership contains a type outside the complete catalog")
            histogram += np.bincount(indices, minlength=len(catalog))
        counts = np.asarray([histogram[catalog_families == family].sum(dtype=np.int64) for family in range(6)], np.int64)
        types = catalog[histogram > 0].astype("<i4", copy=False)
        blob, encoded_counts = types.tobytes(), _json(counts.tolist())
        digest = hashlib.sha256(blob + encoded_counts.encode()).hexdigest()
        signature = by_hash.get(digest)
        if signature is None:
            signature = len(by_hash)
            by_hash[digest] = signature
            conn.execute("INSERT INTO type_signatures VALUES(?,?,?,?,?)", (side, signature, digest, zlib.compress(blob), encoded_counts))
        atom_rows.append((side, int(atom["atom_id"]), signature))
        if len(atom_rows) >= 20000:
            conn.executemany("INSERT INTO atom_signatures VALUES(?,?,?)", atom_rows)
            atom_rows.clear()
            conn.commit()
    conn.executemany("INSERT INTO atom_signatures VALUES(?,?,?)", atom_rows)
    conn.commit()


def _physical_overlay(conn, baseline_query, target_query, progress_path=None):
    """Exact 448px cells, at most two bounded label arrays, integer moments."""
    bq, tq = baseline_query, target_query
    if (bq.base_x, bq.base_y) != (tq.base_x, tq.base_y):
        raise AssertionError("Baseline and target reset the physical window origin")
    cells = sorted({(a["cell_j"], a["cell_i"]) for a in bq.atoms})
    totals = Counter(baseline_D_px=0, target_D_px=sum(int(a["area_px"]) for a in tq.atoms),
                     common_D_px=0, lost_D_px=0, input_unknown_px=0, complete_px=0)
    window_overlap = Counter()
    for serial, (j, i) in enumerate(cells):
        x0, y0 = bq.base_x + i * STEP_PX, bq.base_y + j * STEP_PX
        baseline = bq.support.read_global(y0, y0 + STEP_PX, x0, x0 + STEP_PX)
        target = tq.support.read_global(y0, y0 + STEP_PX, x0, x0 + STEP_PX)
        yy, xx = np.nonzero(baseline >= 0)
        if not len(xx):
            raise AssertionError("Saved baseline support atom has no physical D")
        br, tr = baseline[yy, xx], target[yy, xx]
        pairs, inverse, area = np.unique(np.column_stack((br, tr)), axis=0, return_inverse=True, return_counts=True)
        # np.add.at preserves integer arithmetic for absolute coordinates.
        xm, ym = np.zeros(len(area), np.int64), np.zeros(len(area), np.int64)
        np.add.at(xm, inverse, 2 * (xx.astype(np.int64) + x0) + 1)
        np.add.at(ym, inverse, 2 * (yy.astype(np.int64) + y0) + 1)
        bstatus, tstatus = _cell_status(bq, i, j), _cell_status(tq, i, j)
        rows = []
        for index, (base_region, target_region) in enumerate(pairs):
            ba = bq.atom_lookup[(int(base_region), i, j)]
            ta = -1 if target_region < 0 else tq.atom_lookup[(int(target_region), i, j)]
            status = "lost_D" if target_region < 0 else "complete" if bstatus == tstatus == "complete" else "input_unknown"
            if bstatus != "complete":
                status = "input_unknown"
            n = int(area[index])
            totals["baseline_D_px"] += n
            totals[status + "_px"] += n
            if target_region >= 0:
                totals["common_D_px"] += n
                for window in bq._covering_windows(i, j):
                    window_overlap[(window["window_id"], int(base_region), int(target_region))] += n
            rows.append((int(ba), int(ta), status, n, int(xm[index]), int(ym[index])))
        conn.executemany("INSERT INTO atom_overlap VALUES(?,?,?,?,?,?)", rows)
        if len(window_overlap) >= 30000 or serial == len(cells) - 1:
            conn.executemany("INSERT INTO window_region_overlap VALUES(?,?,?,?) ON CONFLICT DO UPDATE SET area_px=area_px+excluded.area_px",
                             [(*key, value) for key, value in window_overlap.items()])
            window_overlap.clear()
        if serial % 25 == 0:
            conn.commit()
            if progress_path is not None:
                c.write_json(progress_path, {"stage": "physical_atom_overlay", "cells": serial + 1,
                             "total_cells": len(cells), "UTC": c.now()})
    conn.execute("INSERT INTO region_overlap SELECT b.region_id,COALESCE(t.region_id,-1),SUM(o.area_px) "
                 "FROM atom_overlap o JOIN atoms b ON b.side='baseline' AND b.atom_id=o.baseline_atom "
                 "LEFT JOIN atoms t ON t.side='target' AND t.atom_id=o.target_atom GROUP BY b.region_id,t.region_id")
    conn.execute("INSERT INTO signature_overlap SELECT b.signature_id,COALESCE(t.signature_id,-1),o.target_status,SUM(o.area_px) "
                 "FROM atom_overlap o JOIN atom_signatures b ON b.side='baseline' AND b.atom_id=o.baseline_atom "
                 "LEFT JOIN atom_signatures t ON t.side='target' AND t.atom_id=o.target_atom "
                 "GROUP BY b.signature_id,t.signature_id,o.target_status")
    conn.commit()
    totals["target_added_D_px"] = totals["target_D_px"] - totals["common_D_px"]
    return dict(totals)


def _reduce_membership_sets(conn, bq, tq):
    """Area categories use baseline type sets as fixed, possibly overlapping sets."""
    numeric_keys = sorted(bq.reader.types)
    numbers = np.asarray(numeric_keys, np.int32)
    retention = np.zeros((len(numbers), len(CATEGORIES)), np.int64)
    family_retention = np.zeros((6, len(CATEGORIES)), np.int64)
    multiplicity = Counter()
    cat_index = {value: index for index, value in enumerate(CATEGORIES)}

    @lru_cache(maxsize=256)
    def signature(side, signature_id):
        if signature_id < 0:
            return tuple(np.empty(0, np.int32) for _ in range(6)), (0,) * 6
        blob, counts = conn.execute("SELECT type_numeric_blob,counts_json FROM type_signatures WHERE side=? AND signature_id=?",
                                    (side, int(signature_id))).fetchone()
        values = np.frombuffer(zlib.decompress(blob), dtype="<i4")
        families = _family(values)
        return tuple(values[families == family] for family in range(6)), tuple(json.loads(counts))

    for bs, ts, status, area in conn.execute("SELECT * FROM signature_overlap"):
        base_types, base_counts = signature("baseline", bs)
        target_types, target_counts = signature("target", ts)
        for index, (bt, tt, bc, tc) in enumerate(zip(base_types, target_types, base_counts, target_counts)):
            if not len(bt):
                continue
            view, order = FAMILIES[index]
            multiplicity[(view, order, bc, tc, status)] += area
            if status != "complete":
                categories = np.full(len(bt), cat_index[status], np.int8)
                union_category = cat_index[status]
            else:
                same = np.isin(bt, tt, assume_unique=True)
                # Per-type "other" is relative to that one concrete type.
                other = len(tt) > same.astype(np.int8)
                categories = np.where(same, np.where(other, 1, 0), np.where(other, 2, 3)).astype(np.int8)
                union_same = bool(np.any(same))
                union_other = bool(np.any(~np.isin(tt, bt, assume_unique=True)))
                union_category = 1 if union_same and union_other else 0 if union_same else 2 if union_other else 3
            retention[np.searchsorted(numbers, bt), categories] += int(area)
            family_retention[index, union_category] += int(area)
    rows = []
    for numeric, values in zip(numeric_keys, retention):
        metadata = bq.reader.types[numeric]
        rows.extend((metadata["view"], int(metadata["node_count"]), metadata["type_key"], category, int(area))
                    for category, area in zip(CATEGORIES, values))
    for family, values in zip(FAMILIES, family_retention):
        rows.extend((*family, "__family_union__", category, int(area)) for category, area in zip(CATEGORIES, values))
    conn.executemany("INSERT INTO membership_retention VALUES(?,?,?,?,?)", rows)
    conn.executemany("INSERT INTO membership_multiplicity VALUES(?,?,?,?,?,?)", [(*key, int(value)) for key, value in multiplicity.items()])
    conn.commit()
    return {view + ":" + str(order): {category: int(value) for category, value in zip(CATEGORIES, values)}
            for (view, order), values in zip(FAMILIES, family_retention)}


def compare_memberships(baseline_query, target_query, output_path, metadata=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    bq, tq = baseline_query, target_query
    if bq.reader.contract["state_schema"] != tq.reader.contract["state_schema"]:
        raise AssertionError("Within-arm repeat requires the same frozen state schema")
    conn = sqlite3.connect(str(output_path), timeout=120)
    _schema(conn)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("INSERT INTO metadata VALUES('type_signature_encoding',?)", (_json("zlib-compressed sorted unique little-endian int32 numeric type codes; counts_json stores complete six-family instance multiplicities"),))
    for key, value in (metadata or {}).items():
        conn.execute("INSERT INTO metadata VALUES(?,?)", (key, _json(value)))
    sources = {}
    for side, query in (("baseline", bq), ("target", tq)):
        _save_atoms(conn, side, query)
        _save_type_signatures(conn, side, query)
        sources[side] = {"graph": query.db_path, "compact": str(query.reader.out),
                         "support": str(query.support_dir), "component_support": str(getattr(query.support, "directory", "synthetic"))}
    conn.execute("INSERT INTO metadata VALUES('factorization_sources',?)", (_json(sources),))
    totals = _physical_overlay(conn, bq, tq, output_path.with_suffix(".progress.json"))
    categories = _reduce_membership_sets(conn, bq, tq)
    result = {"status": "complete", "schema": SCHEMA, "physical_unit_um": .5, "pixel_area_um2": .25,
              "D": totals, "baseline_footprint_is_fixed": True, "primary_host_used": False,
              "family_union_categories": categories, "Q": "not_measured", "scientific_tolerance": None,
              "independent_patients": 1, "instance_pair_storage": "exact atom-pair area/moments joined to complete saved atom-locus incidence; CompactRepeatReader query/stream API",
              "instance_matching": "all positive physical overlaps, including split/merge and differing types; no ID or state-number matching",
              "type_set_categories": "only_same, same_plus_other, only_other, neither; input_unknown and lost_D separate"}
    conn.execute("INSERT INTO metadata VALUES('membership_summary',?)", (_json(result),))
    conn.commit()
    conn.close()
    c.write_json(output_path.with_suffix(".membership.json"), result)
    return result


def _type_counts(reader, ordinal):
    if ordinal is None:
        return {}
    receipt = c.read_json(reader.out / "observations" / f"w{ordinal:07d}.json")
    return {int(key): int(value) for key, value in receipt["type_counts"].items()}


def compare_graphs(bq, tq, repeat_db):
    """All alternatives from positive same-window physical endpoint overlaps."""
    out = sqlite3.connect(str(repeat_db), timeout=120)
    b, t = bq.conn, tq.conn
    base_states = dict(b.execute("SELECT region_id,state FROM regions"))
    target_states = dict(t.execute("SELECT region_id,state FROM regions"))
    target_windows = {(int(w["i"]), int(w["j"])): (ordinal, w) for ordinal, w in enumerate(tq.reader.windows)}
    target_graph_complete = t.execute("SELECT 1 FROM graph_metadata WHERE key='graph_complete'").fetchone() is not None
    counts = Counter()
    edge_rows, type_rows = [], []
    for ordinal, window in enumerate(bq.reader.windows):
        bw, i, j, bs = window["window_id"], window["i"], window["j"], window["status"]
        to, tw = target_windows.get((i, j), (None, None))
        ts = tw["status"] if tw else "complete" if target_graph_complete else "input_unknown"
        status = "complete" if bs == ts == "complete" else "input_unknown"
        target_edges = {} if tw is None else {(int(a), int(z)): rel for a, z, rel in t.execute("SELECT a,b,relation FROM edges WHERE window_id=?", (tw["window_id"],))}
        mapping = defaultdict(set)
        for br, tr, area in out.execute("SELECT baseline_region,target_region,area_px FROM window_region_overlap WHERE window_id=?", (bw,)):
            if area > 0:
                mapping[int(br)].add(int(tr))
        for a, z, relation in b.execute("SELECT a,b,relation FROM edges WHERE window_id=?", (bw,)):
            choices, pairs, same_colored = Counter(), set(), False
            for u in mapping[a]:
                for v in mapping[z]:
                    pair = tuple(sorted((u, v)))
                    target_relation = "collapsed_same_region" if u == v else target_edges.get(pair, "none")
                    if pair not in pairs:
                        choices[target_relation] += 1
                        pairs.add(pair)
                    if target_relation == relation and (target_states[u], target_states[v]) == (base_states[a], base_states[z]):
                        same_colored = True
            mapped = len(pairs)
            if not choices:
                choices["endpoint_no_overlap"] = 1
            edge_rows.append((bw, int(a), int(z), relation, _json([base_states[a], base_states[z]]), _json(choices), mapped, int(same_colored), status))
            counts[relation + "_baseline_edges"] += 1
            if same_colored:
                counts[relation + "_with_same_colored_relation_overlap"] += 1
        bt, tt = _type_counts(bq.reader, ordinal), _type_counts(tq.reader, to)
        for numeric in sorted(bt.keys() | tt.keys()):
            metadata = bq.reader.types.get(numeric, tq.reader.types.get(numeric))
            type_rows.append((bw, metadata["view"], int(metadata["node_count"]), metadata["type_key"], bt.get(numeric, 0), tt.get(numeric, 0), status))
        if len(edge_rows) + len(type_rows) >= 20000:
            out.executemany("INSERT INTO graph_edge_retention VALUES(?,?,?,?,?,?,?,?,?)", edge_rows)
            out.executemany("INSERT INTO window_type_retention VALUES(?,?,?,?,?,?,?)", type_rows)
            edge_rows.clear(); type_rows.clear(); out.commit()
    out.executemany("INSERT INTO graph_edge_retention VALUES(?,?,?,?,?,?,?,?,?)", edge_rows)
    out.executemany("INSERT INTO window_type_retention VALUES(?,?,?,?,?,?,?)", type_rows)
    summary = {"status": "complete", "edge_observation_counts": dict(counts),
               "edge_endpoint_mapping": "all positive in-window physical region support overlaps; allows split/merge",
               "interpretation": "overlap alternatives are descriptive, not unique biological edge matching",
               "window_type_presence": "fixed common physical i,j; exact state schema/view/typed graph key",
               "scientific_tolerance": None}
    out.execute("INSERT INTO metadata VALUES('graph_summary',?)", (_json(summary),))
    out.commit(); out.close()
    c.write_json(Path(repeat_db).with_suffix(".graph.json"), summary)
    return summary


class CompactRepeatReader:
    """Query every instance pair exactly from persisted physical factorization.

    ``iter_instance_overlaps`` is a bounded stream, one baseline locus at a
    time.  It does not force a unique match and does not filter by type/view.
    Stable public IDs are returned only after the physical overlap is known.
    """
    def __init__(self, repeat_db, baseline_query=None, target_query=None):
        self.conn = sqlite3.connect(str(repeat_db), timeout=120)
        self.conn.execute("PRAGMA temp_store=FILE")
        self.owns_queries = baseline_query is None or target_query is None
        if self.owns_queries:
            from .components import ComponentSupport
            from .compact_support import CompactMembershipQuery
            sources = json.loads(self.conn.execute("SELECT value FROM metadata WHERE key='factorization_sources'").fetchone()[0])
            def query(side):
                source = sources[side]
                return CompactMembershipQuery(source["graph"], source["compact"], ComponentSupport(source["component_support"]), source["support"])
            baseline_query, target_query = query("baseline"), query("target")
        self.bq, self.tq = baseline_query, target_query

    def close(self):
        self.conn.close()
        if self.owns_queries:
            self.bq.close(); self.tq.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _record(self, baseline_locus, target_locus, area, xm, ym):
        bq, tq = self.bq, self.tq
        ba, ta = int(bq.footprint_area_px[baseline_locus]), int(tq.footprint_area_px[target_locus])
        b, t = bq.get_locus(baseline_locus), tq.get_locus(target_locus)
        return {"baseline_locus_id": int(baseline_locus), "target_locus_id": int(target_locus),
                "baseline_locus": b["locus_key"], "target_locus": t["locus_key"],
                "baseline_type": b["type_key"], "target_type": t["type_key"],
                "baseline_view": b["view"], "target_view": t["view"],
                "baseline_node_count": b["node_count"], "target_node_count": t["node_count"],
                "overlap_area_px": int(area), "overlap_area_um2": .25 * int(area),
                "overlap_x_moment2": int(xm), "overlap_y_moment2": int(ym),
                "baseline_area_px": ba, "target_area_px": ta,
                "footprint_IoU": float(area / (ba + ta - area)),
                "baseline_overlap_fraction": float(area / ba), "target_overlap_fraction": float(area / ta),
                "centroid_dx_um": float(.25 * tq.x_moment2[target_locus] / ta - .25 * bq.x_moment2[baseline_locus] / ba),
                "centroid_dy_um": float(.25 * tq.y_moment2[target_locus] / ta - .25 * bq.y_moment2[baseline_locus] / ba)}

    def instance_overlap(self, baseline_locus, target_locus):
        """One requested pair, including an exact zero when physically disjoint."""
        target_atoms = set(map(int, self.tq.get_locus_atom_ids(target_locus)))
        values = np.zeros(3, np.int64)
        for atom_id in self.bq.get_locus_atom_ids(baseline_locus):
            for target_atom, area, xm, ym in self.conn.execute("SELECT target_atom,area_px,x_moment2,y_moment2 FROM atom_overlap WHERE baseline_atom=? AND target_status='complete'", (int(atom_id),)):
                if target_atom in target_atoms:
                    values += (area, xm, ym)
        return self._record(baseline_locus, target_locus, *map(int, values))

    def iter_instance_overlaps(self, baseline_locus_ids=None):
        """All positive physical pairs; one-baseline accumulators bounded on disk."""
        ids = range(len(self.bq.footprint_area_px)) if baseline_locus_ids is None else baseline_locus_ids
        self.conn.execute("CREATE TEMP TABLE IF NOT EXISTS streamed_targets(locus_id INTEGER PRIMARY KEY,area_px INTEGER,x_moment2 INTEGER,y_moment2 INTEGER)")
        for baseline_locus in ids:
            self.conn.execute("DELETE FROM streamed_targets")
            for atom_id in self.bq.get_locus_atom_ids(baseline_locus):
                overlaps = self.conn.execute("SELECT target_atom,area_px,x_moment2,y_moment2 FROM atom_overlap WHERE baseline_atom=? AND target_status='complete'", (int(atom_id),)).fetchall()
                for target_atom, area, xm, ym in overlaps:
                    target_ids = self.tq.get_atom_loci(target_atom)
                    for start in range(0, len(target_ids), 50000):
                        self.conn.executemany("INSERT INTO streamed_targets VALUES(?,?,?,?) ON CONFLICT DO UPDATE SET area_px=area_px+excluded.area_px,x_moment2=x_moment2+excluded.x_moment2,y_moment2=y_moment2+excluded.y_moment2",
                                             ((int(lid), area, xm, ym) for lid in target_ids[start:start + 50000]))
            for target_locus, area, xm, ym in self.conn.execute("SELECT * FROM streamed_targets ORDER BY locus_id"):
                yield self._record(int(baseline_locus), int(target_locus), int(area), int(xm), int(ym))


def verify_pair_saved(bq, tq, repeat_db):
    """Independent atom measurement versus the new physical two-support overlay."""
    conn = sqlite3.connect(str(repeat_db))
    checks = {}
    baseline = {int(a["atom_id"]): (int(a["area_px"]), int(a["x_moment2"]), int(a["y_moment2"])) for a in bq.atoms}
    measured = {int(a): (int(n), int(x), int(y)) for a, n, x, y in conn.execute("SELECT baseline_atom,SUM(area_px),SUM(x_moment2),SUM(y_moment2) FROM atom_overlap GROUP BY baseline_atom")}
    checks["baseline_atom_areas_and_moments_exact"] = baseline == measured
    summary = json.loads(conn.execute("SELECT value FROM metadata WHERE key='membership_summary'").fetchone()[0])
    checks["baseline_D_counted_once"] = summary["D"]["baseline_D_px"] == sum(a[0] for a in baseline.values())
    checks["target_D_exact"] = summary["D"]["target_D_px"] == sum(int(a["area_px"]) for a in tq.atoms)
    checks["common_D_bounded"] = 0 <= summary["D"]["common_D_px"] <= min(summary["D"]["baseline_D_px"], summary["D"]["target_D_px"])
    for index, (view, order) in enumerate(FAMILIES):
        source = conn.execute("SELECT SUM(a.area_px) FROM atoms a JOIN atom_signatures s ON s.side=a.side AND s.atom_id=a.atom_id "
                              "JOIN type_signatures t ON t.side=s.side AND t.signature_id=s.signature_id "
                              "WHERE a.side='baseline' AND json_extract(t.counts_json,?)>0", (f"$[{index}]",)).fetchone()[0] or 0
        target = conn.execute("SELECT SUM(area_px) FROM membership_retention WHERE view=? AND node_count=? AND baseline_type='__family_union__'", (view, order)).fetchone()[0] or 0
        checks[f"{view}_{order}_baseline_union_partition"] = int(source) == int(target)
    checks["all_loci_have_positive_exact_footprints"] = bool(np.all(bq.footprint_area_px > 0) and np.all(tq.footprint_area_px > 0))
    result = {"passed": all(checks.values()), "checks": checks, "scope": "exact saved support atoms versus physical overlay; unchanged fixed baseline union denominator; not Q"}
    conn.execute("INSERT OR REPLACE INTO metadata VALUES('verification',?)", (_json(result),))
    conn.commit(); conn.close()
    c.write_json(Path(repeat_db).with_suffix(".verification.json"), result)
    if not result["passed"]:
        raise AssertionError(result)
    return result


def run_pair(baseline_dir, target_dir, output_dir):
    """Only the root controller schedules the authorized eighteen actual pairs."""
    from .components import ComponentSupport
    from .compact_support import CompactMembershipQuery
    import traceback
    baseline_dir, target_dir, output_dir = map(Path, (baseline_dir, target_dir, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "complete.json").exists():
        return c.read_json(output_dir / "complete.json")
    attempts = output_dir / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"attempt{len(list(attempts.glob('attempt*'))) + 1:03d}"
    attempt.mkdir()
    receipt = {"status": "running", "schema": SCHEMA, "started_UTC": c.now(), "baseline_dir": str(baseline_dir),
               "target_dir": str(target_dir), "scientific_configuration": "fixed V16-3K; lossless storage recovery"}
    c.write_json(attempt / "status.json", receipt)
    try:
        bm, tm = c.read_json(baseline_dir / "complete.json"), c.read_json(target_dir / "complete.json")
        assert bm["task"]["patient_id"] == tm["task"]["patient_id"]
        assert bm["task"]["arm"] == tm["task"]["arm"]
        assert bm["task"]["kind"] == "baseline" and tm["task"]["kind"] == "shift"
        database = attempt / "repeat.sqlite"
        with CompactMembershipQuery(baseline_dir / "graph.sqlite", baseline_dir / "compact", ComponentSupport(baseline_dir / "components"), baseline_dir / "footprints") as bq, \
             CompactMembershipQuery(target_dir / "graph.sqlite", target_dir / "compact", ComponentSupport(target_dir / "components"), target_dir / "footprints") as tq:
            membership = compare_memberships(bq, tq, database, {"baseline": bm["task"], "target": tm["task"]})
            graph = compare_graphs(bq, tq, database)
            verification = verify_pair_saved(bq, tq, database)
        receipt.update(status="complete", completed_UTC=c.now(), database=str(database), membership=membership, graph=graph, verification=verification)
        c.write_json(attempt / "status.json", receipt)
        c.write_json(output_dir / "complete.json", receipt)
        return receipt
    except BaseException as exc:
        receipt.update(status="failed", completed_UTC=c.now(), error=repr(exc), traceback=traceback.format_exc())
        c.write_json(attempt / "status.json", receipt)
        raise
