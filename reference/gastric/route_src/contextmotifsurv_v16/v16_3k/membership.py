"""Exact footprint queries and future frozen-primary anchoring.

Footprints are the union of participating region D inside a locus' witness
windows. Their index is a query reference, not a surrogate area or a cell carrier.
No function in this module reads cells, measures real Q, or selects primary types.
"""
from __future__ import annotations

import itertools
import json
import math
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache

from .motifs import CONTRACT, VIEWS

STEP_PX = 448
WINDOW_PX = 896


class MembershipQuery:
    """Query a single arm/config database using its exact component support.

    ``component_support`` supplies read_global(y0,y1,x0,x1), iter_runs() and
    origin_px/shape. iter_runs must stream nonoverlapping globally sorted
    [absolute_y, absolute_x0, absolute_x1, region_id] rows for all positive D.
    Public x/y query coordinates are micrometres; query_grid uses 0.5um units.
    """

    def __init__(self, db_path, component_support):
        self.db_path = str(db_path)
        self.support = component_support
        self.conn = sqlite3.connect(self.db_path, timeout=120)
        self.conn.row_factory = sqlite3.Row
        rows = self.conn.execute("SELECT window_id,i,j,x0,y0,x1,y1,status FROM windows ORDER BY i,j")
        self.windows = {}
        self.base_x = self.base_y = None
        for row in rows:
            row = dict(row)
            xbase, ybase = row["x0"] - STEP_PX * row["i"], row["y0"] - STEP_PX * row["j"]
            if self.base_x is None:
                self.base_x, self.base_y = xbase, ybase
            if (xbase, ybase) != (self.base_x, self.base_y) or row["x1"] - row["x0"] != WINDOW_PX or row["y1"] - row["y0"] != WINDOW_PX:
                raise ValueError("Window index violates the fixed common physical grid")
            self.windows[(row["i"], row["j"])] = row
        self._membership_cache = lru_cache(maxsize=32768)(self._memberships_uncached)
        self._locus_cache = lru_cache(maxsize=8192)(self._get_locus_uncached)
        self.has_junction_memberships = self.conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='junction_motif_memberships'").fetchone()[0] == 1

    def close(self):
        self._membership_cache.cache_clear()
        self._locus_cache.cache_clear()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _get_locus_uncached(self, locus_key):
        row = self.conn.execute("SELECT * FROM loci WHERE locus_key=?", (locus_key,)).fetchone()
        if row is None:
            raise KeyError(locus_key)
        record = dict(row)
        record["region_ids"] = json.loads(record["region_ids_json"])
        record["junction_event_ids"] = [row[0] for row in self.conn.execute("SELECT DISTINCT junction_key FROM junction_motif_memberships WHERE locus_key=? ORDER BY junction_key", (locus_key,))] if self.has_junction_memberships else []
        return record

    def get_locus(self, locus_key):
        return dict(self._locus_cache(locus_key))

    def _covering_windows(self, cell_i, cell_j):
        return tuple(self.windows[(i, j)] for i in (cell_i - 1, cell_i) for j in (cell_j - 1, cell_j) if (i, j) in self.windows)

    def _memberships_uncached(self, region_id, cell_i, cell_j):
        windows = self._covering_windows(cell_i, cell_j)
        if not windows:
            return (), "unknown"
        complete_ids = tuple(row["window_id"] for row in windows if row["status"] == "complete")
        status = "complete" if len(windows) == 4 and all(row["status"] == "complete" for row in windows) else "unknown"
        if not complete_ids:
            return (), status
        keys = self.memberships_for_region_windows(region_id, complete_ids)
        return keys, status

    def memberships_for_region_windows(self, region_id, window_ids):
        window_ids = tuple(sorted(set(window_ids)))
        if not window_ids:
            return ()
        placeholders = ",".join("?" for _ in window_ids)
        rows = self.conn.execute("SELECT DISTINCT lw.locus_key FROM locus_windows lw JOIN locus_regions lr ON lr.locus_key=lw.locus_key WHERE lw.window_id IN (" + placeholders + ") AND lr.region_id=? ORDER BY lw.locus_key", (*window_ids, int(region_id)))
        return tuple(row[0] for row in rows)

    def query_grid(self, x_px, y_px):
        """Actual half-open pixel-square membership at an arbitrary grid point."""
        if not math.isfinite(x_px) or not math.isfinite(y_px):
            raise ValueError("Coordinates must be finite")
        x, y = math.floor(x_px), math.floor(y_px)
        region_id = int(self.support.read_global(y, y + 1, x, x + 1)[0, 0])
        if region_id < 0:
            return {"status": "invalid_support", "region_id": None, "memberships": []}
        if self.base_x is None:
            return {"status": "input_unknown", "region_id": region_id, "memberships": []}
        cell_i = math.floor((x_px - self.base_x) / STEP_PX)
        cell_j = math.floor((y_px - self.base_y) / STEP_PX)
        keys, status = self._membership_cache(region_id, cell_i, cell_j)
        members = []
        for key in keys:
            row = self._locus_cache(key)
            members.append({"locus_key": key, "type_key": row["type_key"], "view": row["view"], "node_count": row["node_count"], "region_id": region_id,
                            "junction_event_ids": list(row["junction_event_ids"]), "junction_membership_meaning": "subevents_linked_to_parent_triangle_footprint"})
        return {"status": "complete" if status == "complete" else "input_unknown", "region_id": region_id, "memberships": members}

    def query_memberships(self, x, y):
        return self.query_grid(2.0 * float(x), 2.0 * float(y))

    def query_selected_primary_host(self, x, y, frozen_selected_instances=None, frozen_selected_types=None):
        """Return one actual selected host, ambiguous, unassigned, or not frozen.

        Supplying either explicit frozen set (including an empty set) means the
        caller has locked that future selection. ``None,None`` is the current
        project state. Selection is independent of cell/patch colors at a query.
        """
        if frozen_selected_instances is None and frozen_selected_types is None:
            return {"status": "primary_context_not_frozen", "host": None, "memberships": []}
        instances = frozenset(frozen_selected_instances or ())
        types = frozenset(frozen_selected_types or ())
        queried = self.query_memberships(x, y)
        selected = [member for member in queried["memberships"] if member["locus_key"] in instances or member["type_key"] in types]
        if queried["status"] == "input_unknown":
            return {"status": "input_unknown", "host": None, "memberships": selected}
        if not selected:
            return {"status": "unassigned", "host": None, "memberships": [], "support_status": queried["status"]}
        if len(selected) != 1:
            return {"status": "ambiguous", "host": None, "memberships": selected}
        return {"status": "assigned", "host": selected[0], "memberships": selected}

    def iter_membership_runs(self):
        """Stream every positive-D run split where its complete memberships change.

        Empty membership tuples are emitted, enabling loss-D versus no-motif
        comparisons. Artificial windows never add area outside support.
        """
        previous_y, previous_x1 = None, None
        def flattened_runs():
            for chunk in self.support.iter_runs():
                if getattr(chunk, "ndim", 1) == 2:
                    yield from chunk
                else:
                    yield chunk

        for raw in flattened_runs():
            if isinstance(raw, dict):
                y, x0, x1, region_id = (int(raw[k]) for k in ("y_px", "x0_px", "x1_px", "region_id"))
            else:
                y, x0, x1, region_id = map(int, raw)
            if x0 >= x1 or region_id < 0:
                raise ValueError("Support RLE must contain only positive-area D")
            if previous_y is not None and (y < previous_y or (y == previous_y and x0 < previous_x1)):
                raise ValueError("Support RLE must be globally y/x sorted and disjoint")
            previous_y, previous_x1 = y, x1
            if self.base_x is None:
                yield {"y_px": y, "x0_px": x0, "x1_px": x1, "region_id": region_id, "locus_keys": (), "input_status": "unknown"}
                continue
            cell_j = (y - self.base_y) // STEP_PX
            start = x0
            while start < x1:
                cell_i = (start - self.base_x) // STEP_PX
                end = min(x1, self.base_x + (cell_i + 1) * STEP_PX)
                keys, status = self._membership_cache(region_id, cell_i, cell_j)
                yield {"y_px": y, "x0_px": start, "x1_px": end, "region_id": region_id, "locus_keys": keys, "input_status": status}
                start = end


def _merge_intervals(intervals):
    merged = []
    for x0, x1 in sorted(intervals):
        if merged and x0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(x1, merged[-1][1]))
        else:
            merged.append((x0, x1))
    return merged


def _advance_components(previous, intervals):
    """One exact 4-connected run-label step; returns active labels and CC delta."""
    parents = {label: label for _, _, label in previous}

    def root(label):
        while parents[label] != label:
            parents[label] = parents[parents[label]]
            label = parents[label]
        return label

    next_label = max(parents, default=-1) + 1
    delta, active, cursor = 0, [], 0
    for x0, x1 in intervals:
        while cursor < len(previous) and previous[cursor][1] <= x0:
            cursor += 1
        labels = set()
        k = cursor
        while k < len(previous) and previous[k][0] < x1:
            if previous[k][1] > x0:
                labels.add(root(previous[k][2]))
            k += 1
        if not labels:
            label = next_label
            next_label += 1
            parents[label] = label
            delta += 1
        else:
            label = min(labels)
            for other in labels:
                if other != label:
                    parents[other] = label
                    delta -= 1
        active.append((x0, x1, label))
    roots = {root(label) for _, _, label in active}
    compressed = {label: i for i, label in enumerate(sorted(roots))}
    return [(x0, x1, compressed[root(label)]) for x0, x1, label in active], delta


def measure_footprints(db_path, component_support):
    """Measure all loci once by exact support-row sweep, without all-locus masks.

    Memory contains a support row and bounded accumulators. SQLite receives
    deduplicated per-locus area, four-connected component count and true region
    source areas. Overlap totals distinguish within-family and across-family
    memberships; candidate overlaps do not remove support from any footprint.
    """
    writer = sqlite3.connect(str(db_path), timeout=120)
    writer.executescript("""
    CREATE TABLE IF NOT EXISTS footprint_region_areas(locus_key TEXT NOT NULL,region_id INTEGER NOT NULL,area_px INTEGER NOT NULL,PRIMARY KEY(locus_key,region_id));
    CREATE TABLE IF NOT EXISTS footprint_measurement_accum(locus_key TEXT PRIMARY KEY,area_px INTEGER NOT NULL,components INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS membership_overlap_summary(scope TEXT NOT NULL,view TEXT NOT NULL,node_count INTEGER NOT NULL,pattern TEXT NOT NULL,area_px INTEGER NOT NULL,PRIMARY KEY(scope,view,node_count,pattern));
    DELETE FROM footprint_region_areas;
    DELETE FROM footprint_measurement_accum;
    DELETE FROM membership_overlap_summary;
    """)
    writer.commit()
    areas, component_deltas, source_areas, overlaps = Counter(), Counter(), Counter(), Counter()
    previous, previous_y = {}, None
    support_area = run_count = unknown_area = 0

    def flush():
        locus_keys = areas.keys() | component_deltas.keys()
        writer.executemany("INSERT INTO footprint_measurement_accum VALUES(?,?,?) ON CONFLICT(locus_key) DO UPDATE SET area_px=area_px+excluded.area_px,components=components+excluded.components", [(key, areas[key], component_deltas[key]) for key in locus_keys])
        writer.executemany("INSERT INTO footprint_region_areas VALUES(?,?,?) ON CONFLICT(locus_key,region_id) DO UPDATE SET area_px=area_px+excluded.area_px", [(key, region_id, value) for (key, region_id), value in source_areas.items()])
        writer.commit()
        areas.clear()
        component_deltas.clear()
        source_areas.clear()

    with MembershipQuery(db_path, component_support) as query:
        for y, row_runs in itertools.groupby(query.iter_membership_runs(), key=lambda row: row["y_px"]):
            current = defaultdict(list)
            if previous_y is None or y != previous_y + 1:
                previous = {}
            for run in row_runs:
                length = run["x1_px"] - run["x0_px"]
                support_area += length
                run_count += 1
                if run["input_status"] != "complete":
                    unknown_area += length
                families = Counter()
                for key in run["locus_keys"]:
                    areas[key] += length
                    source_areas[(key, run["region_id"])] += length
                    current[key].append((run["x0_px"], run["x1_px"]))
                    metadata = query._locus_cache(key)
                    families[(metadata["view"], metadata["node_count"])] += 1
                all_count = len(run["locus_keys"])
                overlaps[("all_candidates", "all", 0, "none" if all_count == 0 else "single" if all_count == 1 else "multiple")] += length
                overlaps[("cross_family", "all", 0, "none" if not families else "one_family" if len(families) == 1 else "multiple_families")] += length
                for view in VIEWS:
                    for node_count in (2, 3):
                        count = families[(view, node_count)]
                        overlaps[("within_family", view, node_count, "none" if count == 0 else "single" if count == 1 else "multiple")] += length
            next_previous = {}
            for key, intervals in current.items():
                next_previous[key], delta = _advance_components(previous.get(key, []), _merge_intervals(intervals))
                component_deltas[key] += delta
            previous, previous_y = next_previous, y
            if len(source_areas) >= 20000 or len(areas) >= 10000:
                flush()
        flush()
    writer.execute("UPDATE loci SET footprint_status='measured_exact_0p5um',footprint_area_px=COALESCE((SELECT area_px FROM footprint_measurement_accum m WHERE m.locus_key=loci.locus_key),0),footprint_components=COALESCE((SELECT components FROM footprint_measurement_accum m WHERE m.locus_key=loci.locus_key),0)")
    nonpositive = writer.execute("SELECT COUNT(*) FROM loci WHERE footprint_area_px<=0 OR footprint_components<=0").fetchone()[0]
    if nonpositive:
        raise AssertionError("An observed positive-D locus has a nonpositive exact footprint")
    mismatch = writer.execute("SELECT COUNT(*) FROM loci l WHERE footprint_area_px!=(SELECT SUM(area_px) FROM footprint_region_areas r WHERE r.locus_key=l.locus_key)").fetchone()[0]
    if mismatch:
        raise AssertionError("Footprint source-region areas fail conservation")
    writer.executemany("INSERT INTO membership_overlap_summary VALUES(?,?,?,?,?)", [(*key, value) for key, value in overlaps.items()])
    locus_count = writer.execute("SELECT COUNT(*) FROM loci").fetchone()[0]
    result = {"contract": CONTRACT, "status": "measured_exact_0p5um", "loci_measured": locus_count,
              "support_area_px": support_area, "support_area_um2": support_area * 0.25,
              "membership_runs": run_count, "input_unknown_area_px": unknown_area,
              "area_is_Q": False, "cell_opportunities": "not_measured"}
    writer.execute("INSERT OR REPLACE INTO motif_run_metadata VALUES('footprints',?)", (json.dumps(result, sort_keys=True),))
    writer.commit()
    writer.close()
    return result


def count_synthetic_opportunities(query, opportunities, frozen_selected_instances=None, frozen_selected_types=None):
    """Engineering check only: one supplied synthetic opportunity counted once.

    Identical IDs are deduplicated; inconsistent duplicate geometry is rejected.
    Multiple footprint memberships never expand the opportunity count.
    """
    seen, status_counts, assigned_hosts = {}, Counter(), Counter()
    for opportunity in opportunities:
        key = str(opportunity["opportunity_id"])
        position = (float(opportunity["x_um"]), float(opportunity["y_um"]))
        if key in seen:
            if seen[key] != position:
                raise ValueError("A synthetic opportunity ID has conflicting coordinates")
            continue
        seen[key] = position
        host = query.query_selected_primary_host(*position, frozen_selected_instances, frozen_selected_types)
        status_counts[host["status"]] += 1
        if host["status"] == "assigned":
            assigned_hosts[host["host"]["locus_key"]] += 1
    if sum(status_counts.values()) != len(seen) or sum(assigned_hosts.values()) > len(seen):
        raise AssertionError("Synthetic opportunity conservation failed")
    return {"synthetic_only": True, "unique_opportunities": len(seen), "status_counts": dict(status_counts),
            "assigned_host_counts": dict(assigned_hosts), "real_Q": "not_measured"}
