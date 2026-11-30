"""Independent checks of the new combined catalogue, exact PNGs and links."""
from collections import Counter, defaultdict
from html.parser import HTMLParser
from itertools import combinations, product
from pathlib import Path
from urllib.parse import unquote, urlsplit
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from . import common as c
from .verify import _connection, _tasks, _directory, _load, _save, LRESULT, VIEWS


def opportunities():
    from .opportunities import enumerate_uncolored_opportunities, count_opportunities
    pairs = list(combinations(range(4), 2))
    total = 0
    for flags in product((0, 1), repeat=6):
        edges = {p for p, flag in zip(pairs, flags) if flag}
        graph = {"patient_id": "synthetic_patient", "wsi_id": "synthetic_wsi", "frozen": True,
                 "complete": True, "exact_D_edges": True, "exact_D_nodes": True,
                 "cells": [{"cell_id": str(i), "x_um": float(i), "y_um": float(i % 2), "color": "a"} for i in range(4)],
                 "edges": [list(map(str, p)) for p in sorted(edges)]}
        expected = {}
        for n in (2, 3):
            for ids in combinations(range(4), n):
                m = sum(p in edges for p in combinations(ids, 2))
                if m >= n - 1:
                    expected[tuple(map(str, ids))] = "dyad" if n == 2 else "triangle" if m == 3 else "open_path"
        actual = list(enumerate_uncolored_opportunities(graph))
        assert len(actual) == len(expected)
        assert {r["cell_ids"]: r["shape"] for r in actual} == expected
        for row in actual:
            assert row["x_um"] == sum(map(int, row["cell_ids"])) / len(row["cell_ids"])
        recolored = {**graph, "cells": [dict(row, color="a" if i % 2 else "b") for i, row in enumerate(graph["cells"])]}
        assert list(enumerate_uncolored_opportunities(recolored)) == actual
        total += len(actual)
    def host(wsi, x, y, selection):
        return {"status": "assigned", "host": {"locus_key": "host_left" if x < 100 else "host_right", "type_key": "same_tissue_type"}}
    def dyad_graph(wsi, number, alternate=False):
        return {"patient_id": "synthetic_patient", "wsi_id": wsi, "frozen": True, "complete": True, "exact_D_edges": True, "exact_D_nodes": True,
                "cells": [{"cell_id": str(i), "x_um": float(i), "y_um": 0., "color": "a" if not alternate or i % 2 else "b"} for i in range(2 * number)],
                "edges": [[str(2 * i), str(2 * i + 1)] for i in range(number)]}
    graphs = [dyad_graph("slice_one", 60), dyad_graph("slice_two", 70, True)]
    target = '["target_absent"]'
    result = count_opportunities(graphs + graphs, host, None, colored_targets={"dyad": [target]})
    assert result["unique_opportunities"] == result["assigned"] == 130
    assert sum(r["Q"] for r in result["host_counts"]) == 130
    rows = result["patient_counts"]
    assert all(r["Q"] == 130 and r["O"] <= 130 for r in rows)
    assert all(r["F"] == math.log2((r["O"] + .5) / (130 - r["O"] + .5)) for r in rows)
    assert next(r for r in rows if r["colored_motif"] == target)["status"] == "measurable_zero"
    small = count_opportunities([graphs[0]], host, None, colored_targets={"dyad": [target]})
    assert all(r["status"] == "Q_below_100" and r["F"] is None for r in small["patient_counts"])
    changed = [{**g, "cells": [dict(row, color="different") for row in g["cells"]]} for g in graphs]
    changed_result = count_opportunities(changed, host, None)
    assert result["slice_counts"] == changed_result["slice_counts"] and result["host_counts"] == changed_result["host_counts"]
    no_color = [{**g, "cells": [dict(row, color=None) for row in g["cells"]]} for g in graphs]
    no_color_result = count_opportunities(no_color, host, None)
    assert no_color_result["assigned"] == 130
    assert all(r["Q"] == 130 and r["O"] is None and r["F"] is None and r["status"] == "cell_dictionary_not_frozen"
               for r in no_color_result["patient_counts"])
    for status in ("ambiguous", "unassigned", "invalid_support", "input_unknown", "primary_context_not_frozen"):
        excluded = count_opportunities([graphs[0]], lambda *args, status=status: {"status": status}, None)
        assert excluded["assigned"] == 0 and excluded["exclusions"][0]["status"] == status and excluded["exclusions"][0]["count"] == 60
    return _save("independent_opportunities.json", {"status": "passed", "four_cell_graphs_exhausted": 64,
        "induced_uncolored_opportunities_checked": total, "duplicate_graph_and_color_invariance": "passed",
        "two_slices_same_type_distinct_hosts_patient_Q": 130, "original_pseudocount_logodds_F": "passed",
        "complete_uncolored_Q_retained_when_cell_dictionary_missing": "passed",
        "valid_zero_vs_Q_below_100": "passed", "all_host_exclusion_reasons": "passed", "synthetic_only": True,
        "real_QOF": "not_measured"})


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ("src", "href") and value:
                self.links.append(value)


def verify_delivery():
    from .compact import CompactReader
    catalogue, atlas = c.RESULT / "catalogue", c.RESULT / "atlas"
    assert _load(catalogue / "complete.json")["status"] == "complete"
    assert _load(atlas / "complete.json")["status"] == "complete"
    conn = _connection(catalogue / "catalogue.sqlite")
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT count(*) FROM loci").fetchone()[0] == 111919
    assert conn.execute("SELECT count(*) FROM types").fetchone()[0] == 7693
    assert conn.execute("SELECT count(*) FROM type_patient_support").fetchone()[0] == 23079
    all_types = {}
    checked_loci, checked_source_shards = 0, set()
    for task in _tasks():
        directory = _directory(task)
        reader = CompactReader(directory / "compact")
        all_types.update(reader.types)
        area = np.load(directory / "support/footprint_area_px.npy", mmap_mode="r")
        components = np.load(directory / "support/footprint_components.npy", mmap_mode="r")
        bbox = np.load(directory / "support/footprint_bbox_px.npy", mmap_mode="r")
        types = np.load(directory / "support/locus_type_numeric.npy", mmap_mode="r")
        rows = list(conn.execute("SELECT * FROM loci WHERE wsi_id=? ORDER BY locus_id", (task["wsi_id"],)))
        assert len(rows) == int(reader.summary["loci"])
        obs, loc = Counter(), Counter()
        for lid, row in enumerate(rows):
            assert row["locus_id"] == lid and row["patient_id"] == task["patient_id"]
            assert row["footprint_area_px"] == int(area[lid])
            assert row["footprint_components"] == int(components[lid])
            assert json.loads(row["bbox_px_json"]) == list(bbox[lid])
            assert row["type_numeric"] == int(types[lid])
            checked_source_shards.add(row["source_shard"])
            assert row["source_shard"] in {s["file"] for s in reader.summary["locus_shards"]}
            obs[row["type_numeric"]] += row["window_count"]
            loc[row["type_numeric"]] += 1
        assert sum(obs.values()) == reader.summary["observations"]
        checked_loci += len(rows)
        support = pd.read_parquet(directory / "support/type_support_summary.parquet").set_index("type_numeric")
        type_patient = [dict(r) for r in conn.execute("SELECT * FROM type_patient_support WHERE patient_id=?", (task["patient_id"],))]
        assert len(type_patient) == 7693
        for row in type_patient:
            typ = row["type_numeric"]
            assert row["observation_count"] == obs[typ] and row["locus_count"] == loc[typ]
            if typ not in reader.types:
                assert not row["present"] and row["catalogue_status"] == "complete_absent_in_processed_WSI"
                assert row["union_area_px"] == 0
            else:
                assert row["present"] and row["catalogue_status"] == "complete"
                for field in support.columns:
                    assert row[field] == support.loc[typ, field]
    assert len(all_types) == 7693
    for row in conn.execute("SELECT * FROM types"):
        assert dict(row) == all_types[row["type_numeric"]]
    for path in checked_source_shards:
        assert Path(path).is_file()
    saved_types = {r["type_numeric"]: r for r in pq.read_table(catalogue / "types.parquet").to_pylist()}
    assert saved_types == all_types
    tp = pd.read_parquet(catalogue / "type_patient_support.parquet")
    sqltp = pd.read_sql_query("SELECT * FROM type_patient_support", conn)
    sqltp["present"] = sqltp.present.astype(bool)
    pd.testing.assert_frame_equal(tp, sqltp, check_dtype=False)
    coverage = pd.read_parquet(catalogue / "type_coverage_three_only.parquet").set_index("type_numeric")
    assert len(coverage) == 7693 and set(coverage.processed_denominator) == {3} and set(coverage.source_denominator) == {356}
    grouped = tp.groupby("type_numeric")
    for typ, rows in grouped:
        row = coverage.loc[typ]
        assert row.present_patients_in_complete_three == int(rows.present.sum())
        assert row.observations == int(rows.observation_count.sum()) and row.loci == int(rows.locus_count.sum())
        assert row.union_area_um2_sum_across_distinct_patients == float(rows.union_area_px.sum() * .25)
        assert row.other_353_status == "not_processed" and row.all_356_motif_coverage == "not_measured"
    source = pd.read_csv(catalogue / "source_356_status.tsv", sep="\t")
    fixed_source = pd.read_csv(c.ROOT / "manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv", sep="\t")
    pd.testing.assert_frame_equal(source[["development_order", "patient_id", "wsi_id"]], fixed_source[["development_order", "patient_id", "wsi_id"]])
    assert len(source) == 356 and not source.patient_id.duplicated().any()
    assert Counter(source.catalogue_status) == {"complete": 3, "not_processed": 353}
    assert set(source[source.catalogue_status == "complete"].patient_id) == set(c.PANEL)
    assert set(source[source.catalogue_status == "not_processed"].motif_presence) == {"NA_not_processed"}

    # The registered palette is duplicated as data here, rather than calling
    # atlas render routines. Ground truth is the read-only L raster by pixel.
    palette = np.array([tuple(bytes.fromhex(x)) for x in ("1f77b4", "aec7e8", "ff7f0e", "ffbb78", "2ca02c", "98df8a", "d62728", "ff9896", "9467bd", "c5b0d5", "8c564b", "c49c94", "e377c2", "f7b6d2", "7f7f7f", "c7c7c7", "bcbd22", "dbdb8d", "17becf", "9edae5")], np.uint8)
    status_colors = np.array([[225, 225, 225], [36, 155, 91], [216, 68, 57], [169, 68, 180]], np.uint8)
    panel = pd.read_csv(c.MANIFEST / "regression_windows_36.tsv", sep="\t")
    reps = pd.read_parquet(atlas / "representative_slots_216.parquet")
    assert len(panel) == 36 and len(reps) == 216 and not reps[["window_id", "view", "node_count"]].duplicated().any()
    state_pngs = conflict_pngs = representative_pngs = representative_slots = 0
    positive_area = 0
    for task in _tasks():
        directory = _directory(task)
        support = directory / "support"
        atoms = pq.read_table(support / "atoms.parquet").to_pylist()
        lookup = {(a["region_id"], a["cell_i"], a["cell_j"]): a["atom_id"] for a in atoms}
        ao = np.load(support / "atom_locus_offsets.npy", mmap_mode="r")
        al = np.memmap(support / "atom_loci.i64", mode="r", dtype=np.int64, shape=(int(ao[-1]),))
        types = np.load(support / "locus_type_numeric.npy", mmap_mode="r")
        lid_keys = {int(r["locus_id"]): r["locus_key"] for r in conn.execute("SELECT locus_id,locus_key FROM loci WHERE wsi_id=?", (task["wsi_id"],))}
        for window in panel[panel.patient_id == task["patient_id"]].to_dict("records"):
            wd = atlas / window["window_id"]
            old = LRESULT / "windows" / window["window_id"] / "G/original"
            labels = np.load(old / "parent_labels.npy", mmap_mode="r")
            states = {int(k): int(v) for k, v in _load(old / "graph.json")["states"].items()}
            image = np.asarray(Image.open(wd / "exact_D_states.png").convert("RGB"))
            expected = np.full((*labels.shape, 3), 250, np.uint8)
            for rid, state in states.items():
                expected[labels == rid] = palette[state]
            assert np.array_equal(image, expected)
            state_pngs += 1
            positive_area += int(np.count_nonzero(labels >= 0))
            memberships = {}
            groups = {(view, n): np.full((*labels.shape, 3), 250, np.uint8) for view in VIEWS for n in (2, 3)}
            for dy in (0, 1):
                for dx in (0, 1):
                    i, j = window["i"] + dx, window["j"] + dy
                    chunk = labels[dy * 448:(dy + 1) * 448, dx * 448:(dx + 1) * 448]
                    for rid in np.unique(chunk[chunk >= 0]):
                        aid = lookup[int(rid), i, j]
                        members = set(map(int, al[int(ao[aid]):int(ao[aid + 1])]))
                        memberships[aid] = members
                        counts = Counter((VIEWS[int(types[lid]) // 1_000_000], 3 if int(types[lid]) % 1_000_000 >= 300_000 else 2) for lid in members)
                        for group, raster in groups.items():
                            index = 3 if not atoms[aid]["input_complete"] else min(counts[group], 2)
                            raster[dy * 448:(dy + 1) * 448, dx * 448:(dx + 1) * 448][chunk == rid] = status_colors[index]
            all_members = set().union(*memberships.values()) if memberships else set()
            for (view, n), raster in groups.items():
                image = np.asarray(Image.open(wd / f"{view}_{n}_conflict.png").convert("RGB"))
                assert np.array_equal(image, raster)
                conflict_pngs += 1
                candidates = [lid for lid in all_members if int(types[lid]) // 1_000_000 == VIEWS.index(view) and
                              (3 if int(types[lid]) % 1_000_000 >= 300_000 else 2) == n]
                row = reps[(reps.window_id == window["window_id"]) & (reps.view == view) & (reps.node_count == n)].iloc[0]
                if not candidates:
                    assert pd.isna(row.locus_id) and row.status == "no_member_locus_in_fixed_window"
                else:
                    lid = min(candidates, key=lid_keys.__getitem__)
                    assert int(row.locus_id) == lid and row.locus_key == lid_keys[lid]
                    original = dict(conn.execute("SELECT * FROM loci WHERE wsi_id=? AND locus_id=?", (task["wsi_id"], lid)).fetchone())
                    assert row.footprint_area_px == original["footprint_area_px"] and row.footprint_components == original["footprint_components"]
                    assert row.window_count == original["window_count"]
                    assert Path(row.overview).is_file()
                    local = np.full((*labels.shape, 3), 250, np.uint8)
                    local[labels >= 0] = [223, 226, 229]
                    for aid, members in memberships.items():
                        if lid not in members:
                            continue
                        atom = atoms[aid]
                        dx, dy = atom["cell_i"] - window["i"], atom["cell_j"] - window["j"]
                        chunk = labels[dy * 448:(dy + 1) * 448, dx * 448:(dx + 1) * 448]
                        local[dy * 448:(dy + 1) * 448, dx * 448:(dx + 1) * 448][chunk == atom["region_id"]] = [217, 115, 38]
                    image = np.asarray(Image.open(wd / f"{view}_{n}_representative.png").convert("RGB"))
                    assert np.array_equal(local, image)
                    representative_pngs += 1
                representative_slots += 1
    links, pages = 0, 0
    for path in sorted(list(atlas.rglob("*.html")) + list(catalogue.rglob("*.html"))):
        parser = _Links()
        parser.feed(path.read_text())
        pages += 1
        for href in parser.links:
            url = urlsplit(href)
            if url.scheme or url.netloc or not url.path:
                continue
            target = (path.parent / unquote(url.path)).resolve()
            assert target.exists(), (path, href)
            links += 1
    conn.close()
    result = {"status": "passed", "combined_catalogue_loci": checked_loci, "combined_types": len(all_types),
              "type_patient_rows_including_true_absence": len(tp), "source_shard_references": len(checked_source_shards),
              "source_denominator": 356, "processed": 3, "not_processed": 353,
              "exact_D_state_PNGs_pixel_equal_to_L": state_pngs, "exact_six_group_conflict_PNGs_pixel_equal": conflict_pngs,
              "fixed_representative_slots": representative_slots, "nonempty_representative_PNGs_pixel_equal": representative_pngs,
              "positive_D_pixels_in_fixed_windows": positive_area, "HTML_pages": pages, "existing_local_links": links,
              "global_thumbnail_raster_repeated": False, "representative_selection": "minimum actual locus_key in group/window; exact area checked",
              "real_QOF": "not_measured"}
    return _save("atlas_catalogue_delivery.json", result)
