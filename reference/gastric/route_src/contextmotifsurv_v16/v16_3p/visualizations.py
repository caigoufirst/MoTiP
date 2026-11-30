"""Stable-ID P engineering figures using only this run's persisted tile RGB."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import html
import json

import numpy as np
import pyarrow.parquet as pq

from . import selections as s

RULE = s.MANIFEST.parent / "visualization_rule.json"
ATLAS = s.RESULT / "atlas"


def freeze_visualization_rule():
    rule = {"schema": "v16_3p_stable_id_engineering_visualization_v1", "frozen": True,
        "namespace": s.NAMESPACE, "wsi_id": s.WSI,
        "frozen_selection_manifest_sha256": s.sha256(s.MANIFEST / "selection_manifests.jsonl"),
        "topology_examples": "minimum opportunity_id UTF-8 bytes per dyad/open_path/triangle",
        "unique_and_ambiguous_examples": "minimum (selection_id, opportunity_id) UTF-8 bytes over all 7705 frozen selections",
        "outside_example": "minimum opportunity_id among invalid_support barycenters",
        "six_pair_examples": "per frozen pair minimum opportunity_id among opportunities with at least one selected locus; no replacement on absence",
        "RGB_source": "only P raw_tiles/<tile_id>/assets.npz rgb and corresponding tile.json affine",
        "RGB_overlap_display_priority": "lowest canonical tile_ordinal wins overlap; valid content only",
        "display_ROI": "member centroid extrema padded by 20um for display only",
        "selected_by_Q_or_visual_appearance": False,
        "scientific_parameters_changed": False}
    if RULE.exists():
        old = json.loads(RULE.read_text())
        assert {k: v for k, v in old.items() if k != "frozen_UTC"} == rule
        return old
    rule["frozen_UTC"] = s.now()
    s.write_json(RULE, rule)
    return rule


def choose_examples():
    rule = freeze_visualization_rule()
    complete_path = s.RESULT / "opportunities/complete.json"
    complete = json.loads(complete_path.read_text())
    assert complete["status"] == "complete" and complete["wsi_id"] == s.WSI
    minima = {}
    by_atom = {}
    scanned = 0
    for file in sorted((s.RESULT / "opportunities/shards").glob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=16384):
            for row in batch.to_pylist():
                scanned += 1
                oid = row["opportunity_id"]
                key = "topology_" + row["cell_topology"]
                if key not in minima or oid < minima[key]["opportunity_id"]:
                    minima[key] = row
                if row["support_status"] == "invalid_support":
                    if "invalid_support" not in minima or oid < minima["invalid_support"]["opportunity_id"]:
                        minima["invalid_support"] = row
                elif row["support_status"] == "complete":
                    aid = int(row["atom_id"])
                    if aid not in by_atom or oid < by_atom[aid]["opportunity_id"]:
                        by_atom[aid] = row
    if scanned != int(complete["opportunity_count"]):
        raise ValueError("visualization opportunity scan did not cover the complete immutable graph")
    sparse = pq.read_table(s.OUT / "sparse_selection_atoms.parquet").to_pylist()
    selected = {}
    pairs = {m["selection_id"] for m in s.load_manifests() if m["selection_family"] == "pair"}
    for row in sparse:
        if row["atom_id"] not in by_atom or not row["input_complete"]:
            continue
        opportunity = by_atom[row["atom_id"]]
        key = (row["selection_id"], opportunity["opportunity_id"])
        category = "unique_host" if row["locus_count"] == 1 else "ambiguous_host"
        if category not in selected or key < selected[category][0]:
            selected[category] = (key, opportunity, row["selection_id"])
        if row["selection_id"] in pairs:
            category = row["selection_id"]
            if category not in selected or opportunity["opportunity_id"] < selected[category][1]["opportunity_id"]:
                selected[category] = (key, opportunity, row["selection_id"])
    slots = []
    for category in ("topology_dyad", "topology_open_path", "topology_triangle", "unique_host", "ambiguous_host", "invalid_support", *sorted(pairs)):
        if category in minima:
            slots.append({"slot": category, "status": "present", "opportunity": minima[category], "selection_id": None})
        elif category in selected:
            _, row, sid = selected[category]
            slots.append({"slot": category, "status": "present", "opportunity": row, "selection_id": sid})
        else:
            slots.append({"slot": category, "status": "absent", "reason": "no_opportunity_matching_the_frozen_display_rule", "selection_id": category if category in pairs else None})
    result = {"schema": "v16_3p_engineering_example_selection_v1", "status": "complete", "rule": rule,
        "opportunity_complete_sha256": s.sha256(complete_path), "scanned_opportunities": scanned,
        "selected_by_Q": False, "slots": slots, "UTC": s.now()}
    s.write_json(ATLAS / "example_selection.json", result)
    return result


def _physical_rgb(ax, box, tile_rows):
    xmin, ymin, xmax, ymax = box
    ax.set_facecolor("#d7e5ed")  # Unread display margin differs from observed white RGB.
    source = []
    candidates = [r for r in tile_rows if r["actual_x0_um"] < xmax and r["actual_x1_um"] > xmin
                  and r["actual_y0_um"] < ymax and r["actual_y1_um"] > ymin]
    for row in sorted(candidates, key=lambda r: int(r["tile_ordinal"]), reverse=True):
        directory = s.RESULT / "raw_tiles" / row["tile_id"]
        if not (directory / "complete.json").exists():
            raise ValueError("visualization encountered an incomplete raw tile")
        actual = json.loads((directory / "tile.json").read_text())
        assert actual["tile_id"] == row["tile_id"]
        with np.load(directory / "assets.npz", allow_pickle=False) as archive:
            rgb = archive["rgb"]
        ox, oy = int(actual["content_offset_x"]), int(actual["content_offset_y"])
        vw, vh = int(actual["resize_width"]), int(actual["resize_height"])
        content = rgb[oy:oy + vh, ox:ox + vw]
        assert content.shape == (vh, vw, 3)
        extent = [actual["actual_x0_um"], actual["actual_x1_um"], actual["actual_y1_um"], actual["actual_y0_um"]]
        ax.imshow(content, extent=extent, interpolation="nearest", origin="upper")
        source.append({"tile_id": row["tile_id"], "assets": str(directory / "assets.npz"),
                       "tile_affine": str(directory / "tile.json"), "valid_content_shape": list(content.shape),
                       "actual_extent_um": extent})
    return source


def build_atlas():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from .graph_opportunities import OAtomOracle
    examples = choose_examples()
    graph = json.loads((s.RESULT / "graph/complete.json").read_text())
    node_table = pq.read_table(s.RESULT / "graph/nodes.parquet").to_pandas().set_index("cell_index", drop=False)
    edges = np.load(s.RESULT / "graph/edges.npy", mmap_mode="r")
    tiles = pq.read_table(s.MANIFEST.parent / "tiles.parquet").to_pylist()
    sparse = pq.read_table(s.OUT / "sparse_selection_atoms.parquet").to_pylist()
    lookup = {(r["selection_id"], r["atom_id"]): r for r in sparse}
    oracle = OAtomOracle.from_br()
    ATLAS.mkdir(parents=True, exist_ok=True)
    completed = []
    for slot in examples["slots"]:
        if slot["status"] == "absent":
            completed.append(slot)
            continue
        opportunity = slot["opportunity"]
        ids = [int(opportunity[k]) for k in ("a", "b", "c") if int(opportunity[k]) >= 0]
        members = node_table.loc[ids]
        assert list(members.cell_id) == opportunity["cell_ids"]
        assert opportunity["graph_version"] == graph["graph_version"]
        xy = members[["x_um", "y_um"]].to_numpy(np.float64)
        center = [float(opportunity["center_x_um"]), float(opportunity["center_y_um"])]
        assert np.array_equal(xy.mean(axis=0), center)
        box = [float(xy[:, 0].min() - 20), float(xy[:, 1].min() - 20), float(xy[:, 0].max() + 20), float(xy[:, 1].max() + 20)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
        sources = _physical_rgb(axes[0], box, tiles)
        # Exact half-open 0.5um D/atom raster for the local display area.
        x0, y0, x1, y1 = int(np.floor(box[0] * 2)), int(np.floor(box[1] * 2)), int(np.ceil(box[2] * 2)), int(np.ceil(box[3] * 2))
        yy, xx = np.indices((y1 - y0, x1 - x0), np.int64)
        atoms, status = oracle.query_grid(xx + x0, yy + y0)
        color = np.zeros(atoms.shape, np.uint8)
        color[status == 0] = 1
        color[status == 2] = 4
        sid = slot["selection_id"]
        if sid:
            for aid in np.unique(atoms[status == 0]):
                rec = lookup.get((sid, int(aid)))
                if rec is not None:
                    color[atoms == aid] = 2 if rec["locus_count"] == 1 else 3
            host = s.query_atom_owner(opportunity["atom_id"], sid)
        else:
            host = {"status": opportunity["support_status"], "atom_id": opportunity["atom_id"], "selection_id": None}
        axes[1].imshow(color, extent=[x0 / 2, x1 / 2, y1 / 2, y0 / 2], interpolation="nearest",
                       origin="upper", vmin=0, vmax=4, cmap=ListedColormap(["white", "#c5c9cd", "#98ca7a", "#ee9c82", "#ac92d1"]))
        member_edges = []
        for a, b in combinations(ids, 2):
            aa, bb = min(a, b), max(a, b)
            if np.any((edges[:, 0] == aa) & (edges[:, 1] == bb)):
                member_edges.append([aa, bb])
                coords = node_table.loc[[aa, bb], ["x_um", "y_um"]].to_numpy()
                for ax in axes:
                    ax.plot(coords[:, 0], coords[:, 1], color="#00a2cc", linewidth=1.6)
        assert len(member_edges) == {"dyad": 1, "open_path": 2, "triangle": 3}[opportunity["cell_topology"]]
        for index, row in members.iterrows():
            if "contour_global_json" in row:
                contour = np.asarray(json.loads(row["contour_global_json"]), np.float64)
                axes[0].plot(np.r_[contour[:, 0], contour[0, 0]], np.r_[contour[:, 1], contour[0, 1]], color="#ffe66d", linewidth=0.8)
            for ax in axes:
                ax.scatter([row.x_um], [row.y_um], s=25, color="#00a2cc", edgecolors="black", linewidths=0.4, zorder=5)
                ax.annotate(str(index), (row.x_um, row.y_um), xytext=(3, 3), textcoords="offset points", fontsize=7)
        for ax in axes:
            ax.scatter([center[0]], [center[1]], marker="*", s=110, color="#ce1b76", edgecolors="white", linewidths=0.6, zorder=6)
            ax.set_xlim(box[0], box[2])
            ax.set_ylim(box[3], box[1])
            ax.set_aspect("equal")
            ax.set_xlabel("Global x (um)")
            ax.set_ylabel("Global y (um)")
            ax.ticklabel_format(useOffset=False, axis="both")
        axes[0].set_title("Saved CellViT input RGB + physical cell graph", fontsize=10)
        axes[1].set_title("Exact D: gray / unique host: green / ambiguous: coral" if sid else "Exact half-open D (gray); exterior (white)", fontsize=10)
        fig.suptitle(slot["slot"] + " | " + opportunity["cell_topology"] + " | " + host["status"], fontsize=11)
        stem = slot["slot"]
        fig.savefig(ATLAS / (stem + ".png"), dpi=160)
        plt.close(fig)
        evidence = {**slot, "image": stem + ".png", "ROI_um": box, "member_cell_indices": ids,
            "member_cells": [{"cell_index": int(r.cell_index), "cell_id": r.cell_id, "raw_id": r.raw_id,
                              "tile_id": r.tile_id, "x_um": float(r.x_um), "y_um": float(r.y_um)} for r in members.itertuples()],
            "induced_member_edges": member_edges, "host": host, "RGB_sources": sources,
        "display_interpolation": "nearest; physical extents from actual readbox affine", "unread_RGB_margin_color": "#d7e5ed", "selected_by_Q": False}
        s.write_json(ATLAS / (stem + ".json"), evidence)
        completed.append(evidence)
    items = []
    for row in completed:
        title = html.escape(row["slot"])
        if row["status"] == "absent":
            items.append(f"<section><h2>{title}</h2><p>无满足已冻结展示规则的实例；未替换选择。</p></section>")
        else:
            oid = html.escape(row["opportunity"]["opportunity_id"])
            sid = html.escape(row["selection_id"] or "未指定选择：仅展示拓扑/D")
            items.append(f'<section><h2>{title}</h2><p>{oid}<br>{sid}</p><img src="{row["image"]}" style="max-width:100%"><p><a href="{row["slot"]}.json">完整ID、真实坐标、图边、host及RGB来源</a></p></section>')
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>P BR无色机会工程图册</title><style>body{font:15px sans-serif;max-width:1250px;margin:2em auto;padding:0 1em}section{border-top:1px solid #ddd;margin:2em 0;padding-top:1em}p{overflow-wrap:anywhere}</style><h1>P BR无色机会工程图册</h1><p>实例按事前冻结稳定ID规则取得，只用本次raw_tiles存档RGB及实际物理affine。蓝线为完整图中的机会诱导边，粉星为成员质心均值；背景均为精确0.5µm D查询。工程例不证明组织/细胞生物学有效性，不据Q换例，O/F未测。</p>' + "".join(items) + "</html>"
    (ATLAS / "index.html").write_text(page)
    result = {"status": "complete", "rule": examples["rule"],
        "slots": len(completed), "present": sum(r["status"] == "present" for r in completed),
        "absent": [r["slot"] for r in completed if r["status"] == "absent"],
        "RGB_only_from_P_raw_tiles": True, "new_WSI_read": False, "selected_by_Q": False,
        "metadata_files": [r["slot"] + ".json" for r in completed if r["status"] == "present"], "UTC": s.now()}
    s.write_json(ATLAS / "complete.json", result)
    return result
