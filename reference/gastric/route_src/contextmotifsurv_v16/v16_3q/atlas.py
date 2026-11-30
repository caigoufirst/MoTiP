"""Fixed Q diagnostics from cached D/S, with complete source-region extents.

This renderer never reads WSI, H&E or model inputs.  The whole-slide background
is the already verified O D/S thumbnail; selected source regions are read from
their exact existing atoms.  Every display reduction retains an exact area
audit and is explicitly distinct from the native support and cell carrier.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import hashlib
import html
import json
import math
import os
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from ..v16_3o.geometry_support import ParentSupport


COLORS = np.array([tuple(bytes.fromhex(x)) for x in (
    "1f77b4", "aec7e8", "ff7f0e", "ffbb78", "2ca02c", "98df8a",
    "d62728", "ff9896", "9467bd", "c5b0d5", "8c564b", "c49c94",
    "e377c2", "f7b6d2", "7f7f7f", "c7c7c7", "bcbd22", "dbdb8d",
    "17becf", "9edae5")], dtype=np.uint8)
SHAPES = ("dyad", "open_path", "triangle")
STYLE = """body{font:16px system-ui;max-width:1440px;margin:24px auto;padding:0 18px;color:#17212b}
img{max-width:100%;height:auto} .card img{width:100%;image-rendering:pixelated} .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.card{border:1px solid #ccd3d9;padding:14px;margin:14px 0} table{border-collapse:collapse;font-size:13px;width:100%}
td,th{padding:7px;border:1px solid #ccc;text-align:left;overflow-wrap:anywhere} code{overflow-wrap:anywhere}
.muted{color:#53606d} .absent{background:#f1f3f5} .legend{display:flex;flex-wrap:wrap;gap:8px}
.swatch{display:inline-block;width:15px;height:15px;vertical-align:middle;border:1px solid #666} a{color:#165e97}
"""
RULES = {
    "largest_area_parent": "maximum area_px; tie minimum parent_id",
    "largest_projection_parent": "maximum exact best_score/area_px^2; tie minimum parent_id",
    "highest_degree_parent": "maximum degree; tie minimum parent_id",
    "minimum_id_isolate": "minimum parent_id with degree zero, else absent",
    "minimum_key_dyad": "minimum instance_key with shape dyad, else absent",
    "minimum_key_open_path": "minimum instance_key with shape open_path, else absent",
    "minimum_key_triangle": "minimum instance_key with shape triangle, else absent",
    "minimum_key_old_C_without_Q_edge": "minimum o_pair_key where old_C and not q_edge, else absent",
    "minimum_key_Q_edge_without_old_C_P": "minimum edge_key where neither old_C nor old_P, else absent",
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA:
        return None
    return value


def _write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _page(title, body):
    return ('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width, initial-scale=1"><title>' + html.escape(title) +
            "</title><style>" + STYLE + "</style><body><h1>" + html.escape(title) +
            "</h1>" + body + "</body></html>")


def _legend():
    return '<div class="legend">' + "".join(
        '<span><i class="swatch" style="background:rgb(%d,%d,%d)"></i> S%d</span>' % (*color, state+1)
        for state, color in enumerate(COLORS)) + "</div>"


def _parents(record):
    if "parent_ids" in record:
        values = record["parent_ids"]
        return tuple(sorted(map(int, json.loads(values) if isinstance(values, str) else values)))
    return tuple(sorted((int(record["a"]), int(record["b"]))))


def select_panels(nodes, instances, old_pairs, edge_annotations):
    """Nine frozen slots; panel identity is the actual sorted parent set.

    Inputs are plain records to permit an independent small-fixture check.
    ``instances`` may contain only the minimum-key row for each shape.
    """
    rows = list(nodes)
    if not rows:
        raise ValueError("The authorized slide must contain its original parents")
    chosen = {
        "largest_area_parent": max(rows, key=lambda r: (int(r["area_px"]), -int(r["parent_id"]))),
        "largest_projection_parent": max(rows, key=lambda r: (
            Fraction(int(r["best_score"]), int(r["area_px"]) ** 2), -int(r["parent_id"]))),
        "highest_degree_parent": max(rows, key=lambda r: (int(r["degree"]), -int(r["parent_id"]))),
        "minimum_id_isolate": min((r for r in rows if int(r["degree"]) == 0),
                                  key=lambda r: int(r["parent_id"]), default=None),
    }
    for shape in SHAPES:
        chosen["minimum_key_" + shape] = min((r for r in instances if r["shape"] == shape),
                                            key=lambda r: r["instance_key"], default=None)
    chosen["minimum_key_old_C_without_Q_edge"] = min(
        (r for r in old_pairs if bool(r["old_C"]) and not bool(r["q_edge"])),
        key=lambda r: r["o_pair_key"], default=None)
    chosen["minimum_key_Q_edge_without_old_C_P"] = min(
        (r for r in edge_annotations if not bool(r["old_C"]) and not bool(r["old_P"])),
        key=lambda r: r["edge_key"], default=None)
    slots, panels = [], {}
    for rule, record in chosen.items():
        slot = {"rule": rule, "selection_rule": RULES[rule], "status": "absent" if record is None else "present"}
        if record is not None:
            ids = (int(record["parent_id"]),) if rule in tuple(RULES)[:4] else _parents(record)
            panel_id = "parents_" + "_".join(map(str, ids))
            slot.update(parent_ids=list(ids), panel_id=panel_id, object_key=next(
                (str(record[k]) for k in ("instance_key", "o_pair_key", "edge_key", "node_key") if k in record), panel_id))
            panel = panels.setdefault(panel_id, {"panel_id": panel_id, "parent_ids": list(ids), "rules": [], "records": []})
            panel["rules"].append(rule)
            panel["records"].append(_jsonable(record))
        slots.append(slot)
    assert len(slots) == 9
    return slots, list(panels.values())


def _minimum_instances(catalogue):
    best = {}
    for shard in sorted((catalogue / "instances").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                shape = row["shape"]
                if shape not in best or row["instance_key"] < best[shape]["instance_key"]:
                    best[shape] = row
    return list(best.values())


def _old_thumbnail(task, support, out):
    o_root = Path(task["o_output_dir"]).parents[3]
    metadata_path = o_root / "atlas" / "complete.json"
    metadata = json.loads(metadata_path.read_text())
    if metadata["status"] != "complete" or not metadata["exact_support_atlas"]:
        raise ValueError("O cached D/S atlas lacks its completed exact-support receipt")
    rows = [r for r in metadata["patient_overviews"] if r["patient_id"] == task["patient_id"]]
    if len(rows) != 1:
        raise ValueError("O D/S overview patient binding is not unique")
    row = rows[0]
    path = Path(row["image"])
    scale = int(row["display_bin_pixels"])
    if int(row["D_pixels"]) != int(task["support_pixels"]):
        raise ValueError("O D/S overview area binding differs from this source")
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if rgb.shape[:2] != tuple(math.ceil(int(v) / scale) for v in support.shape):
        raise ValueError("O D/S overview extent differs from the PackedD coordinate frame")
    shutil.copyfile(path, out / "whole_D_states.png")
    return rgb, scale, {"source_path": str(path), "source_sha256": _sha(path),
        "source_receipt": str(metadata_path), "source_receipt_sha256": _sha(metadata_path),
        "origin_px": list(support.origin_px), "native_shape_yx": list(support.shape),
        "display_shape_yx": list(rgb.shape[:2]), "display_bin_pixels": scale,
        "D_pixels": int(row["D_pixels"]), "image_role": "cached_exact_D_S_display_only", "H_and_E": "NA"}


def _source_bins(task, support, wanted, scale, width, nodes):
    """Read selected regions' complete atoms once per anchor cell, no full CCL."""
    atoms = pd.read_parquet(Path(task["o_output_dir"]) / "support" / "atoms.parquet")
    windows = pd.read_parquet(Path(task["o_output_dir"]) / "compact" / "windows.parquet",
                              columns=["i", "j", "x0", "y0"])
    bases = {(int(r.x0) - 448 * int(r.i), int(r.y0) - 448 * int(r.j)) for r in windows.itertuples(index=False)}
    if len(bases) != 1:
        raise ValueError("O windows do not bind one fixed anchor grid")
    bx, by = bases.pop()
    subset = atoms[atoms.region_id.isin(wanted)]
    if set(map(int, subset.region_id)) != set(wanted):
        raise ValueError("Some diagnostic parents lack source atoms")
    selected = defaultdict(list)
    for atom in subset.to_dict("records"):
        selected[(int(atom["cell_j"]), int(atom["cell_i"]))].append(atom)
    chunks = defaultdict(list)
    audit = []
    ox, oy = support.origin_px
    for (j, i), records in sorted(selected.items()):
        x0, y0 = bx + i * 448, by + j * 448
        labels = support.read_global(y0, y0 + 448, x0, x0 + 448)
        for atom in records:
            rid = int(atom["region_id"])
            yy, xx = np.where(labels == rid)
            area, xm, ym = len(xx), int((2 * (xx + x0) + 1).sum()), int((2 * (yy + y0) + 1).sum())
            if (area, xm, ym) != (int(atom["area_px"]), int(atom["x_moment2"]), int(atom["y_moment2"])):
                raise AssertionError("Atlas exact source atom area/moments differ from O")
            indexes = ((yy + y0 - oy) // scale) * width + (xx + x0 - ox) // scale
            indexes, counts = np.unique(indexes, return_counts=True)
            chunks[rid].append((indexes, counts))
            audit.append({"parent_id": rid, "atom_id": int(atom["atom_id"]), "area_px": area,
                          "x_moment2": xm, "y_moment2": ym, "status": "exact_cache_match"})
    result = {}
    for rid in sorted(wanted):
        ids = np.concatenate([p[0] for p in chunks[rid]])
        counts = np.concatenate([p[1] for p in chunks[rid]])
        order = np.argsort(ids, kind="stable")
        ids, counts = ids[order], counts[order]
        starts = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1])]
        result[rid] = (ids[starts], np.add.reduceat(counts, starts))
        if int(result[rid][1].sum()) != int(nodes[rid]["area_px"]):
            raise AssertionError("Selected complete parent source area does not conserve")
    return result, audit


def _xy(node):
    return float(node["rep_x_px"]) + .5, float(node["rep_y_px"]) + .5


def _draw_graph(rgb, nodes, edges, box, scale, selected=(), labels=False):
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box
    present = {rid for rid, row in nodes.items() if x0 <= _xy(row)[0] < x1 and y0 <= _xy(row)[1] < y1}
    selected = set(selected)
    def point(rid):
        x, y = _xy(nodes[rid])
        return ((x - x0) / scale, (y - y0) / scale)
    for edge in edges:
        a, b = int(edge["a"]), int(edge["b"])
        if a in present and b in present:
            draw.line([point(a), point(b)], fill=(32, 52, 67), width=2 if {a, b} <= selected else 1)
    # Crosses and dashed lines are area-centroid projections, never graph edges.
    for rid in sorted(selected):
        row = nodes[rid]
        if "area_centroid_x_um" not in row or "area_centroid_y_um" not in row:
            continue
        cx = 2 * float(row["area_centroid_x_um"])
        cy = 2 * float(row["area_centroid_y_um"])
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        cross = ((cx-x0)/scale, (cy-y0)/scale)
        if rid in present:
            start = np.array(point(rid), dtype=float)
            end = np.array(cross, dtype=float)
            length = float(np.linalg.norm(end-start))
            if length:
                for t in np.arange(0, length, 8):
                    p0, p1 = start+(end-start)*t/length, start+(end-start)*min(t+4,length)/length
                    draw.line([tuple(p0), tuple(p1)], fill=(255,255,255), width=3)
                    draw.line([tuple(p0), tuple(p1)], fill=(15,15,15), width=1)
        x, y = cross
        draw.line((x-4,y,x+4,y), fill=(255,255,255), width=3)
        draw.line((x,y-4,x,y+4), fill=(255,255,255), width=3)
        draw.line((x-4,y,x+4,y), fill=(10,10,10), width=1)
        draw.line((x,y-4,x,y+4), fill=(10,10,10), width=1)
    for rid in sorted(present, key=lambda r: (r in selected, r)):
        x, y = point(rid)
        radius = 4 if rid in selected else (2 if scale > 1 else 3)
        color = tuple(map(int, COLORS[int(nodes[rid]["state"])]))
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color,
                     outline=(0, 0, 0) if rid in selected else (255, 255, 255), width=1)
        if labels and rid in selected:
            draw.text((x + 6, y + 3), str(rid), fill=(0, 0, 0), stroke_width=1, stroke_fill=(255,255,255))
    return image, sorted(present)


def _raster(support, box):
    x0, y0, x1, y1 = map(int, box)
    labs = support.read_global(y0, y1, x0, x1)
    rgb = np.full((*labs.shape, 3), 250, dtype=np.uint8)
    for rid in np.unique(labs[labs >= 0]):
        rgb[labs == rid] = COLORS[support.states[int(rid)]]
    return rgb, labs


def _bbox(nodes, ids):
    return [min(int(nodes[r]["x0_px"]) for r in ids), min(int(nodes[r]["y0_px"]) for r in ids),
            max(int(nodes[r]["x1_px"]) for r in ids), max(int(nodes[r]["y1_px"]) for r in ids)]


def _source_image(background, bins, nodes, ids, origin, scale):
    h, w = background.shape[:2]
    full = np.asarray(background, dtype=np.float64)
    faded = (full * .14 + 250 * .86).astype(np.uint8).reshape(-1, 3)
    total = np.zeros(h*w, dtype=np.int64)
    weighted = np.zeros((h*w, 3), dtype=np.int64)
    for rid in ids:
        idx, counts = bins[rid]
        total[idx] += counts
        weighted[idx] += counts[:, None] * COLORS[int(nodes[rid]["state"])]
    active = total > 0
    faded[active] = (weighted[active] / total[active, None]).astype(np.uint8)
    outline = active.reshape(h, w) & ~binary_erosion(active.reshape(h, w), border_value=0)
    faded[outline.ravel()] = [55, 55, 55]
    source_box = _bbox(nodes, ids)
    ox, oy = origin
    cx0 = max(0, (source_box[0]-ox)//scale - 3)
    cy0 = max(0, (source_box[1]-oy)//scale - 3)
    cx1 = min(w, math.ceil((source_box[2]-ox)/scale) + 3)
    cy1 = min(h, math.ceil((source_box[3]-oy)/scale) + 3)
    crop = faded.reshape(h, w, 3)[cy0:cy1, cx0:cx1]
    display_box = [ox + cx0*scale, oy + cy0*scale, ox + cx1*scale, oy + cy1*scale]
    if int(total.sum()) != sum(int(nodes[r]["area_px"]) for r in ids):
        raise AssertionError("Source panel parent union area not conserved")
    return crop, source_box, display_box, int(total.sum())


def _node_table(nodes, ids):
    headers = ("parent", "S", "source area µm²", "degree", "projection µm", "atom component px", "fraction of atom / parent", "source bbox px")
    body = "<table><tr>" + "".join("<th>"+h+"</th>" for h in headers) + "</tr>"
    for rid in ids:
        r = nodes[rid]
        vals = [rid, "S"+str(int(r["state"])+1), int(r["area_px"])*.25, r["degree"], r["projection_distance_um"],
                r.get("atom_fragment_area_px", "NA"),
                str(r.get("atom_fragment_fraction", "NA")) + " / " + str(r.get("atom_fragment_parent_area_fraction", "NA")),
                [r[k] for k in ("x0_px", "y0_px", "x1_px", "y1_px")]]
        body += "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in vals) + "</tr>"
    return body + "</table>"


def make_atlas(tasks, result_dir):
    """Create all three overviews and the frozen diagnostic slots, then return receipt."""
    result_dir = Path(result_dir)
    out = result_dir / "atlas"
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(tasks, pd.DataFrame):
        tasks = tasks.to_dict("records")
    tasks = list(tasks)
    slides, all_slots = [], []
    for task in tasks:
        slide_dir = result_dir / "slides" / task["wsi_id"]
        catalogue = slide_dir / "catalogue"
        node_records = pd.read_parquet(slide_dir / "nodes.parquet").to_dict("records")
        for r in node_records:
            r.setdefault("parent_id", r.get("region_id", r.get("node_id")))
            r.setdefault("state", r.get("S"))
        nodes = {int(r["parent_id"]): r for r in node_records}
        edges = pd.read_parquet(slide_dir / "edges.parquet").to_dict("records")
        old_pairs = pd.read_parquet(catalogue / "o_dyad_pairs_to_q.parquet").to_dict("records")
        annotations = pd.read_parquet(catalogue / "edge_O_annotations.parquet").to_dict("records")
        slots, panels = select_panels(node_records, _minimum_instances(catalogue), old_pairs, annotations)
        directory = out / task["patient_id"]
        directory.mkdir(exist_ok=True)
        support = ParentSupport(task)
        background, scale, binding = _old_thumbnail(task, support, directory)
        h, w = background.shape[:2]
        ox, oy = support.origin_px
        whole_box = [ox, oy, ox+w*scale, oy+h*scale]
        overview, overview_ids = _draw_graph(background, nodes, edges, whole_box, scale)
        if set(overview_ids) != set(nodes):
            raise AssertionError("The full Q overview omitted graph representatives")
        overview.save(directory / "whole_point_graph.png")
        _write_json(directory / "background_binding.json", binding)
        wanted = {r for p in panels for r in p["parent_ids"]}
        bins, audits = _source_bins(task, support, wanted, scale, w, nodes)
        pd.DataFrame(audits).to_parquet(directory / "source_atom_render_audit.parquet", index=False)
        render_parent_ids = sorted(wanted)
        render_lengths = [len(bins[r][0]) for r in render_parent_ids]
        np.savez_compressed(directory / "source_render_bins.npz",
            parent_ids=np.array(render_parent_ids, dtype=np.int64),
            offsets=np.r_[0, np.cumsum(render_lengths)].astype(np.int64),
            bin_ids=np.concatenate([bins[r][0] for r in render_parent_ids]),
            counts=np.concatenate([bins[r][1] for r in render_parent_ids]),
            display_shape_yx=np.array([h,w], dtype=np.int64),
            display_bin_pixels=np.array(scale, dtype=np.int64),
            origin_px=np.array(support.origin_px, dtype=np.int64))
        point_details = {}
        for rid in sorted(wanted):
            row = nodes[rid]
            px, py = int(row["rep_x_px"]), int(row["rep_y_px"])
            box = [px-224, py-224, px+224, py+224]
            raster, labs = _raster(support, box)
            if int(labs[224, 224]) != rid:
                raise AssertionError("The displayed representative is outside its exact parent D")
            im, shown = _draw_graph(raster, nodes, edges, box, 1, selected=[rid], labels=True)
            filename = f"point_parent_{rid}.png"
            im.save(directory / filename)
            point_details[rid] = {"file": filename, "box_px": box, "native_pixel_um": .5,
                "point_parent_id": rid, "point_D_owner": int(labs[224,224]), "visible_point_ids": shown,
                "area_centroid_um": [row.get("area_centroid_x_um"), row.get("area_centroid_y_um")],
                "centroid_in_crop": (box[0] <= 2*float(row["area_centroid_x_um"]) < box[2] and
                                     box[1] <= 2*float(row["area_centroid_y_um"]) < box[3])}
        slide_body = '<p><a href="../index.html">Q图册入口</a> · H&amp;E = NA</p>'
        slide_body += '<p>真实D/S缓存底图；点表示region中的固定位置，线仅表示≤224 µm的点近邻。每个parent恰一个点，保留孤点。图例S1–S20对应冻结原始state=0–19，未重命名或合并状态。</p>'
        slide_body += _legend() + '<p><a href="whole_point_graph.png"><img src="whole_point_graph.png"></a></p>'
        slide_body += '<p>下列9个诊断槽按事前规则选择；极值是描述性诊断，不能代表无偏样本或科学成功。同一parent集合只显示一个面板。</p><table><tr><th>规则</th><th>状态/对象</th></tr>'
        for slot in slots:
            target = ('<a href="#' + slot["panel_id"] + '">' + html.escape(str(slot["parent_ids"])) + '</a>') if slot["status"] == "present" else 'absent'
            slide_body += '<tr><td>' + html.escape(slot["rule"]) + '</td><td>' + target + '</td></tr>'
            slot.update(patient_id=task["patient_id"], wsi_id=task["wsi_id"])
        slide_body += '</table>'
        for panel in panels:
            ids, panel_id = panel["parent_ids"], panel["panel_id"]
            crop, source_box, display_box, area = _source_image(background, bins, nodes, ids, support.origin_px, scale)
            source_image, _ = _draw_graph(crop, {r: nodes[r] for r in ids}, edges, display_box, scale, ids, labels=True)
            source_file = panel_id + "_complete_source.png"
            source_image.save(directory / source_file)
            points = np.array([_xy(nodes[r]) for r in ids])
            local_box = [math.floor(points[:,0].min())-448, math.floor(points[:,1].min())-448,
                         math.ceil(points[:,0].max())+448, math.ceil(points[:,1].max())+448]
            if max(local_box[2]-local_box[0], local_box[3]-local_box[1]) <= 1800:
                local_rgb, _ = _raster(support, local_box)
                local_scale, local_mode = 1, "exact_native_D_S"
            else:
                ix0, iy0 = max(0, (local_box[0]-ox)//scale), max(0, (local_box[1]-oy)//scale)
                ix1, iy1 = min(w, math.ceil((local_box[2]-ox)/scale)), min(h, math.ceil((local_box[3]-oy)/scale))
                local_rgb = background[iy0:iy1, ix0:ix1]
                local_box = [ox+ix0*scale, oy+iy0*scale, ox+ix1*scale, oy+iy1*scale]
                local_scale, local_mode = scale, "cached_D_S_bin_display; individual_points_have_native_crops"
            local_image, visible = _draw_graph(local_rgb, nodes, edges, local_box, local_scale, ids, labels=True)
            local_file = panel_id + "_point_neighborhood.png"
            local_image.save(directory / local_file)
            panel.update(source_bbox_px=source_box, source_display_bbox_px=display_box,
                source_area_px=area, source_display_bin_pixels=scale, source_image=source_file,
                local_bbox_px=local_box, local_display_bin_pixels=local_scale, local_display_mode=local_mode,
                local_image=local_file, visible_local_point_ids=visible,
                point_details=[point_details[r] for r in ids], support_role="source_region_union",
                cell_carrier_defined=False, unique_cell_host_status="cell_carrier_not_defined", H_and_E="NA")
            slide_body += '<div class="card" id="' + panel_id + '"><h2>' + html.escape(panel_id) + '</h2>'
            slide_body += '<p>选中规则：' + html.escape(', '.join(panel["rules"])) + '</p>' + _node_table(nodes, ids)
            slide_body += '<p>完整来源D并集：' + str(area*.25) + ' µm²；完整extent（0.5µm像素坐标）：' + str(source_box) + '。颜色=具体S，深色细轮廓=占据显示bin的真实来源边缘；背景淡化。黑色十字=面积质心，虚线=到代表点的投影，实线=点图边。来源支持不是cell carrier。</p>'
            slide_body += '<div class="grid"><div><h3>完整来源support / extent</h3><a href="' + source_file + '"><img src="' + source_file + '"></a><p>显示bin ' + str(scale*.5) + ' µm；每bin面积来自全部真实D像素。</p></div>'
            slide_body += '<div><h3>代表点邻域</h3><a href="' + local_file + '"><img src="' + local_file + '"></a><p>显示bin ' + str(local_scale*.5) + ' µm；图边只依据224 µm整数半径判据。</p></div></div>'
            slide_body += '<div class="grid">'
            for rid in ids:
                detail = point_details[rid]
                slide_body += '<div><h3>parent ' + str(rid) + '：代表点原生D局部</h3><a href="' + detail["file"] + '"><img src="' + detail["file"] + '"></a><p>固定224 µm方形；0.5 µm原生D，黑边圆点为固定代表。空白孔洞和小片段保持。面积质心' + ('在本裁图内。' if detail["centroid_in_crop"] else '在本裁图外，见全来源图。') + '</p></div>'
            slide_body += '</div><details><summary>完整实例/对照记录与角度状态</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">' + html.escape(json.dumps(panel["records"], ensure_ascii=False, indent=2, default=_jsonable)) + '</pre></details></div>'
        slide_body += '<p>支持角色 source_region_union；cell_carrier_defined=false；unique_cell_host_status=cell_carrier_not_defined。H&amp;E=NA；三角仅表示三条点近邻边，不等于真实三域交汇。</p>'
        (directory / "index.html").write_text(_page(task["wsi_id"] + " · Q固定诊断", slide_body))
        _write_json(directory / "panels.json", panels)
        _write_json(directory / "selection_slots.json", slots)
        all_slots.extend(slots)
        slides.append({"patient_id": task["patient_id"], "wsi_id": task["wsi_id"],
            "nodes": len(nodes), "edges": len(edges), "slots": len(slots), "panels": len(panels),
            "present_slots": sum(s["status"] == "present" for s in slots),
            "selected_parents": len(wanted), "audited_source_atoms": len(audits),
            "audited_unique_parent_D_pixels": int(sum(nodes[r]["area_px"] for r in wanted)),
            "overview": str(directory / "whole_point_graph.png"), "H_and_E": "NA"})
        print(json.dumps({"atlas_slide": task["patient_id"], "panels": len(panels), "status": "complete"}), flush=True)
    body = '<p>三张原G baseline；固定224 µm全片点图。背景为既有真实D/具体S缓存；H&amp;E=NA。每片9个事前定义诊断槽，同parent集合合并，缺项保留absent。</p>'
    body += '<p>全来源D支持用于追溯实例；最终cell carrier未定义，真实Q/O/F未在本轮测量。固定极值面板不能用于宣称科学有效或无偏覆盖。</p>' + _legend() + '<div class="grid">'
    for row in slides:
        pid = row["patient_id"]
        body += '<div class="card"><h2><a href="' + pid + '/index.html">' + pid + '</a></h2><a href="' + pid + '/index.html"><img src="' + pid + '/whole_point_graph.png"></a><p>' + str(row["nodes"]) + ' nodes · ' + str(row["edges"]) + ' edges · ' + str(row["panels"]) + ' merged panels</p></div>'
    body += '</div><p><a href="selection_slots.json">全部27槽及absent记录</a> · <a href="complete.json">完成回执</a></p>'
    (out / "index.html").write_text(_page("V16-3Q 域内代表点与真实来源图册", body))
    _write_json(out / "selection_slots.json", all_slots)
    receipt = {"status": "complete", "slides": slides, "slide_count": len(slides),
        "selection_slot_count": len(all_slots), "panel_count": sum(r["panels"] for r in slides),
        "present_slot_count": sum(r["present_slots"] for r in slides), "selection_rules": RULES,
        "same_parent_set_panels_merged": True, "absent_slots_preserved": True,
        "H_and_E": "NA", "support_role": "source_region_union", "cell_carrier_defined": False,
        "unique_cell_host_status": "cell_carrier_not_defined", "whole_slide_background": "verified_O_cached_D_S",
        "selected_source_atoms_rechecked_from_PackedD": True, "new_WSI_or_RGB_reads": False}
    _write_json(out / "complete.json", receipt)
    return receipt
