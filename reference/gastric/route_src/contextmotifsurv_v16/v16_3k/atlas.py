"""Registered hash-first geometric atlas from existing support caches only.

Baseline RGB is absent and is labelled NA. The complete physical footprint is
drawn with losslessly merged support-row rectangles, not a hull or filled mask.
Display downscaling is explicit; machine support and graph tables remain exact.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .compact import CompactReader, COLUMNS
from .witness import loads_witness, witness_bytes

from . import common as c
from .components import ComponentSupport
from .motifs import VIEWS

STATE_COLORS = ("#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5")


def _sha(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def _rect_merge_add(active, finished, y, intervals):
    """Losslessly merge only identical consecutive-row runs vertically."""
    present = set(intervals)
    for interval in list(active):
        y0, y1 = active[interval]
        if interval not in present or y != y1:
            finished.append((interval[0], y0, interval[1], y1))
            del active[interval]
    for interval in present:
        if interval in active:
            active[interval] = (active[interval][0], y + 1)
        else:
            active[interval] = (y, y + 1)


def _rect_merge_finish(active, finished):
    for (x0, x1), (y0, y1) in active.items():
        finished.append((x0, y0, x1, y1))
    active.clear()


def _merged_row_intervals(intervals):
    result = []
    for x0, x1 in sorted(intervals):
        if result and x0 <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], x1))
        else:
            result.append((x0, x1))
    return result


def _raster_rectangles(array, x0, y0):
    active, output = defaultdict(dict), defaultdict(list)
    for row_index, row in enumerate(array):
        starts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1]
        stops = np.r_[starts[1:], len(row)]
        by_region = defaultdict(list)
        for start, stop in zip(starts, stops):
            region = int(row[start])
            if region >= 0:
                by_region[region].append((int(start) + x0, int(stop) + x0))
        for region in set(active) | set(by_region):
            _rect_merge_add(active[region], output[region], y0 + row_index, by_region.get(region, []))
    for region in active:
        _rect_merge_finish(active[region], output[region])
    return dict(output)


def _path(rectangles, transform=lambda x, y: (x, y)):
    pieces = []
    for x0, y0, x1, y1 in rectangles:
        a, b = transform(x0, y0)
        cc, d = transform(x1, y1)
        pieces.append(f"M{a:g},{b:g}h{cc-a:g}v{d-b:g}h{a-cc:g}z")
    return "".join(pieces)


def _compact_first_loci(reader):
    """One full streaming pass; every locus participates in the fixed hash rule."""
    first = {}
    columns = list(COLUMNS[:6]) + ['locus_id', 'seed_i', 'seed_j']
    for shard in reader.summary['locus_shards']:
        for batch in pq.ParquetFile(shard['file']).iter_batches(columns=columns, batch_size=65536):
            for raw in batch.to_pylist():
                row = reader.decode(raw)
                bucket = (row['view'], row['node_count'])
                ordering = (_sha(row['locus_key']), row['locus_key'])
                if bucket not in first or ordering < first[bucket][0]:
                    first[bucket] = (ordering, row)
    return {bucket: value[1] for bucket, value in first.items()}


def _compact_junction_parent(reader, conn, event):
    """Match actual regions in recorded event windows; preserve contact view."""
    regions = sorted(json.loads(event['region_ids_json']))
    windows = {r[0] for r in conn.execute('SELECT window_id FROM junction_windows WHERE junction_key=?',(event['junction_key'],))}
    candidates = set()
    for window in reader.windows:
        if window['window_id'] not in windows:
            continue
        ordinal = window['window_ordinal']
        refs = np.load(reader.out/'window_locus_refs'/f'w{ordinal:07d}.npy', mmap_mode='r')
        path = reader.out/'observations'/f'w{ordinal:07d}.parquet'
        for batch in pq.ParquetFile(path).iter_batches(columns=['a','b','c','view','relation_code','observation_ordinal'],batch_size=65536):
            arrays = {name:batch.column(index).to_numpy() for index,name in enumerate(batch.schema.names)}
            selected = (arrays['a']==regions[0]) & (arrays['b']==regions[1]) & (arrays['c']==regions[2]) & (arrays['view']==0) & (arrays['relation_code']==13)
            candidates.update(map(int, refs[arrays['observation_ordinal'][selected]]))
    if not candidates:
        raise AssertionError('Observed junction has no persisted contact CCC triangle locus')
    rows = [reader.get_locus(locus_id) for locus_id in candidates]
    return min(rows,key=lambda row:(_sha(row['locus_key']),row['locus_key']))


def select_examples(tasks, output_dir):
    """Persist full-data hash-first selections before image/geometry rendering."""
    output_dir = Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    selections=[]
    for task in sorted(tasks,key=lambda t:(t['patient_id'],t['arm'])):
        if task['patient_id'] not in c.PANEL or task['kind']!='baseline':
            continue
        out=Path(task['output_dir']); db=out/'graph.sqlite'; compact=out/'compact'
        conn=sqlite3.connect(f'file:{db}?mode=ro',uri=True) if db.exists() else None
        if conn:
            conn.row_factory=sqlite3.Row; conn.create_function('sha256',1,_sha)
        tables={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")} if conn else set()
        reader=CompactReader(compact) if (compact/'complete.json').exists() else None
        legacy=False
        if reader is None and 'loci' in tables and 'motif_run_metadata' in tables:
            run=conn.execute("SELECT value FROM motif_run_metadata WHERE key='enumeration'").fetchone()
            meta=conn.execute("SELECT value FROM graph_metadata WHERE key='contract'").fetchone() if 'graph_metadata' in tables else None
            total=conn.execute('SELECT COUNT(*) FROM windows').fetchone()[0]
            all_windows=meta is None or json.loads(meta[0]).get('expected_windows',total)==total
            legacy=bool(run and all_windows and json.loads(run[0]).get('incomplete_windows_not_enumerated')==0)
        first=_compact_first_loci(reader) if reader else {}
        base={'patient_id':task['patient_id'],'wsi_id':task['wsi_id'],'arm':task['arm'],'task_id':task['task_id'],
              'db_path':str(db),'component_dir':str(out/'components'),'compact_dir':str(compact) if reader else '',
              'rgb_status':'NA_baseline_RGB_not_cached'}
        def record(row,kind,view,order,event=None):
            key=event['junction_key'] if event else row['locus_key'] if row else ''
            return {**base,'kind':kind,'view':view,'node_count':order,'selected_key':key,
                    'locus_key':row['locus_key'] if row else '', 'locus_id':row.get('locus_id','') if row else '',
                    'selection_hash':_sha(key) if key else '',
                    'status':'selected' if key else 'no_observed_'+kind if reader or legacy else 'unknown_enumeration_incomplete'}
        for view in VIEWS:
            for order in (2,3):
                row=first.get((view,order))
                if legacy:
                    raw=conn.execute('SELECT * FROM loci WHERE view=? AND node_count=? ORDER BY sha256(locus_key),locus_key LIMIT 1',(view,order)).fetchone()
                    row=dict(raw) if raw else None
                selections.append(record(row,'locus',view,order))
        event=conn.execute('SELECT * FROM junction_events ORDER BY sha256(junction_key),junction_key LIMIT 1').fetchone() if (reader or legacy) and 'junction_events' in tables else None
        parent=None
        if event:
            event=dict(event)
            if reader: parent=_compact_junction_parent(reader,conn,event)
            else:
                raw=conn.execute("SELECT DISTINCT l.* FROM junction_motif_memberships j JOIN loci l USING(locus_key) WHERE j.junction_key=? AND l.view='contact_only' ORDER BY sha256(l.locus_key),l.locus_key LIMIT 1",(event['junction_key'],)).fetchone()
                if raw is None: raise AssertionError('Observed junction has no persisted CCC triangle locus')
                parent=dict(raw)
        selections.append(record(parent,'junction','contact_only',3,event))
        if conn: conn.close()
    path=output_dir/'selection.tsv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(selections[0]) if selections else [],delimiter='\t'); writer.writeheader(); writer.writerows(selections)
    c.write_json(output_dir/'selection_registration.json',{'selected_before_rendering_UTC':c.now(),
        'rule':'One baseline locus per patient/arm/view/order: first SHA256(instance key) over ALL completed loci; one hash-first junction per patient/arm; absent and unknown slots retained without substitution',
        'RGB_accessed':False,'number_of_slots':len(selections),'selected_loci':sum(r['status']=='selected' and r['kind']=='locus' for r in selections),
        'selected_junctions':sum(r['status']=='selected' and r['kind']=='junction' for r in selections),'selection_file':str(path)})
    return selections


def _install_compact_selection_views(conn, rows):
    """Read-only graph adapter: tiny TEMP tables hold selected exact records.

    This never materializes the full locus catalog as SQLite or rewrites graph
    data. TEMP loci are an atlas projection, not an alternative scientific cache.
    """
    reader=CompactReader(rows[0]['compact_dir'])
    conn.executescript('CREATE TEMP TABLE loci(locus_key TEXT PRIMARY KEY,type_key TEXT,view TEXT,node_count INTEGER,region_ids_json TEXT,relation_map_json TEXT,footprint_area_px INTEGER,footprint_components INTEGER); CREATE TEMP TABLE locus_windows(locus_key TEXT,window_id TEXT);')
    measurements=reader.out.parent/'footprints'/'complete.json'
    measured=c.read_json(measurements)['measurement_shards'] if measurements.exists() else []
    measurement_cache={}
    for selection in {r['locus_key']:r for r in rows}.values():
        locus=reader.get_locus(int(selection['locus_id'])); area=components=None
        for shard in measured:
            if shard['first_locus_id']<=locus['locus_id']<shard['stop_locus_id']:
                if shard['file'] not in measurement_cache:
                    measurement_cache.clear(); measurement_cache[shard['file']]=pq.read_table(shard['file'],columns=['locus_id','footprint_area_px','footprint_components'])
                table=measurement_cache[shard['file']]
                data=table.slice(locus['locus_id']-shard['first_locus_id'],1).to_pylist()[0]
                assert data['locus_id']==locus['locus_id']
                area,components=data['footprint_area_px'],data['footprint_components']; break
        conn.execute('INSERT INTO temp.loci VALUES (?,?,?,?,?,?,?,?)',(locus['locus_key'],locus['type_key'],locus['view'],locus['node_count'],json.dumps(locus['region_ids']),json.dumps(locus['relation_map']),area,components))
        conn.executemany('INSERT INTO temp.locus_windows VALUES (?,?)',[(locus['locus_key'],reader.windows[int(w)]['window_id']) for w in locus['window_ordinals']])
    conn.commit()


class _AtlasQuery:
    def __init__(self,conn,support): self.conn,self.support=conn,support
    def get_locus(self,key):
        row=self.conn.execute('SELECT region_ids_json FROM loci WHERE locus_key=?',(key,)).fetchone()
        return {'region_ids':json.loads(row[0])}


def _selected_footprint_rectangles(query, locus_keys):
    """One streamed D sweep for all selected footprints in a config."""
    by_region = defaultdict(list)
    for key in set(locus_keys):
        regions = query.get_locus(key)["region_ids"]
        windows = [tuple(row) for row in query.conn.execute("SELECT w.x0,w.y0,w.x1,w.y1 FROM locus_windows lw JOIN windows w USING(window_id) WHERE locus_key=?", (key,))]
        for region in regions:
            by_region[region].append((key, windows))
    active, rectangles = defaultdict(dict), defaultdict(list)
    current_y, current = None, defaultdict(list)

    def flush_row(y):
        for pair in set(active) | set(current):
            _rect_merge_add(active[pair], rectangles[pair], y, _merged_row_intervals(current.get(pair, [])))

    for chunk in query.support.iter_runs():
        if getattr(chunk, "ndim", 1) == 1:
            chunk = [chunk]
        for y, x0, x1, region in chunk:
            y, x0, x1, region = map(int, (y, x0, x1, region))
            if current_y is not None and current_y != y:
                flush_row(current_y)
                current.clear()
            current_y = y
            for key, windows in by_region.get(region, ()):
                for wx0, wy0, wx1, wy1 in windows:
                    if wy0 <= y < wy1:
                        a, b = max(x0, wx0), min(x1, wx1)
                        if a < b:
                            current[(key, region)].append((a, b))
    if current_y is not None:
        flush_row(current_y)
    for pair in active:
        _rect_merge_finish(active[pair], rectangles[pair])
    by_locus = defaultdict(dict)
    for (key, region), rects in rectangles.items():
        by_locus[key][region] = rects
    return by_locus


def _svg_figure(selection, conn, support, footprint_rectangles, output_path):
    conn.row_factory = sqlite3.Row
    locus = dict(conn.execute("SELECT * FROM loci WHERE locus_key=?", (selection["locus_key"],)).fetchone())
    participants = json.loads(locus["region_ids_json"])
    all_windows = [dict(row) for row in conn.execute("SELECT w.* FROM locus_windows lw JOIN windows w USING(window_id) WHERE lw.locus_key=? ORDER BY w.i,w.j", (locus["locus_key"],))]
    event = None
    if selection["kind"] == "junction":
        event = dict(conn.execute("SELECT * FROM junction_events WHERE junction_key=?", (selection["selected_key"],)).fetchone())
        window = dict(conn.execute("SELECT w.* FROM junction_windows j JOIN windows w USING(window_id) WHERE j.junction_key=? ORDER BY w.i,w.j LIMIT 1", (event["junction_key"],)).fetchone())
    else:
        window = all_windows[0]
    graph_nodes = [dict(row) for row in conn.execute("SELECT r.*,n.area_px AS window_area_px FROM window_nodes n JOIN regions r USING(region_id) WHERE n.window_id=? ORDER BY region_id", (window["window_id"],))]
    edges = [dict(row) for row in conn.execute("SELECT * FROM edges WHERE window_id=? ORDER BY a,b", (window["window_id"],))]
    # Figure JSON is human-readable even when SQLite uses a lossless BLOB.
    for edge in edges:
        edge["witness_json"] = witness_bytes(edge["witness_json"]).decode("utf-8")
    region_rows = {row["region_id"]: dict(row) for row in conn.execute("SELECT * FROM regions")}
    states = {region: row["state"] for region, row in region_rows.items()}
    colors = {region: STATE_COLORS[state % 20] for region, state in states.items()}
    array = support.read_global(window["y0"], window["y1"], window["x0"], window["x1"])
    window_rectangles = _raster_rectangles(array, window["x0"], window["y0"])
    rects = [rect for values in footprint_rectangles.values() for rect in values]
    if not rects:
        raise AssertionError("Atlas selected locus has empty true footprint")
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)
    if locus["footprint_area_px"] is not None and area != locus["footprint_area_px"]:
        raise AssertionError("Atlas lossless rectangles disagree with exact footprint measurement")
    fx0, fy0 = min(r[0] for r in rects), min(r[1] for r in rects)
    fx1, fy1 = max(r[2] for r in rects), max(r[3] for r in rects)
    fw, fh = fx1 - fx0, fy1 - fy0
    payload = {**selection, "locus": locus, "selected_witness_window": window, "all_locus_windows": all_windows,
               "complete_witness_graph_nodes": graph_nodes, "complete_witness_graph_edges": edges,
               "participating_regions": [region_rows[r] for r in participants], "junction_event": event,
               "footprint_source": "exact participating D union over all locus windows; losslessly merged 0.5um rectangles",
               "footprint_rectangles": sum(map(len, footprint_rectangles.values())), "footprint_area_px_recomputed": area,
               "display": "Full selected 448um witness window at left; complete locus footprint fitted at right. Neither fills gaps. Display scaling may make small structures hard to see; authoritative exact queries use persisted graph, compact locus/window references and component RLE.",
               "RGB": "NA: baseline does not have a complete RGB cache; no WSI read and no shift substitution",
               "interpretation": "Geometric S labels only. No pathology truth, calibrated cell carrier, Q or enrichment claim."}
    c.write_json(output_path.with_suffix(".json"), payload)
    title = f"{selection['patient_id']} | {selection['arm']} | {selection['view']} | {selection['node_count']}-node {selection['kind']}"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1120" viewBox="0 0 1600 1120"><rect width="1600" height="1120" fill="white"/>',
           '<style>text{font-family:Arial,sans-serif;fill:#172132} .small{font-size:15px} .tiny{font-size:12px}</style>',
           f'<text x="30" y="35" font-size="23">{html.escape(title)}</text>',
           '<text x="30" y="62" class="small">Baseline RGB: NA (not cached). Shapes and exact relations come from the frozen D/S cache.</text>',
           f'<text x="30" y="94" font-size="18">Complete witness window {html.escape(window["window_id"])}: all nodes and C/P edges</text>',
           '<text x="825" y="94" font-size="18">Whole locus footprint: actual participating D union</text>']
    window_xy = lambda x, y: (30 + (x - window["x0"]) * 730 / 896, 112 + (y - window["y0"]) * 730 / 896)
    svg.append('<rect x="30" y="112" width="730" height="730" fill="#f4f4f4"/>')
    for region, rectangles in sorted(window_rectangles.items()):
        opacity = 1 if region in participants else .22
        svg.append(f'<path d="{_path(rectangles, window_xy)}" fill="{colors[region]}" opacity="{opacity}"><title>{html.escape(region_rows[region]["region_key"])} S{states[region]}</title></path>')
    for edge in edges:
        witness = loads_witness(edge["witness_json"])
        allowed = {"C"} if locus["view"] == "contact_only" else {"P"} if locus["view"] == "proximity_only" else {"C", "P"}
        selected = edge["a"] in participants and edge["b"] in participants and edge["relation"] in allowed
        opacity, width = (1, 2.4) if selected else (.42, 1.2)
        if edge["relation"] == "C":
            for x0, y0, x1, y1 in witness["segments_px"]:
                x0, y0 = window_xy(x0, y0)
                x1, y1 = window_xy(x1, y1)
                svg.append(f'<line x1="{x0:g}" y1="{y0:g}" x2="{x1:g}" y2="{y1:g}" stroke="#111" stroke-width="{width}" opacity="{opacity}"/>')
        else:
            x0, y0, x1, y1 = witness["endpoints_px"]
            x0, y0 = window_xy(x0, y0)
            x1, y1 = window_xy(x1, y1)
            svg.append(f'<line x1="{x0:g}" y1="{y0:g}" x2="{x1:g}" y2="{y1:g}" stroke="#b80083" stroke-width="{width}" stroke-dasharray="8 5" opacity="{opacity}"/>')
            if x0 == x1 and y0 == y1:
                svg.append(f'<circle cx="{x0}" cy="{y0}" r="4" fill="#b80083"/>')
    for region, rectangles in sorted(window_rectangles.items()):
        x0, y0, x1, y1 = max(rectangles, key=lambda r: ((r[2] - r[0]) * (r[3] - r[1]), -r[1], -r[0]))
        x, y = window_xy((x0+x1)/2, (y0+y1)/2)
        svg.append(f'<text x="{x:g}" y="{y:g}" text-anchor="middle" font-size="13" fill="#111">r{region}:S{states[region]}</text>')
    if event:
        x, y = window_xy(event["x_px"], event["y_px"])
        svg.append(f'<circle cx="{x:g}" cy="{y:g}" r="11" fill="none" stroke="#dc2626" stroke-width="3"/>')
    svg.append('<rect x="30" y="112" width="730" height="730" fill="none" stroke="#555" stroke-width="1"/>')
    footprint_scale = min(730 / (fw + 4), 730 / (fh + 4))
    footprint_x = 825 + (730 - (fw + 4) * footprint_scale) / 2
    footprint_y = 112 + (730 - (fh + 4) * footprint_scale) / 2
    footprint_xy = lambda x, y: (footprint_x + (x + 2 - fx0) * footprint_scale, footprint_y + (y + 2 - fy0) * footprint_scale)
    for region, rectangles in sorted(footprint_rectangles.items()):
        svg.append(f'<path d="{_path(rectangles, footprint_xy)}" fill="{colors[region]}"><title>{html.escape(region_rows[region]["region_key"])} S{states[region]}</title></path>')
    motif_edges = "; ".join(f"r{a}-{relation}-r{b}" for a, b, relation in json.loads(locus["relation_map_json"]) if relation != "none")
    lines = ["C: solid black real contact; P: dashed magenta shortest bridge; gray: outside D. Bold edges belong to this view's motif; others are muted.",
             "Participating regions: " + "; ".join(f"r{r}: S{states[r]}" for r in participants),
             f"Witness graph: {len(graph_nodes)} nodes, {sum(e['relation']=='C' for e in edges)} C, {sum(e['relation']=='P' for e in edges)} P. Selected motif: {motif_edges}.",
             f"Locus: {len(all_windows)} witness windows; exact footprint {area*0.25:,.2f} um2; {locus['footprint_components'] if locus['footprint_components'] is not None else 'NA (not yet measured)'} four-connected components.",
             f"Footprint bbox (um): ({fx0/2:g}, {fy0/2:g}) to ({fx1/2:g}, {fy1/2:g}); source squares 0.5 um. Display fitted, no geometric simplification.",
             "Junction is an extra physical common vertex linked to its CCC triangle footprint; no separate cell carrier is claimed." if event else "The observed motif is one induced 2/3-node subgraph within the complete witness graph; relations are view-specific.",
             f"Selected key: {selection['selected_key']}", f"Type key: {locus['type_key']}",
             "Geometry only: S labels do not substitute pathology naming; no O/Q/F or outcome analysis."]
    for index, line in enumerate(lines):
        svg.append(f'<text x="30" y="{873+index*25}" class="small">{html.escape(line)}</text>')
    svg.append("</svg>")
    output_path.write_text("\n".join(svg))
    return {"svg": str(output_path), "json": str(output_path.with_suffix(".json")), "selected_key": selection["selected_key"], "kind": selection["kind"], "area_px": area, "rectangle_count": sum(map(len, footprint_rectangles.values()))}


def build_atlas(tasks=None, output_dir=None):
    output_dir = Path(output_dir or c.RESULT / "atlas")
    if tasks is None:
        with (c.MANIFEST / "tasks_377.tsv").open() as stream:
            tasks = list(csv.DictReader(stream, delimiter="\t"))
    selections = select_examples(tasks, output_dir)
    grouped = defaultdict(list)
    for selection in selections:
        if selection["status"] == "selected":
            grouped[selection["db_path"]].append(selection)
    rendered = []
    for db, rows in grouped.items():
        support = ComponentSupport(rows[0]["component_dir"])
        conn = sqlite3.connect(f'file:{db}?mode=ro',uri=True)
        if rows[0]['compact_dir']:
            _install_compact_selection_views(conn,rows)
        query = _AtlasQuery(conn,support)
        rectangles = _selected_footprint_rectangles(query, {row["locus_key"] for row in rows})
        for row in rows:
            stem = f"{row['patient_id']}_{row['arm']}_{row['view']}_{row['node_count']}_{row['kind']}"
            rendered.append(_svg_figure(row, conn, support, rectangles[row["locus_key"]], output_dir / (stem + ".svg")))
        conn.close()
    cards = []
    for row, item in zip([r for group in grouped.values() for r in group], rendered):
        filename = Path(item["svg"]).name
        cards.append(f'<article><h2>{html.escape(row["patient_id"])} / {row["arm"]} / {row["view"]} / {row["node_count"]} / {row["kind"]}</h2><p><a href="{filename}">Open scalable geometry</a> · <a href="{Path(item["json"]).name}">Full IDs, complete graph and witnesses</a></p><img loading="lazy" src="{filename}" alt="Exact tissue geometry and motif footprint"/></article>')
    missing = [r for r in selections if r["status"] != "selected"]
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>V16-3K geometric atlas</title><style>body{font:16px system-ui;max-width:1600px;margin:32px auto;padding:0 24px;color:#172132}img{width:100%;height:auto}article{border-top:1px solid #ddd;padding:20px 0}code,pre{white-space:pre-wrap}</style></head><body><h1>V16-3K: actual regions, complete local graphs and typed motifs</h1><p>Fixed hash-first baseline examples. RGB is NA for baseline; no WSI pixels were read. Left: a complete 448 um witness window. Right: the entire exact locus footprint, potentially displayed at a smaller scale. Full keys and every witness window are retained in JSON. These are geometric labels, not pathology assertions or measured cell opportunities.</p><p><a href="selection.tsv">All 42 registered slots, including absent examples</a> · <a href="selection_registration.json">Selection receipt</a></p>' + "\n".join(cards) + '<h2>Absent examples</h2><pre>' + html.escape(json.dumps(missing, indent=2)) + '</pre></body></html>'
    (output_dir / "index.html").write_text(page)
    summary = {"status": "partial" if any(r["status"].startswith("unknown") for r in missing) else "complete", "rendered": len(rendered), "loci_rendered": sum(r["kind"] == "locus" for r in rendered), "junctions_rendered": sum(r["kind"] == "junction" for r in rendered), "absent_slots": len(missing), "RGB": "NA_baseline_RGB_not_cached", "WSI_accessed": False, "full_footprint_geometry": "lossless source rectangle union", "figures": rendered}
    c.write_json(output_dir / "summary.json", summary)
    return summary
