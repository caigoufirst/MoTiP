"""Independent atlas rendering tasks with original serial selection/reduction.

The original atlas module remains the scientific/reference implementation. Each
worker owns its Matplotlib/OpenSlide objects and writes disjoint slot artifacts;
the coordinator publishes HTML and completion only after all tasks return.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from io import BytesIO
import html
import json
import time

import numpy as np

from .atlas import SLOTS, CONTRACT, registered_selection, _bytes, figure_bytes
from .compact import CompactReader, sha
from .context import PatchStateOracle
from .pipeline import bounded_json
from .replay import reconstruct_rgb, numeric_digest
from .budget import NS, now

_WORKER = None


def initialize_worker(ctx, payload):
    global _WORKER
    for item in payload['bindings']:
        if sha(item['path']) != item['sha256']:
            raise ValueError('atlas worker input changed: ' + item['path'])
    header_path = Path(payload['header_path'])
    header = json.loads(header_path.read_text())
    _WORKER = {'ctx': ctx, 'reader': CompactReader(ctx.result_dir / 'compact'),
        'oracle': PatchStateOracle(ctx), 'header_path': header_path,
        'source_path': header['path'], 'selected': payload['selected'],
        'cell_indices': payload['cell_indices']}


def render_task(payload):
    if _WORKER is None:
        raise ValueError('atlas worker initializer required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Rectangle
    import openslide

    ctx, reader, oracle = (_WORKER[k] for k in ('ctx', 'reader', 'oracle'))
    header_path, source_path = _WORKER['header_path'], _WORKER['source_path']
    out, compact = ctx.result_dir / 'atlas', ctx.result_dir / 'compact'
    colors = plt.get_cmap('tab20')(np.arange(20))
    slot = payload['slot']
    if slot == 'whole_slide':
        return _render_overview(ctx, reader, oracle, colors, plt, ListedColormap, BoundaryNorm)
    if slot not in SLOTS or slot not in _WORKER['selected']:
        raise ValueError('unexpected atlas render slot')
    selection = _WORKER['selected'][slot]
    if selection['status'] != 'selected':
        raise ValueError('absent atlas slot cannot create a figure')
    with openslide.OpenSlide(str(source_path)) as slide:
        @lru_cache(maxsize=3)
        def tile_rgb(tile_id):
            receipt = reader.tile_receipt(tile_id)
            rgb = reconstruct_rgb(slide, receipt['tile'])
            if numeric_digest(rgb) != receipt['tile_RGB_digest']:
                raise ValueError('atlas full tile RGB replay differs from original: ' + tile_id)
            return rgb
        row = selection["instance"]
        cells = []
        for cell_id in row['cell_ids']:
            index = _WORKER['cell_indices'][cell_id]
            cell = reader.raw_cell(reader.node_raw_index[index])
            if cell['raw_id'] != cell_id:
                raise ValueError('atlas selected cell index changed')
            cell.update(cell_id=cell_id, cell_index=index)
            cells.append(cell)
        coordinates = np.asarray([[c["x_um"], c["y_um"]] for c in cells])
        bound = np.asarray([c["bbox_global_um"] for c in cells])
        x0, y0 = bound[:, :2].min(axis=0) - 7
        x1, y1 = bound[:, 2:].max(axis=0) + 7
        extent = max(x1 - x0, y1 - y0)
        middle = np.asarray([(x0 + x1) / 2, (y0 + y1) / 2])
        x0, y0 = middle - extent / 2
        x1, y1 = middle + extent / 2
        figure = plt.figure(figsize=(10.2, 6.3))
        grid = figure.add_gridspec(2, 4, height_ratios=[1.15, 1], width_ratios=[1, 1, 1, 1], hspace=.45, wspace=.35)
        ax = figure.add_subplot(grid[0, :3])
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_aspect("equal")
        origin_um = oracle.origin_px / 2
        for patch in oracle.frame.itertuples(index=False):
            px = origin_um[0] + 112 * int(patch.global_grid_column)
            py = origin_um[1] + 112 * int(patch.global_grid_row)
            if px < x1 and px + 112 > x0 and py < y1 and py + 112 > y0:
                ax.add_patch(Rectangle((px, py), 112, 112, facecolor=colors[int(patch.probe_state)],
                                       alpha=.19, edgecolor="gray", linewidth=.8))
                tx, ty = min(max(px + 3, x0 + 1), x1 - 3), min(max(py + 4, y0 + 3), y1 - 3)
                ax.text(tx, ty, f"S{int(patch.probe_state) + 1}", fontsize=8)
        gx0, gx1 = int(np.floor(x0 * 2)), int(np.ceil(x1 * 2))
        gy0, gy1 = int(np.floor(y0 * 2)), int(np.ceil(y1 * 2))
        gx, gy = np.meshgrid(np.arange(gx0, gx1), np.arange(gy0, gy1))
        _, ds = oracle.query_grid(gx, gy)
        outside = np.zeros(ds.shape + (4,), np.float32)
        outside[..., :3] = .65
        outside[..., 3] = (ds != 0) * .45
        ax.imshow(outside, extent=[gx0 / 2, gx1 / 2, gy1 / 2, gy0 / 2], interpolation="nearest")
        arrays, cell_evidence = {}, []
        for index, cell in enumerate(cells):
            rgb = tile_rgb(cell["tile_id"])
            yy0, xx0, yy1, xx1 = map(int, cell["bbox_local"])
            crop = np.ascontiguousarray(rgb[yy0:yy1, xx0:xx1])
            mask = np.asarray(cell["mask"], bool)
            if mask.shape != crop.shape[:2]:
                raise ValueError("mask and replay crop shape disagree")
            arrays[f"cell{index}_rgb"] = crop
            arrays[f"cell{index}_mask"] = mask
            bx0, by0, bx1, by1 = cell["bbox_global_um"]
            patch = np.ones(mask.shape + (4,), np.float32)
            patch[..., :3] = [0.0, .35, .55]
            patch[..., 3] = mask * .8
            ax.imshow(patch, extent=[bx0, bx1, by1, by0], interpolation="nearest")
            ax.text(cell["x_um"], cell["y_um"], str(index + 1), color="white", ha="center", va="center", fontsize=9)
            crop_axis = figure.add_subplot(grid[1, index])
            crop_axis.imshow(crop, interpolation="nearest")
            if mask.any() and not mask.all():
                crop_axis.contour(mask, levels=[.5], colors=["cyan"], linewidths=.75)
            crop_axis.set_title(f"Cell {index + 1}; exact mask\n{cell['tile_id']} / n{cell['local_instance_id']:06d}", fontsize=8)
            crop_axis.axis("off")
            tile_receipt_path = compact / "raw" / (cell["tile_id"] + ".complete.json")
            cell_evidence.append({"cell_id": cell["cell_id"], "cell_index": cell["cell_index"],
                "raw_type": cell["raw_type"], "tile_id": cell["tile_id"],
                "bbox_local": cell["bbox_local"], "bbox_global_um": cell["bbox_global_um"],
                "x_um": cell["x_um"], "y_um": cell["y_um"],
                "tile_receipt_sha256": sha(tile_receipt_path), "RGB_crop_digest": numeric_digest(crop),
                "exact_mask_digest": numeric_digest(mask), "mask_pixels": int(mask.sum()),
                "mask_source": "original packed mask; all holes retained",
                "source_tile_RGB_digest": reader.tile_receipt(cell["tile_id"])["tile_RGB_digest"]})
        member_indices = [c["cell_index"] for c in cells]
        drawn_edges = []
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                a, b = member_indices[i], member_indices[j]
                neighbors = reader.indices[reader.indptr[a]:reader.indptr[a + 1]]
                location = int(np.searchsorted(neighbors, b))
                if location < len(neighbors) and neighbors[location] == b:
                    ax.plot(coordinates[[i, j], 0], coordinates[[i, j], 1], color="#d05000", linewidth=1.5)
                    drawn_edges.append([int(a), int(b)])
        expected_edges = {"dyad": 1, "open_path": 2, "triangle": 3}[row["cell_topology"]]
        if len(drawn_edges) != expected_edges:
            raise ValueError("illustrated edges disagree with topology")
        ax.scatter([row["anchor_x_um"]], [row["anchor_y_um"]], marker="*", s=85, color="#e00070", zorder=20)
        ax.set_xlabel("x (um)", fontsize=8)
        ax.set_ylabel("y (um)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(f"{slot}: {row['cell_topology']}\nstar = equal-member centroid; gray = outside D", fontsize=10)
        text_axis = figure.add_subplot(grid[:, 3])
        text_axis.axis("off")
        text_axis.text(0, 1, "Technical instance audit\n\n" +
            f"Host: {row['host_status']}\nState: {row['display_state']}\n" +
            f"Cross patch: {row['cross_patch']}\nCross S: {row['cross_state']}\nThird patch: {row['anchor_third_patch']}\n\n" +
            f"Anchor (um):\n{row['anchor_x_um']:.6f}\n{row['anchor_y_um']:.6f}\n\n" +
            "RGB from full saved tile\nExact original binary masks\nFrozen graph edges\n\nCell colors not frozen\nO / F unavailable\n\nPathology semantics:\nnot reviewed",
            va="top", fontsize=9, linespacing=1.35)
        figure.suptitle(ctx.wsi_id, fontsize=11)
        _bytes(ctx, out / (slot + ".png"), figure_bytes(figure))
        plt.close(figure)
        payload = BytesIO()
        np.savez_compressed(payload, **arrays)
        _bytes(ctx, out / (slot + ".npz"), payload.getvalue())
        sidecar = {"schema": "v16_3t_technical_instance_atlas.1", "status": "complete",
            "slot": slot, "selection": selection, "cells": cell_evidence, "drawn_edges": drawn_edges,
            "spatial_extent_um": [x0, y0, x1, y1], "source_WSI": source_path,
            "full_tile_RGB_replay_exact": True, "exact_mask_pixels_retained": True,
            "source_header_sha256": sha(header_path), "graph_version": reader.metadata["graph_version"],
            "files": {slot + ".png": sha(out / (slot + ".png")), slot + ".npz": sha(out / (slot + ".npz"))},
            "visual_pathology_semantics_review_performed": False}
        bounded_json(ctx, out / (slot + ".json"), sidecar)
        record = {"status": "complete", "opportunity_id": row["opportunity_id"],
                         "figure": slot + ".png", "sidecar": slot + ".json"}
        print(json.dumps({"atlas_slot": slot, "WSI": ctx.wsi_id, "status": "complete"}), flush=True)

    return {"slot": slot, "record": record}


def _render_overview(ctx, reader, oracle, colors, plt, ListedColormap, BoundaryNorm):
    out = ctx.result_dir / "atlas"
    ids, points = reader.load_node_arrays()
    owners, statuses = oracle.query_points(points[:, 0], points[:, 1])
    patch_counts = np.bincount(owners[statuses == 0], minlength=len(oracle.frame))
    shape = oracle.lookup.shape
    state_grid = np.full(shape, np.nan)
    count_grid = np.full(shape, np.nan)
    for ordinal, patch in enumerate(oracle.frame.itertuples(index=False)):
        rr, cc = int(patch.global_grid_row), int(patch.global_grid_column)
        state_grid[rr, cc] = int(patch.probe_state) + 1
        count_grid[rr, cc] = patch_counts[ordinal]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 6.3))
    im = axes[0].imshow(state_grid, cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(.5, 21.5), 20), interpolation="nearest")
    axes[0].set_title("Frozen organization state, S1-S20")
    figure.colorbar(im, ax=axes[0], fraction=.046, ticks=[1, 5, 10, 15, 20])
    im = axes[1].imshow(count_grid, cmap="magma", interpolation="nearest")
    axes[1].set_title("All qualified cells per fixed patch")
    figure.colorbar(im, ax=axes[1], fraction=.046)
    for axis in axes:
        axis.set_xlabel("fixed patch column")
        axis.set_ylabel("fixed patch row")
    figure.suptitle(f"{ctx.wsi_id}\n{len(oracle.frame):,} patches; {len(ids):,} qualified cells; full cell graph", fontsize=11)
    figure.tight_layout()
    _bytes(ctx, out / "whole_slide.png", figure_bytes(figure))
    plt.close(figure)
    payload = BytesIO()
    np.savez_compressed(payload, state_grid=state_grid, qualified_cell_count_grid=count_grid,
                        patch_cell_counts=patch_counts)
    _bytes(ctx, out / "whole_slide.npz", payload.getvalue())
    bounded_json(ctx, out / "whole_slide.json", {"status": "complete", "patches": len(oracle.frame),
        "qualified_cells": len(ids), "sum_patch_cell_counts": int(patch_counts.sum()),
        "raw_state_range": [0, 19], "display_state_range": [1, 20],
        "patch_order": oracle.patch_ids.tolist(), "scientific_state_labels_changed": False,
        "source_assignment_path": str(Path(ctx.task["assignment_dir"]) / "patch_assignments.parquet"),
        "graph_version": reader.metadata["graph_version"], "files": {
            "whole_slide.png": sha(out / "whole_slide.png"), "whole_slide.npz": sha(out / "whole_slide.npz")}})

    return {"slot": "whole_slide", "overview_all_cells": len(ids), "overview_all_patches": len(oracle.frame)}


def render_atlas(ctx):
    from .cpu_pool import parallel_map
    out = ctx.result_dir / 'atlas'
    reader = CompactReader(ctx.result_dir / 'compact')
    oracle = PatchStateOracle(ctx)
    verification = ctx.results_dir / 'verification' / ctx.wsi_id
    accepted = [verification / 'compact_complete.json', verification / 'wsi_complete.json']
    accepted.extend([ctx.result_dir / 'verification/wsi_complete.json', ctx.result_dir / 'verification/complete.json'])
    gate = next((p for p in accepted if p.exists() and json.loads(p.read_text()).get('passed') is True), None)
    if gate is None:
        raise ValueError('atlas requires independent complete cell/graph/instance verification')
    selected = registered_selection(ctx, reader, oracle)
    # Selection already loaded these arrays in the coordinator. Send only the
    # at-most-21 selected indices; each renderer must not rescan all raw tiles.
    node_ids, _ = reader.load_node_arrays()
    cell_indices = {}
    for selection in selected.values():
        if selection['status'] == 'selected':
            for cell_id in selection['instance']['cell_ids']:
                index = int(np.searchsorted(node_ids, cell_id))
                if index >= len(node_ids) or node_ids[index] != cell_id:
                    raise ValueError('atlas selected cell not in canonical node IDs')
                cell_indices[cell_id] = index
    header_path = ctx.manifest_dir / 'wsi_header.json'
    if not header_path.exists() and reader.metadata.get('source_P'):
        header_path = ctx.source_root / 'manifests/v16_3p_br_uncolored_opportunity_v1/wsi_header.json'
    bindings = [{'path': str(p), 'sha256': sha(p)} for p in (gate, header_path, out / 'selection.json')]
    tasks = [{'slot': slot} for slot, value in selected.items() if value['status'] != 'absent']
    tasks.append({'slot': 'whole_slide'})
    start = time.monotonic()
    answers = list(parallel_map(ctx, 'atlas_render',
        'contextmotifsurv_v16.v16_3t.atlas_parallel:render_task', tasks,
        initializer='contextmotifsurv_v16.v16_3t.atlas_parallel:initialize_worker',
        init_payload={'header_path': str(header_path), 'selected': selected,
                      'cell_indices': cell_indices, 'bindings': bindings},
        maximum_workers=8, bind_paths=(Path(__file__), Path(__file__).with_name('atlas.py'),
            Path(__file__).with_name('compact.py'), Path(__file__).with_name('context.py'),
            Path(__file__).with_name('replay.py')), maximum_result_bytes=1_000_000))
    if len(answers) != len(tasks) or [item['slot'] for item in answers] != [item['slot'] for item in tasks]:
        raise ValueError('atlas worker result coverage/order differs')
    by_slot = {item['slot']: item for item in answers}
    records = {}
    for slot, selection in selected.items():
        if selection['status'] == 'absent':
            records[slot] = selection
        else:
            expected = {'status': 'complete', 'opportunity_id': selection['instance']['opportunity_id'],
                        'figure': slot + '.png', 'sidecar': slot + '.json'}
            if by_slot[slot]['record'] != expected:
                raise ValueError('atlas worker selected instance differs')
            sidecar = json.loads((out / (slot + '.json')).read_text())
            if sidecar['selection'] != selection or any(sha(out / name) != digest for name, digest in sidecar['files'].items()):
                raise ValueError('atlas rendered files differ from returned selection')
            records[slot] = expected
    overview = by_slot['whole_slide']
    if overview['overview_all_patches'] != len(oracle.frame):
        raise ValueError('atlas overview patch coverage differs')
    document = ["<!doctype html><html><head><meta charset='utf-8'><title>T cell graph audit</title></head><body>",
                "<h1>" + html.escape(ctx.wsi_id) + "</h1>",
                "<p>Technical source, geometry and graph audit. Pathology semantics are not reviewed. Cell colors and O/F are unavailable.</p>",
                "<p><a href='selection_contract.json'>Fixed selection contract</a> | <a href='selection.json'>Selected instance identities</a></p>",
                "<img src='whole_slide.png' style='max-width:100%' alt='All frozen states and qualified cell counts'>"]
    for slot, item in records.items():
        document.append("<h2>" + html.escape(slot) + "</h2>")
        if item["status"] == "absent":
            document.append("<p>This slot is absent in the full instance catalogue.</p>")
        else:
            document.append(f"<p><a href='{slot}.json'>Exact source and coordinates</a></p><img src='{slot}.png' style='max-width:100%' alt='{slot}'>")
    document.append("</body></html>")
    _bytes(ctx, out / "index.html", "\n".join(document).encode())
    complete = {"status": "complete", "namespace": NS, "wsi_id": ctx.wsi_id, "UTC": now(),
                "graph_version": reader.metadata["graph_version"], "independent_numerical_gate": str(gate),
                "independent_numerical_gate_sha256": sha(gate), "selection": records,
                "overview_all_cells": overview["overview_all_cells"], "overview_all_patches": overview["overview_all_patches"],
                "visual_pathology_semantics_review_performed": False,
                "visual_author_review_status": "pending_human_or_agent_image_view",
                "elapsed_seconds": time.monotonic() - start,
                "files": {str(p.relative_to(out)): sha(p) for p in out.iterdir() if p.is_file() and p.name != "complete.json"}}
    bounded_json(ctx, out / "complete.json", complete)
    return complete


build_atlas = render_atlas
