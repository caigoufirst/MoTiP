"""Independent full cross-boundary counts, public query and atlas data review.

This extension deliberately leaves the frozen detection verification module
unchanged. It reads the compact member files directly for expected values and
uses original WSI integer tile reads for selected RGB pixels. Rendered pathology
semantics are not assessed by a numerical review.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa

from .verification import (IndependentPatchD, TOPOS, STATUS, load, sha, stable,
                           equal_array, independent_numeric_digest, result)

SLOTS = ("topology_dyad", "topology_open_path", "topology_triangle", "cross_patch",
         "cross_state", "anchor_third_patch", "invalid_support")


def verify_wsi_delivery(ctx):
    from .compact import CompactReader
    from .context import PatchStateOracle
    from PIL import Image
    import openslide
    start_time = time.monotonic()
    compact, atlas = ctx.result_dir / "compact", ctx.result_dir / "atlas"
    meta = load(compact / "metadata.json")
    oracle = IndependentPatchD(ctx.task)
    tiles = pd.read_parquet(compact / "raw/tile_index.parquet")
    raw = pd.concat([pd.read_parquet(compact / "raw" / (tile.tile_id + ".parquet"),
                     columns=["raw_id", "x_um", "y_um"]) for tile in tiles.itertuples(index=False)
                     if tile.raw_rows], ignore_index=True) if meta["raw_count"] else pd.DataFrame({
                         "raw_id": pd.Series(dtype=str), "x_um": pd.Series(dtype=np.float64),
                         "y_um": pd.Series(dtype=np.float64)})
    node_index = np.load(compact / "dedup/node_raw_index.npy", mmap_mode="r")
    ids = raw.raw_id.astype(str).to_numpy()[node_index]
    points = raw[["x_um", "y_um"]].to_numpy(np.float64)[node_index]
    edges = np.load(compact / "graph/edges.npy", mmap_mode="r")
    ip = np.load(compact / "graph/csr_indptr.npy", mmap_mode="r")
    ix = np.load(compact / "graph/csr_indices.npy", mmap_mode="r")
    node_owner, node_status = oracle.query(points)
    assert not node_status.any()
    summary = load(compact / "Q/exclusion_and_cross_boundary_summary.json")
    # Preserve explicit zero statistics for degenerate/no-node whole graphs.
    # An empty Counter would otherwise omit the cross-boundary fields entirely.
    total = {t: Counter({key: 0 for key in ("total", "assigned", "invalid_support",
        "input_unknown", "cross_patch", "cross_state", "anchor_third_patch")}) for t in TOPOS}
    first, query_examples = {}, {}
    by_cell_expected = set()
    by_cell_index = 0 if len(ids) else None
    for shard in meta["instance_shards"]:
        name = shard["name"]
        for topology in TOPOS:
            if topology == "dyad":
                part = edges[shard["dyad_edge_start"]:shard["dyad_edge_stop"]]
                members = np.column_stack([part, np.full(len(part), -1, np.int64)])
                centers = members[:, 0]
            else:
                f = pd.read_parquet(compact / "instances" / topology / (name + ".parquet"))
                members = f[["a", "b", "c"]].to_numpy(np.int64)
                centers = members[:, 0] if topology == "triangle" else members[np.arange(len(f)), f.center_role.to_numpy()]
            if len(members) == 0:
                continue
            size = 2 if topology == "dyad" else 3
            anchor = points[members[:, 0]] + points[members[:, 1]]
            if size == 3:
                anchor += points[members[:, 2]]
            anchor /= size
            host, status = oracle.query(anchor)
            member_owner = node_owner[members[:, :size]]
            member_state = oracle.states[member_owner]
            cross = np.any(member_owner != member_owner[:, :1], axis=1)
            cross_s = np.any(member_state != member_state[:, :1], axis=1)
            third = (status == 0) & np.all(member_owner != host[:, None], axis=1)
            predicates = {"topology_" + topology: np.ones(len(members), bool), "cross_patch": cross,
                          "cross_state": cross_s, "anchor_third_patch": third, "invalid_support": status == 1}
            total[topology].update(total=len(members), cross_patch=int(cross.sum()),
                                  cross_state=int(cross_s.sum()), anchor_third_patch=int(third.sum()))
            for code, key in enumerate(STATUS):
                total[topology][key] += int(np.count_nonzero(status == code))
            for slot, predicate in predicates.items():
                found = np.flatnonzero(predicate)
                if len(found) and slot not in first:
                    i = int(found[0])
                    first[slot] = dict(shard=name, topology=topology, row_ordinal=i,
                                       members=members[i, :size].tolist(), center=int(centers[i]))
            queries = dict(predicates)
            if topology == "open_path":
                for role in range(3):
                    queries["path_center_role_" + str(role)] = centers == members[:, role]
            for label, predicate in queries.items():
                found = np.flatnonzero(predicate)
                if len(found) and label not in query_examples:
                    i = int(found[0])
                    query_examples[label] = dict(shard=name, topology=topology, row_ordinal=i,
                              members=members[i, :size].tolist(), center=int(centers[i]))
            if by_cell_index is not None:
                for m in members[np.any(members[:, :size] == by_cell_index, axis=1), :size]:
                    by_cell_expected.add("opp_" + stable([meta["graph_version"], topology, ids[m].tolist()]))
    for topology in TOPOS:
        actual = summary["topologies"][topology]
        for field, value in total[topology].items():
            assert int(actual[field]) == value, (topology, field, actual[field], value)
        assert total[topology]["total"] == meta["instance_counts"][topology]
    reader, production_oracle = CompactReader(compact), PatchStateOracle(ctx)
    query_results = {}
    for label, e in query_examples.items():
        values = dict(a=[e["members"][0]], b=[e["members"][1]],
                      c=[e["members"][2] if len(e["members"]) == 3 else -1], enumeration_center=[e["center"]])
        begin = time.monotonic()
        actual = reader.reconstruct_instances(pa.table(values), e["topology"], production_oracle)[0]
        expected = oracle.describe(points[e["members"]])
        for field, value in expected.items():
            assert actual[field] == value, (label, field)
        assert actual["cell_ids"] == ids[e["members"]].tolist() and actual["enumeration_center"] == e["center"]
        assert actual["opportunity_id"] == "opp_" + stable([meta["graph_version"], e["topology"], ids[e["members"]].tolist()])
        query_results[label] = dict(status="passed", latency_seconds=time.monotonic() - begin,
                                    opportunity_id=actual["opportunity_id"])
    for label in SLOTS + ("path_center_role_0", "path_center_role_1", "path_center_role_2"):
        query_results.setdefault(label, {"status": "absent", "entire_instance_catalogue_checked": True})
    if by_cell_index is not None:
        begin = time.monotonic()
        all_for_cell = list(reader.instances_for_cell(str(ids[by_cell_index]), production_oracle))
        assert {r["opportunity_id"] for r in all_for_cell} == by_cell_expected
        query_results["by_cell_ID"] = dict(status="passed", cell_id=str(ids[by_cell_index]),
                           instances=len(all_for_cell), latency_seconds=time.monotonic() - begin)
    else:
        query_results["by_cell_ID"] = dict(status="absent", qualified_cell_count=0)
    selection = load(atlas / "selection.json")
    atlas_complete = load(atlas / "complete.json")
    contract = load(atlas / "selection_contract.json")
    assert tuple(contract["slots"]) == SLOTS
    assert contract["order"] == "ascending fixed center shard, dyad/open_path/triangle, then stored row ordinal"
    assert selection["contract_sha256"] == sha(atlas / "selection_contract.json")
    assert atlas_complete["graph_version"] == meta["graph_version"]
    for filename, digest in atlas_complete["files"].items():
        assert sha(atlas / filename) == digest, filename
    header_path = ctx.manifest_dir / "wsi_header.json"
    if not header_path.exists() and meta.get("source_P"):
        header_path = ctx.source_root / "manifests/v16_3p_br_uncolored_opportunity_v1/wsi_header.json"
    header = load(header_path)
    @lru_cache(maxsize=3)
    def raw_tile(tid):
        return pd.read_parquet(compact / "raw" / (tid + ".parquet")).set_index("raw_id", drop=False)
    crop_count = 0
    with openslide.OpenSlide(header["path"]) as slide:
        @lru_cache(maxsize=3)
        def independent_rgb(tid):
            receipt = load(compact / "raw" / (tid + ".complete.json"))
            t = receipt["tile"]
            read = slide.read_region((int(t["read_x0_level0"]), int(t["read_y0_level0"])),
                        int(t["read_level"]), (int(t["actual_read_width"]), int(t["actual_read_height"]))).convert("RGB")
            read = read.resize((int(t["resize_width"]), int(t["resize_height"])), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (int(t["tile_size"]), int(t["tile_size"])), (255, 255, 255))
            canvas.paste(read, (int(t["content_offset_x"]), int(t["content_offset_y"])))
            rgb = np.asarray(canvas)
            assert independent_numeric_digest(rgb) == receipt["tile_RGB_digest"]["sha256"]
            return rgb
        for slot in SLOTS:
            pick = selection["slots"][slot]
            if slot not in first:
                assert pick["status"] == "absent" and pick["entire_compact_instance_catalogue_scanned"]
                continue
            expected = first[slot]
            for field in ("shard", "topology", "row_ordinal"):
                assert pick[field] == expected[field], ("first occurrence", slot, field)
            selected = pick["instance"]
            expected_id = "opp_" + stable([meta["graph_version"], expected["topology"], ids[expected["members"]].tolist()])
            assert selected["opportunity_id"] == expected_id
            description = oracle.describe(points[expected["members"]])
            for field, value in description.items():
                assert selected[field] == value
            evidence = load(atlas / (slot + ".json"))
            assert evidence["selection"] == pick and evidence["source_header_sha256"] == sha(header_path)
            assert evidence["source_WSI"] == header["path"] and evidence["graph_version"] == meta["graph_version"]
            indices = [cell["cell_index"] for cell in evidence["cells"]]
            assert indices == expected["members"]
            assert evidence["drawn_edges"] == [[a, b] for a, b in combinations(indices, 2) if b in ix[ip[a]:ip[a + 1]]]
            with np.load(atlas / (slot + ".npz"), allow_pickle=False) as saved:
                for i, cell in enumerate(evidence["cells"]):
                    row = raw_tile(cell["tile_id"]).loc[cell["cell_id"]]
                    assert ids[cell["cell_index"]] == cell["cell_id"]
                    equal_array([cell["x_um"], cell["y_um"]], points[cell["cell_index"]], "atlas cell physical coordinates")
                    assert list(row.bbox_local) == cell["bbox_local"] and list(row.bbox_global_um) == cell["bbox_global_um"]
                    assert int(row.raw_type) == cell["raw_type"]
                    y0, x0, y1, x1 = map(int, row.bbox_local)
                    crop = np.ascontiguousarray(independent_rgb(cell["tile_id"])[y0:y1, x0:x1])
                    packed = np.load(compact / "raw" / (cell["tile_id"] + ".masks.npy"), mmap_mode="r")
                    binary = np.unpackbits(packed[row.mask_offset:row.mask_offset + row.mask_bytes], bitorder="little")
                    binary = binary[:row.mask_height * row.mask_width].reshape(row.mask_height, row.mask_width).astype(bool)
                    equal_array(saved[f"cell{i}_rgb"], crop, "every atlas RGB pixel")
                    equal_array(saved[f"cell{i}_mask"], binary, "every atlas nuclear mask pixel")
                    assert independent_numeric_digest(crop) == cell["RGB_crop_digest"]["sha256"]
                    assert independent_numeric_digest(binary) == cell["exact_mask_digest"]["sha256"]
                    assert int(binary.sum()) == cell["mask_pixels"]
                    assert cell["tile_receipt_sha256"] == sha(compact / "raw" / (cell["tile_id"] + ".complete.json"))
                    crop_count += 1
    expected_counts = np.bincount(node_owner, minlength=len(oracle.frame))
    with np.load(atlas / "whole_slide.npz", allow_pickle=False) as overview:
        equal_array(overview["patch_cell_counts"], expected_counts, "all atlas overview cells")
        assert np.count_nonzero(np.isfinite(overview["state_grid"])) == len(oracle.frame)
        assert np.count_nonzero(np.isfinite(overview["qualified_cell_count_grid"])) == len(oracle.frame)
        for i, patch in enumerate(oracle.frame.itertuples(index=False)):
            rc = int(patch.global_grid_row), int(patch.global_grid_column)
            assert overview["state_grid"][rc] == int(patch.probe_state) + 1
            assert overview["qualified_cell_count_grid"][rc] == expected_counts[i]
    overview = load(atlas / "whole_slide.json")
    assert overview["qualified_cells"] == overview["sum_patch_cell_counts"] == int(expected_counts.sum()) == len(ids)
    assert overview["patch_order"] == oracle.patch_ids.tolist() and overview["patches"] == len(oracle.frame)
    report = result(wsi_id=ctx.wsi_id, all_cross_patch_state_and_third_patch_counts={t: dict(total[t]) for t in TOPOS},
        query_cases=query_results, atlas_slots=len(SLOTS), atlas_present_slots=len(first),
        atlas_absent_slots=[slot for slot in SLOTS if slot not in first],
        atlas_all_source_crop_pixels_and_masks_checked=crop_count,
        atlas_first_occurrence_all_fields_and_graph_edges_verified=True,
        overview_all_nodes=len(ids), overview_all_patches=len(oracle.frame),
        metadata_sha256=sha(compact / "metadata.json"), atlas_complete_sha256=sha(atlas / "complete.json"),
        atlas_selection_sha256=sha(atlas / "selection.json"),
        full_digital_image_numerical_review=True, rendered_image_visual_review_performed=False,
        pathology_semantics_review=False, wall_seconds=time.monotonic() - start_time)
    path = ctx.result_dir / "verification/delivery_complete.json"
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
                         default=lambda x: x.item() if hasattr(x, "item") else str(x)).encode() + b"\n"
    with ctx.budget.artifact(path, len(encoded) + 65536) as stream:
        stream.write(encoded)
    return report
