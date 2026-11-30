"""Independent bounded owner and v3 geometry checks for the single probe.

The owner oracle visits actual closed segments directly, unions by actual
region pair, and uses no production line-envelope or fragment-host state.
Real verification uses fixed first/middle/last patches of the authorized
sentinel configurations; it does not create additional experiment patients.
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from ..v16_3 import spatial as s
from ..v16_3b.runner import load_regions
from ..v16_3c.geometry import patch_geometry_v3, RetainedBoundaryCache
from ..v16_3c.verification import FrozenSourceReader, boundary_oracle, resource_identity
from .geometry import (PX, AREA, RADIUS, ROLE_NAMES, INVALID_OWNER, OUTER_OWNER, MULTI_OWNER,
                       patch_partition, owner_metadata, _write_json)


def _same_keyed_values(left, right, keys, values):
    """Compare necessary scientific fields independent of column order/dtype."""
    if len(left) != len(right):
        return False
    columns = list(keys) + list(values)
    first = left[columns].sort_values(columns, kind="stable").reset_index(drop=True)
    second = right[columns].sort_values(columns, kind="stable").reset_index(drop=True)
    return all(np.array_equal(first[name].to_numpy(), second[name].to_numpy()) for name in columns)


def direct_owner_oracle(mask, row, column, region, state, segments, interfaces,
                        retained_clear, pair_owner):
    """Independent direct squared distances and actual-pair owner partition."""
    mask = np.asarray(mask, bool)
    yy, xx = np.indices(mask.shape, dtype=np.float64)
    xx += int(column) * PX + .5
    yy += int(row) * PX + .5
    xmin, xmax, ymin, ymax = float(xx.min()), float(xx.max()), float(yy.min()), float(yy.max())
    metadata = {int(r.interface_id): (int(r.region_a), int(r.region_b),
                                     int(r.state_a), int(r.state_b))
                for r in interfaces.itertuples(index=False)}
    hits, semantics = {}, {}
    candidate_segments = 0
    for segment in segments.itertuples(index=False):
        a, b, sa, sb = metadata[int(segment.interface_id)]
        if int(region) not in (a, b):
            continue
        xlo, xhi = sorted((float(segment.x0_px), float(segment.x1_px)))
        ylo, yhi = sorted((float(segment.y0_px), float(segment.y1_px)))
        if xlo > xmax + RADIUS or xhi < xmin - RADIUS or ylo > ymax + RADIUS or yhi < ymin - RADIUS:
            continue
        if xlo != xhi and ylo != yhi:
            raise ValueError("oracle expects exact axis-aligned shared contacts")
        key = tuple(sorted((a, b)))
        if key not in hits:
            hits[key] = np.zeros(mask.shape, bool)
        dx = np.maximum(np.maximum(xlo - xx, xx - xhi), 0)
        dy = np.maximum(np.maximum(ylo - yy, yy - yhi), 0)
        hits[key] |= mask & (dx*dx + dy*dy <= RADIUS*RADIUS)
        lo, hi = sorted((sa, sb))
        semantics[key] = 100 + 20*lo + hi
        candidate_segments += 1
    count = np.zeros(mask.shape, np.int32)
    for hit in hits.values():
        count += hit
    token = np.where(mask, 1, 0).astype(np.uint16)
    owner = np.where(mask, OUTER_OWNER, INVALID_OWNER).astype(np.int32)
    interior = mask & (count == 0) & np.asarray(retained_clear, bool)
    token[interior], owner[interior] = 10 + int(state), int(region)
    for pair, hit in hits.items():
        selected = hit & (count == 1)
        token[selected], owner[selected] = semantics[pair], int(pair_owner[pair])
    multi = mask & (count >= 2)
    token[multi], owner[multi] = 2, MULTI_OWNER
    return {"tokens": token, "actual_owner": owner, "region_pair_count": np.minimum(count, 2).astype(np.uint8),
            "candidate_segments": candidate_segments}


def _fixture(records):
    segments = pd.DataFrame(records, columns=["interface_id", "region_a", "region_b", "state_a", "state_b",
                                              "x0_px", "y0_px", "x1_px", "y1_px"])
    interfaces = segments[["interface_id", "region_a", "region_b", "state_a", "state_b"]].drop_duplicates().reset_index(drop=True)
    return segments, interfaces


def synthetic_verification(output_path=None):
    """Adversarial fixtures covering owner identity and inherited v3 semantics."""
    full = np.ones((PX, PX), bool)
    closed = np.ones_like(full)
    no_clearance = np.zeros_like(full)
    fragmented = [(0, 0, 1, 2, 14, 224, 0, 224, 32),
                  (1, 0, 1, 2, 14, 224, 96, 224, 128),
                  (2, 0, 1, 2, 14, 224, 192, 224, 224)]
    cases = [
        ("same_pair_three_fragments_one_actual_owner", fragmented, full, no_clearance, 0, 2),
        ("different_actual_pairs_same_state_pair_remain_multi", fragmented + [(3, 0, 2, 2, 14, 0, 0, 0, 224)], full, no_clearance, 0, 2),
        ("different_state_pairs_remain_multi", fragmented + [(3, 0, 2, 2, 7, 0, 0, 0, 224)], full, closed, 0, 2),
        ("unrelated_region_buffer_is_clipped", [(0, 3, 4, 2, 14, 112, 0, 112, 224)], full, closed, 0, 2),
        ("horizontal_and_vertical_closed_segments", [(0, 0, 1, 2, 14, 0, 224, 90, 224), (1, 0, 1, 2, 14, 224, 100, 224, 224)], full, closed, 0, 2),
        ("no_boundary_and_no_interface_is_region_interior", [], full, closed, 0, 2),
        ("retained_boundary_prevents_only_interior", [], full, no_clearance, 0, 2),
    ]
    hole = full.copy()
    hole[40:80, 80:120] = False
    cases.append(("invalid_support_has_no_owner", fragmented, hole, closed, 0, 2))
    records = []
    for name, data, mask, clear, region, state in cases:
        segments, interfaces = _fixture(data)
        pairs = sorted({tuple(sorted((int(r.region_a), int(r.region_b)))) for r in interfaces.itertuples(index=False)})
        pair_owner = {pair: 10 + i for i, pair in enumerate(pairs)}
        got = patch_partition(mask, 0, 0, region, state, segments, interfaces, clear, pair_owner)
        oracle = direct_owner_oracle(mask, 0, 0, region, state, segments, interfaces, clear, pair_owner)
        old = patch_geometry_v3(mask, 0, 0, region, state, segments, interfaces, clear,
                                np.zeros_like(mask))
        differences = {key: int(np.count_nonzero(got[key] != oracle[key]))
                       for key in ("tokens", "actual_owner", "region_pair_count")}
        differences["old_v3_semantic_tokens"] = int(np.count_nonzero(got["tokens"] != old["tokens"]))
        checks = {"direct_oracle_exact": not any(differences.values()),
                  "support_partition_exact": np.array_equal(got["tokens"] > 0, mask),
                  "owner_iff_Core": np.array_equal(got["actual_owner"] >= 0, got["tokens"] >= 10)}
        if name.startswith("same_pair"):
            checks["three_fragments_not_multi"] = not np.any(got["tokens"] == 2) and np.any(got["tokens"] >= 100)
            checks["one_actual_interface_owner"] = len(np.unique(got["actual_owner"][got["tokens"] >= 100])) == 1
        if name.startswith("different_actual"):
            checks["same_colours_do_not_merge_actual_owners"] = bool(np.any(got["tokens"] == 2))
        if name.startswith("unrelated"):
            checks["unrelated_pair_never_hits"] = bool(np.all(got["tokens"] == 12))
        if name.startswith("invalid"):
            checks["invalid_owner_exact"] = bool(np.all(got["actual_owner"][~mask] == INVALID_OWNER))
        records.append({"fixture": name, "passed": all(checks.values()), "checks": checks, "differences": differences})
    # A connected same-state component and actual contact graph are tested with
    # a tiny hand-built PreparedSupport; no acquisition or image read occurs.
    frame = pd.DataFrame({"patient_id": ["fixture"]*6, "wsi_id": ["fixture"]*6,
                          "patch_id": [f"p{i}" for i in range(6)],
                          "global_grid_row": [0, 0, 0, 1, 1, 1], "global_grid_column": [0, 1, 2, 0, 1, 2],
                          "effective_support_pixels": [10, 20, 30, 40, 50, 60],
                          "actual_valid_tissue_area_um2": [2.5, 5., 7.5, 10., 12.5, 15.]})
    contacts = pd.DataFrame({"patch_a": [0, 1, 0, 1, 3, 4], "patch_b": [1, 2, 3, 4, 4, 5],
                             "length_um": [1., 2., 3., 4., 5., 6.]})
    prep = s.PreparedSupport(None, frame, None, contacts, pd.DataFrame(), pd.DataFrame(index=range(6)), Path("fixture"))
    labels = np.array([2, 2, 14, 14, 2, 14])
    rebuilt = s.build_regions(prep, labels)
    expected = np.array([0, 0, 1, 2, 0, 3])
    region_checks = {"actual_contacts_only_components": np.array_equal(rebuilt["patch_region"], expected),
                     "disconnected_same_state_regions_distinct": rebuilt["patch_region"][2] != rebuilt["patch_region"][5],
                     "actual_support_area_conserved": int(rebuilt["regions"].effective_support_pixels.sum()) == 210,
                     "small_regions_use_actual_area": rebuilt["summary"]["small_region_support_pixels"] == 130}
    records.append({"fixture": "new_labels_rebuild_regions_actual_contacts", "passed": all(region_checks.values()), "checks": region_checks})
    result = {"passed": all(row["passed"] for row in records), "checks": records,
              "scope": "synthetic owner/region and v3 semantic-preservation fixtures; no scientific acceptance",
              "resources": resource_identity()}
    if output_path:
        _write_json(output_path, result)
    if not result["passed"]:
        raise AssertionError("synthetic actual-owner verification failed")
    return result


def _retained_oracle(task, reader, row, column):
    halo = RADIUS + 1
    y0, x0 = int(row)*PX - halo, int(column)*PX - halo
    source = reader.sources(y0, y0 + PX + 2*halo, x0, x0 + PX + 2*halo)
    valid = reader.support(y0, y0 + PX + 2*halo, x0, x0 + PX + 2*halo)
    if not np.array_equal(source == 0, valid):
        raise RuntimeError("independent frozen-source classification changed support")
    core = (slice(halo, halo + PX), slice(halo, halo + PX))
    return valid[core], ~boundary_oracle(valid, source, core)


def old_label_bounded_verification(tasks, output_path=None):
    """Preserve old v3 tokens/roles/area on first/middle/last of 3 baselines."""
    table = pd.DataFrame(tasks)
    selected = table[table.kind.eq("baseline") & table.patient_id.isin(
        ["TCGA-3M-AB47", "TCGA-BR-7703", "TCGA-CD-8524"])]
    if len(selected) != 3 or selected.patient_id.nunique() != 3:
        raise ValueError("exactly the three authorized sentinel baselines required")
    records = []
    for task in selected.to_dict("records"):
        prep = s.load_prepared(task["prepared_dir"])
        old_geo = Path(task["old_v3_geometry"])
        old_summary = __import__("json").loads((old_geo / "geometry_summary.json").read_text())
        region_dir = task.get("region_dir") or old_summary["region_dir"]
        old_regions = load_regions(region_dir)
        if not np.array_equal(prep.frame.patch_id, old_regions["patch_mapping"].patch_id):
            raise ValueError("old labels not aligned to prepared patches")
        rebuilt = s.build_regions(prep, old_regions["patch_labels"])
        new_segments, new_interfaces = s.interface_segments(prep, rebuilt)
        segments_dir = Path(old_summary["shared_segments_dir"])
        old_segments = pd.read_parquet(segments_dir / "shared_interface_segments.parquet")
        old_interfaces = pd.read_parquet(segments_dir / "shared_interface_components.parquet")
        graph_checks = {"old_region_mapping_rebuilt_exact": np.array_equal(rebuilt["patch_region"], old_regions["patch_region"]),
                        "old_RAG_rebuilt_exact": _same_keyed_values(rebuilt["rag"], old_regions["rag"],
                            ["region_a", "region_b"], ["state_a", "state_b", "shared_boundary_um"]),
                        "old_actual_segments_rebuilt_exact": _same_keyed_values(new_segments, old_segments,
                            ["interface_id", "contact_id"], ["region_a", "region_b", "x0_px", "y0_px", "x1_px", "y1_px"]),
                        "old_interface_fragments_rebuilt_exact": _same_keyed_values(new_interfaces, old_interfaces,
                            ["interface_id"], ["region_a", "region_b", "state_a", "state_b", "shared_boundary_um", "segment_count"])}
        _, pairs = owner_metadata(rebuilt, new_interfaces, task)
        store = s.GeometryStore(old_geo, prep)
        source = RetainedBoundaryCache(prep, task["source_dir"])
        reader = FrozenSourceReader(task["prepared_dir"], task["source_dir"])
        samples = []
        for i in sorted({0, len(prep.frame)//2, len(prep.frame)-1}):
            row = prep.frame.iloc[i]
            rr, cc = int(row.global_grid_row), int(row.global_grid_column)
            mask = prep.support.patch(rr, cc)
            clear = source.patch_clear(i)
            region, state = int(rebuilt["patch_region"][i]), int(rebuilt["patch_labels"][i])
            got = patch_partition(mask, rr, cc, region, state, new_segments, new_interfaces, clear, pairs)
            oracle_mask, oracle_clear = _retained_oracle(task, reader, rr, cc)
            oracle = direct_owner_oracle(oracle_mask, rr, cc, region, state, old_segments, old_interfaces, oracle_clear, pairs)
            prior = store.patch(i)
            differences = {"old_v3_tokens": int(np.count_nonzero(got["tokens"] != prior)),
                           "old_v3_roles": int(np.count_nonzero(s._roles(got["tokens"]) != s._roles(prior))),
                           "independent_tokens": int(np.count_nonzero(got["tokens"] != oracle["tokens"])),
                           "independent_actual_owners": int(np.count_nonzero(got["actual_owner"] != oracle["actual_owner"])),
                           "independent_mask": int(np.count_nonzero(mask != oracle_mask)),
                           "retained_clear_on_D": int(np.count_nonzero(mask & (clear != oracle_clear))),
                           "support_area_pixels": abs(int((prior > 0).sum()) - int(mask.sum()))}
            samples.append({"patch_index": i, "patch_id": str(row.patch_id), "tested_centres": PX*PX,
                            "support_pixels": int(mask.sum()), "differences": differences,
                            "passed": not any(differences.values())})
        records.append({"task_id": task["task_id"], "old_geometry": str(old_geo), "graph_checks": graph_checks,
                        "samples": samples, "passed": all(graph_checks.values()) and all(x["passed"] for x in samples)})
    result = {"passed": all(r["passed"] for r in records), "records": records, "patient_count": 3,
              "bounded_patch_count": sum(len(r["samples"]) for r in records),
              "scope": "old labels rebuilt on unchanged D; bounded actual owner and old v3 token/role/area preservation",
              "resources": resource_identity()}
    if output_path:
        _write_json(output_path, result)
    if not result["passed"]:
        raise AssertionError("bounded old-label owner/v3 preservation verification failed")
    return result


def _independent_region_checks(prep, patch, region_frame, rag):
    """Independent BFS connectivity and area/RAG reductions for new labels."""
    labels, reported = patch.final_global_state.to_numpy(int), patch.region_id.to_numpy(int)
    graph = defaultdict(list)
    for edge in prep.contacts.itertuples(index=False):
        a, b = int(edge.patch_a), int(edge.patch_b)
        if labels[a] == labels[b]:
            graph[a].append(b)
            graph[b].append(a)
    expected = np.full(len(patch), -1, np.int32)
    next_id = 0
    for begin in range(len(patch)):
        if expected[begin] >= 0:
            continue
        expected[begin] = next_id
        queue = deque([begin])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if expected[neighbor] < 0:
                    expected[neighbor] = next_id
                    queue.append(neighbor)
        next_id += 1
    expected_rag = defaultdict(float)
    for edge in prep.contacts.itertuples(index=False):
        a, b = int(expected[int(edge.patch_a)]), int(expected[int(edge.patch_b)])
        if a != b:
            expected_rag[tuple(sorted((a, b)))] += float(edge.length_um)
    observed_rag = {(int(r.region_a), int(r.region_b)): float(r.shared_boundary_um) for r in rag.itertuples(index=False)}
    area = np.bincount(expected, weights=prep.frame.effective_support_pixels.to_numpy(np.int64)).astype(np.int64)
    count = np.bincount(expected)
    return {"independent_BFS_components_exact": np.array_equal(expected, reported),
            "independent_positive_contact_RAG_exact": dict(expected_rag) == observed_rag,
            "all_region_actual_area_exact": np.array_equal(area, region_frame.effective_support_pixels.to_numpy(np.int64)),
            "all_region_patch_count_exact": np.array_equal(count, region_frame.valid_patch_count.to_numpy(np.int64))}


def verify_geometry(task, output_dir, output_path=None):
    """Independent small tables and fixed replay patches of one new geometry."""
    out = Path(output_dir)
    geo = out if (out / "geometry_summary.json").exists() else out / "geometry"
    summary = __import__("json").loads((geo / "geometry_summary.json").read_text())
    prep = s.load_prepared(task["prepared_dir"])
    region_dir = Path(summary["region_dir"])
    patch = pd.read_parquet(region_dir / "patch_region_mapping.parquet")
    regions = pd.read_parquet(region_dir / "regions.parquet")
    rag = pd.read_parquet(region_dir / "region_adjacency.parquet")
    stats = pd.read_parquet(geo / "patch_statistics.parquet")
    owners = pd.read_parquet(geo / "partition_owners.parquet")
    segments = pd.read_parquet(geo / "shared_interface_segments.parquet")
    interfaces = pd.read_parquet(geo / "shared_interface_components.parquet")
    states = pd.read_csv(geo / "state_areas.tsv", sep="\t")
    pairs = pd.read_csv(geo / "state_pair_areas.tsv", sep="\t")
    core = sum(int(stats[name + "_pixels"].sum()) for name in ("interior", "interface"))
    checks = _independent_region_checks(prep, patch, regions, rag)
    original_segments = prep.segments.copy()
    patch_regions = patch.region_id.to_numpy(np.int64)
    first_region = patch_regions[original_segments.patch_a.to_numpy(np.int64)]
    second_region = patch_regions[original_segments.patch_b.to_numpy(np.int64)]
    original_segments["region_a"] = np.minimum(first_region, second_region)
    original_segments["region_b"] = np.maximum(first_region, second_region)
    original_segments = original_segments[original_segments.region_a.ne(original_segments.region_b)]
    checks["all_shared_segments_exact_original_contacts_for_new_regions"] = _same_keyed_values(
        original_segments, segments, ["contact_id", "patch_a", "patch_b"],
        ["region_a", "region_b", "x0_px", "y0_px", "x1_px", "y1_px"])
    checks.update(all_patch_keys_preserved=np.array_equal(prep.frame.patch_id, patch.patch_id) and np.array_equal(prep.frame.patch_id, stats.patch_id),
                  all_patch_D_pixels_exact=np.array_equal(stats.pixel_count, prep.frame.effective_support_pixels),
                  all_patch_role_area_conservation=np.array_equal(stats[[name + "_pixels" for name in ROLE_NAMES]].sum(axis=1), stats.pixel_count),
                  all_summary_integer_sums_exact=all(int(stats[key].sum()) == summary[key] for key in ["pixel_count", "retained_boundary_clearance_upper_pixels", *[name + "_pixels" for name in ROLE_NAMES]]),
                  unique_actual_owner_ids=owners.actual_owner.is_unique and np.array_equal(owners.actual_owner, np.arange(len(owners))),
                  unique_versioned_partition_ids=owners.partition_instance_id.is_unique,
                  owner_carrier_area_equals_Core=int(owners.carrier_pixels.sum()) == core,
                  all_20_states=states.state_id.tolist() == list(range(20)),
                  all_190_pairs=list(zip(pairs.state_a, pairs.state_b)) == [(a, b) for a in range(20) for b in range(a+1, 20)],
                  state_area_totals_exact=int(states.tissue_pixels.sum()) == summary["pixel_count"] and int(states.v3_interior_pixels.sum()) == summary["interior_pixels"],
                  pair_area_totals_exact=int(pairs.v3_interface_pixels.sum()) == summary["interface_pixels"])
    inside = owners[owners.owner_kind.eq("interior")]
    boundary = owners[owners.owner_kind.eq("interface")]
    region_states = regions.final_global_state.to_numpy(np.int64)
    checks["interior_actual_owner_is_one_region"] = (
        np.array_equal(inside.actual_owner.to_numpy(), np.arange(len(regions)))
        and np.array_equal(inside.region_a.to_numpy(), np.arange(len(regions)))
        and inside.region_b.eq(-1).all()
        and np.array_equal(inside.semantic_token.to_numpy(), 10 + region_states))
    observed_pairs = list(zip(boundary.region_a.astype(int), boundary.region_b.astype(int)))
    rag_pairs = sorted(zip(rag.region_a.astype(int), rag.region_b.astype(int)))
    checks["interface_actual_owners_biject_actual_RAG_pairs"] = (
        len(observed_pairs) == len(set(observed_pairs)) and sorted(observed_pairs) == rag_pairs
        and all(a < b for a, b in observed_pairs))
    checks["actual_pair_colour_tokens_exact"] = all(
        int(row.semantic_token) == 100 + 20*min(region_states[int(row.region_a)], region_states[int(row.region_b)])
                                   + max(region_states[int(row.region_a)], region_states[int(row.region_b)])
        for row in boundary.itertuples(index=False))
    pair_owner = {(int(r.region_a), int(r.region_b)): int(r.actual_owner)
                  for r in owners[owners.owner_kind.eq("interface")].itertuples(index=False)}
    reader = FrozenSourceReader(task["prepared_dir"], task["source_dir"])
    replay = pd.read_csv(geo / "replay_patches.tsv", sep="\t")
    checks["fixed_first_middle_last_replays"] = set(replay.patch_index) == {0, len(patch)//2, len(patch)-1}
    samples = []
    for row in replay.itertuples(index=False):
        mask, clear = _retained_oracle(task, reader, int(row.row), int(row.column))
        oracle = direct_owner_oracle(mask, row.row, row.column, int(row.patch_region), int(row.patch_state),
                                     segments, interfaces, clear, pair_owner)
        with np.load(geo / row.filename, allow_pickle=False) as saved:
            differences = {"tokens": int(np.count_nonzero(saved["tokens"] != oracle["tokens"])),
                           "actual_owner": int(np.count_nonzero(saved["actual_owner"] != oracle["actual_owner"])),
                           "mask": int(np.count_nonzero(np.unpackbits(saved["mask"], axis=1, bitorder="little") != mask)),
                           "retained_clear_on_D": int(np.count_nonzero(mask & (np.unpackbits(saved["retained_clear"], axis=1, bitorder="little").astype(bool) != clear)))}
        samples.append({"patch_index": int(row.patch_index), "support_pixels": int(mask.sum()),
                        "tested_centres": PX*PX, "candidate_segments": oracle["candidate_segments"],
                        "differences": differences, "passed": not any(differences.values())})
    result = {"task_id": task["task_id"], "source": str(geo), "passed": all(checks.values()) and all(r["passed"] for r in samples),
              "all_patch_rows": len(patch), "checks": {k: bool(v) for k, v in checks.items()}, "samples": samples,
              "scope": "all small integer/owner/region tables; independent retained-edge and direct actual-pair oracle at fixed replay patches",
              "resources": resource_identity()}
    if output_path:
        _write_json(output_path, result)
    if not result["passed"]:
        raise AssertionError("new geometry independent verification failed: " + str(task["task_id"]))
    return result
