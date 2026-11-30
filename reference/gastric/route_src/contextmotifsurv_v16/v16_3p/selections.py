"""Frozen BR selections and sparse exact locus-owner area/Q reductions.

No WSI or SQLite is opened. The public O canonical bytes and actual locus keys
are retained; multiple loci of one type remain ambiguous. Selection manifests
are immutable once their atomic completion receipt exists.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
NAMESPACE = "v16_3p_br_uncolored_opportunity_v1"
CATALOGUE = "v16_3o_fixed_baseline_motif_catalogue_v1"
WSI = "TCGA-BR-7703-01Z-00-DX1"
PATIENT = "TCGA-BR-7703"
RESULT = ROOT / "results" / NAMESPACE
OUT = RESULT / "selections"
MANIFEST = ROOT / "manifests" / NAMESPACE / "selections"
PROVENANCE = ROOT / "provenance" / NAMESPACE / "selections"
OLD = ROOT / "results" / CATALOGUE
BR = OLD / "configurations/G/baseline" / WSI
CARRIER = "actual_parent_set_view_relation_anchor_locus_v1"
TOPOLOGIES = ("dyad", "open_path", "triangle")
VIEWS = ("contact_only", "proximity_only", "typed_union")
PRIMARY = ("none", "single", "same_type_only_multi", "cross_type_multi", "unknown")


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows)
    temp = path.with_name(path.name + ".pending")
    pq.write_table(table, temp, compression="zstd", row_group_size=65536)
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifests():
    with (MANIFEST / "selection_manifests.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def freeze_selections():
    """Freeze every ID before cell inference; reentry only returns receipt."""
    receipt = MANIFEST / "complete.json"
    if receipt.exists():
        result = json.loads(receipt.read_text())
        assert sha256(MANIFEST / "selection_manifests.jsonl") == result["manifest_sha256"]
        return result
    started = now()
    from ..v16_3o.compact import CompactReader
    from ..v16_3o.membership import selection_manifest
    reader = CompactReader(BR / "compact")
    assert reader.summary["windows"] == 2009
    assert reader.summary["loci"] == 17026
    assert len(reader.types) == 2093
    types = pq.read_table(OLD / "catalogue/types.parquet").to_pylist()
    assert len(types) == 7693
    type_by_num = {int(t["type_numeric"]): t for t in types}
    assert len(type_by_num) == 7693
    assert len({t["type_key"] for t in types}) == 7693
    for typ in types:
        canonical = typ["canonical_json"]
        decoded = json.loads(canonical)
        assert typ["type_key"] == "type_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        assert decoded["contract"] == CATALOGUE
        assert all(key in decoded for key in ("states", "roles", "edge_codes", "pair_order", "graph_contract", "state_schema", "window_contract"))
    for numeric, typ in reader.types.items():
        assert typ == type_by_num[numeric]
    area = np.load(BR / "support/footprint_area_px.npy", mmap_mode="r")
    locus_types = np.load(BR / "support/locus_type_numeric.npy", mmap_mode="r")
    loci = []
    by_type = defaultdict(list)
    for loc in reader.iter_loci():
        lid = int(loc["locus_id"])
        numeric = int(loc["type_numeric"])
        assert numeric == int(locus_types[lid])
        record = {"locus_id": lid, "locus_key": loc["locus_key"], "type_numeric": numeric,
                  "type_key": loc["type_key"], "view": loc["view"], "node_count": loc["node_count"],
                  "footprint_area_px": int(area[lid]), "region_ids": loc["region_ids"],
                  "seed_i": loc["seed_i"], "seed_j": loc["seed_j"], "window_count": loc["window_count"]}
        loci.append(record)
        by_type[numeric].append(record)
    loci.sort(key=lambda r: r["locus_id"])
    assert [r["locus_id"] for r in loci] == list(range(17026))
    selections = []
    frozen_time = now()

    def add(sid, family, chosen, view, order, rules):
        ordered = sorted(chosen, key=lambda t: t["canonical_json"].encode("utf-8"))
        locus_rows = sorted([r for t in ordered for r in by_type.get(int(t["type_numeric"]), [])], key=lambda r: r["locus_key"])
        record = selection_manifest(sid, locus_keys=[r["locus_key"] for r in locus_rows],
                                    type_keys=[t["type_key"] for t in ordered], rules=rules, wsi_id=WSI)
        record.update({"measurement_namespace": NAMESPACE, "selection_family": family,
                       "frozen_UTC": frozen_time, "view": view, "node_count": order,
                       "type_numerics": [int(t["type_numeric"]) for t in ordered],
                       "canonical_json": [t["canonical_json"] for t in ordered],
                       "locus_ids": [r["locus_id"] for r in locus_rows],
                       "background_status": "present" if locus_rows else "background_absent",
                       "selection_reason": "all_catalogue_types_in_view_order" if family == "group" else
                           "each_of_all_7693_catalogue_types" if family == "single_type" else
                           "first_two_BR_present_types_by_original_canonical_JSON_UTF8_bytes",
                       "same_type_multiple_loci": "ambiguous_never_merge_or_choose",
                       "formal_primary_adoption": False})
        selections.append(record)

    for view in VIEWS:
        for order in (2, 3):
            chosen = [t for t in types if t["view"] == view and t["node_count"] == order]
            add(f"P_group__{view}__{order}", "group", chosen, view, order,
                [{"view": view, "node_count": order}])
    for typ in sorted(types, key=lambda t: int(t["type_numeric"])):
        add("P_single__" + typ["type_key"], "single_type", [typ], typ["view"], typ["node_count"], [])
    pair_ledger = []
    for view in VIEWS:
        for order in (2, 3):
            candidates = sorted([t for t in types if t["view"] == view and t["node_count"] == order and by_type.get(int(t["type_numeric"]))],
                                key=lambda t: t["canonical_json"].encode("utf-8"))
            sid = f"P_pair__{view}__{order}"
            if len(candidates) < 2:
                pair_ledger.append({"selection_id": sid, "status": "insufficient_distinct_BR_types", "eligible_types": len(candidates)})
                add(sid, "pair", [], view, order, [])
            else:
                add(sid, "pair", candidates[:2], view, order, [])
                assert all(by_type[int(t["type_numeric"])] for t in candidates[:2])
                pair_ledger.append({"selection_id": sid, "status": "frozen", "eligible_types": len(candidates),
                                    "type_keys": [t["type_key"] for t in candidates[:2]],
                                    "canonical_json": [t["canonical_json"] for t in candidates[:2]]})
    assert len(selections) == 7705 and len({s["selection_id"] for s in selections}) == 7705
    MANIFEST.mkdir(parents=True, exist_ok=True)
    path = MANIFEST / "selection_manifests.jsonl"
    temp = path.with_name(path.name + ".pending")
    with temp.open("w") as stream:
        for record in selections:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp.replace(path)
    for record in selections:
        if record["selection_family"] != "single_type":
            write_json(MANIFEST / (record["selection_id"] + ".json"), record)
    write_json(MANIFEST / "fixed_pairs.json", pair_ledger)
    write_table(MANIFEST / "selection_index.parquet", [{k: v for k, v in s.items() if k not in ("locus_keys", "locus_ids", "canonical_json", "rules")} for s in selections])
    write_table(OUT / "locus_lookup.parquet", loci)
    write_table(OUT / "catalogue_types.parquet", types)
    records = []
    for file in (OLD / "catalogue/types.parquet", BR / "compact/complete.json", BR / "support/atoms.parquet",
                 BR / "support/atom_locus_offsets.npy", BR / "support/atom_loci.i64", BR / "support/locus_type_numeric.npy"):
        st = file.stat()
        records.append({"path": str(file), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256(file)})
    write_json(PROVENANCE / "selection_input_binding.json", {"inputs": records, "SQLite_opened": False, "WSI_read": False})
    result = {"schema": "v16_3p_frozen_selection_bundle_v1", "status": "complete", "frozen": True,
              "started_UTC": started, "frozen_UTC": frozen_time, "completed_UTC": now(), "manifest_count": 7705,
              "groups": 6, "single_types": 7693, "pairs": 6, "BR_present_types": 2093, "BR_absent_types": 5600,
              "BR_loci": len(loci), "catalogue_namespace": CATALOGUE, "WSI": WSI,
              "manifest_sha256": sha256(path), "new_cell_inference_seen": False,
              "sorting": "original canonical_json encoded as UTF-8 byte strings; no hash/area/Q/OS ranking",
              "formal_adoption": False}
    write_json(receipt, result)
    return result


def build_sparse_area():
    receipt = OUT / "area_complete.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    frozen = freeze_selections()
    selections = load_manifests()
    loci = pq.read_table(OUT / "locus_lookup.parquet").to_pylist()
    atoms = pq.read_table(BR / "support/atoms.parquet").to_pylist()
    assert [int(a["atom_id"]) for a in atoms] == list(range(1758))
    total = sum(int(a["area_px"]) for a in atoms)
    unknown_area = sum(int(a["area_px"]) for a in atoms if not a["input_complete"])
    assert total == 150743585 and unknown_area == 0
    offsets = np.load(BR / "support/atom_locus_offsets.npy", mmap_mode="r")
    atom_loci = np.memmap(BR / "support/atom_loci.i64", dtype=np.int64, mode="r")
    type_selections = defaultdict(list)
    for index, sel in enumerate(selections):
        for t in sel["type_numerics"]:
            type_selections[t].append(index)
    main = [{**{name: 0 for name in PRIMARY}, "none": total - unknown_area, "unknown": unknown_area,
             "same_type_multiple_loci": 0, "different_type_conflict": 0} for _ in selections]
    type_area = defaultdict(Counter)
    locus_unique = Counter()
    sparse = []
    for atom in atoms:
        aid = int(atom["atom_id"])
        area = int(atom["area_px"])
        ids = atom_loci[int(offsets[aid]):int(offsets[aid + 1])].tolist()
        assert len(ids) == len(set(ids))
        selected = defaultdict(list)
        for lid in ids:
            for si in type_selections[loci[lid]["type_numeric"]]:
                selected[si].append(lid)
        for si, selected_ids in selected.items():
            selected_ids.sort()
            counts = Counter(loci[lid]["type_numeric"] for lid in selected_ids)
            n = len(selected_ids)
            same = any(count > 1 for count in counts.values())
            cross = len(counts) > 1
            pattern = "unknown" if not atom["input_complete"] else "single" if n == 1 else "cross_type_multi" if cross else "same_type_only_multi"
            owner = selected_ids[0] if pattern == "single" else -1
            row = {"selection_index": si, "selection_id": selections[si]["selection_id"], "atom_id": aid,
                   "area_px": area, "input_complete": bool(atom["input_complete"]), "pattern": pattern,
                   "locus_ids": selected_ids, "locus_count": n, "type_count": len(counts),
                   "type_numerics": sorted(counts), "type_locus_counts": [counts[t] for t in sorted(counts)],
                   "same_type_multiple_loci": same, "different_type_conflict": cross,
                   "owner_locus_id": owner, "owner_type_numeric": loci[owner]["type_numeric"] if owner >= 0 else -1}
            sparse.append(row)
            if pattern != "unknown":
                main[si]["none"] -= area
                main[si][pattern] += area
                if same:
                    main[si]["same_type_multiple_loci"] += area
                if cross:
                    main[si]["different_type_conflict"] += area
            for t, count in counts.items():
                target = type_area[(si, t)]
                target["union_area_px"] += area
                if pattern == "unknown":
                    target["input_unknown_area_px"] += area
                else:
                    target["single_type_unique_area_px" if count == 1 else "same_type_multi_locus_area_px"] += area
                    if cross:
                        target["cross_type_conflict_area_px"] += area
                    if pattern == "single":
                        target["selected_unique_area_px"] += area
            if owner >= 0:
                locus_unique[(si, owner)] += area
    rows = []
    type_rows = []
    locus_rows = []
    lookup = {t["type_numeric"]: t for t in pq.read_table(OUT / "catalogue_types.parquet").to_pylist()}
    type_fields = ("union_area_px", "input_unknown_area_px", "single_type_unique_area_px", "same_type_multi_locus_area_px", "cross_type_conflict_area_px", "selected_unique_area_px")
    for si, sel in enumerate(selections):
        ledger = main[si]
        assert sum(ledger[k] for k in PRIMARY) == total
        base = {"selection_index": si, "selection_id": sel["selection_id"], "selection_family": sel["selection_family"],
                "view": sel["view"], "node_count": sel["node_count"], "wsi_id": WSI,
                "catalogue_namespace": CATALOGUE, "carrier_version": CARRIER}
        rows.append({**base, "support_area_px": total, "background_status": sel["background_status"],
                     **{k + "_area_px": v for k, v in ledger.items()},
                     "multi_area_px": ledger["same_type_only_multi"] + ledger["cross_type_multi"],
                     "type_count": len(sel["type_numerics"]), "locus_count": len(sel["locus_ids"])})
        for t in sel["type_numerics"]:
            counts = type_area[(si, t)]
            type_rows.append({**base, "type_numeric": t, "type_key": lookup[t]["type_key"],
                              "background_status": "present" if counts["union_area_px"] else "background_absent",
                              **{key: counts[key] for key in type_fields},
                              "unique_area_lost_to_coselection_px": counts["single_type_unique_area_px"] - counts["selected_unique_area_px"]})
        for lid in sel["locus_ids"]:
            loc = loci[lid]
            unique = locus_unique[(si, lid)]
            locus_rows.append({**base, "locus_id": lid, "locus_key": loc["locus_key"],
                               "type_numeric": loc["type_numeric"], "type_key": loc["type_key"],
                               "footprint_area_px": loc["footprint_area_px"], "selected_unique_area_px": unique,
                               "nonunique_area_px": loc["footprint_area_px"] - unique})
    # Read-only O regression: no old measurement routine is called.
    by_id = {r["selection_id"]: r for r in rows}
    for original in pq.read_table(BR / "support/engineering_selection_summary.parquet").to_pylist():
        new = by_id[f"P_group__{original['view']}__{original['node_count']}"]
        for key in ("none", "single", "multi", "unknown", "same_type_multiple_loci", "different_type_conflict"):
            assert original[key] == new[key + "_area_px"], (new["selection_id"], key)
    single = {r["type_numeric"]: r for r in type_rows if r["selection_family"] == "single_type"}
    for original in pq.read_table(BR / "support/type_support_summary.parquet").to_pylist():
        new = single[original["type_numeric"]]
        assert original["union_area_px"] == new["union_area_px"]
        assert original["within_type_single_locus_area_px"] == new["selected_unique_area_px"]
        assert original["same_type_multi_locus_area_px"] == new["same_type_multi_locus_area_px"]
        assert original["unknown_area_px"] == new["input_unknown_area_px"]
    write_table(OUT / "sparse_selection_atoms.parquet", sparse)
    write_table(OUT / "selection_area.parquet", rows)
    write_table(OUT / "selection_type_area.parquet", type_rows)
    write_table(OUT / "selection_locus_area.parquet", locus_rows)
    pd.DataFrame([r for r in rows if r["selection_family"] != "single_type"]).to_csv(OUT / "group_pair_area.tsv", sep="\t", index=False)
    result = {"status": "complete", "completed_UTC": now(), "selection_count": len(selections),
              "D_area_px": total, "D_area_mm2": total / 4000000, "atoms": len(atoms), "sparse_atom_selection_rows": len(sparse),
              "selection_type_rows": len(type_rows), "selection_locus_rows": len(locus_rows),
              "all_O_six_group_areas_exact": True, "all_O_2093_single_type_areas_exact": True,
              "same_type_multiple_actual_loci_remain_ambiguous": True,
              "primary_ledger": "none/single/same_type_only_multi/cross_type_multi/unknown disjoint exhaustive D",
              "conflict_subledgers": "same_type_multiple_loci and different_type_conflict may overlap",
              "implicit_sparse_rows": "n_loci=0; none for complete atom, unknown for incomplete atom",
              "area_is_Q": False, "frozen_manifest_sha256": frozen["manifest_sha256"]}
    write_json(receipt, result)
    write_source_ledger("not_started", graph_version=None)
    return result


def write_source_ledger(br_status, graph_version=None):
    source = pd.read_csv(OLD / "catalogue/source_356_status.tsv", sep="\t", keep_default_na=False)
    assert len(source) == 356 and source.patient_id.nunique() == 356
    source = source.rename(columns={"catalogue_status": "O_tissue_catalogue_status", "measurement_status": "O_measurement_status"})
    source["P_cell_measurement_status"] = "not_processed"
    source.loc[source.patient_id.eq(PATIENT), "P_cell_measurement_status"] = br_status
    source["P_measured_wsi_id"] = [WSI if p == PATIENT else None for p in source.patient_id]
    source["P_graph_version"] = [graph_version if p == PATIENT else None for p in source.patient_id]
    source["P_Q"] = None
    source["P_Q_reference"] = ["selection_type_q.parquet; one specified WSI only" if p == PATIENT and br_status == "complete" else None for p in source.patient_id]
    source["P_O"] = None
    source["P_F"] = None
    source["P_O_F_reason"] = "cell_dictionary_not_frozen"
    source["patient_all_WSI_complete"] = False
    source["fixed_source_denominator"] = 356
    source.to_parquet(OUT / "source_356_status.parquet", index=False)
    source.to_csv(OUT / "source_356_status.tsv", sep="\t", index=False)


def _read_totals(path):
    path = Path(path)
    value = json.loads(path.read_text()) if path.suffix == ".json" else {
        r["cell_topology"]: r for r in pq.read_table(path).to_pylist()}
    if "topologies" in value:
        value = value["topologies"]
    assert set(value) == set(TOPOLOGIES)
    for topology in TOPOLOGIES:
        row = value[topology]
        for key in ("total", "valid_atom", "invalid_support", "input_unknown"):
            assert isinstance(row[key], int) and row[key] >= 0, (topology, key)
        assert row["total"] == row["valid_atom"] + row["invalid_support"] + row["input_unknown"]
    return value


def reduce_q(q_atom_path, opportunity_totals_path, graph_version, complete=True, output_directory=None):
    """Reduce one immutable graph's integer atom counts over every frozen S.

    ``complete=True`` requires the producer's adjacent complete.json receipt.
    Partial runs write a separate directory and keep every formal Q null.
    q_atom must be one nonnegative integer per atom/topology (zero may be sparse).
    """
    freeze_selections()  # Refuse altered selection bytes even on area-cache reentry.
    build_sparse_area()
    q_atom_path = Path(q_atom_path)
    opportunity_totals_path = Path(opportunity_totals_path)
    complete_path = q_atom_path.parent / "complete.json"
    if complete:
        if not complete_path.exists():
            raise ValueError("complete Q requires opportunity complete.json and upstream full-graph evidence")
        upstream = json.loads(complete_path.read_text())
        if upstream.get("status") not in ("complete", "verified_complete"):
            raise ValueError("opportunity producer has not marked all shards complete")
        if upstream.get("graph_version") != graph_version:
            raise ValueError("opportunity graph version mismatch")
        if upstream.get("wsi_id") != WSI or upstream.get("integer_conservation") is not True:
            raise ValueError("opportunity identity/conservation incomplete")
        if sha256(q_atom_path) != upstream.get("q_atom_sha256"):
            raise ValueError("q_atom file differs from complete opportunity receipt")
        if _read_totals(opportunity_totals_path) != upstream.get("totals"):
            raise ValueError("opportunity totals differ from complete opportunity receipt")
        graph_receipt_path = Path(upstream["graph_complete_path"])
        if not graph_receipt_path.resolve().is_relative_to(RESULT.resolve()):
            raise ValueError("upstream graph is outside the P namespace")
        if sha256(graph_receipt_path) != upstream["source_graph_receipt_sha256"]:
            raise ValueError("upstream graph completion identity changed")
        graph_receipt = json.loads(graph_receipt_path.read_text())
        if graph_receipt.get("status") != "complete" or graph_receipt.get("graph_version") != graph_version:
            raise ValueError("upstream whole-WSI graph is not complete")
    else:
        upstream = None
    qout = Path(output_directory) if output_directory is not None else OUT if complete else OUT / "partial_Q"
    if not qout.resolve().is_relative_to(RESULT.resolve()):
        raise ValueError("selection reductions must remain inside the P result namespace")
    qout.mkdir(parents=True, exist_ok=True)
    receipt_path = qout / "q_complete.json"
    source_binding = {"q_atom_sha256": sha256(q_atom_path), "opportunity_totals_sha256": sha256(opportunity_totals_path),
                      "graph_version": graph_version, "complete": bool(complete),
                      "selection_manifest_sha256": sha256(MANIFEST / "selection_manifests.jsonl")}
    if receipt_path.exists():
        result = json.loads(receipt_path.read_text())
        if result["input_binding"] != source_binding:
            raise ValueError("Q already reduced with different immutable inputs")
        return result
    selections = load_manifests()
    sparse = pq.read_table(OUT / "sparse_selection_atoms.parquet").to_pylist()
    type_area = pq.read_table(OUT / "selection_type_area.parquet").to_pylist()
    locus_area = pq.read_table(OUT / "selection_locus_area.parquet").to_pylist()
    area_rows = pq.read_table(OUT / "selection_area.parquet").to_pylist()
    atoms = pq.read_table(BR / "support/atoms.parquet").to_pylist()
    loci = pq.read_table(OUT / "locus_lookup.parquet").to_pylist()
    q = np.zeros((len(atoms), len(TOPOLOGIES)), dtype=np.int64)
    seen = set()
    for row in pq.read_table(q_atom_path).to_pylist():
        aid, topology, count = row["atom_id"], row["cell_topology"], row["q_atom"]
        if not isinstance(aid, int) or not 0 <= aid < len(atoms):
            raise ValueError("q_atom contains an unknown atom")
        if topology not in TOPOLOGIES or not isinstance(count, int) or count < 0:
            raise ValueError("q_atom must contain a nonnegative integer and frozen topology")
        key = (aid, topology)
        if key in seen:
            raise ValueError("q_atom duplicates are not silently summed")
        if "graph_version" in row and row["graph_version"] != graph_version:
            raise ValueError("q_atom graph version mismatch")
        if "wsi_id" in row and row["wsi_id"] != WSI:
            raise ValueError("q_atom WSI out of scope")
        seen.add(key)
        q[aid, TOPOLOGIES.index(topology)] = count
    totals = _read_totals(opportunity_totals_path)
    for ki, topology in enumerate(TOPOLOGIES):
        assert int(q[:, ki].sum()) == totals[topology]["valid_atom"]
    incomplete_ids = [int(a["atom_id"]) for a in atoms if not a["input_complete"]]
    q_unknown_atom = q[incomplete_ids].sum(axis=0) if incomplete_ids else np.zeros(3, np.int64)
    main = np.zeros((len(selections), len(TOPOLOGIES), len(PRIMARY)), np.int64)
    main[:, :, 0] = q.sum(axis=0) - q_unknown_atom
    main[:, :, 4] = q_unknown_atom + np.array([totals[k]["input_unknown"] for k in TOPOLOGIES], np.int64)
    conflicts = np.zeros((len(selections), len(TOPOLOGIES), 2), np.int64)
    type_count = defaultdict(lambda: np.zeros((len(TOPOLOGIES), 5), np.int64))
    locus_count = defaultdict(lambda: np.zeros((len(TOPOLOGIES), 2), np.int64))
    # type columns: support, single-type unique, same-type ambiguous, cross-type
    # conflict (overlaps same-type), selected actual-owner unique.
    for row in sparse:
        si, aid = int(row["selection_index"]), int(row["atom_id"])
        counts = q[aid]
        pattern = row["pattern"]
        if pattern == "unknown":
            continue
        main[si, :, 0] -= counts
        main[si, :, PRIMARY.index(pattern)] += counts
        if row["same_type_multiple_loci"]:
            conflicts[si, :, 0] += counts
        if row["different_type_conflict"]:
            conflicts[si, :, 1] += counts
        for t, n in zip(row["type_numerics"], row["type_locus_counts"]):
            target = type_count[(si, int(t))]
            target[:, 0] += counts
            target[:, 1 if n == 1 else 2] += counts
            if row["different_type_conflict"]:
                target[:, 3] += counts
            if pattern == "single":
                target[:, 4] += counts
        for lid in row["locus_ids"]:
            target = locus_count[(si, int(lid))]
            target[:, 0] += counts
            if lid == row["owner_locus_id"]:
                target[:, 1] += counts
    ledger_rows = []
    type_rows = []
    locus_rows = []
    base_common = {"wsi_id": WSI, "patient_id": PATIENT, "measurement_namespace": NAMESPACE,
                   "catalogue_namespace": CATALOGUE, "carrier_version": CARRIER, "graph_version": graph_version,
                   "source_complete": bool(complete), "O": None, "F": None, "O_F_reason": "cell_dictionary_not_frozen"}
    for si, sel in enumerate(selections):
        base = {**base_common, "selection_id": sel["selection_id"], "selection_index": si,
                "selection_family": sel["selection_family"], "view": sel["view"], "node_count": sel["node_count"]}
        for ki, topology in enumerate(TOPOLOGIES):
            values = main[si, ki]
            invalid = totals[topology]["invalid_support"]
            assert int(values.sum()) + invalid == totals[topology]["total"]
            assert bool(np.all(values >= 0))
            ledger_rows.append({**base, "cell_topology": topology, "total_opportunities": totals[topology]["total"],
                **{name + "_opportunities": int(values[j]) for j, name in enumerate(PRIMARY)},
                "invalid_support_opportunities": invalid,
                "multi_opportunities": int(values[2] + values[3]),
                "same_type_multiple_loci_opportunities": int(conflicts[si, ki, 0]),
                "different_type_conflict_opportunities": int(conflicts[si, ki, 1]),
                "Q": int(values[1]) if complete and not values[4] else None,
                "partial_Q": int(values[1]), "integer_conservation": True})
    for row in type_area:
        si, t = row["selection_index"], row["type_numeric"]
        counts = type_count[(si, t)]
        for ki, topology in enumerate(TOPOLOGIES):
            n = int(counts[ki, 4])
            unknown = int(main[si, ki, 4])
            if not complete:
                status = "source_incomplete_partial_Q_only"
            elif unknown:
                status = "input_unknown"
            elif row["background_status"] == "background_absent":
                status = "background_absent"
            elif n >= 100:
                status = "Q_at_least_100_uncolored"
            elif n > 0:
                status = "Q_below_100"
            elif row["selected_unique_area_px"] == 0:
                status = "only_ambiguous_support"
            elif counts[ki, 0] == 0:
                status = "positive_area_no_opportunities"
            else:
                status = "only_ambiguous_opportunities"
            type_rows.append({**row, **base_common, "cell_topology": topology, "Q": n if complete and not unknown else None,
                               "partial_Q": n, "Q_status": status, "Q_min": 100,
                               "Q_at_least_100": bool(n >= 100) if complete and not unknown else None,
                               "footprint_union_opportunities": int(counts[ki, 0]),
                               "single_type_unique_opportunities": int(counts[ki, 1]),
                               "same_type_ambiguous_opportunities": int(counts[ki, 2]),
                               "cross_type_conflict_opportunities": int(counts[ki, 3]),
                               "unique_Q_lost_to_coselection": int(counts[ki, 1]) - n,
                               "input_unknown_opportunities": unknown})
    for row in locus_area:
        counts = locus_count[(row["selection_index"], row["locus_id"])]
        for ki, topology in enumerate(TOPOLOGIES):
            unknown = int(main[row["selection_index"], ki, 4])
            n = int(counts[ki, 1])
            locus_rows.append({**row, **base_common, "cell_topology": topology, "Q": n if complete and not unknown else None,
                               "partial_Q": n, "footprint_opportunities": int(counts[ki, 0]),
                               "nonunique_opportunities": int(counts[ki, 0] - counts[ki, 1])})
    # Integer owner conservation per selection/topology across both type and locus.
    t_sums = Counter()
    l_sums = Counter()
    for row in type_rows:
        t_sums[(row["selection_index"], row["cell_topology"])] += row["partial_Q"]
    for row in locus_rows:
        l_sums[(row["selection_index"], row["cell_topology"])] += row["partial_Q"]
    for row in ledger_rows:
        key = (row["selection_index"], row["cell_topology"])
        assert t_sums[key] == l_sums[key] == row["partial_Q"]
    write_table(qout / "selection_q_ledger.parquet", ledger_rows)
    write_table(qout / "selection_type_q.parquet", type_rows)
    write_table(qout / "selection_locus_q.parquet", locus_rows)
    singles = [row for row in type_rows if row["selection_family"] == "single_type"]
    assert len(singles) == 7693 * 3
    write_table(qout / "single_type_q_7693x3.parquet", singles)
    gp = [row for row in type_rows if row["selection_family"] != "single_type"]
    write_table(qout / "group_pair_type_q.parquet", gp)
    pd.DataFrame([row for row in ledger_rows if row["selection_family"] != "single_type"]).to_csv(qout / "group_pair_q_ledger.tsv", sep="\t", index=False)
    pd.DataFrame([row for row in type_rows if row["selection_family"] == "pair"]).to_csv(qout / "fixed_pair_type_q.tsv", sep="\t", index=False)
    summary = []
    for topology in TOPOLOGIES:
        chosen = [row for row in singles if row["cell_topology"] == topology]
        summary.append({"cell_topology": topology, "types": 7693,
                        "status_counts": dict(Counter(row["Q_status"] for row in chosen)),
                        "Q_at_least_100_types": sum(row["Q_at_least_100"] is True for row in chosen),
                        "sum_across_single_type_Q_is_disjoint_total": False})
    result = {"status": "complete" if complete else "partial_only", "completed_UTC": now(), "input_binding": source_binding,
              "upstream_opportunity_complete_receipt": str(complete_path) if complete else None,
              "selection_count": len(selections), "type_topology_rows": len(type_rows), "single_type_topology_rows": len(singles),
              "locus_topology_rows": len(locus_rows), "selection_topology_rows": len(ledger_rows),
              "opportunity_totals": totals, "single_type_summary": summary,
              "integer_conservation_all_selections_topologies": True, "unique_locus_and_type_Q_agree": True,
              "O": None, "F": None, "O_F_reason": "cell_dictionary_not_frozen",
              "formal_adoption": False, "primary_context_frozen": False,
              "Q_is_independent_effective_sample_size": False, "patient_all_WSI_measured": False}
    write_json(receipt_path, result)
    if output_directory is None:
        write_source_ledger("complete" if complete else "partial", graph_version)
    return result


def query_atom_owner(atom_id, selection_id):
    """Query an exact atom's selected actual owner using the frozen sparse index."""
    atoms = pq.read_table(BR / "support/atoms.parquet", filters=[("atom_id", "=", int(atom_id))]).to_pylist()
    if len(atoms) != 1:
        raise ValueError("unknown atom id; D-exterior is not an atom")
    index = pq.read_table(MANIFEST / "selection_index.parquet", filters=[("selection_id", "=", selection_id)]).to_pylist()
    if len(index) != 1:
        raise ValueError("unknown or nonfrozen selection_id")
    base = {"selection_id": selection_id, "atom_id": int(atom_id), "wsi_id": WSI,
            "catalogue_namespace": CATALOGUE, "carrier_version": CARRIER, "owner": None}
    if not atoms[0]["input_complete"]:
        return {**base, "status": "input_unknown", "locus_ids": []}
    rows = pq.read_table(OUT / "sparse_selection_atoms.parquet",
                         filters=[("selection_id", "=", selection_id), ("atom_id", "=", int(atom_id))]).to_pylist()
    if not rows:
        return {**base, "status": "unassigned", "locus_ids": []}
    assert len(rows) == 1
    row = rows[0]
    if row["locus_count"] > 1:
        return {**base, "status": "ambiguous", "locus_ids": row["locus_ids"],
                "same_type_multiple_loci": row["same_type_multiple_loci"], "different_type_conflict": row["different_type_conflict"]}
    owner = pq.read_table(OUT / "locus_lookup.parquet", filters=[("locus_id", "=", row["owner_locus_id"])]).to_pylist()[0]
    return {**base, "status": "assigned", "locus_ids": row["locus_ids"], "owner": owner}
