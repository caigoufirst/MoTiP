"""Uncolored induced opportunities and color subsets of the identical host/Q.

This interface accepts an already frozen complete cell graph. It never creates
cell detections or tissue hosts, and it does not read any real cell asset.
Production graph construction still requires exact D edge/path qualification.
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
import math

VALID_EXCLUSIONS = {"ambiguous", "unassigned", "invalid_support", "input_unknown", "primary_context_not_frozen"}


def _canonical_color(ids, cells, edges):
    if any(cells[i].get("color") is None for i in ids):
        return None
    keys = []
    for ordering in permutations(ids):
        colors = [str(cells[i]["color"]) for i in ordering]
        relations = [int(tuple(sorted((a, b))) in edges) for a, b in combinations(ordering, 2)]
        keys.append(json.dumps([colors, relations], separators=(",", ":")))
    return min(keys)


def enumerate_uncolored_opportunities(graph):
    if not graph.get("frozen") or not graph.get("complete") or not graph.get("exact_D_edges") or not graph.get("exact_D_nodes"):
        raise ValueError("complete frozen graph with exact D-qualified nodes and edges is required")
    cells = {str(row["cell_id"]): dict(row) for row in graph["cells"]}
    if len(cells) != len(graph["cells"]):
        raise ValueError("cell IDs must be unique within each WSI graph")
    if any(row.get("valid", True) is not True or not math.isfinite(float(row["x_um"])) or
           not math.isfinite(float(row["y_um"])) for row in cells.values()):
        raise ValueError("graph contains an invalid/unqualified cell or nonfinite coordinate")
    edges = {tuple(sorted(map(str, edge))) for edge in graph["edges"]}
    if any(a == b or a not in cells or b not in cells for a, b in edges):
        raise ValueError("cell edges must refer to distinct present cells")
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b); neighbors[b].add(a)
    for ids in sorted(edges):
        yield {"cell_ids": ids, "shape": "dyad", "order": 2,
               "x_um": sum(float(cells[i]["x_um"]) for i in ids) / 2,
               "y_um": sum(float(cells[i]["y_um"]) for i in ids) / 2}
    # Every connected induced triad has a degree-two center. Only its
    # lexicographically first eligible center emits it, avoiding a global
    # all-triad set and preventing triangles from also becoming open paths.
    for center in sorted(neighbors):
        for a, b in combinations(sorted(neighbors[center]), 2):
            ids = tuple(sorted((center, a, b)))
            possible = [i for i in ids if all(j in neighbors[i] for j in ids if j != i)]
            if center != min(possible):
                continue
            edge_count = sum(tuple(sorted(pair)) in edges for pair in combinations(ids, 2))
            yield {"cell_ids": ids, "shape": "triangle" if edge_count == 3 else "open_path", "order": 3,
                   "x_um": sum(float(cells[i]["x_um"]) for i in ids) / 3,
                   "y_um": sum(float(cells[i]["y_um"]) for i in ids) / 3}


def count_opportunities(graphs, host_query, selection, colored_targets=None, source_contexts=None):
    """Enumerate without colors, anchor once, then color-subset O of shared Q.

    host_query(wsi_id,x_um,y_um,selection) returns the explicit O host status.
    Input graphs may repeat only as byte-identical frozen graph identities;
    repeats are ignored. Different graph versions for one WSI are rejected.
    source_contexts optionally supplies the frozen expected source/context
    ledger (patient_id,wsi_id,type_key,shape,status), with status complete,
    background_absent,input_unknown,incomplete_sampling. Without that ledger
    results are conditional on the supplied graph collection, and missing
    sources cannot be classified as absent or zero.
    exact_D_nodes/exact_D_edges assert the upstream exact geometric
    qualification; this module does not recreate that qualification from
    scalar flags. Invalid cells are rejected rather than silently removed.
    """
    q, observed, exclusions, by_host = Counter(), Counter(), Counter(), Counter()
    color_unknown, seen_graphs = Counter(), {}
    receipts = []
    total = 0
    for graph in graphs:
        identity = (str(graph["patient_id"]), str(graph["wsi_id"]))
        stamp = json.dumps(graph, sort_keys=True, separators=(",", ":"))
        if identity in seen_graphs:
            if seen_graphs[identity] != stamp:
                raise ValueError("multiple differing cell graph inputs for the same WSI")
            continue
        seen_graphs[identity] = stamp
        cells = {str(row["cell_id"]): row for row in graph["cells"]}
        edges = {tuple(sorted(map(str, edge))) for edge in graph["edges"]}
        for opportunity in enumerate_uncolored_opportunities(graph):
            total += 1
            host = host_query(identity[1], opportunity["x_um"], opportunity["y_um"], selection)
            status = host["status"]
            key0 = (*identity, opportunity["shape"])
            receipts.append({"patient_id": identity[0], "wsi_id": identity[1], "cell_ids": list(opportunity["cell_ids"]),
                             "shape": opportunity["shape"], "host_status": status,
                             "host_locus_key": host.get("host", {}).get("locus_key") if host.get("host") else None})
            if status != "assigned":
                if status not in VALID_EXCLUSIONS:
                    raise ValueError("unknown host status")
                exclusions[(*key0, status)] += 1
                continue
            owner = host["host"]
            key = (*identity, owner["type_key"], opportunity["shape"])
            q[key] += 1
            by_host[(*key, owner["locus_key"])] += 1
            colored = _canonical_color(opportunity["cell_ids"], cells, edges)
            if colored is None:
                color_unknown[key] += 1
            else:
                observed[(*key, colored)] += 1
    if sum(q.values()) + sum(exclusions.values()) != total:
        raise AssertionError("unique opportunity accounting does not conserve enumeration")
    colors_by_context = defaultdict(set)
    for (patient, wsi, tissue, shape, color), count in observed.items():
        colors_by_context[(patient, tissue, shape)].add(color)
        if count > q[(patient, wsi, tissue, shape)]:
            raise AssertionError("O exceeds Q")
    patient_q, patient_o, patient_unknown = Counter(), Counter(), Counter()
    for (patient, wsi, tissue, shape), count in q.items():
        patient_q[(patient, tissue, shape)] += count
        patient_unknown[(patient, tissue, shape)] += color_unknown[(patient, wsi, tissue, shape)]
    for (patient, wsi, tissue, shape, color), count in observed.items():
        patient_o[(patient, tissue, shape, color)] += count
    source_states = defaultdict(list)
    source_keys = set()
    for row in source_contexts or ():
        status = row["status"]
        if status not in ("complete", "background_absent", "input_unknown", "incomplete_sampling"):
            raise ValueError("invalid expected source/context status")
        source_key = (str(row["patient_id"]), str(row["wsi_id"]), str(row["type_key"]), str(row["shape"]))
        if source_key in source_keys:
            raise ValueError("duplicate expected source/context row")
        source_keys.add(source_key)
        if status == "background_absent" and q[source_key]:
            raise ValueError("background_absent contradicts assigned opportunities")
        if status == "complete" and source_key[:2] not in seen_graphs:
            status = "input_unknown"
        source_states[(str(row["patient_id"]), str(row["type_key"]), str(row["shape"]))].append(status)
    if source_contexts is not None and any(key not in source_keys for key in q):
        raise ValueError("expected source/context ledger omits a counted slice/context")
    patient_rows = []
    for key in sorted(set(patient_q) | set(source_states)):
        count = patient_q[key]
        states = source_states[key]
        targets = set((colored_targets or {}).get(key[2], ())) | colors_by_context[key]
        if not targets:
            targets = {None}
        for color in sorted(targets):
            obs = int(patient_o[(*key, color)])
            unknown = int(patient_unknown[key])
            state = ("input_unknown" if "input_unknown" in states else
                     "incomplete_sampling" if "incomplete_sampling" in states else
                     "background_absent" if count == 0 and states and all(s == "background_absent" for s in states) else
                     "cell_dictionary_not_frozen" if unknown else
                     "Q_below_100" if count < 100 else "measurable_zero" if obs == 0 else "measurable")
            valid = state in ("measurable", "measurable_zero")
            no_measurement = state in ("input_unknown", "incomplete_sampling")
            patient_rows.append({"patient_id": key[0], "type_key": key[1], "shape": key[2], "colored_motif": color,
                                 "Q": None if no_measurement else count,
                                 "O": None if no_measurement or unknown else obs,
                                 "observed_partial_Q": count if no_measurement else None,
                                 "observed_partial_O": obs if no_measurement or unknown else None,
                                 "color_unknown": unknown, "status": state,
                                 "R": (obs + .5) / (count + 1) if valid else None,
                                 "F": math.log2((obs + .5) / (count - obs + .5)) if valid else None})
    return {"unique_opportunities": total, "assigned": sum(q.values()),
            "slice_counts": [{"patient_id": k[0], "wsi_id": k[1], "type_key": k[2], "shape": k[3],
                              "Q": v, "color_unknown": color_unknown[k]} for k, v in sorted(q.items())],
            "host_counts": [{"patient_id": k[0], "wsi_id": k[1], "type_key": k[2], "shape": k[3],
                             "locus_key": k[4], "Q": v} for k, v in sorted(by_host.items())],
            "exclusions": [{"patient_id": k[0], "wsi_id": k[1], "shape": k[2], "status": k[3], "count": v}
                           for k, v in sorted(exclusions.items())],
            "patient_counts": patient_rows, "opportunity_receipts": receipts,
            "real_Q_O_F": "not_measured", "source_context_ledger_supplied": source_contexts is not None,
            "colored_target_scope": "explicit supplied targets plus descriptive observed motifs" if colored_targets is not None else "descriptive observed motifs only; unseen motif zeros not inferred",
            "source_scope": "expected source/context ledger" if source_contexts is not None else "conditional on supplied frozen graph collection; absent input is unclassified",
            "F_rule": "aggregate O/Q across slices first; R=(O+0.5)/(Q+1); F=log2((O+0.5)/(Q-O+0.5)); Q>=100 and complete inputs"}
