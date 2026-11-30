"""Bounded independent tissue-role-v3 oracles, using only frozen caches.

Interface distances scan every actual closed segment and union by region pair.
Retained-boundary distances mark exposed unit edges on a doubled lattice; the
main carrier-centre EDT / annulus algorithm is not used.  The nearest point
from a raster centre to a unit edge is a marked endpoint or midpoint, so this
second implementation is exact at the original 0.5 um support resolution.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, label

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/v16_3c_tissue_role_v3_v1/verification"
PX = 224
RADIUS = 200
AREA = .25
ROLE_NAMES = ("interior", "interface", "exclusion_multi", "exclusion_outer_other")
SEGMENT_COLUMNS = ("interface_id", "region_a", "region_b", "state_a", "state_b",
                   "x0_px", "y0_px", "x1_px", "y1_px")


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(data), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n")


def resource_identity():
    return {"pid": os.getpid(), "comm": Path("/proc/self/comm").read_text().strip(),
            "cmdline": Path("/proc/self/cmdline").read_bytes().decode().split("\0")[:-1],
            "affinity": sorted(os.sched_getaffinity(0)),
            "library_threads": {k: os.environ.get(k) for k in
                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "gpu_used": False}


class FrozenSourceReader:
    """Read original support and old cached topology with no cache writes.

    The topological component classification is reused as an existing input;
    source-edge exposure, joint exemption and distances are recomputed here.
    The compact topology producer is checked separately on a bounded canvas.
    """
    def __init__(self, prepared_dir, topology_dir):
        self.directory, self.topology_dir = Path(prepared_dir), Path(topology_dir)
        preparation = json.loads((self.directory / "support_preparation.json").read_text())
        self.acquisition = Path(preparation["acquisition_dir"])
        self.meta = json.loads((self.acquisition / "support_raster.json").read_text())
        if self.meta["pixel_size_um"] != [.5, .5] or self.meta.get("bitorder", "little") != "little":
            raise ValueError("frozen support physical contract differs")
        self.h, self.w = map(int, self.meta["unpacked_shape"])
        self.packed = np.load(self.acquisition / "effective_core_support_global_0p5um.packbits.npy",
                              mmap_mode="r", allow_pickle=False)
        self.frame = pd.read_parquet(self.directory / "valid_patch_support.parquet")
        self.lookup = {(int(row.global_grid_row), int(row.global_grid_column)): i
                       for i, row in enumerate(self.frame.itertuples(index=False))}
        nominal = pd.read_parquet(self.acquisition / "full_grid_core_only_patch_manifest.parquet")
        self.causes = np.full((self.h // PX, self.w // PX), 64, np.uint8)
        reasons_col = next((x for x in ("qc_exclusion_reasons", "qc_reasons", "core_qc_reasons")
                            if x in nominal), None)
        for row in nominal.to_dict("records"):
            cause = 4 if row["qc_pass"] else 8
            kind = str(row.get("invalid_boundary_type", row.get("boundary_type", ""))).lower()
            reason = str(row.get(reasons_col, "")) if reasons_col else ""
            if not row["qc_pass"]:
                if kind == "missing_image" or any(x in reason for x in ("out_of_bounds", "read_error", "metrics_missing")):
                    cause = 16
                if "roi" in kind or "truncation" in kind:
                    cause = 32
            self.causes[int(row["global_grid_row"]), int(row["global_grid_column"])] = cause
        with np.load(self.topology_dir / "topology_components.npz", allow_pickle=False) as cached:
            self.offsets = cached["ext_offsets"]
            self.external_labels = cached["ext_labels"]
            self.fullinvalid_exterior = cached["fullinvalid_exterior"]
        definitions = json.loads((self.topology_dir / "source_definitions.json").read_text())
        if Path(definitions["acquisition_dir"]).resolve() != self.acquisition.resolve():
            raise ValueError("cached topology acquisition identity mismatch")
        self.tile = int(definitions["tile_pixels"])
        self.cache = OrderedDict()

    def support(self, y0, y1, x0, x1):
        out = np.zeros((y1 - y0, x1 - x0), bool)
        ya, yb, xa, xb = max(0, y0), min(self.h, y1), max(0, x0), min(self.w, x1)
        if ya < yb and xa < xb:
            a, b = xa // 8, (xb + 7) // 8
            bits = np.unpackbits(self.packed[ya:yb, a:b], axis=1, bitorder="little")
            out[ya-y0:yb-y0, xa-x0:xb-x0] = bits[:, xa - 8*a:xb - 8*a]
        return out

    def source_patch(self, row, col):
        key = (row, col)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        index = self.lookup.get(key)
        if index is None:
            result = np.full((PX, PX), int(self.causes[row, col])
                             | (1 if self.fullinvalid_exterior[row, col] else 2), np.uint8)
        else:
            valid = self.support(row * PX, (row + 1) * PX, col * PX, (col + 1) * PX)
            local_labels, _ = label(~valid, np.ones((3, 3), np.uint8))
            ids = self.external_labels[self.offsets[index]:self.offsets[index + 1]]
            external = np.isin(local_labels, ids)
            result = np.where(valid, 0, np.where(external, 5, 6)).astype(np.uint8)
        self.cache[key] = result
        while len(self.cache) > 64:
            self.cache.popitem(last=False)
        return result

    def sources(self, y0, y1, x0, x1):
        out = np.full((y1 - y0, x1 - x0), 33, np.uint8)
        for row in range(max(0, y0) // PX, (min(self.h, y1) + PX - 1) // PX):
            for col in range(max(0, x0) // PX, (min(self.w, x1) + PX - 1) // PX):
                ya, yb = max(y0, row * PX), min(y1, (row + 1) * PX)
                xa, xb = max(x0, col * PX), min(x1, (col + 1) * PX)
                out[ya-y0:yb-y0, xa-x0:xb-x0] = self.source_patch(row, col)[
                    ya-row*PX:yb-row*PX, xa-col*PX:xb-col*PX]
        return out

    def neighborhood_patch(self, row, col):
        y, x = row * PX, col * PX
        path = self.topology_dir / f"source_bits_y{y // self.tile:06d}_x{x // self.tile:06d}.npz"
        with np.load(path, allow_pickle=False) as cached:
            bits = cached["bits"]
            return bits[y % self.tile:y % self.tile + PX, x % self.tile:x % self.tile + PX]


def topology_oracle(valid):
    """Independent whole-fixture eight-neighbour queue flood fill."""
    invalid = ~np.asarray(valid, bool)
    h, w = invalid.shape
    external = np.zeros((h, w), bool)
    queue = deque()
    perimeter = ([(0, x) for x in range(w)] + [(h - 1, x) for x in range(w)]
                 + [(y, 0) for y in range(h)] + [(y, w - 1) for y in range(h)])
    for y, x in perimeter:
        if invalid[y, x] and not external[y, x]:
            external[y, x] = True
            queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                       (0, 1), (1, -1), (1, 0), (1, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and invalid[yy, xx] and not external[yy, xx]:
                external[yy, xx] = True
                queue.append((yy, xx))
    return external, invalid & ~external


def exposed_edges(valid, invalid_sources):
    """Return actual valid/invalid shared unit edges and opposite-side bits.

    No boundary is inferred from nearby, buried, or marginal source labels.
    A real invalid exterior halo must be present for canvas boundaries.
    """
    valid = np.asarray(valid, bool)
    bits = np.asarray(invalid_sources, np.uint8)
    if valid.shape != bits.shape or np.any(bits[valid]):
        raise ValueError("invalid-side sources must have the support shape")
    edges = []
    yy, xx = np.nonzero(valid[:-1] != valid[1:])
    if len(yy):
        causes = np.where(valid[yy, xx], bits[yy + 1, xx], bits[yy, xx])
        edges.append(np.column_stack((xx, yy + 1, xx + 1, yy + 1, causes)))
    yy, xx = np.nonzero(valid[:, :-1] != valid[:, 1:])
    if len(yy):
        causes = np.where(valid[yy, xx], bits[yy, xx + 1], bits[yy, xx])
        edges.append(np.column_stack((xx + 1, yy, xx + 1, yy + 1, causes)))
    return np.concatenate(edges).astype(np.int64) if edges else np.empty((0, 5), np.int64)


def boundary_oracle(valid, invalid_sources, core, radius=RADIUS, retained=True):
    """Exact <= radius to all exposed retained edges on a doubled lattice."""
    valid = np.asarray(valid, bool)
    edges = exposed_edges(valid, invalid_sources)
    # Each actual edge has one topology and one source category.  Exactly 6
    # means closed (2) AND qualified-patch background (4) on that same edge.
    if retained:
        edges = edges[edges[:, 4] != 6]
    selected = valid[core]
    if not len(edges):
        return np.zeros(selected.shape, bool)
    fine = np.ones((2 * valid.shape[0] + 1, 2 * valid.shape[1] + 1), bool)
    x0, y0, x1, y1 = (edges[:, i] for i in range(4))
    for numerator in (0, 1, 2):
        xs = 2 * x0 + numerator * (x1 - x0)
        ys = 2 * y0 + numerator * (y1 - y0)
        fine[ys, xs] = False
    distances = distance_transform_edt(fine)
    ys = 2 * np.arange(core[0].start, core[0].stop) + 1
    xs = 2 * np.arange(core[1].start, core[1].stop) + 1
    return selected & (distances[np.ix_(ys, xs)] <= 2 * radius)


def direct_boundary_oracle(valid, invalid_sources, core, radius=RADIUS):
    """Third, direct closed-segment oracle for small adversarial fixtures."""
    valid = np.asarray(valid, bool)
    yy, xx = np.indices(valid[core].shape, dtype=float)
    xx += core[1].start + .5
    yy += core[0].start + .5
    near = np.zeros(xx.shape, bool)
    for x0, y0, x1, y1, bits in exposed_edges(valid, invalid_sources):
        if bits == 6:
            continue
        dx = np.maximum(np.maximum(x0 - xx, xx - x1), 0)
        dy = np.maximum(np.maximum(y0 - yy, yy - y1), 0)
        near |= dx * dx + dy * dy <= radius * radius
    return near & valid[core]


def interface_oracle(mask, region, x0, y0, segments, radius=RADIUS):
    """Visit every component and closed segment, then union actual pair hits."""
    mask = np.asarray(mask, bool)
    yy, xx = np.indices(mask.shape, dtype=float)
    xx += float(x0) + .5
    yy += float(y0) + .5
    chosen = segments.loc[
        ((segments.region_a == region) | (segments.region_b == region))
        & (segments[["x0_px", "x1_px"]].min(axis=1) <= xx.max() + radius)
        & (segments[["x0_px", "x1_px"]].max(axis=1) >= xx.min() - radius)
        & (segments[["y0_px", "y1_px"]].min(axis=1) <= yy.max() + radius)
        & (segments[["y0_px", "y1_px"]].max(axis=1) >= yy.min() - radius)]
    fragments = np.zeros(mask.shape, np.int32)
    semantic = np.zeros(mask.shape, np.uint16)
    pair_hits = {}
    for component, group in chosen.groupby("interface_id", sort=False):
        pairs = {tuple(sorted((int(r.region_a), int(r.region_b))))
                 for r in group.itertuples(index=False)}
        states = {tuple(sorted((int(r.state_a), int(r.state_b))))
                  for r in group.itertuples(index=False)}
        if len(pairs) != 1 or len(states) != 1:
            raise ValueError("one original fragment has one region and state pair")
        pair, state_pair = next(iter(pairs)), next(iter(states))
        hit = np.zeros(mask.shape, bool)
        for row in group.itertuples(index=False):
            xlo, xhi = sorted((row.x0_px, row.x1_px))
            ylo, yhi = sorted((row.y0_px, row.y1_px))
            if xlo != xhi and ylo != yhi:
                raise ValueError("actual contacts must be axis aligned")
            dx = np.maximum(np.maximum(xlo - xx, xx - xhi), 0)
            dy = np.maximum(np.maximum(ylo - yy, yy - yhi), 0)
            hit |= dx * dx + dy * dy <= radius * radius
        hit &= mask
        fragments += hit
        semantic[hit] = 100 + 20 * state_pair[0] + state_pair[1]
        if pair not in pair_hits:
            pair_hits[pair] = np.zeros(mask.shape, bool)
        pair_hits[pair] |= hit
    pair_count = np.zeros(mask.shape, np.int32)
    for hit in pair_hits.values():
        pair_count += hit
    return {"fragment_count": fragments, "pair_count": pair_count,
            "semantic": semantic, "candidate_segments": len(chosen),
            "candidate_components": int(chosen.interface_id.nunique())}


def tokens_oracle(mask, state, hits, boundary_near, v3):
    count = hits["pair_count" if v3 else "fragment_count"]
    result = np.zeros(mask.shape, np.uint16)
    result[mask] = 1
    result[mask & (count == 0) & ~boundary_near] = 10 + int(state)
    single = mask & (count == 1)
    result[single] = hits["semantic"][single]
    result[mask & (count > 1)] = 2
    return result


def transition_checks(old, new, mask, hits=None):
    permitted = (((old == 0) & (new == 0))
                 | ((old == 1) & ((new == 1) | ((new >= 10) & (new < 30))))
                 | ((old == 2) & ((new == 2) | (new >= 100)))
                 | ((old >= 10) & (new == old)))
    result = {"support_exact": np.array_equal(old > 0, mask) and np.array_equal(new > 0, mask),
              "only_permitted_role_changes": bool(np.all(permitted)),
              "old_core_semantics_preserved": bool(np.all(new[old >= 10] == old[old >= 10])),
              "new_role_area_conserved": int(sum(np.count_nonzero(v) for v in
                  ((new == 1), (new == 2), ((new >= 10) & (new < 30)), (new >= 100)))) == int(mask.sum())}
    if hits is not None:
        result["exact_same_region_pair_reassignment"] = np.array_equal(
            (old == 2) & (new >= 100), mask & (hits["fragment_count"] > 1) & (hits["pair_count"] == 1))
    return {k: bool(v) for k, v in result.items()}


def fixture_segments(records):
    segments = pd.DataFrame(records, columns=SEGMENT_COLUMNS)
    interfaces = segments[["interface_id", "region_a", "region_b", "state_a", "state_b"]].drop_duplicates()
    return segments, interfaces


def synthetic_verification(main_boundary, main_patch):
    """Test registered semantics; callbacks adapt only the public new APIs.

    main_boundary(valid, sources, core, radius) returns <=radius retained-edge
    membership. main_patch(..., old_clear, retained_clear) returns v3 tokens.
    """
    records = []

    def check(name, condition, **detail):
        records.append({"check": name, "passed": bool(condition), **detail})
        if not condition:
            write_json(OUT / "synthetic.json", {"passed": False, "checks": records})
            raise AssertionError(name)

    mask = np.ones((PX, PX), bool)
    clear = np.ones_like(mask)
    fixtures = [
        ("same_region_pair_third_fragment_unioned", [
            (0, 10, 20, 1, 2, 448, 230, 448, 270),
            (1, 10, 20, 1, 2, 448, 272, 448, 320),
            (2, 10, 20, 1, 2, 448, 350, 448, 370)]),
        ("third_fragment_other_region_pair_preserves_multi", [
            (0, 10, 20, 1, 2, 448, 230, 448, 270),
            (1, 10, 20, 1, 2, 448, 272, 448, 320),
            (2, 10, 30, 1, 3, 448, 350, 448, 370)]),
        ("same_state_pair_different_regions_preserves_multi", [
            (0, 10, 20, 1, 2, 448, 230, 448, 270),
            (1, 10, 30, 1, 2, 448, 272, 448, 320)]),
        ("host_clipping_and_same_component_segments", [
            (0, 10, 20, 1, 2, 448, 230, 448, 270),
            (0, 10, 20, 1, 2, 448, 270, 448, 320),
            (1, 40, 50, 1, 2, 300, 224, 300, 448)]),
        ("no_interface", []),
    ]
    for name, rows in fixtures:
        segments, interfaces = fixture_segments(rows)
        hits = interface_oracle(mask, 10, 224, 224, segments)
        expected = tokens_oracle(mask, 1, hits, ~clear, True)
        old = tokens_oracle(mask, 1, hits, ~clear, False)
        got = main_patch(mask, 1, 1, 10, 1, segments, interfaces, clear, clear)
        check(name, np.array_equal(got, expected), mismatched_pixels=int(np.count_nonzero(got != expected)))
        checks = transition_checks(old, got, mask, hits)
        check(name + "_allowed_transitions_area", all(checks.values()), detail=checks,
              actual_area_um2=int(mask.sum()) * AREA)
        if name.startswith("third_fragment"):
            check("third_fragment_adversary_active", hits["fragment_count"][46, 223] == 3
                  and hits["pair_count"][46, 223] == 2 and got[46, 223] == 2)
        if name.startswith("same_state_pair"):
            check("region_instances_not_collapsed_to_state_pair", np.count_nonzero(got == 2) > 0)
    segments, interfaces = fixture_segments([(0, 10, 20, 1, 2, 424, 224, 424, 448)])
    hits = interface_oracle(mask, 10, 224, 224, segments)
    got = main_patch(mask, 1, 1, 10, 1, segments, interfaces, np.zeros_like(clear), np.zeros_like(clear))
    expected = tokens_oracle(mask, 1, hits, np.ones_like(clear), True)
    check("interface_priority_even_next_to_retained_boundary", np.array_equal(got, expected)
          and np.count_nonzero(got >= 100) > 0)
    check("100um_interface_lattice_inside", got[50, 0] == 122)
    segments, interfaces = fixture_segments([(0, 10, 20, 1, 2, 425, 224, 425, 448)])
    got = main_patch(mask, 1, 1, 10, 1, segments, interfaces, clear, clear)
    check("100um_interface_lattice_outside", got[50, 0] == 11 and got[50, 1] == 122)
    exact = interface_oracle(np.ones((1, 1), bool), 10, 224.5, 270, segments)
    check("closed_segment_100um_equality", exact["pair_count"][0, 0] == 1)

    # Fixed bounded primitive radius, for direct enumeration of all actual
    # source edges; this is an implementation fixture, not a scientific scan.
    small = np.ones((21, 21), bool)
    small[8:13, 9:12] = False
    bits = np.zeros_like(small, np.uint8)
    bits[8:13, 9:12] = 6
    bits[8:13, 11] = 10
    core = (slice(4, 17), slice(4, 17))
    direct = direct_boundary_oracle(small, bits, core, radius=3)
    fine = boundary_oracle(small, bits, core, radius=3)
    got = main_boundary(small, bits, core, 3)
    check("mixed_hole_same_edge_joint_QC_background", np.array_equal(direct, fine)
          and np.array_equal(got, direct) and got[6, 8] and not got[6, 3],
          mismatched_pixels=int(np.count_nonzero(got != direct)))
    # Two marginal properties supplied by DIFFERENT edges do not exempt either:
    # exterior background (5) and closed QC (10), with no edge of source 6.
    marginals = np.zeros_like(bits)
    marginals[8:13, 9:12] = 5
    marginals[8:13, 11] = 10
    got = main_boundary(small, marginals, core, 3)
    expected = boundary_oracle(small, marginals, core, 3)
    check("marginal_hole_and_background_bits_not_joint_edge", np.array_equal(got, expected)
          and np.count_nonzero(got) > np.count_nonzero(fine))
    for source, name in ((5, "exterior_background"), (10, "closed_whole_patch_QC"),
                         (18, "closed_missing"), (34, "closed_ROI"), (66, "closed_unresolved")):
        causes = np.where(~small, source, 0).astype(np.uint8)
        got = main_boundary(small, causes, core, 3)
        check(name + "_retained", np.array_equal(got, boundary_oracle(small, causes, core, 3))
              and np.count_nonzero(got) > 0)
    causes = np.where(~small, 6, 0).astype(np.uint8)
    check("closed_qualified_background_exempt_B_empty", not np.any(main_boundary(small, causes, core, 3)))
    causes[10, 10] = 10
    check("buried_QC_cell_has_no_exposed_edge", not np.any(main_boundary(small, causes, core, 3)))

    large = np.ones((626, 626), bool)
    large[:, :201] = False
    sources = np.where(~large, 33, 0).astype(np.uint8)
    core = (slice(201, 425), slice(201, 425))
    got = main_boundary(large, sources, core, RADIUS)
    check("100um_boundary_full_lattice_exact", np.array_equal(got, boundary_oracle(large, sources, core))
          and got[50, 199] and not got[50, 200], anchors=PX * PX)
    # Exact equality is possible in an arbitrary-coordinate primitive but not
    # at an integer-edge / half-integer-centre 200px raster distance.  Check it
    # at a 199.5px fixture radius, without changing any production radius.
    at_tie = boundary_oracle(large, sources, core, 199.5)
    check("strict_retreat_excludes_distance_equality", at_tie[50, 199]
          and not at_tie[50, 200], equality_distance_um=99.75,
          production_100um_tie_representable_on_this_axis=False)

    topology = np.ones((13, 13), bool)
    topology[0, 0] = False
    for pos in range(1, 8):
        topology[pos, pos] = False
    topology[9:11, 3:5] = False
    external, holes = topology_oracle(topology)
    from ..v16_3b.support_sources import external_connected
    check("eight_neighbour_diagonal_reaches_exterior", external[7, 7]
          and holes[9, 3] and np.array_equal(external, external_connected(topology)))
    topology[0, 0] = True
    external, holes = topology_oracle(topology)
    check("one_diagonal_gap_changes_closed_status", not external.any() and holes[7, 7]
          and np.array_equal(external, external_connected(topology)))
    points = np.asarray([[56., 56.], [56.5, 56.], [55.999, 56.], [168., 168.]])
    cells = np.floor((points - np.asarray([56., 56.])) / .5).astype(int)
    check("half_open_origin_and_patch_edge", np.array_equal(cells, [[0, 0], [1, 0], [-1, 0], [224, 224]]))
    check("zero_denominator_NA_not_success", jsonable(float("nan")) is None)
    result = {"passed": all(r["passed"] for r in records), "checks": records,
              "scope": "bounded adversarial implementation fixtures; no scientific coverage gate",
              "resources": resource_identity(), "created_UTC": datetime.now(timezone.utc).isoformat()}
    write_json(OUT / "synthetic.json", result)
    return result


def compact_topology_verification():
    """Check the reused compact topology on one whole adversarial canvas."""
    from ..v16_3.spatial import prepare_support
    from ..v16_3b.support_sources import SourceDiagnostics
    directory = OUT / "synthetic_compact_topology"
    acquisition = directory / "acquisition"
    acquisition.mkdir(parents=True, exist_ok=True)
    mask = np.ones((3 * PX, 4 * PX), bool)
    mask[:PX, :PX] = False
    mask[PX:2 * PX, 2 * PX:3 * PX] = False
    # A qualified-background spur belongs to the same closed component as QC.
    mask[PX + 40:PX + 45, 2 * PX - 10:2 * PX] = False
    for offset in range(30):
        mask[PX + offset, PX + offset] = False
    mask[PX - 5:PX + 5, 3 * PX + 20:3 * PX + 28] = False
    rows = []
    for row in range(3):
        for col in range(4):
            valid = mask[row * PX:(row + 1) * PX, col * PX:(col + 1) * PX]
            rows.append({"patient_id": "synthetic", "wsi_id": "synthetic", "patch_id": f"r{row}c{col}",
                         "global_grid_row": row, "global_grid_column": col,
                         "qc_pass": bool(valid.any()), "actual_valid_tissue_area_um2": int(valid.sum()) * AREA,
                         "qc_reasons": "" if valid.any() else "synthetic_qc"})
    nominal = pd.DataFrame(rows)
    nominal.to_parquet(acquisition / "full_grid_core_only_patch_manifest.parquet", index=False)
    np.save(acquisition / "effective_core_support_global_0p5um.packbits.npy", np.packbits(mask, axis=1, bitorder="little"))
    write_json(acquisition / "support_raster.json", {"origin_um": [0., 0.], "pixel_size_um": [.5, .5],
                                                      "unpacked_shape": list(mask.shape), "bitorder": "little"})
    support = prepare_support(acquisition, nominal[nominal.qc_pass].reset_index(drop=True), directory / "prepared")
    diagnostic = SourceDiagnostics(support, directory / "sources")
    diagnostic._prepare()
    observed = diagnostic._read_sources(0, mask.shape[0], 0, mask.shape[1])
    external, holes = topology_oracle(mask)
    causes = np.zeros(mask.shape, np.uint8)
    for row in nominal.itertuples(index=False):
        ys = slice(row.global_grid_row * PX, (row.global_grid_row + 1) * PX)
        xs = slice(row.global_grid_column * PX, (row.global_grid_column + 1) * PX)
        causes[ys, xs] = np.where(mask[ys, xs], 0, 4 if row.qc_pass else 8)
    expected = causes | np.where(external, 1, np.where(holes, 2, 0)).astype(np.uint8)
    reader = FrozenSourceReader(directory / "prepared", directory / "sources")
    restored = reader.sources(0, mask.shape[0], 0, mask.shape[1])
    checks = {"all_source_pixels_exact": np.array_equal(expected, observed),
              "independent_cache_reader_exact": np.array_equal(expected, restored),
              "cross_patch_diagonal_exterior": bool(external[PX + 29, PX + 29]),
              "whole_QC_patch_closed": bool(holes[PX + 50, 2 * PX + 50]),
              "mixed_closed_component_background_edge_source_6": observed[PX + 40, 2 * PX - 1] == 6,
              "mixed_closed_component_QC_edge_source_10": observed[PX + 39, 2 * PX] == 10,
              "cross_patch_background_hole_closed": bool(holes[PX, 3 * PX + 22]),
              "outside_canvas_retained": bool(np.all(reader.sources(-2, 0, -2, 2) == 33))}
    result = {"passed": all(checks.values()), "checks": checks,
              "compared_canvas_cells": int(mask.size),
              "scope": "bounded whole-canvas BFS versus reused compact topology and independent source reader",
              "resources": resource_identity(), "created_UTC": datetime.now(timezone.utc).isoformat()}
    write_json(OUT / "compact_topology.json", result)
    if not result["passed"]:
        raise AssertionError("compact topology")
    return result


def latest_complete(task_id):
    for record in reversed(sorted((ROOT / "results/v16_3c_tissue_role_v3_v1/tasks" / task_id).glob("attempt*/attempt.json"))):
        if json.loads(record.read_text()).get("status") == "complete":
            return record.parent
    return None


def task_table_checks(task, directory, summary):
    """Read every emitted patch integer, immutable mapping and host mapping."""
    geometry = directory / "geometry"
    patch = pd.read_parquet(geometry / "patch_statistics.parquet")
    old_columns = ["patch_id", "effective_support_pixels"] + [
        name + "_pixels" for name in (*ROLE_NAMES, "multi_same_region_pair", "multi_different_region_pairs")]
    old = pd.read_parquet(Path(task.v16_3b_output_dir) / "geometry/patch_geometry_diagnostics.parquet",
                          columns=old_columns)
    mapping = pd.read_parquet(Path(task.region_dir) / "patch_region_mapping.parquet")
    checks = {
        "complete_unique_patch_keys": len(patch) == len(old) == len(mapping) == summary["n_patches"]
             and patch.patch_id.is_unique and np.array_equal(patch.patch_id, old.patch_id)
             and np.array_equal(patch.patch_id, mapping.patch_id),
        "original_region_membership_unchanged": np.array_equal(patch.region_id, mapping.region_id),
        "original_state_labels_unchanged": np.array_equal(patch.state_id, mapping.final_global_state),
        "all_patch_support_counts_unchanged": np.array_equal(patch.pixel_count, old.effective_support_pixels),
        "all_patch_old_roles_exact": all(np.array_equal(patch["old_" + k + "_pixels"], old[k + "_pixels"]) for k in ROLE_NAMES),
        "old_and_v3_patch_area_conservation": all(np.array_equal(
             patch[[prefix + k + "_pixels" for k in ROLE_NAMES]].sum(axis=1), patch.pixel_count)
             for prefix in ("old_", "v3_")),
        "same_region_pair_multi_exactly_added_interface": np.array_equal(patch.added_interface_pixels, old.multi_same_region_pair_pixels),
        "different_region_pair_multi_unchanged": np.array_equal(patch.v3_exclusion_multi_pixels, old.multi_different_region_pairs_pixels),
        "added_interior_explains_only_outer_reduction": np.array_equal(patch.v3_interior_pixels - patch.old_interior_pixels, patch.added_interior_pixels)
             and np.array_equal(patch.old_exclusion_outer_other_pixels - patch.v3_exclusion_outer_other_pixels, patch.added_interior_pixels),
        "added_interface_explains_only_multi_reduction": np.array_equal(patch.v3_interface_pixels - patch.old_interface_pixels, patch.added_interface_pixels)
             and np.array_equal(patch.old_exclusion_multi_pixels - patch.v3_exclusion_multi_pixels, patch.added_interface_pixels),
        "old_and_retained_boundary_upper_consistent": bool((patch.v3_retained_boundary_clearance_upper_pixels >= patch.old_support_clearance_upper_pixels).all()
             and (patch.v3_interior_pixels <= patch.v3_retained_boundary_clearance_upper_pixels).all()
             and (patch.v3_retained_boundary_clearance_upper_pixels <= patch.pixel_count).all()),
        "summary_full_stream_semantics_evidence": summary["all_original_Core_semantics_checked"]
             and summary["old_Core_changed_pixels"] == summary["unexpected_transition_pixels"] == summary["D_changed_pixels"] == 0,
        "summary_area_um2_exact": summary["area_um2"] == int(patch.pixel_count.sum()) * AREA,
    }
    integer_columns = [col for col in patch if col.endswith("_pixels") or col == "pixel_count"]
    checks["all_integer_counts_nonnegative"] = all(pd.api.types.is_integer_dtype(patch[col]) and bool((patch[col] >= 0).all())
                                                   for col in integer_columns)
    checks["all_patch_integer_sums_equal_summary"] = all(int(patch[col].sum()) == summary[col] for col in integer_columns)
    interfaces = pd.read_parquet(Path(task.v16_3b_output_dir) / "geometry/shared_interface_components.parquet")
    hosts = pd.read_parquet(geometry / "fragment_to_region_pair_host.parquet")
    columns = ["interface_id", "region_a", "region_b", "state_a", "state_b"]
    checks["all_original_fragments_preserved"] = hosts[columns].equals(interfaces[columns])
    pairs = [tuple(sorted((int(a), int(b)))) for a, b in zip(hosts.region_a, hosts.region_b)]
    correspondence = pd.DataFrame({"pair": pairs, "host": hosts.v3_host_id})
    checks["v3_host_exact_region_pair_partition"] = (not len(hosts) or
        (correspondence.groupby("pair").host.nunique().max() == 1
         and correspondence.groupby("host").pair.nunique().max() == 1))
    regions = pd.read_parquet(Path(task.region_dir) / "regions.parquet")
    rag = pd.read_parquet(Path(task.region_dir) / "region_adjacency.parquet")
    checks["region_RAG_immutable_input_counts"] = summary["region_count"] == len(regions) and summary["rag_edges"] == len(rag)
    checks["shared_segments_and_regions_are_original_pointers"] = (
        Path(summary["region_dir"]).resolve() == Path(task.region_dir).resolve()
        and Path(summary["shared_segments_dir"]).resolve() == (Path(task.v16_3b_output_dir) / "geometry").resolve())
    for table_name, grouping, source_columns in (
            ("state_areas.tsv", ["state_id"], ["old_interior_pixels", "v3_interior_pixels", "added_interior_pixels"]),
            ("state_pair_areas.tsv", ["state_a", "state_b"], ["old_interface_pixels", "v3_interface_pixels", "added_interface_pixels"])):
        table = pd.read_csv(geometry / table_name, sep="\t")
        checks[table_name + "_all_states_or_pairs_present"] = len(table) == (20 if len(grouping) == 1 else 190) and not table.duplicated(grouping).any()
        checks[table_name + "_integer_sums_exact"] = all(int(table[col].sum()) == summary[col] for col in source_columns)
    return {"passed": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()},
            "all_patch_rows": len(patch), "all_original_support_pixels": int(patch.pixel_count.sum())}


def replay_verification():
    """Incremental 392-task oracle; all centres of fixed first/middle/last patches.

    Passed cache entries are reused only for the same completed output path.
    This function never constructs full-production geometry or writes old data.
    """
    tasks = pd.read_csv(ROOT / "manifests/v16_3c_tissue_role_v3_v1/tasks_392.tsv", sep="\t", keep_default_na=False)
    records = []
    for task in tasks.itertuples(index=False):
        directory = latest_complete(task.task_id)
        if directory is None:
            records.append({"task_id": task.task_id, "status": "missing"})
            continue
        cache = OUT / "replay_tasks" / (task.task_id + ".json")
        if cache.is_file():
            prior = json.loads(cache.read_text())
            if prior.get("source") == str(directory) and prior.get("status") == "passed":
                records.append(prior)
                continue
        geometry = directory / "geometry"
        summary = json.loads((geometry / "summary.json").read_text())
        table = task_table_checks(task, directory, summary)
        support = FrozenSourceReader(task.prepared_dir, task.source_dir)
        replay = pd.read_csv(geometry / "replay_patches.tsv", sep="\t")
        original = Path(task.v16_3b_output_dir) / "geometry"
        segments = pd.read_parquet(original / "shared_interface_segments.parquet")
        interfaces = pd.read_parquet(original / "shared_interface_components.parquet")
        if "state_a" not in segments:
            segments = segments.merge(interfaces[["interface_id", "state_a", "state_b"]], on="interface_id", validate="many_to_one")
        if set(replay.patch_index) != {0, len(support.frame) // 2, len(support.frame) - 1}:
            raise ValueError("registered first/middle/last replay selection differs")
        samples = []
        for row in replay.itertuples(index=False):
            rr, cc = int(row.row), int(row.column)
            halo = RADIUS + 1
            y0, x0 = rr * PX - halo, cc * PX - halo
            source = support.sources(y0, y0 + PX + 2 * halo, x0, x0 + PX + 2 * halo)
            valid = support.support(y0, y0 + PX + 2 * halo, x0, x0 + PX + 2 * halo)
            if not np.array_equal(source == 0, valid):
                raise ValueError("independent source classification/support differ")
            core = (slice(halo, halo + PX), slice(halo, halo + PX))
            mask = valid[core]
            old_near = boundary_oracle(valid, source, core, retained=False)
            retained_near = boundary_oracle(valid, source, core)
            neighborhood = support.neighborhood_patch(rr, cc)
            hits = interface_oracle(mask, int(row.patch_region), cc * PX, rr * PX, segments)
            old_tokens = tokens_oracle(mask, int(row.patch_state), hits, old_near, False)
            tokens = tokens_oracle(mask, int(row.patch_state), hits, retained_near, True)
            with np.load(geometry / row.filename, allow_pickle=False) as saved:
                differences = {"old_tokens": int(np.count_nonzero(saved["old_tokens"] != old_tokens)),
                               "v3_tokens": int(np.count_nonzero(saved["tokens"] != tokens)),
                               "mask": int(np.count_nonzero(np.unpackbits(saved["mask"], axis=1, bitorder="little") != mask)),
                               "old_clear": int(np.count_nonzero((np.unpackbits(saved["old_clear"], axis=1, bitorder="little") != 0) != (mask & ~old_near))),
                               "retained_clear_on_support": int(np.count_nonzero(mask & ((np.unpackbits(saved["retained_clear"], axis=1, bitorder="little") != 0) != ~retained_near))),
                               "cached_OR_bits_121_vs_actual_joint_edges": int(np.count_nonzero(mask & (((neighborhood & 121) != 0) != retained_near))),
                               "cached_all_source_union_vs_all_exposed_edges": int(np.count_nonzero(mask & ((neighborhood != 0) != old_near)))}
                transitions = transition_checks(saved["old_tokens"], saved["tokens"], mask, hits)
            samples.append({"patch_index": int(row.patch_index), "patch_id": str(support.frame.iloc[int(row.patch_index)].patch_id),
                            "support_pixels": int(mask.sum()), "tested_centres": PX * PX,
                            "candidate_segments": hits["candidate_segments"], "candidate_components": hits["candidate_components"],
                            "differences": differences, "transitions": transitions,
                            "passed": not any(differences.values()) and all(transitions.values())})
        record = {"task_id": task.task_id, "source": str(directory), "kind": task.kind, "role": task.role,
                  "table_checks": table, "samples": samples,
                  "status": "passed" if table["passed"] and all(r["passed"] for r in samples) else "failed"}
        write_json(cache, record)
        records.append(record)
        write_json(OUT / "replay_progress.json", {"completed": sum(r["status"] != "missing" for r in records),
                                                   "total": len(tasks), "last_task": task.task_id,
                                                   "last_status": record["status"]})
        if record["status"] == "failed":
            raise AssertionError("independent replay failed: " + task.task_id)
    summary = {"passed": len(records) == 392 and all(r["status"] == "passed" for r in records),
               "expected_tasks": len(tasks), "passed_tasks": sum(r["status"] == "passed" for r in records),
               "missing_tasks": sum(r["status"] == "missing" for r in records),
               "failed_tasks": sum(r["status"] == "failed" for r in records),
               "oracle_patches": sum(len(r.get("samples", [])) for r in records),
               "oracle_centres": sum(sum(x["tested_centres"] for x in r.get("samples", [])) for r in records),
               "all_patch_integer_rows_checked": sum(r.get("table_checks", {}).get("all_patch_rows", 0) for r in records),
               "all_stream_support_pixels": sum(r.get("table_checks", {}).get("all_original_support_pixels", 0) for r in records),
               "scope": "all 392 tables; all original pixel centres of fixed first/middle/last patch per geometry; original topology cache reused and independently tested on bounded fixture",
               "oracle": "actual invalid-side unit edges on independent doubled lattice; complete original closed segments grouped by region-instance pair",
               "whole_real_canvas_second_algorithm": False,
               "resources": resource_identity(), "created_UTC": datetime.now(timezone.utc).isoformat(), "records": records}
    write_json(OUT / "replay_oracle.json", summary)
    return summary
