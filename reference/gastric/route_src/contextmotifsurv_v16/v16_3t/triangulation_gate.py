"""Early T-only application of the unchanged P strict Delaunay verifier.

This gate avoids edge/instance work on a triangulation already known to fail.
It never changes coordinates/topology or replaces the final independent audit.
"""
from fractions import Fraction
from pathlib import Path
import hashlib
import inspect
import json
import time
import traceback

import numpy as np

from .budget import now
from .context import digest
from .setup import json_artifact
from ..v16_3p.verification import independent_local_delaunay


RECEIPT_NAME = "strict_triangulation_verified.json"


def require_strict_triangulation(ctx, points, triangulation):
    directory = ctx.result_dir / "compact/graph"
    points = np.asarray(points)
    verifier_path = Path(inspect.getsourcefile(independent_local_delaunay))
    binding = {"points_sha256": hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest(),
               "node_count": len(points), "construction": triangulation.get("construction"),
               "qhull_binding": triangulation.get("binding"),
               "simplices_sha256": None, "neighbors_sha256": None,
               "original_verifier_path": str(verifier_path),
               "original_verifier_sha256": digest(verifier_path),
               "T_gate_sha256": digest(Path(__file__))}
    path = directory / RECEIPT_NAME
    try:
        if points.dtype != np.dtype("float64") or points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("strict gate requires original binary64 planar points")
        if not np.isfinite(points).all():
            raise ValueError("strict gate received nonfinite coordinates")
        if binding["points_sha256"] != triangulation["binding"]["points_sha256"]:
            raise ValueError("strict gate points differ from saved triangulation")
        if triangulation["binding"]["qhull_options"] != "Qbb Qc Qz Q12":
            raise ValueError("strict gate cannot accept changed Qhull options")
        simplices_path = directory / "triangulation_simplices.npy"
        neighbors_path = directory / "triangulation_neighbors.npy"
        if triangulation["construction"] == "single_whole_WSI_Delaunay":
            for field, target in (("simplices_sha256", simplices_path), ("neighbors_sha256", neighbors_path)):
                binding[field] = digest(target)
                if binding[field] != triangulation["files"][target.name]:
                    raise ValueError("strict gate triangulation evidence changed: " + target.name)
        elif simplices_path.exists() or neighbors_path.exists():
            raise ValueError("degenerate triangulation unexpectedly has simplex evidence")
        if path.exists():
            previous = json.loads(path.read_text())
            if (previous.get("schema") != "v16_3t_strict_triangulation_gate.1"
                    or previous.get("status") != "complete" or previous.get("passed") is not True
                    or previous.get("binding") != binding):
                raise ValueError("strict triangulation gate checkpoint changed")
            return previous
        if triangulation["construction"] == "single_whole_WSI_Delaunay":
            simplices = np.load(simplices_path, mmap_mode="r", allow_pickle=False)
            neighbors = np.load(neighbors_path, mmap_mode="r", allow_pickle=False)
            if not np.array_equal(np.unique(simplices), np.arange(len(points))):
                raise ValueError("strict gate found omitted qualified nodes")
            result = independent_local_delaunay(points, simplices, neighbors)
        elif triangulation["construction"] == "zero_or_one_node_empty_edges":
            if len(points) > 1:
                raise ValueError("nonempty input mislabeled zero/one-node graph")
            result = {"degenerate": "zero_or_one_node", "new_Delaunay_calls": 0}
        elif triangulation["construction"] == "exact_all_collinear_adjacent_in_line_order":
            if len(points) < 2:
                raise ValueError("collinear graph needs at least two nodes")
            exact = [[Fraction(float(v)) for v in point] for point in points]
            if len(set(map(tuple, exact))) != len(exact):
                raise ValueError("strict gate found duplicate representative coordinates")
            a, b = exact[:2]
            if any((b[0] - a[0]) * (c[1] - a[1]) != (b[1] - a[1]) * (c[0] - a[0]) for c in exact[2:]):
                raise ValueError("noncollinear input mislabeled exact collinear")
            result = {"degenerate": "exact_all_collinear", "new_Delaunay_calls": 0}
        else:
            raise ValueError("unknown frozen triangulation construction")
        value = {"schema": "v16_3t_strict_triangulation_gate.1", "UTC": now(),
                 "status": "complete", "passed": True, "wsi_id": ctx.wsi_id,
                 "binding": binding, "independent_local_Delaunay": result,
                 "called_before_edge_shards": True, "final_independent_WSI_verification_required": True,
                 "production_topology_changed": False, "new_Delaunay_calls": 0}
        json_artifact(ctx, path, value)
        return value
    except Exception as error:
        failure = {"schema": "v16_3t_strict_triangulation_gate_failure.1", "UTC": now(),
                   "status": "failed", "passed": False, "wsi_id": ctx.wsi_id,
                   "binding": binding, "exception_type": type(error).__name__, "error": repr(error),
                   "traceback": traceback.format_exc(), "formal_Q": None,
                   "automatic_WSI_skip_authorized": False, "production_topology_changed": False,
                   "new_Delaunay_calls": 0, "next_step": "diagnose and independently review; propagate original error"}
        failure_path = directory / "strict_gate_failures" / (str(time.time_ns()) + ".json")
        try:
            json_artifact(ctx, failure_path, failure)
        except Exception as publication_error:
            error.add_note("strict gate failure evidence could not be written: " + repr(publication_error))
        raise
