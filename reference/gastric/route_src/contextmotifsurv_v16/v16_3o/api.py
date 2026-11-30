"""Public arbitrary-coordinate O queries backed by the exact saved catalogue."""
from functools import lru_cache
import math
from pathlib import Path
import pandas as pd
from . import common as c
from .geometry_support import ParentSupport
from .compact_support import CompactMembershipQuery


@lru_cache(maxsize=3)
def open_query(wsi_id):
    tasks = pd.read_csv(c.MANIFEST / "tasks_3.tsv", sep="\t", keep_default_na=False)
    rows = tasks[tasks.wsi_id.eq(str(wsi_id))]
    if len(rows) != 1:
        raise FileNotFoundError("WSI has no complete registered O input")
    task = rows.iloc[0].to_dict()
    directory = c.RESULT / "configurations" / task["task_id"]
    for required in ("graph.sqlite", "compact/complete.json", "support/complete.json"):
        if not (directory / required).is_file():
            raise FileNotFoundError("O catalogue or exact support is incomplete: " + required)
    return CompactMembershipQuery(directory / "graph.sqlite", directory / "compact", ParentSupport(task), directory / "support")


def _checked(wsi_id, x_um, y_um, selection=None, host=False):
    if not math.isfinite(float(x_um)) or not math.isfinite(float(y_um)):
        raise ValueError("finite global micrometre coordinates required")
    try:
        query = open_query(wsi_id)
    except (FileNotFoundError, OSError, ValueError, KeyError) as error:
        return {"status": "input_unknown", "wsi_id": str(wsi_id), "memberships": [], "host": None,
                "reason": str(error), "catalogue_namespace": c.RUN_ID}
    result = query.query_selected_primary_host(x_um, y_um, selection) if host else query.query_memberships(x_um, y_um)
    return dict(result, wsi_id=str(wsi_id), x_um=float(x_um), y_um=float(y_um), catalogue_namespace=c.RUN_ID)


def query_memberships(wsi_id, x_um, y_um):
    return _checked(wsi_id, x_um, y_um)


def query_selected_primary_host(wsi_id, x_um, y_um, frozen_selection_manifest=None):
    return _checked(wsi_id, x_um, y_um, frozen_selection_manifest, host=True)
