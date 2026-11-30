"""Read-only L parent support with explicit O source-area binding."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..v16_3l_geometry import ParentSupport as LParentSupport


class ParentSupport(LParentSupport):
    def __init__(self, task):
        super().__init__(task)
        self.patches = self.frame
        self.directory = Path(task["parent_region_dir"])
        prepared = Path(task["prepared_dir"])
        meta = json.loads((prepared / "support_preparation.json").read_text())
        expected = int(meta["effective_support_pixels"])
        if expected != int(task["support_pixels"]):
            raise ValueError("prepared and registered D area disagree")
        if int(self.regions.effective_support_pixels.sum()) != expected:
            raise ValueError("parent areas do not conserve prepared D")
        source = pd.read_parquet(prepared / "valid_patch_support.parquet",
                                 columns=["patch_id", "effective_support_pixels"])
        joined = self.frame[["patch_id"]].merge(source, on="patch_id", how="outer", validate="one_to_one", indicator=True)
        if not (joined._merge == "both").all() or int(joined.effective_support_pixels.sum()) != expected:
            raise ValueError("parent patch IDs do not exactly cover prepared support")
        self.summary = {"support_pixels": expected, "prepared_dir": str(prepared),
                        "parent_count": len(self.regions), "source": "prepared exact D"}

    def read_window(self, box_px):
        parents, patches = super().read_window(box_px)
        if (box_px[2] - box_px[0], box_px[3] - box_px[1]) == (896, 896):
            if len(np.unique(patches[patches >= 0])) > 16 or len(np.unique(parents[parents >= 0])) > 16:
                raise ValueError("aligned O baseline exceeds 16 positive-D patches/parents")
        return parents, patches
