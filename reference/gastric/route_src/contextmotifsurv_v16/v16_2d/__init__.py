"""Frozen-asset diagnostics for ContextMotifSurv V16-2D.

This package is intentionally separate from the locked V16-2 production
implementation.  It reads frozen arrays and labels but never fits a model or
opens a WSI.
"""

RUN_ID = "v16_2d_frozen_asset_diagnostics_v1"
UPSTREAM_RUN_ID = "v16_2_global_tissue_development_v1"
ALGORITHM_VERSION = "v16_2d_frozen_asset_diagnostics_v1"

G_VALUES = (10, 20, 30, 40, 50, 75, 100)
SEEDS = (11, 23, 37, 53, 71)
MEDOID_SEEDS = {10: 71, 20: 37, 30: 53, 40: 11, 50: 37, 75: 37, 100: 11}

