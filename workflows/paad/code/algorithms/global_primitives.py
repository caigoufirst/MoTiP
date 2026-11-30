from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
def scaler_and_within_residual(
    frame: pd.DataFrame, x: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Weighted global scaler and *own WSI area normalized* residuals."""
    x = np.asarray(x, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(frame) != len(x) or weights.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("invalid aligned scaler/residual inputs")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("nonpositive or nonfinite fitted weights")
    mean = np.einsum("i,ij->j", weights, x, optimize=False)
    delta = x - mean
    std = np.sqrt(np.einsum("i,ij,ij->j", weights, delta, delta, optimize=False))
    constant = std == 0
    std[constant] = 1.0
    residual = np.empty_like(x)
    area = frame.effective_area_um2.to_numpy(dtype=np.float64)
    maximum_residual = 0.0
    for group in frame.reset_index(drop=True).groupby(["patient_id", "wsi_id"], sort=False).indices.values():
        indices = np.asarray(group, dtype=np.int64)
        q = area[indices] / math.fsum(area[indices])
        wsi_mean = np.einsum("i,ij->j", q, x[indices], optimize=False)
        residual[indices] = (x[indices] - wsi_mean) / std
        maximum_residual = max(maximum_residual, float(np.max(np.abs(
            np.einsum("i,ij->j", q, residual[indices], optimize=False)
        ))))
    return mean, std, residual, np.flatnonzero(constant), maximum_residual


def project(x: np.ndarray, mean: np.ndarray, std: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Global absolute projection; never infer a WSI mean or apply weights."""
    return ((np.asarray(x, dtype=np.float64) - mean) / std) @ basis.T
