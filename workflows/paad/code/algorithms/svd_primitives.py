from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd

def full_svd(matrix: np.ndarray):
    """Preserve the original full SVD; recover only failed divide-and-conquer solves.

    GESVD is a complete bidiagonal QR SVD of the identical finite matrix. No
    jitter, regularization, rank truncation, or resampling is introduced.
    Successful NumPy results are returned without any numerical modification.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not np.isfinite(matrix).all():
        raise ValueError("full SVD requires a nonempty finite two-dimensional matrix")
    try:
        u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
        return u, singular, vt, dict(solver="numpy_gesdd", fallback_used=False)
    except np.linalg.LinAlgError as primary_error:
        from scipy.linalg import svd
        u, singular, vt = svd(matrix, full_matrices=False, lapack_driver="gesvd", check_finite=True)
        if not all(np.isfinite(a).all() for a in (u, singular, vt)):
            raise np.linalg.LinAlgError("Full GESVD returned nonfinite factors")
        norm = float(np.linalg.norm(matrix, ord="fro"))
        residual = float(np.linalg.norm((u * singular) @ vt - matrix, ord="fro"))
        relative = residual / norm if norm else (0.0 if residual == 0.0 else float("inf"))
        rank = min(matrix.shape)
        left = float(np.max(np.abs(u.T @ u - np.eye(rank))))
        right = float(np.max(np.abs(vt @ vt.T - np.eye(rank))))
        bound = 128 * np.finfo(np.float64).eps * max(matrix.shape)
        if (singular < 0).any() or (np.diff(singular) > 0).any() or max(relative, left, right) > bound:
            raise np.linalg.LinAlgError("Full GESVD failed reconstruction or orthogonality validation")
        return u, singular, vt, dict(solver="scipy_gesvd", fallback_used=True,
            primary_error=str(primary_error), matrix_shape=list(matrix.shape),
            matrix_sha256=hashlib.sha256(matrix.tobytes(order="C")).hexdigest(),
            relative_reconstruction_error=relative, left_orthogonality_max_abs=left,
            right_orthogonality_max_abs=right, validation_bound=float(bound),
            complete_SVD=True, perturbed_input=False)

def _canonicalize_svd_rows(vt: np.ndarray, singular_values: np.ndarray) -> np.ndarray:
    """Canonical signs, plus an exact-degeneracy basis independent of LAPACK rotation."""
    basis = np.asarray(vt, dtype=np.float64).copy()
    singular = np.asarray(singular_values, dtype=np.float64)
    start = 0
    while start < len(singular):
        stop = start + 1
        while stop < len(singular) and singular[stop] == singular[start]:
            stop += 1
        if stop - start > 1:
            old = basis[start:stop]
            projector = old.T @ old
            built: list[np.ndarray] = []
            for coordinate in range(projector.shape[1]):
                candidate = projector[:, coordinate].copy()
                for _ in range(2):
                    for prior in built:
                        candidate -= np.dot(candidate, prior) * prior
                norm = float(np.linalg.norm(candidate))
                if norm > np.finfo(np.float64).eps * projector.shape[0] * 8:
                    candidate /= norm
                    built.append(candidate)
                    if len(built) == stop - start:
                        break
            if len(built) != stop - start:
                raise RuntimeError("failed to canonicalize an exactly degenerate SVD subspace")
            basis[start:stop] = np.stack(built)
        for index in range(start, stop):
            absolute = np.abs(basis[index])
            pivot = int(np.flatnonzero(absolute == absolute.max())[0])
            if basis[index, pivot] < 0:
                basis[index] *= -1.0
        start = stop
    return basis
