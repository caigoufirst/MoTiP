from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree
from .geometry_primitives import rect_witness
def nearest_minimum(a,b,threshold,tree=None):
    """Exact integer minimum; no expansion into redundant rectangle tie families.

    The spatial index supplies each rectangle's closest candidate rectangles.
    All distances and the representative witness are then evaluated on the
    integer lattice. Every original window's minimum is independently replayed
    in I2; all input quantities use this minimum, never the number of tie families.
    """
    if tree is None:tree=STRtree(shapely.box(b[:,0],b[:,1],b[:,2],b[:,3]))
    pairs=tree.query_nearest(shapely.box(a[:,0],a[:,1],a[:,2],a[:,3]),max_distance=float(threshold),all_matches=True)
    if not pairs.size:return None
    aa,bb=a[pairs[0]],b[pairs[1]]
    gaps=np.maximum(np.maximum(aa[:,:2]-bb[:,2:],bb[:,:2]-aa[:,2:]),0)
    ds=(gaps*gaps).sum(1);best=int(ds.min())
    if best>threshold*threshold:return None
    aa,bb=aa[ds==best],bb[ds==best]
    wa=np.where(aa[:,2:]<bb[:,:2],aa[:,2:],np.where(bb[:,2:]<aa[:,:2],aa[:,:2],np.maximum(aa[:,:2],bb[:,:2])))
    wb=np.where(aa[:,2:]<bb[:,:2],bb[:,:2],np.where(bb[:,2:]<aa[:,:2],bb[:,2:],np.maximum(aa[:,:2],bb[:,:2])))
    ww=np.c_[wa,wb];order=np.lexsort(tuple(ww[:,j] for j in [3,2,1,0]));w=tuple(map(int,ww[order[0]]))
    continuum=bool(np.any(np.minimum(aa[:,2:],bb[:,2:])>np.maximum(aa[:,:2],bb[:,:2])))
    return best,w,bool(continuum or np.any(ww!=ww[0]))


def _nearest_complete_families(a, b, threshold, tree=None):
    """Exact integer minimum and all minimizing rectangle-pair families.

    GEOS supplies a candidate bound only.  A second conservative integer
    envelope search collects *all* ties, with exact integer square distances.
    A family stores closed rectangles, including any continuous endpoint ties.
    """
    if tree is None:
        tree = STRtree(shapely.box(b[:, 0], b[:, 1], b[:, 2], b[:, 3]))
    candidates = tree.query_nearest(shapely.box(a[:, 0], a[:, 1], a[:, 2], a[:, 3]),
                                    max_distance=float(threshold), all_matches=True)
    if candidates.size == 0:
        return None
    best = None
    for ai, bi in candidates.T:
        d, _, _ = rect_witness(a[ai], b[bi])
        if d <= threshold * threshold and (best is None or d < best):
            best = d
    if best is None:
        return None
    radius = math.isqrt(best)
    radius += radius * radius < best
    families = []
    for start in range(0, len(a), 64):
        aa = a[start:start + 64]
        broad = tree.query(shapely.box(aa[:, 0] - radius, aa[:, 1] - radius,
                                      aa[:, 2] + radius, aa[:, 3] + radius))
        for ai, bi in broad.T:
            left, right = aa[ai], b[bi]
            d, w, continuum = rect_witness(left, right)
            if d < best:
                # Should a spatial library return a non-minimal candidate,
                # strict integer geometry remains the deciding computation.
                best, families = d, []
            if d == best:
                families.append({"a_rect": list(map(int, left)), "b_rect": list(map(int, right)),
                                 "endpoints_px": list(w), "tie_continuum": bool(continuum)})
    families.sort(key=lambda f: (f["endpoints_px"], f["a_rect"], f["b_rect"]))
    if not families:
        raise AssertionError("the conservative all-tie query lost the known minimum")
    witness = tuple(families[0]["endpoints_px"])
    tie = any(f["tie_continuum"] or tuple(f["endpoints_px"]) != witness for f in families)
    return best, witness, tie, families
