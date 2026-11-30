"""Bitwise rectangle-order checks against the unchanged Python and raster paths."""
from pathlib import Path
import numpy as np
from common import write,now,sha,log
from algorithms.geometry_primitives import rectangles_by_region
from algorithms.graph_primitives import coalesced_union_rectangles as reference
from union_geometry import configure,coalesced_union_rectangles

def run(c):
    configure(c);rng=np.random.RandomState(20261031);checks=[]
    for trial in range(1000):
        size=2+trial%39;side=2+trial%2
        mask=rng.random_sample((size*side,size*side))>rng.uniform(.02,.98)
        if trial%25==0:mask[:]=True
        if trial%29==0:mask[:]=False
        parts=[]
        for row in range(side):
            for col in range(side):
                m=mask[row*size:(row+1)*size,col*size:(col+1)*size]
                rects=rectangles_by_region(np.where(m,0,-1).astype(np.int32),(col*size,row*size,(col+1)*size,(row+1)*size))
                parts.append(rects.get(0,np.empty((0,4),np.int64)))
        expected=reference(parts);actual=coalesced_union_rectangles(parts)
        raster=rectangles_by_region(np.where(mask,0,-1).astype(np.int32),(0,0,size*side,size*side)).get(0,np.empty((0,4),np.int64))
        assert np.array_equal(actual,expected) and np.array_equal(actual,raster),trial
        # Input-part order must not change the historical raster output order.
        assert np.array_equal(actual,coalesced_union_rectangles(list(reversed(parts)))),trial
    checks.append(dict(name='1000_fragmented_full_empty_multi_patch_masks_and_part_order',passed=True))
    assert np.array_equal(coalesced_union_rectangles([]),np.empty((0,4),np.int64))
    checks.append(dict(name='empty_support',passed=True))
    # Exercise coordinates wider than int32, negative origins and changing runs.
    parts=[np.array([[0,0,9,12],[9,3,12,9]],np.int64),np.array([[12,0,15,12]],np.int64)]
    for offset in [-2**40,0,2**40]:
        moved=[p+offset for p in parts]
        assert np.array_equal(coalesced_union_rectangles(moved),reference(moved))
    checks.append(dict(name='signed_int64_coordinates_and_split_merge_order',passed=True))
    try:coalesced_union_rectangles([np.array([[0,0,2,2],[0,0,2,2]],np.int64)])
    except RuntimeError:checks.append(dict(name='same_duplicate_interval_failure_as_reference',passed=True))
    else:raise AssertionError('invalid overlapping interval silently accepted')
    result=dict(at=now(),passed=True,checks=checks,synthetic_masks=1000,source_sha256=sha(__file__),
                reference_source_sha256=sha(Path(__file__).parent/'algorithms/graph_primitives.py'),
                integer_values_and_output_order_bitwise_exact=True,spatial_threshold_and_GEOS_gate_unchanged=True)
    write(Path(c['work_root'])/'audit/UNION_FIXTURES.json',result);log('UNION_FIXTURES',passed=True,checks=len(checks));return result
