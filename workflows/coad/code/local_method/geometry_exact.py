"""Inclusive-distance numerical correction to the reference GEOS query.

The registered P rule is squared integer distance <= 224**2. GEOS's candidate
query at max_distance=224 can omit an exactly-equal pair, depending on the tree
envelope. Query one pixel wider, then apply the unchanged exact integer rule.
No physical threshold, parent support, contact priority or tie rule changes.
The original module is retained verbatim for provenance and discrepancy audit.
"""
import types
from . import geometry as original


def nearest_inclusive(a,b,threshold,tree=None):
    result=original._nearest_complete_families(a,b,threshold+1,tree)
    return result if result is not None and result[0]<=threshold*threshold else None


# Isolated globals: do not monkey-patch the original module or a running worker.
_scope=dict(vars(original),_nearest_complete_families=nearest_inclusive)
build_window=types.FunctionType(original.build_window.__code__,_scope,'build_window',original.build_window.__defaults__)


def raster_reference_windows(task,destination):
    from . import graph_build
    namespace=dict(vars(graph_build),build_window=build_window,__file__=__file__)
    run=types.FunctionType(graph_build.windows.__code__,namespace,'windows',graph_build.windows.__defaults__)
    return run(task,destination)
