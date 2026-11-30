"""Bounded process isolation for independent patient measurements.

The native AP kernel owns mutable memoization tables. Separate processes are
required; sharing those tables between Python threads is intentionally avoided.
"""
from .runtime import single_threads
single_threads()
_provider=None


def initialize(lock_path):
    global _provider
    from .feature_provider import FeatureProvider
    _provider=FeatureProvider(lock_path,workers=0)


def materialize(job):
    training_rows,index,full=job
    p=_provider.physical(training_rows,index,full=full)
    return index,p['summary'],p['receipt']['sha256']


def engineering_job(job):
    from .runtime import read,object_sha
    from .reusable_geometry import patch_pairs,windows_from_cache
    from .measurement_binding import coarse_only
    from .full_measurement import measure
    row,task,out=job
    windows_from_cache(task,out/'windows',patch_pairs(row));coarse_only(task,out/'windows',out/'measurement');measure(task,out/'windows',out/'measurement')
    return row['file_id'],object_sha(read(out/'measurement/measurements.json'))
