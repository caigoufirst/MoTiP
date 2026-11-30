"""2026-09-19 authorized CPU allowance and process-local allocation policy.

No global kernel setting is changed. Linux inherits THP_DISABLE across exec,
so frozen postprocessing children also avoid synchronous hugepage compaction.
Scientific precision, thread counts, CPU affinity and array contents are intact.
"""
import ctypes
import os
import sys

MAX_PROCESSES = 48
MAX_COMPUTE_WORKERS = MAX_PROCESSES - 2
POLICY = 'v16_3t_cpu48_base_pages.1'


def validate_worker_pools(pool_sizes, affinity_count):
    if (type(affinity_count) is not int or affinity_count < 1
            or any(type(value) is not int or value < 0 for value in pool_sizes)):
        raise ValueError('invalid task CPU capacity')
    total = sum(pool_sizes)
    if total > min(MAX_PROCESSES, affinity_count):
        raise ValueError('task Python processes exceed authorized 48/affinity limit')
    return total


def apply_memory_policy():
    """Disable THP for this process and descendants; fail if not enforced."""
    if not sys.platform.startswith('linux'):
        raise RuntimeError('reviewed allocation policy requires Linux prctl')
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.restype = ctypes.c_int
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                     ctypes.c_ulong, ctypes.c_ulong]
    if prctl(41, 1, 0, 0, 0) != 0:  # PR_SET_THP_DISABLE, supported on Linux 5.15.
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if prctl(42, 0, 0, 0, 0) != 1:  # PR_GET_THP_DISABLE
        raise RuntimeError('process-local THP disable was not retained')
    os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
    return {'policy': POLICY, 'THP_disabled': True,
            'NUMPY_MADVISE_HUGEPAGE': '0', 'global_kernel_settings_changed': False}
