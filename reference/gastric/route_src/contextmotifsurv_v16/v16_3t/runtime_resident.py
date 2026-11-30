"""Separately bound one-shot entry: reviewed CPU fixes plus CPU-stage CUDA residency."""
from . import runtime_efficient as base

SCHEMA = 'v16_3t_runtime_cpu_efficiency_gpu_resident.1'
VERSIONED_ENTRY = 'scripts/v16_3t_resident_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'controller_resident.py', 'gpu_residency.py', 'wsi_timing.py', 'runtime_resident.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_resident_run.py', 'scripts/v16_3t_resident_supervise.py'})


def main():
    base.SCHEMA = SCHEMA
    base.VERSIONED_ENTRY = VERSIONED_ENTRY
    base.REQUIRED_SOURCES = base.REQUIRED_SOURCES | EXTRA_SOURCES
    return base.main()
