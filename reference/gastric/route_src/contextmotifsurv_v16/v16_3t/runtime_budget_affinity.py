"""One-shot continuation with whole-process worker affinity in every prefix."""
from . import runtime_budget_fast as previous

SCHEMA = 'v16_3t_runtime_closed_metadata_cpu_windows_affinity.1'
VERSIONED_ENTRY = 'scripts/v16_3t_budget_affinity_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/worker_affinity_bootstrap.py',
    'src/contextmotifsurv_v16/v16_3t/runtime_budget_affinity.py',
    'scripts/v16_3t_budget_affinity_run.py', 'scripts/v16_3t_budget_affinity_supervise.py'}


def main():
    previous.SCHEMA = SCHEMA
    previous.VERSIONED_ENTRY = VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
