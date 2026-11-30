"""One-shot runtime for closed metadata and finite CPU credit windows."""
from . import runtime_resident_handoff as previous

SCHEMA = 'v16_3t_runtime_closed_metadata_cpu_windows.1'
VERSIONED_ENTRY = 'scripts/v16_3t_budget_fast_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'locked_metadata_budget.py', 'closed_metadata_budget.py', 'cpu_credit_window.py',
    'budget_fast_runtime.py', 'runtime_budget_fast.py', 'gpu_continuity.py', 'gpu_transition_bridge.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_budget_fast_run.py', 'scripts/v16_3t_budget_fast_supervise.py'})


def main():
    import os
    import json
    from pathlib import Path
    if os.environ.get('V16_BUDGET_FAST_STAGED'):
        raise ValueError('production runtime forbids staged budget code')
    from . import runtime_efficient as base
    from .gpu_transition_bridge import RemoteBridge
    spec=json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if spec.get('budget_mode') not in ('fast','original') or spec.get('continuous_GPU_handoff') is not True:
        raise ValueError('budget mode and continuous GPU handoff must be bound explicitly')
    bridge=RemoteBridge(spec['GPU_bridge_directory'])
    permitted={row['pid']:row['create_time'] for row in bridge.nonallocators()}
    original=base.other_route_processes
    def other_route_processes():
        return [row for row in original() if permitted.get(row['pid'])!=row['create_time']]
    base.other_route_processes=other_route_processes
    previous.SCHEMA = SCHEMA
    previous.VERSIONED_ENTRY = VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
