"""One-shot actual-capacity runtime; legacy scientific bindings are retained."""
from . import runtime_gpu_window as previous

SCHEMA='v16_3t_runtime_actual_disk_capacity.1'
VERSIONED_ENTRY='scripts/v16_3t_disk_space_run.py'
EXTRA_SOURCES={'src/contextmotifsurv_v16/v16_3t/'+n for n in (
    'disk_available_budget.py','disk_capacity.py','disk_delivery.py','disk_space_runtime.py','runtime_disk_space.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_disk_space_run.py','scripts/v16_3t_disk_space_supervise.py'})


def main():
    import json,os
    from pathlib import Path
    from .disk_available_budget import POLICY
    spec=json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (os.environ.get('V16_DISK_SPACE_STAGED') or spec.get('actual_capacity_policy')!=POLICY
            or type(spec.get('GPU_window_enabled')) is not bool or spec.get('budget_mode')!='fast'):
        raise ValueError('explicit unstaged actual-capacity runtime required')
    previous.SCHEMA,previous.VERSIONED_ENTRY=SCHEMA,VERSIONED_ENTRY
    previous.EXTRA_SOURCES=previous.EXTRA_SOURCES|EXTRA_SOURCES
    return previous.main()
