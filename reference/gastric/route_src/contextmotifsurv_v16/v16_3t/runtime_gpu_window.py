"""One-shot entry retaining the plan guard, science, features and GPU bridge."""
from . import runtime_plan_guard as previous

SCHEMA = 'v16_3t_runtime_gpu_credit_window.1'
VERSIONED_ENTRY = 'scripts/v16_3t_gpu_window_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'gpu_credit_window.py', 'gpu_window_runtime.py', 'runtime_gpu_window.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_gpu_window_run.py', 'scripts/v16_3t_gpu_window_supervise.py'})


def main():
    import json
    import os
    from pathlib import Path
    from .gpu_credit_window import POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (os.environ.get('V16_GPU_WINDOW_STAGED') or spec.get('gpu_credit_window_policy') != POLICY
            or spec.get('budget_mode') != 'fast'):
        raise ValueError('production requires the explicit unstaged GPU window policy')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
