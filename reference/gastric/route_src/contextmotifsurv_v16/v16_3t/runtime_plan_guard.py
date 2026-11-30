"""One-shot entry retaining current features, science and GPU boundary policy."""
from . import runtime_boundary_bridge as previous

SCHEMA = 'v16_3t_runtime_finite_plan_immutable_admission.1'
VERSIONED_ENTRY = 'scripts/v16_3t_plan_guard_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'plan_scoped_guard.py', 'plan_guard_runtime.py', 'runtime_plan_guard.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_plan_guard_run.py', 'scripts/v16_3t_plan_guard_supervise.py'})


def main():
    import json
    import os
    from pathlib import Path
    from .plan_scoped_guard import POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (os.environ.get('V16_PLAN_GUARD_STAGED')
            or spec.get('finite_plan_guard_policy') != POLICY or spec.get('budget_mode') != 'fast'):
        raise ValueError('production requires explicit finite-plan policy and unstaged fast allocator')
    previous.SCHEMA = SCHEMA
    previous.VERSIONED_ENTRY = VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
