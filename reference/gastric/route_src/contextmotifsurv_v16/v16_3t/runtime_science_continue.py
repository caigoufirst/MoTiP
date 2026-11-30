"""One-shot continuation runtime; unchanged science, features and capacity."""
from . import runtime_history_epoch as previous
SCHEMA = 'v16_3t_runtime_science_continue.1'
VERSIONED_ENTRY = 'scripts/v16_3t_science_continue_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'science_failure_continue.py', 'runtime_science_continue.py',
    'controller_resident.py', 'failure_isolation.py', 'early_failure_isolation.py',
    'early_delaunay_diagnostic.py', 'early_delaunay_review.py', 'delaunay_diagnostic.py',
    'triangulation_gate.py', 'failed_result_inventory.py', 'multiroot_budget.py')}
EXTRA_SOURCES.update({VERSIONED_ENTRY, 'src/contextmotifsurv_v16/v16_3p/verification.py'})

def main():
    import json, os
    from pathlib import Path
    from .science_failure_continue import POLICY
    spec=json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (spec.get('science_failure_continue_policy') != POLICY
            or type(spec.get('science_failure_continue_enabled')) is not bool):
        raise ValueError('explicit scientific-failure continuation policy required')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
