"""One-shot runtime adding historical proof reuse to the frozen 153 sources."""
from . import runtime_path_index as previous

SCHEMA = 'v16_3t_runtime_history_epoch.1'
VERSIONED_ENTRY = 'scripts/v16_3t_history_epoch_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'history_epoch_budget.py', 'history_epoch_runtime.py', 'runtime_history_epoch.py')}
EXTRA_SOURCES.add(VERSIONED_ENTRY)


def main():
    import json
    import os
    from pathlib import Path
    from .history_epoch_budget import POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (spec.get('history_epoch_policy') != POLICY
            or type(spec.get('history_epoch_enabled')) is not bool):
        raise ValueError('explicit historical proof selection required')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
