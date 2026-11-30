"""One-shot supervisor for staged publication, preserving all scientific gates."""
from . import runtime_disk_space_recovery as previous

SCHEMA = 'v16_3t_runtime_group_publication.1'
VERSIONED_ENTRY = 'scripts/v16_3t_group_publish_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'group_publish_budget.py', 'group_publish_runtime.py', 'runtime_group_publish.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_group_publish_run.py', 'scripts/v16_3t_group_publish_supervise.py'})


def main():
    import json
    import os
    import sys
    from pathlib import Path
    from .group_publish_budget import POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (spec.get('group_publication_policy') != POLICY
            or type(spec.get('group_publication_enabled')) is not bool
            or spec.get('GPU_window_enabled') is not True
            or os.environ.get('PYTHONUTF8') != '1' or sys.flags.utf8_mode != 1):
        raise ValueError('explicit group publication policy and UTF-8 mode are required')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
