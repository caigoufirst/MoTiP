"""One-shot recovery runtime with bounded metadata permission retries."""
from . import runtime_group_publish as previous

SCHEMA = 'v16_3t_runtime_metadata_permission_retry.1'
VERSIONED_ENTRY = 'scripts/v16_3t_metadata_retry_run.py'
EXTRA_SOURCES = {
    'src/contextmotifsurv_v16/v16_3t/metadata_retry_runtime.py',
    'src/contextmotifsurv_v16/v16_3t/runtime_metadata_retry.py',
    VERSIONED_ENTRY,
}


def main():
    import json
    import os
    from pathlib import Path
    from .metadata_retry_runtime import POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if spec.get('metadata_permission_retry_policy') != POLICY:
        raise ValueError('metadata retry policy must be explicit')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
