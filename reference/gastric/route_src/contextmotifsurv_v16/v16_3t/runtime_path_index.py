"""One-shot index runtime; keep metadata retry, group publication and science."""
from . import runtime_metadata_retry as previous

SCHEMA = 'v16_3t_runtime_immutable_path_index.1'
VERSIONED_ENTRY = 'scripts/v16_3t_path_index_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'immutable_path_index.py', 'path_index_runtime.py', 'runtime_path_index.py', 'history_route_reuse.py')}
EXTRA_SOURCES.add(VERSIONED_ENTRY)


def main():
    import json
    import os
    from pathlib import Path
    from .immutable_path_index import POLICY
    from .history_route_reuse import POLICY as HISTORY_POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (spec.get('immutable_path_index_policy') != POLICY
            or type(spec.get('immutable_path_index_enabled')) is not bool
            or spec.get('history_route_reuse_policy') != HISTORY_POLICY
            or type(spec.get('history_route_reuse_enabled')) is not bool):
        raise ValueError('explicit immutable path index selection required')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
