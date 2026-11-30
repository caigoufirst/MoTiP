"""One-shot runtime for audit-only empty canonical edge windows."""
from . import runtime_science_continue as previous
SCHEMA = 'v16_3t_runtime_readbox_boundary.1'
VERSIONED_ENTRY = 'scripts/v16_3t_readbox_boundary_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'readbox_boundary.py', 'setup_readbox_boundary.py', 'runtime_readbox_boundary.py')}
EXTRA_SOURCES.add(VERSIONED_ENTRY)

def main():
    import json, os
    from pathlib import Path
    from .readbox_boundary import POLICY
    spec=json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if spec.get('empty_edge_grid_policy') != POLICY or type(spec.get('empty_edge_grid_enabled')) is not bool:
        raise ValueError('explicit empty-edge grid policy required')
    previous.SCHEMA, previous.VERSIONED_ENTRY = SCHEMA, VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
