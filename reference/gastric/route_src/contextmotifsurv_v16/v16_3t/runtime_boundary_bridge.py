"""One-shot latest token archive runtime with external boundary CUDA transfer."""
from . import runtime_token_archive as previous

SCHEMA = 'v16_3t_runtime_external_boundary_CUDA_bridge.1'
VERSIONED_ENTRY = 'scripts/v16_3t_boundary_bridge_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/gpu_boundary_bridge.py',
    'src/contextmotifsurv_v16/v16_3t/runtime_boundary_bridge.py',
    'scripts/v16_3t_boundary_bridge_run.py', 'scripts/v16_3t_boundary_bridge_supervise.py'}


def main():
    import os,json
    from pathlib import Path
    from .gpu_boundary_bridge import POLICY
    spec=json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if spec.get('boundary_GPU_transfer_policy') != POLICY:
        raise ValueError('external GPU boundary transfer requires explicit launch binding')
    previous.SCHEMA = SCHEMA
    previous.VERSIONED_ENTRY = VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
