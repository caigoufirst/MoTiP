"""Opt-in inherited COAD execution adapters; activation failure is fatal."""
import os
from pathlib import Path
import sys

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    digest = os.environ.get('COAD_VERIFIED_DIGEST_CACHE_POLICY')
    if digest:
        from verified_digest_cache import activate
        activate(digest)
    demand = os.environ.get('COAD_MEASUREMENT_DEMAND_POLICY')
    if demand:
        from demand_execution import activate
        activate(demand)
        from digest_cache_capacity import activate
        activate(demand)
        from execution_affinity import activate
        activate(demand)
except BaseException as exc:
    print('COAD execution adapter activation failed: ' + repr(exc), file=sys.stderr, flush=True)
    os._exit(78)
