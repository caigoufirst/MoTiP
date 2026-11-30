"""Explicitly enabled only for the COAD CPU continuation and its children."""
import os
from pathlib import Path
import sys

policy = os.environ.get('COAD_VERIFIED_DIGEST_CACHE_POLICY')
if policy:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from verified_digest_cache import activate
        activate(policy)
    except BaseException as exc:
        print('COAD digest cache activation failed: ' + repr(exc), file=sys.stderr, flush=True)
        os._exit(78)
