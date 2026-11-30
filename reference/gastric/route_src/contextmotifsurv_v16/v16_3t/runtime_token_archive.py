"""One-shot runtime for lossless, representative-only feature retention."""
from . import runtime_optional_review as previous

SCHEMA = 'v16_3t_runtime_qualified_token_archive.1'
VERSIONED_ENTRY = 'scripts/v16_3t_token_archive_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'token_archive.py','token_archive_verify.py','token_archive_runtime.py','runtime_token_archive.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_token_archive_run.py','scripts/v16_3t_token_archive_supervise.py'})


def main():
    import os,json
    from pathlib import Path
    from .token_archive import POLICY
    spec=json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if spec.get('token_retention_policy')!=POLICY or spec.get('token_dimensions')!=1280:
        raise ValueError('missing explicit full-dimension bounded-precision feature policy')
    previous.SCHEMA=SCHEMA
    previous.VERSIONED_ENTRY=VERSIONED_ENTRY
    previous.EXTRA_SOURCES=previous.EXTRA_SOURCES|EXTRA_SOURCES
    return previous.main()
