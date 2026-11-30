"""One-shot runtime adopting the user-authorized optional image-review policy."""
from . import runtime_budget_affinity as previous

SCHEMA = 'v16_3t_runtime_optional_technical_visual_review.1'
VERSIONED_ENTRY = 'scripts/v16_3t_optional_review_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/' + name for name in (
    'summary_optional_review.py', 'verify_summary_optional_review.py',
    'delivery_optional_review.py', 'optional_review_runtime.py', 'runtime_optional_review.py')}
EXTRA_SOURCES.update({'scripts/v16_3t_optional_review_run.py', 'scripts/v16_3t_optional_review_supervise.py'})


def main():
    import json
    import os
    from pathlib import Path
    from .optional_review_runtime import POLICY
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (spec.get('completion_policy') != POLICY
            or spec.get('actual_image_review_required_for_final_completion') is not False):
        raise ValueError('optional review requires its explicit authorized launch policy')
    previous.SCHEMA = SCHEMA
    previous.VERSIONED_ENTRY = VERSIONED_ENTRY
    previous.EXTRA_SOURCES = previous.EXTRA_SOURCES | EXTRA_SOURCES
    return previous.main()
