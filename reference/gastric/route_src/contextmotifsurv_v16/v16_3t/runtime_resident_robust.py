"""Separately bound log resilience; numerical/controller sources remain intact."""
import json
import os
from pathlib import Path
from . import runtime_resident as resident
from .runtime_efficient import LOG_BOUND

SCHEMA = 'v16_3t_runtime_resident_bounded_journal.1'
VERSIONED_ENTRY = 'scripts/v16_3t_resident_robust_run.py'
EXTRA_SOURCES = {'src/contextmotifsurv_v16/v16_3t/resilient_stdout.py',
    'src/contextmotifsurv_v16/v16_3t/runtime_resident_robust.py',
    'scripts/v16_3t_resident_robust_run.py', 'scripts/v16_3t_resident_robust_supervise.py'}


def main():
    spec = json.loads(Path(os.environ['V16_3T_STREAMING_SPEC']).read_text())
    if (spec.get('controller_owned_bounded_journal') is not True
            or spec.get('controller_journal_bound') != LOG_BOUND):
        raise ValueError('bounded controller journal must be explicitly provisioned')
    resident.SCHEMA = SCHEMA
    resident.VERSIONED_ENTRY = VERSIONED_ENTRY
    resident.EXTRA_SOURCES = resident.EXTRA_SOURCES | EXTRA_SOURCES
    return resident.main()
