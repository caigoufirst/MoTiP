"""One-shot runtime with strict idle checks after orderly GPU handoff."""
from . import runtime_resident_robust as robust

SCHEMA = 'v16_3t_runtime_resident_bounded_journal_handoff.1'
VERSIONED_ENTRY = 'scripts/v16_3t_resident_handoff_run.py'
EXTRA_SOURCES = {
    'src/contextmotifsurv_v16/v16_3t/gpu_handoff.py',
    'src/contextmotifsurv_v16/v16_3t/runtime_resident_handoff.py',
    'scripts/v16_3t_resident_handoff_run.py',
    'scripts/v16_3t_resident_handoff_supervise.py',
}


def main():
    robust.SCHEMA = SCHEMA
    robust.VERSIONED_ENTRY = VERSIONED_ENTRY
    robust.EXTRA_SOURCES = robust.EXTRA_SOURCES | EXTRA_SOURCES
    return robust.main()

