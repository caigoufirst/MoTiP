"""Explicit marker-gate repair; unchanged actual-capacity and scientific code."""
from . import runtime_disk_space as previous
SCHEMA='v16_3t_runtime_actual_disk_capacity_entry_repair.1'
VERSIONED_ENTRY='scripts/v16_3t_disk_space_recovery_run.py'
EXTRA_SOURCES={'src/contextmotifsurv_v16/v16_3t/runtime_disk_space_recovery.py','scripts/v16_3t_disk_space_recovery_run.py','scripts/v16_3t_disk_space_recovery_supervise.py'}
def main():
    previous.SCHEMA,previous.VERSIONED_ENTRY=SCHEMA,VERSIONED_ENTRY
    previous.EXTRA_SOURCES=previous.EXTRA_SOURCES|EXTRA_SOURCES
    return previous.main()
