"""Activate previously validated adapters, then the additive AP execution layer."""
import os
import sys
from pathlib import Path
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from verified_digest_cache import activate
    activate(os.environ['COAD_VERIFIED_DIGEST_CACHE_POLICY'])
    from demand_execution import activate
    activate(os.environ['COAD_MEASUREMENT_DEMAND_POLICY'])
    from digest_cache_capacity import activate
    activate(os.environ['COAD_MEASUREMENT_DEMAND_POLICY'])
    from execution_affinity import activate
    activate(os.environ['COAD_MEASUREMENT_DEMAND_POLICY'])
    from io_execution import activate
    activate(os.environ['COAD_IO_EXECUTION_POLICY'])
    from dictionary_io import activate
    activate(os.environ['COAD_IO_EXECUTION_POLICY'])
    from delivery_execution_records import activate
    activate(os.environ['COAD_IO_EXECUTION_POLICY'])
    from ap_execution import activate
    activate(os.environ['COAD_AP_EXECUTION_POLICY'])
    from ap_delivery_records import activate
    activate(os.environ['COAD_AP_EXECUTION_POLICY'])
except BaseException as exc:
    print('COAD AP adapter activation failed: '+repr(exc), file=sys.stderr, flush=True)
    os._exit(78)
