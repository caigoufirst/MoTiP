"""Release the previous WSI's residents before the original idle admission gate.

The existing controller releases them just before inference, which is too late
for freeze_wsi's strict GPU-idle check on a fresh WSI.  Keep the original check
and scientific implementation intact; only move the orderly handoff earlier.
"""
from . import controller_resident as controller
from . import setup_efficient as setup


def freeze_with_handoff(ctx, gpu_uuids):
    controller.release_gpu_residents()
    return setup.freeze_wsi(ctx, gpu_uuids)


def install():
    if controller.freeze_wsi not in (setup.freeze_wsi, freeze_with_handoff):
        raise RuntimeError('unexpected freeze hook before GPU handoff installation')
    controller.freeze_wsi = freeze_with_handoff

