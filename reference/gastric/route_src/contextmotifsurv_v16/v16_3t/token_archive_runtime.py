"""Controller-only hook: preserve qualified tokens before registered cleanup."""
from pathlib import Path
import hashlib

_INSTALLED = False
FILES = ('token_archive.py','token_archive_verify.py','token_archive_runtime.py')


def bindings():
    return {str(Path(__file__).with_name(name)): hashlib.sha256(
        Path(__file__).with_name(name).read_bytes()).hexdigest() for name in FILES}


def install(expected):
    global _INSTALLED
    if expected != bindings():
        raise ValueError('feature retention source binding changed')
    if _INSTALLED:
        return
    from . import controller_resident as controller
    from .token_archive import retain
    original = controller.clean_verified_token_scratch

    def clean(ctx):
        # This executes after all CPU workers have exited, with four original
        # GPU residents parked. It adds no process, thread or GPU operation.
        if controller.GPU_RESIDENTS is not None:
            controller.GPU_RESIDENTS.check()
        if controller.WSI_TIMER is None:
            retain(ctx)
        else:
            with controller.WSI_TIMER.phase('retain_qualified_token_features'):
                retain(ctx)
        return original(ctx)

    controller.clean_verified_token_scratch = clean
    _INSTALLED = True
