"""Explicit actual-capacity backend and inherited versioned publication."""
from pathlib import Path
import hashlib
import importlib
import os
import sys

FILES=('disk_available_budget.py','disk_capacity.py','disk_delivery.py','disk_space_runtime.py')
_INSTALLED=False
_WINDOW=None


def bindings():
    return {str(Path(__file__).with_name(n)):hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in FILES}


def install(expected, window=True):
    global _INSTALLED,_WINDOW
    if bindings()!=expected or type(window) is not bool:
        raise ValueError('actual-capacity bindings or GPU-window selection changed')
    if _INSTALLED:
        if window!=_WINDOW:raise ValueError('cannot change disk allocator mode in one process')
        return
    from . import budget_fast_runtime as budget, optional_review_runtime as review
    if budget._INSTALLED:raise ValueError('select disk capacity before allocator installation')
    review.install(review.bindings())
    if window:
        from . import gpu_window_runtime as previous
    else:
        from . import plan_guard_runtime as previous
    previous.install(previous.bindings())
    from .disk_available_budget import DiskAvailableBudget, release_many
    from . import closed_metadata_budget, budget_transaction, cpu_write_batch, cpu_credit_window, gpu_credit_window
    closed_metadata_budget.ClosedMetadataBudget=DiskAvailableBudget
    for module in (budget_transaction,cpu_write_batch,cpu_credit_window,gpu_credit_window):
        module.release_many=release_many
    from . import instances_parallel
    from .disk_capacity import capacity
    instances_parallel._capacity=capacity
    publication=importlib.import_module('.disk_delivery',__package__)
    sys.modules[__package__+'.delivery']=publication
    setattr(importlib.import_module(__package__),'delivery',publication)
    original_bindings,original_preface=budget.bindings,budget.preface
    budget.bindings=lambda:{**original_bindings(),**expected}
    def preface(all_expected,mode='fast'):
        if mode!='fast':raise ValueError('actual-capacity mode requires the current guarded backend')
        code="import sys\nsys.path.insert(0,'src')\n"
        staged=os.environ.get('V16_DISK_SPACE_STAGED')
        if staged:
            code+=("import contextmotifsurv_v16.v16_3t as _disk_package\n"
                   f"_disk_package.__path__.insert(0,{staged!r})\n")
        return code+('from contextmotifsurv_v16.v16_3t.disk_space_runtime import install as _install_disk\n'
                     f'_install_disk({expected!r},{window!r})\n')+original_preface(all_expected,mode)
    budget.preface=preface
    _INSTALLED,_WINDOW=True,window
