"""Hash-bound optional-review publication modules, inherited by stdin children.

Only the producer, independent summary verifier and final delivery definition
are selected here. No image-view evidence or numerical result is fabricated.
"""
from pathlib import Path
import hashlib
import importlib
import os
import sys

POLICY = 'v16_3t_optional_technical_visual_review.1'
FILES = ('summary_optional_review.py', 'verify_summary_optional_review.py',
         'delivery_optional_review.py', 'optional_review_runtime.py')
_INSTALLED = False


def bindings():
    return {str(Path(__file__).with_name(name)): hashlib.sha256(
        Path(__file__).with_name(name).read_bytes()).hexdigest() for name in FILES}


def install(expected):
    global _INSTALLED
    if bindings() != expected:
        raise ValueError('optional-review publication source binding changed')
    if _INSTALLED:
        return
    from .execution_policy import apply_memory_policy
    apply_memory_policy()
    from . import budget_fast_runtime as budget
    if budget._INSTALLED:
        raise ValueError('optional-review selection must precede budget child-prefix capture')
    package = importlib.import_module(__package__)
    for name in ('summary', 'verify_summary', 'delivery'):
        module = importlib.import_module('.' + name + '_optional_review', __package__)
        sys.modules[__package__ + '.' + name] = module
        setattr(package, name, module)
    previous = budget.preface

    def preface(backend, mode='fast'):
        prefix = "import sys\nsys.path.insert(0,'src')\n"
        staged = os.environ.get('V16_OPTIONAL_REVIEW_STAGED')
        if staged:
            prefix += ("import contextmotifsurv_v16.v16_3t as _review_package\n"
                       f"_review_package.__path__.insert(0,{staged!r})\n")
        # Install before the child's budget.install captures its own prefix,
        # so grandchildren receive the same policy without an extra process.
        prefix += ('from contextmotifsurv_v16.v16_3t.optional_review_runtime import install as _review_install\n'
                   f'_review_install({expected!r})\n')
        return prefix + previous(backend, mode)

    budget.preface = preface
    from . import efficient_runtime
    previous_bindings = efficient_runtime.backend_bindings
    efficient_runtime.backend_bindings = lambda: {**previous_bindings(), **expected}
    _INSTALLED = True
