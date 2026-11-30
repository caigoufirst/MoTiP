"""Keep all threads on the CPU selected by the original worker bootstrap.

The budget prefix can import libraries which create background threads before
the caller's affinity statement. Apply that statement to all existing threads,
then future threads inherit the new mask. No numerical operation is changed.
"""
from pathlib import Path
import hashlib
import os

_INSTALLED = False


def install(expected_sha256):
    global _INSTALLED
    path = Path(__file__).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('worker affinity bootstrap source changed')
    if _INSTALLED:
        return
    original_affinity = os.sched_setaffinity

    def whole_process_affinity(pid, cpus):
        cpus = set(cpus)
        original_affinity(pid, cpus)
        if pid not in (0, os.getpid()):
            return
        # Main thread changes first; any newly created threads inherit it.
        for thread in Path('/proc/self/task').iterdir():
            try:
                original_affinity(int(thread.name), cpus)
            except ProcessLookupError:
                continue

    os.sched_setaffinity = whole_process_affinity
    whole_process_affinity(0, os.sched_getaffinity(0))
    from . import budget_fast_runtime as budget
    original_preface, original_bindings = budget.preface, budget.bindings

    def preface(expected, mode='fast'):
        value = "import sys\nsys.path.insert(0,'src')\n"
        staged = os.environ.get('V16_BUDGET_FAST_STAGED')
        if staged:
            value += ("import contextmotifsurv_v16.v16_3t as _affinity_package\n"
                      f"_affinity_package.__path__.insert(0,{staged!r})\n")
        return value + ('from contextmotifsurv_v16.v16_3t.worker_affinity_bootstrap import install as _install_affinity\n'
                        f'_install_affinity({expected_sha256!r})\n') + original_preface(expected, mode)

    budget.preface = preface
    budget.bindings = lambda: {**original_bindings(), str(path): expected_sha256}
    _INSTALLED = True
