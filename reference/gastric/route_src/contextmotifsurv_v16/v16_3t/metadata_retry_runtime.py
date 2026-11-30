"""Bounded retry of transient /proc access failures, retaining the full gate."""
from pathlib import Path
import hashlib
import time
import os
import psutil

POLICY = 'v16_3t_live_metadata_scan_zombie_exclusion_retry_30s_v1'
_INSTALLED = False


def bindings():
    path = Path(__file__)
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}


def scan_live_writers(roots):
    """Original FD/mapping checks; exited zombies hold neither resource."""
    roots = tuple(map(Path, roots))
    if not roots:
        return

    def covered(value):
        value = value.removesuffix(' (deleted)')
        return value.startswith('/') and any(Path(value).is_relative_to(root) for root in roots)

    for process in psutil.process_iter():
        try:
            if process.uids().real != os.getuid() or 'python' not in process.name().lower():
                continue
            if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                continue
            base = Path('/proc') / str(process.pid)
            for fd in (base / 'fd').iterdir():
                try:
                    if not covered(os.readlink(fd)):
                        continue
                    info = (base / 'fdinfo' / fd.name).read_text()
                    flags = next(int(line.split()[1], 8) for line in info.splitlines() if line.startswith('flags:'))
                    if flags & os.O_ACCMODE in (os.O_WRONLY, os.O_RDWR):
                        raise ValueError('metadata writer still open: PID %s FD %s' % (process.pid, fd.name))
                except FileNotFoundError:
                    continue
            for line in (base / 'maps').read_text().splitlines():
                fields = line.split(None, 5)
                if len(fields) == 6 and fields[1][1:4] == 'w-s' and covered(fields[5]):
                    raise ValueError('shared writable metadata mapping still alive: PID ' + str(process.pid))
        except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
            continue
        except (psutil.AccessDenied, PermissionError) as error:
            # A process can exit between the first status read and /proc access.
            try:
                if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                    continue
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                pass
            raise RuntimeError('cannot prove metadata writers are closed in host namespace: PID %s' % process.pid) from error


def checked_scan(scan, roots, *, clock=time.monotonic, sleep=time.sleep):
    # Re-run the complete live-process scan. Permission failures alone are
    # never proof that writers have closed.
    roots = tuple(roots)
    deadline = clock() + 30.0
    for attempt in range(31):
        try:
            return scan(roots)
        except RuntimeError as error:
            if (not str(error).startswith('cannot prove metadata writers are closed in host namespace:')
                    or not isinstance(error.__cause__, (PermissionError, psutil.AccessDenied))):
                raise
            remaining = deadline - clock()
            if remaining <= 0 or attempt == 30:
                raise
            sleep(min(1.0, remaining))


def install(expected):
    global _INSTALLED
    if bindings() != expected:
        raise ValueError('metadata retry source binding changed')
    if _INSTALLED:
        return
    from . import budget_fast_runtime as budget, closed_metadata_budget as metadata
    if budget._INSTALLED:
        raise ValueError('metadata retry must precede allocator installation')
    metadata.no_writable_handles = lambda roots: checked_scan(scan_live_writers, roots)
    original_bindings, original_preface = budget.bindings, budget.preface
    budget.bindings = lambda: {**original_bindings(), **expected}

    def preface(all_expected, mode='fast'):
        prefix = "import sys\nsys.path.insert(0,'src')\n"
        prefix += ('from contextmotifsurv_v16.v16_3t.metadata_retry_runtime import install as _metadata_retry\n'
                   f'_metadata_retry({expected!r})\n')
        return prefix + original_preface(all_expected, mode)

    budget.preface = preface
    _INSTALLED = True
