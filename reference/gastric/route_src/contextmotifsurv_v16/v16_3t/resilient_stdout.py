"""Controller-owned bounded journal survives loss of an external pipe reader.

Only the controller entry installs this. Scientific children keep their existing
stdout and numerical code. The journal is fully allocated and charged before
launch, so writing it creates no reservation across WSI sealing.
"""
from pathlib import Path
import errno
import io
import json
import os
import sys
import threading
import time

from .runtime_efficient import PreallocatedOutput, LOG_BOUND, DATA_ROOT, NAMESPACE, regular


class Journal:
    def __init__(self, path, bound=LOG_BOUND, disconnect=None):
        self.output = PreallocatedOutput(path, bound)
        self.lock = threading.RLock()
        self.disconnected = False
        self.disconnect = disconnect or self.detach_original_pipe

    @staticmethod
    def detach_original_pipe():
        # Also makes final flushing of Python's original __stdout__/__stderr__
        # harmless. The authoritative journal stays open on a separate FD.
        with open(os.devnull, 'wb', buffering=0) as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)

    def lost_reader(self, error):
        if isinstance(error, OSError) and error.errno not in (errno.EPIPE, errno.EBADF):
            raise error
        if not self.disconnected:
            self.disconnected = True
            self.disconnect()
            self.output.write(('\n' + json.dumps({'stage': 'controller_stdout_reader_disconnected',
                'UTC_epoch': time.time(), 'pid': os.getpid(), 'error': repr(error),
                'controller_continues_with_bounded_local_journal': True}) + '\n').encode())


class JournalText(io.TextIOBase):
    def __init__(self, journal, primary):
        super().__init__()
        self.journal, self.primary = journal, primary

    @property
    def encoding(self): return 'utf-8'

    def writable(self): return True

    def isatty(self): return False

    def fileno(self): return self.primary.fileno()

    def write(self, text):
        if not isinstance(text, str): raise TypeError('text stream requires str')
        with self.journal.lock:
            # Always retain bytes first, including text buffered by the old
            # stream before the failure becomes visible at flush().
            self.journal.output.write(text.encode('utf-8'))
            if not self.journal.disconnected:
                try: self.primary.write(text)
                except (BrokenPipeError, OSError) as error: self.journal.lost_reader(error)
        return len(text)

    def flush(self):
        with self.journal.lock:
            if self.journal.output.fd is None: return
            os.fsync(self.journal.output.fd)
            if not self.journal.disconnected:
                try: self.primary.flush()
                except (BrokenPipeError, OSError) as error: self.journal.lost_reader(error)


def install():
    spec_path = Path(os.environ['V16_3T_STREAMING_SPEC'])
    regular(spec_path)
    if not spec_path.is_relative_to(DATA_ROOT / 'provenance' / NAMESPACE / 'engineering'):
        raise ValueError('controller journal must be in charged runtime provenance')
    spec = json.loads(spec_path.read_text())
    if (spec.get('controller_owned_bounded_journal') is not True
            or spec.get('controller_journal_bound') != LOG_BOUND):
        raise ValueError('controller journal policy was not provisioned')
    journal = Journal(spec_path.parent / 'controller_journal.log')
    sys.stdout = JournalText(journal, sys.stdout)
    sys.stderr = JournalText(journal, sys.stderr)
    return journal
