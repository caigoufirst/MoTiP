"""Cache full SHA256 reads while the exact local file identity is unchanged.

This execution-only adapter does not change scientific code, numerical cache
keys, array values, fitted methods, or completed outputs. The first access to
each identity uses the original full-file SHA256 implementation. Every reuse
checks device, inode, size, nanosecond mtime, and nanosecond ctime. Replacement,
modification, deletion, or a changed symlink target cannot reuse that digest.
"""
from collections import OrderedDict
from pathlib import Path
import os
import threading
import time


class VerifiedDigestCache:
    def __init__(self, original, max_entries=50000, reporter=None):
        self.original = original
        self.max_entries = int(max_entries)
        self.entries = OrderedDict()
        self.lock = threading.RLock()
        self.reporter = reporter
        self.last_report = 0.
        self.hits = self.misses = self.bytes_read = self.bytes_avoided = 0

    @staticmethod
    def stamp(path):
        s = path.stat()
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

    def metrics(self):
        return dict(hits=self.hits, full_hashes=self.misses,
                    bytes_fully_hashed=self.bytes_read,
                    repeat_read_bytes_avoided=self.bytes_avoided,
                    entries=len(self.entries), max_entries=self.max_entries)

    def __call__(self, path):
        p = Path(path).resolve(strict=True)
        key = str(p)
        with self.lock:
            for _ in range(3):
                before = self.stamp(p)
                old = self.entries.get(key)
                if old is not None and old[0] == before:
                    self.entries.move_to_end(key)
                    self.hits += 1
                    self.bytes_avoided += before[2]
                    result = old[1]
                    break
                result = self.original(p)
                self.misses += 1
                self.bytes_read += before[2]
                after = self.stamp(p)
                if before != after:
                    self.entries.pop(key, None)
                    continue
                self.entries[key] = (after, result)
                self.entries.move_to_end(key)
                while len(self.entries) > self.max_entries:
                    self.entries.popitem(last=False)
                break
            else:
                raise OSError('File changed repeatedly during SHA256 verification: ' + key)
            now = time.monotonic()
            if self.reporter is not None and now - self.last_report >= 60:
                self.reporter(self.metrics())
                self.last_report = now
            return result


_active = None


def activate(policy_path):
    global _active
    if _active is not None:
        return _active
    from local_method import runtime
    policy = runtime.read(policy_path)
    if policy.get('frozen') is not True or policy.get('numerical_changes') is not False:
        raise ValueError('Frozen execution-only digest cache policy required')
    for a in policy['adapter_files'] + [policy['validation']]:
        if Path(a['path']).stat().st_size != a['bytes'] or runtime.sha(a['path']) != a['sha256']:
            raise ValueError('Digest cache adapter/validation identity mismatch')
    if not runtime.read(policy['validation']['path']).get('passed'):
        raise ValueError('Digest cache validation did not pass')
    lock_path = runtime.WORK/'locks/ANALYSIS_LOCK.json'
    if runtime.sha(lock_path) != policy['analysis_lock']['sha256']:
        raise ValueError('Original sealed analysis lock changed')
    identity = runtime.artifact(policy_path)

    def report(metrics):
        runtime.atomic_json(runtime.WORK/'audit/digest_cache'/f'{os.getpid()}.json',
                            dict(at=runtime.now(), pid=os.getpid(), policy=identity,
                                 first_access_full_SHA256=True,
                                 metadata_checked_on_every_reuse=True, **metrics))

    _active = VerifiedDigestCache(runtime.sha, policy['max_entries_per_process'], report)
    runtime.sha = _active
    report(_active.metrics())
    return _active
