"""Reuse previously fully verified immutable source hashes across CPU workers.

Only payloads bound by the existing shared-source attestation are imported.
All recorded file identities (including ctime and resolved path) must still
match. Unattested files retain the original first-full-read digest behavior.
"""
from local_method.runtime import *
from shared_source_attestation import unchanged, verify_artifact
import verified_digest_cache

_known = {}
_imported = 0


def prime(proof):
    global _imported
    cache = verified_digest_cache._active
    if cache is None:
        raise ValueError('Validated digest cache must be installed first')
    if not proof.get('passed') or not proof.get('graph_payloads_full_checksum_verified_once'):
        raise ValueError('Complete prior source verification required')
    stamps = proof['source_stamps']
    if not unchanged(stamps):
        raise ValueError('Attested source changed before digest import')
    identity = object_sha(proof)
    if identity not in _known:
        payloads = []
        for a in proof['receipts'].values():
            verify_artifact(a)  # Small source receipts still receive full checks.
            r = read(a['path'])
            if not r.get('passed'):
                raise ValueError('Unpassed source receipt')
            payloads.extend(r['artifacts'])
        lookup = {s['path']: s for s in stamps}
        values = []
        for a in payloads:
            s = lookup.get(str(Path(a['path']).absolute()))
            if s is None or s['bytes'] != a['bytes']:
                raise ValueError('Source payload missing from verified metadata')
            values.append((s['resolved_path'], (s['device'], s['inode'], s['bytes'], s['mtime_ns'], s['ctime_ns']), a['sha256']))
        if not unchanged(stamps):
            raise ValueError('Source changed while reading attested receipts')
        _known[identity] = values
    with cache.lock:
        for path, expected, digest in _known[identity]:
            if cache.stamp(Path(path)) != expected:
                raise ValueError('Source changed during digest import')
            old = cache.entries.get(path)
            if old is not None and old[0] == expected and old[1] != digest:
                raise ValueError('Prior digest disagrees with source receipt')
            if old != (expected, digest):
                cache.entries[path] = (expected, digest)
                _imported += 1
            cache.entries.move_to_end(path)
        while len(cache.entries) > cache.max_entries:
            cache.entries.popitem(last=False)
    if not unchanged(stamps):
        raise ValueError('Source changed after digest import')
    return len(_known[identity])


def install_reporter(policy_path):
    cache = verified_digest_cache._active
    identity = artifact(policy_path)
    def report(metrics):
        atomic_json(WORK/'audit/digest_cache'/f'{os.getpid()}.json', dict(
            at=now(), pid=os.getpid(), policy=identity,
            first_access_full_SHA256=False,
            unattested_files_first_access_full_SHA256=True,
            source_digests_from_prior_complete_attestation=_imported,
            metadata_checked_on_every_reuse=True, **metrics))
    cache.reporter = report
    report(cache.metrics())
