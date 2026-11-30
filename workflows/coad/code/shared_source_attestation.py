"""One complete source verification per slide, with metadata checks on reuse.

Never accepts a changed committed source. Receipts and every consumed source
payload are fingerprinted after full validation; reuse checks inode, size,
mtime_ns and ctime_ns. This is an execution cache, not a new scientific input.
"""
from pathlib import Path
import fcntl
from local_method.runtime import WORK, artifact, atomic_json, read, reusable, sha, now


def stamp(path):
    p = Path(path).absolute()
    resolved = p.resolve(strict=True)
    s = p.stat()
    if not p.is_file():
        raise ValueError('Source is not a regular file: ' + str(p))
    return dict(path=str(p), resolved_path=str(resolved), device=s.st_dev, inode=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def unchanged(stamps):
    try:
        return all(stamp(s['path']) == s for s in stamps)
    except (FileNotFoundError, OSError, ValueError):
        return False


def verify_artifact(a):
    p = Path(a['path'])
    if not p.is_file() or p.stat().st_size != a['bytes'] or sha(p) != a['sha256']:
        raise ValueError('Committed input checksum mismatch: ' + str(p))


def attested(row):
    from local_method import graph_build, reusable_geometry
    fid = row['file_id']
    out = WORK/'audit/shared_source_attestation_v1'/sha(__file__)/fid
    out.mkdir(parents=True, exist_ok=True)
    rp = out/'COMPLETE.json'
    identity = dict(file_id=fid, patient_id=row['patient_id'], slide_id=row['slide_id'],
                    producer=artifact(__file__))
    with (out/'run.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if rp.exists():
            r = read(rp)
            if not r.get('passed') or r['input'] != identity or not unchanged(r['source_stamps']):
                raise ValueError('Attested immutable source changed: ' + fid)
            return r
        roots = {k: WORK/'datasets'/k/fid for k in ('acquisition', 'features', 'support', 'patch_geometry_v2')}
        # Existing support/geometry guard includes the three documented replay
        # resolutions. It must be installed before this module is activated.
        before = []
        for root in roots.values():
            sr = read(root/'COMPLETE.json')
            before.extend([stamp(root/'COMPLETE.json'), *[stamp(a['path']) for a in sr['artifacts']]])
        for k in ('acquisition', 'features'):
            sr = read(roots[k]/'COMPLETE.json')
            if not reusable(roots[k]/'COMPLETE.json', sr['input']):
                raise ValueError('Invalid source ' + k + ':' + fid)
        if read(roots['acquisition']/'COMPLETE.json')['input']['file_id'] != fid:
            raise ValueError('Acquisition file identity differs')
        if read(roots['features']/'COMPLETE.json')['input']['acquisition_receipt_sha256'] != sha(roots['acquisition']/'COMPLETE.json'):
            raise ValueError('Feature acquisition identity differs')
        graph_build.prepare(row)
        actual = reusable_geometry.patch_pairs(row)
        if actual != roots['patch_geometry_v2']:
            raise ValueError('Unexpected geometry destination')
        if not unchanged(before):
            raise ValueError('Source changed during complete attestation: ' + fid)
        receipts = {k: artifact(v/'COMPLETE.json') for k, v in roots.items()}
        resolution = WORK/'audit/geometry_receipt_resolutions'/fid/'COMPLETE.json'
        if resolution.exists():
            rr = read(resolution)
            if not reusable(resolution, rr['input']):
                raise ValueError('Geometry replay resolution failed')
            before.extend([stamp(resolution), *[stamp(a['path']) for a in rr['artifacts']]])
        record = dict(passed=True, at=now(), input=identity, receipts=receipts,
                      source_stamps=before, graph_payloads_full_checksum_verified_once=True,
                      later_reuse_requires_all_source_stat_identities_unchanged=True)
        atomic_json(rp, record)
        return record
