"""Local paths, resource limits, content receipts and atomic artifact writes."""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

# Release adapter: configure paths explicitly instead of using the original host.
WORK = Path(os.environ.get('MOTIP_COAD_WORK_ROOT', Path(__file__).resolve().parents[2])).resolve()
_config_path = os.environ.get('MOTIP_COAD_CONFIG')
if not _config_path:
    raise RuntimeError('Set MOTIP_COAD_CONFIG to a configured COAD.json; see docs/REPRODUCING.md')
CONFIG = json.loads(Path(_config_path).read_text())
BUNDLE = Path(CONFIG['bundle_root']).resolve()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def clean(v):
    if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    if isinstance(v, Path): return str(v)
    if hasattr(v, 'tolist'): return clean(v.tolist())
    if isinstance(v,float) and not math.isfinite(v): return None
    return v


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def object_sha(v):
    return hashlib.sha256(json.dumps(clean(v),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def array_sha(a):
    import numpy as np
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def writable(p):
    p=Path(p).resolve()
    if not p.is_relative_to(WORK) and not p.is_relative_to(Path(CONFIG['output_root'])):
        raise PermissionError('Artifact outside authorized new run: '+str(p))
    return p


def atomic_json(path, value):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.pending')
    with tmp.open('w') as f:
        json.dump(clean(value),f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def read(path): return json.loads(Path(path).read_text())


def artifact(path):
    p=Path(path)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))


def reusable(path, identity):
    p=Path(path)
    if not p.exists():return False
    r=read(p)
    return r.get('passed') is True and r.get('input')==clean(identity) and all(
        Path(a['path']).is_file() and Path(a['path']).stat().st_size==a['bytes'] and sha(a['path'])==a['sha256'] for a in r['artifacts'])


class ResourceCheckpoint(RuntimeError):
    """Retryable capacity wait, never a model-selection score."""


def room():
    import psutil
    free=shutil.disk_usage(WORK).free
    ram=psutil.virtual_memory().available
    if free<50*1024**3 or ram<32*1024**3:
        raise ResourceCheckpoint('Resource checkpoint: disk/RAM reserve reached')
    return dict(free_disk_bytes=free,available_ram_bytes=ram)


def single_threads():
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','ARROW_NUM_THREADS'):
        os.environ[name]='1'


def log(event,**kw):
    print(json.dumps(clean(dict(at=now(),event=event,**kw)),ensure_ascii=False),flush=True)
