"""Independent full-cohort paths; no historical module globals are changed."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[3]
RUN_ID = 'v16_tissue_motif_full_cohort_v1'
DATA = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_motif_full_cohort_v1')
MANIFEST, RESULT, LOG, PROVENANCE, SCRATCH = (DATA / p for p in ('manifests', 'results', 'logs', 'provenance', 'scratch'))
PANEL = ('TCGA-BR-7703', 'TCGA-CD-8524', 'TCGA-3M-AB47')
DICTIONARY = 'v16_2i_full_P356_seed011'
ASSIGNMENT = 'patch_to_frozen_seed11_prototype_probe_v1'
FLOOR = 50_000_000_000

def now():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def stamp(path):
    path = Path(path)
    st = path.stat()
    return {'path': str(path.resolve()), 'device': st.st_dev, 'inode': st.st_ino,
            'size': st.st_size, 'mtime_ns': st.st_mtime_ns}

def check_disk(extra=0):
    from .resources import disk_capacity
    return disk_capacity(extra)

def write_json(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(DATA):
        raise ValueError('new data must remain under the user output root: ' + str(path))
    check_disk()
    path.parent.mkdir(parents=True, exist_ok=True)
    def encode(v):
        if hasattr(v, 'item'): return v.item()
        if hasattr(v, 'tolist'): return v.tolist()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=encode) + '\n').encode()
    pending = path.with_name(path.name + '.pending')
    with pending.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def check_lock():
    value = read_json(MANIFEST / 'input_lock.json')
    for name, expected in value['sha256'].items():
        if digest(MANIFEST / name) != expected:
            raise ValueError('frozen tissue manifest changed: ' + name)
    return value
