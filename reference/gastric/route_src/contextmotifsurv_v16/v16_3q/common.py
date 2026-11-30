from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
NAMESPACE = 'v16_3q_region_point_motif_v1'
RESULT = ROOT/'results'/NAMESPACE
MANIFEST = ROOT/'manifests'/NAMESPACE
POINT_CONTRACT = 'region_nearest_area_centroid_D_pixel_v1'
GRAPH_CONTRACT = 'radius_224um_point_proximity_v1'

def now(): return datetime.now(timezone.utc).isoformat()
def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
def key(prefix,obj): return prefix+hashlib.sha256(canonical(obj).encode()).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read_json(path): return json.loads(Path(path).read_text())
def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n'); os.replace(tmp,path)
def table(path,rows,schema=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    pq.write_table(pa.Table.from_pylist(rows,schema=schema),tmp,compression='zstd'); os.replace(tmp,path)
def tasks(): return pd.read_csv(MANIFEST/'tasks_3.tsv',sep='\t',keep_default_na=False).to_dict('records')

def check_inputs():
    lock=read_json(MANIFEST/'input_lock.json')
    assert key('',{k:v for k,v in lock.items() if k!='binding_hash'})==lock['binding_hash']
    assert digest(ROOT/'manifests/v16_3o_fixed_baseline_motif_catalogue_v1/input_lock.json')==lock['O_input_lock_sha256']
    assert digest(MANIFEST/'tasks_3.tsv')==lock['Q_task_manifest_sha256']
    assert key('',read_json(MANIFEST/'config.json'))==lock['config_hash']
    for p,sha in lock['sha256'].items(): assert digest(p)==sha, ('input_changed',p)
    for p,expected in lock['packed_D_stat'].items():
        s=Path(p).stat()
        assert {'size':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}==expected, ('D_changed',p)
    return lock
