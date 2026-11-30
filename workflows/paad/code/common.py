"""Configuration, atomic artifacts and runtime resource checks for either cohort."""
from pathlib import Path
import csv, datetime, hashlib, json, math, os, shutil

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def clean(x):
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.pending')
    with tmp.open('w') as f:
        json.dump(clean(obj),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def tsv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);rows=list(rows)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_name(path.name+'.pending')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

def config(path):
    c=read(path);c['protocol']=read(c['shared_protocol'])
    raw=Path(c['raw_wsi_root']).resolve();bundle=Path(c['bundle_root']).resolve()
    for key in ('work_root','output_root'):
        root=Path(c[key]).resolve()
        if root==raw or root.is_relative_to(raw) or root==bundle or root.is_relative_to(bundle):
            raise ValueError(f'Output root overlaps immutable inputs: {key}')
    return c

def room(c,reserve_extra=0):
    import psutil
    p=c['protocol']['resources'];available=psutil.virtual_memory().available
    if available < p['minimum_available_ram_gib']*2**30:raise RuntimeError('CHECKPOINT: RAM reserve')
    result={}
    for name in ('work_root','output_root'):
        path=Path(c[name])
        while not path.exists():path=path.parent
        free=shutil.disk_usage(path).free;result[name]=free
        if free < p['minimum_free_disk_gib']*2**30+reserve_extra:raise RuntimeError(f'CHECKPOINT: disk reserve {name}')
    return dict(available_ram=available,free_disk=result)

def log(event,**kw):
    print(json.dumps(clean({'at':now(),'event':event,**kw}),ensure_ascii=False),flush=True)

def receipt_valid(path,inputs):
    path=Path(path)
    if not path.exists():return False
    r=read(path)
    return r.get('passed') is True and r.get('inputs')==inputs and all(
        (path.parent/name).is_file() and sha(path.parent/name)==digest for name,digest in r.get('artifacts',{}).items())
