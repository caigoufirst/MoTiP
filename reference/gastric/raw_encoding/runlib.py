import csv, datetime, hashlib, json, os
from pathlib import Path

RUN=Path(__file__).resolve().parents[1]
BASE=RUN.parent
PLAN=BASE/'paper_external_validation_EXT3_300_20261026'
EXT2=BASE/'paper_external_validation_EXT2_20261022_130041'
OPT=BASE/'motif_optimization_supplement_OPT1_run_20261021_231757'
ROUTE=Path('/data/yixuandai/project/routes/contextmotifsurv_v1_6')
LAUNCHER=ROUTE/'scripts/run_python_v16_3p.sh'
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text())
def js(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.pending')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def tsv(path,data,fields=None):
    fields=fields or list(data[0]);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(data)
def log(event,**kw):print(json.dumps(dict(at=now(),event=event,**kw),ensure_ascii=False),flush=True)
