"""Isolated V1.24 runtime; no historical runtime is imported."""
import os, sys
sys.dont_write_bytecode = True
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
if (RUN/'cache/deps').is_dir():sys.path.insert(0,str(RUN/'cache/deps'))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[key] = '1'
for key, val in {'TMPDIR':'cache','MPLCONFIGDIR':'cache/matplotlib','XDG_CACHE_HOME':'cache/xdg'}.items():
    os.environ[key] = str(RUN / val)
import json, csv, hashlib, datetime, math, time, shutil, resource
OUT, INP = RUN/'results', RUN/'inputs'
READS=set()
def guard(event, args):
    if event == 'open' and isinstance(args[0], (str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve()
        flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if not p.is_relative_to(RUN) and not str(p).startswith('/dev/'):
                raise PermissionError('V1.24 write outside run: '+str(p))
        elif str(p).startswith(('/data/','/data1/')) and not p.is_relative_to(RUN): READS.add(str(p))
    elif event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
        for p in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(p,(str,bytes,os.PathLike)):continue
            p=Path(os.fsdecode(p)).resolve()
            if event=='os.mkdir' and p.is_dir():continue
            if not p.is_relative_to(RUN):raise PermissionError('V1.24 mutation outside run: '+str(p))
sys.addaudithook(guard)
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)
CFG=json.loads((RUN/'protocol/CONFIG.json').read_text())
FAMILIES=['abundance','low_order','structure','mixed','null']
FACTORS=['A','L','T']
METHODS=['M-ID','W-ID','R-edge','L-edge']
SIGMAS=np.array(CFG['noise']['sigma_grid'])
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def canon(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def digest(v):return hashlib.sha256(canon(v).encode()).hexdigest()
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple,set)):return [clean(x) for x in v]
    if isinstance(v,Path):return str(v)
    if hasattr(v,'tolist'):return clean(v.tolist())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def js(p,v):Path(p).write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def table(p,**kw):
    p=Path(p)
    return pd.read_parquet(p,**kw) if p.suffix=='.parquet' else pd.read_csv(p,sep='\t',float_precision='round_trip',**kw)
def save(name,rows):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    p=OUT/name
    if p.suffix=='.parquet':d.to_parquet(p,index=False,compression='zstd')
    else:d.to_csv(p,sep='\t',index=False)
    return d
def log(event,**kw):print(canon(clean(dict(at=now(),event=event,**kw))),flush=True)
def finish(stage,**kw):
    js(OUT/(stage+'_COMPLETE.json'),dict(at=now(),passed=True,**kw))
    js(RUN/'logs'/(stage+'_READS.json'),sorted(READS))
    log(stage+'_COMPLETE',**kw)
def check_locks():
    effective=dict(read(OUT/'CODE_LOCK.json')['files'])
    if (OUT/'CODE_AMENDMENTS.json').is_file():
        amendment=read(OUT/'CODE_AMENDMENTS.json')
        assert amendment['base_CODE_LOCK_sha256']==sha(OUT/'CODE_LOCK.json')
        for row in amendment['changes']:
            assert effective[row['file']]==row['before_sha256']
            effective[row['file']]=row['after_sha256']
        for row in amendment.get('added_files',[]):
            assert row['file'] not in effective;effective[row['file']]=row['sha256']
    for p,h in effective.items():assert sha(RUN/p)==h,('code_changed',p)
    for p,h in read(OUT/'S1_COMPLETE.json')['locks'].items():assert sha(RUN/p)==h,('design_changed',p)
def teachers():
    t=table(INP/'historical/TEACHERS.tsv',keep_default_na=False)
    return t, .01*t[['bA','bL','bT']].to_numpy(float),t.family.to_numpy(str)
def family_weights(families):
    return np.array([1/(5*np.sum(families==f)) for f in families])
def trap_weights():
    x=np.log10(SIGMAS[1:]);dx=np.diff(x);w=np.zeros(len(x));w[:-1]+=dx/2;w[1:]+=dx/2
    return w/(x[-1]-x[0])

