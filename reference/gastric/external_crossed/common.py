"""Isolated external239 IO and frozen assets; no fitting or historical writes."""
import os,sys,ctypes
sys.dont_write_bytecode=True
if ctypes.CDLL(None,use_errno=True).prctl(41,1,0,0,0)!=0:raise RuntimeError('THP disable failed')
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]
BASE=RUN.parent;OUT=RUN/'results';SCRATCH=RUN/'datasets'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:os.environ[k]='1'
for k,v in {'TMPDIR':'cache/tmp','MPLCONFIGDIR':'cache/matplotlib','XDG_CACHE_HOME':'cache/xdg'}.items():os.environ[k]=str(RUN/v)
import json,pickle,hashlib,datetime,math,time,gzip,fcntl,sqlite3,itertools,shutil,resource,gc,traceback,csv
from collections import defaultdict,Counter
from functools import lru_cache
from types import SimpleNamespace
READS=set()
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if str(p).lower().endswith(('.svs','.kfb')):raise PermissionError('No WSI reads in ABL239')
        if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if not p.is_relative_to(RUN) and not str(p).startswith('/dev/'):raise PermissionError('Write outside RUN: '+str(p))
        elif str(p).startswith(('/data/','/data1/')) and not p.is_relative_to(RUN):READS.add(str(p))
    elif event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
        for p in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(p,(str,bytes,os.PathLike)):continue
            q=Path(os.fsdecode(p)).resolve()
            if event=='os.mkdir' and q.is_dir():continue
            if not q.is_relative_to(RUN):raise PermissionError('Mutation outside RUN: '+str(q))
    elif event=='sqlite3.connect' and '?mode=ro&immutable=1' not in str(args[0]):raise PermissionError('SQLite must be immutable')
sys.addaudithook(guard)
import numpy as np,pandas as pd
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from scipy.sparse import csr_matrix,coo_matrix
from scipy.sparse.csgraph import connected_components
CFG=json.loads((RUN/'protocol/GRAPH_VALIDATION_CONFIG.json').read_text());CFG['sources']['AP_kernel']=str(RUN/'code/native/graph_kernel.so')
PLAN=json.loads((RUN/'plan/CONFIG.json').read_text())
EXT3=Path(PLAN['source_EXT3']);EXT=EXT3/'external_runtime';EXT5=Path(PLAN['source_EXT5'])
PRIMARY=PLAN['model_identity'];PAIRS=[(0,1),(0,2),(1,2)]
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,set)):return [clean(v) for v in x]
    if isinstance(x,Path):return str(x)
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def js(p,x):
    p=Path(p);assert p.resolve().is_relative_to(RUN);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+f'.{os.getpid()}.pending');q.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def ah(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def track(p):return Path(p)
class FrozenObject:
    def fit(self,*a,**k):raise RuntimeError('Fitting forbidden')
    def predict(self,x):return np.asarray(x)@self.coef_
class FrozenUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('methods','stable_baseline','peak_experiment','area_experiment','__main__') or module.startswith(('contextmotifsurv','tissue_stage','tissue_area','sksurv.')):return FrozenObject
        return super().find_class(module,name)
def load(p):
    p=Path(p)
    with (gzip.open(p,'rb') if p.suffix=='.gz' else p.open('rb')) as f:return FrozenUnpickler(f).load()
def dump(p,x):
    p=Path(p);assert p.resolve().is_relative_to(RUN);p.parent.mkdir(parents=True,exist_ok=True)
    with (gzip.open(p,'wb',compresslevel=3) if p.suffix=='.gz' else p.open('wb')) as f:pickle.dump(x,f,protocol=5)
def frame(p,**kw):
    p=Path(p)
    if p.suffix=='.parquet':return pd.read_parquet(p,**kw)
    kw.setdefault('float_precision','round_trip');return pd.read_csv(p,sep='\t',**kw)
def rows(p):
    r=frame(p,keep_default_na=False,dtype={'patient_id':str}).to_dict('records')
    for x in r:
        if 'seed' in x:x['seed']=-1 if x['seed']=='' else int(x['seed'])
    return r
def table(p,x,columns=None):
    p=Path(p);assert p.resolve().is_relative_to(RUN);p.parent.mkdir(parents=True,exist_ok=True)
    d=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x,columns=columns)
    if p.suffix=='.parquet':d.to_parquet(p,index=False,compression='zstd')
    else:d.to_csv(p,sep='\t',index=False,na_rep='NA')
    return d
def save(name,x):return table(OUT/name,x)
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.asarray(b)>0)
def connect(p):return sqlite3.connect('file:'+str(p)+'?mode=ro&immutable=1',uri=True)
def say(event,**kw):print(json.dumps(clean(dict(at=now(),event=event,**kw)),ensure_ascii=False),flush=True)
def mem_available():return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
def resource_gate(stage,remaining,workers=2,peak=5*2**30):
    free=shutil.disk_usage(RUN).free;mem=mem_available();budget=min(int(.8*mem),mem-32*2**30)
    required=int(remaining*1.2)+20_000_000_000
    cap=read(RUN/'protocol/RESOURCE_USER_AMENDMENT.json')['maximum_case_workers'] if (RUN/'protocol/RESOURCE_USER_AMENDMENT.json').exists() else 8
    admitted=min(workers,cap,max(0,budget//int(peak*1.25)))
    r=dict(passed=free>=required and admitted>0,at=now(),free_bytes=free,expected_remaining_bytes=remaining,required_free_bytes=required,disk_reserve_bytes=20_000_000_000,available_RAM_bytes=mem,memory_budget_bytes=budget,memory_reserve_bytes=32*2**30,peak_bytes=peak,admitted_workers=admitted,numeric_threads=1,GPU=0)
    js(OUT/('RESOURCE_GATE_'+stage+'.json'),r);assert r['passed'],r;return r
def files(folder,exclude=()):return [dict(path=str(p.relative_to(folder)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(Path(folder).rglob('*')) if p.is_file() and str(p.relative_to(folder)) not in exclude and not p.name.endswith('.pending')]
def receipt(folder,**kw):js(Path(folder)/'COMPLETE.json',dict(passed=True,at=now(),**kw,artifacts=files(folder,('COMPLETE.json','INDEPENDENT_ACCEPTANCE.json'))))
def verify_receipt(folder):
    folder=Path(folder);r=read(folder/'COMPLETE.json');assert r['passed']
    for x in r['artifacts']:
        p=folder/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],p
    return r
CASES=rows(RUN/'plan/CASES.tsv');PATIENTS=[x['patient_id'] for x in CASES]
