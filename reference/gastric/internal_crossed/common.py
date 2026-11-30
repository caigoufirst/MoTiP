"""Isolated V1.21 runtime: immutable inputs and frozen parameter loading only."""
import os, sys
sys.dont_write_bytecode = True
import ctypes
if ctypes.CDLL(None,use_errno=True).prctl(41,1,0,0,0) != 0:
    raise RuntimeError('Could not disable transparent huge pages for this process')
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
BASE = Path('/data/yixuandai/pure_tissue_ecology_20261008')
SCRATCH = RUN / 'datasets'
OUT = RUN / 'results'
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:
    os.environ[name] = '1'
for name, rel in {'TMPDIR':'cache/tmp','MPLCONFIGDIR':'cache/matplotlib','XDG_CACHE_HOME':'cache/xdg'}.items():
    os.environ[name] = str(RUN / rel)
import json, pickle, hashlib, datetime, math, atexit, sqlite3, time, gzip, fcntl
from collections import defaultdict, Counter
from functools import lru_cache
import itertools
READS, WRITES, CLASSES = set(), set(), set()
MANIFEST = RUN / 'inputs_manifest.json'
def initial_manifest_inputs():
    with (RUN/'logs/manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        try:return json.loads(MANIFEST.read_text()).get('inputs', {}) if MANIFEST.exists() else {}
        finally:fcntl.flock(lock,fcntl.LOCK_UN)
INPUTS = initial_manifest_inputs()
def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0])).resolve()
        flags = args[2] if len(args)>2 and isinstance(args[2], int) else 0
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if not p.is_relative_to(RUN) and not p.is_relative_to(SCRATCH) and not str(p).startswith('/dev/'):
                raise PermissionError('Write outside isolated run: '+str(p))
            WRITES.add(str(p))
        elif not p.is_relative_to(RUN) and str(p).startswith(('/data1/yixuandai/', str(BASE), '/data/yixuandai/tissue_', '/data/yixuandai/project/routes/')):
            READS.add(str(p))
    elif event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
        for p in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(p,(str,bytes,os.PathLike)): continue
            q=Path(os.fsdecode(p)).resolve()
            if event=='os.mkdir' and q.is_dir(): continue
            if not q.is_relative_to(RUN) and not q.is_relative_to(SCRATCH): raise PermissionError('Mutation outside isolated run: '+str(q))
    elif event == 'sqlite3.connect' and '?mode=ro&immutable=1' not in str(args[0]):
        raise PermissionError('Only immutable read-only SQLite allowed')
sys.addaudithook(guard)
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components
CFG = json.loads((RUN/'protocol/GRAPH_VALIDATION_CONFIG.json').read_text())
CFG['sources']['AP_kernel'] = str(RUN/'code/native/graph_kernel.so')
PAIRS = [(0,1),(0,2),(1,2)]
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)): return [clean(v) for v in x]
    if isinstance(x,Path): return str(x)
    if hasattr(x,'tolist'): return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x): return None
    return x
def js(p,x): Path(p).write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def say(event,**kw): print(json.dumps(clean(dict(event=event,time=now(),**kw)),ensure_ascii=False),flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def track(p):
    p=Path(p).absolute()
    if not p.is_relative_to(SCRATCH) and not p.is_relative_to(RUN) and str(p) not in INPUTS:
        s=p.stat(); INPUTS[str(p)]=dict(size=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha(p))
    return p
def read(p): return json.loads(track(p).read_text())
class FrozenObject:
    """Attribute-only compatibility for legacy fitted classes. No runtime import."""
    def fit(self,*a,**kw): raise RuntimeError('All fitting forbidden in V1.21')
    def predict(self,x): return np.asarray(x)@self.coef_
class FrozenUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        CLASSES.add(module+'.'+name)
        if module in ('methods','stable_baseline','peak_experiment','area_experiment','__main__') or module.startswith(('contextmotifsurv','tissue_stage','tissue_area','sksurv.')):
            return FrozenObject
        return super().find_class(module,name)
def load(p):
    p=Path(p)
    if not p.exists() and p.is_relative_to(RUN) and Path(str(p)+'.gz').exists():p=Path(str(p)+'.gz')
    p=track(p)
    with (gzip.open(p,'rb') if p.suffix=='.gz' else p.open('rb')) as f:return FrozenUnpickler(f).load()
def dump(p,x):
    p=Path(p)
    if p.name in ['graph.pkl','g1_graph.pkl']:
        dest=Path(str(p)+'.gz');pending=Path(str(dest)+'.pending')
        with gzip.open(pending,'wb',compresslevel=3) as f:pickle.dump(x,f,protocol=5)
        pending.replace(dest)
        if p.exists():p.unlink()
    else:
        with p.open('wb') as f:pickle.dump(x,f,protocol=5)
def frame(p,**kw):
    p=track(p)
    if p.suffix=='.parquet':return pd.read_parquet(p,**kw)
    if p.is_relative_to(RUN):kw.setdefault('float_precision','round_trip')
    return pd.read_csv(p,sep='\t',**kw)
def save(name,x):
    df=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)
    p=OUT/name
    if p.suffix=='.parquet':df.to_parquet(p,index=False,compression='zstd')
    else:df.to_csv(p,sep='\t',index=False)
    return df
def div(a,b): return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.asarray(b)>0)
def connect(p):
    return sqlite3.connect('file:'+str(track(p))+'?mode=ro&immutable=1',uri=True)
def persist():
    for p in list(READS):
        if Path(p).is_file():track(p)
    with (RUN/'logs/manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if MANIFEST.exists():
            for p,r in json.loads(MANIFEST.read_text()).get('inputs',{}).items():
                if p in INPUTS:assert INPUTS[p]['sha256']==r['sha256'],('Input changed during execution',p)
                INPUTS.setdefault(p,r)
        pending=MANIFEST.with_name(MANIFEST.name+f'.{os.getpid()}.pending')
        js(pending,dict(updated_at=now(),inputs=INPUTS,historical_assets_read_only=True));pending.replace(MANIFEST)
        fcntl.flock(lock,fcntl.LOCK_UN)
    js(RUN/f'logs/runtime_{Path(sys.argv[0]).stem}_{os.getpid()}.json',dict(reads=sorted(READS),writes=sorted(WRITES),compatibility_classes=sorted(CLASSES)))
atexit.register(persist)
