"""SM1 isolated analysis runtime. No historical runtime imports or model fitting."""
import os, sys
from pathlib import Path
sys.dont_write_bytecode=True
RUN=Path(__file__).resolve().parents[1]
BASE=RUN.parent
OUT=RUN/'results'
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:
    os.environ[key]='1'
for key,part in [('TMPDIR','tmp'),('MPLCONFIGDIR','mpl'),('XDG_CACHE_HOME','xdg')]:
    p=RUN/'cache'/part;p.mkdir(exist_ok=True);os.environ[key]=str(p)
import json,pickle,gzip,hashlib,datetime,math,time,itertools,atexit,sqlite3,fcntl
from collections import Counter,defaultdict
from functools import lru_cache
READS=set();WRITES=set();INPUTS={};BUSY=False
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def track(p):
    global BUSY
    p=Path(p).resolve()
    if not p.is_relative_to(RUN) and str(p) not in INPUTS:
        BUSY=True
        try:
            s=p.stat();INPUTS[str(p)]={'size':s.st_size,'mtime_ns':s.st_mtime_ns,'sha256':sha(p)}
        finally:BUSY=False
    return p
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if not p.is_relative_to(RUN) and not str(p).startswith('/dev/'):raise PermissionError('SM1 write outside run: '+str(p))
            WRITES.add(str(p))
        elif not BUSY and p.is_file() and not p.is_relative_to(RUN) and str(p).startswith(('/data/yixuandai/pure_tissue','/data1/yixuandai/','/data/yixuandai/tissue_','/data/yixuandai/project/routes/')):
            if any(x.startswith('paper_internal_strengthening_') for x in p.parts):raise PermissionError('Excluded source: '+str(p))
            READS.add(str(p));track(p)
    elif event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
        for q in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(q,(str,bytes,os.PathLike)):continue
            p=Path(os.fsdecode(q)).resolve()
            if event=='os.mkdir' and p.is_dir():continue
            if not p.is_relative_to(RUN):raise PermissionError('SM1 mutation outside run: '+str(p))
    elif event=='sqlite3.connect' and 'mode=ro' not in str(args[0]):raise PermissionError('Read-only SQLite required')
sys.addaudithook(guard)
import numpy as np,pandas as pd
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import connected_components
CFG=json.loads((RUN/'CONFIG.json').read_text())
OPT=Path(CFG['source_roots']['OPT']);V113=Path(CFG['source_roots']['V113'])
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,set)):return [clean(v) for v in x]
    if isinstance(x,Path):return str(x)
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def js(p,x):Path(p).write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(track(p).read_text())
class FrozenObject:
    def fit(self,*a,**k):raise RuntimeError('All fitting prohibited')
    def predict(self,*a,**k):raise RuntimeError('Use gated, budgeted forward only')
class FrozenUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('methods','stable_baseline','peak_experiment','area_experiment','__main__') or module.startswith(('contextmotifsurv','tissue_stage','tissue_area','sksurv.')):return FrozenObject
        return super().find_class(module,name)
def load(p):
    p=track(p)
    with (gzip.open(p,'rb') if str(p).endswith('.gz') else p.open('rb')) as f:return FrozenUnpickler(f).load()
def dump(p,x):
    with (gzip.open(p,'wb') if str(p).endswith('.gz') else open(p,'wb')) as f:pickle.dump(x,f,protocol=5)
def frame(p,**kw):
    p=track(p)
    if p.suffix=='.parquet':return pd.read_parquet(p,**kw)
    kw.setdefault('float_precision','round_trip')
    return pd.read_csv(p,sep='\t',**kw)
def save(p,x):
    p=Path(p);p=p if p.is_absolute() else OUT/p;df=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)
    if p.suffix=='.parquet':df.to_parquet(p,index=False,compression='zstd')
    else:df.to_csv(p,sep='\t',index=False,na_rep='NA')
    return df
def say(event,**kw):print(json.dumps(clean(dict(event=event,time=now(),**kw)),ensure_ascii=False),flush=True)
def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.asarray(b)>0)
def ah(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def persist():
    js(RUN/'audit'/('inputs_'+str(os.getpid())+'.json'),INPUTS)
    js(RUN/'audit'/('runtime_'+str(os.getpid())+'.json'),dict(script=sys.argv,reads=sorted(READS),writes=sorted(WRITES),write_guard=True))
atexit.register(persist)
