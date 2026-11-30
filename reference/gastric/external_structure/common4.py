"""EXT4 isolated saved-input runtime. No image, graph, or fitting entrypoints."""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]
BASE=RUN.parent
SOURCE=BASE/'paper_external_validation_EXT3_300_run_20261026_010900'
EXT=SOURCE/'external_runtime'
PLAN=BASE/'paper_external_table_based_EXT5_20261026'
EXT4=BASE/'paper_external_CT_OS_EXT4_run_20261026_130827'
LAUNCHER=Path('/data/yixuandai/project/routes/contextmotifsurv_v1_6/scripts/run_python_v16_3p.sh')
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:os.environ[k]='1'
for k,v in {'TMPDIR':'cache/tmp','MPLCONFIGDIR':'cache/matplotlib','XDG_CACHE_HOME':'cache/xdg'}.items():
    (RUN/v).mkdir(parents=True,exist_ok=True);os.environ[k]=str(RUN/v)
import json,pickle,gzip,hashlib,datetime,math,time,itertools,fcntl,ast,platform,collections,copy
from collections import Counter,defaultdict
from functools import lru_cache
from types import SimpleNamespace
import numpy as np,pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,set)):return [clean(v) for v in x]
    if isinstance(x,Path):return str(x)
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def js(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    assert p.resolve().is_relative_to(RUN)
    q=p.with_name(p.name+f'.{os.getpid()}.pending');q.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def ah(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def frame(p,**kw):
    p=Path(p)
    if p.suffix=='.parquet':return pd.read_parquet(p,**kw)
    kw.setdefault('float_precision','round_trip');return pd.read_csv(p,sep='\t',**kw)
def rows(p):return frame(p,keep_default_na=False).to_dict('records')
def table(p,values,columns=None):
    p=Path(p);assert p.resolve().is_relative_to(RUN);p.parent.mkdir(parents=True,exist_ok=True)
    d=values if isinstance(values,pd.DataFrame) else pd.DataFrame(values,columns=columns)
    if p.suffix=='.parquet':d.to_parquet(p,index=False,compression='zstd')
    else:d.to_csv(p,sep='\t',index=False,na_rep='NA')
    return d
def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=np.asarray(b)>0)
class FrozenObject:
    def fit(self,*args,**kw):raise RuntimeError('Fitting forbidden in EXT4')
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
def event(kind,category,**kw):
    """Reserve every attempt before the call; scientific identities are unique."""
    path=RUN/'logs/FORWARD_EVENTS.jsonl'
    with (RUN/'locks/forward_accounting.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        history=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
        inherited=RUN/'locks/INHERITED_FORWARD_EVENTS.json'
        if inherited.exists():history=read(inherited)['events']+history
        if kind=='attempt':
            old=[h for h in history if h['kind']=='attempt' and h['category']==category]
            limit={'validation':48,'retry':48,'original_CT':600,'nonzero_CT':4866}[category]
            assert len(old)<limit,(category,'call cap')
            ident=kw['identity']
            if category in ['original_CT','nonzero_CT']:assert not any(h['identity']==ident for h in old),'duplicate science call'
            if category=='retry':assert not any(h['identity']==ident for h in old),'at most one retry per state'
        with path.open('a') as f:f.write(json.dumps(clean(dict(at=now(),kind=kind,category=category,**kw)))+'\n')
        fcntl.flock(lock,fcntl.LOCK_UN)
def stage(name,status,**kw):
    p=RUN/'BRANCH_STATUS.json';x=read(p) if p.exists() else dict(at=now(),stages={})
    x['at']=now();x['stages'][name]=dict(status=status,**kw);js(p,x);js(RUN/'checkpoints'/(name+'.json'),x['stages'][name])
def write_guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve();flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if str(p).lower().endswith(('.svs','.kfb')):raise PermissionError('EXT4 prohibits source image reads')
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND) and not p.is_relative_to(RUN) and not str(p).startswith('/dev/'):
            raise PermissionError('EXT4 write outside isolated run: '+str(p))
sys.addaudithook(write_guard)
