"""V1.23 isolated runtime. No historical experiment modules are imported."""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:
    os.environ[k]='1'
for k,v in {'TMPDIR':'cache','MPLCONFIGDIR':'cache/matplotlib','XDG_CACHE_HOME':'cache/xdg'}.items():
    os.environ[k]=str(RUN/v)
import json,csv,hashlib,datetime,math,time,shutil,sqlite3,itertools,resource,ast
from collections import defaultdict,Counter
OUT=RUN/'results'
OLD=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333')
CFG=json.loads((RUN/'protocol/CONFIG.json').read_text())
READS=set()
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve(); flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if not p.is_relative_to(RUN) and not str(p).startswith('/dev/'):
                raise PermissionError('V1.23 write outside isolated run: '+str(p))
        elif str(p).startswith(('/data/','/data1/')) and not p.is_relative_to(RUN):READS.add(str(p))
    elif event in ['os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link']:
        for p in args[:2] if event in ['os.rename','os.symlink','os.link'] else args[:1]:
            if not isinstance(p,(str,bytes,os.PathLike)):continue
            q=Path(os.fsdecode(p)).resolve()
            if event=='os.mkdir' and q.is_dir():continue
            if not q.is_relative_to(RUN):raise PermissionError('V1.23 mutation outside run: '+str(q))
    elif event=='sqlite3.connect' and '?mode=ro&immutable=1' not in str(args[0]):
        raise PermissionError('SQLite must be immutable read only')
sys.addaudithook(guard)
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def ah(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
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
def save(n,rows,**kw):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows);p=OUT/n
    if p.suffix=='.parquet':d.to_parquet(p,index=False,compression='zstd',**kw)
    else:d.to_csv(p,sep='\t',index=False,**kw)
    return d
def log(event,**kw):print(json.dumps(clean(dict(event=event,at=now(),**kw)),ensure_ascii=False),flush=True)
def stable(*s):return hashlib.sha256('|'.join(map(str,s)).encode()).hexdigest()
def check_locks(stage='R1'):
    lock=read(OUT/'CODE_LOCK.json')
    effective=dict(lock['scientific_files'])
    if (OUT/'CODE_AMENDMENTS.json').exists():
        amendment=read(OUT/'CODE_AMENDMENTS.json');assert amendment['base_CODE_LOCK_sha256']==sha(OUT/'CODE_LOCK.json')
        for r in amendment['changes']:
            assert effective[r['file']]==r['before_sha256'];effective[r['file']]=r['after_sha256']
    for n,h in effective.items():assert sha(RUN/'code'/n)==h,('unregistered code change after lock',n)
    if stage!='R1':
        for n,h in read(OUT/'R1_COMPLETE.json')['locks'].items():assert sha(OUT/n)==h,('design lock changed',n)
def record_reads(stage):
    js(RUN/'logs'/(stage+'_reads.json'),sorted(READS))
TYPES=['PCP','PCC','PPP','0CP','0CC','0PP']
NUMERIC={'PCP':2323216,'PCC':2323215,'PPP':2323219,'0CP':2323198,'0CC':2323197,'0PP':2323201}
FAMILIES=['abundance','low_order','structure','mixed','null']
SEEDS=CFG['seeds']
GEOM=['log_area_min','log_area_max','C_degree_min','C_degree_max','P_degree_min','P_degree_max','U_degree_min','U_degree_max','minimum_boundary_gap_um']
COMP=[f'neighbor_mean_native_S{s:02d}' for s in range(20)]+[f'neighbor_absdiff_native_S{s:02d}' for s in range(20)]
COVARS=GEOM+COMP

