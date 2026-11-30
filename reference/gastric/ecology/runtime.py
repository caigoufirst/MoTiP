"""Independent pure-tissue run: output routing, legacy scientific imports, receipts."""
import os, sys
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import json, hashlib, pickle, time, ctypes, shutil
ROOT = Path('/data/yixuandai/pure_tissue_ecology_20261008')
DATA_ROOT = Path('/data1/yixuandai/pure_tissue_ecology_20261008')
OLD = Path('/data/yixuandai/tissue_peak_followup_20261005')
TISSUE = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_motif_full_cohort_v1')
PROJECT = Path('/data/yixuandai/project/routes/contextmotifsurv_v1_6')

def pin(core):
    os.sched_setaffinity(0, {int(core)})
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)

def clean(v):
    if isinstance(v, dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    if isinstance(v, Path): return str(v)
    if hasattr(v, 'tolist'): return clean(v.tolist())
    if isinstance(v,float) and not __import__('math').isfinite(v): return None
    return v

def writable(p):
    p = Path(p).resolve()
    assert p.is_relative_to(ROOT) or p.is_relative_to(DATA_ROOT), str(p)
    return p

def write(path, value):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.pending.'+str(os.getpid()))
    tmp.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,p)

def dump(path, value):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.pending.'+str(os.getpid()))
    with tmp.open('wb') as h:pickle.dump(value,h,protocol=5)
    os.replace(tmp,p)

def read(p): return json.loads(Path(p).read_text())
def undump(p):
    with Path(p).open('rb') as h:return pickle.load(h)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def identity(p):
    p=Path(p);s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev)
def seed_for(*parts, seed=20261008):
    return int.from_bytes(hashlib.sha256(json.dumps(clean([seed,*parts]),sort_keys=True).encode()).digest()[:4],'little')
def scope_key(tr,seed=None,kind=None):
    return hashlib.sha256(json.dumps(clean([list(tr),seed,kind]),sort_keys=True).encode()).hexdigest()[:24]

def protect():
    """Block accidental historical writes and disallowed image data at runtime."""
    denied=('cell_tissue_context_density','uni_cellvit_patch_fusion','contextmotifsurv_v16_3t','/CellViT/')
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(args[0]))
            if any(s in str(p) for s in denied): raise PermissionError('Excluded image asset: '+str(p))
            flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
            if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                resolved=p.resolve()
                if not any(resolved.is_relative_to(q) for q in (ROOT,DATA_ROOT,Path('/tmp'),Path('/dev'))):
                    raise PermissionError('Historical/out-of-run write prohibited: '+str(p))
        if event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink'):
            paths=args[:2] if event=='os.rename' else args[:1]
            for p in paths:
                if isinstance(p,(str,bytes,os.PathLike)):
                    r=Path(os.fsdecode(p)).resolve()
                    if not any(r.is_relative_to(q) for q in (ROOT,DATA_ROOT,Path('/tmp'))):
                        # mkdir(exist_ok=True) may probe an existing ancestor.
                        if event=='os.mkdir' and r.is_dir():continue
                        raise PermissionError('Historical filesystem mutation prohibited: '+str(r))
    sys.addaudithook(audit)

def legacy():
    sys.path.insert(0,str(OLD))
    import followup
    return followup

def room():
    import psutil
    assert shutil.disk_usage(DATA_ROOT).free>50*1024**3, '50 GiB actual disk reserve'
    assert psutil.virtual_memory().available>20*1024**3, '20 GiB host memory reserve'

