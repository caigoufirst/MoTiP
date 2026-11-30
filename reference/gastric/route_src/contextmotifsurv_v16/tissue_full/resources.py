"""Independent sixteen-worker task, per latest user resource amendment.

Cell's unchanged allocator chooses lowest free CPUs for at most 48 actors;
all fixed actors are in 0..47. Tissue cwd is outside that route and uses
socket-one CPUs 64..79, coordinator 80. No cell lock, signal or ledger write.
"""
from contextlib import contextmanager
from pathlib import Path
import ctypes,fcntl,json,os,resource,sys,time
from . import common as c
CELL_ROOT=Path('/data01/yixuandai/project/routes/contextmotifsurv_v1_6')
CELL_NS='v16_3t_development_cell_graphs_2tb_v1'
CELL_MANIFEST=CELL_ROOT/'manifests'/CELL_NS
THREADS=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
         'NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','ARROW_NUM_THREADS')
POOL=None
LEASE=None

def _available():
    roots=(CELL_ROOT,Path('/data/yixuandai/contextmotifsurv_v16_3t_overflow'),c.ROOT)
    device=c.DATA.stat().st_dev
    if any(p.stat().st_dev==device for p in roots): raise RuntimeError('output device separation changed')
    st=os.statvfs(c.DATA)
    if st.f_flag & os.ST_RDONLY: raise OSError('output filesystem read-only')
    primary=os.statvfs(CELL_ROOT)
    if primary.f_bavail*primary.f_frsize<c.FLOOR: raise OSError('cell primary below 50GB floor')
    return {'device':device,'available_bytes':st.f_bavail*st.f_frsize,'floor_bytes':c.FLOOR,
        'cell_devices':sorted({p.stat().st_dev for p in roots}),'separate_devices':True,
        'project_quota_bytes':None,'project_usage_measured':False}

@contextmanager
def _ledger():
    with (c.MANIFEST/'write_budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=c.MANIFEST/'write_credits.json'
        data=c.read_json(path) if path.exists() else {'schema':'finite_actual_device_write_credits_v1','reservations':{}}
        yield data,path
        fcntl.flock(lock,fcntl.LOCK_UN)

def _save_ledger(data,path):
    pending=path.with_suffix('.pending')
    with pending.open('w',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(pending,path)

def disk_capacity(extra=0):
    value=_available()
    with _ledger() as (data,path): reserved=sum(r['bytes'] for r in data['reservations'].values())
    if value['available_bytes']<c.FLOOR+reserved+extra:
        raise OSError('actual free space minus finite live writer credits below floor')
    if LEASE is not None:
        written=int(Path('/proc/self/io').read_text().split('write_bytes:')[1].split()[0])
        if written-LEASE['start_write_bytes']>LEASE['bytes']: raise OSError('finite stage write credit exhausted')
    # Bounded checkpoint checks protect host RAM; no monitoring thread/process.
    import psutil
    rss_limit=(2 if os.environ.get('TISSUE_WORKER_CPU') else 4)*1024**3
    if psutil.Process().memory_info().rss>rss_limit: raise MemoryError('tissue checkpoint RSS budget exceeded')
    value['reserved_bytes']=reserved
    return value

@contextmanager
def write_credit(label,maximum_bytes):
    import psutil
    global LEASE
    if LEASE is not None: raise RuntimeError('nested tissue credit')
    p=psutil.Process(); key=str(p.pid)
    prior=int(Path('/proc/self/io').read_text().split('write_bytes:')[1].split()[0])
    lease={'label':label,'bytes':int(maximum_bytes),'start_write_bytes':prior,
           'pid':p.pid,'create_time':p.create_time(),'UTC':c.now()}
    with _ledger() as (data,path):
        for k,r in list(data['reservations'].items()):
            try: alive=psutil.Process(r['pid']).create_time()==r['create_time']
            except psutil.NoSuchProcess: alive=False
            if not alive: data['reservations'].pop(k)
        if key in data['reservations']: raise RuntimeError('credit already held by process')
        reserved=sum(r['bytes'] for r in data['reservations'].values())
        if _available()['available_bytes']<c.FLOOR+reserved+maximum_bytes:
            raise OSError('insufficient actual capacity for finite concurrent writer credit')
        data['reservations'][key]=lease; _save_ledger(data,path)
    LEASE=lease
    try:
        yield
        disk_capacity()
    finally:
        LEASE=None
        with _ledger() as (data,path):
            current=data['reservations'].get(key)
            if current and current['create_time']==p.create_time(): data['reservations'].pop(key)
            _save_ledger(data,path)

def scientific_init():
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(41,1,0,0,0) or libc.prctl(42,0,0,0,0)!=1: raise RuntimeError('THP disable failed')
    import pyarrow as pa
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1)

def bootstrap():
    import psutil
    global POOL
    from .pool import CPUS,FixedPool
    if os.readlink('/proc/self/ns/pid')!='pid:[4026531836]': raise RuntimeError('host PID namespace required')
    if sys.version_info[:3]!=(3,11,4) or sys.flags.utf8_mode!=1: raise RuntimeError('frozen UTF8 Python required')
    if Path.cwd()!=c.DATA or os.sched_getaffinity(0)!={80}: raise RuntimeError('independent cwd and CPU80 required')
    if Path.cwd().is_relative_to(c.ROOT): raise RuntimeError('tissue must not enter cell route counter')
    if any(os.environ.get(k)!='1' for k in THREADS) or os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('CPU-only single-library-thread environment required')
    p=psutil.Process()
    if p.name()!='python' or p.cmdline()!=['python']: raise RuntimeError('parameterless python required')
    current=c.read_json(CELL_ROOT/'results'/CELL_NS/'controller_checkpoint.json')
    ctrl=psutil.Process(current['pid'])
    if ctrl.create_time()!=current['create_time']: raise RuntimeError('cell identity changed')
    spec_path=Path(ctrl.environ()['V16_3T_STREAMING_SPEC']); spec=c.read_json(spec_path)
    if spec['versioned_entry']!='scripts/v16_3t_group_publish_run.py' or spec['maximum_task_python_processes']!=48:
        raise RuntimeError('cell allocator changed; re-prove CPU separation')
    hashes=spec['source_sha256']
    if any(c.digest(c.ROOT/name)!=expected for name,expected in hashes.items()): raise RuntimeError('cell source binding changed')
    ledger=c.read_json(CELL_MANIFEST/'storage_budget.json')
    if ledger['multi_root_storage_policy']['capacity_policy']!='v16_3t_actual_filesystem_capacity_only.1':
        raise RuntimeError('capacity policy changed')
    observed=[]
    for process in psutil.process_iter():
        try:
            if process.uids().real==os.getuid() and 'python' in process.name().lower() and Path(process.cwd()).is_relative_to(c.ROOT):
                affinity=process.cpu_affinity()
                if len(affinity)!=1 or affinity[0] not in range(48): raise RuntimeError('cell actor outside proven low 48 CPUs')
                observed.append({'pid':process.pid,'create_time':process.create_time(),'affinity':affinity})
        except psutil.NoSuchProcess: pass
    if not {ctrl.pid,ctrl.ppid()}.issubset({r['pid'] for r in observed}): raise RuntimeError('cell runtime not live')
    if psutil.virtual_memory().available<96*1024**3: raise RuntimeError('insufficient RAM headroom')
    storage=disk_capacity(17*16*1024**3)
    POOL=FixedPool(); POOL.release(); limits=scientific_init()
    c.write_json(c.PROVENANCE/'admission'/(str(time.time_ns())+'.json'),{
        'UTC':c.now(),'status':'admitted','pid':p.pid,'create_time':p.create_time(),
        'policy':'user_amendment_independent_16_workers_no_combined_48_limit',
        'workers':POOL.identities,'coordinator_CPU':80,'tissue_python_slots':17,'worker_count':16,
        'shared_total_limit':None,'cell_original_limit_unchanged':48,'cell_processes':observed,
        'cell':{k:current[k] for k in ('status','pid','create_time','current_wsi','UTC')},
        'cell_runtime_spec':str(spec_path),'cell_bound_source_count_verified':len(hashes),
        'CPU_proof':'unchanged lowest-free allocator; 48 cell actors with fixed actors in 0..47; tissue uses 64..80 on socket1',
        'cell_counter_excludes_tissue_cwd':str(c.DATA),'storage':storage,
        'cell_locks_acquired':False,'cell_ledger_written':False,'cell_sources_changed':False,'signals_to_cell':False})
    return limits

def runtime_snapshot(label):
    import psutil
    from threadpoolctl import threadpool_info
    p=psutil.Process(); cpu=int(os.environ.get('TISSUE_WORKER_CPU','80'))
    if any(os.sched_getaffinity(t.id)!={cpu} for t in p.threads()): raise RuntimeError('thread affinity escaped')
    libraries=threadpool_info()
    if any(r['num_threads']!=1 for r in libraries): raise RuntimeError('scientific library threads changed')
    if os.environ.get('TISSUE_WORKER_CPU') and p.children(): raise RuntimeError('worker spawned child')
    c.write_json(c.PROVENANCE/'runtime_samples'/(str(time.time_ns())+'.json'),{
        'UTC':c.now(),'label':label,'pid':p.pid,'create_time':p.create_time(),'CPU':cpu,
        'self_threads':p.num_threads(),'all_threads_single_core':True,'scientific_libraries':libraries,
        'RSS_bytes':p.memory_info().rss,'virtual_memory_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
        'storage':disk_capacity(),'continuous_monitor':False})

def usage():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return {'cpu_seconds':r.ru_utime+r.ru_stime,'peak_rss_bytes':r.ru_maxrss*1024}
