"""Enter the configured real environment without importing historical route code."""
from pathlib import Path
import json, os, sys

if __name__=='__main__':
    cfg_path=Path(sys.argv[1]).resolve();c=json.loads(cfg_path.read_text());env=dict(os.environ)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','ARROW_NUM_THREADS'):
        env[k]='1'
    env['PYTHONDONTWRITEBYTECODE']='1';env['PYTHONNOUSERSITE']='1'
    env.pop('PYTHONPATH',None)
    library_root=c.get('cuda_library_root')
    if library_root:
        dirs=sorted(str(p) for p in Path(library_root).glob('*/lib') if p.is_dir())
        dirs+=sorted(str(p) for p in Path(library_root).glob('nvidia/*/lib') if p.is_dir())
        env['LD_LIBRARY_PATH']=':'.join(dirs+([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    work=Path(c['work_root']).resolve()
    for immutable in [Path(c['raw_wsi_root']).resolve(),Path(c['bundle_root']).resolve()]:
        if work==immutable or work.is_relative_to(immutable):raise ValueError('Work root overlaps immutable inputs')
    for name in ['audit','logs','locks','results','models','handoff']:(work/name).mkdir(parents=True,exist_ok=True)
    for k,rel in [('TMPDIR','cache/tmp'),('MPLCONFIGDIR','cache/matplotlib'),('XDG_CACHE_HOME','cache/xdg')]:
        p=work/rel;p.mkdir(parents=True,exist_ok=True);env[k]=str(p)
    python=c['runtime_python']
    os.execve(python,[python,str(Path(__file__).with_name('run_cross_cancer.py')),'--config',str(cfg_path),*sys.argv[2:]],env)
