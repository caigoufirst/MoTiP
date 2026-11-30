import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys, json, time, ctypes, hashlib, traceback, multiprocessing as mp, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=Path('/data/yixuandai/tissue_peak_optimization_20261004')
sys.path.insert(0,str(OLD))
import peak_experiment as e
from peak_experiment import np,pd
write,read,dump,undump,sha=e.write,e.read,e.dump,e.undump,e.sha
PEAK={'T':'T_PEAK_GROUP','CT':'CT_WEAK_LOCAL_ON'}
REF=e.REF
LAMBDAS=[10.,1.,.1]
VARIANTS={'r500':(500.,0.,0.),'r1000':(1000.,0.,0.),'xm':(500.,-56.,0.),'xp':(500.,56.,0.),
          'ym':(500.,0.,-56.),'yp':(500.,0.,56.),'rm':(444.,0.,0.),'rp':(556.,0.,0.)}
PERTURB=['xm','xp','ym','yp','rm','rp']

def pin(core):
    os.sched_setaffinity(0,{core});ctypes.CDLL(None).prctl(41,1,0,0,0)

def data():
    return e.load_data()

def registration():
    p=ROOT/'protocol/registration.json'
    if p.exists():return read(p)
    d=data()
    r=dict(UTC=e.original.now(),authorization='好的，进行这三批的优化',plan_sha256=sha(ROOT/'PLAN.md'),
        splits=d.splits,peaks=PEAK,retained=REF,spatial_variants=VARIANTS,lambda_values=LAMBDAS,
        patients=d.patients.index.tolist(),events=int(d.y['event'].sum()),author_assets_used=False,
        formal_adoption=False,strict_validation=False,
        inherited_sources={str(p):sha(p) for p in sorted(e.SRC.glob('*.py'))},
        peak_source_sha256=sha(OLD/'peak_experiment.py'),density_source_sha256=sha(Path(e.density.__file__)),
        old_registration_sha256=sha(OLD/'protocol/registration.json'),
        old_predictions_sha256=sha(OLD/'results/OOF_predictions.parquet'))
    write(p,r);return r

def verify_registration():
    r=read(ROOT/'protocol/registration.json')
    assert r['plan_sha256']==sha(ROOT/'PLAN.md')
    assert r['old_predictions_sha256']==sha(OLD/'results/OOF_predictions.parquet')
    for p,h in r['inherited_sources'].items():assert sha(p)==h,p
    assert r['peak_source_sha256']==sha(OLD/'peak_experiment.py')
    assert r['density_source_sha256']==sha(Path(e.density.__file__))
