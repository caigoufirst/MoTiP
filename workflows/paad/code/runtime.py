from pathlib import Path
import importlib,importlib.metadata as metadata,json,os,platform,subprocess,sys,xml.etree.ElementTree as ET
from common import write,now,sha,room

def available_gpus():
    xml=subprocess.run(['nvidia-smi','-q','-x'],check=True,capture_output=True,text=True,timeout=20).stdout
    result=[]
    for gpu in ET.fromstring(xml).findall('gpu'):
        node=gpu.find('processes');visible=node is not None and (node.text or '').strip().lower() in ('','none','no running processes found')
        pids=[int(x.findtext('pid')) for x in node.findall('process_info')] if visible else None
        util=gpu.findtext('utilization/gpu_util') or ''
        result.append(dict(uuid=gpu.findtext('uuid'),name=gpu.findtext('product_name'),pids=pids,
            utilization=util,free=visible and not pids and util.strip()=='0 %'))
    return result

def enter_cpu(workers):
    allowed=sorted(os.sched_getaffinity(0));workers=min(workers,len(allowed))
    if workers<1 or workers>32:raise ValueError('CPU worker limit')
    os.sched_setaffinity(0,set(allowed[:workers]));return allowed[:workers]

def environment_lock(c):
    packages=['numpy','pandas','scipy','scikit-learn','scikit-survival','pyarrow','shapely','matplotlib','torch','torchvision','timm','openslide-python','Pillow','psutil','h5py','numba','networkx','threadpoolctl']
    versions={};failures={};imports={}
    modules={'scikit-learn':'sklearn','scikit-survival':'sksurv','openslide-python':'openslide','Pillow':'PIL'}
    for p in packages:
        try:
            versions[p]=metadata.version(p);m=importlib.import_module(modules.get(p,p));imports[p]=m.__file__
        except Exception as e:failures[p]=repr(e)
    from threadpoolctl import threadpool_info
    result=dict(at=now(),python=sys.version,executable=sys.executable,platform=platform.platform(),
        packages=versions,import_paths=imports,import_failures=failures,library_threads=threadpool_info(),
        sys_path=sys.path,resources=room(c),ready=not failures)
    try:result['gpu_observations']=available_gpus()
    except Exception as e:result['gpu_probe_error']=repr(e)
    if 'torch' in sys.modules:
        torch=sys.modules['torch'];result['torch_cuda_version']=torch.version.cuda
        result['cuda_available']=torch.cuda.is_available()
    write(Path(c['work_root'])/'environment/ACTUAL_ENVIRONMENT.json',result)
    (Path(c['work_root'])/'environment/requirements-actual.txt').write_text(''.join(f'{p}=={v}\n' for p,v in versions.items()))
    return result

def cuda(c):
    observations=available_gpus();free=[x for x in observations if x['free']]
    if not free:raise RuntimeError('CHECKPOINT: no currently idle GPU')
    uuid=free[0]['uuid'];os.environ['CUDA_VISIBLE_DEVICES']=uuid
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in configured environment')
    torch.cuda.set_device(0);probe=torch.empty(1,device='cuda');torch.cuda.synchronize();del probe
    current=next(x for x in available_gpus() if x['uuid']==uuid)
    if current['pids'] is None or set(current['pids'])!={os.getpid()}:
        raise RuntimeError('GPU allocation changed; refusing to share another task GPU')
    write(Path(c['work_root'])/'audit/PILOT_GPU_ADMISSION.json',dict(at=now(),before=observations,selected=uuid,after=current,maximum_authorized=c['protocol']['resources']['max_gpu_workers'],used=1))
    return torch.device('cuda:0'),uuid
