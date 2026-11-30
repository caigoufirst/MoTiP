"""S takeover: independently bind actual resolved runtime to every P commit."""
import hashlib
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path
from .runtime import ROOT, MANIFEST, PROVENANCE, write_json, now


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identify():
    from .cells import SOURCE
    packages = {}
    for name in ('torch', 'torchvision', 'numpy', 'scipy', 'numba', 'llvmlite',
                 'pandas', 'pyarrow', 'cv2', 'openslide', 'shapely', 'PIL',
                 'timm', 'skimage', 'einops'):
        module = importlib.import_module(name)
        path = str(Path(module.__file__).resolve())
        packages[name] = {'version': str(getattr(module, '__version__', 'unknown')),
                          'path': path, 'entry_sha256': digest(path)}
    import torch
    cuda_distributions = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get('Name', '')
        if (name.startswith('nvidia-') or name == 'triton') and name not in cuda_distributions:
            cuda_distributions[name] = {'version': dist.version,
                                        'distribution_path': str(dist._path),
                                        'metadata_sha256': digest(Path(dist._path)/'METADATA')}
    files = [ROOT/'src/contextmotifsurv_v16/v16_3p'/name for name in
             ('cells.py', 'cpu_postprocess.py', 'runtime_identity.py', 'dispatch.py', 'runtime.py')]
    files += sorted((SOURCE/'cellvit/models/cell_segmentation').glob('*.py'))
    files += sorted((SOURCE/'cellvit/models/utils').glob('*.py'))
    files += [ROOT/'scripts/run_python_v16_3p.sh', SOURCE/'cellvit/utils/tools.py', SOURCE/'cellvit/models/base/vision_transformer.py']
    files = [p for p in files if p.exists()]
    binaries = [Path(torch._C.__file__), Path(torch.__file__).parent/'lib/libtorch_cuda.so']
    binary_identity = {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns, 'sha256': digest(p)} for p in binaries}
    payload = {'schema': 'P_actual_runtime_v1', 'python': sys.version,
               'executable': sys.executable, 'packages': packages,
               'torch_cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
               'cuda_distributions': cuda_distributions, 'binary_identity': binary_identity,
               'implementation_sha256': {str(p): digest(p) for p in files},
               'scientific_config_sha256': digest(MANIFEST/'inference_config.json')}
    value = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'runtime_id': value, 'payload': payload}


def freeze():
    value = identify()
    path = PROVENANCE/'runtimes'/f"{value['runtime_id']}.json"
    if not path.exists():
        write_json(path, {**value, 'UTC': now()})
    write_json(MANIFEST/'runtime.json', {**value, 'runtime_record': str(path), 'UTC': now()})
    return value['runtime_id']


def require_runtime():
    frozen = json.loads((MANIFEST/'runtime.json').read_text())
    actual = identify()
    assert actual['runtime_id'] == frozen['runtime_id'], ('runtime_changed', actual, frozen)
    return actual['runtime_id']
