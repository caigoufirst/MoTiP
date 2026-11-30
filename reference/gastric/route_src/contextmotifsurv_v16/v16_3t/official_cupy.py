"""The pinned upstream CuPy class, unchanged, without starting Ray services.

Only the upstream class AST is compiled. Its method bodies, constants, label
remapping and imported numerical helpers are unmodified. Owned single-core
processes provide the bounded asynchronous actor lifecycle instead of Ray.
"""
import ast
from functools import lru_cache
import hashlib
import importlib.metadata
from pathlib import Path

POLICY = 'official_cellvit_cupy_batch4_two_cohorts_v1'
UPSTREAM_REVISION = '463c5c44bfdebfbe3943597eaa84daf3f5e26a5f'
UPSTREAM_FILES = {
    'cellvit/inference/postprocessing_cupy.py': 'cb22dec43fa8588b71a891e872460d127c074f8178bed867763ec731ed63a57f',
    'cellvit/utils/tools.py': 'c0fff00c4a1c257191a97181ecbb915ef93f383fb969354527d5c3a14bbb906a',
    'cellvit/training/utils/metrics.py': '99a44100bdbba7d4d746db1f83cc74c3b2d6e1f70aa5ca319a027ba90a276272',
}
CUPY_POOL_BOUND = 1 << 30


def upstream_binding():
    from ..v16_3p.cells import SOURCE
    for name, expected in UPSTREAM_FILES.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError('official CuPy source changed: ' + name)
    package = importlib.metadata.distribution('cupy-cuda12x')
    metadata = Path(package._path) / 'METADATA'
    if package.version != '14.2.0':
        raise ValueError('the tested CuPy 14.2.0 runtime is required')
    runtime_files = ('cupy/__init__.py', 'cupy/_core/core.cpython-311-x86_64-linux-gnu.so',
                     'cupy/_core/_kernel.cpython-311-x86_64-linux-gnu.so')
    runtime_sha256 = {name: hashlib.sha256(Path(package.locate_file(name)).read_bytes()).hexdigest()
                     for name in runtime_files}
    return {'policy': POLICY, 'source_revision': UPSTREAM_REVISION,
            'source_root': str(SOURCE), 'official_source_sha256': UPSTREAM_FILES,
            'cupy_version': package.version, 'cupy_distribution': str(package._path),
            'cupy_metadata_sha256': hashlib.sha256(metadata.read_bytes()).hexdigest(),
            'cupy_runtime_sha256': runtime_sha256,
            'cupy_memory_pool_bound': CUPY_POOL_BOUND,
            'official_class_method_bodies_unchanged': True,
            'scheduler': 'owned_single_core_asynchronous_processes', 'ray_services_started': False}


@lru_cache(maxsize=1)
def postprocessor_class():
    import sys
    from typing import List, Tuple, Union, Any
    import cupy as cp
    import cv2
    import numpy as np
    import torch
    from torch import nn
    from cupyx.scipy.ndimage import label
    from einops import rearrange
    from scipy.ndimage import binary_fill_holes
    from skimage.segmentation import watershed
    binding = upstream_binding()
    source = Path(binding['source_root'])
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from cellvit.utils.tools import get_bounding_box, remove_small_objects_cp
    from cellvit.training.utils.metrics import remap_label
    path = source / 'cellvit/inference/postprocessing_cupy.py'
    parsed = ast.parse(path.read_bytes(), filename=str(path))
    nodes = [node for node in parsed.body if isinstance(node, ast.ClassDef)
             and node.name == 'DetectionCellPostProcessorCupy']
    if len(nodes) != 1 or nodes[0].decorator_list:
        raise ValueError('one undecorated upstream CuPy class required')
    # WSI annotations are metadata only; this class never reads WSI properties.
    scope = dict(List=List, Tuple=Tuple, Union=Union, WSI=Any, WSIMetadata=Any,
                 cp=cp, cv2=cv2, np=np, torch=torch, nn=nn, label=label,
                 rearrange=rearrange, binary_fill_holes=binary_fill_holes,
                 watershed=watershed, get_bounding_box=get_bounding_box,
                 remove_small_objects_cp=remove_small_objects_cp, remap_label=remap_label)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['DetectionCellPostProcessorCupy']


def create_postprocessor():
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=CUPY_POOL_BOUND)
    return postprocessor_class()(wsi=None, nr_types=6, resolution=0.25,
                                 classifier=None, binary=False, gt=False)
