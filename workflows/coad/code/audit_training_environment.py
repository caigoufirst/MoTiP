#!/usr/bin/env python3
"""Installed training lock and CPU-only frozen UNI2-h synthetic replay."""
from local_method.runtime import *
single_threads()
import importlib.metadata
import re
import sys
import time


def main():
    started=time.monotonic();room()
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
    pins=dict(re.findall(r'^([A-Za-z0-9_-]+)==([^ \n;]+)',(WORK/'env/local_training.lock.txt').read_text(),re.M))
    checks=[]
    try:
        for name,version in pins.items():
            actual=importlib.metadata.version(name);checks.append(dict(package=name,expected=version,actual=actual,passed=actual==version))
        if not all(c['passed'] for c in checks):raise RuntimeError('Training environment version lock mismatch')
        import numpy as np
        import torch,torchvision,timm
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        from local_method.image_core import build_uni2,infer_rgb_batch
        checkpoint=BUNDLE/CONFIG['encoder_checkpoint']
        if sha(checkpoint)!=read(WORK/'locks/ACQUISITION_LOCK.json')['encoder_sha256']:raise RuntimeError('Encoder checkpoint identity changed')
        model=build_uni2(checkpoint,torch.device('cpu'))
        rgb=np.random.RandomState(20261030).randint(20,240,(2,224,224,3),dtype=np.uint8)
        one=infer_rgb_batch(model,list(rgb),torch.device('cpu'));two=infer_rgb_batch(model,list(rgb.copy()),torch.device('cpu'))
        error=float(abs(one-two).max());passed=np.allclose(one,two,atol=1e-12,rtol=1e-12)
        if not passed:raise AssertionError('CPU frozen UNI independent forward replay differs')
        result=dict(passed=True,at=now(),checks=checks,python=sys.version,interpreter=sys.executable,
            torch=torch.__version__,torchvision=torchvision.__version__,timm=timm.__version__,cuda_build=torch.version.cuda,
            encoder_checkpoint_sha256=sha(checkpoint),strict_checkpoint_load=True,synthetic_forward_shape=list(one.shape),
            synthetic_input_sha256=array_sha(rgb),synthetic_output_sha256=array_sha(one),max_repeat_error=error,
            CPU_only=True,CUDA_context_created=False,GPU_numerical_validation_complete=False,
            full_environment_lock_sha256=sha(WORK/'env/local_training/uv.lock'),code_sha256=sha(__file__),
            elapsed_seconds=time.monotonic()-started,scope='installed environment and CPU synthetic encoder, not three-patient GPU pilot')
    except Exception as ex:
        atomic_json(WORK/'audit/TRAINING_ENVIRONMENT.json',dict(passed=False,at=now(),checks=checks,error=repr(ex)));raise
    atomic_json(WORK/'audit/TRAINING_ENVIRONMENT.json',result);log('training_environment_and_CPU_encoder_passed',seconds=result['elapsed_seconds'])


if __name__=='__main__':main()
