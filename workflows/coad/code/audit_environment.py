#!/usr/bin/env python3
"""Actual interpreter and package inventory; no GPU context or model fitting."""
from local_method.runtime import *
import importlib
import importlib.metadata
import platform
import subprocess
import sys


def main():
    expected={'numpy':'2.4.6','pandas':'3.0.5','scipy':'1.17.1','scikit-learn':'1.9.0',
              'scikit-survival':'0.28.0','pyarrow':'25.0.1','shapely':'2.1.2',
              'Pillow':'12.3.0','openslide-python':'1.4.7','openslide-bin':'4.0.1.2'}
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    checks=[]
    for name,version in expected.items():
        actual=importlib.metadata.version(name)
        checks.append(dict(package=name,expected=version,actual=actual,passed=actual==version))
    imports={}
    for name in ['numpy','pandas','scipy','sklearn','sksurv','pyarrow','shapely','PIL','openslide','mpmath']:
        mod=importlib.import_module(name);imports[name]=str(Path(mod.__file__).resolve())
    import openslide
    compiler=subprocess.run(['g++','--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    result=dict(at=now(),passed=all(c['passed'] for c in checks),python=sys.version,interpreter=sys.executable,
        prefix=sys.prefix,platform=platform.platform(),machine=platform.machine(),packages=versions,checks=checks,
        imported_modules=imports,native_openslide_version=openslide.__library_version__,CXX=compiler,
        numeric_lock_sha256=sha(WORK/'env/numeric.lock.txt'),full_environment_lock_sha256=sha(WORK/'env/local_training/uv.lock'),
        scope='actual_numeric_environment',GPU_context_created=False,formal_encoder_environment_verified=False)
    atomic_json(WORK/'audit/NUMERIC_ENVIRONMENT.json',result)
    print(json.dumps(dict(passed=result['passed'],packages=len(versions),python=sys.version.split()[0])))
    if not result['passed']:raise RuntimeError('Installed package does not match lock')


if __name__=='__main__':main()
