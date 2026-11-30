"""Exact integer run union; same rectangles and order as the Python sweep."""
from pathlib import Path
import ctypes,fcntl,os,subprocess
import numpy as np
from common import read,write,sha,receipt_valid

_LIBRARY=None
_LOADED_PATH=None

def configure(c):
    global _LIBRARY,_LOADED_PATH
    source=Path(__file__).parent/'algorithms/native/union_runs.cpp'
    folder=Path(c['work_root'])/'environment/native';folder.mkdir(parents=True,exist_ok=True)
    library=folder/'union_runs.so';receipt=folder/'UNION_BUILD.json'
    inputs=dict(source_sha256=sha(source),compiler=subprocess.run(['g++','--version'],check=True,capture_output=True,text=True).stdout,
                flags=['-O3','-std=c++17','-shared','-fPIC'])
    with (folder/'union_runs.build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not receipt_valid(receipt,inputs):
            temporary=folder/f'union_runs.{os.getpid()}.pending.so'
            try:
                subprocess.run(['g++',*inputs['flags'],str(source),'-o',str(temporary)],check=True)
                ctypes.CDLL(str(temporary));temporary.replace(library)
                write(receipt,dict(passed=True,inputs=inputs,artifacts={library.name:sha(library)}))
            finally:
                if temporary.exists():temporary.unlink()
    if _LOADED_PATH!=str(library):
        _LIBRARY=ctypes.CDLL(str(library));pointer=ctypes.POINTER(ctypes.c_int64)
        _LIBRARY.union_runs.argtypes=[pointer,ctypes.c_int64,ctypes.POINTER(pointer)]
        _LIBRARY.union_runs.restype=ctypes.c_int64
        _LIBRARY.free_union_runs.argtypes=[pointer];_LIBRARY.free_union_runs.restype=None
        _LOADED_PATH=str(library)
    return read(receipt)

def coalesced_union_rectangles(parts):
    assert _LIBRARY is not None,'Run graphs.native(config) before building graphs'
    parts=list(parts)
    if not parts:return np.empty((0,4),np.int64)
    data=np.ascontiguousarray(np.concatenate([np.asarray(part,dtype=np.int64) for part in parts]))
    assert data.ndim==2 and data.shape[1]==4
    pointer_type=ctypes.POINTER(ctypes.c_int64);pointer=pointer_type()
    size=_LIBRARY.union_runs(data.ctypes.data_as(pointer_type),len(data),ctypes.byref(pointer))
    if size<0:raise RuntimeError(f'Exact run union failed: {size}')
    try:
        return np.ctypeslib.as_array(pointer,shape=(int(size)*4,)).reshape(-1,4).copy() if size else np.empty((0,4),np.int64)
    finally:_LIBRARY.free_union_runs(pointer)
