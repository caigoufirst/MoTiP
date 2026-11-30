"""Execution-only ordered decode prefetch for untouched engineering QC cases.

The serial driver's body and all frozen read/QC functions are retained. One
OpenSlide handle per thread; returned records remain in canonical grid order.
"""
from runlib import *
import concurrent.futures as cf, threading, inspect
import engineering_pixel_qc as serial

def acquisition_results(original,path,h,nr,nc):
    import openslide
    local=threading.local();handles=[];guard=threading.Lock()
    class PerThreadSlide:
        def read_region(self,*args,**kw):
            if not hasattr(local,'slide'):
                local.slide=openslide.OpenSlide(str(path))
                with guard:handles.append(local.slide)
            return local.slide.read_region(*args,**kw)
    original._WORKER_SLIDE=PerThreadSlide()
    tasks=((index,*divmod(index,nc),float(h['mpp_x']),float(h['mpp_y']),tuple(h['dimensions_level0'])) for index in range(nr*nc))
    try:
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            yield from pool.map(original._acquisition_task,tasks)
    finally:
        for handle in handles:handle.close()

def one(patient,cpus):
    os.sched_setaffinity(0,set(cpus))
    source=inspect.getsource(serial.one)
    old="for index in range(nr*nc):\n            rr,cc=divmod(index,nc);d=original._acquisition_task((index,rr,cc,float(h['mpp_x']),float(h['mpp_y']),tuple(h['dimensions_level0'])))"
    new="for index,d in enumerate(acquisition_results(original,p,h,nr,nc)):\n            rr,cc=divmod(index,nc)"
    assert source.count(old)==1
    namespace=dict(serial.__dict__,acquisition_results=acquisition_results)
    root=RUN/'datasets/engineering_pixel_QC'/patient;root.mkdir(parents=True,exist_ok=True)
    js(root/'EXECUTION_PREFETCH.json',dict(at=now(),cpus=cpus,decode_threads=4,numeric_threads=1,canonical_order_retained=True,frozen_functions_changed=False,driver_source_sha256=sha(Path(serial.__file__)),prefetch_source_sha256=sha(__file__)))
    exec(compile(source.replace(old,new),str(__file__),'exec'),namespace)
    return namespace['one'](patient)
