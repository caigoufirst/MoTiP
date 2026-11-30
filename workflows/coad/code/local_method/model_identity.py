"""Stable numerical model identity, independent of pickle alias memoization."""
from .runtime import object_sha,array_sha
import numpy as np


def semantic(value):
    if isinstance(value,np.ndarray):
        return dict(type='ndarray',dtype=value.dtype.descr if value.dtype.names else value.dtype.str,shape=value.shape,
                    contents=semantic(value.tolist()) if value.dtype.hasobject else array_sha(value))
    if isinstance(value,np.generic):return semantic(value.item())
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):return dict(type='float',hex=value.hex())
    if isinstance(value,(list,tuple)):return dict(type=type(value).__name__,items=[semantic(x) for x in value])
    if isinstance(value,dict):
        return dict(type='dict',items=sorted([[semantic(k),semantic(v)] for k,v in value.items()],key=lambda pair:object_sha(pair[0])))
    if hasattr(value,'__dict__'):
        return dict(type=type(value).__module__+'.'+type(value).__qualname__,attributes=semantic(vars(value)))
    raise TypeError('Unregistered fitted model value: '+str(type(value)))


def fingerprint(model):return object_sha(semantic(model))
