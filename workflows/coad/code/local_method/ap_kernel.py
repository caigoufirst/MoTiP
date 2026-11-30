"""Locally compiled reference connected induced 4/5/6-node integer kernel."""
import ctypes
import math
from pathlib import Path
import numpy as np


class APKernal:
    def __init__(self):
        self.lib=ctypes.CDLL(str(Path(__file__).with_name('native')/'graph_kernel.so'))
        self.ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        self.bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        self.up=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
        self.hp=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS')
        self.lib.enumerate_graph.argtypes=[ctypes.c_int,self.ip,self.bp,self.bp,self.up,self.up,self.hp,self.hp]
        self.lib.enumerate_graph.restype=ctypes.c_int

    def enumerate(self,states,rr):
        n=len(states)
        if n<4:return np.empty(0,np.uint64),np.empty(0,np.uint64)
        if n>16:raise ValueError('Original AP window maximum of 16 parents exceeded')
        cap=sum(math.comb(n,k) for k in [4,5,6] if n>=k)
        keys=np.empty(cap,np.uint64);masks=np.empty(cap,np.uint64)
        aa=np.empty(cap,np.uint16);mm=np.empty(cap,np.uint16)
        num=self.lib.enumerate_graph(n,np.ascontiguousarray(states,np.int32),np.ascontiguousarray(rr,np.uint8),np.zeros(n,np.uint8),keys,masks,aa,mm)
        if not 0<=num<=cap:raise AssertionError('Native enumeration output capacity')
        return keys[:num].copy(),masks[:num].copy()
