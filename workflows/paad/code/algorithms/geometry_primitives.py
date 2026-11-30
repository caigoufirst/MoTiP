from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
def rectangles_by_region(labels, box):
    """Lossless horizontal runs, vertically coalesced only when identical."""
    x0,y0,x1,y1=map(int,box)
    out=defaultdict(list); active={}
    for y,row in enumerate(labels):
        cuts=np.flatnonzero(np.r_[True,row[1:]!=row[:-1],True])
        current={}
        for a,b in zip(cuts[:-1],cuts[1:]):
            rid=int(row[a])
            if rid<0: continue
            key=(rid,int(a),int(b))
            current[key]=active.pop(key,(x0+int(a),y0+y,x0+int(b),y0+y))[0:3]+(y0+y+1,)
        for (rid,_,_),rect in active.items(): out[rid].append(rect)
        active=current
    for (rid,_,_),rect in active.items(): out[rid].append(rect)
    return {r:np.asarray(v,dtype=np.int64) for r,v in out.items()}


def contact_segments(labels,box):
    """Only shared unit edges strictly inside window; coalesce identical pair runs."""
    x0,y0,_,_=box; result=defaultdict(list)
    for vertical in (True,False):
        a,b=(labels[:,:-1],labels[:,1:]) if vertical else (labels[:-1,:],labels[1:,:])
        hit=(a>=0)&(b>=0)&(a!=b)
        yy,xx=np.nonzero(hit)
        if not len(yy): continue
        lo=np.minimum(a[yy,xx],b[yy,xx]); hi=np.maximum(a[yy,xx],b[yy,xx])
        fixed=xx+1 if vertical else yy+1
        along=yy if vertical else xx
        order=np.lexsort((along,fixed,hi,lo))
        lo,hi,fixed,along=lo[order],hi[order],fixed[order],along[order]
        starts=np.flatnonzero(np.r_[True,(lo[1:]!=lo[:-1])|(hi[1:]!=hi[:-1])|(fixed[1:]!=fixed[:-1])|(along[1:]!=along[:-1]+1)])
        stops=np.r_[starts[1:],len(lo)]
        for u,v in zip(starts,stops):
            f=int(fixed[u]); s=int(along[u]); e=int(along[v-1])+1
            seg=[x0+f,y0+s,x0+f,y0+e] if vertical else [x0+s,y0+f,x0+e,y0+f]
            result[(int(lo[u]),int(hi[u]))].append(seg)
    return result


def rect_witness(a,b):
    """Lexicographically least (ax,ay,bx,by) closest endpoints of rectangles."""
    aa=[]; bb=[]; continuum=False
    for low,high in ((0,2),(1,3)):
        if a[high]<b[low]: aa.append(int(a[high])); bb.append(int(b[low]))
        elif b[high]<a[low]: aa.append(int(a[low])); bb.append(int(b[high]))
        else:
            k=max(int(a[low]),int(b[low])); aa.append(k); bb.append(k)
            continuum |= min(a[high],b[high])>k
    w=tuple(aa+bb)
    return (w[0]-w[2])**2+(w[1]-w[3])**2,w,continuum
