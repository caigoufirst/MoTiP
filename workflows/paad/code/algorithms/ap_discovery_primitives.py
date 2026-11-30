from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
from itertools import combinations,permutations
def weights(sites,multiplicity=None):
    sites=np.asarray(sites);count=np.ones(len(sites)) if multiplicity is None else np.asarray(multiplicity,float)
    den={s:count[sites==s].sum() for s in set(sites)};w=np.array([count[i]/np.sqrt(den[s]) if den[s]>0 else 0. for i,s in enumerate(sites)]);return w/w.sum()

def decode(key):
    key=int(key);n=key>>60;eb=n*(n-1);color=(key&((1<<60)-1))>>eb;edge=key&((1<<eb)-1)
    s=np.array([(color>>(5*(n-i-1)))&31 for i in range(n)],int);r=np.zeros((n,n),int)
    for a,b in reversed(list(combinations(range(n),2))):r[a,b]=r[b,a]=edge&3;edge>>=2
    assert 4<=n<=6 and np.all(s<20) and np.all(r<3)
    assert all(s[a]!=s[b] for a,b in combinations(range(n),2) if r[a,b]==1)
    return s,r

def inventory(key):
    s,r=decode(key);out=[]
    for a,b in combinations(range(len(s)),2):
        if r[a,b]:
            lo,hi=sorted([int(s[a]),int(s[b])]);out.append(2000000+(lo*20+hi)*27+int(r[a,b]))
    for ids in combinations(range(len(s)),3):
        if sum(bool(r[a,b]) for a,b in combinations(ids,2))<2:continue
        out.append(2300000+min((int(s[a])*400+int(s[b])*20+int(s[c]))*27+int(r[a,b])*9+int(r[a,c])*3+int(r[b,c]) for a,b,c in permutations(ids)))
    return sorted(out)

def select_pattern_ids(keys,metadata,windows,nwindows,sites,counts):
    """Ranking within the supplied TRAINING rows only; counts encode bootstrap multiplicity."""
    count=np.asarray(counts,float);active=count>0;threshold=max(10,int(np.ceil(.1*active.sum())))
    supp=np.asarray((windows[active]>0).sum(axis=0)).ravel()
    ids=np.flatnonzero((supp>=threshold)&((metadata&255)>=3))
    if not len(ids):return np.array([],int),np.zeros(len(keys)),supp
    source_support=np.zeros(len(ids),int)
    for s in np.unique(sites[active]):source_support+=np.asarray((windows[(sites==s)&active][:,ids]>0).sum(axis=0)).ravel()>0
    ids=ids[source_support>=3]
    rate=np.zeros(len(keys));w=weights(sites,count)/nwindows
    rate[ids]=np.asarray(w@windows[:,ids]).ravel()
    selected=[]
    for n in (4,5,6):
        ii=ids[(keys[ids]>>np.uint64(60))==n];order=np.lexsort((keys[ii],-supp[ii],-rate[ii]));selected.extend(ii[order[:20]])
    return np.asarray(selected,int),rate,supp
