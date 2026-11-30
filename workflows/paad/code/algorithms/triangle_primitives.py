from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
PAIRS=[(0,1),(0,2),(1,2)]

def canonical(states,edges):
    candidates=[];lookup={frozenset(e):v for e,v in zip(PAIRS,edges)}
    for ix in itertools.permutations(range(3)):
        ss=tuple(states[j] for j in ix);ee=tuple(lookup[frozenset((ix[a],ix[b]))] for a,b in PAIRS);candidates.append((ss,ee))
    ss,ee=min(candidates);return 'S'+'.S'.join(f'{s:02d}' for s in ss)+'|'+''.join({0:'0',1:'C',2:'P'}[v] for v in ee)

def helmert(k):
    h=np.zeros((k,k-1))
    for j in range(k-1):h[:j+1,j]=1/np.sqrt((j+1)*(j+2));h[j+1,j]=-(j+1)/np.sqrt((j+1)*(j+2))
    assert np.allclose(h.T@h,np.eye(k-1),atol=1e-14) and np.allclose(h.T@np.ones(k),0,atol=1e-14)
    return h

def encode_group(counts,D,gs):
    counts=np.asarray(counts,float);total=counts.sum(1);A=np.log1p(total/np.asarray(D));p=np.divide(counts,total[:,None],out=np.tile(gs['pi'],(len(counts),1)),where=total[:,None]>0);X=A[:,None]*((p-gs['pi'])@gs['H'])
    return A,p,X

def ledger_group(n0,n1,D,g,eff):
    A,p,X=encode_group(n0,D,g);Ap,pp,Xp=encode_group(n1,D,g);zero=n1.sum(1)==0;pp[zero]=p[zero]
    b0=eff['beta_A']+(p-eff['pi'])@eff['u'];b1=eff['beta_A']+(pp-eff['pi'])@eff['u'];amount=(Ap-A)*(b0+b1)/2;allocation=(Ap+A)*((pp-p)@eff['u'])/2
    return dict(A_before=A,A_after=Ap,p_before=p,p_after=pp,observed_fraction_after_defined=~zero,X_before=X,X_after=Xp,amount=amount,allocation=allocation,total=amount+allocation)
