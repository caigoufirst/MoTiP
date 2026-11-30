from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from .cox_primitives import standardizer

def pca_fit(raw,tr,groups,rank,state,screen=None,offset=None,data=None):
    tr=np.asarray(tr);good,mu,sd=standardizer(raw[tr]);a=(raw[:,good]-mu)/sd;groups=groups[good]
    if screen is not None:
        score=cox_scores(a[tr],data.y[tr],offset)
        selected=[]
        for g in sorted(set(groups)):
            ix=np.flatnonzero(groups==g);n=min(len(ix),max(8,int(np.ceil(screen*len(ix)))))
            selected.extend(ix[np.argsort(-score[ix],kind='stable')[:n]])
        selected=np.array(sorted(selected),int)
        state['screening']=dict(fraction=screen,scores=score,eligible_positions=good.copy(),selected_positions=selected,
                                clinical_conditioned=offset is not None,offset=None if offset is None else np.array(offset))
        good=good[selected];mu=mu[selected];sd=sd[selected];a=a[:,selected];groups=groups[selected]
    state.update(positions=good,mean=mu,scale=sd,training_rows=tr.copy(),blocks=[])
    scores=[];within=[];gg=[]
    for g in sorted(set(groups)):
        ix=np.flatnonzero(groups==g);xt=a[np.ix_(tr,ix)];n=len(tr);gram=xt@xt.T/n
        first=min(rank,4)
        vals,u=eigh(gram,subset_by_index=(max(0,n-first),n-1),check_finite=False)
        order=np.argsort(-vals,kind='stable');vals=vals[order];u=u[:,order]
        if rank==6:
            ev,eu=eigh(gram,subset_by_index=(max(0,n-6),n-1),check_finite=False)
            order=np.argsort(-ev,kind='stable');ev=ev[order];eu=eu[:,order]
            assert np.allclose(vals,ev[:4],rtol=1e-10,atol=1e-9)
            vals=np.r_[vals,ev[4:]];u=np.column_stack([u,eu[:,4:]])
        keep=vals>max(1e-10,vals.max()*1e-10);vals=vals[keep];u=u[:,keep]
        if not len(vals):continue
        load=xt.T@u/(np.sqrt(n)*vals)
        sign=np.sign(load[np.argmax(abs(load),axis=0),np.arange(len(vals))]);sign[sign==0]=1;load*=sign
        z=a[:,ix]@load;assert np.allclose(z[tr].std(0),1,rtol=1e-7,atol=1e-9)
        state['blocks'].append(dict(group=int(g),positions=ix,loadings=load,eigenvalues=vals))
        scores.append(z);within.extend(range(len(vals)));gg.extend([g]*len(vals))
    state.update(within=np.array(within,int),factor_groups=np.array(gg,int))
    return state,np.column_stack(scores) if scores else np.empty((len(raw),0))
