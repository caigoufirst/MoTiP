from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
LAM=[10.,1.,.1,.01]

def legacy_state(raw,tr):
    mu=raw[tr].mean(0);sd=raw[tr].std(0);keep=[];projection=[]
    for j in range(raw.shape[1]):
        if sd[j]<=1e-12:projection.append(dict(column=j,reason='zero_training_variance',maps_to=None));continue
        dup=next((k for k in keep if np.array_equal(raw[tr,j],raw[tr,k])),None)
        if dup is None:keep.append(j)
        else:projection.append(dict(column=j,reason='duplicate_training_column',maps_to=dup))
    return dict(training_rows=np.asarray(tr),keep=np.array(keep),mean=mu[keep],scale=sd[keep],penalty=np.ones(len(keep)),raw_mean=mu,raw_scale=sd,projection=projection)

def oneSE(scores, penalties=None):
    # The same paired one-SE rule, with an explicit grid for the V2 extension.
    penalties = LAM if penalties is None else list(penalties)
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape != (len(penalties), 3) or not np.isfinite(scores).all():
        raise ValueError('oneSE requires a complete three-fold score matrix matching the penalty grid')
    means=scores.mean(1);best=max(range(len(penalties)),key=lambda j:(means[j],penalties[j]));diff=scores[best]-scores;se=diff.std(1,ddof=1)/np.sqrt(3);eligible=diff.mean(1)<=se+1e-12;chosen=max(np.flatnonzero(eligible),key=lambda j:penalties[j])
    return int(chosen),dict(best=int(best),means=means,paired_loss=diff.mean(1),paired_SE=se,eligible=eligible,chosen=int(chosen))

def calibration(risk,y,w):
    z=np.log(np.clip(risk,1e-6,1-1e-6)/(1-np.clip(risk,1e-6,1-1e-6)));x=np.c_[np.ones(len(z)),z];lab=(y['event']&(y['time']<=730)).astype(float)
    def fun(b):
        eta=x@b;return float(np.sum(w*(np.logaddexp(0,eta)-lab*eta))/w.sum()),x.T@(w*(expit(eta)-lab))/w.sum()
    res=minimize(fun,[0.,1.],jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000});g=float(abs(fun(res.x)[1]).max())
    return dict(calibration_intercept=float(res.x[0]),calibration_slope=float(res.x[1]),calibration_gradient=g,calibration_status='estimable_diagnostic_only' if g<1e-6 else 'unstable_diagnostic_only',calibration_applied_to_predictions=False)
