from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd

def candidate_summary(scores,ids):
    valid=[]
    for order,key in enumerate(ids):
        q=[v for v in scores if v['candidate']==key and v['status']=='success']
        if sorted(v['inner'] for v in q)!=[0,1,2]:continue
        values=[v['C'] for v in sorted(q,key=lambda v:v['inner'])]
        valid.append({'candidate':key,'mean_C':float(np.mean(values)),'scores':values,'order':order,
                      'standard_error':float(np.std(values,ddof=1)/np.sqrt(3))})
    if not valid:raise RuntimeError('No complete inner candidate for '+str(ids[:2]))
    best=max(v['mean_C'] for v in valid)
    return min((v for v in valid if v['mean_C']>=best-1e-10),key=lambda v:v['order'])
