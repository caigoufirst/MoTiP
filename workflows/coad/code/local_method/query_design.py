"""Parameterization of V1.21 query construction and ABL239 endpoint rules.

No labels, roles, recipient or folds are selected using held-out responses.
"""
from collections import defaultdict
from fractions import Fraction
import hashlib
import numpy as np

Q=(.001,.0025,.005,.01,.025)
SEEDS=(20261015,20261016,20261017)


def hash_order(*parts):return hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()


def allowed(pixels,total,q):
    f=Fraction(str(q))
    return int(pixels)*f.denominator<=int(total)*f.numerator


def motif_masks(labels,pixels,parents,patch_ids,role_indices,source,wsi,seed):
    total=int(pixels[labels==source].sum())
    groups=defaultdict(list)
    for i in sorted(set(map(int,role_indices))):
        if labels[i]!=source:raise ValueError('Role does not map to original source state')
        groups[int(parents[i])].append(i)
    sequence=[]
    for parent,units in groups.items():
        for i in sorted(units,key=lambda i:hash_order('V1.21','patch',seed,wsi,parent,patch_ids[i])):
            if allowed(pixels[i],total,Q[-1]):
                sequence.append((parent,i));break
    sequence.sort(key=lambda p:hash_order('V1.21','parent',seed,wsi,p[0]))
    masks=[]
    for q in Q:
        chosen=[];area=0
        for parent,i in sequence:
            if not allowed(area+int(pixels[i]),total,q):break
            chosen.append(i);area+=int(pixels[i])
        masks.append(dict(q=q,indices=chosen,pixels=area))
    return masks,sequence


def global_masks(labels,pixels,runner,gap,source):
    """Complete distance plateaus, no motif-style original-parent cap."""
    total=int(pixels[labels==source].sum())
    steps=defaultdict(list)
    for i in np.flatnonzero(labels==source):
        h=float(gap[i]) if runner[i]<source else float(np.nextafter(float(gap[i]),np.inf))
        if h==0:h=float(np.nextafter(0.,np.inf))
        steps[h].append(int(i))
    area=0;enumeration=[dict(h=0.,pixels=0,added_indices=[])]
    for h,indices in sorted(steps.items()):
        area+=int(pixels[indices].sum())
        enumeration.append(dict(h=h,pixels=area,added_indices=list(indices)))
    masks=[]
    for q in Q:
        best=max((r for r in enumeration if allowed(r['pixels'],total,q)),key=lambda r:(r['pixels'],-r['h']))
        indices=[i for r in enumeration if r['h']<=best['h'] for i in r['added_indices']]
        masks.append(dict(q=q,**best,indices=indices,h_hex=float(best['h']).hex()))
    return masks,enumeration


def full_distance_oracle(d2,h,source):
    centered=d2-d2.min(axis=1,keepdims=True)
    centered[:,source]+=h
    return np.argmin(centered,axis=1).astype(np.int32)


def endpoint(path,threshold,field='delta_risk730'):
    absent={'not_applicable_original_target_absent','original_source_state_absent','original_role_absent'}
    if any(r.get('status') in absent or r.get('operable') is False for r in path):
        return dict(status='not_applicable_original_target_absent',hit=None,a_star=None,E=None)
    if field=='delta_risk730' and any(r.get('risk730_supported') is False for r in path):
        return dict(status='endpoint_not_estimable_730_day_support',hit=None,a_star=None,E=None)
    if not path or any(r.get('technical_failure') or r.get(field) is None or not np.isfinite(r[field]) for r in path):
        return dict(status='technical_missing',hit=None,a_star=None,E=None)
    hits=[r for r in path if abs(r[field])>=threshold]
    if not hits:return dict(status='observed_nonattainment',hit=False,a_star=None,E=0.)
    best=min(hits,key=lambda r:(r['actual_fraction'],r['q'],r['state_id']))
    a=float(best['actual_fraction'])
    if not 0<=a<=Q[-1]:raise ValueError('Area outside locked budget')
    return dict(status='observed_attainment',hit=True,a_star=a,E=1-a/Q[-1],state_id=best['state_id'])


def teachers():
    """15 patterns stated in sealed scientific_reference/MANUSCRIPT.tex §3.6."""
    out=[]
    for j,(name,family) in enumerate(zip('ALT',('abundance','low_order','structure'))):
        for s in (1,-1):
            b=[0,0,0];b[j]=s
            out.append(dict(teacher_id=name+('+' if s>0 else '-'),family=family,coefficients=b))
    for j,name in ((0,'AT'),(1,'LT')):
        for left in (1,-1):
            for right in (1,-1):
                b=[0,0,right];b[j]=left
                out.append(dict(teacher_id=name+('+' if left>0 else '-')+('+' if right>0 else '-'),family='mixed',coefficients=b))
    out.append(dict(teacher_id='NULL',family='null',coefficients=[0,0,0]))
    return out
