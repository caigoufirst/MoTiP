"""Pure contract primitives. No real-data fit, image reader, or legacy imports."""
from collections import Counter
import math
import numpy as np


def trial_eligible(full_grid, valid, distinct):
    return full_grid == 'measured_complete' and valid is not None and distinct is not None and valid >= 5000 and distinct >= 50


def validate_roles(groups, expected):
    errors = []
    for role, rows in groups.items():
        ids = [x['patient_id'] for x in rows]
        if len(set(ids)) != expected[role] or len(ids) != len(set(ids)):
            errors.append('count_or_duplicate:' + role)
    names = sorted(groups)
    intersections = {}
    for i, a in enumerate(names):
        for b in names[i+1:]:
            overlap = sorted({x['patient_id'] for x in groups[a]} & {x['patient_id'] for x in groups[b]})
            intersections[a + '__' + b] = overlap
            if overlap:
                errors.append('overlap:' + a + ':' + b)
    return intersections, errors


def balanced_weights(keys, areas, training, multiplicity=None, original_P=None):
    """keys = (patient, WSI, dictionary_version, local_id), once per unique object."""
    if len(keys) != len(set(keys)):
        raise ValueError('duplicate local support key')
    a = np.asarray(areas, dtype=np.float64)
    if len(a) != len(keys) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('invalid area')
    patients = sorted(set(k[0] for k in keys))
    if not set(patients) <= set(training):
        raise ValueError('nontraining shared fit')
    P = len(training) if original_P is None else original_P
    if P != len(training) or P <= 0:
        raise ValueError('original P mismatch')
    m = dict.fromkeys(training, 1) if multiplicity is None else multiplicity
    if set(m) - set(training) or any(int(v) != v or v < 0 for v in m.values()) or sum(m.values()) != P:
        raise ValueError('invalid multiplicity')
    if {p for p,v in m.items() if v > 0} - set(patients):
        raise ValueError('missing sampled patient area')
    totals = {p: sum(float(v) for k,v in zip(keys,a) if k[0] == p) for p in patients}
    return np.asarray([m.get(k[0],0)/P * float(v)/totals[k[0]] for k,v in zip(keys,a)])


def normalize_scales(z1, z2):
    z1,z2 = np.asarray(z1,dtype=np.float64),np.asarray(z2,dtype=np.float64)
    if z1.shape != z2.shape or z1.ndim != 2 or z1.shape[1] != 1536:
        raise ValueError('dimension')
    if not np.isfinite(z1).all() or not np.isfinite(z2).all():
        raise ValueError('nonfinite')
    n1,n2 = np.linalg.norm(z1,axis=1),np.linalg.norm(z2,axis=1)
    if np.any(n1 == 0) or np.any(n2 == 0):
        raise ValueError('zero norm')
    return np.concatenate((z1/n1[:,None],z2/n2[:,None]),axis=1)/math.sqrt(2)


def descriptor(x, areas):
    x,a = np.asarray(x,dtype=np.float64),np.asarray(areas,dtype=np.float64)
    if x.ndim != 2 or len(x) == 0 or len(x) != len(a) or not np.isfinite(x).all() or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('empty or invalid descriptor')
    w = a / sum(float(v) for v in a)
    mu = np.zeros(x.shape[1]); var = mu.copy()
    for row,weight in zip(x,w):
        mu += weight*row
    for row,weight in zip(x,w):
        var += weight*(row-mu)**2
    return np.concatenate((mu,np.sqrt(var)))


def numeric_rank(singular_values, shape, required=32):
    s = np.asarray(singular_values,dtype=np.float64)
    if s.ndim != 1 or not len(s) or not np.isfinite(s).all() or np.any(s < 0) or np.any(np.diff(s) > 0):
        raise ValueError('invalid singular values')
    tolerance = max(shape)*np.finfo(np.float64).eps*s[0]
    rank = int(np.sum(s > tolerance))
    if rank < required:
        raise ValueError('rank_below_required')
    return rank, float(tolerance)


def linear_quantile(values, q):
    if not 0 <= q <= 1:
        raise ValueError('q')
    x = sorted(float(v) for v in values)
    if not all(math.isfinite(v) for v in x):
        raise ValueError('nonfinite')
    if not x:
        return None
    h=(len(x)-1)*q; lo=math.floor(h); hi=math.ceil(h)
    return x[lo]+(h-lo)*(x[hi]-x[lo])


def canonical_matching(left_ids, right_ids, legal_edges):
    """Maximum cardinality, then canonical assignment with unmatched sorted last.

    Feasibility via augmenting paths, followed by greedy lexicographic fixing.
    Magnitudes of Jaccard do not alter legal-edge cardinality objective.
    """
    left,right = sorted(left_ids),sorted(right_ids)
    if len(left)!=len(set(left)) or len(right)!=len(set(right)):
        raise ValueError('duplicate state ID')
    edges=set(legal_edges)
    if any(a not in left or b not in right for a,b in edges):
        raise ValueError('unknown state')
    def maximum(ls, rs):
        taken={}
        def visit(a, seen):
            for b in sorted(rs):
                if (a,b) not in edges or b in seen:
                    continue
                seen.add(b)
                if b not in taken or visit(taken[b],seen):
                    taken[b]=a; return True
            return False
        return sum(visit(a,set()) for a in ls)
    need=maximum(left,set(right)); available=set(right); result={}
    for i,a in enumerate(left):
        for b in [b for b in sorted(available) if (a,b) in edges]+[None]:
            gain=int(b is not None)
            rest=available-({b} if gain else set())
            if gain+maximum(left[i+1:],rest) == need:
                result[a]=b; available=rest; need-=gain; break
    return result


def legal_matching(labels_a, labels_b, patients):
    if not (len(labels_a)==len(labels_b)==len(patients)):
        raise ValueError('unaligned common positions')
    aa,bb=sorted(set(labels_a)),sorted(set(labels_b))
    A={s:{i for i,v in enumerate(labels_a) if v==s} for s in aa}
    B={s:{i for i,v in enumerate(labels_b) if v==s} for s in bb}
    def supported(indices):
        return len(indices)>=100 and len({patients[i] for i in indices})>=2
    eligible_a={s for s in aa if supported(A[s])}; eligible_b={s for s in bb if supported(B[s])}
    edges={(a,b) for a in eligible_a for b in eligible_b if 2*len(A[a]&B[b])>=len(A[a]|B[b])}
    mapping=canonical_matching(aa,bb,edges)
    reasons={a: 'matched' if mapping[a] is not None else 'support_insufficient' if a not in eligible_a else 'one_to_one_conflict' if any(x==a for x,y in edges) else 'overlap_insufficient' for a in aa}
    return mapping,reasons


def match_retention(E, per_run_matches):
    if len(per_run_matches)!=100:
        raise ValueError('exactly 100 runs including failures')
    if not E:
        return {'status':'not_evaluable','R_match':None,'runs_ge_80_percent':None}
    rates=[0. if m is None else len(set(m)&set(E))/len(E) for m in per_run_matches]
    return {'status':'evaluated','R_match':sum(rates)/100,'runs_ge_80_percent':sum(v>=.8 for v in rates)}


def weighted_silhouette(x, labels, weights):
    x=np.asarray(x,dtype=np.float64); w=np.asarray(weights,dtype=np.float64); labels=np.asarray(labels)
    if len(x)!=len(w) or len(labels)!=len(w) or not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w<=0):
        raise ValueError('invalid silhouette input')
    w=w/sum(float(v) for v in w); states=sorted(set(labels)); result=0.
    for i in range(len(x)):
        same=(labels==labels[i]); same[i]=False
        if not same.any() or len(states)<2:
            continue
        d=np.linalg.norm(x-x[i],axis=1)
        a=float(np.dot(d[same],w[same])/w[same].sum())
        b=min(float(np.dot(d[labels==s],w[labels==s])/w[labels==s].sum()) for s in states if s!=labels[i])
        result+=w[i]*((b-a)/max(a,b) if max(a,b)>0 else 0.)
    return float(result)


def actual_contact(mask_a, mask_b, direction, pixel_um=.5):
    a,b=np.asarray(mask_a,dtype=bool),np.asarray(mask_b,dtype=bool)
    if a.shape != b.shape or a.ndim != 2 or direction not in ('right','down'):
        raise ValueError('aligned raster required')
    common=(a[:,-1]&b[:,0]) if direction=='right' else (a[-1,:]&b[0,:])
    return int(common.sum())*pixel_um
