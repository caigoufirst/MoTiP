"""Separate read-only numerical evaluator for C6; no production forward calls."""
import itertools
import math
import numpy as np


def log_baseline(bundle,t):
    base=bundle['baseline'];j=np.searchsorted(base.unique_times_,t,side='right')-1
    return float(base.log_cumulative_hazard_[j]) if j>=0 else -np.inf


def tissue_eta(bundle,summary):
    lookup={tuple(k):i for i,k in enumerate(summary['coarse_keys'])};pieces=[]
    for st,keep in bundle['banks']:
        ids=st['ids'];keys=[tuple(st['coarse_keys'][int(i)]) for i in ids]
        if st['kind']=='area':
            raw=[]
            for i,key in enumerate(keys):
                denominator=summary['area_totals'][key[0]*20+key[1]];position=lookup.get(key)
                numerator=summary['area_counts'][position] if position is not None else 0.
                raw.append(math.sqrt(numerator/denominator if denominator>0 else st['prior'][i]))
        else:
            raw=[summary['coverage'][lookup[k]] if k in lookup else 0. for k in keys]
            raw += [summary['concentration'][lookup[k]] if k in lookup else 0. for k in keys]
            raw += list(summary['valid_fraction'])+list(summary['root_empty'])
        z=(np.asarray(raw)[st['positions']]-st['mean'])/st['scale']
        scores=np.concatenate([z[b['positions']]@b['loadings'] for b in st['blocks']]) if st['blocks'] else np.empty(0)
        pieces.append(scores[keep])
    x=np.concatenate(pieces)
    return float(x@bundle['model'].coef_)


def canonical_triangle(colors,edges):
    pairs=((0,1),(0,2),(1,2));lookup={frozenset(k):v for k,v in zip(pairs,edges)};variants=[]
    for p in itertools.permutations(range(3)):
        c=tuple(colors[j] for j in p);e=tuple(lookup[frozenset((p[a],p[b]))] for a,b in pairs);variants.append((c,e))
    c,e=min(variants)
    return 'S'+'.S'.join(f'{s:02d}' for s in c)+'|'+''.join('0CP'[j] for j in e)


def motif_raw(state,summary):
    raw=np.zeros(state['raw_dimension']);keys=state['exact_keys'];area=summary['area_mm2'];p=len(keys)
    for i,key in enumerate(keys):
        n=summary['AP_all_counts'].get(str(key),summary['AP_all_counts'].get(key,0));den=summary['opportunities'][(int(key)>>60)-4]
        raw[i]=math.log1p(n/area);raw[p+i]=math.sqrt(n/den) if den else 0.
    triangle={}
    for token,n in summary['type_counts'].items():
        view,code=divmod(int(token),1000000)
        if view!=2 or code<300000:continue
        color,edge=divmod(code-300000,27);colors=(color//400,(color//20)%20,color%20);edges=(edge//9,(edge//3)%3,edge%3)
        k=canonical_triangle(colors,edges);triangle[k]=triangle.get(k,0)+int(n)
    for g in state['groups']:
        counts=np.array([triangle.get(k,0) for k in g['keys']],float);n=counts.sum();mass=math.log1p(n/area);prob=counts/n if n else np.asarray(g['pi'])
        raw[g['a_col']]=mass;k=len(counts);helmert=np.zeros((k,k-1))
        for j in range(k-1):
            helmert[:j+1,j]=1/math.sqrt((j+1)*(j+2));helmert[j+1,j]=-(j+1)/math.sqrt((j+1)*(j+2))
        if not np.allclose(helmert,g['H'],atol=1e-14,rtol=0):raise ValueError('Saved closure basis differs from registered Helmert basis')
        raw[g['x_cols']]=mass*((prob-g['pi'])@helmert)
    return raw


def evaluate(model,summary,clinical):
    bundle=model['backbone']
    if model['kind']=='T':coarse=tissue_eta(bundle,summary)
    else:
        generator=bundle['generator'];te=tissue_eta(generator['full'],summary);z=(te+log_baseline(generator['full'],730.)-generator['mean'])/generator['scale']
        cl=bundle['clinical'];st=cl['state'];age=float(clinical['age']);missing=not np.isfinite(age)
        raw=np.array([st['median'] if missing else age,float(clinical['male']),*[float(clinical['stage']==s) for s in ('II','III','IV','unknown')],float(missing)])
        cx=(raw[st['ids']]-st['mean'])/st['scale'];ce=float(cx@cl['model'].coef_)
        coarse=float(bundle['model'].coef_[0]*z+ce+log_baseline(cl,730.))
    st=model['increment']['state'];raw=motif_raw(st,summary);x=(raw[st['keep']]-st['mean'])/st['scale'];x[st['zero_design_positions']]=0.
    increment=float(x@model['increment']['model'].coef_);eta=coarse+increment;survival=[]
    for t in np.linspace(730./12,730.,12):
        logh=log_baseline(bundle,t)+coarse
        base=0. if logh>math.log(np.finfo(float).max) else math.exp(-math.exp(logh))
        if base in (0.,1.) or increment==0.:value=base
        else:
            v=math.log(-math.log(base))+increment
            value=0. if v>math.log(np.finfo(float).max) else math.exp(-math.exp(v))
        survival.append(value)
    return dict(eta=eta,coarse_eta=coarse,motif_increment=increment,motif_raw=raw,survival=np.array(survival),risk730=1-survival[-1])
