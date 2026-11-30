"""Train-only AP panel and variable-size closure-complete motif increment.

The 4..6-node panel discovery is an explicitly registered COAD completion detail;
historical nine fitted tissue-labelled types are never copied. Triangle closure
coordinates, mass-scaled Helmert allocation and zero-variance projection follow
triangle_probes/representation.py without its historical fixed 18-column prefix.
"""
from .runtime import object_sha
from .closure_core import canonical,helmert,encode_group,transform110,effective
from .selection_core import legacy_state,anchor
from .feature_pca import cox_scores
from .cox_core import RidgeCox
import itertools
import math
import numpy as np


def closure_keys(composition):
    states=tuple(sorted(map(int,composition)))
    if len(states)!=3 or any(s<0 or s>=20 for s in states):raise ValueError('Invalid local composition')
    return tuple(sorted({canonical(states,edges) for edges in itertools.product(range(3),repeat=3) if sum(e>0 for e in edges)>=2}))


def exact_raw(counts,area,opportunities,keys):
    counts=np.asarray(counts,float);area=np.asarray(area,float);op=np.asarray(opportunities,float)
    keys=np.asarray(keys,np.uint64);orders=(keys>>np.uint64(60)).astype(int)-4
    if counts.shape!=(len(area),len(keys)) or op.shape!=(len(area),3) or np.any((orders<0)|(orders>2)):
        raise ValueError('Exact motif count/order shape mismatch')
    if not all(np.isfinite(x).all() for x in [counts,area,op]) or np.any(area<=0) or np.any(counts<0) or np.any(op<0):
        raise ValueError('Invalid complete motif input')
    if not np.equal(counts,counts.astype(np.int64)).all() or not np.equal(op,op.astype(np.int64)).all():
        raise ValueError('Physical counts and opportunities must be integers')
    den=op[:,orders]
    if np.any(counts>den):raise ValueError('Selected count exceeds complete connected opportunity denominator')
    return np.column_stack([np.log1p(counts/area[:,None]),np.sqrt(np.divide(counts,den,out=np.zeros_like(counts),where=den>0))])


def select_AP_panel(training_counts,training_area,training_opportunities,keys,training_y,training_logH,training_patient_ids):
    """At most nine training-supported exact types; no outer rows accepted."""
    keys=np.asarray(keys,np.uint64);c=np.asarray(training_counts)
    n=len(training_patient_ids)
    if not n or len(set(training_patient_ids))!=n or len(training_y)!=n or len(training_logH)!=n or c.shape[0]!=n:
        raise ValueError('Complete unique training-only panel ledger required')
    if not np.isfinite(training_logH).all() or not np.isfinite(training_y['time']).all() or np.any(training_y['time']<=0):
        raise ValueError('Nonfinite training offset or invalid followup')
    if len(np.unique(keys))!=len(keys):raise ValueError('Duplicate AP key')
    threshold=max(10,math.ceil(.1*n));support=(c>0).sum(0);eligible=np.flatnonzero(support>=threshold)
    raw=exact_raw(c[:,eligible],training_area,training_opportunities,keys[eligible]);mu=raw.mean(0);sd=raw.std(0)
    standardized=np.divide(raw-mu,sd,out=np.zeros_like(raw),where=sd>1e-12)
    scores=cox_scores(standardized,training_y,np.asarray(training_logH,float));k=len(eligible)
    combined=np.hypot(scores[:k],scores[k:])
    if not np.isfinite(combined).all():raise ValueError('Nonfinite training panel score')
    order=sorted(range(k),key=lambda j:(-float(combined[j]),-int(support[eligible[j]]),int(keys[eligible[j]])))
    audit=[dict(key=int(keys[eligible[j]]),support=int(support[eligible[j]]),score=float(combined[j]),
                area_score=float(scores[j]),opportunity_score=float(scores[k+j])) for j in order]
    chosen=[r['key'] for r in audit[:9]]
    return dict(version='COAD_AP_DISCOVERY_V1',training_patient_ids=list(training_patient_ids),training_patient_hash=object_sha(sorted(training_patient_ids)),
                support_threshold=threshold,eligible_types=k,selected_keys=chosen,ranking=audit,
                source_gap_completion=True,test_response_or_coverage_used=False)


def fit_state(exact_counts,exact_keys,opportunities,area,triangle_counts,compositions,tr):
    """Register all closure coordinates before fitting any increment."""
    tr=np.asarray(tr,int);area=np.asarray(area,float);base=exact_raw(exact_counts,area,opportunities,exact_keys)
    if not len(tr) or len(set(map(int,tr)))!=len(tr) or tr.min()<0 or tr.max()>=len(area):raise ValueError('Invalid training rows')
    if len(set(tuple(sorted(map(int,c))) for c in compositions))!=len(compositions):raise ValueError('Duplicate triangle composition')
    prefix=base.shape[1];groups=[];columns=[f'AP_{int(k)}_A' for k in exact_keys]+[f'AP_{int(k)}_P' for k in exact_keys]
    nextcol=prefix+len(compositions)
    for j,comp in enumerate(compositions):
        key=tuple(sorted(map(int,comp)));names=closure_keys(key)
        counts=np.asarray(triangle_counts[key],float)
        if counts.shape!=(len(area),len(names)) or not np.isfinite(counts).all() or np.any(counts<0) or not np.equal(counts,counts.astype(np.int64)).all():
            raise ValueError('Complete integer closure counts required')
        totals=counts[tr].sum(0)
        if totals.sum()<=0:raise ValueError('Selected triangle absent from allowed training population')
        groups.append(dict(composition='_'.join(map(str,key)),states=key,keys=names,indices=np.arange(len(names)),
                           H=helmert(len(names)),pi=totals/totals.sum(),a_col=prefix+j,x_cols=np.arange(nextcol,nextcol+len(names)-1)))
        nextcol+=len(names)-1;columns.append('_'.join(map(str,key))+'_A_R')
    columns += [g['composition']+f'_X{i+1}' for g in groups for i in range(len(g['x_cols']))]
    raw=raw_matrix(base,area,triangle_counts,groups)
    old=legacy_state(base,tr);keep=list(old['keep']);means=list(old['mean']);scales=list(old['scale']);zero=[];details=[]
    for g in groups:
        j=g['a_col'];a=raw[tr,j];sd=float(a.std());keep.append(j);means.append(float(a.mean()));scales.append(sd if sd>1e-12 else 1.)
        if sd<=1e-12:zero.append(len(keep)-1)
        details.append(dict(composition=g['composition'],block='amount',common_scale=sd if sd>1e-12 else 1.,zero_scale=sd<=1e-12))
    for g in groups:
        cols=g['x_cols'];xx=raw[np.ix_(tr,cols)];mu=xx.mean(0);var=xx.var(0);sd=float(np.sqrt(var.mean()))
        for j,m,v in zip(cols,mu,var):
            keep.append(int(j));means.append(float(m));scales.append(sd if sd>1e-12 else 1.)
            if v<=1e-24:zero.append(len(keep)-1)
        details.append(dict(composition=g['composition'],block='allocation',common_scale=sd if sd>1e-12 else 1.,zero_scale=sd<=1e-12))
    st=dict(training_rows=tr.copy(),keep=np.array(keep,int),mean=np.array(means,float),scale=np.array(scales,float),
            penalty=np.ones(len(keep)),zero_design_positions=np.array(zero,int),projection=old['projection'],groups=groups,
            raw_columns=columns,raw_dimension=len(columns),representation='COAD_CLOSURE_FULL',scale_info=details,
            exact_keys=list(map(int,exact_keys)),prefix_columns=prefix)
    if len(columns)!=raw.shape[1]:raise AssertionError('Closure coordinate layout mismatch')
    return raw,st


def raw_matrix(base,area,triangle_counts,groups):
    amounts=[];allocations=[]
    for g in groups:
        a,_,x=encode_group(np.asarray(triangle_counts[tuple(g['states'])],float),area,g)
        amounts.append(a);allocations.append(x)
    return np.column_stack([base,*amounts,*allocations])


def transform(exact_counts,opportunities,area,triangle_counts,state):
    base=exact_raw(exact_counts,area,opportunities,state['exact_keys'])
    raw=raw_matrix(base,area,triangle_counts,state['groups'])
    return raw,transform110(raw,state)


def fit_increment(raw,state,training_y,training_offset,lam):
    if lam not in (10.,1.,.1,.01):raise ValueError('Increment penalty outside frozen grid')
    x=transform110(raw,state);tr=state['training_rows']
    if len(training_y)!=len(tr) or len(training_offset)!=len(tr):raise ValueError('Increment training offset identity/shape mismatch')
    if x.shape[1]==0:raise ValueError('No estimable exact motif increment coordinates')
    model=RidgeCox(lam).fit(x[tr],training_y,state['penalty'],np.asarray(training_offset,float))
    return dict(state=state,model=model,training_rows=tr.copy(),lambda_value=lam,training_offset=np.asarray(training_offset).copy()),model.predict(x)


def predict_increment(bundle,exact_counts,opportunities,area,triangle_counts,backbone_survival):
    raw,x=transform(exact_counts,opportunities,area,triangle_counts,bundle['state'])
    inc=bundle['model'].predict(x)
    return dict(raw=raw,design=x,increment=inc,survival=anchor(np.asarray(backbone_survival),inc))
