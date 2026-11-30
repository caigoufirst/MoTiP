"""Training-owned transformations and Cox forward/ledger primitives."""
from collections import Counter
import re,warnings
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxPHSurvivalAnalysis
from algorithms.cox_primitives import RidgeCox,standardizer
from algorithms.baseline_primitives import LogBreslow
from algorithms.pca_primitives import pca_fit
from algorithms.model_primitives import legacy_state
from algorithms.triangle_primitives import helmert,encode_group
from algorithms.motif_primitives import decode_type
from graphs import schema

def survival_y(frame):
    y=np.empty(len(frame),dtype=[('event',bool),('time',float)])
    y['event']=frame.event.astype(int).to_numpy().astype(bool);y['time']=frame.time.astype(float)
    assert (y['time']>0).all() and np.isfinite(y['time']).all();return y

def clinical_raw(frame,st):
    age=pd.to_numeric(frame.Age,errors='coerce').to_numpy(dtype=float,copy=True);missing=~np.isfinite(age)
    age[missing]=st['age_median'];sex=frame.Gender.fillna('unknown').astype(str).str.upper().to_numpy()
    stage=frame.Stage.fillna('unknown').astype(str).to_numpy()
    # Keep clinical categories verbatim. Unsupported held-out levels map to the
    # frozen unknown category, whose coefficient may be unidentifiable in train.
    ss=np.array([v if v in st['gender_levels'] else 'unknown' for v in sex])
    tt=np.array([v if v in st['stage_levels'] else 'unknown' for v in stage])
    return np.column_stack([age,missing,*[ss==s for s in st['gender_levels'][1:]],*[tt==s for s in st['stage_levels'][1:]]]).astype(float)

def clinical_fit(frame,y):
    age=pd.to_numeric(frame.Age,errors='coerce').to_numpy(float)
    if not np.isfinite(age).any():raise RuntimeError('clinical_branch_unavailable:no_observed_training_age')
    st=dict(age_median=float(np.nanmedian(np.where(np.isfinite(age),age,np.nan))),
        gender_levels=sorted(set(frame.Gender.dropna().astype(str).str.upper())|{'unknown'}),
        stage_levels=sorted(set(frame.Stage.dropna().astype(str))|{'unknown'}),training_ids=frame.patient_id.tolist())
    raw=clinical_raw(frame,st);keep,mu,sd=standardizer(raw);st.update(keep=keep,mean=mu,scale=sd)
    x=(raw[:,keep]-mu)/sd;issues=[]
    if x.shape[1]==0:coef=np.zeros(0);diagnostics=dict(solver='zero_dimension_baseline_only')
    else:
        model=CoxPHSurvivalAnalysis(alpha=0.,ties='breslow',n_iter=200,tol=1e-9)
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always');model.fit(x,y)
            issues=[str(w.message) for w in ws]
            if not np.isfinite(model.coef_).all():issues.append('nonfinite_coefficients')
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as e:issues.append(repr(e))
        diagnostics=dict(solver='CoxPHSurvivalAnalysis_unpenalized_Breslow',fallback=False,library_issues=issues)
        if issues:
            model=RidgeCox(0.).fit(x,y,np.zeros(x.shape[1]));diagnostics.update(solver='same_unpenalized_logsumexp_Breslow',fallback=True,gradient_inf=model.gradient_inf_)
        coef=model.coef_.copy()
    eta=x@coef
    return dict(state=st,coef=coef,baseline=LogBreslow(eta,y),training_eta=eta,diagnostics=diagnostics)

def clinical_eta(model,frame):
    st=model['state'];x=(clinical_raw(frame,st)[:,st['keep']]-st['mean'])/st['scale']
    return x@model['coef']

def logH(baseline,eta,tau=730.,require_support=True):
    if require_support and tau>float(baseline.unique_times_[-1]):raise RuntimeError('risk730_unavailable:training_followup_ends_before730')
    j=np.searchsorted(baseline.unique_times_,tau,side='right')-1
    if j<0 or not np.isfinite(baseline.log_cumulative_hazard_[j]):raise RuntimeError('risk730_unavailable:no_baseline_event_by730')
    return np.asarray(eta)+baseline.log_cumulative_hazard_[j]

def risk(log_hazard):
    z=np.asarray(log_hazard,float);out=np.ones_like(z);safe=z<np.log(np.finfo(float).max)
    out[safe]=-np.expm1(-np.exp(z[safe]));return out

def ridge(x,y,penalty,lam,offset=None):
    if x.shape[1]==0:
        coef=np.zeros(0);diagnostics=dict(solver='zero_dimension_increment',gradient_inf=0.)
    else:
        model=RidgeCox(lam).fit(x,y,penalty,offset);coef=model.coef_.copy()
        diagnostics=dict(solver='event_normalized_Breslow_ridge',gradient_inf=float(model.gradient_inf_),
            initial_gradient_inf=float(model.initial_gradient_inf_),iterations=int(model.n_iter_),polished=bool(model.polished_))
    return dict(coef=coef,lambda_value=float(lam),penalty=np.asarray(penalty),diagnostics=diagnostics)

def bank_raw(features,st):
    ids=st['ids'];ds=schema()
    if st['kind']=='area':
        count=features['area'][:,ids];den=features['den'][:,ds.cg[ids]]
        p=np.broadcast_to(st['prior'],count.shape).copy();np.divide(count,den,out=p,where=den>0)
        assert np.isfinite(p).all() and (p>=0).all() and (p<=1+1e-12).all()
        return np.sqrt(p)
    return np.column_stack([features['coverage'][:,ids],features['concentration'][:,ids],features['valid'],features['empty']])

def bank_fit(features,training_rows,kind,training_ids):
    tr=np.asarray(training_rows,int);ds=schema();area=features['area']
    ids=np.flatnonzero((area[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
    st=dict(kind=kind,ids=ids,training_ids=list(training_ids))
    groups=np.array([k[0] for k in ds.keys]);root_groups=np.array([k[0] for k in ds.roots])
    if kind=='area':
        total=area[tr].sum(0);den=np.bincount(ds.cg,weights=total,minlength=ds.ng);cats=np.bincount(ds.cg,minlength=ds.ng)
        st['prior']=(total[ids]+.5)/(den[ds.cg[ids]]+.5*cats[ds.cg[ids]]);gg=groups[ids];rank=6
    else:gg=np.r_[groups[ids],groups[ids],root_groups,root_groups];rank=2
    state,scores=pca_fit(bank_raw(features,st),tr,gg,rank,st)
    return state,scores

def bank_transform(features,st):
    a=(bank_raw(features,st)[:,st['positions']]-st['mean'])/st['scale']
    return np.column_stack([a[:,b['positions']]@b['loadings'] for b in st['blocks']]) if st['blocks'] else np.empty((len(a),0))

def bank_raw_coefficients(st,kept,coef):
    """Flatten PCA/standardization to all raw columns for independent ledgers."""
    b=np.zeros(len(st['positions']));z=np.zeros(len(st['within']));z[kept]=coef;cursor=0
    for block in st['blocks']:
        k=block['loadings'].shape[1];b[block['positions']]+=block['loadings']@z[cursor:cursor+k];cursor+=k
    assert cursor==len(z)
    rawdim=len(st['ids']) if st['kind']=='area' else 2*len(st['ids'])+360
    raw=np.zeros(rawdim);raw[st['positions']]=b/st['scale']
    intercept=-float(np.dot(st['mean']/st['scale'],b))
    return raw,intercept

def tissue_fit(features,tr,y,training_ids,rank,local_penalty=None):
    states=[];keeps=[];matrices=[];penalties=[]
    for name in ['area']+(['area_local'] if local_penalty is not None else []):
        st,z=bank_fit(features,tr,name,training_ids);keep=np.flatnonzero(st['within']<(rank if name=='area' else 2))
        states.append(st);keeps.append(keep);matrices.append(z[:,keep]);penalties.extend([1. if name=='area' else local_penalty/.003]*len(keep))
    x=np.column_stack(matrices);model=ridge(x[tr],y,np.array(penalties),.003)
    eta=x@model['coef'];model.update(states=states,keeps=keeps,baseline=LogBreslow(eta[tr],y),training_ids=list(training_ids),rank=rank,local_penalty=local_penalty,training_eta=eta[tr])
    return model,eta

def tissue_eta(model,features,ledger=False):
    x=np.column_stack([bank_transform(features,st)[:,keep] for st,keep in zip(model['states'],model['keeps'])]);eta=x@model['coef']
    if not ledger:return eta
    parts={};cursor=0
    for st,keep in zip(model['states'],model['keeps']):
        n=len(keep);b,intercept=bank_raw_coefficients(st,keep,model['coef'][cursor:cursor+n]);cursor+=n
        parts[st['kind']]=bank_raw(features,st)*b;parts[st['kind']+'_intercept']=np.full(len(eta),intercept)
    check=sum((v.sum(1) if v.ndim==2 else v) for v in parts.values())
    assert np.allclose(eta,check,rtol=1e-10,atol=1e-10)
    return eta,parts

def triangle_family(composition,primary=False):
    """Closed C/P repertoire, plus the primary family's same-source P deletion."""
    from algorithms.triangle_primitives import canonical
    pairs=[(0,1),(0,2),(1,2)];keys={}
    for edges in __import__('itertools').product(range(3),repeat=3):
        if sum(e>0 for e in edges)<2:continue
        if 0 in edges:
            if not primary:continue
            repeated=[i for i,(a,b) in enumerate(pairs) if composition[a]==composition[b]]
            if len(repeated)!=1 or edges[repeated[0]]!=0:continue
        if any(edges[i]==1 and composition[a]==composition[b] for i,(a,b) in enumerate(pairs)):continue
        key=canonical(composition,edges)
        # Numeric canonicalization is lexicographic over state tuple then edges.
        ss,ee=key.split('|');states=[int(s[1:]) for s in ss.split('.')];edge=['0CP'.index(e) for e in ee]
        num=2300000+(states[0]*400+states[1]*20+states[2])*27+edge[0]*9+edge[1]*3+edge[2]
        keys[key]=num
    return [(k,keys[k]) for k in sorted(keys)]

def ap_raw(measurements,ap_keys,groups):
    D=np.array([f['D_area_mm2'] for f in measurements]);n=len(D)
    counts=np.array([[f['AP_all_counts'].get(int(k),0) for k in ap_keys] for f in measurements],float).reshape(n,len(ap_keys))
    den=np.array([[f['opportunities'][(int(k)>>60)-4] for k in ap_keys] for f in measurements],float).reshape(n,len(ap_keys))
    legacy=np.column_stack([np.log1p(counts/D[:,None]),np.sqrt(np.divide(counts,den,out=np.zeros_like(counts),where=den>0))])
    amounts=[];allocations=[]
    for group in groups:
        counts=np.array([[f['type_counts'].get(int(k),0) for k in group['numeric_keys']] for f in measurements],float)
        A,p,X=encode_group(counts,D,group);amounts.append(A);allocations.append(X)
    return np.column_stack([legacy,*amounts,*allocations])

def ap_state(measurements,tr,ap_keys,compositions,training_ids,primary=None):
    groups=[];cursor=2*len(ap_keys)+len(compositions)
    for j,composition in enumerate(compositions):
        family=triangle_family(composition,primary=tuple(composition)==tuple(primary or ()));keys=[k for k,num in family];nums=[num for k,num in family]
        counts=np.array([[measurements[i]['type_counts'].get(num,0) for num in nums] for i in tr],float)
        totals=counts.sum(0)
        if not totals.sum():raise RuntimeError('selected_triangle_without_training_mass')
        k=len(nums)-1;group=dict(composition=tuple(composition),keys=keys,numeric_keys=nums,pi=totals/totals.sum(),H=helmert(len(nums)),a_col=2*len(ap_keys)+j,x_cols=np.arange(cursor,cursor+k))
        D=np.array([measurements[i]['D_area_mm2'] for i in tr]);A,p,X=encode_group(counts,D,group);positive=counts.sum(1)>0
        group['training_marginal_ranges']=dict(count_density_min=(counts/D[:,None]).min(0),count_density_max=(counts/D[:,None]).max(0),
            total_density_min=float((counts.sum(1)/D).min()),total_density_max=float((counts.sum(1)/D).max()),amount_min=float(A.min()),amount_max=float(A.max()),
            positive_fraction_min=p[positive].min(0),positive_fraction_max=p[positive].max(0),allocation_min=X.min(0),allocation_max=X.max(0))
        groups.append(group)
        cursor+=k
    raw=ap_raw(measurements,ap_keys,groups);old=legacy_state(raw[:,:2*len(ap_keys)],tr)
    keep=list(old['keep']);mu=list(old['mean']);sd=list(old['scale']);zeros=[]
    for group in groups:
        j=group['a_col'];a=raw[tr,j];s=float(a.std());keep.append(j);mu.append(float(a.mean()));sd.append(s if s>1e-12 else 1.)
        if s<=1e-12:zeros.append(len(keep)-1)
    for group in groups:
        cols=group['x_cols'];x=raw[np.ix_(tr,cols)];m=x.mean(0);var=x.var(0);s=float(np.sqrt(var.mean())) if len(cols) else 0.
        for j,a,v in zip(cols,m,var):
            keep.append(int(j));mu.append(float(a));sd.append(s if s>1e-12 else 1.)
            if v<=1e-24:zeros.append(len(keep)-1)
    state=dict(ap_keys=list(map(int,ap_keys)),groups=groups,keep=np.array(keep,int),mean=np.array(mu),scale=np.array(sd),zero_design_positions=np.array(zeros,int),training_ids=list(training_ids),raw_dimension=raw.shape[1],legacy_projection=old['projection'],
        training_raw_min=raw[tr].min(0),training_raw_max=raw[tr].max(0))
    return state,ap_transform(raw,state)

def ap_transform(raw,st):
    x=(raw[:,st['keep']]-st['mean'])/st['scale'];x[:,st['zero_design_positions']]=0;return x
