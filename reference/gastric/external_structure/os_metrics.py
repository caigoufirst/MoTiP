"""Frozen external-censoring OS estimators; no prediction fitting or time search.

The reverse KM tie ordering, tau-exclusive Uno anchors, and tied-risk tolerance
match sksurv.metrics.concordance_index_ipcw. Brier uses S(730), event<=730,
control>730; only censor probabilities used by an estimator are requested.
"""
from common4 import *
TAU=730.;TIED_TOL=1e-8

def prepare(time,event,risk):
    t=np.asarray(time,float);e=np.asarray(event,bool);r=np.asarray(risk,float)
    assert t.ndim==e.ndim==r.ndim==1 and len(t)==len(e)==len(r)
    assert np.isfinite(t).all() and (t>=0).all() and np.isfinite(r).all()
    u,group=np.unique(t,return_inverse=True)
    pair=e[:,None]&((t[None,:]>t[:,None])|((t[None,:]==t[:,None])&~e[None,:]))
    delta=r[:,None]-r[None,:];score=pair*((delta>TIED_TOL)+.5*(abs(delta)<=TIED_TOL))
    return dict(t=t,e=e,r=r,u=u,group=group,pair=pair.astype(float),score=score)

def km_arrays(d,counts,reverse=False):
    c=np.asarray(counts,float);group=d['group'];m=len(d['u'])
    n=np.bincount(group,weights=c,minlength=m);dead=np.bincount(group,weights=c*d['e'],minlength=m)
    at=np.cumsum(n[::-1])[::-1];removed=n-dead if reverse else dead;den=at-dead if reverse else at
    hazard=np.divide(removed,den,out=np.zeros_like(removed),where=den>0)
    assert (hazard>=0).all() and (hazard<=1+1e-14).all()
    surv=np.cumprod(1-np.minimum(hazard,1.))
    return d['u'],surv,n,at,dead

def step(times,values,q):
    q=np.asarray(q,float);j=np.searchsorted(times,q,side='right')-1
    out=np.ones(q.shape,float);valid=j>=0;out[valid]=values[j[valid]];return out

def km730(d,counts,tau=TAU):
    u,s,n,at,dead=km_arrays(d,counts)
    active=n>0
    if not active.any():return np.nan
    # Do not extend a positive final survival beyond the observed support.
    if u[active][-1]<tau and s[active][-1]>0:return np.nan
    return float(step(u,s,[tau])[0])

def weighted_c(d,counts,anchor_weights):
    counts=np.asarray(counts,float);a=counts*np.asarray(anchor_weights,float)
    den=float(a@(d['pair']@counts))
    if den<=0:return np.nan,0.
    return float(a@(d['score']@counts)/den),den

def evaluate(d,counts=None,survival730=None,tau=TAU):
    counts=np.ones(len(d['t'])) if counts is None else np.asarray(counts,float)
    total=counts.sum();assert total>0
    t,e=d['t'],d['e'];s=1-d['r'] if survival730 is None else np.asarray(survival730,float)
    assert ((0<=s)&(s<=1)).all()
    u,g,n,at,dead=km_arrays(d,counts,reverse=True);gtau=float(step(u,g,[tau])[0]);present=counts>0
    supported=bool(np.any(present&(t>=tau)))
    out=dict(n=int(total),events=int(counts@e),at_risk730=int(counts@(t>=tau)),G730=gtau,Uno_C730=np.nan,Brier730=np.nan,KM_risk730=np.nan,mean_predicted_risk=float(counts@d['r']/total),calibration_difference=np.nan,Uno_status='NA_no_730_support' if not supported else 'NA_G730_zero' if gtau<=0 else 'NA_no_weighted_comparable_pairs',Brier_status='NA_no_730_support' if not supported else 'NA_G730_zero' if gtau<=0 else 'pending',calibration_status='NA_no_730_support' if not supported else 'NA_G730_zero' if gtau<=0 else 'pending')
    hc,hpairs=weighted_c(d,counts,np.ones(len(t)));out.update(Harrell_C=hc,Harrell_status='estimable' if np.isfinite(hc) else 'NA_no_comparable_pairs',Harrell_comparable_pairs=hpairs)
    if not supported or gtau<=0:return out
    # Uno anchors strictly before tau; retain later subjects as comparators.
    anchors=e&(t<tau)&present;weights=np.zeros(len(t));ga=step(u,g,t[anchors])
    if (ga<=0).any():out['Uno_status']='NA_required_censor_probability_zero'
    else:
        weights[anchors]=1/ga**2;value,pairs=weighted_c(d,counts,weights)
        out.update(Uno_C730=value,Uno_status='estimable' if np.isfinite(value) else 'NA_no_weighted_comparable_pairs',Uno_weighted_comparable_pairs=pairs,Uno_max_anchor_weight=float(weights.max(initial=0)))
    cases=e&(t<=tau)&present;controls=(t>tau)&present;gc=step(u,g,t[cases]);bw=np.zeros(len(t))
    if (gc<=0).any():out['Brier_status']='NA_required_censor_probability_zero'
    else:
        bw[cases]=1/gc;bw[controls]=1/gtau
        err=np.zeros(len(t));err[cases]=s[cases]**2;err[controls]=(1-s[controls])**2
        out.update(Brier730=float(counts@(bw*err)/total),Brier_status='estimable',Brier_weight_sum=float(counts@bw),Brier_effective_sample_size=float((counts@bw)**2/(counts@(bw**2))) if counts@(bw**2)>0 else np.nan,Brier_max_weight=float(bw.max(initial=0)),Brier_max_weight_share=float(bw.max(initial=0)/(counts@bw)) if counts@bw>0 else np.nan,early_censored_not_assigned_survival=int(counts@((~e)&(t<=tau))))
    observed=1-km730(d,counts,tau)
    out.update(KM_risk730=observed,calibration_difference=out['mean_predicted_risk']-observed,calibration_status='estimable' if np.isfinite(observed) else 'NA_no_KM_support')
    return out

def bins(risk):
    r=np.asarray(risk,float);cuts=np.unique(np.quantile(r,np.linspace(0,1,6)))
    labels=np.searchsorted(cuts[1:-1],r,side='right') if len(cuts)>1 else np.zeros(len(r),int)
    return cuts,labels

def bootstrap(time,event,risk,patient_ids,survival730=None,replicates=10000,seed=2026102601,calibration=True):
    ids=np.asarray(patient_ids,str);order=np.argsort(ids);ids=ids[order]
    d=prepare(np.asarray(time)[order],np.asarray(event)[order],np.asarray(risk)[order]);s=None if survival730 is None else np.asarray(survival730)[order]
    cuts,group=bins(d['r']);point=evaluate(d,survival730=s);rng=np.random.default_rng(seed)
    names=['Uno_C730','Brier730','Harrell_C','KM_risk730','mean_predicted_risk','calibration_difference'];draws=np.full((replicates,len(names)),np.nan);groups=sorted(set(group)) if calibration else [];caldraw=np.full((replicates,len(groups)),np.nan);indices=np.empty((replicates,len(ids)),np.int32)
    for b in range(replicates):
        ii=rng.integers(0,len(ids),len(ids));indices[b]=ii;c=np.bincount(ii,minlength=len(ids));value=evaluate(d,c,s)
        draws[b]=[value[k] for k in names]
        for j,g in enumerate(groups):
            cc=c*(group==g)
            if cc.sum():caldraw[b,j]=1-km730(d,cc)
    estimates=[]
    statuses={'Uno_C730':'Uno_status','Brier730':'Brier_status','Harrell_C':'Harrell_status','KM_risk730':'calibration_status','mean_predicted_risk':None,'calibration_difference':'calibration_status'}
    for j,k in enumerate(names):
        a=draws[:,j];good=np.isfinite(a);ci=np.quantile(a[good],[.025,.975]) if good.any() and np.isfinite(point[k]) else [np.nan,np.nan]
        estimates.append(dict(metric=k,value=point[k],lower=float(ci[0]),upper=float(ci[1]),confidence=.95,status=point[statuses[k]] if statuses[k] else 'estimable',bootstrap_defined=int(good.sum()),bootstrap_undefined=int((~good).sum()),bootstrap_undefined_fraction=float((~good).mean()),bootstrap_replicates=replicates,seed=seed,censoring_KM_reestimated_each_replicate=True))
    calibration=[]
    for j,g in enumerate(groups):
        c=(group==g).astype(int);obs=1-km730(d,c);a=caldraw[:,j];good=np.isfinite(a);ci=np.quantile(a[good],[.025,.975]) if good.any() and np.isfinite(obs) else [np.nan,np.nan]
        calibration.append(dict(group=int(g)+1,n=int(c.sum()),events=int(c@d['e']),at_risk730=int(c@(d['t']>=TAU)),mean_predicted_risk=float(d['r'][group==g].mean()),KM_risk730=obs,lower=float(ci[0]),upper=float(ci[1]),confidence=.95,CI_method='patient_bootstrap_fixed_prediction_bins',defined_replicates=int(good.sum()),undefined_replicates=int((~good).sum())))
    return dict(point=point,estimates=estimates,calibration=calibration,cuts=cuts,patient_ids=ids,indices=indices,draws=draws,metric_names=names,calibration_draws=caldraw)

def independent_library_comparison(time,event,risk,tau=TAU):
    """Reference only: isolated, SHA-bound sksurv wheel, original env unchanged."""
    sys.path.insert(0,str(RUN/'vendor_reference'))
    from sksurv.metrics import concordance_index_ipcw,brier_score,concordance_index_censored
    from sksurv.util import Surv
    t=np.asarray(time,float);e=np.asarray(event,bool);r=np.asarray(risk,float);y=Surv.from_arrays(e,t);out={}
    for name,fn in [('Uno_C730',lambda:concordance_index_ipcw(y,y,r,tau=tau)[0]),('Harrell_C',lambda:concordance_index_censored(e,t,r)[0])]:
        try:out[name]=dict(value=float(fn()),status='estimated')
        except (ValueError,ZeroDivisionError) as ex:out[name]=dict(value=None,status='undefined',reason=str(ex))
    # Historical common.py administratively encodes post-tau observations at
    # nextafter(tau,+inf), with event=False, for Brier's test horizon validation.
    yc=y.copy();late=yc['time']>tau;yc['time'][late]=np.nextafter(float(tau),np.inf);yc['event'][late]=False
    try:out['Brier730']=dict(value=float(brier_score(y,yc,(1-r)[:,None],[tau])[1][0]),status='estimated')
    except ValueError as ex:out['Brier730']=dict(value=None,status='undefined',reason=str(ex))
    return out
