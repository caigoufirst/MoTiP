from pathlib import Path
import experiment as e
from methods import *
from scipy.special import logsumexp
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator
ROOT=e.ROOT

def direct_survival(train_eta,test_eta,y,grid):
    times=np.unique(y['time'][y['event']])
    inc=[np.log(np.sum(y['event']&(y['time']==t)))-logsumexp(train_eta[y['time']>=t]) for t in times]
    cumulative=np.logaddexp.accumulate(inc);out=np.ones((len(test_eta),len(grid)))
    for j,t in enumerate(grid):
        pos=np.searchsorted(times,t,side='right')-1
        if pos>=0:
            with np.errstate(over='ignore'):out[:,j]=np.exp(-np.exp(cumulative[pos]+test_eta))
    return out

def slow_c(q,counts=None):
    t=q.time.to_numpy();ev=q.event.to_numpy();risk=q.risk_tau.to_numpy();weight=q.Uno_event_weight.to_numpy()
    counts=np.ones(len(q)) if counts is None else counts;num=den=0.
    for i in np.flatnonzero(weight>0):
        good=(t>t[i])|((t==t[i])&~ev);delta=risk[i]-risk[good];w=weight[i]*counts[i]*counts[good]
        num+=w@((delta>1e-8)+.5*(np.abs(delta)<=1e-8));den+=w.sum()
    return num/den

def aggregate(data,pred,out,grouped=False):
    out.mkdir(parents=True,exist_ok=True);repeats=sorted(pred['repeat'].unique())
    models=pred.model.unique().tolist();n=len(data.y);numer={};denom={};rows=[];secondary=[];calibration=[]
    for r in repeats:
        for name in models:
            q=pred[(pred['repeat']==r)&(pred.model==name)].sort_values('row_index')
            assert np.array_equal(q.row_index,np.arange(n))
            a,b=e.base.pair_matrices(data.y,q.risk_tau.to_numpy(),q.Uno_event_weight.to_numpy());numer[r,name]=a;denom[r,name]=b
            c=float(a.sum()/b.sum());assert abs(c-slow_c(q))<1e-12
            bs=np.array([q[f'brier_{j}'].mean() for j in range(12)])
            rows.append(dict(repeat=r,model=name,C=c,C_Harrell=concordance_index_censored(data.y['event'],data.y['time'],q.risk_tau)[0],
                             Brier_730=float(bs[-1]),IBS=float(np.trapezoid(bs,data.grid)/(data.grid[-1]-data.grid[0]))))
            for j,t in enumerate(data.grid):
                case=q[f'case_weight_{j}'].to_numpy();ctrl=q[f'control_{j}'].to_numpy();risk=1-q[f'survival_{j}'].to_numpy();diff=risk[:,None]-risk[None,:]
                auc=float(np.sum(case[:,None]*ctrl[None,:]*((diff>1e-8)+.5*(np.abs(diff)<=1e-8)))/(case.sum()*ctrl.sum()))
                secondary.append(dict(model=name,repeat=r,time_days=float(t),Brier=float(bs[j]),AUC=auc))
            for k,ix in enumerate(np.array_split(np.argsort(q.risk_tau.to_numpy(),kind='stable'),5)):
                ts,s=kaplan_meier_estimator(data.y['event'][ix],data.y['time'][ix]);j=np.searchsorted(ts,data.tau,side='right')-1
                calibration.append(dict(model=name,repeat=r,quintile=k+1,predicted_risk=float(q.risk_tau.iloc[ix].mean()),KM_risk=float(1-(s[j] if j>=0 else 1.))))
    reps=pd.DataFrame(rows);reps.to_csv(out/'by_repeat.tsv',sep='\t',index=False)
    pd.DataFrame(secondary).to_csv(out/'secondary.tsv',sep='\t',index=False)
    pd.DataFrame(calibration).to_csv(out/'calibration.tsv',sep='\t',index=False)
    rng=np.random.default_rng(20260922)
    if grouped:
        sites,si=np.unique(data.sites,return_inverse=True);ng=len(sites)
        counts=rng.multinomial(ng,np.full(ng,1/ng),size=2000).astype(float)[:,si]
    else:counts=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
    bd={r:np.einsum('bi,bi->b',counts@denom[r,models[0]],counts) for r in repeats};boot={};summary=[]
    assert all((v>0).all() for v in bd.values())
    for name in models:
        assert all(np.array_equal(denom[r,name],denom[r,models[0]]) for r in repeats)
        boot[name]=np.mean([np.einsum('bi,bi->b',counts@numer[r,name],counts)/bd[r] for r in repeats],axis=0)
        lo,hi=np.quantile(boot[name],[.025,.975]);q=reps[reps.model==name]
        summary.append(dict(model=name,C=float(q.C.mean()),CI_low=lo,CI_high=hi,Brier_730=float(q.Brier_730.mean()),IBS=float(q.IBS.mean())))
    summary=pd.DataFrame(summary);summary.to_csv(out/'performance.tsv',sep='\t',index=False)
    np.savez_compressed(out/'paired_bootstrap.npz',**boot)
    cdict=summary.set_index('model').C.to_dict();deltas=[]
    for a,b in comparisons():
        if a not in models or b not in models or a==b:continue
        lo,hi=np.quantile(boot[a]-boot[b],[.025,.975]);ra=reps[reps.model==a].sort_values('repeat').C.to_numpy();rb=reps[reps.model==b].sort_values('repeat').C.to_numpy()
        deltas.append(dict(comparison=a+'-'+b,delta_C=cdict[a]-cdict[b],CI_low=lo,CI_high=hi,positive_repeats=int(np.sum(ra>rb))))
    deltas=pd.DataFrame(deltas);deltas.to_csv(out/'paired_deltas.tsv',sep='\t',index=False)
    for name in [v for v in ['M0_A_SELECT','M1_A_SELECT','M1_B_SELECT'] if v in models]:
        for i in range(3):
            direct=np.mean([slow_c(pred[(pred.model==name)&(pred['repeat']==r)].sort_values('row_index'),counts[i]) for r in repeats])
            assert abs(direct-boot[name][i])<1e-12
    if not grouped:
        previous=pd.read_csv(e.PREV/'results/development/performance.tsv',sep='\t').set_index('model')
        for name in e.BASELINES:
            if name in cdict:assert abs(cdict[name]-previous.loc[name,'C'])<1e-12
    return summary,deltas
