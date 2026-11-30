"""Frozen descriptive associations; never used for representations or prediction."""
from runtime import *
f=legacy();np=f.np;pd=f.pd
from scipy.stats import rankdata

def bh(p):
    p=np.asarray(p,float);order=np.argsort(p);q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty(len(p));out[order]=np.minimum(1,q);return out

def statistic(y,g,k,continuous):
    n=np.bincount(g,minlength=k).astype(float)
    if continuous:
        centered=y-y.mean();s=np.bincount(g,weights=centered,minlength=k)
        return float(np.sum(np.divide(s*s,n,out=np.zeros(k),where=n>0)))
    count=np.zeros((k,int(y.max())+1));np.add.at(count,(g,y),1)
    expected=n[:,None]*count.sum(0)[None,:]/len(y)
    return float(np.sum(np.divide((count-expected)**2,expected,out=np.zeros_like(expected),where=expected>0)))

def associations(d,assigned,out):
    policy=read(ROOT/'protocol/interpretation_details.json');cohort=pd.read_csv(ROOT/'inputs/cohort.tsv',sep='\t')
    assert cohort.patient_id.tolist()==list(d.patients.index)
    labels=np.asarray(assigned,int);k=int(labels.max())+1;records=[];descriptive=[]
    for variable in ['age','male','stage']:
        series=cohort[variable];valid=series.notna().to_numpy();g=labels[valid]
        if variable=='age':y=rankdata(series[valid].to_numpy(float));continuous=True
        else:y=pd.Categorical(series[valid]).codes.astype(int);continuous=False
        observed=statistic(y,g,k,continuous);p=None
        if len(np.unique(g))>=2 and len(np.unique(y))>=2:
            rng=np.random.default_rng(seed_for(variable,'atlas_clinical_permutation',seed=policy['seed']))
            exceed=sum(statistic(y,rng.permutation(g),k,continuous)>=observed-1e-12 for _ in range(policy['permutations']))
            p=(exceed+1)/(policy['permutations']+1)
        records.append(dict(variable=variable,n=int(valid.sum()),missing=int((~valid).sum()),statistic=observed,p=p,
            reason=None if p is not None else 'single_ecotype_or_constant_variable',exploratory=True))
        for group in range(k):
            x=series[(labels==group)&valid]
            if variable=='age':descriptive.append(dict(ecotype=f'E{group+1:02d}',variable=variable,n=len(x),median=float(x.median()) if len(x) else None,q25=float(x.quantile(.25)) if len(x) else None,q75=float(x.quantile(.75)) if len(x) else None))
            else:
                for level,count in x.astype(str).value_counts().items():descriptive.append(dict(ecotype=f'E{group+1:02d}',variable=variable,level=level,n=int(count),denominator=len(x)))
    valid=[i for i,q in enumerate(records) if q['p'] is not None]
    for i,q in zip(valid,bh([records[i]['p'] for i in valid])):records[i]['BH_q']=float(q)
    survival=[]
    for group in range(k):
        ix=np.flatnonzero(labels==group);y=d.y[ix];s=1.;points=[dict(ecotype=f'E{group+1:02d}',time=0.,S=1.,at_risk=len(ix),events=0)]
        for t in np.unique(y['time'][y['event']]):
            risk=int(np.sum(y['time']>=t));events=int(np.sum((y['time']==t)&y['event']));s*=1-events/risk
            points.append(dict(ecotype=f'E{group+1:02d}',time=float(t),S=s,at_risk=risk,events=events))
        survival.extend(points)
    pd.DataFrame(records).to_csv(out/'clinical_associations.tsv',sep='\t',index=False)
    pd.DataFrame(descriptive).to_csv(out/'clinical_descriptive.tsv',sep='\t',index=False)
    pd.DataFrame(survival).to_csv(out/'exploratory_KM_coordinates.tsv',sep='\t',index=False)
    write(out/'clinical_associations.json',dict(policy=policy,results=records,label='atlas_descriptive_full_development',
        prediction_use=False,survival_curves_descriptive_only=True,survival_hypothesis_test=False))
    return records
