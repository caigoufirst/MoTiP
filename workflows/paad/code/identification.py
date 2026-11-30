"""Fixed fifteen-rule identification and shared-baseline Gaussian simulations."""
from collections import Counter
import numpy as np
from algorithms.decoder_primitives import recover
from algorithms.noise_decoder import prepare,apply
from algorithms.noise_primitives import generate
from operators import factors

SIGMAS=np.array([0.,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,.001])
FACTORS=['A','L','T']

def teachers():
    rows=[]
    for factor,family in enumerate(['abundance','low_order','structure']):
        for sign,name in [(1,'POS'),(-1,'NEG')]:
            b=np.zeros(3);b[factor]=sign
            rows.append(dict(teacher_id=FACTORS[factor]+'_'+name,family=family,coefficients=b*.01))
    for factor in [0,1]:
        for a,an in [(-1,'N'),(1,'P')]:
            for t,tn in [(-1,'N'),(1,'P')]:
                b=np.zeros(3);b[factor]=a;b[2]=t
                rows.append(dict(teacher_id=FACTORS[factor]+'T_'+an+tn,family='mixed',coefficients=b*.01))
    rows.append(dict(teacher_id='NULL',family='null',coefficients=np.zeros(3)));assert len(rows)==15
    return rows

def factor_scale(measurements,training_ids,primary):
    if primary is None:return dict(available=False,reason='no_training_candidate',training_ids=sorted(training_ids))
    x=np.array([factors(m,primary['source_state'],primary['recipient_state']) for m in measurements])
    iqr=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0);sd=x.std(0);scale=np.where(iqr>0,iqr,sd)
    return dict(available=bool((scale>0).all()),reason=None if (scale>0).all() else 'training_factor_unestimable',
        training_ids=list(training_ids),values=x,scale=scale,iqr=iqr,sd=sd,method='patient_equal_IQR_else_population_SD')

def designs(plan,state_factors,scale):
    if not plan.get('eligible') or not scale.get('available'):return []
    base=plan['baseline_state_id'];basefactor=np.asarray(state_factors[base]);sd=np.asarray(scale['scale'])
    arms=[dict(method=k,seed=0,queries=v) for k,v in plan['queries'].items()]
    control=plan.get('controls',{})
    arms += [a for a in control.get('arms',[]) if a['method']!='L-edge' or control['L_supported']]
    out=[]
    for arm in arms:
        assert len(arm['queries'])==5
        for prefix in range(1,6):
            selected=[];legacy=[];seen=set();delta=[];legacy_x=[]
            for q in arm['queries'][:prefix]:
                sid=q.get('state_id')
                if not sid or sid==base or sid in seen:continue
                seen.add(sid)
                if sid not in state_factors:raise RuntimeError('technical_missing_query_state:'+sid)
                x=(np.asarray(state_factors[sid])-basefactor)/sd
                selected.append(sid);delta.append(x)
                if np.any(x!=0):legacy.append(sid);legacy_x.append(x)
            out.append(dict(method=arm['method'],seed=arm['seed'],prefix=prefix,state_ids=selected,legacy_state_ids=legacy,
                X=np.asarray(delta).reshape(-1,3),legacy_X=np.asarray(legacy_x).reshape(-1,3),logical_queries=prefix,
                unique_nonbaseline_observations=len(selected),no_action_or_unavailable_slots=sum(not q.get('state_id') or q['state_id']==base for q in arm['queries'][:prefix])))
    return out

def family_weights(families):
    counts=Counter(families);return np.array([1/(len(counts)*counts[f]) for f in families])

def summarize(ans,beta,lo,hi,ident,coeff,families):
    """Truth enters only this scoring function, never the blind decoder."""
    truth=np.sign(coeff).T[:,:,None];actual=coeff.T[:,:,None];weights=family_weights(families)
    determined=np.isin(ans,[-1,0,1]);correct=ans==truth
    score=np.sum(correct*weights[None,:,None],axis=1);cover=np.sum(determined*weights[None,:,None],axis=1)
    uncertain=np.sum((ans==2)*weights[None,:,None],axis=1);nonident=np.sum((ans==3)*weights[None,:,None],axis=1)
    fw=weights*np.isin(families,['abundance','low_order','null']);fw/=fw.sum();fpr=np.sum(np.isin(ans[2],[-1,1])*fw[:,None],axis=0)
    rows=[]
    for k,factor in enumerate(FACTORS):
        zeros=truth[k,:,0]==0;zw=weights*zeros;zw/=zw.sum();nz=~zeros;nw=weights*nz;nw/=nw.sum()
        confusion=np.sum(((ans[k]==-truth[k])&nz[:,None])*nw[:,None],axis=0);error=beta[k]-actual[k]
        mse=float(np.mean(np.sum(error**2*weights[:,None],axis=0))) if ident[k] else np.nan
        rows.append(dict(factor=factor,accuracy=float(score[k].mean()),algebraic_identifiability=float(ident[k]),determined_coverage=float(cover[k].mean()),
            conditional_accuracy=float(score[k].sum()/cover[k].sum()) if cover[k].sum() else np.nan,
            uncertain_fraction=float(uncertain[k].mean()),nonidentifiable_fraction=float(nonident[k].mean()),
            near_zero_fraction=float(np.mean(np.sum((ans[k]==0)*weights[:,None],axis=0))),
            true_zero_identification=float(np.mean(np.sum((ans[k]==0)*zw[:,None],axis=0))),sign_confusion=float(confusion.mean()),
            false_structure_claim_rate=float(fpr.mean()) if k==2 else np.nan,coefficient_mse=mse,
            coefficient_RMSE=float(np.sqrt(mse)),coefficient_bias=float(np.mean(np.sum(error*weights[:,None],axis=0))) if ident[k] else np.nan,
            coefficient_CI_coverage=float(np.mean(np.sum(((lo[k]<=actual[k])&(hi[k]>=actual[k]))*weights[:,None],axis=0))) if ident[k] else np.nan))
    return rows,np.stack([score.mean(0),score[2],cover[2],fpr,uncertain[2],nonident[2]])

def simulate(patient,plan,state_factors,scale,repeats=512):
    dl=designs(plan,state_factors,scale)
    if not dl:return dict(available=False,reason='not_operable_or_training_factor_scale_unavailable',designs=[]),{},[],[],[]
    tt=teachers();coeff=np.array([r['coefficients'] for r in tt]);families=np.array([r['family'] for r in tt]);tids=[r['teacher_id'] for r in tt]
    base=plan['baseline_state_id'];sids=[base]+sorted({s for d in dl for s in d['state_ids']});index={s:i for i,s in enumerate(sids)}
    dx=np.array([(np.asarray(state_factors[s])-np.asarray(state_factors[base]))/np.asarray(scale['scale']) for s in sids]);mu=dx@coeff.T
    z=generate(patient,tids,sids,repeats);eps=z-z[:1];assert not eps[0].any()
    summaries=[];rule_rows=[];solvers=[];replicates=[];answer_arrays=[];beta_mean=[];beta_noise=[];covariances=[]
    for d in dl:
        X=d['X'];m=len(X);prepared=prepare(X,np.eye(m)+np.ones((m,m)));ix=[index[s] for s in d['state_ids']]
        y0=mu[ix].reshape(m,15);old=recover(d['legacy_X'],d['legacy_X']@coeff.T)
        # Adding exact zero-factor nonbaseline rows cannot change noiseless truth.
        augmented=recover(X,y0)
        assert np.array_equal(old['answers'],augmented['answers'],equal_nan=True)
        beta_mean.append(prepared['H']@y0);beta_noise.append((prepared['H']@eps[ix].reshape(m,15*repeats)).reshape(3,15,repeats));covariances.append(prepared['V'])
        per_sigma=[];answers=[];meta={k:d[k] for k in ['method','seed','prefix']}
        for sigma in SIGMAS:
            if sigma==0:
                beta=np.repeat(old['beta'][:,:,None],repeats,axis=2);ans=np.repeat(np.where(np.isfinite(old['answers']),old['answers'],3).astype(np.int8)[:,:,None],repeats,axis=2)
                lo=beta.copy();hi=beta.copy();ident=old['identifiable']
            else:
                y=(y0[:,:,None]+sigma*eps[ix]).reshape(m,15*repeats);b,a,l,h=apply(prepared,y,sigma)
                beta=b.reshape(3,15,repeats);ans=a.reshape(3,15,repeats);lo=l.reshape(3,15,repeats);hi=h.reshape(3,15,repeats);ident=prepared['identifiable']
            sm,rep=summarize(ans,beta,lo,hi,ident,coeff,families);per_sigma.append(rep);answers.append(ans)
            summaries += [dict(patient_id=patient,**meta,sigma=float(sigma),**r) for r in sm]
            for k,factor in enumerate(FACTORS):
                for j,t in enumerate(tt):
                    ar=ans[k,j];error=beta[k,j]-coeff[j,k]
                    rule_rows.append(dict(patient_id=patient,**meta,sigma=float(sigma),factor=factor,teacher_id=t['teacher_id'],family=t['family'],
                        identifiable=bool(ident[k]),accuracy=float(np.mean(ar==np.sign(coeff[j,k]))),negative=float(np.mean(ar==-1)),near_zero=float(np.mean(ar==0)),
                        positive=float(np.mean(ar==1)),uncertain=float(np.mean(ar==2)),nonidentifiable=float(np.mean(ar==3)),
                        coefficient_mse=float(np.mean(error**2)) if ident[k] else np.nan,
                        coefficient_CI_coverage=float(np.mean((lo[k,j]<=coeff[j,k])&(hi[k,j]>=coeff[j,k]))) if ident[k] else np.nan))
        answer_arrays.append(np.stack(answers));replicates.append(np.stack(per_sigma))
        solvers.append(dict(patient_id=patient,**meta,rank=prepared['rank'],condition=prepared['condition'],singular_values=prepared['singular_values'],
            identifiable=prepared['identifiable'],coordinate_residual=prepared['coordinate_residual'],unique_observations=m,logical_queries=d['logical_queries']))
    arrays=dict(state_ids=np.array(sids),teacher_ids=np.array(tids),standard_normal=z,delta_X=dx,true_delta_g=mu,
        answers=np.stack(answer_arrays),replicate_metrics=np.stack(replicates),beta_mean=np.array(beta_mean),beta_noise_unit=np.array(beta_noise),covariance_unit=np.array(covariances),sigmas=SIGMAS)
    record=dict(available=True,designs=dl,patient_id=patient,repeats=repeats,master_seed=2026101924,baseline_state_id=base,
        distinct_physical_states=len(sids),gaussian_draws=int(z.size),decoder_truth_access=False,teacher_family_weighting='five_equal_families',
        metrics=['all_factor_accuracy','T_accuracy','T_determined_coverage','T_false_structure_claim_rate','T_uncertain','T_nonidentifiable'])
    return record,arrays,summaries,rule_rows,solvers
