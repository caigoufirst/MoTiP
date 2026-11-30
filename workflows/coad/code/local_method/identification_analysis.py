"""Blind factor recovery, shared-state noise and registered nonlinear maps.

All graph states and training factor scales must be committed before entry.
This module never accesses a survival model and never selects a query.
"""
from .runtime import *
single_threads()
import numpy as np
from .query_design import teachers
from .oracle_interface import responses,score_answers
from .recover_only import recover
from .noise import generate
from .noise_decoder import prepare,apply

SIGMA=np.array([1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3])


def mapping(x,name):
    x=np.asarray(x,float)
    if name=='linear':return x
    if name=='saturation':return np.tanh(x)
    if name=='interaction':return np.column_stack([x[:,0],x[:,1],x[:,2]*(1+.5*np.tanh(x[:,0]))])
    raise ValueError('Unregistered response mapping')


def noisy_score(answers,coefficients,families):
    """Scores per repetition; uncertainty/nonidentifiability are not zero."""
    truth=np.sign(coefficients).T[:,:,None];correct=answers==truth
    family_scores=np.stack([correct[:,families==f,:].mean(1) for f in sorted(set(families))])
    score=family_scores.mean(0)
    claim=np.isin(answers[2],[-1,1])
    fpr=np.mean([claim[families==f].mean(0) for f in ['abundance','low_order','null']],axis=0)
    return score,fpr


def evaluate(patient_id,baseline_id,factor_values,designs,scale,destination):
    out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    identity=dict(patient_id=patient_id,baseline_id=baseline_id,factor_values=factor_values,designs=designs,scale=scale,
                  code_sha256=sha(__file__),noise_code_sha256=sha(Path(__file__).with_name('noise.py')),decoder_sha256=sha(Path(__file__).with_name('noise_decoder.py')))
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(out/'patient_scores.json')
    if rp.exists():raise ValueError('Committed identification response/input changed')
    if not scale['all_estimable']:
        result=dict(patient_id=patient_id,status='training_factor_scale_not_estimable',scores=[],formal_survival_response=False)
        atomic_json(out/'patient_scores.json',result);atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(out/'patient_scores.json')],scientific_estimable=False,at=now()));return result
    s=np.array([r['scale'] for r in scale['factors']]);rules=teachers();coef=np.array([r['coefficients'] for r in rules]);family=np.array([r['family'] for r in rules])
    all_ids=[baseline_id]+sorted(set(factor_values)-{baseline_id});positions={v:i for i,v in enumerate(all_ids)}
    raw=np.array([[factor_values[k][f] for f in ('A','L','T')] for k in all_ids],float)
    if not np.isfinite(raw).all():raise ValueError('Incomplete measured factor states')
    standardized=raw/s[None,:];noise=generate(patient_id,[r['teacher_id'] for r in rules],all_ids,512)
    np.savez_compressed(out/'shared_observations.npz',state_ids=np.array(all_ids,str),absolute_standardized_factors=standardized,standard_normal=noise,teacher_coefficients=coef)
    scores=[];solvers={}
    for design in designs:
        aliases=design['queries']
        if len(aliases)!=5:raise ValueError('Exactly five logical queries required')
        supported=bool(design.get('supported',True))
        for prefix in range(1,6):
            chosen=[];technical=False
            for q in aliases[:prefix]:
                sid=q.get('state_id')
                if q.get('technical_failure'):technical=True
                if sid and sid!=baseline_id and sid not in chosen:
                    if sid not in positions:technical=True
                    else:chosen.append(sid)
            if technical:
                scores.append(dict(method=design['method'],seed=design['seed'],prefix=prefix,status='technical_missing',supported=supported));continue
            ix=np.array([positions[s] for s in chosen],int)
            for name in ('linear','saturation','interaction'):
                absolute=mapping(standardized,name);X=absolute[ix]-absolute[0];y=responses(X,coef)
                if name=='linear':
                    use=np.any(X!=0,axis=1);rec=recover(X[use],y[use]);score=score_answers(rec['answers'],coef,family)
                    scores.append(dict(method=design['method'],seed=design['seed'],prefix=prefix,map=name,sigma=0.,supported=supported,status='observed',
                        A_correctness=float(score['score_all_factors'][0]),L_correctness=float(score['score_all_factors'][1]),T_correctness=float(score['score_all_factors'][2]),
                        false_structure_claim_rate=score['false_structure_claim_rate'],structure_answer_coverage=float(rec['identifiable'][2]),rank=rec['rank'],unique_physical_states=len(chosen)))
                C=np.eye(len(X))+np.ones((len(X),len(X)));solver=prepare(X,C)
                key=f'{design["method"]}_{design["seed"]}_{prefix}_{name}';solvers[key]=dict(X=X,y=y,H=solver['H'],V=solver['V'],identifiable=solver['identifiable'],state_ids=chosen)
                shared=(noise[ix]-noise[0]).reshape(len(ix),len(rules)*512)
                per_sigma=[];fpr_sigma=[]
                for sigma in SIGMA:
                    beta,answers,lo,hi=apply(solver,y.repeat(512,axis=1)+sigma*shared,float(sigma))
                    answers=answers.reshape(3,15,512);score,fpr=noisy_score(answers,coef,family)
                    coverage=np.isin(answers[2],[-1,0,1]).mean((0,1));per_sigma.append(score[2]);fpr_sigma.append(fpr)
                    scores.append(dict(method=design['method'],seed=design['seed'],prefix=prefix,map=name,sigma=float(sigma),supported=supported,status='observed',
                        A_correctness=float(score[0].mean()),L_correctness=float(score[1].mean()),T_correctness=float(score[2].mean()),
                        false_structure_claim_rate=float(fpr.mean()),structure_answer_coverage=float(coverage),rank=solver['rank'],unique_physical_states=len(chosen),
                        repetitions=512,MC_standard_error=float(score[2].std(ddof=1)/np.sqrt(512))))
                log_sigma=np.log(SIGMA);integrated=np.trapezoid(np.array(per_sigma),x=log_sigma,axis=0)/(log_sigma[-1]-log_sigma[0]);integrated_fpr=np.trapezoid(np.array(fpr_sigma),x=log_sigma,axis=0)/(log_sigma[-1]-log_sigma[0])
                scores.append(dict(method=design['method'],seed=design['seed'],prefix=prefix,map=name,sigma='integrated_log_sigma',supported=supported,status='observed',T_correctness=float(integrated.mean()),
                    false_structure_claim_rate=float(integrated_fpr.mean()),repetitions=512,MC_standard_error=float(integrated.std(ddof=1)/np.sqrt(512))))
                solvers[key]['integrated_structure_correctness_per_repetition']=integrated
    from .model_procedure import dump_pickle
    dump_pickle(out/'decoder_matrices.pkl',solvers)
    result=dict(patient_id=patient_id,status='completed',scores=scores,known_rule_simulation_not_biological_truth=True,survival_forward_calls=0,
                nonlinear_aggregate='equal mean of saturation and interaction integrated scores; linear separate',repetitions=512)
    atomic_json(out/'patient_scores.json',result)
    atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(out/p) for p in ['patient_scores.json','shared_observations.npz','decoder_matrices.pkl']],at=now()))
    return result
