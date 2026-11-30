#!/usr/bin/env python3
"""Validate the complete simulated recovery path including empty queries."""
from local_method.runtime import *
single_threads()
import numpy as np
from local_method.identification_analysis import evaluate,mapping
from local_method.structural_queries import factor_scale
from local_method.noise import generate


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[23] if len(allowed)>23 else allowed[-1]});os.nice(10)
    checks=[]
    def ck(name,test):
        checks.append(dict(name=name,passed=bool(test)))
        if not test:raise AssertionError(name)
    factors={k:dict(zip(('A','L','T'),v)) for k,v in {'base':[1,2,.2],'a':[2,2,.2],'l':[1,3,.2],'t':[1,2,.7]}.items()}
    scale=factor_scale([{'A':i,'L':2*i,'T':i/2} for i in range(12)],[f'SYNTHETIC_{i}' for i in range(12)])
    design=[dict(method='M-ID',seed=0,queries=[dict(state_id=k) for k in ['base','a','a','l','t']]),
            dict(method='W-ID',seed=0,queries=[dict(state_id='base')]*5),
            dict(method='FAILURE',seed=0,queries=[dict(state_id='missing',technical_failure=True)]+[dict(state_id='base')]*4)]
    identity=object_sha(dict(validator=artifact(__file__),implementation=artifact(WORK/'code/local_method/identification_analysis.py')))
    root=WORK/'datasets/identification_validation'/identity
    result=evaluate('SYNTHETIC_RECOVERY','base',factors,design,scale,root)
    records=result['scores']
    empty=[r for r in records if r['method']=='W-ID' and r.get('sigma')==0.]
    ck('all_no_action_slots_are_rank_zero_and_not_correct_zero_claims',len(empty)==5 and all(r['rank']==0 and r['T_correctness']==0 and r['structure_answer_coverage']==0 for r in empty))
    r=next(r for r in records if r['method']=='M-ID' and r['prefix']==5 and r.get('sigma')==0.)
    ck('three_independent_factor_queries_recover_all_15_rules',r['rank']==3 and all(r[k]==1 for k in ('A_correctness','L_correctness','T_correctness')) and r['false_structure_claim_rate']==0)
    ck('duplicate_physical_state_is_one_observation',all(r['unique_physical_states']==1 for r in records if r['method']=='M-ID' and r['prefix']==3 and 'unique_physical_states' in r))
    ck('technical_missing_never_zeroed',all(r['status']=='technical_missing' and 'T_correctness' not in r for r in records if r['method']=='FAILURE'))
    x=np.array([[1.,2.,3.],[2.,2.,4.]])
    ck('nonlinear_mapping_before_differencing',not np.allclose(mapping(x,'saturation')[1]-mapping(x,'saturation')[0],mapping(x[1:]-x[:1],'saturation')[0]))
    z=generate('SYNTHETIC_RECOVERY',['one'],['base','a'],8);z2=generate('SYNTHETIC_RECOVERY',['one'],['a','base'],8)
    ck('canonical_noise_independent_of_state_order',np.array_equal(z,z2[::-1]))
    before=artifact(root/'decoder_matrices.pkl');again=evaluate('SYNTHETIC_RECOVERY','base',factors,design,scale,root)
    ck('receipt_reuse_without_new_noise_or_decoder',before==artifact(root/'decoder_matrices.pkl') and again==result)
    atomic_json(WORK/'audit/IDENTIFICATION_ANALYSIS_VALIDATION.json',dict(at=now(),passed=True,checks=checks,code=artifact(WORK/'code/local_method/identification_analysis.py'),validator=artifact(__file__),real_patients_or_survival_models=0))
    log('identification_analysis_passed',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/IDENTIFICATION_ANALYSIS_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
