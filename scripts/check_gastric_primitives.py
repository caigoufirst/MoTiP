#!/usr/bin/env python3
"""Exercise archived gastric decoders without importing historical launchers."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True

def load(name,relative):
    spec=importlib.util.spec_from_file_location(name,ROOT/relative)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import numpy as np
    recovery=load('gastric_recovery','reference/gastric/identification_efficiency/recover_only.py')
    decoder=load('gastric_gls','reference/gastric/query_noise/decoder.py')
    noise=load('gastric_noise','reference/gastric/query_noise/noise.py')
    nonlinear=load('gastric_nonlinear_decoder','reference/gastric/nonlinear/decoder.py')
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(dict(name=name,passed=True))
    X=np.array([[1,0,0],[0,1,0],[0,0,1],[1,2,3],[-1,1,2]],float)
    beta=np.array([[.01,0],[-.02,.03],[.04,-.02]])
    Y=X@beta
    r=recovery.recover(X,Y)
    check('full_rank_known_coefficients_and_signs',np.allclose(r['beta'],beta,atol=1e-12) and np.array_equal(r['answers'],np.sign(beta)))
    rank2=recovery.recover(X[:2],Y[:2])
    check('missing_coordinate_abstains',rank2['rank']==2 and np.isnan(rank2['answers'][2]).all())
    zero=recovery.recover(np.zeros((5,3)),np.zeros((5,2)))
    check('zero_design_abstains_for_every_coordinate',zero['rank']==0 and np.isnan(zero['answers']).all())
    C=np.eye(5)+np.ones((5,5))
    p=decoder.prepare(X,C)
    independent=np.linalg.solve(X.T@np.linalg.solve(C,X),X.T@np.linalg.solve(C,np.eye(5)))
    check('GLS_matches_independent_normal_equations',np.allclose(p['H'],independent,atol=1e-12))
    bb,answers,_,_=decoder.apply(p,Y,0.)
    check('zero_noise_recovers_signs_without_truth_argument',np.allclose(bb,beta,atol=1e-12) and np.array_equal(answers,np.sign(beta)))
    nr=nonlinear.prepare(X,C)
    check('nonlinear_study_uses_same_blind_numeric_decoder',np.allclose(nr['H'],p['H'],atol=1e-12))
    a=noise.generate('SYNTHETIC',['RULE_A'],['original','edit','edit'],32)
    b=noise.generate('SYNTHETIC',['RULE_A'],['edit','original'],32)
    check('same_physical_state_reuses_noise',np.array_equal(a[1],a[2]) and np.array_equal(a[1],b[0]))
    check('state_order_does_not_change_baseline_noise',np.array_equal(a[0],b[1]) and not np.array_equal(a[0],a[1]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=True,checks=checks,scope='Synthetic checks of archived gastric decoder/noise primitives; no patient replay'),indent=2)+'\n')
    print(f'Gastric primitives: {len(checks)} checks passed')

if __name__=='__main__':
    main()
