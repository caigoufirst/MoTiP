"""Response generator and scorer; truth is never passed to recover_only."""
import numpy as np

def responses(X,teacher_coefficients):
    coeff=np.asarray(teacher_coefficients,dtype=float)
    assert coeff.ndim==2 and coeff.shape[1]==3
    return np.asarray(X,dtype=float)@(.01*coeff).T

def score_answers(answers,teacher_coefficients,families):
    truth=np.sign(np.asarray(teacher_coefficients,dtype=float)).T
    correct=np.asarray(answers)==truth
    families=np.asarray(families)
    byfamily={f:correct[:,families==f].mean(axis=1) for f in sorted(set(families))}
    score=np.stack(list(byfamily.values())).mean(axis=0)
    nonstructural=np.isin(families,['abundance','low_order','null'])
    claimed=(np.asarray(answers)[2,nonstructural]!=0)&np.isfinite(np.asarray(answers)[2,nonstructural])
    # Each of the three nonstructural families receives equal weight.
    fpr=np.mean([claimed[families[nonstructural]==f].mean() for f in ['abundance','low_order','null']])
    return {'score_all_factors':score,'family_correctness':byfamily,'false_structure_claim_rate':float(fpr)}
