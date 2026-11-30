"""Independent fixture verification of blind recovery and endpoint arithmetic."""
from common import *
from recover_only import recover
from oracle_interface import responses,score_answers
from independent_linear import recover_eigen

def main():
    t=frame(RUN/'protocol/TEACHERS.tsv',keep_default_na=False);coef=t[['bA','bL','bT']].to_numpy(float)
    assert set(t.family)=={'abundance','low_order','structure','mixed','null'}
    assert len(t[t.teacher_id.eq('NULL')])==1 and not coef[t.teacher_id.eq('NULL')].any()
    fixtures={
        'full_rank':np.array([[1.,0,0],[0,1,0],[0,0,1],[1,2,3],[-1,1,.5]]),
        'abundance_low_order_only':np.array([[1.,0,0],[0,1,0],[1,1,0],[2,-1,0],[0,0,0]]),
        'structure_identifiable_rank2':np.array([[1.,1,0],[0,0,1],[2,2,0],[0,0,2],[0,0,0]]),
        'collinear_abundance_structure':np.array([[1.,0,1],[2,0,2],[-1,0,-1],[0,0,0],[0,0,0]]),
        'all_zero':np.zeros((5,3)),
        'empty_query_slots':np.empty((0,3)),
        'relative_cutoff':np.array([[1.,0,0],[0,1e-9,0],[0,0,1e-10],[0,0,0],[0,0,0]])}
    receipts=[]
    for name,X in fixtures.items():
        selected_coeff=coef if name=='full_rank' else coef[[4]]
        y=responses(X,selected_coeff);r=recover(X,y)
        # Independent 80-digit Gram eigensystem avoids spending an extra SVD budget.
        alternate=recover_eigen(X,y);beta=alternate['beta'];rank=alternate['rank'];identifiable=alternate['identifiable']
        assert rank==r['rank'] and np.array_equal(identifiable,r['identifiable'])
        assert np.allclose(beta,r['beta'],rtol=1e-12,atol=1e-10)
        if name=='full_rank':
            assert r['identifiable'].all() and np.array_equal(r['answers'],np.sign(coef).T)
            assert np.max(abs(r['beta']-.01*coef.T))<=1e-10
            score=score_answers(r['answers'],coef,t.family)
            assert len(score['family_correctness'])==5
            assert np.array_equal(score['score_all_factors'],np.ones(3))
            assert score['false_structure_claim_rate']==0.
        if name in ['all_zero','collinear_abundance_structure','empty_query_slots']:assert not r['identifiable'][2]
        if name=='structure_identifiable_rank2':assert r['identifiable'][2] and not r['identifiable'][0]
        np.savez_compressed(RUN/'inputs'/('fixture_'+name+'.npz'),X=X,y=y,**{k:v for k,v in r.items() if isinstance(v,np.ndarray)})
        receipts.append(dict(fixture=name,rank=r['rank'],identifiable=r['identifiable'].tolist(),passed=True,recipes=len(selected_coeff)))
    solver=(RUN/'code/recover_only.py').read_text()
    assert all(s not in solver for s in ['TEACHERS.tsv','teacher_id','bA','bL','bT','read_csv','read_text'])
    # Nonmonotone risk response; area minimum is among actual queried hits only.
    area=np.array([0,.002,.004,.009,.02]);risk=np.array([0,.0005,.0011,-.0001,-.002])
    hit=np.flatnonzero(abs(risk)>=.001);a_star=float(min(area[hit]));score=1-a_star/.025
    assert a_star==.004 and abs(score-.84)<1e-12
    assert not (abs(np.array([0.,.0009]))>=.001).any()
    js(OUT/'ORACLE_INTERFACE_TEST.json',dict(passed=True,at=now(),fixtures=receipts,truth_blind_solver=True,
        correct_null_truth=True,rank_and_coordinate_identifiability_independently_checked=True,
        family_count=t.family.nunique(),teacher_count=len(t),primary_noise=0,independent_B_nonmonotone_fixture=True))
    path=OUT/'ENGINE_FIXTURE_ATTEMPTS.json'
    attempt_log=read(path) if path.exists() else dict(attempts=[],fixture_SVD_total=0,fixture_numeric_rule_recovery_total=0)
    recipes=sum(r['recipes'] for r in receipts)
    attempt_log['attempts'].append(dict(at=now(),fixture_systems=len(receipts),production_SVDs=len(receipts),independent_high_precision_eigensystems=len(receipts),
        production_numeric_rule_recoveries=recipes,independent_numeric_rule_recoveries=recipes,status='passed'))
    attempt_log['fixture_SVD_total']+=len(receipts);attempt_log['fixture_numeric_rule_recovery_total']+=2*recipes
    js(path,attempt_log)
    say('ORACLE_FIXTURES_COMPLETE',fixtures=len(receipts))

if __name__=='__main__':main()
