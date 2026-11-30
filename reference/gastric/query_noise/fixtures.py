"""S2 numerical acceptance before the first experimental noise response."""
from common import *
from decoder import prepare,apply,classify
from independent import independent_prepare

def main():
    check_locks();tests=[];solves=0
    matrices={
        'full_rank':np.array([[1.,.2,0.],[0.,2.,.3],[.1,0.,1.],[1.,1.,1.]]),
        'rank_deficient_estimable_A':np.array([[1.,0,0],[0,1.,1.],[2.,1.,1.]]),
        'empty':np.zeros((0,3)),
        'zero_row':np.vstack([np.eye(3),np.zeros(3)]),
        'distinct_physical_identical_X':np.vstack([np.eye(3),[1.,0,0]]),
    }
    rng=np.random.default_rng(202610192400);coef=np.array([[.01,0,-.01],[0,.01,.01]]).T
    for name,X in matrices.items():
        C=np.eye(len(X))+np.ones((len(X),len(X)))
        p=prepare(X,C);ip=independent_prepare(X);solves+=3 if len(X) else 0
        for key in ['H','V']:
            np.testing.assert_allclose(p[key],ip[key],atol=1e-10,rtol=1e-12)
        assert np.array_equal(p['identifiable'],ip['identifiable'])
        y=X@coef;b,ans,lo,hi=apply(p,y,1e-6)
        if p['identifiable'].any():np.testing.assert_allclose(b[p['identifiable']],coef[p['identifiable']],atol=1e-10,rtol=1e-12)
        if name=='rank_deficient_estimable_A':assert p['identifiable'].tolist()==[True,False,False] and np.all(ans[1:]==3)
        if name=='empty':assert np.all(ans==3)
        tests.append(dict(test=name,passed=True,rank=p['rank'],identifiable=p['identifiable']))
    # Known-sigma coverage and theoretical common-baseline covariance, counted only as synthetic fixtures.
    X=matrices['full_rank'];m=len(X);C=np.eye(m)+np.ones((m,m));p=prepare(X,C);solves+=1
    n=100000;z=rng.standard_normal((m+1,n));eps=z[1:]-z[0]
    empirical=np.cov(eps,bias=True);np.testing.assert_allclose(empirical,C,atol=.025,rtol=0)
    sigma=1e-3;y=X@coef[:,:1]+sigma*eps;b,ans,lo,hi=apply(p,y,sigma)
    coverage=((lo<=coef[:,:1])&(hi>=coef[:,:1])).mean(1)
    assert np.all(abs(coverage-.95)<.004)
    tests.append(dict(test='shared_baseline_covariance_and_95pct_CI_coverage',passed=True,
                      fixture_draws=n,empirical_covariance=empirical,theory=C,coverage=coverage))
    # The same baseline subtraction has variance 0; duplicate physical observations are reused, not redrawn.
    duplicate=eps[[0,0]];assert np.array_equal(duplicate[0],duplicate[1])
    beta=np.zeros((3,3));se=np.array([[1e-5,.001,.02]]*3)
    answers,lo,hi=classify(beta,se,np.ones(3,bool))
    assert np.all(answers[:,0]==0) and np.all(answers[:,1:]==2) and np.all((lo<=0)&(hi>=0))
    tests.append(dict(test='contains_zero_near_zero_vs_uncertain',passed=True,answers=answers))
    weight=family_weights(teachers()[2]);assert abs(weight.sum()-1)<1e-15
    assert np.allclose([weight[teachers()[2]==f].sum() for f in FAMILIES],.2)
    w=trap_weights();np.testing.assert_allclose(w.sum(),1,atol=1e-15)
    x=np.log10(SIGMAS[1:]);np.testing.assert_allclose(w@x,(x[0]+x[-1])/2,atol=1e-15)
    tests.append(dict(test='equal_family_and_log_trapezoid_weights',passed=True))
    js(OUT/'S2_FIXTURE_ACCEPTANCE.json',dict(passed=True,tests=tests,decoder_truth_inputs=False,
         numerical_solves=solves,production_SVD_solves=5,independent_lstsq_solves=8,
         fixture_response_values=n*m+30,fixture_coefficient_vector_evaluations=n+10,
         fixture_answer_values=3*n+30,new_experimental_noise_responses=0))
    finish('S2',numerical_solves=solves,fixture_response_values=n*m+30,experimental_response_values=0,
           all_fixtures_passed=True)
if __name__=='__main__':main()

