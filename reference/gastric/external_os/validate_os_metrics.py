"""Hand-verifiable censoring/tie/boundary tests plus a separate library."""
from os_metrics import *
def main():
    cases=[
        ('complete_order',[100,200,800,900],[1,1,1,1],[.9,.7,.3,.1],dict(Uno_C730=1.,Harrell_C=1.,Brier730=(.1**2+.3**2+.3**2+.1**2)/4)),
        ('early_censor',[100,200,800,900],[0,1,1,0],[.2,.8,.3,.1],dict(Uno_C730=1.,Brier730=((.2**2)+(.3**2)+(.1**2))/3)),
        ('tied_risk',[100,200,800,900],[1,1,1,0],[.5,.5,.5,.5],dict(Uno_C730=.5,Harrell_C=.5,Brier730=.25)),
        ('event_at_tau',[100,730,800,900],[1,1,1,0],[.8,.7,.2,.1],{}),
        ('events_and_censor_tied',[100,100,200,800,900],[1,0,1,1,0],[.8,.7,.6,.3,.2],{}),
        ('no_comparable',[100,100,100,900],[0,0,0,0],[.9,.8,.7,.1],{}),
        ('zero_censor_support',[100,200,300,400],[1,0,0,0],[.9,.8,.7,.1],{}),
        ('late_terminal_censor',[100,200,800,900],[1,1,0,0],[.9,.7,.3,.1],{}),
        ('no_tau_risk_set',[100,200,300],[1,1,1],[.9,.7,.1],{}),
    ]
    checks=[]
    for name,t,e,r,expected in cases:
        observed=evaluate(prepare(t,e,r));reference=independent_library_comparison(t,e,r)
        for key,value in expected.items():assert abs(observed[key]-value)<=1e-12,(name,key,observed[key],value)
        comparisons={}
        for key,ref in reference.items():
            if np.isfinite(observed[key]) and ref['status']=='estimated':
                err=abs(observed[key]-ref['value']);assert err<=1e-12,(name,key,err);comparisons[key]=err
        if name=='no_comparable':assert not np.isfinite(observed['Uno_C730']) and not np.isfinite(observed['Harrell_C'])
        if name=='zero_censor_support':assert observed['G730']==0 and not np.isfinite(observed['Brier730'])
        checks.append(dict(case=name,hand_expected=expected,observed=observed,independent_library=reference,absolute_errors=comparisons,passed=True))
    rng=np.random.default_rng(2026102602);random_errors=[]
    for b in range(80):
        t=rng.choice([10.,100.,200.,730.,800.,1000.],size=12);t[-1]=1200.;e=rng.random(12)<.65;e[-1]=False;r=rng.choice([.1,.3,.5,.9],size=12)
        a=evaluate(prepare(t,e,r));ref=independent_library_comparison(t,e,r)
        for key,v in ref.items():
            if np.isfinite(a[key]) and v['status']=='estimated':
                err=abs(a[key]-v['value']);assert err<=1e-12,(b,key,err);random_errors.append(err)
    b=bootstrap([100,200,800,900],[0,1,1,0],[.2,.8,.3,.1],['a','b','c','d'],replicates=10000)
    assert b['indices'].shape==(10000,4) and np.isnan(b['draws']).any()
    assert all(x['bootstrap_defined']+x['bootstrap_undefined']==10000 for x in b['estimates'])
    cuts,labels=bins([.4]*9);assert len(cuts)==1 and len(set(labels))==1
    np.savez_compressed(RUN/'datasets/OS_SYNTHETIC_BOOTSTRAP.npz',indices=b['indices'],draws=b['draws'],patient_ids=b['patient_ids'],metric_names=b['metric_names'])
    import sksurv
    result=dict(at=now(),passed=True,hand_cases=checks,random_reference_comparisons=len(random_errors),max_random_error=max(random_errors),bootstrap_replicates=10000,undefined_replicates_retained=True,tied_quantiles_one_group=True,library_version=sksurv.__version__,library_location=sksurv.__file__,reference_wheel=read(RUN/'results/ISOLATED_REFERENCE_LIBRARY.json'),original_model_environment_upgraded=False,new_patient_outcome_metrics=0,new_model_forwards=0)
    js(RUN/'results/OS_STATISTICAL_UNIT_ACCEPTANCE.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='hand_cases'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
