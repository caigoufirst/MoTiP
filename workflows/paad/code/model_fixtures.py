"""Leakage, representation, forward and contribution checks on synthetic data."""
from pathlib import Path
import numpy as np
import pandas as pd
from graphs import schema
from modeling import tissue_fit,tissue_eta,clinical_fit,clinical_eta,bank_raw_coefficients,bank_raw,ap_state,ap_raw,ap_transform,ridge,triangle_family,risk
from common import write,sha,now,log

def run(c):
    from algorithms.model_primitives import oneSE
    from training import AP_LAMBDAS
    assert oneSE(np.full((4,3),.6))[0] == 0
    assert oneSE(np.full((5,3),.6),AP_LAMBDAS)[0] == 0
    scores=np.repeat(np.array([.60,.62,.64,.68,.75])[:,None],3,axis=1)
    assert oneSE(scores,AP_LAMBDAS)[0] == 4
    try:oneSE(scores)
    except ValueError:pass
    else:raise AssertionError('penalty-grid mismatch was accepted')
    rng=np.random.default_rng(2026103001);ds=schema();n=48;train=np.arange(36);tests=np.arange(36,48)
    area=np.zeros((n,ds.nf));chosen=np.array(sorted(rng.choice(ds.nf,480,replace=False)));area[:,chosen]=rng.gamma(2,1000,(n,len(chosen)))
    den=np.array([np.bincount(ds.cg,weights=a,minlength=ds.ng) for a in area]);coverage=np.zeros_like(area);concentration=np.zeros_like(area)
    coverage[:,chosen]=rng.uniform(0,1,(n,len(chosen)));concentration[:,chosen]=rng.uniform(0,1,(n,len(chosen)))
    features=dict(area=area,den=den,coverage=coverage,concentration=concentration,valid=rng.uniform(0,1,(n,ds.ng)),empty=(den==0).astype(float))
    ids=[f'fixture_{i:03d}' for i in range(n)];y=np.array([(i%3!=0,float(60+i*29+rng.integers(20))) for i in range(n)],dtype=[('event',bool),('time',float)])
    model,eta=tissue_fit(features,train,y[train],ids[:36],4,.4);checks=['oneSE_explicit_extended_grid_last_candidate_ties_and_mismatch']
    predicted,parts=tissue_eta(model,features,ledger=True);assert np.allclose(eta,predicted,rtol=1e-12,atol=1e-12)
    checks.append('PCA_and_Cox_forward_equal_independent_flattened_raw_ledger')
    changed={k:v.copy() for k,v in features.items()};changed['area'][tests]*=100;changed['den'][tests]*=100;changed['coverage'][tests]=1e6
    replay,other=tissue_fit(changed,train,y[train],ids[:36],4,.4)
    assert np.array_equal(model['coef'],replay['coef'])
    for a,b in zip(model['states'],replay['states']):
        for key in ['ids','positions','mean','scale','within']:assert np.array_equal(a[key],b[key])
        for aa,bb in zip(a['blocks'],b['blocks']):assert np.array_equal(aa['loadings'],bb['loadings'])
    checks.append('heldout_tissue_outliers_cannot_change_any_fitted_preprocessing_or_Cox_coefficient')
    p=pd.DataFrame(dict(patient_id=ids,Age=[np.nan if i%7==0 else 30+i for i in range(n)],Gender=['MALE' if i%2 else 'FEMALE' for i in range(n)],Stage=['Stage I','Stage IIA','Stage IIB','Stage III']*12))
    clinical=clinical_fit(p.iloc[train],y[train]);a=clinical_eta(clinical,p)
    p.loc[tests,'Age']=1000;p.loc[tests,'Gender']='UNSEEN';p.loc[tests,'Stage']='UNSEEN_STAGE'
    clin2=clinical_fit(p.iloc[train],y[train]);assert np.array_equal(clinical['coef'],clin2['coef']) and np.isfinite(clinical_eta(clinical,p)).all()
    checks.append('clinical_imputation_categories_and_coefficients_training_only_unseen_category_defined')
    primary=(2,2,19);family=triangle_family(primary,True);assert len(family)==6 and len(triangle_family(primary))==3
    assert len(triangle_family((1,12,14)))==8
    measures=[]
    for i in range(n):
        values=rng.poisson(4,size=6);values[-1]=0
        measures.append(dict(D_area_mm2=3+i*.1,AP_all_counts={},opportunities=np.zeros(3,int),type_counts={num:int(v) for (_,num),v in zip(family,values)}))
    st,x=ap_state(measures,train,[],[primary],ids[:36],primary=primary);assert st['raw_dimension']==6
    model_ap=ridge(x[train],y[train],np.ones(x.shape[1]),1.,eta[train]);beta=model_ap['coef']
    # At fixed total, allocation response is exactly A times the Helmert contrast.
    before=ap_raw(measures,[],st['groups']);edited=[dict(f,type_counts=dict(f['type_counts'])) for f in measures]
    source_key=family[0][1];target_key=family[1][1]
    for f in edited:
        k=min(1,f['type_counts'][source_key]);f['type_counts'][source_key]-=k;f['type_counts'][target_key]+=k
    after=ap_raw(edited,[],st['groups']);assert np.array_equal(before[:,0],after[:,0])
    delta=(ap_transform(after,st)-ap_transform(before,st))@beta
    rawbeta=np.zeros(st['raw_dimension']);rawbeta[st['keep']]=beta/st['scale'];rawbeta[st['keep'][st['zero_design_positions']]]=0
    assert np.allclose(delta,(after-before)@rawbeta,rtol=1e-12,atol=1e-12)
    checks.append('registered_six_type_repertoire_fixed_total_allocation_and_exact_raw_contribution')
    # Reconstruct actual restored count inputs; do not simply return the baseline.
    for orig,mut in zip(measures,edited):mut['type_counts'][source_key]=orig['type_counts'][source_key];mut['type_counts'][target_key]=orig['type_counts'][target_key]
    restored=ap_raw(edited,[],st['groups']);assert np.array_equal(before,restored)
    assert np.array_equal(risk(eta+ap_transform(before,st)@beta),risk(eta+ap_transform(restored,st)@beta))
    checks.append('restored_count_inputs_raw_features_and_risk_exact')
    from training import predict
    from modeling import logH,LogBreslow
    from independent import forward
    from ledger import account
    class Provider:
        def table(self,patients):return p.set_index('patient_id',drop=False).loc[patients].reset_index(drop=True)
    # A fixed synthetic CT fusion exercises both Cox baselines and raw ledgers.
    cb=clinical;tb=model
    cteta=logH(cb['baseline'],clinical_eta(cb,p),require_support=False)+.7*(logH(tb['baseline'],tissue_eta(tb,features),require_support=False)-.4)/1.3
    backbone=dict(kind='CT',clinical=cb,tissue=tb,coef=np.array([.7]),generator_mean=.4,generator_scale=1.3,training_ids=ids[:36],baseline=LogBreslow(cteta[train],y[train]))
    joint=dict(state=st,coef=beta,backbone=backbone,baseline=backbone['baseline'],training_ids=ids[:36],discovery={'triangles':{'primary':{'composition':primary}}})
    full=[dict(measures[i],**{k:v[i] for k,v in features.items()}) for i in range(n)];provider=Provider();computed=predict(provider,joint,ids,full)
    for i,m in enumerate(full):
        independent=forward(joint,m,p.iloc[i]);assert np.isclose(independent['eta'],computed['eta'][i],rtol=1e-10,atol=1e-10)
        assert np.isclose(independent['risk730'],computed['risk730'][i],rtol=1e-10,atol=1e-10)
        if i:account(joint,full[0],m,computed['eta'][i]-computed['eta'][0]-(clinical_eta(cb,p.iloc[[i]])[0]-clinical_eta(cb,p.iloc[[0]])[0]))
    checks.append('independent_scalar_CT_AP_forward_risk_and_complete_feature_ledger')
    out=dict(at=now(),passed=True,checks=checks,number=len(checks),full_nested_control_and_actual_WSI_validation_pending=True,source_sha256=sha(Path(__file__)))
    write(Path(c['work_root'])/'audit/MODEL_COMPONENT_FIXTURES.json',out);log('MODEL_COMPONENT_FIXTURES',passed=True,checks=len(checks))
