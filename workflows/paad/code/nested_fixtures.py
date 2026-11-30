"""Synthetic full nested control-flow and actual dictionary isolation checks."""
from pathlib import Path
import hashlib,tempfile
import numpy as np
import pandas as pd
from common import write,read,sha,now,log
from dictionary import fit
from graphs import schema
from scopes import scope_key,stack
from splits import registry

def dictionary_check(c,folder):
    rng=np.random.default_rng(2026103001);records=[]
    for i in range(3):
        pid=f'SYNTHETIC-{i}';root=folder/pid;local=root/'local_K50';local.mkdir(parents=True)
        descriptors=rng.normal(size=(50,3072));np.savez_compressed(local/'dictionary.npz',descriptors=descriptors)
        pd.DataFrame(dict(patient_id=[pid]*50,wsi_id=[pid]*50,effective_area_um2=rng.uniform(1,100,50))).to_parquet(local/'local_cluster_rows.parquet')
        write(local/'COMPLETE.json',dict(passed=True,inputs={'synthetic_fixture':True},artifacts={n:sha(local/n) for n in ['dictionary.npz','local_cluster_rows.parquet']}))
        records.append(dict(patient_id=pid,feature_root=str(root)))
    scope=dict(training_ids=[r['patient_id'] for r in records[:2]],evaluation_ids=[records[2]['patient_id']],purpose='synthetic_fixture_only')
    fit(c,records[:2],folder/'first',scope)
    # Change every heldout descriptor by huge amounts; training tensors remain exact.
    held=Path(records[2]['feature_root'])/'local_K50';np.savez_compressed(held/'dictionary.npz',descriptors=rng.normal(size=(50,3072))*1e8)
    fit(c,records[:2],folder/'after_heldout_change',scope)
    with np.load(folder/'first/G20.npz') as a,np.load(folder/'after_heldout_change/G20.npz') as b:
        assert a.files==b.files
        for key in a.files:assert np.array_equal(a[key],b[key]),key
    rejected=False
    try:fit(c,records,folder/'must_reject_heldout',scope)
    except AssertionError:rejected=True
    assert rejected
    return 'actual_SVD32_G20_unchanged_after_heldout_extreme_perturbation_and_rejects_scope_leak'

class SyntheticProvider:
    """Only patient storage is synthetic; selection/fits/predictions are real."""
    def __init__(self,n=90):
        rng=np.random.default_rng(8351);self.ids=[f'SYN-{i%8:02d}-{i:03d}' for i in range(n)]
        event=np.arange(n)%2;self.lock=registry(self.ids,event);self.cache={};self.calls=[]
        times=np.where(event==1,rng.uniform(30,700,n),rng.uniform(800,2200,n))
        self.clinical=pd.DataFrame(dict(patient_id=self.ids,event=event,time=times,Age=rng.uniform(30,80,n),Gender=np.where(rng.random(n)>.5,'FEMALE','MALE'),Stage=np.where(rng.random(n)>.5,'II','I'))).set_index('patient_id',drop=False)
        ds=schema();self.ds=ds;self.Z={p:rng.uniform(.1,1,40) for p in self.ids}
        self.indices=np.array([i for i,k in enumerate(ds.keys) if k[0] in [0,3,6] and k[1]==0 and k[2]<8],int)
    def table(self,ids):return self.clinical.loc[list(ids)].reset_index(drop=True)
    def children(self,ids):
        key=scope_key(ids);assert self.lock['training_scopes'][key]['children']
        return self.lock['training_scopes'][key]['children']
    def measurements(self,ids,patients):
        assert scope_key(ids) in self.lock['training_scopes'];self.calls.append((tuple(sorted(ids)),tuple(patients)))
        # Separate trained dictionaries are represented by scope-specific values.
        shift=sum(int(p.split('-')[-1]) for p in ids)/len(ids)*.001;out=[]
        for p in patients:
            area=np.zeros(self.ds.nf);area[self.indices]=self.Z[p][:len(self.indices)]+shift
            den=np.bincount(self.ds.cg,weights=area,minlength=self.ds.ng);coverage=np.zeros(self.ds.nf);concentration=coverage.copy()
            coverage[self.indices]=self.Z[p][:len(self.indices)]*.8;concentration[self.indices]=self.Z[p][1:len(self.indices)+1]*.9
            out.append(dict(area=area,den=den,coverage=coverage,concentration=concentration,valid=(den>0).astype(float),empty=(den==0).astype(float),
                AP_all_counts={},AP_window_counts={},AP_nwindows=1,opportunities=np.zeros(3),type_counts={},D_area_mm2=1.,state_area_pixels=np.arange(20),same_state_P_pair_counts=np.arange(20)))
        return out
    def features(self,ids,patients):return stack(self.measurements(ids,patients))
    def record_attempts(self,ids,name,attempts):
        failed=[r for r in attempts if r.get('status')!='success']
        if failed:log('SYNTHETIC_CANDIDATE_FAILURES',scope=scope_key(ids),name=name,attempts=failed)
    def cached(self,ids,name,build):
        key=(scope_key(ids),name)
        if key not in self.cache:
            value=build();value['training_ids']=sorted(ids);value['scope_id']=key[0];self.cache[key]=value
        return self.cache[key]

def run(c):
    from training import final,predict
    from runtime import enter_cpu
    enter_cpu(4);folder=Path(c['work_root'])/'audit/synthetic_nested';folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dictionary_',dir=folder) as temp:check=dictionary_check(c,Path(temp))
    checks=[check];p=SyntheticProvider();fold=p.lock['outer_folds'][0];train=fold['training_ids'];heldout=fold['test_ids']
    model=final(p,train,'CT');out=predict(p,model,heldout)
    assert np.isfinite(out['eta']).all() and np.isfinite(out['risk730']).all()
    assert model['discovery']['triangles']['primary'] is None and model['coef'].size==0
    assert not any(set(ids)&set(heldout) for ids,patients in p.calls)
    for (key,name),value in p.cache.items():
        assert value['training_ids']==p.lock['training_scopes'][key]['training_ids']
        assert not set(value['training_ids'])&set(heldout)
        if name.startswith('AP_'):
            assert value['state']['training_ids']==value['training_ids']
            assert value['discovery']['triangles']['training_ids']==value['training_ids']
        if name.startswith('CT_local'):
            for child in value['crossfit']:
                assert not set(child['training_ids'])&set(child['validation_ids'])
                assert set(child['training_ids'])|set(child['validation_ids'])==set(value['training_ids'])
    checks.append('complete_actual_CT_nested_selection_crossfit_AP_pipeline_uses_training_owned_scopes')
    before={key:value['coef'].copy() for key,value in p.cache.items() if 'coef' in value}
    p.clinical.loc[heldout,'Age']=1e8;p.clinical.loc[heldout,'Stage']='UNSEEN';p.clinical.loc[heldout,'event']=1-p.clinical.loc[heldout,'event']
    for patient in heldout:p.Z[patient]*=100
    p.cache={};again=final(p,train,'CT')
    for key,coef in before.items():assert np.array_equal(coef,p.cache[key]['coef']),key
    checks.append('all_nested_fitted_coefficients_invariant_to_heldout_features_clinical_and_outcomes')
    T=final(p,train,'T');assert T['kind']=='T';assert np.isfinite(predict(p,T,heldout)['eta']).all()
    checks.append('prespecified_T_sensitivity_pipeline_remains_distinct')
    record=dict(at=now(),passed=True,checks=checks,number=len(checks),synthetic_patients=len(p.ids),formal_data_used=False,
        fitted_scope_models=len(p.cache),registered_scopes=len(p.lock['training_scopes']),actual_measured_scopes=len({scope_key(ids) for ids,patients in p.calls}),
        source_sha256=sha(Path(__file__)))
    write(Path(c['work_root'])/'audit/NESTED_FIXTURES.json',record);log('NESTED_FIXTURES',passed=True,checks=len(checks))
