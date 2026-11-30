#!/usr/bin/env python3
"""Real physical inputs, synthetic fitted survival coefficients, three pilots.

No TCGA outcome is loaded. Models fit synthetic patients and pass complete
real baseline/edit/restore inputs through the final CT/T prediction interface.
"""
from local_method.runtime import *
single_threads()
import copy
import pickle
import numpy as np
import pandas as pd
from local_method.reusable_geometry import patch_pairs,windows_from_cache
from local_method.measurement_binding import coarse_only,bind_coarse,motif_arrays
from local_method.full_measurement import measure
from local_method.backbone_fit import tissue_fit,ct_fit,ScopeData
from local_method.cox_core import offset_values
from local_method.motif_fit import fit_state,fit_increment
from local_method.complete_model import forward
from local_method.perturbation_design import triangle_roles,four_arm_design
from local_method.state_store import StateStore
from local_method.model_procedure import dump_pickle
from local_method.input_probes import evaluate as input_evaluate


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[20] if len(allowed)>20 else allowed[-1]});os.nice(10)
    rows=read(WORK/'locks/pilot_plan.json')['patients'];checks=[]
    def ck(name,test,**kw):
        checks.append(dict(name=name,passed=bool(test),**kw))
        if not test:raise AssertionError(name)
    names=['state_store.py','complete_model.py','input_probes.py','motif_fit.py','backbone_fit.py','measurement_binding.py']
    version=object_sha(dict(validator=artifact(__file__),code={n:sha(WORK/'code/local_method'/n) for n in names}))
    out=WORK/'datasets/complete_forward_validation'/version;out.mkdir(parents=True,exist_ok=True)
    physical=[]
    for row in rows:
        old=WORK/'datasets/engineering_graphs'/row['file_id'];root=WORK/'datasets/engineering_complete_inputs'/row['file_id'];root.mkdir(parents=True,exist_ok=True)
        if not (root/'parents').exists():(root/'parents').symlink_to(old/'parents',target_is_directory=True)
        task=read(root/'parents/task.json');windows_from_cache(task,root/'windows',patch_pairs(row));coarse_only(task,root/'windows',root/'measurement');measure(task,root/'windows',root/'measurement')
        frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');labels=frame.final_global_state.to_numpy(np.int32);runner=(labels+1)%20;gap=1.+np.arange(len(frame))/len(frame)
        d2=np.full((len(frame),20),100.);d2[np.arange(len(frame)),labels]=0;d2[np.arange(len(frame)),runner]=gap
        physical.append(dict(root=root,task=task,summary=read(root/'measurement/measurements.json'),receipt=artifact(root/'measurement/COMPLETE.json'),
            assignment=dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2),dictionary_id='ENGINEERING_SYNTHETIC_'+version))
        log('complete_forward_inputs_ready',patient_id=row['patient_id'])
    # Numerical fixture uses the physical feature schema but no clinical data.
    n=90;tr=np.arange(n);rng=np.random.default_rng(2026110201);ids=tuple(f'SYNTHETIC_FORWARD_{i:03d}' for i in tr)
    keys=tuple(sorted({tuple(k) for p in physical for k in p['summary']['coarse_keys']}));k=len(keys);cg=np.array([q[0]*20+q[1] for q in keys]);cnt=rng.poisson(3,(n,k))+1
    ac=cnt*rng.uniform(1,500,(n,k));den=np.zeros((n,180))
    for j,g in enumerate(cg):den[:,g]+=ac[:,j]
    patients=pd.DataFrame(dict(age=rng.normal(60,8,n),male=rng.integers(0,2,n),stage=rng.choice(['I','II','III','IV','unknown'],n)),index=ids)
    y=np.array([(i%3!=0,float(rng.uniform(20,1800))) for i in tr],dtype=[('event',bool),('time',float)])
    dic=physical[0]['dictionary_id']
    def numerical_provider(train):
        return ScopeData(patient_ids=ids,patients=patients,y=y,coarse_keys=keys,coarse=cnt,area_counts=ac,area_totals=den,
                         coverage=rng_cov,concentration=rng_con,valid_fraction=(den>0)*.8,root_empty=(den==0)*1.,
                         dictionary_training_patient_ids=tuple(ids[int(i)] for i in train),dictionary_id=dic,
                         measurement_ids=tuple('synthetic_'+s for s in ids),purpose='synthetic_validation')
    rng_cov=rng.uniform(0,1,(n,k));rng_con=rng.uniform(0,1,(n,k));data=numerical_provider(tr)
    aa=physical[-1];f=pd.read_parquet(aa['root']/'parents/patch_region_mapping.parquet');ww=pd.read_parquet(aa['root']/'parents/windows.parquet').to_dict('records')
    roles=triangle_roles(f,dict(rows=pd.read_parquet(aa['root']/'measurement/loci.parquet').to_dict('records'),windows=ww));comp=min(roles,key=lambda c:(-len(roles[c]['role_indices']),c))
    exact=sorted(int(k) for k in aa['summary']['AP_all_counts'])[:9]
    from local_method.motif_fit import closure_keys
    ex=rng.poisson(7,(n,len(exact)));opp=np.full((n,3),20000,np.int64);area=rng.uniform(20,100,n);tc={comp:rng.poisson(9,(n,len(closure_keys(comp))))}
    raw,st=fit_state(ex,exact,opp,area,tc,[comp],tr)
    mp=out/'synthetic_models.pkl'
    if mp.exists():
        with mp.open('rb') as h:models=pickle.load(h)
    else:
        models={}
        for kind in ('T','CT'):
            backbone,eta=tissue_fit(data,tr,rank=2,lam=.003) if kind=='T' else ct_fit(numerical_provider,tr,seed=2026103001,lam=10.,generator_lambda=.1,rho=16.,cache={})
            offset=offset_values(backbone,eta,730.);increment,_=fit_increment(raw,st,y,offset,1.)
            models[kind]=dict(kind=kind,fold=-1,training_rows=tr,training_patient_ids=ids,dictionary_id=dic,coarse_keys=keys,backbone=backbone,increment=increment,
                              panel={},model_id='SYNTHETIC_'+kind+'_'+version,input=dict(engineering_only=True,synthetic_training_patients=n,version=version),risk730_supported=True)
            log('synthetic_complete_model_fitted',kind=kind)
        dump_pickle(mp,models)
    # Only prediction, never verify_scope/fit, is called on these TCGA IDs.
    realids=tuple(r['patient_id'] for r in rows);fakeclinical=pd.DataFrame(dict(age=[60.]*3,male=[0]*3,stage=['II']*3),index=realids)
    fake_y=np.array([(False,1000.)]*3,dtype=y.dtype)
    template=bind_coarse(realids,fakeclinical,fake_y,[p['summary'] for p in physical],[0,1,2],dic,tuple(p['receipt']['sha256'] for p in physical),schema=keys)
    template.dictionary_training_patient_ids=ids
    class EngineeringProvider:
        def __init__(self):self.rows=rows
        def __call__(self,train):return template
        def physical(self,train,index,full=False):return physical[int(index)]
    provider=EngineeringProvider();results=[]
    for i,row in enumerate(rows):
        store=StateStore(provider,tr,i);store.output=out/'states'/row['patient_id'];store.output.mkdir(parents=True,exist_ok=True)
        frame=store.frame;ww=pd.read_parquet(store.base['root']/'parents/windows.parquet').to_dict('records')
        roles=triangle_roles(frame,dict(rows=pd.read_parquet(store.base['root']/'measurement/loci.parquet').to_dict('records'),windows=ww));target_comp=min(roles,key=lambda c:(-len(roles[c]['role_indices']),c));target=roles[target_comp]
        design=four_arm_design(frame,store.base['assignment'],target,target['role_indices'],patient_id=row['patient_id'],wsi_id=row['slide_id'],dictionary_id=dic,model_id='synthetic_models',baseline_id=store.baseline_id)
        base={kind:store.predict(model,store.base_state) for kind,model in models.items()};ck(row['patient_id']+'_zero_edit_is_baseline_identity',store.tissue([],[])['state_id']==store.baseline_id)
        physical_ids={};last=None
        for alias in [a for a in design['aliases'] if a['q']==.025 and a['seed'] in (None,20261015)]:
            s=design['states'][alias['state_id']];state=store.tissue(s['indices'],s['replacement_labels']);last=state
            ck(row['patient_id']+'_'+alias['location']+'_'+alias['replacement']+'_area_conserved',state['summary']['total_support_pixels']==store.base['summary']['total_support_pixels'])
            for kind,model in models.items():
                prediction=store.predict(model,state);b=base[kind]
                delta=float(prediction['eta'][0]-b['eta'][0]);ledger=float((prediction['coarse_contributions']-b['coarse_contributions']).sum()+(prediction['motif_contributions']-b['motif_contributions']).sum())
                ck(row['patient_id']+'_'+alias['location']+'_'+alias['replacement']+'_'+kind+'_full_response_sum',np.isclose(delta,ledger,atol=1e-10,rtol=1e-10))
                results.append(dict(patient_id=row['patient_id'],kind=kind,arm=alias['location']+'_'+alias['replacement'],state_id=state['state_id'],delta_eta=delta,delta_risk730=float(prediction['risk730'][0]-b['risk730'][0]),synthetic_model=True))
                folder=WORK/'results/forwards'/model['model_id']/row['patient_id']/state['state_id'];before=artifact(folder/'forward.pkl');again=store.predict(model,state)
                ck(row['patient_id']+'_'+alias['location']+'_'+alias['replacement']+'_'+kind+'_forward_resume',before==artifact(folder/'forward.pkl') and np.array_equal(again['eta'],prediction['eta']))
            physical_ids[alias['state_id']]=state['state_id']
        restored=store.restore(last)
        for kind,model in models.items():
            replay=store.predict(model,restored);ck(row['patient_id']+'_'+kind+'_actual_restore_prediction',np.array_equal(replay['eta'],base[kind]['eta']) and np.array_equal(replay['risk730'],base[kind]['risk730']))
        if i==2:
            for kind,model in models.items():input_evaluate(model,base[kind],store.base['summary'],out/'input_probes'/kind)
        atomic_json(out/'PROGRESS.json',dict(at=now(),completed_patients=i+1,checks=checks,synthetic_models=True))
    pd.DataFrame(results).to_parquet(out/'responses.parquet',index=False)
    atomic_json(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json',dict(at=now(),passed=True,checks=checks,validator=artifact(__file__),code={n:artifact(WORK/'code/local_method'/n) for n in names},
                real_image_patients=3,real_survival_fits=0,synthetic_models=artifact(mp),responses=artifact(out/'responses.parquet'),formal_test_responses_used=False))
    log('complete_forward_validation_passed',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/COMPLETE_FORWARD_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
