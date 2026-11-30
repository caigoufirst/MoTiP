#!/usr/bin/env python3
"""Entire nested C3 procedure on synthetic patients and synthetic counts.

Only the already-used AA physical role fixture is consulted for engineering
selection feasibility. Counts/outcomes/clinical data are synthetic; this does
not fit or evaluate COAD patients and does not add an image pilot.
"""
from local_method.runtime import *
single_threads()
import copy
import numpy as np
import pandas as pd
from local_method.measurement_binding import bind_coarse
from local_method.complete_model import CompleteModelRunner,forward
from local_method.model_procedure import ProcedureRunner


class SyntheticProvider:
    def __init__(self):
        self.n=120;self.patient_ids=tuple(f'SYNTHETIC_NESTED_{i:03d}' for i in range(self.n));self.rng=np.random.default_rng(2026110202);r=self.rng
        source=read(WORK/'locks/pilot_plan.json')['patients'][2];self.root=WORK/'datasets/engineering_complete_inputs'/source['file_id']
        original=read(self.root/'measurement/measurements.json');self.task=read(self.root/'parents/task.json')
        frame=pd.read_parquet(self.root/'parents/patch_region_mapping.parquet');labels=frame.final_global_state.to_numpy(np.int32);runner=(labels+1)%20;gap=1.+np.arange(len(labels))/len(labels)
        d2=np.full((len(labels),20),100.);d2[np.arange(len(labels)),labels]=0;d2[np.arange(len(labels)),runner]=gap
        self.assignment=dict(labels=labels,runner_up=runner,gap=gap,squared_distances=d2)
        self.rows=[dict(source,patient_id=p,slide_id='SYNTHETIC_SLIDE_'+str(i)) for i,p in enumerate(self.patient_ids)]
        self.patients=pd.DataFrame(dict(age=r.normal(60,8,self.n),male=r.integers(0,2,self.n),stage=r.choice(['I','II','III','IV','unknown'],self.n)),index=self.patient_ids)
        self.y=np.array([(i%3!=0,float(r.uniform(20,1800))) for i in range(self.n)],dtype=[('event',bool),('time',float)])
        selected=sorted(original['AP_all_counts'],key=int)[:36];self.summaries=[];self.cache={};self.requests=[]
        for i in range(self.n):
            m=copy.deepcopy(original);n=len(m['coarse_keys']);m['coarse_counts']=r.poisson(8,n)+1;m['area_counts']=np.asarray(m['area_counts'])*r.uniform(.5,2.,n)
            den=np.zeros(180)
            for key,area in zip(m['coarse_keys'],m['area_counts']):den[key[0]*20+key[1]]+=area
            m['area_totals']=den;m['coverage']=r.uniform(0,1,n);m['concentration']=r.uniform(0,1,n);m['valid_fraction']=(den>0)*.8;m['root_empty']=(den==0)*1.
            m['AP_all_counts']={k:int(r.poisson(10)+1) for k in selected};m['opportunities']=[200000]*3
            m['type_counts']={k:int(v)*int(r.integers(1,5)) for k,v in original['type_counts'].items()};self.summaries.append(clean(m))
    def __call__(self,tr):
        key=tuple(sorted(map(int,tr)));self.requests.append(key)
        if key not in self.cache:self.cache[key]=bind_coarse(self.patient_ids,self.patients,self.y,self.summaries,tr,'SYNTHETIC_DICTIONARY_'+object_sha(key),tuple('synthetic_'+s for s in self.patient_ids),purpose='synthetic_validation')
        return self.cache[key]
    def physical(self,tr,index,full=False):
        return dict(root=self.root,task=self.task,summary=self.summaries[int(index)],assignment=self.assignment,receipt=artifact(self.root/'measurement/COMPLETE.json'),dictionary_id=self(tr).dictionary_id)
    def full_summaries(self,tr):return self.summaries


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[26] if len(cpus)>26 else cpus[-1]});os.nice(10)
    provider=SyntheticProvider();tr=np.arange(96);te=np.arange(96,120)
    version=object_sha(dict(validator=artifact(__file__),implementation=artifact(WORK/'code/local_method/complete_model.py')));out=WORK/'datasets/complete_training_validation'/version
    runner=CompleteModelRunner(provider,out/'complete');runner.backbone=ProcedureRunner(provider,out/'backbones')
    models=runner.fit_outer(tr,2026103001,-1);checks=[]
    for kind,model in models.items():
        p=forward(model,provider(tr),provider.summaries,te)
        assert np.isfinite(p['risk730']).all() and np.isfinite(p['eta']).all()
        assert set(model['training_patient_ids'])=={provider.patient_ids[i] for i in tr}
        assert model['panel']['triangle']['training_n']==len(tr)
        checks.append(dict(name=kind+'_full_nested_selection_and_heldout_forward',passed=True,selected_lambda=model['increment']['lambda_value'],main_target=model['panel']['triangle']['main_target']))
    assert all(set(q).issubset(tr) for q in provider.requests)
    checks.append(dict(name='all_requested_training_dictionary_populations_exclude_heldout',passed=True,distinct_scopes=len(set(provider.requests))))
    before=artifact(runner.output/'outer'/object_sha(models['CT']['input'])/'models.pkl');again=runner.fit_outer(tr,2026103001,-1)
    assert before==artifact(runner.output/'outer'/object_sha(models['CT']['input'])/'models.pkl')
    checks.append(dict(name='full_outer_model_resume_skips_verified_training',passed=True))
    atomic_json(WORK/'audit/COMPLETE_TRAINING_VALIDATION.json',dict(at=now(),passed=True,checks=checks,validator=artifact(__file__),code=artifact(WORK/'code/local_method/complete_model.py'),formal_COAD_fits=0,synthetic_patients=120))
    log('complete_training_validation_passed',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/COMPLETE_TRAINING_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
