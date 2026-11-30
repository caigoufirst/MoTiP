#!/usr/bin/env python3
"""Real numerical nested catalogue selection on synthetic patients only."""
from local_method.runtime import *
single_threads()
import ast
import time
import numpy as np
import pandas as pd
from local_method.backbone_fit import ScopeData
from local_method.model_procedure import ProcedureRunner,select_complete


def fixture():
    rng=np.random.default_rng(20261102);n=144
    keys=tuple(sorted((b,r,o) if b%3==0 else (b,r,o,o+1) for b in range(9) for r in range(2) for o in range(3,6)))
    k=len(keys);cg=np.array([q[0]*20+q[1] for q in keys]);count=rng.poisson(8,(n,k));area=count*rng.uniform(50,300,(n,k));den=np.zeros((n,180))
    for j,g in enumerate(cg):den[:,g]+=area[:,j]
    ids=tuple(f'SYNTHETIC_{i:03d}' for i in range(n))
    patients=pd.DataFrame(dict(age=rng.normal(60,8,n),male=rng.integers(0,2,n),stage=rng.choice(['I','II','III','IV','unknown'],n)),index=ids)
    y=np.array([(i%3!=0,float(rng.uniform(25,1400))) for i in range(n)],dtype=[('event',bool),('time',float)])
    base=dict(patient_ids=ids,patients=patients,y=y,coarse_keys=keys,coarse=count,area_counts=area,area_totals=den,
              coverage=rng.uniform(0,1,(n,k)),concentration=rng.uniform(0,1,(n,k)),valid_fraction=np.where(den>0,.7,0.),root_empty=(den==0).astype(float),
              measurement_ids=tuple('fixture_'+s for s in ids),purpose='synthetic_validation')
    requested=[]
    def provider(tr):
        requested.append(tuple(map(int,tr)))
        return ScopeData(**base,dictionary_training_patient_ids=tuple(ids[int(i)] for i in tr),dictionary_id=object_sha(list(map(int,tr))))
    return provider,requested,base


def main():
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[24] if len(allowed)>24 else allowed[-1]});os.nice(10)
    provider,requested,base=fixture();tr=np.arange(108);held=np.arange(108,144);checks=[]
    run_id=object_sha(dict(validator=artifact(__file__),procedure=artifact(WORK/'code/local_method/model_procedure.py')))
    runner=ProcedureRunner(provider,WORK/'datasets/synthetic_procedure_validation'/run_id)
    ref_path=BUNDLE/'reference_code/training_core/prior_experiment.py';tree=ast.parse(ref_path.read_text());ns={'np':np}
    unit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='candidate_summary')
    exec(compile(ast.Module(body=[unit],type_ignores=[]),str(ref_path),'exec'),ns)
    for kind in ('T','CT'):
        fitted=runner.fit(tr,2026103001,kind);scores=[dict(candidate=str(r['candidate_index']),inner=r['inner'],C=r['C'],status=r['status']) for r in fitted['scores']]
        reference=ns['candidate_summary'](scores,[str(i) for i in range(2 if kind=='T' else 16)])
        assert fitted['selection']['candidate_index']==int(reference['candidate'])
        checks.append(dict(name=kind+'_full_catalogue_selection_matches_original_source',passed=True,candidates=2 if kind=='T' else 16))
        s,e=runner.predict(fitted,held);assert np.isfinite(s).all() and np.isfinite(e).all()
        checks.append(dict(name=kind+'_untouched_heldout_forward_finite',passed=True))
        codepath=runner.output/fitted['procedure_id']/'model.pkl';before=artifact(codepath)
        runner.cache.clear();again=runner.fit(tr,2026103001,kind)
        assert artifact(codepath)==before and again['procedure_id']==fitted['procedure_id']
        checks.append(dict(name=kind+'_verified_model_receipt_reused_without_refit',passed=True))
    assert all(set(rows).issubset(tr) for rows in requested)
    checks.append(dict(name='all_recursive_dictionary_populations_exclude_outer_heldout',passed=True,populations=len(set(requested))))
    # Response-free control-flow probes for incomplete inner candidates and
    # deterministic source catalogue priority.
    records=[dict(candidate_index=j,inner=i,C=.7 if j<2 else .6,status='success') for j in range(3) for i in range(3)]
    assert select_complete(records,[{}, {}, {}])['candidate_index']==0
    records[0]['status']='technical_failure';assert select_complete(records,[{}, {}, {}])['candidate_index']==1
    checks.append(dict(name='tie_priority_and_incomplete_candidate_rejection',passed=True))
    result=dict(at=now(),passed=True,checks=checks,code=artifact(WORK/'code/local_method/model_procedure.py'),validator=artifact(__file__),real_patient_fits=0,full_pipeline_accepted=False)
    atomic_json(WORK/'audit/MODEL_PROCEDURE_VALIDATION.json',result);log('model_procedure_checks_passed',checks=len(checks))


if __name__=='__main__':
    try:main()
    except Exception as ex:
        atomic_json(WORK/'audit/MODEL_PROCEDURE_VALIDATION.json',dict(at=now(),passed=False,error=repr(ex)));raise
