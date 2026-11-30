#!/usr/bin/env python3
"""Reference T/CT numerical replay and strict recursive training-scope checks."""
from local_method.runtime import *
single_threads()
import ast
import copy
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import logsumexp
from local_method import backbone_fit as bf
from local_method.cox_core import standardizer,RidgeCox,clinical_fit,clinical_transform,offset_values,survival
from local_method.baseline import LogBreslow
from local_method.backbone_ledger import raw_contributions


def load_units(relative,names,namespace):
    path=BUNDLE/'reference_code'/relative;tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if len(nodes)!=len(names):raise AssertionError('Reference function missing')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)


def main():
    checks=[]
    def check(name,passed,**kw):
        checks.append(dict(name=name,passed=bool(passed),**clean(kw)))
        if not passed:raise AssertionError(name)
    try:
        rng=np.random.default_rng(2026103001);n=144
        keys=tuple(sorted((block,root,other) if block%3==0 else (block,root,other,other+1)
                          for block in range(9) for root in range(3) for other in range(3,7)))
        k=len(keys);cg=np.array([q[0]*20+q[1] for q in keys]);gg=np.array([q[0] for q in keys])
        count=rng.poisson(6,(n,k));area=count*rng.uniform(100,10000,(n,k))
        den=np.zeros((n,180))
        for j,g in enumerate(cg):den[:,g]+=area[:,j]
        coverage=rng.uniform(0,1,(n,k));concentration=rng.uniform(0,1,(n,k))
        valid=rng.uniform(.3,1,(n,180));valid[:,np.all(den==0,axis=0)]=0;empty=(den==0).astype(float)
        ids=tuple('SYNTHETIC_%03d'%i for i in range(n))
        patients=pd.DataFrame(dict(age=rng.normal(60,9,n),male=rng.integers(0,2,n),
                                  stage=rng.choice(['I','II','III','IV','unknown'],n)),index=ids)
        patients.loc[ids[3],'age']=np.nan
        y=np.empty(n,dtype=[('event',bool),('time',float)]);y['event']=np.arange(n)%3!=0
        y['time']=rng.uniform(30,1500,n)
        tr=np.arange(108);held=np.arange(108,n)
        base=dict(patient_ids=ids,patients=patients,y=y,coarse_keys=keys,coarse=count,area_counts=area,area_totals=den,
                  coverage=coverage,concentration=concentration,valid_fraction=valid,root_empty=empty,
                  measurement_ids=tuple('synthetic_measurement_'+i for i in ids),purpose='synthetic_validation')
        requested=[]
        def provider(rows):
            rows=np.asarray(rows,int);requested.append(tuple(rows))
            return bf.ScopeData(**base,dictionary_training_patient_ids=tuple(ids[i] for i in rows),dictionary_id=object_sha(list(map(int,rows))))
        data=provider(tr)
        # Execute only exact mathematical units; no historical module imports,
        # paths, fitted models or cohort side effects are executed.
        ns=dict(np=np,pd=pd,eigh=eigh,logsumexp=logsumexp,standardizer=standardizer,
                WEIGHTED=['area','power05','power075','shared'])
        load_units('training_core/features.py',['pca_fit','cox_scores'],ns)
        load_units('training_core/new_features.py',['raw','fit_bank','transform'],ns)
        ref=SimpleNamespace(**base,coarse_cg=cg,coarse_gg=gg,root_gg=np.repeat(np.arange(9),20),
                            weighted={'area':area},weighted_totals={'area':den},
                            area_local_coverage=coverage,area_local_concentration=concentration,area_local_valid_fraction=valid)
        reference_banks={}
        for kind in ('area','area_local'):
            st,z=bf.bank_fit(data,tr,kind);rs,rz=ns['fit_bank'](ref,tr,kind);reference_banks[kind]=(rs,rz)
            error=float(abs(z-rz).max(initial=0))
            check('source_'+kind+'_fit_and_heldout_transform',error<1e-12 and np.allclose(bf.bank_transform(data,st,held),rz[held],atol=1e-12,rtol=1e-12),max_abs_error=error)
        for rank in (2,4):
            b,eta=bf.tissue_fit(data,tr,rank=rank,lam=.003)
            st,z=reference_banks['area'];x=z[:,st['within']<rank]
            m=RidgeCox(.003).fit(x[tr],y[tr],np.ones(x.shape[1]));expected=m.predict(x)
            sv,replay=bf.tissue_predict(data,b,held)
            check('source_T_rank_'+str(rank)+'_numerical_and_saved_forward',np.allclose(eta,expected,atol=1e-12,rtol=1e-12) and np.array_equal(eta[held],replay))
            ledger=raw_contributions(data,b,held)
            check('T_complete_raw_ledger_rank_'+str(rank),np.allclose(ledger['eta'],eta[held],rtol=1e-12,atol=1e-12))
        requested.clear();b,eta=bf.ct_fit(provider,tr,seed=2026103001,lam=.1,generator_lambda=.01,rho=16.)
        sv,replay=bf.ct_predict(data,b,held)
        check('CT_saved_model_forward_replay',np.allclose(eta[held],replay,atol=1e-12,rtol=1e-12))
        ledger=raw_contributions(data,b,held)
        check('CT_complete_raw_ledger_including_clinical_and_intercept',np.allclose(ledger['eta'],eta[held],rtol=1e-12,atol=1e-12))
        check('CT_every_crossfit_requests_its_own_training_dictionary',
              len(requested)==4 and requested[0]==tuple(tr) and all(set(q)<set(tr) and set(q).isdisjoint(held) for q in requested[1:]),requested_n=[len(q) for q in requested])
        # Independent transcription of original area Context.gen/features/fit
        # is evaluated with exact source feature-bank functions, including the
        # original clinical crossfit offsets and full-data Breslow baseline.
        split=bf.folds(data,tr,2026103001+7001);training_z=np.full(len(tr),np.nan);clinical_offset=training_z.copy()
        def ref_tissue(rows):
            pieces=[];pen=[]
            for kind,rank,weight in [('area',4,1.),('area_local',2,16.)]:
                st,z=ns['fit_bank'](ref,rows,kind);keep=st['within']<rank;pieces.append(z[:,keep]);pen.extend([weight]*int(keep.sum()))
            x=np.column_stack(pieces);m=RidgeCox(.01).fit(x[rows],y[rows],np.array(pen));e=m.predict(x)
            return dict(model=m,baseline=LogBreslow(e[rows],y[rows])),e
        for q in split:
            cl,_,ce=clinical_fit(data,q['train']);clinical_offset[q['validation_positions']]=offset_values(cl,ce[q['validation']],730.)
            tb,te=ref_tissue(q['train']);training_z[q['validation_positions']]=offset_values(tb,te[q['validation']],730.)
        cl,_,ce=clinical_fit(data,tr);tb,te=ref_tissue(tr)
        z=offset_values(tb,te,730.);mu=training_z.mean();sd=training_z.std()
        m=RidgeCox(.1).fit(((training_z-mu)/sd)[:,None],y[tr],np.ones(1),clinical_offset)
        expected=m.predict(((z-mu)/sd)[:,None])+offset_values(cl,ce,730.)
        check('CT_original_crossfit_generator_offset_estimator_reference',np.allclose(expected,eta,atol=1e-11,rtol=1e-11),max_abs_error=float(abs(expected-eta).max()))
        # Different child dictionary IDs and values must actually be consumed.
        def changing_provider(rows):
            d=provider(rows)
            if len(rows)<len(tr):
                d.area_counts=d.area_counts[:,::-1].copy();d.coarse=d.coarse[:,::-1].copy()
                # A pure column permutation is prediction-invariant for these
                # grouped PCA banks. Change a measured family nonuniformly.
                d.area_counts[:,0]*=np.linspace(.15,4.,n)**2
                d.area_totals=np.zeros_like(den)
                for j,g in enumerate(cg):d.area_totals[:,g]+=d.area_counts[:,j]
            return d
        b2,e2=bf.ct_fit(changing_provider,tr,seed=2026103001,lam=.1,generator_lambda=.01,rho=16.)
        check('child_dictionary_features_are_consumed_not_parent_arrays',not np.allclose(b2['generator']['training_logH'],b['generator']['training_logH']))
        wrong=provider(tr)
        def bad_provider(rows):return wrong
        try:bf.ct_fit(bad_provider,tr,seed=2026103001,lam=.1,generator_lambda=.01,rho=16.)
        except ValueError:blocked=True
        else:blocked=False
        check('reuse_of_outer_dictionary_in_child_is_rejected',blocked)
        saved=y.copy(); y['time'][held]*=2.;y['event'][held]=~y['event'][held]
        b3,e3=bf.ct_fit(provider,tr,seed=2026103001,lam=.1,generator_lambda=.01,rho=16.)
        check('heldout_outcome_invariance',np.array_equal(eta,e3) and np.array_equal(b['model'].coef_,b3['model'].coef_))
        y[:]=saved
        for bank,keep in b['generator']['full']['banks']:
            check('training_only_transform_'+bank['kind'],np.array_equal(bank['training_rows'],tr))
        result=dict(passed=True,at=now(),checks=checks,real_patient_fits=0,formal_pipeline_complete=False,
                    scope='synthetic T/CT backbone and source feature-bank replay; final motif model not covered',
                    implementation=artifact(WORK/'code/local_method/backbone_fit.py'),ledger=artifact(WORK/'code/local_method/backbone_ledger.py'),validator=artifact(__file__),
                    source=[artifact(BUNDLE/'reference_code'/p) for p in ['training_core/area_experiment.py','training_core/new_features.py','training_core/methods.py']])
    except Exception as ex:
        atomic_json(WORK/'audit/BACKBONE_FIT_VALIDATION.json',dict(passed=False,at=now(),checks=checks,error=repr(ex)));raise
    atomic_json(WORK/'audit/BACKBONE_FIT_VALIDATION.json',result)
    log('backbone_fit_reference_checks_passed',checks=len(checks))


if __name__=='__main__':main()
