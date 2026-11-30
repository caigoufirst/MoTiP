"""Training-only final panel, paired one-SE motif fit, frozen full forward."""
from .runtime import *
single_threads()
import fcntl
import pickle
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_ipcw
from .model_procedure import ProcedureRunner,dump_pickle
from .training_panel import select_panel
from .measurement_binding import motif_arrays,bind_coarse
from .motif_fit import fit_state,fit_increment,predict_increment,transform
from .selection_core import oneSE,LAM
from .backbone_fit import tissue_predict,ct_predict,ScopeData
from .backbone_ledger import raw_contributions


class CompleteModelRunner:
    def __init__(self,provider,output=None):
        self.provider=provider;self.output=writable(output or WORK/'models/complete');self.output.mkdir(parents=True,exist_ok=True)
        self.backbone=ProcedureRunner(provider);self.scope_cache={}
        names=['complete_model.py','training_panel.py','candidate_selection.py','motif_fit.py','perturbation_design.py','query_design.py','measurement_binding.py','model_procedure.py']
        self.code={n:sha(Path(__file__).with_name(n)) for n in names}

    def scope_inputs(self,tr,seed):
        tr=np.asarray(tr,int);data=self.provider(tr)
        identity=dict(training_patient_ids=[data.patient_ids[i] for i in tr],fit_seed=int(seed),dictionary_id=data.dictionary_id,code=self.code)
        key=object_sha(identity)
        if key in self.scope_cache:return self.scope_cache[key]
        out=self.output/'panels'/key;out.mkdir(parents=True,exist_ok=True)
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX);rp=out/'COMPLETE.json';p=out/'inputs.pkl'
            if reusable(rp,identity):
                with p.open('rb') as f:result=pickle.load(f)
            else:
                if rp.exists():raise ValueError('Invalid committed training panel')
                coarse={kind:self.backbone.crossfit(tr,seed,kind) for kind in ('CT','T')}
                panel=select_panel(self.provider,tr,coarse['CT'])
                summaries=self.provider.full_summaries(tr)
                compositions=[tuple(r['states']) for r in panel['triangle']['shortlist']]
                arrays=motif_arrays(summaries,panel['AP']['selected_keys'],compositions)
                raw,state=fit_state(**arrays,compositions=compositions,tr=tr)
                ledger=panel.pop('training_ledger');ledger_path=out/'training_candidate_ledger.parquet';ledger.to_parquet(ledger_path,index=False)
                result=dict(input=identity,scope_id=key,training_rows=tr,coarse=coarse,panel=panel,arrays=arrays,raw=raw,state=state)
                dump_pickle(p,result);atomic_json(out/'training_panel.json',panel)
                atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(p),artifact(ledger_path),artifact(out/'training_panel.json')],at=now(),test_outcomes_or_coverage_used=False))
        self.scope_cache[key]=result
        return result

    def fit_outer(self,tr,seed,fold):
        tr=np.asarray(tr,int);full=self.scope_inputs(tr,seed);data=self.provider(tr)
        identity=dict(input_scope_id=full['scope_id'],fold=int(fold),code=self.code,training_patient_ids=[data.patient_ids[i] for i in tr])
        key=object_sha(identity);out=self.output/'outer'/key;out.mkdir(parents=True,exist_ok=True)
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX);rp=out/'COMPLETE.json';mp=out/'models.pkl'
            if reusable(rp,identity):
                with mp.open('rb') as f:return pickle.load(f)
            if rp.exists():raise ValueError('Invalid committed full model')
            scores={k:np.full((4,3),np.nan) for k in ('CT','T')};score_records=[]
            for i,q in enumerate(full['coarse']['CT']['inner']):
                child_seed=full['coarse']['CT']['child_seeds'][i];child=self.scope_inputs(q['train'],child_seed)
                for kind in ('CT','T'):
                    base_survival,_=self.backbone.predict(child['coarse'][kind],q['validation'])
                    for j,lam in enumerate(LAM):
                        b,_=fit_increment(child['raw'],child['state'],data.y[q['train']],child['coarse'][kind]['train_logH'],lam)
                        a=child['arrays'];v=q['validation']
                        prediction=predict_increment(b,a['exact_counts'][v],a['opportunities'][v],a['area'][v],{k:x[v] for k,x in a['triangle_counts'].items()},base_survival)
                        c=float(concordance_index_ipcw(data.y[q['train']],data.y[v],1-prediction['survival'][:,-1],tau=730.)[0])
                        if not np.isfinite(c):raise ValueError('Incomplete motif tuning score; no fallback')
                        scores[kind][j,i]=c;score_records.append(dict(kind=kind,inner=i,lambda_value=lam,C=c,child_panel=child['scope_id']))
                atomic_json(out/'tuning_progress.json',dict(input=identity,scores=score_records,at=now()))
            result={}
            for kind in ('CT','T'):
                chosen,selection=oneSE(scores[kind]);lam=LAM[chosen]
                increment,_=fit_increment(full['raw'],full['state'],data.y[tr],full['coarse'][kind]['train_logH'],lam)
                result[kind]=dict(kind=kind,fold=int(fold),training_rows=tr.copy(),training_patient_ids=[data.patient_ids[i] for i in tr],
                    dictionary_id=data.dictionary_id,coarse_keys=data.coarse_keys,backbone=full['coarse'][kind]['bundle'],
                    increment=increment,panel=full['panel'],selection=selection,model_id=object_sha(dict(identity,kind=kind,lambda_value=lam)),
                    input=identity,training_y=data.y[tr].copy(),risk730_supported=bool(np.max(data.y['time'][tr])>730 and np.any(data.y['event'][tr]&(data.y['time'][tr]<=730))))
            dump_pickle(mp,result)
            atomic_json(out/'MODEL_FREEZE.json',dict(at=now(),input=identity,models={k:dict(model_id=v['model_id'],lambda_value=v['increment']['lambda_value'],dictionary_id=v['dictionary_id']) for k,v in result.items()},
                        panel=full['panel'],outer_test_response_or_performance_used=False))
            atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(mp),artifact(out/'MODEL_FREEZE.json')],at=now()))
            return result


def bound_single(template,patient_index,summary,measurement_id):
    i=int(patient_index);pid=template.patient_ids[i]
    # Binding uses the model's original training schema, without discovering a
    # new column from this evaluation patient or edited state.
    d=bind_coarse((pid,),template.patients.iloc[[i]],template.y[[i]],[summary],[0],template.dictionary_id,(measurement_id,),schema=template.coarse_keys)
    d.dictionary_training_patient_ids=template.dictionary_training_patient_ids
    return d


def forward(model,data,summaries,rows):
    rows=np.asarray(rows,int)
    if data.dictionary_id!=model['dictionary_id'] or data.coarse_keys!=model['coarse_keys']:raise ValueError('Full model input dictionary/schema mismatch')
    selected=[summaries[int(i)] for i in rows];state=model['increment']['state']
    arrays=motif_arrays(selected,state['exact_keys'],[g['states'] for g in state['groups']])
    base,eta=(ct_predict if model['kind']=='CT' else tissue_predict)(data,model['backbone'],rows)
    pred=predict_increment(model['increment'],arrays['exact_counts'],arrays['opportunities'],arrays['area'],arrays['triangle_counts'],base)
    ledger=raw_contributions(data,model['backbone'],rows)
    motif_contributions=pred['design']*model['increment']['model'].coef_[None,:]
    total_eta=eta+pred['increment'];check=ledger['eta']+motif_contributions.sum(1)
    if not np.allclose(total_eta,check,rtol=1e-10,atol=1e-10):raise AssertionError('Complete full-model eta contribution accounting failed')
    risk=1-pred['survival'][:,-1]
    if not np.isfinite(total_eta).all() or not np.isfinite(risk).all():raise ValueError('Nonfinite frozen forward')
    return dict(eta=total_eta,risk730=risk,survival=pred['survival'],coarse_eta=eta,motif_increment=pred['increment'],
                coarse_columns=ledger['columns'],coarse_contributions=ledger['contributions'],
                fixed_clinical_and_intercept=ledger['fixed_clinical_and_intercept'],motif_contributions=motif_contributions,
                motif_columns=[state['raw_columns'][int(i)] for i in state['keep']],motif_raw=pred['raw'],
                complete_eta_accounting=True,risk_components_are_not_added=True)
