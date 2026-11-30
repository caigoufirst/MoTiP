"""Nested original backbone selection and training crossfit offsets.

Each persisted fit is identified by the exact patient set, seed, dictionary,
catalogue and implementation. A valid receipt is required before resuming.
"""
from .runtime import *
single_threads()
import fcntl
import pickle
import numpy as np
from sksurv.metrics import concordance_index_ipcw
from .backbone_fit import tissue_fit,ct_fit,tissue_predict,ct_predict
from .cox_core import offset_values
from .cohort_scopes import split,child_seed


def dump_pickle(path,value):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
    with tmp.open('wb') as f:pickle.dump(value,f,protocol=5);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def implementation_identity():
    names=['model_procedure.py','backbone_fit.py','cohort_scopes.py','cox_core.py','feature_pca.py','baseline.py',
           'feature_provider.py','measurement_binding.py']
    return {n:sha(Path(__file__).with_name(n)) for n in names}


def select_complete(scores,catalogue):
    valid=[]
    for order,_ in enumerate(catalogue):
        q=sorted([r for r in scores if r['candidate_index']==order and r['status']=='success'],key=lambda r:r['inner'])
        if [r['inner'] for r in q]!=[0,1,2]:continue
        values=np.array([r['C'] for r in q])
        if not np.isfinite(values).all():continue
        valid.append(dict(candidate_index=order,configuration=catalogue[order],mean_C=float(values.mean()),scores=values.tolist(),standard_error=float(values.std(ddof=1)/np.sqrt(3))))
    if not valid:raise ValueError('No complete three-fold inner candidate; preserve failures, no test-driven fallback')
    best=max(r['mean_C'] for r in valid)
    return min((r for r in valid if r['mean_C']>=best-1e-10),key=lambda r:r['candidate_index'])


class ProcedureRunner:
    def __init__(self,provider,output=None):
        self.provider=provider;self.output=writable(output or WORK/'models/backbones');self.output.mkdir(parents=True,exist_ok=True)
        self.catalogue=read(WORK/'locks/ANALYSIS_DESIGN_LOCK_V1.json')['backbone_model_selection']
        self.code=implementation_identity();self.cache={}

    def fit_candidate(self,tr,seed,kind,config,cache):
        data=self.provider(tr)
        if kind=='T':return tissue_fit(data,tr,rank=config['rank'],lam=config['lambda_value'])
        if kind=='CT':return ct_fit(self.provider,tr,seed=int(seed),lam=config['lambda_value'],generator_lambda=config['generator_lambda'],rho=config['rho'],cache=cache)
        raise ValueError('Only registered T/CT models')

    def predict(self,procedure,rows):
        data=self.provider(procedure['training_rows']);b=procedure['bundle']
        return ct_predict(data,b,rows) if procedure['kind']=='CT' else tissue_predict(data,b,rows)

    def fit(self,tr,seed,kind):
        tr=np.asarray(sorted(map(int,tr)),int);data=self.provider(tr);data.verify_scope(tr)
        catalogue=self.catalogue[kind+'_order'];identity=dict(training_patient_ids=[data.patient_ids[i] for i in tr],fit_seed=int(seed),kind=kind,
                     training_y_sha256=array_sha(data.y[tr]),training_clinical=clean(data.patients.iloc[tr][['age','male','stage']].to_dict('split')),
                     dictionary_id=data.dictionary_id,measurement_ids=list(data.measurement_ids),catalogue=catalogue,code=self.code)
        key=object_sha(identity)
        if key in self.cache:return self.cache[key]
        out=self.output/key;out.mkdir(parents=True,exist_ok=True)
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX);rp=out/'COMPLETE.json';mp=out/'model.pkl'
            if reusable(rp,identity):
                with mp.open('rb') as f:result=pickle.load(f)
            else:
                if rp.exists():raise ValueError('Committed model input/checksum changed; no overwrite')
                inner=split(data.y,tr,seed);scores=[]
                for i,q in enumerate(inner):
                    cache={}
                    for j,config in enumerate(catalogue):
                        score_path=out/'tuning'/str(i)/(str(j)+'.json')
                        score_identity=dict(parent_input=key,inner=i,config=config,training_rows=q['train'],validation_rows=q['validation'])
                        if score_path.exists():
                            saved=read(score_path)
                            if saved['input']!=clean(score_identity):raise ValueError('Saved tuning score provenance differs')
                            scores.append(saved['score']);continue
                        try:
                            b,eta=self.fit_candidate(q['train'],child_seed(seed,i),kind,config,cache)
                            dd=self.provider(q['train'])
                            s,_=(ct_predict if kind=='CT' else tissue_predict)(dd,b,q['validation'])
                            c=float(concordance_index_ipcw(data.y[q['train']],data.y[q['validation']],1-s[:,-1],tau=730.)[0])
                            if not np.isfinite(c):raise ValueError('Nonfinite inner IPCW C')
                            score=dict(inner=i,candidate_index=j,C=c,status='success')
                        except (ResourceCheckpoint,MemoryError):
                            raise
                        except Exception as ex:
                            score=dict(inner=i,candidate_index=j,C=None,status='technical_failure',error=repr(ex))
                        scores.append(score);atomic_json(score_path,dict(input=score_identity,score=score,at=now()))
                        log('inner_model_candidate',scope=key,kind=kind,**score)
                chosen=select_complete(scores,catalogue)
                b,eta=self.fit_candidate(tr,seed,kind,chosen['configuration'],{})
                result=dict(procedure_id=key,training_rows=tr,training_patient_ids=identity['training_patient_ids'],training_y=data.y[tr].copy(),
                            kind=kind,fit_seed=int(seed),dictionary_id=data.dictionary_id,bundle=b,selection=chosen,scores=scores,
                            inner=inner,child_seeds=[child_seed(seed,i) for i in range(3)],input=identity)
                dump_pickle(mp,result);atomic_json(out/'selection.json',dict(selection=chosen,scores=scores,input=identity,at=now()))
                atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(mp),artifact(out/'selection.json')],at=now(),outer_test_used_for_selection=False))
        self.cache[key]=result
        return result

    def crossfit(self,tr,seed,kind):
        full=self.fit(tr,seed,kind);tr=np.asarray(tr,int);pos={int(j):i for i,j in enumerate(tr)}
        z=np.full(len(tr),np.nan);children=[]
        for i,q in enumerate(full['inner']):
            child=self.fit(q['train'],full['child_seeds'][i],kind)
            _,eta=self.predict(child,q['validation'])
            z[[pos[int(j)] for j in q['validation']]]=offset_values(child['bundle'],eta,730.)
            children.append(dict(procedure_id=child['procedure_id'],training_rows=q['train'],validation_rows=q['validation']))
        if not np.isfinite(z).all():raise ValueError('Incomplete selected-procedure training crossfit')
        return dict(full,train_logH=z,crossfit_scopes=children)
