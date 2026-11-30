"""Local original T/CT area backbone, with recursive dictionary-scope checks.

The estimator follows training_core/area_experiment.py and methods.py. Each CT
generator crossfit obtains independently measured inputs from its own training
dictionary via the provider; outer-scope transformed arrays cannot be reused.
Only the two T and sixteen CT configurations in the design lock are exposed.
"""
from .runtime import *
single_threads()
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .feature_pca import pca_fit
from .cox_core import clinical_fit,clinical_transform,offset_values,RidgeCox,survival
from .baseline import LogBreslow


@dataclass
class ScopeData:
    patient_ids: tuple
    patients: object
    y: np.ndarray
    coarse_keys: tuple
    coarse: np.ndarray
    area_counts: np.ndarray
    area_totals: np.ndarray
    coverage: np.ndarray
    concentration: np.ndarray
    valid_fraction: np.ndarray
    root_empty: np.ndarray
    dictionary_training_patient_ids: tuple
    dictionary_id: str
    measurement_ids: tuple
    purpose: str

    def __post_init__(self):
        n=len(self.patient_ids); k=len(self.coarse_keys)
        if len(set(self.patient_ids))!=n or len(self.patients)!=n or len(self.y)!=n or len(self.measurement_ids)!=n:
            raise ValueError('Patient identity/order must be unique and complete')
        if tuple(self.patients.index)!=self.patient_ids:
            raise ValueError('Clinical and measurement patient ordering differs')
        for name in ('coarse','area_counts','coverage','concentration'):
            a=np.asarray(getattr(self,name))
            if a.shape!=(n,k) or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid complete '+name)
        for name in ('area_totals','valid_fraction','root_empty'):
            a=np.asarray(getattr(self,name))
            if a.shape!=(n,180) or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid root denominator '+name)
        if not np.isfinite(self.y['time']).all() or np.any(self.y['time']<=0):raise ValueError('Invalid survival followup')
        if tuple(sorted(self.coarse_keys))!=self.coarse_keys or len(set(self.coarse_keys))!=k:
            raise ValueError('Coarse schema must be canonical')
        self.coarse_cg=np.array([q[0]*20+q[1] for q in self.coarse_keys],int)
        self.coarse_gg=np.array([q[0] for q in self.coarse_keys],int)
        self.root_gg=np.repeat(np.arange(9),20)
        self.tau=730.;self.grid=np.linspace(730./12,730.,12)
        self.p=0;self.reg={'clinical':['age','male','stage_II','stage_III','stage_IV','stage_unknown','age_missing']}

    def verify_scope(self,tr):
        ids=tuple(sorted(self.patient_ids[int(i)] for i in tr))
        if ids!=tuple(sorted(self.dictionary_training_patient_ids)):
            raise ValueError('Dictionary fitting population differs from this estimator training scope')
        if self.purpose=='formal_training':
            lock=read(WORK/'locks/ANALYSIS_LOCK.json')
            permitted={tuple(sorted(s['training_patient_ids'])) for s in lock.get('training_scopes',[])}
            if lock.get('frozen') is not True or ids not in permitted:raise ValueError('Unsealed formal training scope')
        elif self.purpose=='synthetic_validation':
            if any(p.startswith('TCGA-') for p in self.patient_ids):raise ValueError('Real patients cannot use synthetic scope')
        else:raise ValueError('Unknown training purpose')
        # Column discovery may use training measurements only, including types
        # below the later support threshold. A heldout-only column is forbidden.
        if np.any(~(self.coarse[np.asarray(tr)]>0).any(0)):
            raise ValueError('Coarse schema contains a family absent from all training patients')


def bank_raw(data,state,rows):
    rows=np.asarray(rows); ids=state['ids']
    if state['kind']=='area':
        count=data.area_counts[np.ix_(rows,ids)];den=data.area_totals[np.ix_(rows,data.coarse_cg[ids])]
        p=np.broadcast_to(state['prior'],count.shape).copy();np.divide(count,den,out=p,where=den>0)
        if (p<0).any() or (p>1+1e-12).any():raise ValueError('Invalid area share')
        return np.sqrt(p)
    if state['kind']=='area_local':
        return np.column_stack([data.coverage[np.ix_(rows,ids)],data.concentration[np.ix_(rows,ids)],
                                data.valid_fraction[rows],data.root_empty[rows]])
    raise ValueError('Unregistered bank')


def bank_fit(data,tr,kind):
    tr=np.asarray(tr,int); data.verify_scope(tr)
    ids=np.flatnonzero((data.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
    st=dict(kind=kind,ids=ids,dictionary_id=data.dictionary_id,coarse_keys=data.coarse_keys,
            training_patient_ids=[data.patient_ids[i] for i in tr])
    if kind=='area':
        total=data.area_counts[tr].sum(0)
        den=np.bincount(data.coarse_cg,weights=total,minlength=180);cats=np.bincount(data.coarse_cg,minlength=180)
        st['prior']=(total[ids]+.5)/(den[data.coarse_cg[ids]]+.5*cats[data.coarse_cg[ids]])
        groups=data.coarse_gg[ids];rank=6
    elif kind=='area_local':
        groups=np.r_[data.coarse_gg[ids],data.coarse_gg[ids],data.root_gg,data.root_gg];rank=2
    else:raise ValueError('Only registered area/area_local banks are allowed')
    return pca_fit(bank_raw(data,st,np.arange(len(data.y))),tr,groups,rank,st)


def bank_transform(data,st,rows):
    if st['dictionary_id']!=data.dictionary_id or tuple(st['coarse_keys'])!=data.coarse_keys:
        raise ValueError('Cannot transform features from a different dictionary/schema')
    a=(bank_raw(data,st,rows)[:,st['positions']]-st['mean'])/st['scale']
    return np.column_stack([a[:,b['positions']]@b['loadings'] for b in st['blocks']]) if st['blocks'] else np.empty((len(rows),0))


def folds(data,tr,seed):
    tr=np.asarray(tr,int)
    if len(set(tr))!=len(tr) or min(np.bincount(data.y['event'][tr].astype(int),minlength=2))<3:
        raise ValueError('Registered three-fold event stratification not feasible')
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    return [dict(train=tr[a],validation=tr[b],validation_positions=b) for a,b in cv.split(tr,data.y['event'][tr])]


def tissue_fit(data,tr,*,rank,lam,rho=None):
    """Exact area or area+local generator, no clinical covariates."""
    if (rho is None and (rank not in (2,4) or lam!=.003)) or (rho is not None and (rank!=4 or lam not in (.1,.01) or rho not in (4.,16.))):
        raise ValueError('T/CT generator configuration outside the frozen catalogue')
    tr=np.asarray(tr,int);data.verify_scope(tr);states=[];pieces=[];pen=[]
    for kind,limit,weight in [('area',rank,1.)]+([] if rho is None else [('area_local',2,rho)]):
        st,z=bank_fit(data,tr,kind);keep=np.flatnonzero(st['within']<limit)
        states.append((st,keep));pieces.append(z[:,keep]);pen.extend([weight]*len(keep))
    x=np.column_stack(pieces)
    if not x.shape[1]:raise ValueError('No nonconstant eligible training tissue feature')
    model=RidgeCox(lam).fit(x[tr],data.y[tr],np.array(pen));eta=model.predict(x)
    baseline=LogBreslow(eta[tr],data.y[tr])
    return dict(kind='T_generator' if rho is not None else 'T',training_rows=tr,
                training_patient_ids=[data.patient_ids[i] for i in tr],dictionary_id=data.dictionary_id,
                model=model,baseline=baseline,banks=states,training_design=x[tr],configuration=dict(rank=rank,lam=lam,rho=rho),
                fit_diagnostics=dict(gradient_inf=model.gradient_inf_,iterations=model.n_iter_),training_y=data.y[tr].copy()),eta


def tissue_predict(data,bundle,rows):
    if bundle['dictionary_id']!=data.dictionary_id:raise ValueError('Model/dictionary identity mismatch')
    x=np.column_stack([bank_transform(data,st,rows)[:,keep] for st,keep in bundle['banks']])
    eta=bundle['model'].predict(x)
    return survival(bundle['baseline'],eta,data.grid),eta


def ct_fit(provider,tr,*,seed,lam,generator_lambda,rho,cache=None):
    """Original crossfit tissue-risk score added to clinical logH offset."""
    if lam not in (10.,1.,.1,.01) or generator_lambda not in (.1,.01) or rho not in (16.,4.):
        raise ValueError('CT configuration outside the sixteen frozen candidates')
    tr=np.asarray(tr,int);data=provider(tr);data.verify_scope(tr);rows=np.arange(len(data.y))
    cache={} if cache is None else cache
    ident=(tuple(map(int,tr)),int(seed),data.dictionary_id)
    ck=('clinical',ident)
    if ck not in cache:
        clinical,_,clinical_eta=clinical_fit(data,tr)
        clinical['training_rows']=tr.copy()
        clinical_all=offset_values(clinical,clinical_eta,data.tau)
        split=folds(data,tr,seed+7001);off=np.full(len(tr),np.nan);children=[]
        for q in split:
            child,_,eta=clinical_fit(data,q['train']);child['training_rows']=q['train'].copy()
            off[q['validation_positions']]=offset_values(child,eta[q['validation']],data.tau)
            children.append(dict(**q,model=child))
        if not np.isfinite(off).all():raise ValueError('Incomplete clinical crossfit')
        cache[ck]=(clinical,clinical_all,off,children)
    clinical,clinical_all,offset,cross=cache[ck]
    gk=('generator',ident,float(generator_lambda),float(rho))
    if gk not in cache:
        z=np.full(len(tr),np.nan);children=[]
        for j,q in enumerate(cross):
            child_data=provider(q['train']);child_data.verify_scope(q['train'])
            if child_data.patient_ids!=data.patient_ids:raise ValueError('Recursive provider changed patient ordering')
            cb,eta=tissue_fit(child_data,q['train'],rank=4,lam=generator_lambda,rho=rho)
            z[q['validation_positions']]=offset_values(cb,eta[q['validation']],data.tau)
            children.append(dict(training_rows=q['train'],validation_rows=q['validation'],model=cb,
                                 dictionary_id=child_data.dictionary_id,fit_seed=seed+100003+1009*j))
        full,eta=tissue_fit(data,tr,rank=4,lam=generator_lambda,rho=rho)
        fullz=offset_values(full,eta,data.tau);mu=float(z.mean());sd=float(z.std())
        if not np.isfinite(z).all() or not np.isfinite(sd) or sd<=1e-12:raise ValueError('Invalid tissue risk crossfit scale')
        cache[gk]=dict(full=full,full_logH=fullz,training_logH=z,mean=mu,scale=sd,children=children)
    g=cache[gk];x=((g['full_logH']-g['mean'])/g['scale'])[:,None]
    xt=((g['training_logH']-g['mean'])/g['scale'])[:,None]
    model=RidgeCox(lam).fit(xt,data.y[tr],np.ones(1),offset)
    eta=model.predict(x)+clinical_all;baseline=LogBreslow(eta[tr],data.y[tr])
    bundle=dict(kind='CT',training_rows=tr,training_patient_ids=[data.patient_ids[i] for i in tr],dictionary_id=data.dictionary_id,
                model=model,baseline=baseline,clinical=clinical,clinical_crossfits=cross,generator=g,training_design=xt,
                training_offset=offset,training_y=data.y[tr].copy(),seed=seed,
                configuration=dict(rank=4,lam=lam,generator_lambda=generator_lambda,rho=rho),
                fit_diagnostics=dict(gradient_inf=model.gradient_inf_,iterations=model.n_iter_))
    return bundle,eta


def ct_predict(data,bundle,rows):
    rows=np.asarray(rows,int)
    if bundle['dictionary_id']!=data.dictionary_id:raise ValueError('Model/dictionary identity mismatch')
    _,te=tissue_predict(data,bundle['generator']['full'],rows)
    g=bundle['generator'];z=(offset_values(g['full'],te,data.tau)-g['mean'])/g['scale']
    cl=bundle['clinical'];ce=cl['model'].predict(clinical_transform(data,cl['state'],rows))
    eta=bundle['model'].predict(z[:,None])+offset_values(cl,ce,data.tau)
    return survival(bundle['baseline'],eta,data.grid),eta
