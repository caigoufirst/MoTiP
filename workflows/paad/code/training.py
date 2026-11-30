"""Nested training with scoped G20 dictionaries even inside cross-fitting."""
import numpy as np
from sksurv.metrics import concordance_index_ipcw
from modeling import survival_y,clinical_fit,clinical_eta,tissue_fit,tissue_eta,logH,ridge,LogBreslow,ap_state,ap_raw,ap_transform,risk
from algorithms.rank_primitives import candidate_summary
from algorithms.model_primitives import oneSE
from discovery import ap_candidates,triangle_candidates
from scopes import stack

LAMBDAS=[10.,1.,.1,.01]
# V1 selected the largest AP penalty in all five CT folds. Extend only the
# AP grid upward; the choice remains inside the training-side inner folds.
AP_LAMBDAS=[100.,10.,1.,.1,.01]
LOCAL_PENALTIES=[1.6,.4,.16,.04]

def clinical(provider,ids):
    ids=sorted(ids)
    return provider.cached(ids,'clinical',lambda:clinical_fit(provider.table(ids),survival_y(provider.table(ids))))

def tissue(provider,ids,rank=4,local_penalty=None):
    ids=sorted(ids);name=f'tissue_rank{rank}_local{local_penalty}'
    def build():
        features=provider.features(ids,ids);table=provider.table(ids)
        m,_=tissue_fit(features,np.arange(len(ids)),survival_y(table),ids,rank,local_penalty);return m
    return provider.cached(ids,name,build)

def predict_tissue(provider,model,patients,features=None):
    return tissue_eta(model,provider.features(model['training_ids'],patients) if features is None else features)

def ct(provider,ids,lp,lam):
    ids=sorted(ids)
    def build():
        pos={p:i for i,p in enumerate(ids)};offset=np.full(len(ids),np.nan);score=offset.copy();records=[]
        for child in provider.children(ids):
            train=child['training_ids'];valid=child['validation_ids'];ix=[pos[p] for p in valid]
            cb=clinical(provider,train);offset[ix]=logH(cb['baseline'],clinical_eta(cb,provider.table(valid)),require_support=False)
            tb=tissue(provider,train,4,lp);score[ix]=logH(tb['baseline'],predict_tissue(provider,tb,valid),require_support=False)
            records.append(dict(training_ids=train,validation_ids=valid))
        assert np.isfinite(offset).all() and np.isfinite(score).all()
        mu=float(score.mean());sd=float(score.std())
        if sd<=1e-12:raise RuntimeError('CT_tissue_generator_has_zero_crossfit_variance')
        table=provider.table(ids);y=survival_y(table);model=ridge(((score-mu)/sd)[:,None],y,np.ones(1),lam,offset)
        cb=clinical(provider,ids);tb=tissue(provider,ids,4,lp)
        full_offset=logH(cb['baseline'],clinical_eta(cb,table),require_support=False)
        full_score=logH(tb['baseline'],predict_tissue(provider,tb,ids),require_support=False)
        eta=full_offset+(full_score-mu)/sd*model['coef'][0]
        model.update(kind='CT',clinical=cb,tissue=tb,generator_mean=mu,generator_scale=sd,local_penalty=lp,
            crossfit=records,offset_train=offset,score_train=score,training_eta=eta,baseline=LogBreslow(eta,y))
        return model
    return provider.cached(ids,f'CT_local{lp}_fusion{lam}',build)

def predict_backbone(provider,model,patients,features=None):
    if model['kind']=='T':return predict_tissue(provider,model['tissue'],patients,features)
    cb=model['clinical'];tb=model['tissue'];off=logH(cb['baseline'],clinical_eta(cb,provider.table(patients)),require_support=False)
    z=logH(tb['baseline'],predict_tissue(provider,tb,patients,features),require_support=False)
    return off+(z-model['generator_mean'])/model['generator_scale']*model['coef'][0]

def configurations(kind):
    return [(f'rank{rank}',dict(rank=rank)) for rank in [2,4]] if kind=='T' else [(f'local{lp}_fusion{lam}',dict(lp=lp,lam=lam)) for lam in LAMBDAS for lp in LOCAL_PENALTIES]

def fixed(provider,ids,kind,config):
    ids=sorted(ids)
    if kind=='CT':return ct(provider,ids,**config)
    m=tissue(provider,ids,config['rank']);return dict(kind='T',tissue=m,baseline=m['baseline'],training_ids=ids,training_eta=m['training_eta'])

def score(provider,train,valid,risk730):
    # Preserve the original risk-scale tie tolerance and floating saturation.
    # Substituting eta can change ties even when the mathematical map is monotone.
    values=np.asarray(risk730)
    if not np.isfinite(values).all():raise RuntimeError('C730_unavailable:unsupported_or_nonfinite_risk')
    return float(concordance_index_ipcw(survival_y(provider.table(train)),survival_y(provider.table(valid)),values,tau=730.)[0])

def selected(provider,ids,kind):
    ids=sorted(ids)
    def build():
        candidates=configurations(kind);scores=[]
        for i,child in enumerate(provider.children(ids)):
            train=child['training_ids'];valid=child['validation_ids']
            for key,config in candidates:
                try:
                    m=fixed(provider,train,kind,config);eta=predict_backbone(provider,m,valid);value=score(provider,train,valid,risk(logH(m['baseline'],eta)))
                    if not np.isfinite(value):raise RuntimeError('nonfinite_C730')
                    scores.append(dict(candidate=key,inner=i,status='success',C=value))
                except Exception as e:
                    if 'CHECKPOINT:' in str(e):raise
                    scores.append(dict(candidate=key,inner=i,status='failed',error=repr(e)))
        if hasattr(provider,'record_attempts'):provider.record_attempts(ids,'selected_'+kind,scores)
        selection=candidate_summary(scores,[k for k,c in candidates]);chosen=next(c for k,c in candidates if k==selection['candidate'])
        m=dict(fixed(provider,ids,kind,chosen));m.update(selection=selection,inner_scores=scores,configuration=chosen);return m
    return provider.cached(ids,f'selected_{kind}',build)

def crossfit_selected(provider,ids,kind):
    ids=sorted(ids)
    def build():
        pos={p:i for i,p in enumerate(ids)};offset=np.full(len(ids),np.nan);records=[]
        for child in provider.children(ids):
            train=child['training_ids'];valid=child['validation_ids'];m=selected(provider,train,kind)
            z=logH(m['baseline'],predict_backbone(provider,m,valid),require_support=False)
            offset[[pos[p] for p in valid]]=z;records.append(dict(training_ids=train,validation_ids=valid,selected=m['configuration']))
        assert np.isfinite(offset).all()
        return dict(offset=offset,children=records,kind=kind)
    return provider.cached(ids,f'crossfit_selected_{kind}',build)

def discover(provider,ids):
    ids=sorted(ids)
    def build():
        measurements=provider.measurements(ids,ids);table=provider.table(ids);sources=[p.split('-')[1] for p in ids]
        ctmodel=selected(provider,ids,'CT');factor=float(ctmodel['coef'][0])/ctmodel['generator_scale']
        triangles=triangle_candidates(stack(measurements),measurements,ctmodel['tissue'],factor,ids,sources)
        ap=ap_candidates(measurements,ids,sources)
        return dict(triangles=triangles,ap=ap)
    return provider.cached(ids,'candidate_discovery',build)

def ap_fixed(provider,ids,kind,lam):
    ids=sorted(ids)
    def build():
        discovery=discover(provider,ids);triangles=discovery['triangles'];comps=[r['composition'] for r in triangles['selected']]
        primary=triangles['primary']['composition'] if triangles['primary'] else None
        measurements=provider.measurements(ids,ids);st,x=ap_state(measurements,np.arange(len(ids)),discovery['ap']['keys'],comps,ids,primary=primary)
        offset=crossfit_selected(provider,ids,kind)['offset'];base=selected(provider,ids,kind);y=survival_y(provider.table(ids))
        model=ridge(x,y,np.ones(x.shape[1]),lam,offset)
        model.update(kind=kind,state=st,backbone=base,baseline=base['baseline'],training_offset=offset,discovery=discovery,
            risk_readout='frozen_backbone_survival_times_exp_increment; no new AP baseline fit',representation='closed_families_plus_primary_registered_6_type_amount_allocation')
        return model
    return provider.cached(ids,f'AP_{kind}_lambda{lam}',build)

def predict(provider,model,patients,measurements=None):
    ids=model['training_ids'];measurements=provider.measurements(ids,patients) if measurements is None else measurements
    st=model['state'];raw=ap_raw(measurements,st['ap_keys'],st['groups']);x=ap_transform(raw,st);inc=x@model['coef']
    eta=predict_backbone(provider,model['backbone'],patients,stack(measurements))+inc
    try:
        z=logH(model['baseline'],eta);risk_values=risk(z);reason=None
    except RuntimeError as e:z=np.full(len(eta),np.nan);risk_values=z.copy();reason=str(e)
    return dict(eta=eta,logH730=z,risk730=risk_values,risk730_reason=reason,AP_increment=inc,AP_raw=raw)

def final(provider,ids,kind):
    ids=sorted(ids)
    def build():
        scores=np.full((len(AP_LAMBDAS),3),np.nan);attempts=[]
        for i,child in enumerate(provider.children(ids)):
            train=child['training_ids'];valid=child['validation_ids']
            for j,lam in enumerate(AP_LAMBDAS):
                try:
                    model=ap_fixed(provider,train,kind,lam);out=predict(provider,model,valid)
                    scores[j,i]=score(provider,train,valid,out['risk730']);attempts.append(dict(inner=i,lambda_value=lam,status='success',C730=float(scores[j,i])))
                except Exception as e:
                    if 'CHECKPOINT:' in str(e):raise
                    attempts.append(dict(inner=i,lambda_value=lam,status='failed',reason=repr(e)))
        if hasattr(provider,'record_attempts'):provider.record_attempts(ids,'AP_final_'+kind,attempts)
        if not np.isfinite(scores).all():raise RuntimeError('AP_oneSE_requires_complete_prespecified_inner_fits:'+repr(attempts))
        chosen,decision=oneSE(scores,AP_LAMBDAS);model=dict(ap_fixed(provider,ids,kind,AP_LAMBDAS[chosen]))
        model.update(AP_selection=dict(scores=scores,decision=decision,attempts=attempts),formal_model=True);return model
    return provider.cached(ids,f'FINAL_{kind}',build)
