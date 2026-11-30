"""J4 auxiliary response rules only. No survival fit method is used or exposed."""
from roles_match import R0,R1,R2,NCFG
from common import *

def weights(d):
    # Equal patient, then equal predeclared dose/arm/seed label weights.
    # Duplicated physical masks keep their declared label weights.
    return d.patient_id.map(1/d.groupby('patient_id').size()).to_numpy(float)

def preprocess_fit(X,w,names):
    X=np.asarray(X,float);med=[]
    for j in range(X.shape[1]):
        good=np.isfinite(X[:,j]);ix=np.argsort(X[good,j],kind='stable');v=X[good,j][ix];ww=w[good][ix]
        med.append(float(v[np.searchsorted(np.cumsum(ww),ww.sum()/2)]) if len(v) else 0.)
    missing=~np.isfinite(X);filled=np.where(missing,np.asarray(med),X)
    augmented=np.c_[filled,missing.astype(float)];expanded=names+[n+'__missing' for n in names]
    mu=np.average(augmented,axis=0,weights=w);sd=np.sqrt(np.average((augmented-mu)**2,axis=0,weights=w));keep=np.flatnonzero(sd>1e-12)
    return dict(original_names=names,expanded_names=expanded,median=med,mean=mu,scale=sd,keep=keep,constant_columns=[expanded[j] for j in range(len(sd)) if j not in keep],training_weight_sum=float(w.sum()))

def transform(X,st):
    X=np.asarray(X,float);missing=~np.isfinite(X);a=np.c_[np.where(missing,np.asarray(st['median']),X),missing.astype(float)];k=st['keep']
    return (a[:,k]-st['mean'][k])/st['scale'][k]

def fit_rule(d,names,penalty):
    w=weights(d);st=preprocess_fit(d[names].to_numpy(float),w,names);x=transform(d[names].to_numpy(float),st);y=d.delta_eta.to_numpy(float);intercept=float(np.average(y,weights=w));yc=y-intercept
    coef=np.linalg.solve((x*w[:,None]).T@x+penalty*np.eye(x.shape[1]),(x*w[:,None]).T@yc)
    return dict(preprocessing=st,lambda_=penalty,coef=coef,intercept=intercept,target='delta_eta',objective='sum_patient_mean_squared_error_plus_lambda_L2',survival_parameters_changed=False)

def predict(model,d):return model['intercept']+transform(d[model['preprocessing']['original_names']].to_numpy(float),model['preprocessing'])@model['coef']

def make_folds(cases,patients):
    c=cases[cases.patient_id.isin(patients)].copy();groups=c.groupby('source_id').size().sort_values(ascending=False);bins=[[],[],[]];sizes=[0,0,0]
    for source,n in groups.items():
        j=int(np.argmin(sizes));bins[j].append(source);sizes[j]+=int(n)
    sets=[set(c.loc[c.source_id.isin(g),'patient_id']) for g in bins]
    valid=lambda v:len(v)>=3 and len(patients)-len(v)>=5
    method='source_grouped'
    if not all(valid(v) for v in sets):
        method='patient_grouped_fallback';ordered=c.sort_values('selection_rank').patient_id.tolist();sets=[set(ordered[i::3]) for i in range(3)]
    assert all(valid(v) for v in sets)
    return sets,method

def main():
    assert read(OUT/'J3_COMPLETE.json')['passed']
    masklock=read(OUT/'MASK_LOCK.json');assert sha(RUN/'code/roles_rules.py')==masklock['code_sha256']['code/roles_rules.py']
    for name in ['rule_feature_manifest.tsv','planned_rule_features.tsv']:assert sha(OUT/name)==masklock['artifacts_sha256'][name]
    masks=frame(OUT/'edit_masks.tsv');cases=frame(RUN/'protocol/NODE_ROLE_CASES.tsv');eligible=[]
    for p in cases.patient_id:
        d=masks[masks.patient_id.eq(p)&masks.question_id.eq('Q_PCPC')&masks.k.eq(4)]
        if len(d)==15 and d.status.eq('executable').all() and set(d.seed)==set(NCFG['dose']['seeds']):eligible.append(p)
    nsources=cases[cases.patient_id.isin(eligible)].source_id.nunique();feature_sha=sha(OUT/'rule_feature_manifest.tsv')
    rule_spec=dict(R0=R0,R1=R0+R1,R2=R0+R1+R2)
    support=dict(eligible_primary_patients=eligible,eligible_primary_patient_count=len(eligible),eligible_sources=int(nsources),minimum_patients=20,minimum_sources=3,required='Q_PCPC all three arms all five seeds k4',PCC='structural_supplement_no_rule_fit')
    responses=frame(OUT/'state_responses.tsv');planned=frame(OUT/'planned_rule_features.tsv')
    bindings={'%s/%s/slot%d'%(r.background,r.representation,r.slot):dict(path=r.path,sha256=r.sha256,forward='full_outer_frozen_forward') for r in frame(RUN/'protocol/NODE_ROLE_MODELS.tsv').itertuples()}
    train=masks[masks.question_id.eq('Q_PCPC')&masks.patient_id.isin(eligible)&masks.status.eq('executable')].merge(responses,on=['mask_id','patient_id'],suffixes=('','_state'),validate='many_to_many')
    train=train.drop(columns=[n for n in planned if n in train and n not in ['mask_id','question_id','patient_id','k']])
    train=train.merge(planned.drop(columns=['k','patient_id']),on=['mask_id','question_id'],validate='many_to_one')
    allowed=list(dict.fromkeys(['patient_id','source_id','selection_rank','question_id','mask_id','arm','k','seed','model_identity','delta_eta',*R0,*R1,*R2]))
    train=train[allowed].copy();train['patient_state_weight']=1/train.groupby(['model_identity','patient_id']).delta_eta.transform('size')
    save('rule_train_rows.tsv',train)
    enough=len(eligible)>=20 and nsources>=3
    if not enough:
        manifest=[dict(question_id=q,model_identity=m,rule=r,status='not_estimable' if q=='Q_PCPC' else 'not_planned_supplement',patients=len(eligible) if q=='Q_PCPC' else None,sources=nsources if q=='Q_PCPC' else None,reason='complete_primary_three_arm_five_seed_patient_or_source_support_below_locked_threshold' if q=='Q_PCPC' else 'PCC_structural_only') for q in ['Q_PCPC','Q_PCC'] for m in responses.model_identity.unique() for r in rule_spec]
        save('rule_fit_manifest.tsv',manifest);save('rule_cv_predictions.tsv',pd.DataFrame(columns=['patient_id','model_identity','rule','fold','prediction','delta_eta','status']))
        save('rule_cv_diagnostics.tsv',pd.DataFrame(columns=['model_identity','rule','k','MAE','status']))
        save('rule_inner_fit_manifest.tsv',pd.DataFrame(columns=['model_identity','rule','lambda','fold','training_patients','validation_patients','fold_patient_equal_MAE']))
        save('rule_lambda_selection.tsv',pd.DataFrame(columns=['model_identity','rule','lambda','patient_equal_MAE','selected']))
        js(OUT/'RULE_LOCK.json',dict(at=now(),status='not_estimable',support=support,features=rule_spec,survival_model_bindings=bindings,feature_manifest_sha256=feature_sha,actual_inner_fits=0,actual_final_fits=0,RULE01_started=False,RULE01_training_complete=False,RULE01_training_not_estimable=True,future_evaluation=NCFG['rules'],survival_fits=0,heldout_evaluation_performed=False))
        say('RULE_NOT_ESTIMABLE',patients=len(eligible),sources=nsources);return
    folds,method=make_folds(cases,eligible);foldrows=[]
    for i,v in enumerate(folds):
        for p in eligible:foldrows.append(dict(patient_id=p,fold=i,partition='validation' if p in v else 'train',method=method))
    save('rule_inner_partitions.tsv',foldrows)
    manifests=[];predictions=[];diagnostics=[];actual_inner=actual_final=0;frozen=[];inner_manifest=[];lambda_selection=[]
    for identity in responses.model_identity.unique():
        d=train[train.model_identity.eq(identity)].reset_index(drop=True)
        assert all(d.groupby('patient_id').size()==30)
        for rule,names in rule_spec.items():
            candidates=[];allcv={}
            for penalty in NCFG['rules']['lambda_grid']:
                cv=d[['patient_id','source_id','mask_id','question_id','arm','k','seed','delta_eta']].copy();cv['prediction']=np.nan;cv['fold']=-1
                for i,v in enumerate(folds):
                    tr=d[~d.patient_id.isin(v)];test=d[d.patient_id.isin(v)];assert set(tr.patient_id).isdisjoint(test.patient_id)
                    model=fit_rule(tr,names,penalty);actual_inner+=1;ix=d.index[d.patient_id.isin(v)];pred=predict(model,test);cv.loc[ix,'prediction']=pred;cv.loc[ix,'fold']=i
                    errors=pd.DataFrame(dict(patient_id=test.patient_id.to_numpy(),absolute_error=abs(pred-test.delta_eta.to_numpy())))
                    inner_manifest.append(dict(model_identity=identity,rule=rule,lambda_value=penalty,fold=i,training_patients=json.dumps(sorted(tr.patient_id.unique())),validation_patients=json.dumps(sorted(test.patient_id.unique())),train_patient_count=tr.patient_id.nunique(),validation_patient_count=test.patient_id.nunique(),fold_patient_equal_MAE=float(errors.groupby('patient_id').absolute_error.mean().mean()),frozen_inner_state_json=json.dumps(clean(model),sort_keys=True,separators=(',',':')),development_only=True))
                assert cv.prediction.notna().all();cv['absolute_error']=abs(cv.delta_eta-cv.prediction);cv['lambda']=penalty;cv['rule']=rule;cv['model_identity']=identity;cv['development_diagnostic_only']=True
                score=float(cv.groupby('patient_id').absolute_error.mean().mean());candidates.append((score,-penalty,penalty));allcv[penalty]=cv
            best=min(candidates)[2];cv=allcv[best];predictions.append(cv)
            lambda_selection.extend(dict(model_identity=identity,rule=rule,lambda_value=penalty,patient_equal_MAE=score,selected=penalty==best,tie_rule='stronger_penalty') for score,negative_penalty,penalty in candidates)
            final=fit_rule(d,names,best);actual_final+=1;final.update(question_id='Q_PCPC',rule=rule,survival_model_identity=identity,survival_model_binding=bindings[identity],training_patients=eligible,feature_manifest_sha256=feature_sha,planned_features_sha256=sha(OUT/'planned_rule_features.tsv'));modelpath=RUN/'rule_models'/('%s_%s.pkl'%(identity.replace('/','_'),rule));dump(modelpath,final)
            # JSON makes the frozen numerical rule reviewable without pickle imports.
            js(modelpath.with_suffix('.json'),dict(final,training_patients=eligible,survival_model_identity=identity,rule=rule,inner_folds=method))
            manifests.append(dict(question_id='Q_PCPC',model_identity=identity,rule=rule,status='trained_frozen',lambda_selected=best,inner_selection_MAE=min(candidates)[0],inner_grouping=method,patients=len(eligible),sources=nsources,rows=len(d),features=len(names),retained_columns=len(final['coef']),path=str(modelpath),sha256=sha(modelpath),training_only=True,independent_generalization_evidence=False))
            frozen.append(dict(question_id='Q_PCPC',rule=rule,survival_model_identity=identity,survival_model_sha256=bindings[identity]['sha256'],path=str(modelpath),sha256=sha(modelpath),json_sha256=sha(modelpath.with_suffix('.json'))))
            for k in [1,4]:
                sub=cv[cv.k.eq(k)];diagnostics.append(dict(model_identity=identity,rule=rule,k=k,patient_equal_MAE=float(sub.groupby('patient_id').absolute_error.mean().mean()),patients=sub.patient_id.nunique(),development_only=True,near_zero_states=int(sub.delta_eta.abs().le(.001).sum()),direction_accuracy=float((np.select([sub.prediction>.001,sub.prediction<-.001],[1,-1],0)==np.select([sub.delta_eta>.001,sub.delta_eta<-.001],[1,-1],0)).mean())))
    assert actual_inner==180 and actual_final==12
    save('rule_fit_manifest.tsv',manifests);save('rule_cv_predictions.tsv',pd.concat(predictions,ignore_index=True));save('rule_cv_diagnostics.tsv',diagnostics)
    save('rule_inner_fit_manifest.tsv',inner_manifest);save('rule_lambda_selection.tsv',lambda_selection)
    js(OUT/'RULE_LOCK.json',dict(at=now(),status='trained_frozen',support=support,features=rule_spec,survival_model_bindings=bindings,feature_manifest_sha256=feature_sha,training_rows_sha256=sha(OUT/'rule_train_rows.tsv'),inner_fit_receipts_sha256=sha(OUT/'rule_inner_fit_manifest.tsv'),lambda_selection_sha256=sha(OUT/'rule_lambda_selection.tsv'),models=frozen,actual_inner_fits=actual_inner,actual_final_fits=actual_final,fold_method=method,folds=[sorted(s) for s in folds],RULE01_started=True,RULE01_training_complete=True,RULE01_training_not_estimable=False,near_zero_band=.001,future_evaluation=NCFG['rules'],survival_fits=0,heldout_evaluation_performed=False,independent_superiority_established=False))
    say('RULES_FROZEN',inner_fits=actual_inner,final_fits=actual_final)

if __name__=='__main__':main()
