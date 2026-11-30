"""Frozen-P356 conditional developmental prediction; no cell production imports."""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib, warnings, time, pickle, resource, ctypes
D=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922')
sys.path.insert(0,str(D/'vendor'))
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.integrate import trapezoid
from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis,CoxPHSurvivalAnalysis
from sksurv.nonparametric import CensoringDistributionEstimator,kaplan_meier_estimator
from sksurv.metrics import concordance_index_ipcw,concordance_index_censored,brier_score,cumulative_dynamic_auc
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits,threadpool_info
LIMITS=threadpool_limits(1)
pa.set_cpu_count(1);pa.set_io_thread_count(1)
ctypes.CDLL(None).prctl(41,1,0,0,0)
MODELS=['M0','P0','M1','T0','T1']
DELTA=[('M1','P0'),('M0','P0'),('M1','M0'),('T1','T0'),('T1','P0')]

def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.pending')
    with q.open('w') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Data:
    def __init__(self):
        self.reg=read(D/'protocol/registration.json')
        self.patients=pd.read_parquet(D/'inputs/patients.parquet')
        self.y=Surv.from_arrays(self.patients.event.astype(bool),self.patients.time)
        self.x=np.load(D/'inputs/motif_features.npy',mmap_mode='r')
        self.defs=pd.read_parquet(D/'inputs/feature_definitions.parquet')
        self.k=self.reg['source_motifs'];self.p=self.x.shape[1]
        assert self.p==3*self.k and np.array_equal(self.defs.feature_id,np.arange(self.p))
        comp=pd.read_parquet(D/'inputs/patient_composition.parquet').loc[self.patients.index]
        self.comp_names=[f'S{i}_area_fraction' for i in range(20) if i!=2]+['log_effective_D_area_um2']
        self.comp=comp[self.comp_names].to_numpy(float)
        self.tau=self.reg['tau_days'];self.grid=np.linspace(self.tau/12,self.tau,12)
        self.splits=read(D/'inputs/splits.json')

def clinical_matrix(data,tr,rows):
    p=data.patients
    median=float(np.nanmedian(p.age.iloc[tr]));assert np.isfinite(median)
    v=p.iloc[rows]
    raw=np.column_stack([v.age.fillna(median),v.male,*[v.stage.eq(s) for s in ('II','III','IV','unknown')],v.age.isna()]).astype(float)
    assert np.isfinite(raw).all()
    return raw,median

def prepare(data,tr,rows,model):
    """Every learned quantity uses tr only; rows are transform targets."""
    tr=np.asarray(tr);rows=np.asarray(rows);pieces=[];train=[];names=[];gids=[];penalty=[]
    reason=np.full(data.p,4,np.uint8) # not a motif-containing model
    if model!='M0':
        a,median=clinical_matrix(data,tr,tr);b,_=clinical_matrix(data,tr,rows)
        train.append(a);pieces.append(b);names+=data.reg['clinical'];gids+=list(range(-7,0));penalty += [0.]*7
    else:median=None
    if model in ('T0','T1'):
        train.append(data.comp[tr]);pieces.append(data.comp[rows]);names+=data.comp_names
        gids+=list(range(data.p,data.p+20));penalty += [1.]*20
    if model in ('M0','M1','T1'):
        count=np.sum(data.x[tr,2*data.k:]>0,axis=0)
        keep=np.tile(count>=max(10,int(np.ceil(.1*len(tr)))),3)
        reason[:]=1;reason[keep]=0
        ix=np.flatnonzero(keep)
        a=np.asarray(data.x[np.ix_(tr,ix)]);b=np.asarray(data.x[np.ix_(rows,ix)])
        train.append(a);pieces.append(b);names += [f'motif_{i}' for i in ix];gids+=ix.tolist();penalty += [1.]*len(ix)
    a=np.column_stack(train);b=np.column_stack(pieces);gids=np.asarray(gids);penalty=np.asarray(penalty)
    means=a.mean(0);scale=a.std(0);good=scale>1e-12
    for g in gids[~good]:
        if 0<=g<data.p:reason[g]=2
    # Exact duplicates only, independent of outcomes. Compare hashes AND bytes.
    seen={}
    for j in np.flatnonzero(good):
        if penalty[j]==0:continue
        raw=np.ascontiguousarray(a[:,j]);key=hashlib.sha256(raw.tobytes()).digest()
        if key in seen and np.array_equal(raw,a[:,seen[key]]):
            good[j]=False
            if 0<=gids[j]<data.p:reason[gids[j]]=3
        else:seen[key]=j
    assert np.any(good)
    means=means[good];scale=scale[good]
    return {'train':np.asfortranarray((a[:,good]-means)/scale),
            'test':np.asfortranarray((b[:,good]-means)/scale),'mean':means,'scale':scale,
            'gids':gids[good],'penalty':penalty[good],'names':np.asarray(names)[good],
            'reason':reason,'age_imputation':median}

def fit_path(x,y,penalty,l1,reg,through_index=None):
    n_alphas=len(reg['alpha_fractions']);minimum=.05
    if through_index is not None:
        # The outer model needs only the training-selected alpha. Computing
        # unused weaker penalties can overflow after the selected point.
        n_alphas=max(2,through_index+1)
        minimum=.99 if through_index==0 else reg['alpha_fractions'][through_index]
    m=CoxnetSurvivalAnalysis(n_alphas=n_alphas,alpha_min_ratio=minimum,
        l1_ratio=l1,penalty_factor=penalty,normalize=False,tol=reg['solver_tolerance'],
        max_iter=reg['max_iterations'],fit_baseline_model=True)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always');m.fit(x,y)
    bad=[str(w.message) for w in seen if issubclass(w.category,(ConvergenceWarning,RuntimeWarning)) or 'convergen' in str(w.message).lower()]
    if bad:raise RuntimeError('invalid Coxnet path: '+'; '.join(bad))
    assert np.isfinite(m.coef_).all()
    return m,[str(w.message) for w in seen]

def surv_values(model,x,grid,alpha=None):
    f=model.predict_survival_function(x,**({} if alpha is None else {'alpha':alpha}))
    # StepFunction returns a scalar for a length-one input; retain both axes.
    return np.vstack([np.atleast_1d(q(grid)) for q in f])

def event_weights(ytrain,ytest,tau):
    cens=CensoringDistributionEstimator().fit(ytrain)
    m=ytest['event']&(ytest['time']<tau)
    w=np.zeros(len(ytest))
    if np.any(m):w[m]=cens.predict_proba(ytest['time'][m])**-2
    return w

def pair_matrices(y,risk,weights):
    t=y['time'];e=y['event']
    comparable=(t[:,None]<t[None,:])|((t[:,None]==t[None,:])&e[:,None]&~e[None,:])
    diff=risk[:,None]-risk[None,:]
    score=(diff>1e-8).astype(float)+.5*(np.abs(diff)<=1e-8)
    denominator=comparable*weights[:,None]
    return denominator*score,denominator

def weighted_c(y,risk,w,multiplicity=None):
    a,b=pair_matrices(y,risk,w)
    counts=np.ones(len(y)) if multiplicity is None else multiplicity
    den=float(counts@b@counts)
    return float(counts@a@counts/den) if den else np.nan

def secondary_rows(ytrain,ytest,surv,grid):
    cens=CensoringDistributionEstimator().fit(ytrain);times=ytest['time'];event=ytest['event']
    output=[]
    for j,t in enumerate(grid):
        cases=event&(times<=t);controls=times>t
        wcase=np.zeros(len(times))
        if np.any(cases):wcase[cases]=1/cens.predict_proba(times[cases])
        g=float(cens.predict_proba([t])[0]);risk=1-surv[:,j]
        brier=wcase*surv[:,j]**2+controls*(1-surv[:,j])**2/g
        output.append((wcase,controls.astype(bool),brier))
    return output

def fit_outer(data,slot):
    spec=data.splits[slot];r=spec['repeat'];f=spec['fold'];out=D/'folds'/f'r{r}_f{f}';out.mkdir(exist_ok=True)
    tr=np.asarray(spec['train']);te=np.asarray(spec['test']);started=time.monotonic()
    predictions=[];selections=[];cv_rows=[];model_rows=[]
    write(out/'progress.json',{'status':'running','UTC':now(),'pid':os.getpid(),'repeat':r,'fold':f})
    for modelname in MODELS:
        write(out/'progress.json',{'status':'running','UTC':now(),'pid':os.getpid(),'repeat':r,'fold':f,'model':modelname})
        if modelname=='P0':
            prep=prepare(data,tr,te,modelname)
            model=CoxPHSurvivalAnalysis(alpha=0,ties='breslow',n_iter=200,tol=1e-9)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always');model.fit(prep['train'],data.y[tr])
            if seen:raise RuntimeError('clinical Cox warning: '+str([str(w.message) for w in seen]))
            alpha=None;l1=None;fraction=None;coef=model.coef_;chosen_score=None
        else:
            scores={};candidate_errors=[]
            for inneridx,inner in enumerate(spec['inner']):
                it=np.asarray(inner['train']);iv=np.asarray(inner['validation']);ip=prepare(data,it,iv,modelname)
                for l1 in data.reg['elastic_net_l1_ratios']:
                    try:
                        fitted,notes=fit_path(ip['train'],data.y[it],ip['penalty'],l1,data.reg)
                        for j,alpha in enumerate(fitted.alphas_):
                            risk=1-surv_values(fitted,ip['test'],[data.tau],alpha)[:,0]
                            score=float(concordance_index_ipcw(data.y[it],data.y[iv],risk,tau=data.tau)[0])
                            scores.setdefault((l1,j),[]).append(score)
                            cv_rows.append({'model':modelname,'repeat':r,'fold':f,'inner':inneridx,'l1_ratio':l1,
                                            'alpha_index':j,'alpha':float(alpha),'alpha_fraction':float(alpha/fitted.alphas_[0]),'C':score,'status':'success'})
                    except (ArithmeticError,ValueError,RuntimeError) as err:
                        candidate_errors.append(repr(err));cv_rows.append({'model':modelname,'repeat':r,'fold':f,'inner':inneridx,'l1_ratio':l1,'status':'failed','reason':repr(err)})
            valid=[(np.mean(v),l,j) for (l,j),v in scores.items() if len(v)==3]
            if not valid:raise RuntimeError(f'{modelname}: no valid 3-inner-fold candidate: {candidate_errors}')
            best=max(v[0] for v in valid)
            # Small index = larger alpha, then larger l1 ratio.
            chosen_score,l1,j=sorted([v for v in valid if v[0]>=best-1e-10],key=lambda v:(v[2],-v[1]))[0]
            prep=prepare(data,tr,te,modelname)
            write(out/f'{modelname}_selected_hyperparameters.json',{'l1_ratio':l1,'alpha_index':j,'fraction':data.reg['alpha_fractions'][j],'selection_uses':'inner_validation_only'})
            model,notes=fit_path(prep['train'],data.y[tr],prep['penalty'],l1,data.reg,through_index=j)
            if j>=len(model.alphas_):raise RuntimeError('selected relative alpha absent from outer path')
            alpha=float(model.alphas_[j]);fraction=float(alpha/model.alphas_[0]);coef=model.coef_[:,j]
        survival=surv_values(model,prep['test'],data.grid,alpha);risk=1-survival[:,-1]
        w=event_weights(data.y[tr],data.y[te],data.tau)
        c=float(concordance_index_ipcw(data.y[tr],data.y[te],risk,tau=data.tau)[0])
        assert abs(c-weighted_c(data.y[te],risk,w))<1e-12
        sec=secondary_rows(data.y[tr],data.y[te],survival,data.grid)
        for j,index in enumerate(te):
            row={'patient_id':data.patients.index[index],'row_index':int(index),'repeat':r,'fold':f,'model':modelname,
                 'time':float(data.y['time'][index]),'event':bool(data.y['event'][index]),'risk_tau':float(risk[j]),'Uno_event_weight':float(w[j])}
            for q in range(len(data.grid)):
                row[f'survival_{q}']=float(survival[j,q]);row[f'case_weight_{q}']=float(sec[q][0][j]);row[f'control_{q}']=bool(sec[q][1][j]);row[f'brier_{q}']=float(sec[q][2][j])
            predictions.append(row)
        raw=coef/prep['scale'];motif_coef=np.zeros(data.p);motif_raw=np.zeros(data.p)
        motif_mean=np.full(data.p,np.nan);motif_scale=np.full(data.p,np.nan)
        mask=(prep['gids']>=0)&(prep['gids']<data.p);ix=prep['gids'][mask]
        motif_coef[ix]=coef[mask];motif_raw[ix]=raw[mask];motif_mean[ix]=prep['mean'][mask];motif_scale[ix]=prep['scale'][mask]
        if modelname in ('M0','M1','T1'):
            selection=pd.DataFrame({'feature_id':np.arange(data.p),'model':modelname,'repeat':r,'fold':f,
                'eligible':prep['reason']==0,'filter_reason_code':prep['reason'],'selected':np.abs(motif_coef)>1e-8,
                'coef_standardized':motif_coef,'coef_raw_transform_units':motif_raw,
                'train_mean':motif_mean,'train_scale':motif_scale,'model_success':True})
            selection.to_parquet(out/f'{modelname}_selection.parquet',index=False)
        coef_table=pd.DataFrame({'name':prep['names'],'feature_id':prep['gids'],'mean':prep['mean'],'scale':prep['scale'],
                                'coef_standardized':coef,'coef_raw_transform_units':raw,'penalty_factor':prep['penalty']})
        coef_table.to_parquet(out/f'{modelname}_coefficients.parquet',index=False)
        with (out/f'{modelname}_model.pkl').open('wb') as file:pickle.dump({'model':model,'alpha':alpha,'age_imputation':prep['age_imputation'],'columns':coef_table},file)
        model_rows.append({'model':modelname,'repeat':r,'fold':f,'status':'success','selected_motif_features':int(np.sum(np.abs(motif_coef)>1e-8)),
                           'C':c,'n_test':len(te),'test_events':int(data.y['event'][te].sum()),'alpha':alpha,'alpha_fraction':fraction,'l1_ratio':l1,
                           'inner_C':None if chosen_score is None else float(chosen_score),'n_fitted_columns':len(coef)})
        pd.DataFrame(model_rows).to_csv(out/'model_status.tsv',sep='\t',index=False)
    pd.DataFrame(predictions).to_parquet(out/'predictions.parquet',index=False)
    pd.DataFrame(cv_rows).to_parquet(out/'inner_selection.parquet',index=False)
    result={'UTC':now(),'status':'complete','slot':slot,'repeat':r,'fold':f,'models':model_rows,'elapsed_seconds':time.monotonic()-started,
            'pid':os.getpid(),'CPU':list(os.sched_getaffinity(0)),'library_threads':threadpool_info(),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'registration_sha256':digest(D/'protocol/registration.json')}
    write(out/'complete.json',result)
    return {k:result[k] for k in ('UTC','status','slot','elapsed_seconds','pid')}

def validate():
    """Independent library comparisons and positive-control synthetic fit."""
    data=Data();rng=np.random.default_rng(20260922)
    for s in data.splits:
        assert not set(s['train'])&set(s['test'])
        for i in s['inner']:
            assert set(i['train'])|set(i['validation'])==set(s['train'])
            assert not set(i['train'])&set(i['validation'])
    yt=Surv.from_arrays([1,0,1,1,0,1,0,1,0,1],[1,2,2,3,4,5,7,8,9,11])
    yv=Surv.from_arrays([1,0,1,1,0,1],[2,2,3,5,6,8]);risk=np.array([.8,.8,.6,.9,.2,.1]);tau=7.
    w=event_weights(yt,yv,tau)
    assert abs(weighted_c(yv,risk,w)-concordance_index_ipcw(yt,yv,risk,tau=tau)[0])<1e-12
    surv=np.array([[.9,.7],[.8,.6],[.7,.4],[.95,.8],[.6,.2],[.9,.75]])
    grid=np.array([3.,5.]);sec=secondary_rows(yt,yv,surv,grid)
    assert np.allclose([x[2].mean() for x in sec],brier_score(yt,yv,surv,grid)[1])
    empty_case=secondary_rows(yt,yv,surv[:,:1],np.array([.5]))[0]
    assert not np.any(empty_case[0]) and np.all(empty_case[1])
    assert np.allclose(empty_case[2],(1-surv[:,0])**2)
    for j in range(2):
        cases=sec[j][0];controls=sec[j][1];z=1-surv[:,j];diff=z[:,None]-z[None,:]
        auc=float(np.sum(cases[:,None]*controls[None,:]*((diff>1e-8)+.5*(np.abs(diff)<=1e-8)))/(cases.sum()*controls.sum()))
        expected=cumulative_dynamic_auc(yt,yv,z,[grid[j]])[0][0];assert abs(auc-expected)<1e-12
    # Fixed multiplicities must equal physical paired patient replication.
    m=np.array([2,1,0,1,1,1]);ii=np.repeat(np.arange(len(yv)),m)
    assert abs(weighted_c(yv,risk,w,m)-weighted_c(yv[ii],risk[ii],w[ii]))<1e-12
    x=rng.normal(size=(120,7));event=np.ones(120,bool);t=rng.exponential(size=120)*np.exp(-x[:,0])+.1
    y=Surv.from_arrays(event,t);pen=np.ones(7);pen[0]=0
    fit,notes=fit_path(x,y,pen,.5,data.reg);assert fit.coef_[0,-1]>.3
    for j in [0,3,7]:
        prefix,_=fit_path(x,y,pen,.5,data.reg,through_index=j)
        assert np.allclose(prefix.alphas_[:j+1],fit.alphas_[:j+1],rtol=1e-12,atol=1e-12)
        assert np.allclose(prefix.coef_[:,:j+1],fit.coef_[:,:j+1],rtol=1e-7,atol=1e-9)
    s=surv_values(fit,x,[.5],fit.alphas_[0]);assert s.shape==(120,1) and np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
    assert surv_values(fit,x[:1],[.2,.5],fit.alphas_[0]).shape==(1,2)
    # Scaling and column choice depend only on training rows.
    tr=np.arange(50);te=np.arange(50,60);a=prepare(data,tr,te,'P0')
    old=data.patients.copy();data.patients.iloc[te,data.patients.columns.get_loc('age')]=10000
    b=prepare(data,tr,te,'P0');data.patients=old
    assert np.array_equal(a['mean'],b['mean']) and np.array_equal(a['scale'],b['scale'])
    write(D/'results/necessary_validation.json',{'status':'passed','UTC':now(),'Uno_library_ties_truncation':'passed',
        'Brier_AUC_library':'passed','patient_bootstrap_pairing':'passed','25_splits_leakage':'passed',
        'training_only_preprocess':'passed','synthetic_coxnet_positive_control':'passed'})
    print('stage1 necessary validation passed',flush=True)

def aggregate():
    data=Data();paths=[D/'folds'/f"r{s['repeat']}_f{s['fold']}" for s in data.splits]
    assert all((p/'complete.json').exists() for p in paths),'25 successful outer trainings required'
    pred=pd.concat([pd.read_parquet(p/'predictions.parquet') for p in paths],ignore_index=True)
    assert len(pred)==len(data.y)*5*5 and not pred.duplicated(['patient_id','repeat','model']).any()
    pred.to_parquet(D/'results/outer_validation_predictions.parquet',index=False)
    performance=[];secondary=[];calibration=[];pair_num={};pair_den={}
    for repeat in range(5):
        for model in MODELS:
            q=pred[(pred['repeat']==repeat)&(pred.model==model)].sort_values('row_index')
            assert np.array_equal(q.row_index,np.arange(len(data.y)))
            risk=q.risk_tau.to_numpy();w=q.Uno_event_weight.to_numpy()
            a,b=pair_matrices(data.y,risk,w);pair_num[repeat,model]=a;pair_den[repeat,model]=b
            c=float(a.sum()/b.sum());harrell=float(concordance_index_censored(data.y['event'],data.y['time'],risk)[0])
            performance.append({'repeat':repeat,'model':model,'C_Uno':c,'C_Harrell_sensitivity':harrell,'n':len(q),'events':int(q.event.sum()),'tau_days':data.tau})
            for j,t in enumerate(data.grid):
                case=q[f'case_weight_{j}'].to_numpy();controls=q[f'control_{j}'].to_numpy();z=1-q[f'survival_{j}'].to_numpy()
                diff=z[:,None]-z[None,:];den=case.sum()*controls.sum()
                auc=float(np.sum(case[:,None]*controls[None,:]*((diff>1e-8)+.5*(np.abs(diff)<=1e-8)))/den) if den else np.nan
                secondary.append({'repeat':repeat,'model':model,'time_days':float(t),'Brier':q[f'brier_{j}'].mean(),'AUC':auc})
            # Descriptive validation calibration, no recalibration of predictions.
            groups=np.array_split(np.argsort(risk,kind='stable'),5)
            for binid,ix in enumerate(groups):
                times,probs=kaplan_meier_estimator(data.y['event'][ix],data.y['time'][ix])
                at=np.searchsorted(times,data.tau,side='right')-1
                observed=1-(probs[at] if at>=0 else 1.)
                calibration.append({'repeat':repeat,'model':model,'risk_quintile':binid+1,'n':len(ix),
                                    'predicted_risk':float(risk[ix].mean()),'KM_observed_risk':float(observed),'tau_days':data.tau})
    perf=pd.DataFrame(performance);sec=pd.DataFrame(secondary)
    perf.to_csv(D/'results/c_index_by_repeat.tsv',sep='\t',index=False)
    sec.to_csv(D/'results/secondary_metrics_by_repeat.tsv',sep='\t',index=False)
    pd.DataFrame(calibration).to_csv(D/'results/calibration_by_repeat.tsv',sep='\t',index=False)
    # Joint patient bootstrap: one multiplicity vector for all repeats/models.
    rng=np.random.default_rng(data.reg['bootstrap']['seed']);count=rng.multinomial(len(data.y),np.full(len(data.y),1/len(data.y)),size=2000).astype(float)
    boot={m:[] for m in MODELS}
    for m in MODELS:
        for r in range(5):
            den=np.einsum('bi,bi->b',count@pair_den[r,m],count)
            num=np.einsum('bi,bi->b',count@pair_num[r,m],count)
            assert np.all(den>0);boot[m].append(num/den)
        boot[m]=np.mean(boot[m],axis=0)
    estimates={m:float(perf.loc[perf.model==m,'C_Uno'].mean()) for m in MODELS}
    rows=[]
    for m in MODELS:
        lo,hi=np.quantile(boot[m],[.025,.975]);rows.append({'metric':'C','comparison':m,'estimate':estimates[m],'CI95_low':lo,'CI95_high':hi})
    for a,b in DELTA:
        lo,hi=np.quantile(boot[a]-boot[b],[.025,.975]);rows.append({'metric':'delta_C','comparison':a+'-'+b,'estimate':estimates[a]-estimates[b],'CI95_low':lo,'CI95_high':hi})
    report=pd.DataFrame(rows);report['n']=len(data.y);report['events']=int(data.y['event'].sum());report['tau_days']=data.tau
    report['interval_scope']='patient bootstrap conditional on fixed OOF predictions and full-P356 representation'
    report.to_csv(D/'results/c_index_and_paired_deltas.tsv',sep='\t',index=False)
    np.savez_compressed(D/'results/paired_bootstrap_2000.npz',**boot)
    ibs=[]
    for (r,m),group in sec.groupby(['repeat','model']):
        group=group.sort_values('time_days');ibs.append({'repeat':int(r),'model':m,'IBS':float(trapezoid(group.Brier,group.time_days)/(data.grid[-1]-data.grid[0]))})
    pd.DataFrame(ibs).to_csv(D/'results/integrated_brier_by_repeat.tsv',sep='\t',index=False)
    # 25-coefficient feature and motif stability, separately for each model.
    all_feature=[];all_motif=[];coefficient_store={}
    for model in ('M0','M1','T1'):
        tables=[pd.read_parquet(p/f'{model}_selection.parquet').sort_values('feature_id') for p in paths]
        coef=np.column_stack([q.coef_standardized.to_numpy() for q in tables]);coefficient_store[model]=coef
        chosen=np.abs(coef)>1e-8;pos=np.sum(coef>1e-8,axis=1);neg=np.sum(coef< -1e-8,axis=1);num=chosen.sum(1)
        summary=data.defs.copy();summary['model']=model;summary['n_models_success']=25
        summary['n_eligible']=np.column_stack([q.eligible for q in tables]).sum(1)
        summary['n_selected']=num;summary['selection_frequency']=num/25
        summary['positive']=pos;summary['negative']=neg;summary['zero']=25-num
        summary['direction_consistency']=np.divide(np.maximum(pos,neg),num,out=np.full(data.p,np.nan),where=num>0)
        for name,quant in [('p05',.05),('q25',.25),('median',.5),('q75',.75),('p95',.95)]:
            summary['all25_'+name]=np.quantile(coef,quant,axis=1)
            summary['selected_'+name]=[float(np.quantile(row[sel],quant)) if np.any(sel) else np.nan for row,sel in zip(coef,chosen)]
        summary['all25_IQR']=summary.all25_q75-summary.all25_q25
        summary['selected_IQR']=summary.selected_q75-summary.selected_q25
        all_feature.append(summary)
        motif_chosen=chosen.reshape(3,data.k,25).any(0)
        mt=pd.DataFrame({'type_key':data.defs.type_key.iloc[:data.k],'model':model,'n_outer_models':25,
                         'n_selected_any_feature':motif_chosen.sum(1),'frequency_any_feature':motif_chosen.mean(1)})
        all_motif.append(mt)
        np.save(D/f'results/{model}_coefficients_all25.npy',coef,allow_pickle=False)
    stability=pd.concat(all_feature,ignore_index=True);stability.to_parquet(D/'results/feature_selection_stability.parquet',index=False)
    motif=pd.concat(all_motif,ignore_index=True);motif.to_parquet(D/'results/motif_selection_stability.parquet',index=False)
    # Machine-readable manifest references all 75 full candidate selection tables.
    write(D/'results/outer_training_selection_25.json',{'status':'complete','models':['M0','M1','T1'],
         'folds_per_model':25,'feature_identity':'fixed full-P356 type key + definition',
         'tables':[str(p/f'{m}_selection.parquet') for p in paths for m in ('M0','M1','T1')],
         'feature_mapping':str(D/'inputs/feature_definitions.parquet'),
         'reason_codes':{'0':'eligible','1':'training_rare_type','2':'training_zero_variance','3':'training_exact_duplicate','4':'not_in_model'},
         'failure_policy':'no failed fits present; future failed coefficients must remain NA, not zero'})
    # Export standard plots for sharing; raw numeric tables remain authoritative.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4));crows=report[report.metric=='C']
    ax.errorbar(crows.estimate,np.arange(5),xerr=np.vstack([crows.estimate-crows.CI95_low,crows.CI95_high-crows.estimate]),fmt='o',capsize=4)
    ax.set_yticks(np.arange(5),['motif-only','clinical','clinical + motif','clinical + composition/area','clinical + composition/area + motif'])
    ax.set_xlabel(f'Uno C at {data.tau:g} days (conditional developmental OOF)');fig.tight_layout();fig.savefig(D/'results/c_index.pdf');fig.savefig(D/'results/c_index.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));delta=report[report.metric=='delta_C']
    ax.errorbar(delta.estimate,np.arange(len(delta)),xerr=np.vstack([delta.estimate-delta.CI95_low,delta.CI95_high-delta.estimate]),fmt='o',capsize=4)
    ax.axvline(0,color='grey',ls='--');ax.set_yticks(np.arange(len(delta)),delta.comparison);ax.set_xlabel('Paired delta Uno C; conditional patient-bootstrap 95% interval');fig.tight_layout();fig.savefig(D/'results/delta_c.pdf');plt.close(fig)
    for model,coef in coefficient_store.items():
        top=stability[stability.model==model].sort_values(['n_selected','feature_id'],ascending=[False,True]).head(20)
        fig,axes=plt.subplots(1,3,figsize=(17,7));yy=np.arange(len(top))
        labels=[f'{int(row.feature_id)}: {row.definition}' for row in top.itertuples()]
        axes[0].barh(yy,top.selection_frequency);axes[0].set_yticks(yy,labels);axes[0].set_xlim(0,1);axes[0].set_xlabel('Selection frequency / 25')
        axes[1].boxplot(coef[top.feature_id.to_numpy()].T,orientation='horizontal',tick_labels=labels,showfliers=True)
        axes[1].axvline(0,color='grey',ls='--');axes[1].set_xlabel('Training-standardized coefficients, all 25 (zeros included)')
        selected_values=[row[np.abs(row)>1e-8] if np.any(np.abs(row)>1e-8) else np.array([np.nan]) for row in coef[top.feature_id.to_numpy()]]
        axes[2].boxplot(selected_values,orientation='horizontal',tick_labels=labels,showfliers=True)
        axes[2].axvline(0,color='grey',ls='--');axes[2].set_xlabel('Coefficients conditional on selection')
        fig.suptitle(model+' stability; feature ID mapping in feature_definitions.parquet');fig.tight_layout();fig.savefig(D/f'results/{model}_selection_stability.pdf');plt.close(fig)
    conclusion={'UTC':now(),'status':'complete','analysis_label':data.reg['analysis_label'],'strict_end_to_end_validation':False,
        'outer_trainings':25,'models_per_training':5,'successful_models':125,'n_patients':len(data.y),'events':int(data.y['event'].sum()),
        'tau_days':data.tau,'performance':report.drop(columns=['interval_scope']).to_dict('records'),
        'clinical_increment_positive':estimates['M1']>estimates['P0'],
        'clinical_increment_CI_excludes_zero':bool(report.loc[report.comparison=='M1-P0','CI95_low'].iloc[0]>0),
        'no_causal_or_formal_confirmation_claim':True,'cell_stage_started':False,
        'limitations':['full-P356 representation learned using validation patients: conditional developmental exploration',
                      'patient bootstrap conditions on fixed OOF fits; retraining/representation uncertainty excluded',
                      'single TCGA development cohort, no external validation; 11 invalid endpoints excluded'],
        'results_directory':str(D/'results')}
    write(D/'results/summary.json',conclusion)
    text=['# 第一阶段：固定字典条件下的开发预测分析','',
          f'完成25次外层训练、每次5个比较模型；{len(data.y)}人，{int(data.y["event"].sum())}个死亡事件，评价截断{data.tau:g}天。',
          '','当前表示在全356人上学得，本报告属于开发探索，不能称为严格端到端无泄漏验证。',
          '区间为固定OOF预测条件下的患者配对bootstrap（2000次），未包含重训练不确定性。','',
          '| 指标 | 比较 | 估计 | 95%区间 |','|---|---|---:|---|']
    text += [f'| {row.metric} | {row.comparison} | {row.estimate:.4f} | {row.CI95_low:.4f} – {row.CI95_high:.4f} |' for row in report.itertuples()]
    text += ['', 'M0=motif-only；P0=临床；M1=临床+motif；T0=临床+组织组成/取材量；T1=T0+motif。',
             '', '选择稳定性：feature_selection_stability.parquet及motif_selection_stability.parquet；75张逐候选表由outer_training_selection_25.json索引。',
             '过滤、未入选成功模型系数为0；本次25次齐全。方向一致性仅以非零入选系数为分母；低频入选不能因方向100%就称稳定。',
             '临床和OS来源：历史锁定TCGA-CDR患者表，仅读取356名开发患者；11人OS缺失/非正排除并保留原因，登记取材日均为诊断日。',
             '未解封确认患者，未读取外部队列，未启动细胞统计阶段；细胞生产保持原实例。',
             '', '下一步另案严格折内共享表示/状态/几何重建及跨折身份对齐；当前数据不能替代该验证。',
             '', '方法依据：[Coxnet官方文档](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.linear_model.CoxnetSurvivalAnalysis.html)；[Uno C官方文档](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_ipcw.html)。']
    (D/'results/REPORT.md').write_text('\n'.join(text)+'\n')
    print(json.dumps({'status':'complete','results':str(D/'results'),'performance':rows}),flush=True)
