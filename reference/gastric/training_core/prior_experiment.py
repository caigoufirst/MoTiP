"""Five pre-registered tissue-only development directions; no production imports."""
import os, sys, json, time, pickle, hashlib, warnings, traceback, ctypes
from pathlib import Path
from collections import defaultdict
from methods import *
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw, concordance_index_censored, brier_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info
read=base.read; write=base.write; now=base.now

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def folder(spec):return f"r{spec['repeat']}_f{spec['fold']}"
def cfg_id(c):return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:20]
def bank_id(c):return c['bank']+'_'+str(c.get('strength',0)).replace('.','p')

def catalogue():
    configs={}; families=defaultdict(list)
    def add(c, names):
        key=cfg_id(c);configs[key]=c
        for name in names:families[name].append(key)
    for scope in ['M0','M1']:
        for rank in [2,4]:
            for l1 in [.9,.5]:
                for j in range(12):
                    add(dict(scope=scope,bank='original',rank=rank,algorithm='elastic_net',l1=l1,j=j),[scope+'_PC_EN'])
            for lam in [10.,1.,.1,.01]:
                add(dict(scope=scope,bank='original',rank=rank,algorithm='ridge',lam=lam),[scope+'_PC_RIDGE'])
                if scope=='M1':
                    add(dict(scope=scope,bank='original',rank=rank,algorithm='offset',lam=lam),['M1_OFFSET'])
            for depth in [1,2]:
                for stages in [50,150]:
                    add(dict(scope=scope,bank='original',rank=rank,algorithm='boost',depth=depth,stages=stages),[scope+'_GBM'])
        for bank in ['global','conditional']:
            for rank in [2,4]:
                for strength in [1.,.1,0.]:
                    for lam in [10.,1.,.1,.01]:
                        names=[scope+('_GLOBAL' if bank=='global' else '_COND')]
                        if bank=='global' and strength==0:names.append(scope+'_GLOBAL0')
                        if bank=='conditional' and strength==0:names.append(scope+'_COND0')
                        add(dict(scope=scope,bank=bank,strength=strength,rank=rank,algorithm='ridge',lam=lam),names)
        for bank in ['count','resid']:
            for rank in [2,4]:
                for lam in [10.,1.,.1,.01]:
                    add(dict(scope=scope,bank=bank,rank=rank,algorithm='ridge',lam=lam),[scope+'_'+bank.upper()])
    for rank in [2,4]:
        for lam in [10.,1.,.1,.01]:
            add(dict(scope='T',bank='resid',rank=rank,algorithm='ridge',lam=lam),['T_RESID'])
    for lam in [10.,1.,.1,.01]:
        add(dict(scope='T',bank='none',rank=0,algorithm='ridge',lam=lam),['T0_RIDGE'])
    for depth in [1,2]:
        for stages in [50,150]:
            add(dict(scope='P0',bank='none',rank=0,algorithm='boost',depth=depth,stages=stages),['P0_GBM'])
    for name,ids in families.items():
        if name.endswith('_PC_EN'):
            ids.sort(key=lambda k:(configs[k]['rank'],configs[k]['j'],-configs[k]['l1']))
    return configs,dict(families)

CONFIGS,FAMILIES=catalogue()
SAFE_ORDER={
 'M0':['legacy_M0','M0_PC_EN','M0_PC_RIDGE','M0_COUNT','M0_GLOBAL','M0_COND0','M0_COND','M0_RESID','M0_GBM'],
 'M1':['legacy_P0','legacy_M1','M1_PC_EN','M1_PC_RIDGE','M1_OFFSET','M1_COUNT','M1_GLOBAL','M1_COND0','M1_COND','M1_RESID','M1_GBM'],
}

def original_scores(spec,name):
    q=pd.read_parquet(OLD/'folds'/folder(spec)/'inner_selection.parquet')
    q=q[(q.model==name)&(q.status=='success')];valid=[]
    for (l,j),v in q.groupby(['l1_ratio','alpha_index']):
        if sorted(v.inner.to_list())==[0,1,2]:valid.append((float(v.C.mean()),float(l),int(j),v.sort_values('inner').C.tolist()))
    best=max(v[0] for v in valid)
    chosen=min((v for v in valid if v[0]>=best-1e-10),key=lambda v:(v[2],-v[1]))
    return chosen[3]

def register():
    assert not (ROOT/'protocol/registration.json').exists()
    for d in ['folds','results','logs','provenance','scratch']: (ROOT/d).mkdir(parents=True,exist_ok=True)
    data=Data();inputs={}
    for p in sorted((OLD/'inputs').iterdir()):
        if p.is_file():inputs[str(p)]=sha(p)
    for n in ['counts.npy','totals.npy','group_index.npy','feature_metadata.json']:
        p=PREVIOUS/'inputs'/n;inputs[str(p)]=sha(p)
    for s in data.splits:
        for n in ['inner_selection.parquet','predictions.parquet']:
            p=OLD/'folds'/folder(s)/n;inputs[str(p)]=sha(p)
    write(ROOT/'protocol/registration.json',{
      'UTC':now(),'authorization':'根据五个优化方向和建议，进行优化',
      'plan_sha256':sha(ROOT/'protocol/PLAN.md'),'source_files':{str(p):sha(p) for p in sorted((ROOT/'source').iterdir()) if p.is_file()},
      'input_files':inputs,'candidates':CONFIGS,'families':FAMILIES,'safe_priority':SAFE_ORDER,
      'patients':len(data.y),'events':int(data.y['event'].sum()),'outer_splits':25,
      'full_P356_representation':True,'strict_validation':False,'formal_adoption':False,
      'worker_CPUs':list(range(64,80)),'coordinator_CPU':80,'GPU':False,
      'ridge_lambdas':[10.,1.,.1,.01],'bootstrap_n':2000,'bootstrap_seed':20260922,
      'solver':{'ridge_loss_normalization':'number of events','ties':'Breslow','gtol':1e-7,'ftol':1e-12,'maxiter':2000,'accepted_gradient_inf':2e-5},
      'numerical_amendment_sha256':sha(ROOT/'protocol/NUMERICAL_AMENDMENT.md') if (ROOT/'protocol/NUMERICAL_AMENDMENT.md').exists() else None,
      'software':{'numpy':np.__version__,'pandas':pd.__version__},
      'direction2_scope':'M1 only; a clinical offset would invalidate motif-only definition'})
    write(ROOT/'results/asset_audit.json',{'UTC':now(),'motifs':data.k,'rooted_categories':len(data.anchor['type']),
         'conditional_groups':len(data.anchor['root_groups']),'global_groups':data.anchor['global_groups'],
         'input_patient_order_verified':bool(np.array_equal(data.dictionary.type_key,data.defs.type_key.iloc[:data.k]))})
    print('Source, protocol, candidate catalogue and inputs frozen.',flush=True)

class Context:
    def __init__(self,data,tr,rows,seed,output=None):
        self.data=data;self.tr=np.asarray(tr);self.rows=np.asarray(rows);self.seed=seed;self.output=output
        self.clinical,self.cx,self.clin_eta=clinical_fit(data,self.tr)
        self.comp_state,self.comp=composition_fit(data,self.tr)
        self.banks={};self.en={};self.offset_train=None;self.offset_splits=None
    def bank(self,c):
        key=bank_id(c)
        if key not in self.banks:
            state,x=factor_fit(self.data,self.tr,c['bank'],c.get('strength',0.))
            self.banks[key]=(state,x)
            if self.output:
                with (self.output/'transforms'/f'{key}.pkl').open('wb') as f:pickle.dump(state,f,protocol=5)
        return self.banks[key]
    def design(self,c):
        parts=[];penalty=[];bank=None
        if c['scope']!='M0' and c['algorithm']!='offset':parts.append(self.cx);penalty.extend([0.]*self.cx.shape[1])
        if c['scope']=='T':parts.append(self.comp);penalty.extend([1.]*self.comp.shape[1])
        if c['bank']!='none':
            bank,z=self.bank(c);z=z[:,bank['within']<c['rank']]
            parts.append(z);penalty.extend([1.]*z.shape[1])
        return np.asfortranarray(np.column_stack(parts)),np.array(penalty),bank
    def fit(self,c):
        data=self.data;tr=self.tr;rows=self.rows;x,penalty,bank=self.design(c);alg=c['algorithm'];alpha=None
        if alg=='elastic_net':
            key=json.dumps({k:v for k,v in c.items() if k!='j'},sort_keys=True)
            if key not in self.en:
                if self.output:
                    j=c['j'];n=max(2,j+1);minimum=.99 if j==0 else data.reg['alpha_fractions'][j]
                else:n=12;minimum=.05
                model=CoxnetSurvivalAnalysis(n_alphas=n,alpha_min_ratio=minimum,l1_ratio=c['l1'],penalty_factor=penalty,
                       normalize=False,tol=data.reg['solver_tolerance'],max_iter=data.reg['max_iterations'],fit_baseline_model=False)
                try:
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter('always');model.fit(x[tr],data.y[tr])
                    bad=[str(w.message) for w in seen if issubclass(w.category,(ConvergenceWarning,RuntimeWarning)) or 'convergen' in str(w.message).lower()]
                    if bad:raise RuntimeError('Invalid elastic-net path: '+str(bad))
                    if not np.isfinite(model.coef_).all():raise RuntimeError('Nonfinite elastic-net coefficients')
                    self.en[key]=model
                except Exception as ex:self.en[key]=ex
            model=self.en[key]
            if isinstance(model,Exception):raise model
            if c['j']>=len(model.alphas_):raise RuntimeError('Requested alpha absent from fitted path')
            alpha=float(model.alphas_[c['j']]);eta=model.predict(x,alpha=alpha)
        elif alg in ['ridge','offset']:
            offset=None
            if alg=='offset':
                if self.offset_train is None:self.offset_train,self.offset_splits=crossfit_offsets(data,tr,self.seed+7001)
                offset=self.offset_train
            model=RidgeCox(c['lam']).fit(x[tr],data.y[tr],penalty,offset)
            eta=model.predict(x)
            if alg=='offset':eta=eta+offset_values(self.clinical,self.clin_eta,data.tau)
        elif alg=='boost':
            model=GradientBoostingSurvivalAnalysis(loss='coxph',learning_rate=.03,n_estimators=c['stages'],
                  max_depth=c['depth'],min_samples_leaf=20,subsample=.8,random_state=self.seed)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always');model.fit(x[tr],data.y[tr])
            bad=[str(w.message) for w in seen if issubclass(w.category,(ConvergenceWarning,RuntimeWarning))]
            if bad:raise RuntimeError('Invalid boosting fit: '+str(bad))
            eta=model.predict(x)
        else:raise ValueError(alg)
        assert np.isfinite(eta).all()
        baseline=LogBreslow(eta[tr],data.y[tr])
        result=survival(baseline,eta[rows],data.grid)
        bundle={'configuration':c,'model':model,'alpha':alpha,'baseline':baseline,
                'clinical':self.clinical,'composition':self.comp_state,
                'bank':None if c['bank']=='none' else bank_id(c),'training_rows':tr,
                'training_eta':eta[tr],'n_features':x.shape[1],
                'offset_crossfit':self.offset_train if alg=='offset' else None,
                'offset_splits':self.offset_splits if alg=='offset' else None}
        if self.output:
            with (self.output/'models'/f'{cfg_id(c)}.pkl').open('wb') as f:pickle.dump(bundle,f,protocol=5)
        return result,bundle

def predict_bundle(data,bundle,transform,rows):
    c=bundle['configuration'];parts=[];clinical=bundle['clinical'];rows=np.asarray(rows)
    cx=clinical_transform(data,clinical['state'],rows)
    if c['scope']!='M0' and c['algorithm']!='offset':parts.append(cx)
    if c['scope']=='T':
        q=bundle['composition'];parts.append((data.comp[np.ix_(rows,q['ids'])]-q['mean'])/q['scale'])
    if c['bank']!='none':parts.append(factor_transform(data,transform,rows)[:,transform['within']<c['rank']])
    x=np.column_stack(parts);model=bundle['model']
    eta=model.predict(x,alpha=bundle['alpha']) if c['algorithm']=='elastic_net' else model.predict(x)
    if c['algorithm']=='offset':eta+=offset_values(clinical,clinical['model'].predict(cx),data.tau)
    return survival(bundle['baseline'],eta,data.grid),eta

def candidate_summary(scores,ids):
    valid=[]
    for order,key in enumerate(ids):
        q=[v for v in scores if v['candidate']==key and v['status']=='success']
        if sorted(v['inner'] for v in q)!=[0,1,2]:continue
        values=[v['C'] for v in sorted(q,key=lambda v:v['inner'])]
        valid.append({'candidate':key,'mean_C':float(np.mean(values)),'scores':values,'order':order,
                      'standard_error':float(np.std(values,ddof=1)/np.sqrt(3))})
    if not valid:raise RuntimeError('No complete inner candidate for '+str(ids[:2]))
    best=max(v['mean_C'] for v in valid)
    return min((v for v in valid if v['mean_C']>=best-1e-10),key=lambda v:v['order'])

def selections_from_scores(scores):
    selected={name:candidate_summary(scores,ids) for name,ids in FAMILIES.items()}
    selected['M1_OFFSET_SAFE']=candidate_summary(scores,['legacy_P0']+FAMILIES['M1_OFFSET'])
    for scope,names in SAFE_ORDER.items():
        pool=[]
        for order,name in enumerate(names):
            v=dict(candidate_summary(scores,[name]) if name.startswith('legacy_') else selected[name])
            v.update(family=name,priority=order);pool.append(v)
        best=max(pool,key=lambda v:v['mean_C']);threshold=best['mean_C']-best['standard_error']
        choice=min((v for v in pool if v['mean_C']>=threshold-1e-10),key=lambda v:v['priority'])
        choice.update(one_SE_threshold=threshold,best_inner_family=best['family'])
        selected[scope+'_SAFE']=choice
    return selected

def predictions_frame(data,spec,outputs):
    tr=np.array(spec['train']);te=np.array(spec['test']);w=base.event_weights(data.y[tr],data.y[te],data.tau);rows=[]
    for name,surv in outputs.items():
        risk=1-surv[:,-1];secondary=base.secondary_rows(data.y[tr],data.y[te],surv,data.grid)
        assert np.isfinite(surv).all() and surv.min()>=0 and surv.max()<=1 and (np.diff(surv,axis=1)<=1e-12).all()
        assert abs(base.weighted_c(data.y[te],risk,w)-concordance_index_ipcw(data.y[tr],data.y[te],risk,tau=data.tau)[0])<1e-12
        for j,i in enumerate(te):
            row={'patient_id':data.patients.index[i],'row_index':int(i),'repeat':spec['repeat'],'fold':spec['fold'],
                 'model':name,'time':float(data.y['time'][i]),'event':bool(data.y['event'][i]),'risk_tau':float(risk[j]),'Uno_event_weight':float(w[j])}
            for k in range(12):row.update({f'survival_{k}':float(surv[j,k]),f'case_weight_{k}':float(secondary[k][0][j]),
                f'control_{k}':bool(secondary[k][1][j]),f'brier_{k}':float(secondary[k][2][j])})
            rows.append(row)
    return pd.DataFrame(rows)

def fit_outer(data,slot):
    started=time.monotonic();spec=data.splits[slot];out=ROOT/'folds'/folder(spec)
    for name in ['models','transforms']:(out/name).mkdir(parents=True,exist_ok=True)
    last=[0.]
    def progress(force=False,**kw):
        if force or time.monotonic()-last[0]>2:
            write(out/'progress.json',{'UTC':now(),'slot':slot,'pid':os.getpid(),**kw});last[0]=time.monotonic()
    scores=[];errors=[]
    old_scores={name:original_scores(spec,name) for name in ['M0','M1']}
    for i,inner in enumerate(spec['inner']):
        tr=np.array(inner['train']);iv=np.array(inner['validation']);context=Context(data,tr,iv,20260923+slot*31+i)
        clinical=survival(context.clinical['baseline'],context.clin_eta[iv],data.grid)
        c=float(concordance_index_ipcw(data.y[tr],data.y[iv],1-clinical[:,-1],tau=data.tau)[0])
        scores.append({'inner':i,'candidate':'legacy_P0','C':c,'status':'success'})
        for name in ['M0','M1']:scores.append({'inner':i,'candidate':'legacy_'+name,'C':old_scores[name][i],'status':'success'})
        for n,(key,cfg) in enumerate(CONFIGS.items()):
            progress(stage='inner',inner=i,candidate_number=n+1,total_candidates=len(CONFIGS),configuration=cfg)
            try:
                surv,bundle=context.fit(cfg)
                c=float(concordance_index_ipcw(data.y[tr],data.y[iv],1-surv[:,-1],tau=data.tau)[0])
                scores.append({'inner':i,'candidate':key,'C':c,'status':'success',
                               'n_features':bundle['n_features'],'ridge_gradient':getattr(bundle['model'],'gradient_inf_',None)})
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as ex:
                error={'inner':i,'candidate':key,'configuration':cfg,'error':repr(ex)};errors.append(error)
                scores.append({'inner':i,'candidate':key,'C':None,'status':'failed','error':repr(ex)})
        pd.DataFrame(scores).to_parquet(out/'inner_scores.parquet',index=False)
        write(out/'invalid_candidates.json',errors)
        write(out/f'clinical_numerics_inner{i}.json',{'clinical':context.clinical['numerical'],'offset_crossfits':context.offset_splits})
        del context
    selected=selections_from_scores(scores);write(out/'selected_candidates.json',selected)
    tr=np.array(spec['train']);te=np.array(spec['test']);old=pd.read_parquet(OLD/'folds'/folder(spec)/'predictions.parquet')
    outputs={name:old[old.model==name].set_index('row_index').loc[te][[f'survival_{k}' for k in range(12)]].to_numpy()
             for name in ['M0','P0','M1','T0','T1']}
    context=Context(data,tr,te,20260923+slot*31+9,out);fits={}
    # Prefix fits with different selected j must not share a truncated outer path.
    for key in sorted(set(v['candidate'] for v in selected.values())):
        if key.startswith('legacy_'):fits[key]=outputs[key.removeprefix('legacy_')];continue
        cfg=CONFIGS[key];context.en.clear();progress(force=True,stage='outer',configuration=cfg)
        fits[key]=context.fit(cfg)[0]
    for name,v in selected.items():outputs[name]=fits[v['candidate']]
    write(out/'clinical_numerics_outer.json',{'clinical':context.clinical['numerical'],'offset_crossfits':context.offset_splits})
    predictions_frame(data,spec,outputs).to_parquet(out/'predictions.parquet',index=False)
    import resource
    result={'UTC':now(),'status':'complete','slot':slot,'models':list(outputs),'inner_candidate_failures':len(errors),
            'seconds':time.monotonic()-started,'pid':os.getpid(),'CPU':sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'library_threads':threadpool_info(),
            'registration_sha256':sha(ROOT/'protocol/registration.json'),'saved_models':len(list((out/'models').glob('*.pkl')))}
    write(out/'complete.json',result);progress(force=True,stage='complete');return result

def validate():
    from sksurv.util import Surv
    from scipy.optimize import approx_fprime
    data=Data();checks={};rng=np.random.default_rng(20260923)
    for spec in data.splits:
        assert not set(spec['train'])&set(spec['test']) and set(spec['train'])|set(spec['test'])==set(range(len(data.y)))
        for q in spec['inner']:assert not set(q['train'])&set(q['validation']) and set(q['train'])|set(q['validation'])==set(spec['train'])
    assert np.array_equal(data.dictionary.type_key,data.defs.type_key.iloc[:data.k])
    assert np.array_equal(data.counts>0,np.asarray(data.x[:,2*data.k:])>0)
    # Root multiplicity is one per path, two per dyad, three per triangle.
    multiplicity=np.bincount(data.anchor['type'],weights=data.anchor['multiplicity'],minlength=data.k)
    expected=np.where(data.dictionary['shape'].eq('open_path'),1,data.dictionary.node_count)
    assert np.array_equal(multiplicity,expected)
    for kind in ['global','conditional']:
        assert np.array_equal(data.anchor_totals[kind].sum(1),data.counts@multiplicity)
    checks['rooted_denominator_conservation']=True
    x=rng.normal(size=(160,6));t=np.maximum(.1,np.round(rng.exponential(3,size=160)*np.exp(-x[:,0]),1))
    y=Surv.from_arrays(rng.random(160)<.75,t);penalty=np.r_[0.,np.ones(5)];beta=rng.normal(size=6)*.2
    off=rng.normal(size=160);obj=CoxObjective(x,y,penalty,.3,off)
    numeric=approx_fprime(beta,lambda b:obj(b)[0],1e-7)
    checks['gradient_finite_difference_error']=float(np.max(np.abs(numeric-obj(beta)[1])))
    assert checks['gradient_finite_difference_error']<1e-6
    ours=RidgeCox(.3).fit(x,y,penalty)
    reference=CoxPHSurvivalAnalysis(alpha=.3*y['event'].sum()*penalty,ties='breslow',n_iter=200,tol=1e-10).fit(x,y)
    checks['ridge_vs_library_coefficient_error']=float(np.max(np.abs(ours.coef_-reference.coef_)))
    assert checks['ridge_vs_library_coefficient_error']<2e-5
    # Offset changes the fitted contribution; constant shifts cannot change it.
    one=RidgeCox(.3).fit(x,y,penalty,off);two=RidgeCox(.3).fit(x,y,penalty,off+17.)
    checks['offset_shift_coefficient_error']=float(np.max(np.abs(one.coef_-two.coef_)))
    assert checks['offset_shift_coefficient_error']<2e-5
    z=rng.normal(size=(600,1));eta=rng.normal(size=600);eventtime=rng.exponential(size=600)*np.exp(-eta-1.4*z[:,0])
    yp=Surv.from_arrays(np.ones(600,bool),eventtime)
    fit=RidgeCox(.01).fit(z[:400],yp[:400],np.ones(1),eta[:400])
    c=concordance_index_censored(yp['event'][400:],yp['time'][400:],eta[400:]+fit.predict(z[400:]))[0]
    assert fit.coef_[0]>.8 and c>.7;checks['offset_positive_control_C']=float(c)
    # Stable survival and exact handling of event ties checked independently.
    et=rng.normal(size=160)*15;bl=LogBreslow(et,y);grid=np.linspace(.1,min(4.,t.max()),8)
    ts=np.unique(y['time'][y['event']]);inc=np.array([np.log(np.sum(y['event']&(y['time']==tt)))-logsumexp(et[y['time']>=tt]) for tt in ts])
    cum=np.logaddexp.accumulate(inc);ind=np.searchsorted(ts,grid,side='right')-1
    direct=np.ones((3,len(grid)))
    for j,v in enumerate(ind):
        if v>=0:
            with np.errstate(over='ignore'):direct[:,j]=np.exp(-np.exp(cum[v]+np.array([-20.,0.,30.])))
    assert np.allclose(survival(bl,[-20.,0.,30.],grid),direct,rtol=1e-12,atol=1e-14)
    checks['independent_Breslow_ties_extreme_scores']=True
    # Real data: learned preprocessing is invariant to held-out outcomes.
    tr=np.array(data.splits[0]['inner'][0]['train']);rows=np.array(data.splits[0]['inner'][0]['validation'])
    original_y=data.y.copy();bank_errors={}
    for kind,strength in [('original',0.),('global',.1),('conditional',.1),('count',0.),('resid',0.)]:
        state,scores=factor_fit(data,tr,kind,strength)
        replay=factor_transform(data,state,np.r_[tr,rows])
        error=float(np.max(np.abs(replay-scores[np.r_[tr,rows]])));assert error<1e-9
        data.y['event'][rows]=~original_y['event'][rows];data.y['time'][rows]=np.arange(len(rows))+1.
        state2,scores2=factor_fit(data,tr,kind,strength);data.y=original_y.copy()
        assert np.array_equal(scores,scores2) and np.array_equal(state['ids'],state2['ids'])
        # Check moments on training observations, never on the combined array.
        raw=raw_transform(data,state,tr)
        assert np.allclose(raw.mean(0),state['mean'],rtol=1e-10,atol=1e-10)
        assert np.allclose(raw.std(0),state['scale'],rtol=1e-9,atol=1e-10)
        bank_errors[kind]=error
    checks['factor_replay_max_errors']=bank_errors;checks['heldout_outcomes_invariant']=True
    # A small end-to-end trial uses only a training/inner validation split, not outer results.
    context=Context(data,tr,rows,20260923)
    for algorithm in ['elastic_net','ridge','offset','boost']:
        cfg=next(c for c in CONFIGS.values() if c['scope']=='M1' and c['algorithm']==algorithm)
        s,b=context.fit(cfg);assert s.shape==(len(rows),12)
        state,_=context.bank(cfg);replayed,_=predict_bundle(data,b,state,rows)
        assert np.max(np.abs(s-replayed))<1e-9
        assert np.allclose([v[2].mean() for v in base.secondary_rows(data.y[tr],data.y[rows],s,data.grid)],
                           brier_score(data.y[tr],data.y[rows],s,data.grid)[1],rtol=1e-12,atol=1e-12)
    checks['all_four_estimators_prediction_replay_and_Brier']=True
    write(ROOT/'results/validation.json',{'UTC':now(),'status':'passed','checks':checks})
    print(json.dumps(checks,ensure_ascii=False),flush=True)

def worker(index,pipes):
    own=pipes[index][1]
    for i,(parent,child) in enumerate(pipes):
        parent.close()
        if i!=index:child.close()
    os.sched_setaffinity(0,{64+index});ctypes.CDLL(None).prctl(41,1,0,0,0)
    import psutil,resource
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));data=Data()
    own.send({'pid':os.getpid(),'create_time':psutil.Process().create_time(),'CPU':64+index})
    while True:
        slot=own.recv()
        if slot is None:break
        try:own.send({'ok':True,'result':fit_outer(data,slot)})
        except BaseException as ex:
            value={'UTC':now(),'slot':slot,'error':repr(ex),'traceback':traceback.format_exc()}
            write(ROOT/'logs'/f'failure_{slot}_{time.time_ns()}.json',value);own.send({'ok':False,'result':value})
    own.close()

def run():
    import multiprocessing as mp,psutil,shutil
    from multiprocessing.connection import wait
    assert Path.cwd()==ROOT and os.sched_getaffinity(0)=={80}
    assert psutil.Process().cmdline()==['python'] and all(t['num_threads']==1 for t in threadpool_info())
    assert read(ROOT/'results/validation.json')['status']=='passed'
    reg=read(ROOT/'protocol/registration.json');assert all(sha(p)==v for p,v in reg['source_files'].items())
    assert sha(ROOT/'protocol/PLAN.md')==reg['plan_sha256'] and shutil.disk_usage(ROOT).free>50*1024**3
    jobs=[i for i in range(25) if not (ROOT/'folds'/f'r{i//5}_f{i%5}'/'complete.json').exists()]
    if not jobs:print('All folds already complete.',flush=True);return
    n=min(16,len(jobs));ctx=mp.get_context('fork');pipes=[ctx.Pipe() for _ in range(n)]
    workers=[ctx.Process(target=worker,args=(i,pipes)) for i in range(n)]
    for p in workers:p.start()
    identities=[]
    for p,c in pipes:c.close();identities.append(p.recv())
    write(ROOT/'provenance/runtime.json',{'UTC':now(),'pid':os.getpid(),'create_time':psutil.Process().create_time(),'workers':identities})
    queue=list(jobs);busy={};complete=25-len(jobs);failed=[]
    for i,(p,_) in enumerate(pipes):p.send(queue.pop(0));busy[p]=i
    while busy:
        for pipe in wait(list(busy),timeout=10):
            i=busy.pop(pipe)
            try:message=pipe.recv()
            except EOFError:message={'ok':False,'result':{'worker':i,'error':'EOF'}}
            if message['ok']:
                complete+=1;print(json.dumps(message['result']),flush=True)
            else:failed.append(message['result']);print(json.dumps(message),flush=True)
            if queue and not failed:pipe.send(queue.pop(0));busy[pipe]=i
            else:
                try:pipe.send(None)
                except BrokenPipeError:pass
        write(ROOT/'results/progress.json',{'UTC':now(),'completed':complete,'total':25,'active':len(busy),'pending':len(queue),'failed':failed})
        if any(not workers[i].is_alive() for i in busy.values()):raise RuntimeError('Active worker exited; inspect preserved evidence.')
    for p in workers:p.join()
    if failed:raise RuntimeError(f'{len(failed)} failed outer folds')
    assert complete==25;print('All five directions: 25 outer folds complete.',flush=True)

def main():
    mode=os.environ.get('FIVE_MODE','run')
    if mode=='register':register()
    elif mode=='validate':validate()
    elif mode=='run':run()
    elif mode=='deliver':
        from deliver import main as finish
        finish()
    else:raise ValueError(mode)
