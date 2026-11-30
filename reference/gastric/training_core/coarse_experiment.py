"""Frozen coarse refinement, two batches and source-grouped validation."""
import os,sys,time,pickle,traceback,ctypes
from collections import defaultdict
from methods import *
from features import ExtendedData,bank_fit,bank_transform,cox_scores,raw_transform_new,background_expected
import prior_experiment as prior
from sklearn.model_selection import StratifiedGroupKFold
from sksurv.metrics import concordance_index_ipcw
from threadpoolctl import threadpool_info
read=base.read;write=base.write;now=base.now;sha=prior.sha;cfg_id=prior.cfg_id
COND=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_conditional_offset_v1_20260923')
SIX=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_six_directions_v1_20260923')
BASELINES=['M0','P0','M1','T0','M0_COND0','M1_OFFSET','M1_COND_OFFSET','M0_COARSE_ONLY','M1_COARSE_ONLY','M1_SCORE_LINEAR']
MODE=os.environ.get('COARSE_MODE','A')

def folder(spec):return 'site_f'+str(spec['fold']) if spec['evaluation']=='source' else prior.folder(spec)
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.pending')
    with tmp.open('wb') as f:pickle.dump(value,f,protocol=5);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def undump(path):
    with Path(path).open('rb') as f:return pickle.load(f)

def core_config(scope,rank,lam,kind='coarse_only'):
    c=dict(scope=scope,bank='conditional',strength=0.,rank=rank,algorithm='ridge' if scope=='M0' else 'offset',lam=lam)
    if kind!='fine':c['variant']=kind
    return c

def catalogue():
    configs={};families={'A':defaultdict(list),'B':defaultdict(list)}
    def add(c,b,names):
        k=cfg_id(c);configs[k]=c
        for n in names:families[b][n].append(k)
    for scope in ['M0','P0']:
        s='M0' if scope=='M0' else 'M1'
        for rank in [2,4]:
            for lam in [10.,1.,.1,.01]:
                c=core_config(scope,rank,lam)
                add(c,'A',[s+'_COARSE_ONLY',s+'_SMOOTH',s+'_OPPORTUNITY',s+'_RANK',s+'_SPCA',s+'_DROP_VIEW'])
                add(c,'B',[s+'_COARSE_ONLY',s+'_MIDDLE',s+'_DETAIL',s+'_BACKGROUND',s+'_BACKGROUND_ADD'])
                fine=core_config(scope,rank,lam,'fine')
                for b in ['A','B']:add(fine,b,[s+('_COND0' if scope=='M0' else '_COND_OFFSET')])
                for strength in [.03,.1]:add(dict(c,variant='smooth',strength=strength),'A',[s+'_SMOOTH'])
                for rho in [4.,16.]:add(dict(c,variant='opportunity',rho=rho),'A',[s+'_OPPORTUNITY'])
                for fraction in [.1,.25]:add(dict(c,variant='spca',fraction=fraction),'A',[s+'_SPCA'])
                for group in range(3):add(dict(c,variant='drop_view',group=group),'A',[s+'_DROP_VIEW'])
                add(dict(c,variant='middle'),'B',[s+'_MIDDLE'])
                add(dict(c,variant='background'),'B',[s+'_BACKGROUND'])
                for rho in [4.,16.]:
                    add(dict(c,variant='detail',rho=rho),'B',[s+'_DETAIL'])
                    add(dict(c,variant='background_add',rho=rho),'B',[s+'_BACKGROUND_ADD'])
        for lam in [10.,1.,.1,.01]:add(core_config(scope,6,lam,'rank6'),'A',[s+'_RANK'])
    for lam in [10.,1.,.1,.01]:
        fine=dict(scope='P0',bank='score',strength=0.,rank=4,algorithm='offset',lam=lam,variant='score_linear')
        for b in ['A','B']:add(fine,b,['M1_SCORE_LINEAR'])
        for gl in [.1,.01]:
            for count in [1,3]:add(dict(fine,variant='coarse_score',generator_lambda=gl,score_count=count),'A',['M1_COARSE_SCORE'+str(count)])
    def priority(k):
        c=configs[k];v=c.get('variant','fine')
        return (0 if v=='coarse_only' else 1,c['rank'],-c['lam'],c.get('rho',0),c.get('strength',0),v,
                c.get('fraction',0),c.get('group',0),-c.get('generator_lambda',0),c.get('score_count',0))
    for batch,f in families.items():
        for stem in ['M0','M1']:
            keys=set(k for name,ids in f.items() if name.startswith(stem+'_') for k in ids)
            f[stem+'_'+batch+'_SELECT']=sorted(keys,key=priority)
        for name,ids in f.items():f[name]=sorted(set(ids),key=priority)
        f['M1_'+batch+'_SELECT_OFF']=['off_P0']+f['M1_'+batch+'_SELECT']
    return configs,{k:dict(v) for k,v in families.items()}
CONFIGS,FAMILIES=catalogue()
def candidates(batch):return {k:CONFIGS[k] for k in dict.fromkeys(k for ids in FAMILIES[batch].values() for k in ids) if k!='off_P0'}
def selections(scores,batch):return {n:prior.candidate_summary(scores,ids) for n,ids in FAMILIES[batch].items()}

def p0_fit(data,tr):
    b,_,_=clinical_fit(data,tr);b['training_rows']=np.asarray(tr);return b
def clinical_eta(data,b,rows):return b['model'].predict(clinical_transform(data,b['state'],rows))
def cv_splits(data,tr,seed,grouped=False):
    tr=np.asarray(tr);assert len(tr)==len(set(tr))
    if grouped:
        cv=StratifiedGroupKFold(3,shuffle=True,random_state=seed)
        iterator=cv.split(tr,data.y['event'][tr],data.sites[tr])
    else:iterator=StratifiedKFold(3,shuffle=True,random_state=seed).split(tr,data.y['event'][tr])
    result=[]
    for a,b in iterator:
        if grouped:assert not set(data.sites[tr[a]])&set(data.sites[tr[b]])
        result.append(dict(train=tr[a],validation=tr[b],validation_positions=b))
    return result
def new_offsets(data,tr,seed,grouped=False):
    result=np.full(len(tr),np.nan);records=[]
    for q in cv_splits(data,tr,seed,grouped):
        b=p0_fit(data,q['train']);result[q['validation_positions']]=offset_values(b,clinical_eta(data,b,q['validation']),data.tau)
        records.append(dict(**q,model=b))
    assert np.isfinite(result).all();return result,records

class Context:
    def __init__(self,data,tr,rows,seed,prepared=None,output=None,grouped=False,clinical=True):
        self.data=data;self.tr=np.asarray(tr,int);self.rows=np.asarray(rows,int);self.seed=seed;self.output=output
        self.prepared=prepared;self.grouped=grouped;self.banks={};self.fits={};self.generators={};self.children={};self.base=None
        assert not set(self.tr)&set(self.rows)
        if grouped:assert not set(data.sites[self.tr])&set(data.sites[self.rows])
        if clinical:self.ensure_clinical()
    def ensure_clinical(self):
        if self.base is not None:return
        if self.prepared:
            info=undump(self.prepared/'context.pkl')
            assert np.array_equal(info['training_rows'],self.tr) and np.array_equal(info['validation_rows'],self.rows) and info['seed']==self.seed
            self.base=undump(self.prepared/'P0_full.pkl');self.offset=info['offsets']['P0'];self.cross=info['crossfits']['P0']
        else:
            # Same training algorithm as development; outer/inner validation alone changes to source-held-out.
            self.base=p0_fit(self.data,self.tr);self.offset,self.cross=new_offsets(self.data,self.tr,self.seed+7001,False)
        self.base_all=offset_values(self.base,clinical_eta(self.data,self.base,np.arange(len(self.data.y))),self.data.tau)
        if self.output:dump(self.output/'clinical.pkl',dict(base=self.base,offset=self.offset,cross=self.cross,prepared=str(self.prepared) if self.prepared else None,
                                                        seed=self.seed,risk_crossfit='patient-stratified-3'))
    def bank(self,name,scope='M0'):
        key=name+(':'+scope if name.startswith('spca:') else '')
        if key not in self.banks:
            off=None
            if name.startswith('spca:') and scope=='P0':self.ensure_clinical();off=self.offset
            self.banks[key]=bank_fit(self.data,self.tr,name,off)
            if self.output:dump(self.output/'transforms'/(key+'.pkl'),self.banks[key][0])
        return self.banks[key]
    def child_contexts(self):
        # Original clinical crossfit memberships reproduce the old score pipeline.
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:
                out=self.output/'cross'/str(i) if self.output else None
                self.children[i]=Context(self.data,q['train'],q['validation'],self.seed+100003+1009*i,output=out,grouped=False,clinical=False)
        return list(self.children.values())
    def generator(self,scope,bank,rank,lam,view=None):
        c=core_config(scope,rank,lam,'fine' if bank=='fine' else 'coarse_only')
        if view is not None:c.update(variant='view_only',group=view)
        key=cfg_id(c)
        if key not in self.generators:
            pos={int(v):i for i,v in enumerate(self.tr)};z=np.full(len(self.tr),np.nan);cross=[]
            for child in self.child_contexts():
                _,b,eta=child.fit(c)
                ix=[pos[int(v)] for v in child.rows]
                z[ix]=offset_values(b,eta[child.rows],self.data.tau)
                cross.append(dict(training_rows=child.tr,validation_rows=child.rows,model_path=str(child.output/'models'/(key+'.pkl')) if child.output else None))
            assert np.isfinite(z).all()
            _,b,eta=self.fit(c);full=offset_values(b,eta,self.data.tau)
            value=dict(configuration=c,train=z,all=full,mean=float(z.mean()),scale=float(z.std()),cross=cross,
                       full_model_path=str(self.output/'models'/(key+'.pkl')) if self.output else None)
            assert value['scale']>1e-12;self.generators[key]=value
            if self.output:dump(self.output/'generators'/(key+'.pkl'),value)
        return key,self.generators[key]
    def features(self,c):
        kind=c.get('variant','fine');scope=c['scope'];offset=None;alloff=0.;refs=[]
        if scope=='P0':self.ensure_clinical();offset=self.offset;alloff=self.base_all
        if kind in ['score_linear','coarse_score']:
            bank='fine' if kind=='score_linear' else 'coarse';lam=.1 if kind=='score_linear' else c['generator_lambda']
            views=[None] if kind=='score_linear' or c['score_count']==1 else [0,1,2]
            x=[];xt=[]
            for view in views:
                key,g=self.generator('M0',bank,4,lam,view)
                x.append((g['all']-g['mean'])/g['scale']);xt.append((g['train']-g['mean'])/g['scale']);refs.append(key)
            return np.column_stack(x),np.column_stack(xt),np.ones(len(x)),offset,alloff,dict(generators=refs)
        if kind=='detail':
            key,g=self.generator(scope,'coarse',c['rank'],c['lam']);st,x=self.bank('detail')
            return x,x[self.tr],np.full(x.shape[1],c['rho']),g['train'],g['all'],dict(backbone=key,banks=['detail'],keeps=[np.arange(x.shape[1])])
        name={'fine':'fine','coarse_only':'coarse','drop_view':'coarse','view_only':'coarse','rank6':'rank6',
              'opportunity':'coarse','middle':'middle','background':'background','background_add':'coarse'}.get(kind)
        if kind=='smooth':name='smooth:'+str(c['strength'])
        if kind=='spca':name='spca:'+str(c['fraction'])
        assert name is not None
        st,z=self.bank(name,scope);keep=np.flatnonzero(st['within']<c['rank'])
        if kind in ['drop_view','view_only']:
            matching=st['factor_groups'][keep]//3==c['group'];keep=keep[~matching if kind=='drop_view' else matching]
        x=z[:,keep];pen=np.ones(x.shape[1]);names=[name+(':'+scope if kind=='spca' else '')];keeps=[keep]
        if kind in ['opportunity','background_add']:
            added='opportunity' if kind=='opportunity' else 'background';st,z=self.bank(added)
            k=np.flatnonzero(st['within']<2);x=np.column_stack([x,z[:,k]]);pen=np.r_[pen,np.full(len(k),c['rho'])];names.append(added);keeps.append(k)
        return x,x[self.tr],pen,offset,alloff,dict(banks=names,keeps=keeps)
    def fit(self,c):
        key=cfg_id(c)
        if key in self.fits:return self.fits[key]
        x,xt,pen,offset,alloff,features=self.features(c)
        model=RidgeCox(c['lam']).fit(xt,self.data.y[self.tr],pen,offset)
        eta=model.predict(x)+alloff;bl=LogBreslow(eta[self.tr],self.data.y[self.tr]);s=survival(bl,eta[self.rows],self.data.grid)
        b=dict(configuration=c,model=model,baseline=bl,training_rows=self.tr,training_eta=eta[self.tr],context=str(self.output),
               n_features=x.shape[1],offset_train=offset,features=features,grouped=self.grouped,
               numerical=dict(initial_gradient=model.initial_gradient_inf_,final_gradient=model.gradient_inf_,steps=model.newton_iterations_,polished=model.polished_))
        if self.output:dump(self.output/'models'/(key+'.pkl'),b)
        self.fits[key]=(s,b,eta);return s,b,eta
    def off(self):
        self.ensure_clinical();return survival(self.base['baseline'],clinical_eta(self.data,self.base,self.rows),self.data.grid)

def predict_bundle(data,b,rows):
    here=Path(b['context']);rows=np.asarray(rows);f=b['features'];c=b['configuration'];off=0.
    if c['scope']=='P0':
        p0=undump(here/'clinical.pkl')['base'];off=offset_values(p0,clinical_eta(data,p0,rows),data.tau)
    def generator(key):
        g=undump(here/'generators'/(key+'.pkl'));gb=undump(g['full_model_path'])
        _,eta=predict_bundle(data,gb,rows);return g,offset_values(gb,eta,data.tau)
    if 'generators' in f:
        scores=[]
        for key in f['generators']:
            g,s=generator(key);scores.append((s-g['mean'])/g['scale'])
        x=np.column_stack(scores)
    else:
        x=np.column_stack([bank_transform(data,undump(here/'transforms'/(name+'.pkl')),rows)[:,k] for name,k in zip(f['banks'],f['keeps'])])
        if 'backbone' in f:_,off=generator(f['backbone'])
    eta=b['model'].predict(x)+off
    return survival(b['baseline'],eta,data.grid),eta

def fit_outer(data,slot):
    started=time.monotonic();spec=data.splits[slot];name=folder(spec);out=ROOT/'folds'/MODE/name
    out.mkdir(parents=True,exist_ok=True);grouped=spec['evaluation']=='source';scores=[];maxerr=0.
    prep=None if grouped else COND/'prepared'/name
    seed0=20260924+(slot-25)*31 if grouped else 20260923+slot*31
    previous=None if grouped else pd.read_parquet(SIX/'folds/B'/name/'inner_scores.parquet')
    for i,q in enumerate(spec['inner']):
        ctx=Context(data,q['train'],q['validation'],seed0+i,None if grouped else prep/('inner'+str(i)),grouped=grouped)
        z=ctx.off();cv=float(concordance_index_ipcw(data.y[ctx.tr],data.y[ctx.rows],1-z[:,-1],tau=data.tau)[0])
        scores.append(dict(inner=i,candidate='off_P0',C=cv,status='success'))
        for j,(key,c) in enumerate(candidates(MODE).items()):
            write(out/'progress.json',dict(UTC=now(),stage='inner',inner=i,candidate=j+1,total=len(candidates(MODE))))
            z,b,_=ctx.fit(c);cv=float(concordance_index_ipcw(data.y[ctx.tr],data.y[ctx.rows],1-z[:,-1],tau=data.tau)[0])
            scores.append(dict(inner=i,candidate=key,C=cv,status='success',n_features=b['n_features'],numerical_json=json.dumps(b['numerical'])))
            if previous is not None and c.get('variant','fine') in ['fine','coarse_only','score_linear']:
                old=float(previous[(previous['inner']==i)&(previous.candidate==key)].C.iloc[0]);maxerr=max(maxerr,abs(cv-old));assert abs(cv-old)<1e-12,(key,cv,old)
        pd.DataFrame(scores).to_parquet(out/'inner_scores.parquet',index=False);del ctx
    chosen=selections(scores,MODE);write(out/'selected_candidates.json',chosen)
    tr=np.array(spec['train']);te=np.array(spec['test']);outputs={}
    if not grouped:
        old=pd.read_parquet(SIX/'folds/B'/name/'predictions.parquet')
        outputs={n:old[old.model==n].set_index('row_index').loc[te][[f'survival_{k}' for k in range(12)]].to_numpy() for n in BASELINES}
    ctx=Context(data,tr,te,seed0+9,None if grouped else prep/'outer',out,grouped=grouped)
    fits={'off_P0':ctx.off()};replay={}
    if not grouped:assert np.max(abs(fits['off_P0']-outputs['P0']))<1e-9
    outputs['P0']=fits['off_P0']
    for key in dict.fromkeys(v['candidate'] for v in chosen.values()):
        write(out/'progress.json',dict(UTC=now(),stage='outer',candidate=key))
        if key not in fits:fits[key]=ctx.fit(CONFIGS[key])[0]
    for name,v in chosen.items():
        z=fits[v['candidate']]
        if name in outputs:
            replay[name]=float(np.max(abs(z-outputs[name])));assert replay[name]<1e-9,(name,replay[name])
        outputs[name]=z
    pred=prior.predictions_frame(data,spec,outputs);pred['evaluation']=spec['evaluation'];pred['source_id']=data.sites[pred.row_index]
    pred.to_parquet(out/'predictions.parquet',index=False)
    import resource
    result=dict(UTC=now(),status='complete',slot=slot,batch=MODE,evaluation=spec['evaluation'],models=list(outputs),seconds=time.monotonic()-started,
                pid=os.getpid(),CPU=sorted(os.sched_getaffinity(0)),library_threads=threadpool_info(),old_inner_C_error=maxerr,baseline_replay=replay,
                registration_sha256=sha(ROOT/'protocol/registration.json'),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write(out/'complete.json',result);return result

def register():
    assert not (ROOT/'protocol/registration.json').exists();data=ExtendedData()
    paths=[p for p in (OLD/'inputs').iterdir() if p.is_file()]
    paths += [PREVIOUS/'inputs'/n for n in ['counts.npy','totals.npy','group_index.npy','feature_metadata.json']]
    paths += [SIX/'protocol/registration.json',SIX/'results/performance.tsv',SIX/'results/OOF_predictions.parquet']
    for s in data.splits[:25]:
        f=folder(s);paths += [SIX/'folds/B'/f/n for n in ['predictions.parquet','inner_scores.parquet','selected_candidates.json']]
        for ctx in ['inner0','inner1','inner2','outer']:
            paths += [COND/'prepared'/f/ctx/n for n in ['context.pkl','P0_full.pkl','P0_cross0.pkl','P0_cross1.pkl','P0_cross2.pkl']]
    write(ROOT/'protocol/registration.json',dict(UTC=now(),authorization='根据建议制定方案并进行优化，两批六方向',
        plan_sha256=sha(ROOT/'protocol/PLAN.md'),source_files={str(p):sha(p) for p in sorted((ROOT/'source').iterdir()) if p.is_file()},
        input_files={str(p):sha(p) for p in paths},launchers={str(ROOT/n):sha(ROOT/n) for n in ['run.sh','entry.py']},
        source_amendment_sha256=sha(ROOT/'protocol/SOURCE_SPLIT_AMENDMENT.md'),
        original_registration_sha256=sha(ROOT/'provenance/attempt1/protocol/registration.json'),
        candidates=CONFIGS,families=FAMILIES,splits=data.splits,baselines=BASELINES,
        patients=len(data.y),events=int(data.y['event'].sum()),bootstrap_n=2000,bootstrap_seed=20260922,
        worker_CPUs=list(range(64,80)),coordinator_CPU=80,formal_adoption=False,strict_validation=False))
    print(json.dumps(dict(status='registered',candidates={b:len(candidates(b)) for b in FAMILIES},families={b:len(FAMILIES[b]) for b in FAMILIES})),flush=True)

def validate():
    data=ExtendedData();spec=data.splits[0];q=spec['inner'][0];tr=np.array(q['train']);iv=np.array(q['validation'])
    ctx=Context(data,tr,iv,20260923,COND/'prepared'/folder(spec)/'inner0')
    replay=pd.read_parquet(SIX/'folds/B'/folder(spec)/'inner_scores.parquet');exercised=[]
    for name in ['fine','coarse','smooth:0.03','smooth:0.1','opportunity','rank6','spca:0.1','spca:0.25','middle','detail','background']:
        for scope in (['M0','P0'] if name.startswith('spca:') else ['M0']):
            st,x=ctx.bank(name,scope);assert np.max(abs(bank_transform(data,st,iv)-x[iv]))<1e-9
            for g in set(st['factor_groups']):
                z=x[np.ix_(tr,np.flatnonzero(st['factor_groups']==g))];assert np.max(abs(z.T@z/len(tr)-np.eye(z.shape[1])))<1e-7
    st6,z6=ctx.bank('rank6');st,z=ctx.bank('coarse');assert np.max(abs(z6[:,st6['within']<4]-z))<1e-9
    for name in ['M0_COND0','M1_COND_OFFSET','M0_COARSE_ONLY','M1_COARSE_ONLY','M1_SCORE_LINEAR']:
        for key in FAMILIES['B'][name]:
            s,_,_=ctx.fit(CONFIGS[key]);cv=concordance_index_ipcw(data.y[tr],data.y[iv],1-s[:,-1],tau=data.tau)[0]
            assert abs(cv-float(replay[(replay['inner']==0)&(replay.candidate==key)].C.iloc[0]))<1e-12
    for batch in ['A','B']:
        seen=set()
        for c in candidates(batch).values():
            signature=(c['scope'],c.get('variant','fine'))
            if signature in seen or c['lam']!=.1 or c['rank'] not in [4,6]:continue
            s,b,_=ctx.fit(c);assert np.isfinite(s).all() and s.shape==(len(iv),12);seen.add(signature);exercised.append(signature)
    # Held-out outcomes cannot change a supervised transform or a stacked prediction.
    saved=data.y.copy();data.y['event'][iv]=~data.y['event'][iv];data.y['time'][iv]*=1.17
    clone=Context(data,tr,iv,20260923,COND/'prepared'/folder(spec)/'inner0')
    for scope in ['M0','P0']:
        st,x=ctx.bank('spca:0.1',scope);other,z=clone.bank('spca:0.1',scope);assert np.array_equal(x,z)
    for kind in ['detail','coarse_score']:
        c=next(c for c in CONFIGS.values() if c.get('variant')==kind and c['scope']=='P0' and c['rank']==4 and c['lam']==.1)
        assert np.max(abs(ctx.fit(c)[0]-clone.fit(c)[0]))<1e-12
    data.y[:]=saved
    s=data.splits[25];q=s['inner'][0];source=Context(data,q['train'],q['validation'],20260924,grouped=True)
    for kind in ['fine','coarse_only','detail']:
        z,b,_=source.fit(core_config('P0',4,.1,kind) if kind!='detail' else dict(core_config('P0',4,.1,kind),rho=4.))
        assert np.isfinite(z).all()
    source_checks=[]
    for slot,spec2 in enumerate(data.splits[25:],25):
        seed=20260924+(slot-25)*31
        for label,source_tr,source_val,seed2 in [(str(i),q['train'],q['validation'],seed+i) for i,q in enumerate(spec2['inner'])]+[('outer',spec2['train'],spec2['test'],seed+9)]:
            checked=Context(data,source_tr,source_val,seed2,grouped=True)
            checked.fit(dict(core_config('P0',4,.1,'detail'),rho=4.))
            for child in checked.children.values():
                for q in child.cross:
                    assert not set(data.sites[q['train']])&set(data.sites[source_val])
                    source_checks.append(dict(slot=slot,context=label,train_n=len(q['train']),
                                              events730=int(np.sum(data.y['event'][q['train']]&(data.y['time'][q['train']]<=data.tau)))))
    assert min(v['events730'] for v in source_checks)>0
    write(ROOT/'results/source_crossfit_validation.json',source_checks)
    saved_context=Context(data,tr,iv,20260923,COND/'prepared'/folder(spec)/'inner0',output=ROOT/'provenance/validation_models')
    smoke=[dict(core_config('P0',4,.1,'detail'),rho=4.),
           dict(scope='P0',bank='score',strength=0.,rank=4,algorithm='offset',lam=.1,variant='coarse_score',generator_lambda=.01,score_count=3),
           dict(core_config('P0',4,.1,'spca'),fraction=.1)]
    for c in smoke:
        z,b,_=saved_context.fit(c);replayed,_=predict_bundle(data,b,iv);assert np.max(abs(z-replayed))<1e-9
    # Verify full-catalogue detail cancellation without prevalence truncation.
    comp=ctx.bank('detail')[0]['full_composition'];fp=data.fine_parent
    for row in [0,100,200]:
        full=data.counts[row,data.anchor['type']]*data.anchor['multiplicity']-data.coarse[row,fp]*comp
        assert np.max(abs(np.bincount(fp,weights=full)))<1e-8
    write(ROOT/'results/validation.json',dict(UTC=now(),status='passed',old_inner_scores_exact=True,feature_replay=True,PCA_whitening=True,
        middle_count_conservation=True,detail_family_conservation=True,source_group_isolation=True,heldout_outcome_invariance=True,smoke_exercised=exercised,
        fine_rooted=len(fp),coarse_rooted=data.coarse.shape[1],middle_rooted=data.middle.shape[1]))
    print('Validation passed.',flush=True)

def worker(index,pipes):
    own=pipes[index][1]
    for i,(p,c) in enumerate(pipes):
        p.close()
        if i!=index:c.close()
    os.sched_setaffinity(0,{64+index});ctypes.CDLL(None).prctl(41,1,0,0,0)
    import psutil,resource
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));data=ExtendedData()
    own.send(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),CPU=64+index))
    while True:
        slot=own.recv()
        if slot is None:break
        try:own.send(dict(ok=True,result=fit_outer(data,slot)))
        except BaseException as ex:
            value=dict(UTC=now(),mode=MODE,slot=slot,error=repr(ex),traceback=traceback.format_exc())
            write(ROOT/'logs'/f'failure_{MODE}_{slot}_{time.time_ns()}.json',value);own.send(dict(ok=False,result=value))
    own.close()

def run():
    import multiprocessing as mp,psutil,shutil
    from multiprocessing.connection import wait
    assert Path.cwd()==ROOT and os.sched_getaffinity(0)=={80} and psutil.Process().cmdline()==['python']
    assert all(t['num_threads']==1 for t in threadpool_info()) and shutil.disk_usage(ROOT).free>50*1024**3
    assert read(ROOT/'results/validation.json')['status']=='passed';reg=read(ROOT/'protocol/registration.json')
    assert all(sha(p)==h for p,h in reg['source_files'].items()) and sha(ROOT/'protocol/PLAN.md')==reg['plan_sha256']
    assert all(sha(p)==h for p,h in reg['launchers'].items())
    jobs=[i for i,s in enumerate(reg['splits']) if not (ROOT/'folds'/MODE/folder(s)/'complete.json').exists()]
    if not jobs:print('All jobs already complete.',flush=True);return
    n=min(16,len(jobs));ctx=mp.get_context('fork');pipes=[ctx.Pipe() for _ in range(n)]
    workers=[ctx.Process(target=worker,args=(i,pipes)) for i in range(n)]
    for p in workers:p.start()
    ids=[]
    for p,c in pipes:c.close();ids.append(p.recv())
    write(ROOT/'provenance'/('runtime_'+MODE+'.json'),dict(UTC=now(),pid=os.getpid(),create_time=psutil.Process().create_time(),workers=ids))
    queue=list(jobs);busy={};complete=30-len(jobs);failed=[]
    for i,(p,_) in enumerate(pipes):p.send(queue.pop(0));busy[p]=i
    while busy:
        for pipe in wait(list(busy),timeout=10):
            i=busy.pop(pipe)
            try:message=pipe.recv()
            except EOFError:message=dict(ok=False,result=dict(worker=i,error='EOF'))
            if message['ok']:complete+=1;print(json.dumps(message['result']),flush=True)
            else:failed.append(message['result']);print(json.dumps(message),flush=True)
            if queue and not failed:pipe.send(queue.pop(0));busy[pipe]=i
            else:
                try:pipe.send(None)
                except BrokenPipeError:pass
        write(ROOT/'results'/('progress_'+MODE+'.json'),dict(UTC=now(),completed=complete,total=30,active=len(busy),pending=len(queue),failed=failed))
        if any(not workers[i].is_alive() for i in busy.values()):raise RuntimeError('Active worker exited; preserve evidence.')
    for p in workers:p.join()
    if failed:raise RuntimeError(f'{len(failed)} failed jobs')
    assert complete==30;print('All jobs complete.',flush=True)

def main():
    if MODE in ['A','B']:run()
    elif MODE=='register':register()
    elif MODE=='validate':validate()
    elif MODE=='deliver':
        from deliver import main as finish
        finish()
    else:raise ValueError(MODE)
