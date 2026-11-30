"""Five bounded area-refinement hypotheses on frozen splits."""
import os,sys,time,pickle,traceback,ctypes
from collections import defaultdict
from methods import *
import coarse_experiment as old
from new_features import Data,fit_bank,transform,ROOT,asset_patient,finish_assets,NAMES,WEIGHTED,union_length
from new_models import WeightedCox,WeightedObjective,source_weights,truncate
from sksurv.metrics import concordance_index_ipcw
from threadpoolctl import threadpool_info
read=base.read;write=base.write;now=base.now;sha=old.sha;cfg_id=old.cfg_id;dump=old.dump;undump=old.undump;folder=old.folder
COND=old.COND;PREV=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923')
MODE=os.environ.get('NEXT_MODE','A')
BASELINES=['P0','M0_COARSE_ONLY','M0_AREA_ON','M1_OFFSET','M1_COARSE_SCORE1','M1_AREA_ON']

def motif_config(rank,lam,variant='coarse_only',rho=None):
    c=old.core_config('M0',rank,lam,variant)
    if rho is not None:c['rho']=rho
    return c

def fusion(rank,gl,lam,variant='area',rho=None):
    c=dict(scope='P0',bank='score',strength=0.,rank=rank,algorithm='offset',lam=lam,variant='new_score',generator_lambda=gl,score_count=1,generator_variant=variant)
    if rho is not None:c['rho']=rho
    return c

def is_baseline(c):
    if c['scope']=='M0':return c['variant']=='area' and c['rank'] in [2,4] and c['lam'] in [10.,1.,.1,.01]
    return c['generator_variant']=='area' and c['rank']==4 and c['lam'] in [10.,1.,.1,.01] and c['generator_lambda'] in [.1,.01]

def catalogue():
    configs={};families={'A':defaultdict(list),'B':defaultdict(list)}
    def add(c,b,names):
        key=cfg_id(c);configs[key]=c
        for n in names:families[b][n].append(key)
    for b,directions in [('A',['POWER','CAPACITY','REG']),('B',['SHARED','GEOMETRY','AREA_LOCAL'])]:
        for rank in [2,4]:
            for lam in [10.,1.,.1,.01]:
                add(motif_config(rank,lam,'area'),b,['M0_AREA_ON']+['M0_'+n for n in directions])
                if b=='A':
                    for v in ['power05','power075']:add(motif_config(rank,lam,v),b,['M0_POWER','M0_POWER_ON'])
                else:
                    add(motif_config(rank,lam,'shared'),b,['M0_SHARED','M0_SHARED_ON'])
                    for n,v in [('GEOMETRY','geometry'),('AREA_LOCAL','area_local')]:
                        for rho in [4.,16.]:add(motif_config(rank,lam,v,rho),b,['M0_'+n,'M0_'+n+'_ON'])
        for gl in [.1,.01]:
            for lam in [10.,1.,.1,.01]:
                add(fusion(4,gl,lam),b,['M1_AREA_ON']+['M1_'+n for n in directions])
                if b=='A':
                    for v in ['power05','power075']:add(fusion(4,gl,lam,v),b,['M1_POWER','M1_POWER_ON'])
                    add(fusion(6,gl,lam),b,['M1_CAPACITY','M1_CAPACITY_ON'])
                else:
                    add(fusion(4,gl,lam,'shared'),b,['M1_SHARED','M1_SHARED_ON'])
                    for n,v in [('GEOMETRY','geometry'),('AREA_LOCAL','area_local')]:
                        for rho in [4.,16.]:add(fusion(4,gl,lam,v,rho),b,['M1_'+n,'M1_'+n+'_ON'])
        if b=='A':
            for lam in [10.,1.,.1,.01]:
                add(motif_config(6,lam,'area'),b,['M0_CAPACITY','M0_CAPACITY_ON'])
                add(fusion(4,.003,lam),b,['M1_REG','M1_REG_ON'])
            for rank in [2,4]:add(motif_config(rank,.003,'area'),b,['M0_REG','M0_REG_ON'])
            for gl in [.1,.01]:add(fusion(4,gl,.003),b,['M1_REG','M1_REG_ON'])
        def priority(k):
            c=configs[k]
            return (0 if is_baseline(c) else 1,c['rank'],-c['lam'],-c.get('generator_lambda',0),-c.get('rho',0),c['variant'],c.get('generator_variant',''),k)
        for scope in ['M0','M1']:
            keys={k for n,ids in families[b].items() if n.startswith(scope+'_') for k in ids}
            families[b][scope+'_'+b+'_SELECT']=sorted(keys,key=priority)
        for n,ids in families[b].items():families[b][n]=sorted(set(ids),key=priority)
        families[b]['M1_'+b+'_SELECT_OFF']=['off_P0']+families[b]['M1_'+b+'_SELECT']
    return configs,{b:dict(v) for b,v in families.items()}
CONFIGS,FAMILIES=catalogue()
ORDER_FILE=ROOT/'protocol/candidate_order.json'
if ORDER_FILE.exists():
    locked=read(ORDER_FILE)
    assert locked['candidates']==CONFIGS
    assert all(set(locked['families'][b][n])==set(ids) for b,f in FAMILIES.items() for n,ids in f.items())
    # First registration is authoritative, including the exact priority of tied candidates.
    FAMILIES=locked['families']
def candidates(b):return {k:CONFIGS[k] for k in dict.fromkeys(k for ids in FAMILIES[b].values() for k in ids) if k!='off_P0'}
def selections(scores,b):return {n:old.prior.candidate_summary(scores,ids) for n,ids in FAMILIES[b].items()}

class Context(old.Context):
    def bank(self,name,scope='M0'):
        if name not in self.banks:
            self.banks[name]=fit_bank(self.data,self.tr,name)
            if self.output:dump(self.output/'transforms'/(name+'.pkl'),self.banks[name][0])
        return self.banks[name]
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:
                self.children[i]=Context(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                    output=self.output/'cross'/str(i) if self.output else None,grouped=False,clinical=False)
        return list(self.children.values())
    def gen(self,c):
        key=cfg_id(c)
        if key not in self.generators:
            pos={int(v):i for i,v in enumerate(self.tr)};z=np.full(len(self.tr),np.nan);cross=[]
            for child in self.child_contexts():
                _,b,eta=child.fit(c);ix=[pos[int(v)] for v in child.rows]
                z[ix]=offset_values(b,eta[child.rows],self.data.tau)
                cross.append(dict(training_rows=child.tr,validation_rows=child.rows,model_path=str(child.output/'models'/(key+'.pkl')) if child.output else None))
            assert np.isfinite(z).all();_,b,eta=self.fit(c);full=offset_values(b,eta,self.data.tau)
            g=dict(configuration=c,train=z,all=full,mean=float(z.mean()),scale=float(z.std()),cross=cross,
                   full_model_path=str(self.output/'models'/(key+'.pkl')) if self.output else None)
            assert g['scale']>1e-12;self.generators[key]=g
            if self.output:dump(self.output/'generators'/(key+'.pkl'),g)
        return key,self.generators[key]
    def generator(self,scope,bank,rank,lam,view=None):
        assert view is None and scope=='M0'
        return self.gen(motif_config(rank,lam,'fine' if bank=='fine' else 'coarse_only'))
    def features(self,c):
        kind=c.get('variant','fine')
        if kind in ['coarse_only','coarse_score','fine','score_linear']:return super().features(c)
        if kind in ['new_score','complement']:
            self.ensure_clinical();x=[];xt=[];refs=[]
            gc=motif_config(c['rank'],c['generator_lambda'],c.get('generator_variant','coarse_only'),c.get('rho') if kind=='new_score' else None)
            key,g=self.gen(gc);refs.append(key);x.append((g['all']-g['mean'])/g['scale']);xt.append((g['train']-g['mean'])/g['scale'])
            f=dict(generators=refs);pen=np.ones(1)
            if kind=='complement':
                key,g=self.gen(motif_config(4,.1,'fine'));refs.append(key)
                ft=(g['train']-g['mean'])/g['scale'];fa=(g['all']-g['mean'])/g['scale']
                design=np.column_stack([np.ones(len(self.tr)),xt[0]])
                beta=np.linalg.lstsq(design,ft,rcond=None)[0];rt=ft-design@beta
                sd=float(rt.std());assert sd>1e-12
                x.append((fa-beta[0]-beta[1]*x[0])/sd);xt.append(rt/sd)
                assert abs(np.mean(xt[1]))<1e-10 and abs(np.dot(xt[0],xt[1]))<1e-8
                f['residualization']=dict(coef=beta,scale=sd);pen=np.array([1.,c['rho']])
            return np.column_stack(x),np.column_stack(xt),pen,self.offset,self.base_all,f
        assert c['scope']=='M0'
        name=kind if kind in WEIGHTED else 'area';st,z=self.bank(name);keep=np.flatnonzero(st['within']<c['rank'])
        x=z[:,keep];pen=np.ones(x.shape[1]);names=[name];keeps=[keep]
        if kind in ['geometry','area_local']:
            st,z=self.bank(kind);kk=np.flatnonzero(st['within']<2)
            x=np.column_stack([x,z[:,kk]]);pen=np.r_[pen,np.full(len(kk),c['rho'])];names.append(kind);keeps.append(kk)
        assert kind in WEIGHTED+['geometry','area_local']
        return x,x[self.tr],pen,None,0.,dict(banks=names,keeps=keeps)
    def fit(self,c):
        key=cfg_id(c)
        if key in self.fits:return self.fits[key]
        x,xt,pen,off,alloff,refs=self.features(c);kind=c.get('variant');y=self.data.y[self.tr]
        if kind=='time730':y=truncate(y,self.data.tau)
        if kind=='source_balanced':model=WeightedCox(c['lam']).fit(xt,y,pen,source_weights(self.data.sites[self.tr]),off)
        else:model=RidgeCox(c['lam']).fit(xt,y,pen,off)
        eta=model.predict(x)+alloff;bl=LogBreslow(eta[self.tr],y);s=survival(bl,eta[self.rows],self.data.grid)
        b=dict(configuration=c,model=model,baseline=bl,training_rows=self.tr,training_eta=eta[self.tr],training_features=xt,training_y=y,
            context=str(self.output),n_features=x.shape[1],offset_train=off,features=refs,grouped=self.grouped,
            numerical=dict(initial_gradient=model.initial_gradient_inf_,final_gradient=model.gradient_inf_,steps=model.newton_iterations_,polished=model.polished_))
        if self.output:dump(self.output/'models'/(key+'.pkl'),b)
        self.fits[key]=(s,b,eta);return s,b,eta

def bundle_features(data,b,rows,training=False):
    here=Path(b['context']);rows=np.asarray(rows);f=b['features'];off=0.
    if b['configuration']['scope']=='P0':
        p0=undump(here/'clinical.pkl')['base'];off=offset_values(p0,old.clinical_eta(data,p0,rows),data.tau)
    if 'generators' in f:
        cols=[]
        for key in f['generators']:
            g=undump(here/'generators'/(key+'.pkl'))
            if training:z=g['train']
            else:
                gb=undump(g['full_model_path']);_,eta=predict_bundle(data,gb,rows);z=offset_values(gb,eta,data.tau)
            cols.append((z-g['mean'])/g['scale'])
        if 'residualization' in f:
            r=f['residualization'];cols[1]=(cols[1]-r['coef'][0]-r['coef'][1]*cols[0])/r['scale']
        x=np.column_stack(cols)
    else:x=np.column_stack([transform(data,undump(here/'transforms'/(n+'.pkl')),rows)[:,k] for n,k in zip(f['banks'],f['keeps'])])
    return x,off
def predict_bundle(data,b,rows):
    x,off=bundle_features(data,b,rows);eta=b['model'].predict(x)+off
    return survival(b['baseline'],eta,data.grid),eta

def fit_outer(data,slot):
    start=time.monotonic();spec=data.splits[slot];name=folder(spec);out=ROOT/'folds'/MODE/name;out.mkdir(parents=True,exist_ok=True)
    source=spec['evaluation']=='source';seed=20260924+(slot-25)*31 if source else 20260923+slot*31
    prep=None if source else COND/'prepared'/name;scores=[];err=0.
    previous=pd.read_parquet(PREV/'folds/B'/name/'inner_scores.parquet')
    for i,q in enumerate(spec['inner']):
        ctx=Context(data,q['train'],q['validation'],seed+i,None if source else prep/('inner'+str(i)),grouped=source)
        s=ctx.off();scores.append(dict(inner=i,candidate='off_P0',C=float(concordance_index_ipcw(data.y[ctx.tr],data.y[ctx.rows],1-s[:,-1],tau=data.tau)[0]),status='success'))
        for j,(key,c) in enumerate(candidates(MODE).items()):
            write(out/'progress.json',dict(UTC=now(),stage='inner',inner=i,candidate=j+1,total=len(candidates(MODE))))
            s,b,_=ctx.fit(c);cv=float(concordance_index_ipcw(data.y[ctx.tr],data.y[ctx.rows],1-s[:,-1],tau=data.tau)[0])
            scores.append(dict(inner=i,candidate=key,C=cv,status='success',n_features=b['n_features'],numerical_json=json.dumps(b['numerical'])))
            if is_baseline(c):
                oldcv=float(previous[(previous['inner']==i)&(previous.candidate==key)].C.iloc[0]);err=max(err,abs(cv-oldcv));assert abs(cv-oldcv)<1e-12,(key,cv,oldcv)
        pd.DataFrame(scores).to_parquet(out/'inner_scores.parquet',index=False);del ctx
    chosen=selections(scores,MODE);write(out/'selected_candidates.json',chosen)
    tr=np.array(spec['train']);te=np.array(spec['test']);prior=pd.read_parquet(PREV/'folds/B'/name/'predictions.parquet')
    outputs={n:prior[prior.model==n].set_index('row_index').loc[te][[f'survival_{j}' for j in range(12)]].to_numpy() for n in BASELINES if n in set(prior.model)}
    ctx=Context(data,tr,te,seed+9,None if source else prep/'outer',out,grouped=source)
    fits={'off_P0':ctx.off()};assert np.max(abs(fits['off_P0']-outputs['P0']))<1e-9;replay={}
    for key in dict.fromkeys(v['candidate'] for v in chosen.values()):
        write(out/'progress.json',dict(UTC=now(),stage='outer',candidate=key))
        if key not in fits:fits[key]=ctx.fit(CONFIGS[key])[0]
    for n,v in chosen.items():
        s=fits[v['candidate']]
        if n in outputs:replay[n]=float(np.max(abs(outputs[n]-s)));assert replay[n]<1e-9,(n,replay[n])
        outputs[n]=s
    pred=old.prior.predictions_frame(data,spec,outputs);pred['evaluation']=spec['evaluation'];pred['source_id']=data.sites[pred.row_index]
    pred.to_parquet(out/'predictions.parquet',index=False)
    import resource
    result=dict(UTC=now(),status='complete',slot=slot,batch=MODE,evaluation=spec['evaluation'],models=list(outputs),seconds=time.monotonic()-start,
        pid=os.getpid(),CPU=sorted(os.sched_getaffinity(0)),library_threads=threadpool_info(),old_inner_C_error=err,baseline_replay=replay,
        registration_sha256=sha(ROOT/'protocol/registration.json'),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write(out/'complete.json',result);return result

def register():
    assert not (ROOT/'protocol/registration.json').exists();data=Data(assets=True)
    write(ORDER_FILE,dict(candidates=CONFIGS,families=FAMILIES))
    paths=[p for p in (OLD/'inputs').iterdir() if p.is_file()]
    paths += [PREVIOUS/'inputs'/n for n in ['counts.npy','totals.npy','group_index.npy','feature_metadata.json']]
    paths += [PREV/'protocol/registration.json',PREV/'results/OOF_predictions.parquet',PREV/'inputs/asset_manifest.json',ROOT/'inputs/asset_manifest.json',ORDER_FILE]
    paths += [ROOT/'inputs'/(n+'.npy') for n in NAMES]
    paths += [PREV/'inputs'/(n+'.npy') for n in ['area_counts','root_empty','coverage','concentration','valid_fraction']]
    inherited=read(PREV/'protocol/registration.json')
    paths += [Path(p) for p in inherited['input_files'] if '/prepared/' in p]
    for spec in data.splits:paths += [PREV/'folds/B'/folder(spec)/n for n in ['predictions.parquet','inner_scores.parquet','selected_candidates.json']]
    write(ROOT/'protocol/registration.json',dict(UTC=now(),authorization='好的，按你的方案进行优化',plan_sha256=sha(ROOT/'protocol/PLAN.md'),
        source_files={str(p):sha(p) for p in sorted((ROOT/'source').glob('*.py'))},input_files={str(p):sha(p) for p in dict.fromkeys(paths)},
        launchers={str(ROOT/n):sha(ROOT/n) for n in ['run.sh','entry.py']},candidates=CONFIGS,families=FAMILIES,splits=data.splits,baselines=BASELINES,
        patients=len(data.y),events=int(data.y['event'].sum()),bootstrap_n=2000,bootstrap_seed=20260922,worker_CPUs=list(range(64,80)),coordinator_CPU=80,
        formal_adoption=False,strict_validation=False))
    print(json.dumps(dict(status='registered',candidates={b:len(candidates(b)) for b in FAMILIES},families={b:len(FAMILIES[b]) for b in FAMILIES})),flush=True)

def validate():
    data=Data(assets=True);spec=data.splits[0];q=spec['inner'][0];tr=np.array(q['train']);iv=np.array(q['validation'])
    ctx=Context(data,tr,iv,20260923,COND/'prepared'/folder(spec)/'inner0',ROOT/'provenance/validation_models')
    previous=pd.read_parquet(PREV/'folds/B'/folder(spec)/'inner_scores.parquet');maximum=0.;tested=[]
    for key,c in CONFIGS.items():
        if is_baseline(c):
            s,bundle,_=ctx.fit(c);cv=concordance_index_ipcw(data.y[tr],data.y[iv],1-s[:,-1],tau=data.tau)[0]
            assert abs(cv-float(previous[(previous['inner']==0)&(previous.candidate==key)].C.iloc[0]))<1e-12
        elif c['lam'] in [.1,.003] and c['rank'] in [4,6] and c.get('rho',4)==4 and c.get('generator_lambda',.1) in [.1,.003]:
            s,bundle,_=ctx.fit(c);replay,_=predict_bundle(data,bundle,iv);maximum=max(maximum,float(np.max(abs(s-replay))));tested.append(c)
    assert maximum<1e-9
    for name in WEIGHTED+['geometry','area_local']:
        st,x=ctx.bank(name);assert np.max(abs(transform(data,st,iv)-x[iv]))<1e-9
        for g in set(st['factor_groups']):
            z=x[np.ix_(tr,np.flatnonzero(st['factor_groups']==g))];assert np.max(abs(z.T@z/len(tr)-np.eye(z.shape[1])))<1e-7
    from previous_area_features import fit_bank as old_fit
    before,oldx=old_fit(data,tr,'area');st,x=ctx.bank('area');assert np.array_equal(oldx,x[:,st['within']<4])
    assert union_length([[0,0,4,0],[2,0,8,0],[8,0,9,0],[0,0,0,3],[0,1,0,4]])==13
    saved=data.y.copy();data.y['time'][iv]*=1.3;data.y['event'][iv]=~data.y['event'][iv]
    clone=Context(data,tr,iv,20260923,COND/'prepared'/folder(spec)/'inner0')
    for c in tested:assert np.max(abs(ctx.fit(c)[0]-clone.fit(c)[0]))<1e-12
    data.y[:]=saved
    for s in data.splits:
        for t,v in [(s['train'],s['test'])]+[(p['train'],p['validation']) for p in s['inner']]:
            assert not set(t)&set(v)
            if s['evaluation']=='source':assert not set(data.sites[t])&set(data.sites[v])
    write(ROOT/'results/validation.json',dict(UTC=now(),status='passed',area_baseline_inner_scores_exact=True,rank6_first4_exact=True,
        feature_replay=True,model_replay_error=maximum,heldout_outcome_invariance=True,source_isolation=True,segment_union_fixture=True,tested=tested))
    print('Validation passed.',flush=True)

def worker(index,pipes):
    own=pipes[index][1]
    for i,(p,c) in enumerate(pipes):
        p.close()
        if i!=index:c.close()
    os.sched_setaffinity(0,{64+index});ctypes.CDLL(None).prctl(41,1,0,0,0)
    import psutil,resource
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));data=Data(assets=MODE in ['A','B'])
    own.send(dict(pid=os.getpid(),create_time=psutil.Process().create_time(),CPU=64+index))
    while True:
        slot=own.recv()
        if slot is None:break
        try:own.send(dict(ok=True,result=asset_patient(data,slot) if MODE=='assets' else fit_outer(data,slot)))
        except BaseException as ex:
            value=dict(UTC=now(),mode=MODE,slot=slot,error=repr(ex),traceback=traceback.format_exc())
            write(ROOT/'logs'/f'failure_{MODE}_{slot}_{time.time_ns()}.json',value);own.send(dict(ok=False,result=value))
    own.close()

def run():
    import multiprocessing as mp,psutil,shutil
    from multiprocessing.connection import wait
    assert Path.cwd()==ROOT and os.sched_getaffinity(0)=={80} and psutil.Process().cmdline()==['python']
    assert all(t['num_threads']==1 for t in threadpool_info()) and shutil.disk_usage(ROOT).free>50*1024**3
    if MODE=='assets':
        nall=345;jobs=[i for i in range(nall) if not (ROOT/'inputs/patients'/f'{i:03d}.json').exists()]
    else:
        assert read(ROOT/'results/validation.json')['status']=='passed';reg=read(ROOT/'protocol/registration.json')
        assert CONFIGS==reg['candidates'] and FAMILIES==reg['families']
        assert all(sha(p)==h for p,h in reg['source_files'].items()) and sha(ROOT/'protocol/PLAN.md')==reg['plan_sha256']
        assert all(sha(p)==h for p,h in reg['launchers'].items())
        nall=30;jobs=[i for i,s in enumerate(reg['splits']) if not (ROOT/'folds'/MODE/folder(s)/'complete.json').exists()]
    if not jobs:
        if MODE=='assets':finish_assets(Data())
        print('All jobs already complete.',flush=True);return
    n=min(16,len(jobs));ctx=mp.get_context('fork');pipes=[ctx.Pipe() for _ in range(n)];workers=[ctx.Process(target=worker,args=(i,pipes)) for i in range(n)]
    for p in workers:p.start()
    ids=[]
    for p,c in pipes:c.close();ids.append(p.recv())
    write(ROOT/'provenance'/('runtime_'+MODE+'.json'),dict(UTC=now(),pid=os.getpid(),create_time=psutil.Process().create_time(),workers=ids))
    queue=list(jobs);busy={};complete=nall-len(jobs);failed=[]
    for i,(p,_) in enumerate(pipes):p.send(queue.pop(0));busy[p]=i
    while busy:
        for pipe in wait(list(busy),timeout=10):
            i=busy.pop(pipe)
            try:msg=pipe.recv()
            except EOFError:msg=dict(ok=False,result=dict(worker=i,error='EOF'))
            if msg['ok']:complete+=1;print(json.dumps(msg['result']),flush=True)
            else:failed.append(msg['result']);print(json.dumps(msg),flush=True)
            if queue and not failed:pipe.send(queue.pop(0));busy[pipe]=i
            else:
                try:pipe.send(None)
                except BrokenPipeError:pass
        write(ROOT/'results'/('progress_'+MODE+'.json'),dict(UTC=now(),completed=complete,total=nall,active=len(busy),pending=len(queue),failed=failed))
        if any(not workers[i].is_alive() for i in busy.values()):raise RuntimeError('Active worker exited; preserve evidence.')
    for p in workers:p.join()
    if failed:raise RuntimeError(f'{len(failed)} failed jobs')
    assert complete==nall
    if MODE=='assets':finish_assets(Data())
    print('All jobs complete.',flush=True)

def main():
    if MODE in ['A','B','assets']:run()
    elif MODE=='register':register()
    elif MODE=='validate':validate()
    elif MODE=='deliver':
        from deliver import main as finish
        finish()
    else:raise ValueError(MODE)
