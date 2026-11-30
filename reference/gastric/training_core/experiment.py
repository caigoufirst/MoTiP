"""Three registered, bounded improvements to the frozen area models."""
import os,time,traceback,ctypes
from collections import defaultdict
import area_experiment as prev
from methods import *
from new_features import Data,fit_bank,transform,NAMES
from sksurv.metrics import concordance_index_ipcw
from threadpoolctl import threadpool_info

ROOT=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_targeted_three_v2_20260923')
PREV=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_area_refinement_v1_20260923')
read=prev.read;write=prev.write;now=prev.now;sha=prev.sha;cfg_id=prev.cfg_id;dump=prev.dump;undump=prev.undump;folder=prev.folder
old=prev.old;COND=prev.COND;MODE=os.environ.get('NEXT_MODE','A')
BASELINES=prev.BASELINES+['M0_REG','M0_REG_ON','M1_AREA_LOCAL_ON']
LAMS=[.1,.03,.01,.003]

def motif(lam,tail=1.):
    c=prev.motif_config(4,lam,'area')
    if tail!=1.:c.update(variant='area_pc',tail=tail)
    return c

def fusion(gl,lam,tail=1.):
    c=prev.fusion(4,gl,lam)
    if tail!=1.:c.update(generator_variant='area_pc',tail=tail)
    return c

def catalogue():
    configs={};families={'A':defaultdict(list),'B':defaultdict(list)}
    def add(c,b,names):
        k=cfg_id(c);configs[k]=c
        for n in names:families[b][n].append(k)
    for tail in [1.,4.,16.]:
        for lam in LAMS:
            names=['M0_PC_SHRINK']+(['M0_SMALL_3CV','M0_SMALL_9CV'] if tail==1. else ['M0_PC_SHRINK_ON'])
            add(motif(lam,tail),'A',names)
        for gl in [.1,.01]:
            for lam in [10.,1.,.1,.01]:
                add(fusion(gl,lam,tail),'A',['M1_PC_SHRINK']+([] if tail==1. else ['M1_PC_SHRINK_ON']))
    for lam in [10.,1.,.1]:
        add(dict(scope='P0',bank='area_local',strength=0.,rank=2,algorithm='offset',variant='fixed_fusion_local',lam=lam),'B',['M1_LOCAL_FIXED','M1_LOCAL_FIXED_ON'])
    def priority(k):
        c=configs[k]
        return (c.get('tail',1.),-c['lam'],-c.get('generator_lambda',0.),k)
    for b,f in families.items():
        for n,ids in f.items():f[n]=sorted(set(ids),key=priority)
    families['B']['M1_LOCAL_FIXED']=['off_frozen']+families['B']['M1_LOCAL_FIXED']
    return configs,{b:dict(f) for b,f in families.items()}

CONFIGS,FAMILIES=catalogue()
BACKBONE_IDS=prev.FAMILIES['B']['M1_AREA_ON']
ORDER_FILE=ROOT/'protocol/candidate_order.json'
if ORDER_FILE.exists():
    locked=read(ORDER_FILE);assert locked['candidates']==CONFIGS and locked['families']==FAMILIES
    assert locked['backbone_ids']==BACKBONE_IDS

def candidates(batch):
    return {k:CONFIGS[k] for k in dict.fromkeys(k for v in FAMILIES[batch].values() for k in v) if not k.startswith('off_')}

def selections(scores,batch):
    ans={}
    for n,ids in FAMILIES[batch].items():
        subset=[q for q in scores if n!='M0_SMALL_3CV' or q['inner']<3]
        if batch=='A' and n.startswith('M0') and n!='M0_SMALL_3CV':
            values=[]
            for order,k in enumerate(ids):
                q=sorted((v for v in subset if v['candidate']==k),key=lambda v:v['inner'])
                assert [v['inner'] for v in q]==list(range(9)) and all(v['status']=='success' for v in q)
                cs=np.array([v['C'] for v in q]);means=cs.reshape(3,3).mean(1)
                values.append(dict(candidate=k,mean_C=float(cs.mean()),scores=cs.tolist(),order=order,
                    standard_error=float(means.std(ddof=1)/np.sqrt(3)),SE_unit='inner-repeat means; descriptive only'))
            best=max(v['mean_C'] for v in values);ans[n]=min((v for v in values if v['mean_C']>=best-1e-10),key=lambda v:v['order'])
        else:ans[n]=old.prior.candidate_summary(subset,ids)
    return ans

class Context(prev.Context):
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:
                self.children[i]=Context(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                    output=self.output/'cross'/str(i) if self.output else None,grouped=False,clinical=False)
        return list(self.children.values())

    def features(self,c):
        if c.get('variant')=='area_pc':
            st,z=self.bank('area');keep=np.flatnonzero(st['within']<4);x=z[:,keep]
            pen=np.where(st['within'][keep]<2,1.,c['tail'])
            return x,x[self.tr],pen,None,0.,dict(banks=['area'],keeps=[keep])
        if c.get('generator_variant')=='area_pc':
            self.ensure_clinical();key,g=self.gen(motif(c['generator_lambda'],c['tail']))
            return ((g['all']-g['mean'])/g['scale'])[:,None],((g['train']-g['mean'])/g['scale'])[:,None],np.ones(1),self.offset,self.base_all,dict(generators=[key])
        return super().features(c)

def bundle_features(data,b,rows,training=False):
    if b['configuration'].get('variant')!='fixed_fusion_local':return prev.bundle_features(data,b,rows,training)
    here=Path(b['context']);g=undump(here/'frozen_backbone.pkl')
    bb=undump(g['full_model_path']);_,eta=predict_bundle(data,bb,rows)
    off=offset_values(bb,eta,data.tau)
    f=b['features'];x=np.column_stack([transform(data,undump(here/'transforms'/(n+'.pkl')),rows)[:,k] for n,k in zip(f['banks'],f['keeps'])])
    return x,off

def predict_bundle(data,b,rows):
    x,off=bundle_features(data,b,rows);eta=b['model'].predict(x)+off
    return survival(b['baseline'],eta,data.grid),eta

class TunedNode:
    """A fixed eight-candidate fusion procedure, nested inside every OOF offset."""
    def __init__(self,ctx,splits=None,children=None):
        self.ctx=ctx;self.splits=splits;self.children=children;self.selected=None;self.scores=None;self.frozen=None
        self.selection_grouped=bool(splits is not None and ctx.grouped)

    def get_children(self):
        if self.children is None:
            c=self.ctx
            self.splits=old.cv_splits(c.data,c.tr,c.seed+30001,False)
            self.children=[TunedNode(Context(c.data,q['train'],q['validation'],c.seed+200003+1009*i,
                output=c.output/'tuning'/str(i) if c.output else None,grouped=False)) for i,q in enumerate(self.splits)]
        return self.children

    def select(self):
        if self.selected is None:
            scores=[]
            for i,node in enumerate(self.get_children()):
                c=node.ctx
                for k in BACKBONE_IDS:
                    s,b,_=c.fit(prev.CONFIGS[k]);scores.append(score(c,s,k,i,b))
            self.scores=scores;self.selected=old.prior.candidate_summary(scores,BACKBONE_IDS)
            if self.ctx.output:
                dump(self.ctx.output/'backbone_selection.pkl',dict(training_rows=self.ctx.tr,validation_rows=self.ctx.rows,
                    seed=self.ctx.seed,grouped=self.selection_grouped,prediction_grouped=self.ctx.grouped,splits=self.splits,scores=scores,selected=self.selected,
                    child_contexts=[str(v.ctx.output) for v in self.children],candidate_order=BACKBONE_IDS))
        return self.selected['candidate']

    def fit(self):return self.ctx.fit(prev.CONFIGS[self.select()])

    def crossfit(self):
        if self.frozen is None:
            c=self.ctx;pos={int(v):i for i,v in enumerate(c.tr)};z=np.full(len(c.tr),np.nan);cross=[]
            for node in self.get_children():
                _,b,eta=node.fit();ix=[pos[int(v)] for v in node.ctx.rows]
                z[ix]=offset_values(b,eta[node.ctx.rows],c.data.tau)
                cross.append(dict(training_rows=node.ctx.tr,validation_rows=node.ctx.rows,
                    model_path=str(node.ctx.output/'models'/(node.select()+'.pkl')) if node.ctx.output else None,
                    selection_path=str(node.ctx.output/'backbone_selection.pkl') if node.ctx.output else None))
            assert np.isfinite(z).all();_,b,eta=self.fit()
            self.frozen=dict(training_rows=c.tr,train=z,all=offset_values(b,eta,c.data.tau),cross=cross,
                full_model_path=str(c.output/'models'/(self.select()+'.pkl')) if c.output else None,
                selection_path=str(c.output/'backbone_selection.pkl') if c.output else None,
                coefficient=1.,procedure='original-eight-candidate-area-fusion; nested selection inside each crossfit training set')
            if c.output:dump(c.output/'frozen_backbone.pkl',self.frozen)
        return self.frozen

    def residual(self,cfg):
        if cfg=='off_frozen':return self.fit()
        key=cfg_id(cfg);ctx=self.ctx
        if key in ctx.fits:return ctx.fits[key]
        g=self.crossfit();st,z=ctx.bank('area_local');keep=np.flatnonzero(st['within']<2);x=z[:,keep]
        m=RidgeCox(cfg['lam']).fit(x[ctx.tr],ctx.data.y[ctx.tr],np.ones(len(keep)),g['train'])
        eta=m.predict(x)+g['all'];bl=LogBreslow(eta[ctx.tr],ctx.data.y[ctx.tr]);s=survival(bl,eta[ctx.rows],ctx.data.grid)
        b=dict(configuration=cfg,model=m,baseline=bl,training_rows=ctx.tr,training_eta=eta[ctx.tr],training_features=x[ctx.tr],
            training_y=ctx.data.y[ctx.tr],context=str(ctx.output),n_features=x.shape[1],offset_train=g['train'],grouped=ctx.grouped,
            features=dict(banks=['area_local'],keeps=[keep],frozen_backbone=True),
            numerical=dict(initial_gradient=m.initial_gradient_inf_,final_gradient=m.gradient_inf_,steps=m.newton_iterations_,polished=m.polished_))
        if ctx.output:dump(ctx.output/'models'/(key+'.pkl'),b)
        ctx.fits[key]=(s,b,eta);return s,b,eta

def score(ctx,s,key,i,b):
    return dict(inner=i,candidate=key,C=float(concordance_index_ipcw(ctx.data.y[ctx.tr],ctx.data.y[ctx.rows],1-s[:,-1],tau=ctx.data.tau)[0]),
        status='success',n_features=b['n_features'],numerical_json=json.dumps(b['numerical']))

def all_inner(data,spec,seed):
    ans=[dict(train=q['train'],validation=q['validation'],repeat=0,fold=i,seed=seed+i) for i,q in enumerate(spec['inner'])]
    for r in [1,2]:
        for i,q in enumerate(old.cv_splits(data,spec['train'],seed+10007*r,spec['evaluation']=='source')):
            ans.append(dict(train=q['train'].tolist(),validation=q['validation'].tolist(),repeat=r,fold=i,seed=seed+10007*r+i))
    return ans

def prior_frame(spec):
    frames=[pd.read_parquet(PREV/'folds'/b/folder(spec)/'predictions.parquet') for b in ['A','B']]
    return pd.concat([q[q.model.isin(BASELINES)] for q in frames],ignore_index=True).drop_duplicates(['model','row_index'])

def fit_outer(data,slot):
    started=time.monotonic();spec=data.splits[slot];name=folder(spec);out=ROOT/'folds'/MODE/name;out.mkdir(parents=True,exist_ok=True)
    source=spec['evaluation']=='source';seed=20260924+(slot-25)*31 if source else 20260923+slot*31
    prep=None if source else COND/'prepared'/name;tr=np.array(spec['train']);te=np.array(spec['test'])
    before=prior_frame(spec);cols=[f'survival_{j}' for j in range(12)]
    outputs={n:q.set_index('row_index').loc[te,cols].to_numpy() for n,q in before.groupby('model')}
    old_scores=pd.read_parquet(PREV/'folds/B'/name/'inner_scores.parquet');old_choices=read(PREV/'folds/B'/name/'selected_candidates.json')
    scores=[];old_error=0.;replay={}
    if MODE=='A':
        splits=all_inner(data,spec,seed);write(out/'inner_splits.json',splits)
        for i,q in enumerate(splits):
            ctx=Context(data,q['train'],q['validation'],q['seed'],prep/('inner'+str(i)) if prep and i<3 else None,grouped=source,clinical=i<3)
            keys=[k for k,c in candidates('A').items() if i<3 or c['scope']=='M0']
            write(out/'progress.json',dict(UTC=now(),stage='inner',inner=i,total=len(splits)))
            for k in keys:
                c=CONFIGS[k];s,b,_=ctx.fit(c);r=score(ctx,s,k,i,b);scores.append(r)
                oldv=old_scores[(old_scores.inner==i)&(old_scores.candidate==k)]
                if len(oldv):old_error=max(old_error,abs(r['C']-float(oldv.C.iloc[0])))
            del ctx
        assert old_error<1e-12
        chosen=selections(scores,'A');ctx=Context(data,tr,te,seed+9,prep/'outer' if prep else None,out,grouped=source)
        assert np.max(abs(ctx.off()-outputs['P0']))<1e-9
        oldkey=old_choices['M1_AREA_ON']['candidate'];s=ctx.fit(prev.CONFIGS[oldkey])[0]
        replay['M1_AREA_ON']=float(np.max(abs(s-outputs['M1_AREA_ON'])));assert replay['M1_AREA_ON']<1e-9
        for n,v in chosen.items():outputs[n]=ctx.fit(CONFIGS[v['candidate']])[0]
    else:
        children=[]
        for i,q in enumerate(spec['inner']):
            children.append(TunedNode(Context(data,q['train'],q['validation'],seed+i,prep/('inner'+str(i)) if prep else None,
                out/'tuning'/str(i),grouped=source)))
        ctx=Context(data,tr,te,seed+9,prep/'outer' if prep else None,out,grouped=source)
        root=TunedNode(ctx,spec['inner'],children);k=root.select()
        assert k==old_choices['M1_AREA_ON']['candidate']
        for r in root.scores:
            oldv=old_scores[(old_scores.inner==r['inner'])&(old_scores.candidate==r['candidate'])]
            old_error=max(old_error,abs(r['C']-float(oldv.C.iloc[0])))
        assert old_error<1e-12;s=root.fit()[0]
        replay['M1_AREA_ON']=float(np.max(abs(s-outputs['M1_AREA_ON'])));assert replay['M1_AREA_ON']<1e-9
        for i,node in enumerate(children):
            write(out/'progress.json',dict(UTC=now(),stage='nested_frozen_backbone',inner=i,total=3))
            s,b,_=node.residual('off_frozen');scores.append(score(node.ctx,s,'off_frozen',i,b))
            for k,c in candidates('B').items():
                s,b,_=node.residual(c);scores.append(score(node.ctx,s,k,i,b))
        chosen=selections(scores,'B')
        for n,v in chosen.items():outputs[n]=root.residual('off_frozen' if v['candidate']=='off_frozen' else CONFIGS[v['candidate']])[0]
        write(out/'inner_splits.json',spec['inner'])
    pd.DataFrame(scores).to_parquet(out/'inner_scores.parquet',index=False);write(out/'selected_candidates.json',chosen)
    pred=old.prior.predictions_frame(data,spec,outputs);pred['evaluation']=spec['evaluation'];pred['source_id']=data.sites[pred.row_index]
    pred.to_parquet(out/'predictions.parquet',index=False)
    import resource
    receipt=dict(UTC=now(),status='complete',slot=slot,batch=MODE,evaluation=spec['evaluation'],models=list(outputs),seconds=time.monotonic()-started,
        pid=os.getpid(),CPU=sorted(os.sched_getaffinity(0)),library_threads=threadpool_info(),old_inner_C_error=old_error,baseline_replay=replay,
        registration_sha256=sha(ROOT/'protocol/registration.json'),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write(out/'complete.json',receipt);return receipt

def register():
    assert not (ROOT/'protocol/registration.json').exists();data=Data(assets=True)
    write(ORDER_FILE,dict(candidates=CONFIGS,families=FAMILIES,backbone_ids=BACKBONE_IDS))
    inherited=read(PREV/'protocol/registration.json')
    paths=[Path(p) for p in inherited['input_files'] if '/prepared/' in p or '/inputs/' in p]
    paths+=[PREV/'inputs'/(n+'.npy') for n in NAMES]
    paths+=[PREV/'protocol/registration.json',PREV/'results/OOF_predictions.parquet',PREV/'results/development/performance.tsv',ORDER_FILE]
    paths += [ROOT/'protocol/amendment_01.json',ROOT/'results/nested_split_feasibility.json']
    for spec in data.splits:
        for batch in ['A','B']:
            paths += [PREV/'folds'/batch/folder(spec)/n for n in ['predictions.parquet','inner_scores.parquet','selected_candidates.json']]
    write(ROOT/'protocol/registration.json',dict(UTC=now(),authorization='好的，根据你说的那三个更有依据的方向进行优化',
        plan_sha256=sha(ROOT/'protocol/PLAN.md'),source_files={str(p):sha(p) for p in sorted((ROOT/'source').glob('*.py'))},
        input_files={str(p):sha(p) for p in dict.fromkeys(paths)},launchers={str(ROOT/n):sha(ROOT/n) for n in ['run.sh','entry.py']},
        candidates=CONFIGS,families=FAMILIES,backbone_ids=BACKBONE_IDS,splits=data.splits,
        repeated_inner={folder(s):all_inner(data,s,20260924+(i-25)*31 if i>=25 else 20260923+i*31) for i,s in enumerate(data.splits)},
        baselines=BASELINES,patients=len(data.y),events=int(data.y['event'].sum()),bootstrap_n=2000,bootstrap_seed=20260922,
        worker_CPUs=list(range(64,80)),coordinator_CPU=80,formal_adoption=False,strict_validation=False))
    print(json.dumps(dict(status='registered',candidates={b:len(candidates(b)) for b in FAMILIES},families=FAMILIES)),flush=True)

def validate():
    data=Data(assets=True);s=data.splits[0];q=s['inner'][0];tr=np.array(q['train']);iv=np.array(q['validation'])
    ctx=Context(data,tr,iv,20260923,COND/'prepared'/folder(s)/'inner0',ROOT/'provenance/validation_models')
    previous=pd.read_parquet(PREV/'folds/B'/folder(s)/'inner_scores.parquet');maximum=0.;tested=[]
    for c in [motif(.1),motif(.01,4.),motif(.003,16.),fusion(.1,.1),fusion(.01,.1,4.)]:
        pred,b,_=ctx.fit(c);actual,_=predict_bundle(data,b,iv);maximum=max(maximum,float(np.max(abs(pred-actual))));tested.append(c)
        if c.get('variant')=='area_pc':
            st,z=ctx.bank('area');assert np.array_equal(b['model'].penalty_,np.where(st['within'][st['within']<4]<2,1.,c['tail']))
        k=cfg_id(c);oldscore=previous[(previous.inner==0)&(previous.candidate==k)]
        if len(oldscore):assert abs(score(ctx,pred,k,0,b)['C']-float(oldscore.C.iloc[0]))<1e-12
    node=TunedNode(ctx);cfg=list(candidates('B').values())[1];pred,b,_=node.residual(cfg);replayed,_=predict_bundle(data,b,iv)
    maximum=max(maximum,float(np.max(abs(pred-replayed))));assert maximum<1e-9
    assert np.array_equal(node.residual('off_frozen')[0],node.fit()[0])
    state=data.y.copy();data.y['time'][iv]*=1.3;data.y['event'][iv]=~data.y['event'][iv]
    clone=Context(data,tr,iv,20260923,COND/'prepared'/folder(s)/'inner0')
    for c in tested:assert np.max(abs(ctx.fit(c)[0]-clone.fit(c)[0]))<1e-12
    other=TunedNode(clone);assert np.max(abs(pred-other.residual(cfg)[0]))<1e-12
    data.y[:]=state
    for i,s in enumerate(data.splits):
        seed=20260924+(i-25)*31 if i>=25 else 20260923+i*31
        for r in [0,1,2]:
            qs=all_inner(data,s,seed)[r*3:r*3+3];seen=[]
            for q in qs:
                a=set(q['train']);b=set(q['validation']);assert not a&b and a|b==set(s['train']);seen+=q['validation']
                if s['evaluation']=='source':assert not set(data.sites[list(a)])&set(data.sites[list(b)])
            assert sorted(seen)==sorted(s['train'])
    minima=[]
    for slot,s in enumerate(data.splits):
        seed=20260924+(slot-25)*31 if slot>=25 else 20260923+slot*31
        for i,q in enumerate(s['inner']):
            innerseed=seed+i
            for j,u in enumerate(old.cv_splits(data,q['train'],innerseed+30001,False)):
                childseed=innerseed+200003+1009*j
                for v in old.cv_splits(data,u['train'],childseed+30001,False):
                    yy=data.y[v['validation']];events=int(np.sum(yy['event']&(yy['time']<data.tau)))
                    assert events>0 and np.sum(data.y[v['train']]['event'])>=3,(slot,i,j)
                    minima.append(events)
    write(ROOT/'results/nested_split_feasibility.json',dict(status='passed',checked_deepest_validation_folds=len(minima),minimum_events730=min(minima)))
    write(ROOT/'results/validation.json',dict(UTC=now(),status='passed',baseline_inner_replay=True,profile_penalty_verified=True,
        max_model_replay_error=maximum,frozen_off_exact=True,heldout_outcome_invariance=True,repeated_split_coverage_and_source_isolation=True,
        whole_backbone_tuning_inside_crossfit=True))
    print('Validation passed.',flush=True)

def worker(index,pipes):
    own=pipes[index][1]
    for i,(p,c) in enumerate(pipes):
        p.close()
        if i!=index:c.close()
    os.sched_setaffinity(0,{64+index});ctypes.CDLL(None).prctl(41,1,0,0,0)
    import psutil,resource
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));data=Data(assets=True)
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
    assert reg['candidates']==CONFIGS and reg['families']==FAMILIES
    assert all(sha(p)==h for p,h in reg['source_files'].items()) and sha(ROOT/'protocol/PLAN.md')==reg['plan_sha256']
    assert all(sha(p)==h for p,h in reg['launchers'].items())
    jobs=[i for i,s in enumerate(reg['splits']) if not (ROOT/'folds'/MODE/folder(s)/'complete.json').exists()]
    if not jobs:print('All jobs already complete.',flush=True);return
    n=min(16,len(jobs));ctx=mp.get_context('fork');pipes=[ctx.Pipe() for _ in range(n)];workers=[ctx.Process(target=worker,args=(i,pipes)) for i in range(n)]
    for p in workers:p.start()
    ids=[]
    for p,c in pipes:c.close();ids.append(p.recv())
    write(ROOT/'provenance'/('runtime_'+MODE+'.json'),dict(UTC=now(),pid=os.getpid(),create_time=psutil.Process().create_time(),workers=ids))
    queue=list(jobs);busy={};complete=30-len(jobs);failed=[]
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
        write(ROOT/'results'/('progress_'+MODE+'.json'),dict(UTC=now(),completed=complete,total=30,active=len(busy),pending=len(queue),failed=failed))
        if any(not workers[i].is_alive() for i in busy.values()):raise RuntimeError('Active worker exited; preserve evidence.')
    for p in workers:p.join()
    assert not failed and complete==30,failed
    print('All jobs complete.',flush=True)

def main():
    if MODE in ['A','B']:run()
    elif MODE=='register':register()
    elif MODE=='validate':validate()
    elif MODE=='deliver':
        from deliver import main as finish
        finish()
    else:raise ValueError(MODE)
