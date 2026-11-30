"""Three registered batches; reference predictions and inherited code are immutable."""
from common import *
import backbones as bb
import context_features as cf
from threadpoolctl import threadpool_info
DATA=None

def catalogue():
    configs={};families={'A':{},'B':{},'C':{}}
    def config(block,rank,adaptive,lam):
        c=dict(block=block,rank=rank,adaptive=adaptive,lam=lam)
        key=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:16];configs[key]=c;return key
    def order(keys):
        def f(k):
            c=configs[k];dim=(36 if c['block'].startswith('PD') else 18 if c['block'] else 0)+c['rank']
            return (dim,c['adaptive'],-c['lam'],c['block'],k)
        return sorted(set(keys),key=f)
    for block in ['P500','D500','PD500','P1000']:
        families['A']['A_'+block]=['off']+order([config(block,0,False,l) for l in LAMBDAS])
    clr=order([config('',r,False,l) for r in [6,12] for l in LAMBDAS]);families['B']['B_CLR']=['off']+clr
    robust=order([config(b,0,a,l) for b in ['P500','D500','PD500'] for a in [False,True] for l in LAMBDAS])
    fused=order([config(b,r,a,l) for b in ['P500','D500','PD500'] for r in [6,12] for a in [False,True] for l in LAMBDAS])
    families['C']['C_ROBUST']=['off']+robust
    families['C']['C_FUSION']=['off']+order(robust+clr+fused)
    return configs,families

CONFIGS,FAMILIES=catalogue()
BASE_NAMES=['P0','M0_COARSE_ONLY','M1_AREA_ON','M1_OFFSET',*PEAK.values()]

def lock_candidates():
    value=dict(configurations=CONFIGS,families=FAMILIES)
    p=ROOT/'protocol/candidates.json'
    if p.exists():assert read(p)==value
    else:write(p,value)

def reference_frame(spec):
    f=pd.read_parquet(OLD/'folds'/e.original.folder(spec)/'B/predictions.parquet')
    f=f[f.model.isin(BASE_NAMES)].copy()
    assert set(f.model)==set(BASE_NAMES)-({'M1_OFFSET'} if spec['evaluation']=='source' else set())
    return f

def fit_add(d,tr,rows,g,banks,key,path):
    c=CONFIGS[key]
    if path.exists():
        v=undump(path);assert np.array_equal(v['training_rows'],tr) and v['configuration']==c
        return e.survival(v['baseline'],v['all_eta'][rows],d.grid)
    x,pen,refs=banks.design(c['block'],c['rank'],c['adaptive'])
    model=e.RidgeCox(c['lam']).fit(x[tr],d.y[tr],pen,g['train'])
    eta=model.predict(x)+g['all'];bl=e.LogBreslow(eta[tr],d.y[tr]);s=e.survival(bl,eta[rows],d.grid)
    assert model.gradient_inf_<=2e-5 and np.isfinite(s).all()
    dump(path,dict(configuration=c,training_rows=np.asarray(tr),validation_rows=np.asarray(rows),model=model,baseline=bl,
        training_features=x[tr],training_y=d.y[tr],offset_train=g['train'],offset_all=g['all'],all_eta=eta,
        training_eta=eta[tr],penalty=pen,feature_refs=refs,n_features=x.shape[1],coefficient=1.))
    return s

def fold(slot,batch):
    d=DATA;spec=d.splits[slot];name=e.original.folder(spec);out=ROOT/'folds'/name;target=out/batch
    if (target/'complete.json').exists():return read(target/'complete.json')
    start=time.monotonic();tr=np.asarray(spec['train']);te=np.asarray(spec['test']);cols=[f'survival_{j}' for j in range(12)]
    old=reference_frame(spec);outputs={n:q.set_index('row_index').loc[te,cols].to_numpy() for n,q in old.groupby('model')}
    keys=list(dict.fromkeys(k for ids in FAMILIES[batch].values() for k in ids if k!='off'))
    scores=[];choices={};replays={};all_selected=[]
    for kind in ['T','CT']:
        node=bb.root(d,slot,kind);full=node.fit();error=float(np.max(abs(full['survival'][te]-outputs[PEAK[kind]])))
        assert error<1e-9;replays[kind]=error
        children=node.kids();ss=[]
        for i,ch in enumerate(children):
            write(out/'progress.json',dict(batch=batch,kind=kind,phase='backbone_crossfit',inner=i,UTC=e.original.now()))
            g=ch.frozen();bb.verify_frozen(g,te)
            banks=cf.Banks(d,ch.tr,out/'transforms'/('inner'+str(i)))
            s=ch.fit()['survival'][ch.rows];ss.append(e.score(d,ch.tr,ch.rows,s,'off',i))
            for j,key in enumerate(keys):
                s=fit_add(d,ch.tr,ch.rows,g,banks,key,out/'additions'/kind/('inner'+str(i))/(key+'.pkl'))
                ss.append(e.score(d,ch.tr,ch.rows,s,key,i))
                if j%10==0:write(out/'progress.json',dict(batch=batch,kind=kind,phase='candidates',inner=i,done=j+1,total=len(keys),UTC=e.original.now()))
        scores.extend(dict(q,kind=kind) for q in ss)
        for label,ids in FAMILIES[batch].items():
            for suffix,eligible in [('',ids),('_ON',ids[1:])]:
                n=kind+'_'+label+suffix;ch=e.coarse.prior.candidate_summary(ss,eligible);choices[n]=ch;all_selected.append(ch['candidate'])
        g=node.frozen();bb.verify_frozen(g,te);banks=cf.Banks(d,tr,out/'transforms/outer');fits={'off':full['survival'][te]}
        for n,ch in choices.items():
            if not n.startswith(kind+'_'):continue
            key=ch['candidate']
            if key not in fits:fits[key]=fit_add(d,tr,te,g,banks,key,out/'additions'/kind/'outer'/(key+'.pkl'))
            outputs[n]=fits[key]
    target.mkdir(parents=True,exist_ok=True);f=e.coarse.prior.predictions_frame(d,spec,outputs)
    f['evaluation']=spec['evaluation'];f['source_id']=d.sites[f.row_index]
    f.to_parquet(target/'predictions.parquet',index=False);pd.DataFrame(scores).to_parquet(target/'inner_scores.parquet',index=False)
    write(target/'selected_candidates.json',choices)
    rec=dict(status='complete',slot=slot,batch=batch,seconds=time.monotonic()-start,models=list(outputs),peak_replay_error=replays,
        UTC=e.original.now(),CPU=sorted(os.sched_getaffinity(0)),pid=os.getpid(),library_threads=threadpool_info())
    write(target/'complete.json',rec);return rec

def comparisons():
    result=[]
    for batch,ff in FAMILIES.items():
        for kind in ['T','CT']:
            for label in ff:
                for suffix in ['','_ON']:
                    n=kind+'_'+label+suffix
                    result.extend((n,r) for r in [REF[kind],PEAK[kind],'P0']+(['M1_OFFSET'] if kind=='CT' else []))
    return result

def aggregate(batch):
    d=DATA;dest=ROOT/'results'/batch;dest.mkdir(parents=True,exist_ok=True)
    f=pd.concat([pd.read_parquet(ROOT/'folds'/e.original.folder(s)/batch/'predictions.parquet') for s in d.splits],ignore_index=True)
    f.to_parquet(dest/'OOF_predictions.parquet',index=False);e.metrics.comparisons=comparisons
    for ev in ['development','source']:e.metrics.aggregate(d,f[f.evaluation==ev],dest/ev,grouped=ev=='source')
    print('BATCH',batch,'COMPLETE',flush=True);print((dest/'development/performance.tsv').read_text(),flush=True)
    write(dest/'complete.json',dict(UTC=e.original.now(),status='complete',folds=30))

def worker_init():
    pin(48+(mp.current_process()._identity[0]-1)%8)
    assert all(v['num_threads']==1 for v in threadpool_info())

def work(args):
    slot,batch=args
    try:return dict(ok=True,result=fold(slot,batch),slot=slot)
    except Exception:
        q=dict(slot=slot,batch=batch,traceback=traceback.format_exc(),UTC=e.original.now());write(ROOT/'logs'/f'failure_{batch}_{slot}_{time.time_ns()}.json',q)
        return dict(ok=False,result=q,slot=slot)

def run():
    global DATA
    pin(56);verify_registration();lock_candidates();assert read(ROOT/'results/preflight.json')['status']=='passed'
    assert read(ROOT/'protocol/code_freeze.json')['sources']=={p.name:sha(p) for p in sorted(ROOT.glob('*.py')) if p.name!='audit_report.py'}
    DATA=cf.attach(data());ctx=mp.get_context('fork')
    for batch in ['A','B','C']:
        if (ROOT/'results'/batch/'complete.json').exists():continue
        jobs=[(i,batch) for i,s in enumerate(DATA.splits) if not (ROOT/'folds'/e.original.folder(s)/batch/'complete.json').exists()]
        assert shutil.disk_usage(ROOT).free>50*1024**3
        with ctx.Pool(8,initializer=worker_init) as pool:
            done=30-len(jobs);fail=[]
            for result in pool.imap_unordered(work,jobs):
                if result['ok']:done+=1
                else:fail.append(result)
                write(ROOT/'results'/('progress_'+batch+'.json'),dict(completed=done,total=30,failures=fail,UTC=e.original.now()))
                print(batch,done,result['slot'],result['ok'],flush=True)
        if fail:raise RuntimeError(str(fail))
        aggregate(batch)
    verify_registration();write(ROOT/'results/execution_complete.json',dict(status='complete',batches=['A','B','C'],UTC=e.original.now()))

if __name__=='__main__':run()
