"""Bounded regularization extension and predeclared selection rules on frozen folds."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','ARROW_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
sys.dont_write_bytecode = True
import json, hashlib, time, traceback, multiprocessing as mp, shutil, ctypes
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OLD = Path('/data/yixuandai/tissue_peak_optimization_20261004')
CONTEXT = Path('/data/yixuandai/tissue_context_optimization_20261005')
sys.path.insert(0, str(OLD))
import peak_experiment as e
from threadpoolctl import threadpool_info
import psutil
np, pd = e.np, e.pd
read, write, dump, undump, sha = e.read, e.write, e.dump, e.undump, e.sha
ANCHORS = {'T':'M0_REG_ON', 'CT':'M1_AREA_LOCAL_ON'}
LATEST = {'T':'T_A_D500', 'CT':'CT_WEAK_LOCAL_ON'}
RETAINED = {'T':'M0_COARSE_ONLY', 'CT':'M1_AREA_ON'}
BASE_NAMES = list(dict.fromkeys(['P0',*ANCHORS.values(),*LATEST.values(),*RETAINED.values(),'T_PEAK_GROUP']))
DATA = None


def catalogue():
    cfg = dict(e.area.CONFIGS)
    old = {k:list(e.FAMILIES[k]) for k in ['T','CT']}
    new = {'T':[], 'CT':[]}
    for rank in [2,4]:
        for lam in [.001,.0003]:
            c = e.area.motif_config(rank,lam,'area')
            key = e.area.cfg_id(c); cfg[key] = c; new['T'].append(key)
    for c in e.WEAK_CONFIGS:
        cfg[e.area.cfg_id(c)] = c
    for ml in [10.,1.,.1,.01]:
        for lp in e.LOCAL_ABS:
            c = e.area.fusion(4,.001,ml,'area_local',rho=lp/.001)
            key = e.area.cfg_id(c); cfg[key] = c; new['CT'].append(key)
    def priority(k):
        c = cfg[k]
        return (-c['lam'], -c.get('rho',0)*c.get('generator_lambda',0), -c.get('generator_lambda',0), c['rank'], k)
    new = {k:sorted(v,key=priority) for k,v in new.items()}
    pools = {'T':old['T']+new['T'], 'CT':old['CT']+e.WEAK_IDS+new['CT']}
    assert len(pools['T']) == 6 and len(pools['CT']) == 48
    cfg = {k:cfg[k] for k in dict.fromkeys(pools['T']+pools['CT'])}
    return cfg, old, new, pools


CONFIGS, ORIGINAL, NEW, POOLS = catalogue()


def pin(core):
    os.sched_setaffinity(0,{core})
    ctypes.CDLL(None).prctl(41,1,0,0,0)


def room():
    assert shutil.disk_usage(ROOT).free > 50*1024**3, '50 GiB disk reserve'
    assert psutil.virtual_memory().available > 32*1024**3, '32 GiB memory reserve'


class CachedContext(e.DiskContext):
    """Consume immutable compatible caches; write exclusively under this run."""
    def __init__(self,*args,previous=(),**kwargs):
        self.previous = [Path(p) for p in previous]
        super().__init__(*args,**kwargs)
        assert self.output.is_relative_to(ROOT)
    def cached(self,relative):
        for p in self.previous:
            f = p/relative
            if f.exists():
                return f
        return None
    def bank(self,name,scope='M0'):
        if name not in self.banks and not (self.output/'transforms'/(name+'.pkl')).exists():
            p = self.cached('transforms/'+name+'.pkl')
            if p:
                st = undump(p); assert np.array_equal(st['training_rows'],self.tr)
                dump(self.output/'transforms'/(name+'.pkl'),st)
        return super().bank(name,scope)
    def ensure_clinical(self):
        if self.base is None and not (self.output/'clinical.pkl').exists():
            p = self.cached('clinical.pkl')
            if p:
                v = undump(p)
                assert v['seed'] == self.seed and np.array_equal(v['base']['training_rows'],self.tr)
                dump(self.output/'clinical.pkl',v)
        return super().ensure_clinical()
    def child_contexts(self):
        self.ensure_clinical()
        for i,q in enumerate(self.cross):
            if i not in self.children:
                self.children[i] = CachedContext(self.data,q['train'],q['validation'],self.seed+100003+1009*i,
                    output=self.output/'cross'/str(i),clinical=False,previous=[p/'cross'/str(i) for p in self.previous])
        return [self.children[i] for i in range(len(self.cross))]
    def gen(self,c):
        key = e.area.cfg_id(c)
        if key not in self.generators and not (self.output/'generators'/(key+'.pkl')).exists():
            p = self.cached('generators/'+key+'.pkl')
            if p:
                self.ensure_clinical()
                g = undump(p); b = undump(g['full_model_path'])
                assert np.array_equal(b['training_rows'],self.tr)
                for q,ref in zip(g['cross'],self.cross):
                    assert np.array_equal(q['training_rows'],ref['train'])
                    assert np.array_equal(q['validation_rows'],ref['validation'])
                assert len(g['cross']) == len(self.cross)
                dump(self.output/'generators'/(key+'.pkl'),g)
        return super().gen(c)
    def fit(self,c):
        key = e.area.cfg_id(c)
        if key in self.fits:
            return self.fits[key]
        if key not in self.fits and not (self.output/'models'/(key+'.pkl')).exists():
            p = self.cached('models/'+key+'.pkl')
            if p:
                b = undump(p)
                assert b['configuration'] == c and np.array_equal(b['training_rows'],self.tr)
                assert np.array_equal(b['training_y'],self.data.y[self.tr])
                if c['scope'] == 'P0':
                    v = undump(Path(b['context'])/'clinical.pkl')
                    assert v['seed'] == self.seed and np.array_equal(v['base']['training_rows'],self.tr)
                dump(self.output/'models'/(key+'.pkl'),b)
                write(self.output/'reused'/(key+'.json'),dict(source=str(p),sha256=sha(p),training_rows=self.tr,seed=self.seed))
        path = self.output/'models'/(key+'.pkl')
        if path.exists():
            b = undump(path)
            assert np.array_equal(b['training_rows'],self.tr) and b['configuration']==c
            x,xt,pen,off,alloff,_ = self.features(c)
            assert np.max(abs(xt-b['training_features'])) < 1e-10
            assert (off is None and b['offset_train'] is None) or np.max(abs(off-b['offset_train'])) < 1e-10
            eta = b['model'].predict(x)+alloff
            s = e.survival(b['baseline'],eta[self.rows],self.data.grid)
            self.fits[key] = (s,b,eta)
            return self.fits[key]
        return e.area.Context.fit(self,c)


def base_seed(slot):
    return 20260924+(slot-25)*31 if slot >= 25 else 20260923+slot*31


def split_specs(d,slot,setting):
    spec = d.splits[slot]
    if setting == 0:
        return spec['inner']
    return e.coarse.cv_splits(d,np.asarray(spec['train']),base_seed(slot)+setting*1000000,spec['evaluation']=='source')


def context(d,slot,kind,inner=None,setting=0,output=None,use_previous=True):
    spec = d.splits[slot]; name = e.original.folder(spec); grouped = spec['evaluation']=='source'
    seed = base_seed(slot)
    previous = []
    prep = None
    if inner is None:
        tr,te = spec['train'],spec['test']; seed += 9
        output = output or ROOT/'folds'/name/'outer'/kind
        if use_previous:
            previous = [OLD/'folds'/name/'peaks'/kind, e.AREA/'folds'/('A' if kind=='T' else 'B')/name]
        if not grouped:
            prep = e.coarse.COND/'prepared'/name/'outer'
    else:
        q = split_specs(d,slot,setting)[inner]; tr,te = q['train'],q['validation']; seed += setting*1000000+inner
        output = output or ROOT/'folds'/name/('seed'+str(setting))/kind/('inner'+str(inner))
        if setting == 0:
            if use_previous:
                previous = [OLD/'folds'/name/'peaks'/kind/'tuning'/str(inner)]
            if not grouped:
                prep = e.coarse.COND/'prepared'/name/('inner'+str(inner))
    return CachedContext(d,tr,te,seed,prepared=prep,output=output,grouped=grouped,clinical=False,previous=previous)


def baseline_frame(spec):
    name = e.original.folder(spec)
    frames = [pd.read_parquet(p) for p in [OLD/'folds'/name/'B/predictions.parquet',CONTEXT/'folds'/name/'A/predictions.parquet']]
    f = pd.concat(frames,ignore_index=True)
    f = f[f.model.isin(BASE_NAMES)].drop_duplicates(['evaluation','repeat','fold','row_index','model'])
    assert set(f.model) == set(BASE_NAMES)
    return f


def ranked(scores,ids):
    means = {k:float(np.mean([q['C'] for q in scores if q['candidate']==k])) for k in ids}
    assert all(sum(q['candidate']==k for q in scores)==3 for k in ids)
    # Same 1e-10 tie tolerance as original winner selection.
    pending = list(ids); order = []
    while pending:
        best = max(means[k] for k in pending)
        ties = [k for k in pending if means[k] >= best-1e-10]
        order.extend(ties); pending = [k for k in pending if k not in ties]
    return order,means


def policies(scores,kind):
    chosen = {}
    for label,ids in [('ORIGINAL',ORIGINAL[kind]),('A_SELECT',POOLS[kind]),('A_NEW',NEW[kind])]:
        ch = e.coarse.prior.candidate_summary(scores,ids)
        chosen[label] = dict(weights={ch['candidate']:1.},selection=ch)
    order,means = ranked(scores,POOLS[kind]); best = max(means.values())
    for label,ids in [('B_TOP2',order[:2]),('B_NEAR',[k for k in POOLS[kind] if means[k] >= best-.005])]:
        chosen[label] = dict(weights={k:1/len(ids) for k in ids},inner_means=means,rule=label,threshold=.005 if label=='B_NEAR' else None)
    return chosen


def evaluate_selection(d,slot,setting,batch):
    spec = d.splits[slot]; name = e.original.folder(spec)
    out = ROOT/'folds'/name/('seed'+str(setting)); dest = out/batch
    if (dest/'complete.json').exists():
        return read(dest/'complete.json')
    room(); started = time.monotonic()
    f = baseline_frame(spec); te = np.asarray(spec['test']); cols = [f'survival_{j}' for j in range(12)]
    outputs = {n:q.set_index('row_index').loc[te,cols].to_numpy() for n,q in f.groupby('model')}
    choices = {}; model_records = {}; score_rows = []
    for kind in ['T','CT']:
        score_path = out/kind/'scores.parquet'
        if score_path.exists():
            scores = pd.read_parquet(score_path).to_dict('records')
        else:
            scores = []
            for i in range(3):
                ctx = context(d,slot,kind,i,setting)
                for j,key in enumerate(POOLS[kind]):
                    s,b,_ = ctx.fit(CONFIGS[key])
                    scores.append(e.score(d,ctx.tr,ctx.rows,s,key,i))
                    if j%8 == 0:
                        write(out/'progress.json',dict(kind=kind,inner=i,candidate=j+1,total=len(POOLS[kind]),UTC=e.original.now()))
                del ctx
            score_path.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(scores).to_parquet(score_path,index=False)
        all_choices = policies(scores,kind)
        if batch=='A':
            labels = ['ORIGINAL','A_SELECT','A_NEW']
        elif batch=='B':
            labels = ['B_TOP2','B_NEAR']
        else:
            labels = list(all_choices)
        selected = {k:all_choices[k] for k in labels}
        keys = list(dict.fromkeys(k for c in selected.values() for k in c['weights']))
        outer = context(d,slot,kind)
        fitted = {}
        for key in keys:
            s,b,eta = outer.fit(CONFIGS[key]); fitted[key] = s
            assert np.isfinite(s).all() and b['model'].gradient_inf_ <= 2e-5
            direct = e.metrics.direct_survival(eta[outer.tr],eta[outer.rows],d.y[outer.tr],d.grid)
            assert np.max(abs(direct-s)) < 1e-9
            model_records[kind+'_'+key] = str(outer.output/'models'/(key+'.pkl'))
        for label,ch in selected.items():
            label_full = kind+'_'+label
            s = sum(w*fitted[k] for k,w in ch['weights'].items())
            outputs[label_full] = s; choices[label_full] = ch
            if label=='ORIGINAL' and setting==0:
                assert np.max(abs(s-outputs[ANCHORS[kind]])) < 1e-9
                historical = read(e.AREA/'folds'/('A' if kind=='T' else 'B')/name/'selected_candidates.json')[ANCHORS[kind]]
                assert historical['candidate'] == ch['selection']['candidate']
        score_rows.extend(dict(q,kind=kind) for q in scores)
        del outer
    pred = e.coarse.prior.predictions_frame(d,spec,outputs)
    pred['evaluation'] = spec['evaluation']; pred['source_id'] = d.sites[pred.row_index]
    dest.mkdir(parents=True,exist_ok=True)
    pred.to_parquet(dest/'predictions.parquet',index=False)
    write(dest/'selected.json',choices)
    write(dest/'model_paths.json',model_records)
    result = dict(status='complete',slot=slot,setting=setting,batch=batch,seconds=time.monotonic()-started,
        models=list(outputs),CPU=sorted(os.sched_getaffinity(0)),threads=threadpool_info(),UTC=e.original.now())
    write(dest/'complete.json',result)
    return result


def comparisons():
    pairs = []
    for kind in ['T','CT']:
        for label in ['ORIGINAL','A_SELECT','A_NEW','B_TOP2','B_NEAR']:
            model = kind+'_'+label
            for ref in [ANCHORS[kind],LATEST[kind],RETAINED[kind],kind+'_ORIGINAL']:
                if model!=ref:
                    pairs.append((model,ref))
    return pairs


def aggregate(d,setting,batch):
    dest = ROOT/'results'/('seed'+str(setting))/batch
    dest.mkdir(parents=True,exist_ok=True)
    f = pd.concat([pd.read_parquet(ROOT/'folds'/e.original.folder(s)/('seed'+str(setting))/batch/'predictions.parquet') for s in d.splits],ignore_index=True)
    f.to_parquet(dest/'OOF_predictions.parquet',index=False)
    e.metrics.comparisons = comparisons
    for ev in ['development','source']:
        e.metrics.aggregate(d,f[f.evaluation==ev],dest/ev,grouped=ev=='source')
    write(dest/'complete.json',dict(status='complete',setting=setting,batch=batch,folds=30,UTC=e.original.now()))
    print('METRICS',setting,batch,flush=True)
    print((dest/'development/performance.tsv').read_text(),flush=True)


def register():
    pin(48); d = e.load_data()
    sources = {str(p):sha(p) for p in sorted(e.SRC.glob('*.py'))}
    sources[str(OLD/'peak_experiment.py')] = sha(OLD/'peak_experiment.py')
    sources[str(Path(e.density.__file__))] = sha(Path(e.density.__file__))
    all_splits = {}
    for setting in [0,1,2]:
        nodes = []
        for slot,spec in enumerate(d.splits):
            ss = split_specs(d,slot,setting)
            for q in ss:
                tr,va = np.array(q['train']),np.array(q['validation'])
                assert set(tr).isdisjoint(va) and set(tr)|set(va)==set(spec['train'])
                assert np.sum(d.y['event'][va]&(d.y['time'][va]<d.tau)) > 0
                if spec['evaluation']=='source':
                    assert set(d.sites[tr]).isdisjoint(d.sites[va])
            nodes.append(ss)
        all_splits[str(setting)] = nodes
    p = ROOT/'protocol/registration.json'
    assert not p.exists()
    write(p,dict(UTC=e.original.now(),plan_sha256=sha(ROOT/'PLAN.md'),sources=sources,
        configurations=CONFIGS,original=ORIGINAL,new=NEW,pools=POOLS,anchors=ANCHORS,latest=LATEST,
        splits=d.splits,inner_splits=all_splits,patients=d.patients.index.tolist(),events=int(d.y['event'].sum()),
        formal_adoption=False,strict_validation=False))
    print('REGISTERED',flush=True)


def verify():
    r = read(ROOT/'protocol/registration.json')
    assert r['plan_sha256']==sha(ROOT/'PLAN.md')
    assert r['configurations']==CONFIGS and r['pools']==POOLS
    for p,h in r['sources'].items():
        assert sha(p)==h,p
    freeze = ROOT/'protocol/code_freeze.json'
    if freeze.exists():
        for p,h in read(freeze)['sources'].items():
            assert sha(p)==h,p


def worker_init():
    pin(48+(mp.current_process()._identity[0]-1)%8)
    assert all(q['num_threads']==1 for q in threadpool_info())


def job(args):
    slot,setting,batch = args
    try:
        return dict(ok=True,slot=slot,result=evaluate_selection(DATA,slot,setting,batch))
    except Exception:
        q = dict(slot=slot,setting=setting,batch=batch,traceback=traceback.format_exc(),UTC=e.original.now())
        write(ROOT/'failures'/f'{setting}_{batch}_{slot}_{time.time_ns()}.json',q)
        return dict(ok=False,slot=slot,result=q)


def run(setting,batch):
    global DATA
    pin(56); verify(); room()
    assert read(ROOT/'results/preflight.json')['status']=='passed'
    DATA = e.load_data(); assert DATA.splits==read(ROOT/'protocol/registration.json')['splits']
    jobs = [(i,setting,batch) for i,s in enumerate(DATA.splits) if not (ROOT/'folds'/e.original.folder(s)/('seed'+str(setting))/batch/'complete.json').exists()]
    failures = []; done = 30-len(jobs)
    with mp.get_context('fork').Pool(8,initializer=worker_init) as pool:
        for q in pool.imap_unordered(job,jobs):
            if q['ok']:
                done += 1
            else:
                failures.append(q)
            write(ROOT/'results'/f'progress_{setting}_{batch}.json',dict(done=done,total=30,failures=failures,UTC=e.original.now()))
            print('PROGRESS',setting,batch,done,q['slot'],q['ok'],flush=True)
    if failures:
        raise RuntimeError(str(failures))
    aggregate(DATA,setting,batch); verify()


if __name__=='__main__':
    action = sys.argv[1]
    if action=='register':
        register()
    elif action=='run':
        run(int(sys.argv[2]),sys.argv[3])
    else:
        raise ValueError(action)
