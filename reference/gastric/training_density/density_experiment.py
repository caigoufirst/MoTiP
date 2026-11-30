"""Two bounded density additions; original tissue implementations are imported unchanged."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, json, time, ctypes, traceback, multiprocessing as mp, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SRC = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_targeted_three_v2_20260923/source')
sys.path.insert(0, str(SRC))
import experiment as original
import coarse_experiment as coarse
import metrics
from methods import np, pd, RidgeCox, LogBreslow, survival, offset_values, CoxObjective
from features import pca_fit
from sksurv.metrics import concordance_index_ipcw
from threadpoolctl import threadpool_info
import psutil

OLD = original.ROOT
COARSE = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_coarse_refinement_v1_20260923')
STAGE = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922')
RATIO = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_ratio_optimization_v1_20260922')
AREA = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923')
read, write, sha, dump, undump = original.read, original.write, original.sha, original.dump, original.undump
LAMBDAS = [10., 1., .1]
BACKBONES = {'T': 'M0_COARSE_ONLY', 'CT': 'M1_AREA_ON'}
KINDS = ['GROUP', 'FAMILY']
CANDIDATES = ['off'] + ['lambda_' + str(v) for v in LAMBDAS]
COARSE_IDS = coarse.FAMILIES['A']['M0_COARSE_ONLY']
BASE_NAMES = ['P0', *BACKBONES.values()]

def load_data():
    d = original.Data(assets=False)
    comp = pd.read_parquet(STAGE/'inputs/patient_composition.parquet').loc[d.patients.index]
    d.area_mm2 = comp.effective_D_area_um2.to_numpy(float)/1e6
    assert np.isfinite(d.area_mm2).all() and (d.area_mm2 > 0).all()
    assert len(d.y) == 345 and int(d.y['event'].sum()) == 134
    assert d.splits == read(OLD/'protocol/registration.json')['splits']
    assert np.array_equal(d.coarse @ d.coarse_rootmat, d.anchor_totals['conditional'])
    return d

def model_dependencies(path, found):
    path = Path(path)
    if str(path) in found: return
    found[str(path)] = sha(path)
    b = undump(path); here = Path(b['context']); f = b['features']
    if b['configuration']['scope'] == 'P0':
        p = here/'clinical.pkl'; found[str(p)] = sha(p)
    for name in f.get('banks', []):
        p = here/'transforms'/(name+'.pkl'); found[str(p)] = sha(p)
    for key in f.get('generators', []):
        p = here/'generators'/(key+'.pkl'); found[str(p)] = sha(p)
        g = undump(p); model_dependencies(g['full_model_path'], found)
        for q in g['cross']: model_dependencies(q['model_path'], found)

def base_frame(spec):
    frame = pd.read_parquet(OLD/'folds/B'/original.folder(spec)/'predictions.parquet')
    return frame[frame.model.isin(BASE_NAMES)].copy()

def register():
    assert not (ROOT/'protocol/registration.json').exists()
    data = load_data(); inputs = {}
    paths = [STAGE/'inputs'/p for p in ['patients.parquet','patient_composition.parquet','motif_dictionary.parquet','splits.json']]
    paths += [RATIO/'inputs'/p for p in ['counts.npy','group_index.npy','totals.npy']]
    paths += [AREA/'inputs/area_counts.npy', AREA/'inputs/asset_manifest.json', OLD/'protocol/registration.json', COARSE/'protocol/registration.json']
    for spec in data.splits:
        name = original.folder(spec); old = OLD/'folds/B'/name
        paths.append(old/'predictions.parquet')
        cm = COARSE/'folds/A'/name
        paths += [cm/'selected_candidates.json', cm/'inner_scores.parquet']
        choice = read(cm/'selected_candidates.json')['M0_COARSE_ONLY']
        model_dependencies(cm/'models'/(choice['candidate']+'.pkl'), inputs)
        for here in [old] + [old/'tuning'/str(i) for i in range(3)]:
            p = here/'frozen_backbone.pkl'; paths.append(p); g = undump(p)
            paths.append(Path(g['selection_path']))
            model_dependencies(g['full_model_path'], inputs)
            for q in g['cross']:
                paths.append(Path(q['selection_path'])); model_dependencies(q['model_path'], inputs)
    for p in dict.fromkeys(paths): inputs[str(p)] = sha(p)
    reg = dict(UTC=original.now(), authorization='好的，你做一下这两个',
        plan_sha256=sha(ROOT/'PLAN.md'), source_files={str(p): sha(p) for p in sorted(ROOT.glob('*.py'))},
        inherited_source_files={str(p): sha(p) for p in sorted(SRC.glob('*.py'))}, input_files=inputs,
        splits=data.splits, baselines=BACKBONES, density_blocks=KINDS, lambdas=LAMBDAS, PCA_rank_per_group=2,
        candidate_order=CANDIDATES, bootstrap_n=2000, bootstrap_seed=20260922,
        worker_CPUs=list(range(48,56)), coordinator_CPU=56, formal_adoption=False, strict_validation=False)
    write(ROOT/'protocol/registration.json', reg)
    write(ROOT/'results/input_audit.json', dict(patients=345, events=134, coarse_families=data.coarse.shape[1],
        root_groups=len(data.root_gg), area_mm2_min=float(data.area_mm2.min()), area_mm2_max=float(data.area_mm2.max()),
        density_units='rooted occurrences per mm2 of original effective_D_area', count_conservation=True,
        registered_input_files=len(inputs), CT_frozen_backbone_cache_count=120))
    print(json.dumps(dict(status='registered', files=len(inputs))), flush=True)

def density_raw(data, kind, ids=None):
    counts = data.anchor_totals['conditional'] if kind == 'GROUP' else data.coarse[:, ids]
    return np.log1p(counts/data.area_mm2[:, None])

def density_bank(data, tr, kind, output):
    path = output/(kind+'.pkl')
    if path.exists():
        state = undump(path); assert np.array_equal(state['training_rows'], tr)
        return state, density_transform(data, state)
    ids = None if kind == 'GROUP' else np.flatnonzero((data.coarse[tr] > 0).sum(0) >= max(10, int(np.ceil(.1*len(tr)))))
    groups = data.root_gg if kind == 'GROUP' else data.coarse_gg[ids]
    state, x = pca_fit(density_raw(data,kind,ids), tr, groups, 2, dict(density_kind=kind, ids=ids))
    assert 0 < x.shape[1] <= 18
    assert np.isfinite(x).all() and np.allclose(x[tr].std(0), 1, rtol=1e-7, atol=1e-9)
    dump(path, state)
    return state, x

def density_transform(data, state):
    a = (density_raw(data,state['density_kind'],state['ids'])[:, state['positions']] - state['mean']) / state['scale']
    return np.column_stack([a[:,b['positions']] @ b['loadings'] for b in state['blocks']])

class CoarseNode:
    """Adds legal nested cache construction around the unchanged original M0 implementation."""
    def __init__(self, data, tr, rows, seed, output, grouped=False, children=None, full_path=None):
        self.ctx = coarse.Context(data, tr, rows, seed, output=output, grouped=grouped, clinical=False)
        self.children = children; self.full_path = full_path; self.selection = None; self.frozen = None

    def get_children(self):
        if self.children is None:
            c = self.ctx
            self.children = [CoarseNode(c.data,q['train'],q['validation'],c.seed+200003+1009*i,c.output/'tuning'/str(i))
                for i,q in enumerate(coarse.cv_splits(c.data,c.tr,c.seed+30001,False))]
        return self.children

    def select(self):
        p = self.ctx.output/'backbone_selection.json'
        if self.selection is None:
            if p.exists(): self.selection = read(p)['selected']
            else:
                scores = []
                for i, node in enumerate(self.get_children()):
                    for key in COARSE_IDS:
                        s, b, _ = node.raw_fit(key)
                        scores.append(original.score(node.ctx, s, key, i, b))
                self.selection = coarse.prior.candidate_summary(scores, COARSE_IDS)
                write(p,dict(training_rows=self.ctx.tr.tolist(),validation_rows=self.ctx.rows.tolist(),seed=self.ctx.seed,
                    candidate_order=COARSE_IDS,scores=scores,selected=self.selection,
                    splits=[dict(train=n.ctx.tr.tolist(),validation=n.ctx.rows.tolist(),context=str(n.ctx.output)) for n in self.children]))
        return self.selection['candidate']

    def raw_fit(self, key):
        c = self.ctx; p = c.output/'models'/(key+'.pkl')
        if key not in c.fits and p.exists():
            b = undump(p); assert np.array_equal(b['training_rows'],c.tr)
            sall, eta = coarse.predict_bundle(c.data,b,np.arange(len(c.data.y)))
            c.fits[key] = (sall[c.rows],b,eta)
        return c.fit(coarse.CONFIGS[key])

    def fit(self):
        if self.full_path is not None:
            b = undump(self.full_path); assert np.array_equal(b['training_rows'],self.ctx.tr)
            sall,eta = coarse.predict_bundle(self.ctx.data,b,np.arange(len(self.ctx.data.y)))
            return sall[self.ctx.rows], b, eta
        return self.raw_fit(self.select())

    def model_path(self):
        return str(self.full_path or self.ctx.output/'models'/(self.select()+'.pkl'))

    def crossfit(self):
        p = self.ctx.output/'frozen_backbone.pkl'
        if self.frozen is None:
            if p.exists(): self.frozen = undump(p)
            else:
                c = self.ctx; pos = {int(r):i for i,r in enumerate(c.tr)}; z = np.full(len(c.tr),np.nan); cross=[]
                for node in self.get_children():
                    _, b, eta = node.fit()
                    z[[pos[int(v)] for v in node.ctx.rows]] = offset_values(b,eta[node.ctx.rows],c.data.tau)
                    cross.append(dict(training_rows=node.ctx.tr,validation_rows=node.ctx.rows,model_path=node.model_path(),
                        selection_path=str(node.ctx.output/'backbone_selection.json')))
                assert np.isfinite(z).all()
                _, b, eta = self.fit()
                self.frozen = dict(training_rows=c.tr,train=z,all=offset_values(b,eta,c.data.tau),cross=cross,
                    full_model_path=self.model_path(),coefficient=1.,procedure='original eight-candidate M0_COARSE_ONLY; legal nested selection')
                dump(p,self.frozen)
        return self.frozen

def roots(data, slot, out):
    spec=data.splits[slot]; source=spec['evaluation']=='source'; name=original.folder(spec)
    seed=20260924+(slot-25)*31 if source else 20260923+slot*31
    children=[CoarseNode(data,q['train'],q['validation'],seed+i,out/'backbones/T/tuning'/str(i),grouped=source)
        for i,q in enumerate(spec['inner'])]
    old=COARSE/'folds/A'/name
    choice=read(old/'selected_candidates.json')['M0_COARSE_ONLY']
    scores=pd.read_parquet(old/'inner_scores.parquet').to_dict('records')
    assert coarse.prior.candidate_summary(scores,COARSE_IDS)['candidate']==choice['candidate']
    t=CoarseNode(data,spec['train'],spec['test'],seed+9,out/'backbones/T',grouped=source,children=children,
        full_path=old/'models'/(choice['candidate']+'.pkl'))
    return t, OLD/'folds/B'/name

def frozen_check(data,g,tr,rows,heldout):
    assert np.array_equal(g['training_rows'],tr)
    assert not set(tr)&set(rows) and not set(tr)&set(heldout)
    assert np.isfinite(g['train']).all() and np.isfinite(g['all']).all()
    seen=[]; pos={int(r):i for i,r in enumerate(tr)}; err=0.
    for q in g['cross']:
        qt=np.asarray(q['training_rows']); qv=np.asarray(q['validation_rows'])
        assert set(qt).isdisjoint(qv) and set(qt)|set(qv)==set(tr)
        b=undump(q['model_path']); assert np.array_equal(b['training_rows'],qt)
        _,eta=original.predict_bundle(data,b,qv)
        z=offset_values(b,eta,data.tau)
        err=max(err,float(np.max(np.abs(z-g['train'][[pos[int(v)] for v in qv]]))))
        seen.extend(qv)
    assert sorted(seen)==sorted(tr) and err<1e-9
    b=undump(g['full_model_path']); assert np.array_equal(b['training_rows'],tr)
    _,eta=original.predict_bundle(data,b,np.arange(len(data.y)))
    err=max(err,float(np.max(np.abs(offset_values(b,eta,data.tau)-g['all']))))
    assert err<1e-9
    return err

def fit_addition(data,tr,rows,g,x,lam,path):
    m=RidgeCox(lam).fit(x[tr],data.y[tr],np.ones(x.shape[1]),g['train'])
    eta=m.predict(x)+g['all']; bl=LogBreslow(eta[tr],data.y[tr]); s=survival(bl,eta[rows],data.grid)
    dump(path,dict(model=m,baseline=bl,training_rows=np.asarray(tr),validation_rows=np.asarray(rows),training_eta=eta[tr],
        offset_train=g['train'],training_features=x[tr],training_y=data.y[tr],lambda_value=lam,n_features=x.shape[1],coefficient=1.))
    assert m.gradient_inf_<=2e-5
    return s

def fit_outer(data,slot,kind):
    started=time.monotonic(); spec=data.splits[slot]; name=original.folder(spec); out=ROOT/'folds'/name
    bout=out/kind; bout.mkdir(parents=True,exist_ok=True)
    if (bout/'complete.json').exists(): return read(bout/'complete.json')
    tr=np.array(spec['train']); te=np.array(spec['test']); tnode,ctdir=roots(data,slot,out)
    before=base_frame(spec); cols=[f'survival_{j}' for j in range(12)]
    outputs={n:q.set_index('row_index').loc[te,cols].to_numpy() for n,q in before.groupby('model')}
    chosen={}; allscores=[]; replay={}; cache_errors=[]
    # Build only caches missing for T. CT is consumed read-only from the previous validated experiment.
    frozen={'T':[n.crossfit() for n in tnode.get_children()]+[tnode.crossfit()],
            'CT':[undump(ctdir/'tuning'/str(i)/'frozen_backbone.pkl') for i in range(3)]+[undump(ctdir/'frozen_backbone.pkl')]}
    for bname,original_name in BACKBONES.items():
        scores=[]
        for i,q in enumerate(spec['inner']):
            it=np.array(q['train']); iv=np.array(q['validation']); g=frozen[bname][i]
            cache_errors.append(frozen_check(data,g,it,iv,te))
            _,x=density_bank(data,it,kind,out/'transforms'/('inner'+str(i)))
            bb=undump(g['full_model_path']); off=original.predict_bundle(data,bb,iv)[0]
            for key,lam in zip(CANDIDATES,[None]+LAMBDAS):
                s=off if lam is None else fit_addition(data,it,iv,g,x,lam,bout/'models'/bname/('inner'+str(i))/(key+'.pkl'))
                value=float(concordance_index_ipcw(data.y[it],data.y[iv],1-s[:,-1],tau=data.tau)[0])
                scores.append(dict(inner=i,candidate=key,C=value,status='success',backbone=bname,kind=kind,n_features=0 if lam is None else x.shape[1]))
        allscores.extend(scores)
        g=frozen[bname][-1]; cache_errors.append(frozen_check(data,g,tr,te,te))
        bb=undump(g['full_model_path']); replay[bname]=float(np.max(np.abs(original.predict_bundle(data,bb,te)[0]-outputs[original_name])))
        assert replay[bname]<1e-9
        _,x=density_bank(data,tr,kind,out/'transforms/outer')
        root_surv={'off':outputs[original_name]}
        # Save all three registered full-training additions, so later audits do not need any refit.
        for key,lam in zip(CANDIDATES[1:],LAMBDAS):
            root_surv[key]=fit_addition(data,tr,te,g,x,lam,bout/'models'/bname/'outer'/(key+'.pkl'))
        for suffix,ids in [('',CANDIDATES),('_ON',CANDIDATES[1:])]:
            n=bname+'_'+kind+suffix; ch=coarse.prior.candidate_summary(scores,ids); chosen[n]=ch
            outputs[n]=root_surv[ch['candidate']]
    pd.DataFrame(allscores).to_parquet(bout/'inner_scores.parquet',index=False)
    write(bout/'selected_candidates.json',chosen)
    pred=coarse.prior.predictions_frame(data,spec,outputs);pred['evaluation']=spec['evaluation'];pred['source_id']=data.sites[pred.row_index]
    pred.to_parquet(bout/'predictions.parquet',index=False)
    import resource
    receipt=dict(UTC=original.now(),slot=slot,kind=kind,status='complete',seconds=time.monotonic()-started,
        baseline_replay_errors=replay,maximum_frozen_cache_replay_error=max(cache_errors),pid=os.getpid(),CPU=sorted(os.sched_getaffinity(0)),
        library_threads=threadpool_info(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        registration_sha256=sha(ROOT/'protocol/registration.json'))
    write(bout/'complete.json',receipt)
    return receipt

def verify_registration():
    r=read(ROOT/'protocol/registration.json'); assert sha(ROOT/'PLAN.md')==r['plan_sha256']
    for group in ['source_files','inherited_source_files','input_files']:
        for p,h in r[group].items(): assert sha(p)==h, p

def worker(data,kind,queue,result,core):
    os.sched_setaffinity(0,{core});ctypes.CDLL(None).prctl(41,1,0,0,0)
    assert all(v['num_threads']==1 for v in threadpool_info())
    for slot in iter(queue.get,None):
        try: result.put(dict(ok=True,result=fit_outer(data,slot,kind)))
        except Exception:
            failure=dict(slot=slot,kind=kind,traceback=traceback.format_exc(),UTC=original.now())
            write(ROOT/'logs'/f'failure_{kind}_{slot}_{time.time_ns()}.json',failure)
            result.put(dict(ok=False,result=failure))

def comparisons():
    pairs=[]
    for b,ref in BACKBONES.items():
        for k in KINDS:
            for s in ['', '_ON']:
                n=b+'_'+k+s;pairs.append((n,ref))
                if b=='CT':pairs.append((n,'P0'))
    return pairs

def aggregate(data,kind):
    pred=pd.concat([pd.read_parquet(ROOT/'folds'/original.folder(s)/kind/'predictions.parquet') for s in data.splits],ignore_index=True)
    dest=ROOT/'results'/kind;dest.mkdir(parents=True,exist_ok=True);pred.to_parquet(dest/'OOF_predictions.parquet',index=False)
    metrics.comparisons=comparisons
    for ev in ['development','source']:metrics.aggregate(data,pred[pred.evaluation==ev],dest/ev,grouped=ev=='source')

def run():
    os.sched_setaffinity(0,{56});ctypes.CDLL(None).prctl(41,1,0,0,0)
    assert read(ROOT/'results/preflight.json')['status']=='passed'
    assert shutil.disk_usage(ROOT).free>50*1024**3
    assert psutil.virtual_memory().available>24*1024**3
    verify_registration();data=load_data();ctx=mp.get_context('fork')
    for kind in KINDS:
        jobs=[i for i,s in enumerate(data.splits) if not (ROOT/'folds'/original.folder(s)/kind/'complete.json').exists()]
        queue=ctx.Queue();result=ctx.Queue();workers=[]
        for core in range(48,56):
            p=ctx.Process(target=worker,args=(data,kind,queue,result,core));p.start();workers.append(p)
        write(ROOT/'provenance'/('runtime_'+kind+'.json'),dict(UTC=original.now(),pid=os.getpid(),create_time=psutil.Process().create_time(),
            workers=[dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),CPU=48+i) for i,p in enumerate(workers)]))
        for i in jobs:queue.put(i)
        for p in workers:queue.put(None)
        failures=[];completed=30-len(jobs)
        for _ in jobs:
            v=result.get()
            if v['ok']:completed+=1
            else:failures.append(v['result'])
            write(ROOT/'results'/('progress_'+kind+'.json'),dict(UTC=original.now(),completed=completed,total=30,failures=failures))
            print(json.dumps(dict(kind=kind,completed=completed,slot=v['result']['slot'],ok=v['ok'])),flush=True)
        for p in workers:p.join();assert p.exitcode==0
        if failures:raise RuntimeError(json.dumps(failures))
        aggregate(data,kind)
        print((ROOT/'results'/kind/'development/performance.tsv').read_text(),flush=True)
    verify_registration()
    write(ROOT/'results/execution_complete.json',dict(UTC=original.now(),status='complete',outer_folds_per_batch=30,batches=KINDS))

if __name__=='__main__':
    action=sys.argv[1] if len(sys.argv)>1 else 'run'
    if action=='register':register()
    elif action=='run':run()
    else:raise ValueError(action)
