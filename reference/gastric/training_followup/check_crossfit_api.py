"""Exercise the delivered whole-procedure risk crossfit on both tissue tasks."""
import followup as f
from followup import np,e,ROOT
import reuse
import multiprocessing as mp
DATA=None


def check(kind):
    f.pin(48 if kind=='T' else 49)
    d=DATA; spec=d.splits[0]; name=e.original.folder(spec); seed=f.base_seed(0)
    output=ROOT/'handoff/crossfit_check'/kind
    result=reuse.crossfit_node(d,spec['train'],spec['test'],seed+9,kind,'A_SELECT',output,
        tuning_splits=spec['inner'],child_seeds=[seed+i for i in range(3)],
        prepared=e.coarse.COND/'prepared'/name/'outer',
        child_prepared=[e.coarse.COND/'prepared'/name/('inner'+str(i)) for i in range(3)],
        previous=[ROOT/'folds'/name/'outer'/kind],
        child_previous=[[ROOT/'folds'/name/'seed0'/kind/('inner'+str(i))] for i in range(3)])
    seen=[]; maximum=0.; tr=np.asarray(spec['train']); pos={int(r):i for i,r in enumerate(tr)}
    for path in result['crossfit_procedures']:
        q=f.undump(path); a,v=q['training_rows'],q['validation_rows']
        assert set(a).isdisjoint(v) and set(a)|set(v)==set(tr)
        assert (set(a)|set(v)).isdisjoint(spec['test'])
        s=0.
        for key,w in q['selection']['weights'].items():
            b=f.undump(q['model_paths'][key]); assert np.array_equal(b['training_rows'],a)
            s=s+w*e.original.predict_bundle(d,b,v)[0]
        err=float(np.max(abs(s-result['training_survival'][[pos[int(r)] for r in v]])))
        assert err<1e-9; maximum=max(maximum,err); seen.extend(v)
        for inner in q['tuning_splits']:
            assert set(inner['train'])|set(inner['validation'])==set(a)
            assert set(inner['train']).isdisjoint(inner['validation'])
            assert (set(inner['train'])|set(inner['validation'])).isdisjoint(v)
    assert sorted(seen)==sorted(tr) and np.isfinite(result['training_logH730']).all()
    return dict(kind=kind,status='passed',crossfit_patients=len(tr),full_child_reselections=3,replay_error=maximum,
        logH_min=float(result['training_logH730'].min()),logH_max=float(result['training_logH730'].max()))


if __name__=='__main__':
    f.pin(56); DATA=e.load_data()
    with mp.get_context('fork').Pool(2) as pool:
        results=pool.map(check,['T','CT'])
    f.write(ROOT/'handoff/crossfit_check.json',dict(status='passed',checks=results,full_algorithm_child_selection=True,
        scope='r0_f0 for T and CT; the actual future cell fusion is not run'))
    record=f.read(ROOT/'handoff/reuse_check.json'); record['training_crossfit_helper_executed']=True
    record['training_crossfit_validation']=str(ROOT/'handoff/crossfit_check.json')
    f.write(ROOT/'handoff/reuse_check.json',record)
    print(results,flush=True)
