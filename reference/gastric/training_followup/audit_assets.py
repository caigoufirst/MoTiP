"""Read-only audit of the tissue-only lineage; never writes a source directory."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CONTEXT = Path('/data/yixuandai/tissue_context_optimization_20261005')
sys.path.insert(0, '/data/yixuandai/tissue_peak_optimization_20261004')
import peak_experiment as e
np, pd = e.np, e.pd


def main():
    os.sched_setaffinity(0, {48})
    d = e.load_data()
    expected = {'M0_REG_ON': .6300918236, 'M1_AREA_LOCAL_ON': .6664894335,
                'T_PEAK_GROUP': .6311777479456774, 'CT_WEAK_LOCAL_ON': .6691769496250055,
                'T_A_D500': .631757, 'M0_COARSE_ONLY': .6134029724, 'M1_AREA_ON': .6655421782}
    frames = []
    errors = []
    sources = {}
    for spec in d.splits:
        name = e.original.folder(spec)
        tr, te = np.array(spec['train']), np.array(spec['test'])
        assert set(tr).isdisjoint(te)
        if spec['evaluation'] == 'source':
            assert set(d.sites[tr]).isdisjoint(d.sites[te])
        for q in spec['inner']:
            a, b = set(q['train']), set(q['validation'])
            assert a.isdisjoint(b) and a | b == set(tr)
            if spec['evaluation'] == 'source':
                assert set(d.sites[q['train']]).isdisjoint(d.sites[q['validation']])
        paths = [e.ROOT/'folds'/name/'B/predictions.parquet', CONTEXT/'folds'/name/'A/predictions.parquet']
        f = pd.concat([pd.read_parquet(p) for p in paths])
        f = f[f.model.isin(expected)].drop_duplicates(['evaluation','repeat','fold','row_index','model'])
        assert set(f.model) == set(expected)
        cols = [f'survival_{j}' for j in range(12)]
        for model, q in f.groupby('model'):
            q = q.set_index('row_index').loc[te]
            assert np.array_equal(q.event.to_numpy(), d.y['event'][te])
            assert np.array_equal(q.time.to_numpy(), d.y['time'][te])
            w = e.coarse.prior.base.event_weights(d.y[tr], d.y[te], d.tau)
            assert np.array_equal(q.Uno_event_weight.to_numpy(), w)
            bs = e.coarse.prior.base.secondary_rows(d.y[tr], d.y[te], q[cols].to_numpy(), d.grid)
            assert np.max(abs(q[[f'brier_{j}' for j in range(12)]].to_numpy() - np.column_stack([b[2] for b in bs]))) < 1e-12
        for model, mode in [('M0_REG_ON','A'),('M1_AREA_LOCAL_ON','B')]:
            here = e.AREA/'folds'/mode/name
            key = e.read(here/'selected_candidates.json')[model]['candidate']
            path = here/'models'/(key+'.pkl')
            bundle = e.undump(path)
            assert np.array_equal(bundle['training_rows'], tr)
            surv = e.original.predict_bundle(d, bundle, te)[0]
            ref = f[f.model == model].set_index('row_index').loc[te,cols].to_numpy()
            err = float(np.max(abs(surv-ref)))
            assert err < 1e-9
            errors.append(dict(fold=name,model=model,error=err))
            sources[str(path)] = e.sha(path)
        for path in paths:
            sources[str(path)] = e.sha(path)
        frames.append(f)
        print('AUDIT', name, flush=True)
    f = pd.concat(frames, ignore_index=True)
    rows = []
    for (ev, model, repeat), q in f.groupby(['evaluation','model','repeat']):
        q = q.sort_values('row_index')
        assert np.array_equal(q.row_index, np.arange(len(d.y)))
        bs = q[[f'brier_{j}' for j in range(12)]].mean().to_numpy()
        rows.append(dict(evaluation=ev,model=model,repeat=int(repeat),C=e.metrics.slow_c(q),Brier_730=float(bs[-1]),IBS=float(np.trapezoid(bs,d.grid)/(d.grid[-1]-d.grid[0]))))
    r = pd.DataFrame(rows)
    summary = r.groupby(['evaluation','model'])[['C','Brier_730','IBS']].mean().reset_index()
    for model, value in expected.items():
        actual = summary[(summary.evaluation == 'development') & (summary.model == model)].C.item()
        assert abs(actual-value) < (5e-7 if model == 'T_A_D500' else 1e-10)
    summary.to_csv(ROOT/'results/lineage_performance.tsv',sep='\t',index=False)
    r.to_csv(ROOT/'results/lineage_by_repeat.tsv',sep='\t',index=False)
    e.write(ROOT/'results/asset_audit.json',dict(status='passed',patients=len(d.y),events=int(d.y['event'].sum()),folds=len(d.splits),
        replay_errors=errors,source_hashes=sources,metric='730-day Uno C; pooled OOF per repeat, then mean',
        old_directories_read_only=True,cell_data_used=False,formal_adoption=False,strict_validation=False))
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
