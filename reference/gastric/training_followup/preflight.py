"""Leakage, replay, cache provenance and numerical checks before external scoring."""
import followup as f
from followup import np, ROOT, e


def numerical(d,ctx,c):
    s,b,eta = ctx.fit(c)
    m = b['model']
    obj = e.CoxObjective(b['training_features'],d.y[ctx.tr],m.penalty_,m.lam,b['offset_train'])
    grad = float(np.max(abs(obj(m.coef_)[1])))
    assert grad <= 2e-5
    direct = e.metrics.direct_survival(eta[ctx.tr],eta[ctx.rows],d.y[ctx.tr],d.grid)
    assert np.max(abs(direct-s)) < 1e-9
    replay = e.original.predict_bundle(d,b,ctx.rows)[0]
    assert np.max(abs(replay-s)) < 1e-9
    return s,b,dict(gradient=grad,Breslow_error=float(np.max(abs(direct-s))),replay_error=float(np.max(abs(replay-s))))


def main():
    f.pin(48); f.verify(); d=e.load_data(); checks=[]
    for slot in [0,25]:
        spec=d.splits[slot]; name=e.original.folder(spec); saved=f.baseline_frame(spec)
        for kind in ['T','CT']:
            key=f.read(e.AREA/'folds'/('A' if kind=='T' else 'B')/name/'selected_candidates.json')[f.ANCHORS[kind]]['candidate']
            ctx=f.context(d,slot,kind,output=ROOT/'preflight'/name/kind/'historical')
            s,b,nums=numerical(d,ctx,f.CONFIGS[key])
            target=saved[saved.model==f.ANCHORS[kind]].set_index('row_index').loc[spec['test'],[f'survival_{j}' for j in range(12)]].to_numpy()
            assert np.max(abs(s-target)) < 1e-9
            checks.append(dict(test='historical_replay',slot=slot,kind=kind,**nums))
            # A genuinely new fit, not a memoized prediction, is recomputed after
            # changing every outer held-out outcome.
            key=f.NEW[kind][-1]; c=f.CONFIGS[key]
            a=f.context(d,slot,kind,output=ROOT/'preflight'/name/kind/'new',use_previous=False)
            s1,b1,nums=numerical(d,a,c)
            orig=d.y.copy(); d.y['time'][spec['test']]*=1.71; d.y['event'][spec['test']]=~d.y['event'][spec['test']]
            bctx=f.context(d,slot,kind,output=ROOT/'preflight'/name/kind/'perturbed',use_previous=False)
            s2,b2,_=numerical(d,bctx,c)
            d.y[:]=orig
            assert np.array_equal(b1['model'].coef_,b2['model'].coef_) and np.array_equal(s1,s2)
            checks.append(dict(test='heldout_outcome_invariance_fresh_fit',slot=slot,kind=kind,**nums))
            if kind=='CT':
                a.ensure_clinical()
                for q in a.cross:
                    assert set(q['train']).isdisjoint(q['validation'])
                    assert set(q['train'])|set(q['validation']) == set(a.tr)
                g=f.undump(a.output/'generators'/(b1['features']['generators'][0]+'.pkl'))
                for q in g['cross']:
                    assert set(q['training_rows']).isdisjoint(q['validation_rows'])
                    assert set(q['training_rows']).isdisjoint(spec['test'])
                generator=f.undump(g['full_model_path'])
                p=generator['model'].lam*generator['model'].penalty_
                assert np.allclose(p[:36],.001) and np.allclose(p[36:],.04)
            else:
                st,x=e.nf.fit_bank(d,a.tr,'area')
                saved_st=f.undump(a.output/'transforms/area.pkl')
                assert np.array_equal(st['ids'],saved_st['ids'])
                assert np.max(abs(x-e.nf.transform(d,saved_st,np.arange(len(d.y))))) < 1e-10
                checks.append(dict(test='training_only_area_transform_refit',slot=slot,kind=kind))
        print('PREFLIGHT',slot,flush=True)
    for kind in ['T','CT']:
        # Deterministic averaging has no access to patient outcomes or outer scores.
        rows=[dict(candidate=k,inner=i,C=.6+((j+i)%3)*.001,status='success') for j,k in enumerate(f.POOLS[kind]) for i in range(3)]
        pp=f.policies(rows,kind)
        assert all(abs(sum(q['weights'].values())-1)<1e-12 for q in pp.values())
        assert len(pp['B_TOP2']['weights'])==2
    f.write(ROOT/'results/preflight.json',dict(status='passed',checks=checks,UTC=e.original.now()))
    f.write(ROOT/'protocol/code_freeze.json',dict(UTC=e.original.now(),sources={str(ROOT/n):f.sha(ROOT/n) for n in ['followup.py','preflight.py']}))
    print('PREFLIGHT PASSED',flush=True)


if __name__=='__main__':
    main()
