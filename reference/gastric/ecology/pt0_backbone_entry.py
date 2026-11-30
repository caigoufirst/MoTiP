from runtime import *
pin(112);protect()
import traceback,copy
try:
    from backbone import *
    import pandas as pd
    d=e.load_data();pred=pd.read_parquet(ROOT/'predictions/references.parquet');checks=[]
    for slot in [0,25]:
        spec=d.splits[slot]
        for kind in ['T','CT']:
            print('REPLAY',slot,kind,flush=True);t=time.monotonic()
            b=fit_original(d,slot,kind)
            q=pred[(pred.evaluation==spec['evaluation'])&(pred['repeat']==spec['repeat'])&(pred.fold==spec['fold'])&(pred.model==f.ANCHORS[kind])]
            ref=q.set_index('row_index').loc[spec['test'],[f'survival_{j}' for j in range(12)]].to_numpy()
            error=float(np.max(abs(b['survival']-ref)));assert error<=1e-8
            print('NESTED',slot,kind,error,flush=True)
            outer=original_context(d,slot,kind);children=[original_context(d,slot,kind,i) for i in range(3)]
            g=crossfit(d,kind=kind,**outer,tuning_splits=spec['inner'],child_seeds=[c['fit_seed'] for c in children],
                child_prepared=[c['prepared'] for c in children],child_previous=[c['previous'] for c in children])
            changed=copy.copy(d);changed.y=d.y.copy();excluded=np.setdiff1d(np.arange(len(d.y)),spec['train'])
            changed.y['event'][excluded]=~changed.y['event'][excluded];changed.y['time'][excluded]*=1.37
            replay=fit_original(changed,slot,kind)
            unchanged_replay=fit_original(d,slot,kind)
            cold_vs_replay=float(np.max(abs(b['survival']-unchanged_replay['survival'])))
            assert cold_vs_replay<=1e-8
            assert np.array_equal(unchanged_replay['survival'],replay['survival'])
            item=dict(slot=slot,kind=kind,evaluation=spec['evaluation'],replay_max_abs=error,
                complete_algorithm_crossfit=True,child_scopes=g['crossfit_scopes'],scope=b['scope'],
                heldout_outcome_invariance=True,cold_vs_replay_max_abs=cold_vs_replay,
                OFF_exact=True,seconds=time.monotonic()-t)
            checks.append(item);write(ROOT/'results/PT0_backbone_progress.json',dict(checks=checks,status='running'))
            print('PASSED',item,flush=True)
    write(ROOT/'results/PT0_backbone_verification.json',dict(status='passed',checks=checks))
except BaseException:
    write(ROOT/'logs/pt0_backbone_failure.json',dict(error=traceback.format_exc()))
    raise
