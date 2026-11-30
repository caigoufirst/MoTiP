"""Reconstruct both latest reference peaks from their existing fitted layers."""
import followup as f
from followup import np,e,ROOT
import sys
sys.path.insert(0,str(f.CONTEXT))
import context_features as cf


def main():
    f.pin(50); d=e.load_data()
    manifest=f.read(f.CONTEXT/'inputs/asset_manifest.json')
    assert manifest['patients']==d.patients.index.tolist()
    d.context={'r500':{name:np.load(f.CONTEXT/'inputs'/('r500_'+name+'.npy'),mmap_mode='r') for name in ['count_high','count_valid','D']}}
    d.context_totals={'r500':{name:np.asarray(d.context['r500'][name]@d.coarse_rootmat) for name in ['count_high','count_valid']}}
    rows=np.arange(len(d.y)); records=[]
    for spec in d.splits:
        name=e.original.folder(spec); here=f.CONTEXT/'folds'/name; te=np.asarray(spec['test']); tr=np.asarray(spec['train'])
        saved=f.baseline_frame(spec)
        for kind in ['T','CT']:
            current=f.undump(here/'backbones'/kind/'current_fit.pkl')
            b=f.undump(current['model_path']); assert np.array_equal(b['training_rows'],tr)
            if 'density_state' in current:
                g=f.undump(current['offset_path']); raw=f.undump(g['full_model_path'])
                _,eta=e.original.predict_bundle(d,raw,rows); z=e.offset_values(raw,eta,d.tau)
                assert np.max(abs(z-g['all']))<1e-9
                st=f.undump(current['density_state']); x=e.density.density_transform(d,st)
                assert np.array_equal(st['training_rows'],tr)
                eta=b['model'].predict(x)+z; surv=e.survival(b['baseline'],eta,d.grid)
            else:
                surv,eta=e.original.predict_bundle(d,b,rows)
            assert np.max(abs(surv-current['survival']))<1e-9
            if kind=='T':
                z=e.offset_values(b,eta,d.tau)
                choice=f.read(here/'A/selected_candidates.json')['T_A_D500']['candidate']
                if choice!='off':
                    st=f.undump(here/'transforms/outer/D_r500.pkl')
                    assert np.array_equal(st['state']['training_rows'],tr)
                    eligible=np.flatnonzero((d.coarse[tr]>0).sum(0)>=max(10,int(np.ceil(.1*len(tr)))))
                    assert np.array_equal(st['state']['ids'],eligible)
                    x=cf.transform(d,st['state']); assert np.max(abs(x-st['scores']))<1e-10
                    b=f.undump(here/'additions/T/outer'/(choice+'.pkl'))
                    assert np.array_equal(b['training_rows'],tr) and np.max(abs(b['offset_all']-z))<1e-9
                    eta=b['model'].predict(x)+z; surv=e.survival(b['baseline'],eta,d.grid)
            model=f.LATEST[kind]
            ref=saved[saved.model==model].set_index('row_index').loc[te,[f'survival_{j}' for j in range(12)]].to_numpy()
            err=float(np.max(abs(surv[te]-ref))); assert err<1e-9
            records.append(dict(fold=name,model=model,error=err))
        print('LATEST REPLAY',name,flush=True)
    f.write(ROOT/'results/latest_replay.json',dict(status='passed',records=records,maximum_error=max(q['error'] for q in records),
        context_features_reconstructed_from_frozen_r500_arrays=True,historical_files_written=False))


if __name__=='__main__':
    main()
