"""Additional independent check: every reported new outer survival curve is replayed."""
import peak_experiment as e
from peak_experiment import np,pd,Path,ROOT
import os

def main():
    os.sched_setaffinity(0,{56});d=e.load_data();maximum=0.;checked=0;calibration_error=0.
    for spec in d.splits:
        name=e.original.folder(spec);out=ROOT/'folds'/name;te=np.asarray(spec['test']);tr=np.asarray(spec['train']);old=e.old_outputs(d,spec)
        selection={b:e.read(out/b/'selected_candidates.json') for b in ['A','B']}
        frames={b:pd.read_parquet(out/b/'predictions.parquet') for b in ['A','B']};expected={}
        for kind in ['T','CT']:
            ref=e.reference_survival(d,spec,kind)[te];peak=old[e.PEAK[kind]];bag=e.undump(out/'peaks'/kind/'ensemble/average.pkl')['survival'][te]
            expected[kind+'_BAG']=bag
            for label,ss in [('BLEND',peak),('BAG_BLEND',bag)]:
                w=float(selection['A'][kind+'_'+label]['candidate']);expected[kind+'_'+label]=w*ss+(1-w)*ref
            if kind=='T':
                cal={'off':peak}
                for ck in ['intercept','slope']:
                    q=e.undump(out/'A/calibration/outer'/(ck+'.pkl'));assert np.array_equal(q['training_rows'],tr) and q['slope']>=.01-1e-10
                    ss=e.metrics.direct_survival(q['training_eta'],q['eta'][te],d.y[tr],d.grid)
                    error=float(np.max(abs(ss-q['survival'][te])));assert error<1e-9;calibration_error=max(calibration_error,error)
                    cal[ck]=ss;expected['T_CAL_'+ck.upper()]=ss
                expected['T_CAL_SELECT']=cal[selection['A']['T_CAL_SELECT']['candidate']]
            for dk in ['GROUP','FAMILY']:
                g=e.undump(out/'peaks'/kind/'frozen_peak.pkl');st=e.undump(out/'density_transforms/outer'/(dk+'.pkl'));x=e.density.density_transform(d,st)
                for suffix in ['','_ON']:
                    nn=kind+'_PEAK_'+dk+suffix;choice=selection['B'][nn]['candidate']
                    if choice=='off':ss=peak
                    else:
                        b=e.undump(out/'B/density'/kind/dk/'outer'/(choice+'.pkl'));eta=b['model'].predict(x)+g['all']
                        ss=e.metrics.direct_survival(eta[tr],eta[te],d.y[tr],d.grid)
                    expected[nn]=ss
        for suffix in ['','_ON']:
            nn='CT_WEAK_LOCAL'+suffix;choice=selection['B'][nn]['candidate']
            if choice=='off':ss=old[e.PEAK['CT']]
            else:
                b=e.undump(out/'peaks/CT/models'/(choice+'.pkl'));ss,eta=e.original.predict_bundle(d,b,te)
                assert np.max(abs(ss-e.metrics.direct_survival(b['training_eta'],eta,d.y[tr],d.grid)))<1e-9
                g=e.undump(Path(b['context'])/'generators'/(b['features']['generators'][0]+'.pkl'));gb=e.undump(g['full_model_path'])
                penalty=gb['model'].penalty_*gb['model'].lam;ng=len(gb['features']['keeps'][0]);lp=gb['configuration']['rho']*.003
                assert np.allclose(penalty[:ng],.003) and np.allclose(penalty[ng:],lp) and any(abs(lp-v)<1e-12 for v in e.LOCAL_ABS)
            expected[nn]=ss
        actual=set()
        for batch,frame in frames.items():
            for nn,q in frame.groupby('model'):
                if nn in e.BASE_NAMES:continue
                ss=q.set_index('row_index').loc[te,[f'survival_{j}' for j in range(12)]].to_numpy()
                error=float(np.max(abs(ss-expected[nn])));assert error<1e-9,(name,nn,error)
                maximum=max(maximum,error);checked+=1;actual.add(nn)
        assert actual==set(expected)
    e.write(ROOT/'results/prediction_replay_audit.json',dict(status='passed',UTC=e.original.now(),new_outer_model_predictions=checked,
        maximum_error=maximum,maximum_calibration_Breslow_error=calibration_error,all_registered_procedures_replayed=True))
    print('ALL NEW OUTER PREDICTIONS REPLAYED',checked,maximum,flush=True)

if __name__=='__main__':main()
