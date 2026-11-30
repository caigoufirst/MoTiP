"""Meaningful replay, duplicated-patient separation and heldout-invariance checks."""
import peak_experiment as e
from peak_experiment import np,os,Path,ROOT
import time

def main():
    os.sched_setaffinity(0,{48});d=e.load_data();out=ROOT/'smoke';checks=[];started=time.monotonic()
    for slot in [0,25]:
        spec=d.splits[slot];nodes=e.roots(d,slot);saved=e.old_outputs(d,spec)
        for kind,node in nodes.items():
            c=e.area.CONFIGS[node.select()];ctx=e.DiskContext(d,node.ctx.tr,node.ctx.rows,node.ctx.seed,
                prepared=node.ctx.prepared,output=out/str(slot)/kind,grouped=node.ctx.grouped,clinical=False)
            t=time.monotonic();s,b,eta=ctx.fit(c);err=float(np.max(abs(s-saved[e.PEAK[kind]])));assert err<1e-9
            assert np.max(abs(e.original.predict_bundle(d,b,ctx.rows)[0]-s))<1e-9
            checks.append(dict(test='historical_peak_replay',slot=slot,kind=kind,error=err,seconds=time.monotonic()-t))
            if slot==0:
                oldy=d.y.copy();d.y['time'][ctx.rows]*=1.13;d.y['event'][ctx.rows]=~d.y['event'][ctx.rows]
                altered=e.DiskContext(d,ctx.tr,ctx.rows,ctx.seed,prepared=ctx.prepared,output=out/'perturbed'/kind,clinical=False)
                s2,_,_=altered.fit(c);assert np.max(abs(s2-s))<1e-12;d.y[:]=oldy
                checks.append(dict(test='heldout_outcome_invariance',kind=kind,error=float(np.max(abs(s2-s)))))
                rng=np.random.default_rng(20261004);tr=rng.choice(ctx.tr,size=len(ctx.tr),replace=True)
                bs=e.BootstrapContext(d,tr,ctx.rows,ctx.seed+400003,output=out/'bootstrap'/kind,clinical=False)
                t=time.monotonic();z,bb,be=bs.fit(c);assert len(np.unique(tr))<len(tr)
                er=float(np.max(abs(e.original.predict_bundle(d,bb,ctx.rows)[0]-z)));assert er<1e-9
                if kind=='CT':
                    bs.ensure_clinical();seen=[]
                    for q in bs.cross:
                        assert set(q['train']).isdisjoint(q['validation']);assert sorted(np.r_[q['train'],q['validation']])==sorted(tr)
                        seen.extend(q['validation_positions'])
                    assert sorted(seen)==list(range(len(tr)))
                    g=e.undump(bs.output/'generators'/(bb['features']['generators'][0]+'.pkl'));assert np.isfinite(g['train']).all()
                    for q in g['cross']:
                        assert set(q['training_rows']).isdisjoint(q['validation_rows'])
                        cb=e.undump(q['model_path']);_,ce=e.original.predict_bundle(d,cb,q['validation_rows'])
                        assert np.max(abs(e.offset_values(cb,ce,d.tau)-g['train'][q['validation_positions']]))<1e-9
                checks.append(dict(test='bootstrap_full_refit_replay_and_patient_grouping',kind=kind,error=er,unique_patients=len(set(tr)),seconds=time.monotonic()-t))
        if slot==0:
            node=nodes['T'];g=node.crossfit();e.density.frozen_check(d,g,node.ctx.tr,node.ctx.rows,node.ctx.rows)
            for ck in ['intercept','slope']:
                cs=e.calibrated(d,node.ctx.tr,g,ck,out/'calibration'/(ck+'.pkl'));obj=e.undump(out/'calibration'/(ck+'.pkl'))
                direct=e.metrics.direct_survival(obj['training_eta'],obj['eta'],d.y[node.ctx.tr],d.grid)
                assert np.max(abs(cs-direct))<1e-10
                raw=g['all'][node.ctx.rows];cal=obj['eta'][node.ctx.rows];assert np.array_equal(np.argsort(raw),np.argsort(cal))
                checks.append(dict(test='calibration_Breslow_and_ranking',kind=ck,error=float(np.max(abs(cs-direct))),slope=obj['slope']))
            for dk in ['GROUP','FAMILY']:
                st,x=e.density.density_bank(d,node.ctx.tr,dk,out/'density');assert np.max(abs(x-e.density.density_transform(d,st)))<1e-10
                ss=e.density.fit_addition(d,node.ctx.tr,node.ctx.rows,g,x,1.,out/'density'/(dk+'_model.pkl'))
                assert np.isfinite(ss).all()
            node=nodes['CT'];ctx=e.DiskContext(d,node.ctx.tr,node.ctx.rows,node.ctx.seed,prepared=node.ctx.prepared,output=out/'weak',clinical=False)
            c=e.WEAK_CONFIGS[-1];ss,b,_=ctx.fit(c);gb=e.undump(e.undump(Path(b['context'])/'generators'/(b['features']['generators'][0]+'.pkl'))['full_model_path'])
            p=gb['model'].penalty_*gb['model'].lam
            assert np.allclose(p[:36],.003) and np.allclose(p[36:],.04)
            assert np.max(abs(ss-e.original.predict_bundle(d,b,node.ctx.rows)[0]))<1e-9
            checks.append(dict(test='weak_global_absolute_local_penalties',global_penalty=float(p[0]),local_penalty=float(p[-1])))
    for s in d.splits:
        for t,v in [(s['train'],s['test'])]+[(q['train'],q['validation']) for q in s['inner']]:
            assert set(t).isdisjoint(v)
            if s['evaluation']=='source':assert set(d.sites[t]).isdisjoint(d.sites[v])
    e.write(ROOT/'results/preflight.json',dict(status='passed',UTC=e.original.now(),checks=checks,seconds=time.monotonic()-started,
        split_isolation=True,bootstrap_copies_grouped=True,source_exclusion=True))
    print('PREFLIGHT PASSED',time.monotonic()-started,flush=True)

if __name__=='__main__':main()
