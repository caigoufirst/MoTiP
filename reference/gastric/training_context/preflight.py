"""Outcome-independent engineering checks before unlocking the registered experiment."""
from common import *
import copy, importlib.util, gc
import backbones as bb
import context_features as cf

def load_runner():
    spec=importlib.util.spec_from_file_location('context_runner',ROOT/'experiment.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
    pin(56);verify_registration();start=time.monotonic();d=cf.attach(data());runner=load_runner();runner.lock_candidates()
    checks={};cols=[f'survival_{j}' for j in range(12)];err=0.
    for slot,spec in enumerate(d.splits):
        f=runner.reference_frame(spec)
        for kind in ['T','CT']:
            fit=bb.root(d,slot,kind).fit();old=f[f.model==PEAK[kind]].set_index('row_index').loc[spec['test'],cols].to_numpy()
            error=float(np.max(abs(fit['survival'][spec['test']]-old)));assert error<1e-9;err=max(err,error)
        print('outer replay',slot,'passed',flush=True);gc.collect()
    checks['current_peak_outer_replays']=60;checks['max_peak_replay_error']=err
    spec=d.splits[0];tr=np.asarray(spec['train']);te=np.asarray(spec['test'])
    banks=cf.Banks(d,tr,ROOT/'preflight/transforms');dimensions={}
    for block,rank,adaptive in [('P500',0,False),('D500',0,False),('P1000',0,False),('',12,False),('PD500',6,True)]:
        x,pen,refs=banks.design(block,rank,adaptive);dimensions[str((block,rank,adaptive))]=x.shape[1]
        assert np.isfinite(x).all() and np.all((pen>=1)&(pen<=5))
        xr=np.column_stack([cf.transform(d,undump(r['path'])['state'])[:,r['columns']] for r in refs])
        assert np.max(abs(x-xr))<1e-12
    checks['feature_dimensions']=dimensions
    # Fitting the priors/scaler/PCA must ignore held-out feature values.
    held=copy.copy(d);held.coarse=d.coarse.copy();held.coarse[te]=0
    held.area_counts=np.asarray(d.area_counts).copy();held.area_counts[te]=0
    for kind in ['P','D','CLR']:
        st=cf.initial_state(d,tr,kind);alt=cf.initial_state(held,tr,kind)
        for k in st:
            if isinstance(st[k],np.ndarray):assert np.array_equal(st[k],alt[k]),k
            else:assert st[k]==alt[k]
        a=cf.raw(d,st);a2=a.copy();a2[te]=np.arange(a.shape[1])[None,:]*13
        groups=np.zeros(a.shape[1],int) if kind=='CLR' else np.r_[d.coarse_gg[st['ids']],np.tile(d.root_gg,3)]
        s1,x1=cf.pca(a,tr,groups,12 if kind=='CLR' else 2,copy.deepcopy(st))
        s2,x2=cf.pca(a2,tr,groups,12 if kind=='CLR' else 2,copy.deepcopy(st))
        assert np.array_equal(s1['positions'],s2['positions']) and np.array_equal(s1['mean'],s2['mean'])
        assert np.array_equal(s1['scale'],s2['scale']) and np.array_equal(x1[tr],x2[tr])
        for u,v in zip(s1['blocks'],s2['blocks']):assert np.array_equal(u['loadings'],v['loadings'])
    checks['heldout_feature_fit_invariance']=True
    del held,a,a2,x1,x2;gc.collect()
    perturbed=copy.copy(d);perturbed.y=d.y.copy();perturbed.y['event'][te]=~d.y['event'][te]
    perturbed.y['time'][te]=d.y['time'][te][::-1]+17
    # A fresh clinical+tissue fit (no model/clinical/generator cache reuse).
    # The same assertion for the full selections follows from the nested membership audit.
    fresh=[]
    for label,dd in [('original',d),('heldout_changed',perturbed)]:
        ctx=bb.ReadContext(dd,tr,te,20261119,output=ROOT/'preflight/outcome_invariance'/label,clinical=False)
        s,b,eta=ctx.fit(e.WEAK_CONFIGS[0]);fresh.append((s,b,eta))
    assert np.array_equal(fresh[0][0],fresh[1][0]) and np.array_equal(fresh[0][2],fresh[1][2])
    checks['heldout_outcome_fresh_clinical_tissue_fit_invariance']=True
    cross=[]
    for kind in ['T','CT']:
        node=bb.root(d,0,kind).kids()[0];g=node.frozen();bb.verify_frozen(g,te);cross.append(kind)
        b=cf.Banks(d,node.tr,ROOT/'preflight'/kind/'transforms')
        key=runner.FAMILIES['A']['A_PD500'][1]
        paths=[ROOT/'preflight'/kind/(tag+'.pkl') for tag in ['original','heldout_changed']]
        sa=runner.fit_add(d,node.tr,node.rows,g,b,key,paths[0])
        sb=runner.fit_add(perturbed,node.tr,node.rows,g,b,key,paths[1]);assert np.array_equal(sa,sb)
        model=undump(paths[0]);direct=e.metrics.direct_survival(model['training_eta'],model['all_eta'][node.rows],d.y[node.tr],d.grid)
        assert np.max(abs(direct-sa))<1e-10
    checks['whole_algorithm_crossfit_checked']=cross;checks['new_block_heldout_outcome_invariance']=True
    checks['direct_Breslow_replay']=True
    manifest=read(ROOT/'inputs/asset_manifest.json')
    checks['patients']=len(d.y);checks['events']=int(d.y['event'].sum())
    verify_registration();write(ROOT/'results/preflight.json',dict(status='passed',UTC=e.original.now(),seconds=time.monotonic()-start,checks=checks))
    print('PREFLIGHT PASSED',checks,flush=True)

if __name__=='__main__':main()
