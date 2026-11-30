"""Read-only recursive replay independent of the candidate-fitting cache adapter."""
import followup as f
from followup import np,pd,e,ROOT
import multiprocessing as mp
DATA=None


class Replay:
    def __init__(self,d,spec):
        self.d=d; self.tr=set(spec['train']); self.te=set(spec['test'])
        self.bundles={}; self.banks={}; self.gens={}; self.clinical={}
        self.maximum_gradient=0.; self.maximum_survival=0.; self.maximum_replay=0.
    def check_members(self,tr,va=None):
        tr=set(tr)
        assert tr <= self.tr and tr.isdisjoint(self.te)
        if va is not None:
            assert tr.isdisjoint(va)
    def bank(self,path,tr):
        path=str(path)
        if path not in self.banks:
            st=f.undump(path); assert np.array_equal(st['training_rows'],tr)
            self.check_members(tr)
            self.banks[path]=e.nf.transform(self.d,st,np.arange(len(self.d.y)))
        return self.banks[path]
    def clinic(self,path,tr):
        path=str(path)
        if path in self.clinical:
            return self.clinical[path]
        c=f.undump(path); base=c['base']; assert np.array_equal(base['training_rows'],tr)
        self.check_members(tr); d=self.d
        z=e.offset_values(base,e.coarse.clinical_eta(d,base,np.arange(len(d.y))),d.tau)
        pos={int(v):i for i,v in enumerate(tr)}; zz=np.full(len(tr),np.nan); seen=[]
        for q in c['cross']:
            a,b=q['train'],q['validation']; self.check_members(a,b)
            assert set(a)|set(b)==set(tr)
            if 'model' in q:
                cb=q['model']
            else:
                model_path=f.Path(q['model_file'])
                if not model_path.is_absolute():
                    model_path=f.Path(c['prepared'])/model_path
                cb=f.undump(model_path)
            if 'training_rows' in cb:
                assert np.array_equal(cb['training_rows'],a)
            zz[[pos[int(r)] for r in b]]=e.offset_values(cb,e.coarse.clinical_eta(d,cb,b),d.tau)
            seen.extend(b)
        assert sorted(seen)==sorted(tr) and np.max(abs(zz-c['offset']))<1e-9
        self.clinical[path]=(c,z)
        return c,z
    def generator(self,path,tr):
        path=str(path)
        if path in self.gens:
            return self.gens[path]
        g=f.undump(path); d=self.d
        _,eta,b=self.bundle(g['full_model_path'])
        assert np.array_equal(b['training_rows'],tr)
        allz=e.offset_values(b,eta,d.tau)
        pos={int(v):i for i,v in enumerate(tr)}; zz=np.full(len(tr),np.nan); seen=[]
        for q in g['cross']:
            a,v=q['training_rows'],q['validation_rows']; self.check_members(a,v)
            assert set(a)|set(v)==set(tr)
            _,ce,cb=self.bundle(q['model_path']); assert np.array_equal(cb['training_rows'],a)
            zz[[pos[int(r)] for r in v]]=e.offset_values(cb,ce[v],d.tau)
            seen.extend(v)
        assert sorted(seen)==sorted(tr)
        assert np.max(abs(zz-g['train']))<1e-9 and np.max(abs(allz-g['all']))<1e-9
        assert abs(zz.mean()-g['mean'])<1e-10 and abs(zz.std()-g['scale'])<1e-10
        self.gens[path]=(g,allz,zz)
        return g,allz,zz
    def bundle(self,path):
        path=str(path)
        if path in self.bundles:
            return self.bundles[path]
        b=f.undump(path); d=self.d; tr=b['training_rows']; c=b['configuration']
        self.check_members(tr); assert np.array_equal(b['training_y'],d.y[tr])
        here=f.Path(b['context']); feat=b['features']; off=0.; offtrain=None
        if c['scope']=='P0':
            clinical,off=self.clinic(here/'clinical.pkl',tr); offtrain=clinical['offset']
        if 'generators' in feat:
            xs=[]; xts=[]
            for key in feat['generators']:
                g,allz,zz=self.generator(here/'generators'/(key+'.pkl'),tr)
                xs.append((allz-g['mean'])/g['scale']); xts.append((zz-g['mean'])/g['scale'])
            x=np.column_stack(xs); xt=np.column_stack(xts)
            assert 'residualization' not in feat
        else:
            x=np.column_stack([self.bank(here/'transforms'/(n+'.pkl'),tr)[:,keep] for n,keep in zip(feat['banks'],feat['keeps'])])
            xt=x[tr]
        assert np.max(abs(xt-b['training_features']))<1e-9
        assert (offtrain is None and b['offset_train'] is None) or np.max(abs(offtrain-b['offset_train']))<1e-9
        m=b['model']; grad=float(np.max(abs(e.CoxObjective(xt,d.y[tr],m.penalty_,m.lam,offtrain)(m.coef_)[1])))
        assert grad<=2e-5
        if c.get('generator_variant')=='area_local':
            assert c['scope']=='P0'
        if c.get('variant')=='area_local':
            pen=m.lam*m.penalty_
            assert np.allclose(pen[:36],c['lam']) and np.allclose(pen[36:],c['lam']*c['rho'])
        eta=m.predict(x)+off
        assert np.max(abs(eta[tr]-b['training_eta']))<1e-9
        surv=e.survival(b['baseline'],eta,d.grid)
        direct=e.metrics.direct_survival(eta[tr],eta,d.y[tr],d.grid)
        err=float(np.max(abs(surv-direct))); assert err<1e-9
        self.maximum_gradient=max(self.maximum_gradient,grad); self.maximum_survival=max(self.maximum_survival,err)
        self.bundles[path]=(surv,eta,b)
        return self.bundles[path]


def audit_fold(slot):
    d=DATA; spec=d.splits[slot]; name=e.original.folder(spec); here=ROOT/'folds'/name
    replay=Replay(d,spec); tr=np.asarray(spec['train']); te=np.asarray(spec['test']); score_count=0; predictions=0
    for setting in [0,1,2]:
        seedout=here/('seed'+str(setting))
        if not seedout.exists():
            continue
        complete=[p for p in seedout.glob('*/complete.json') if p.parent.name in ['A','B','C']]
        if not complete:
            continue
        selected={}
        for kind in ['T','CT']:
            scores=pd.read_parquet(seedout/kind/'scores.parquet')
            ss=f.split_specs(d,slot,setting)
            for i,q in enumerate(ss):
                a,v=np.array(q['train']),np.array(q['validation'])
                assert set(a).isdisjoint(v) and set(a)|set(v)==set(tr)
                if spec['evaluation']=='source':
                    assert set(d.sites[a]).isdisjoint(d.sites[v])
                for key in f.POOLS[kind]:
                    path=seedout/kind/('inner'+str(i))/'models'/(key+'.pkl')
                    s,eta,b=replay.bundle(path); assert np.array_equal(b['training_rows'],a)
                    c=e.score(d,a,v,s[v],key,i)
                    orig=scores[(scores.candidate==key)&(scores.inner==i)].iloc[0]
                    for field in ['C','Brier730','IBS']:
                        assert abs(c[field]-orig[field])<1e-10
                    score_count+=1
            selected[kind]=f.policies(scores.to_dict('records'),kind)
        for p in complete:
            out=p.parent; choices=f.read(out/'selected.json')
            pred=pd.read_parquet(out/'predictions.parquet'); cols=[f'survival_{j}' for j in range(12)]
            for model,ch in choices.items():
                kind,label=model.split('_',1)
                assert ch==selected[kind][label]
                s=0
                for key,w in ch['weights'].items():
                    ss,eta,b=replay.bundle(here/'outer'/kind/'models'/(key+'.pkl'))
                    assert np.array_equal(b['training_rows'],tr)
                    s=s+w*ss[te]
                q=pred[pred.model==model].set_index('row_index').loc[te]
                err=float(np.max(abs(q[cols].to_numpy()-s))); assert err<1e-9
                replay.maximum_replay=max(replay.maximum_replay,err); predictions+=1
    result=dict(slot=slot,status='passed',replayed_models=len(replay.bundles),transforms=len(replay.banks),
        clinical_crossfits=len(replay.clinical),tissue_generators=len(replay.gens),inner_scores=score_count,outer_predictions=predictions,
        max_gradient=replay.maximum_gradient,max_Breslow_error=replay.maximum_survival,max_replay_error=replay.maximum_replay)
    f.write(ROOT/'results/audit_folds'/(name+'.json'),result)
    return result


def main():
    global DATA
    f.pin(56); f.verify(); DATA=e.load_data()
    with mp.get_context('fork').Pool(8,initializer=f.worker_init) as pool:
        results=[]
        for q in pool.imap_unordered(audit_fold,range(30)):
            results.append(q); print('AUDIT',q,flush=True)
    f.verify()
    f.write(ROOT/'results/run_audit.json',dict(status='passed',folds=results,
        latest_baselines_unchanged=True,old_directories_read_only=True,heldout_membership_checked=True,
        selection_recomputed=True,source_exclusion_checked=True,formal_adoption=False,strict_validation=False))


if __name__=='__main__':
    main()
