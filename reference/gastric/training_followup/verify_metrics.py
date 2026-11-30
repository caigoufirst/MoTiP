"""Independent paired bootstrap checks using the explicit weighted pair loop."""
import followup as f
from followup import np,pd,e,ROOT


def main():
    f.pin(56); d=e.load_data(); checks=[]
    for setting,batch in [(0,'A'),(0,'B'),(1,'C'),(2,'C')]:
        base=ROOT/'results'/('seed'+str(setting))/batch
        pred=pd.read_parquet(base/'OOF_predictions.parquet')
        for ev in ['development','source']:
            sub=pred[pred.evaluation==ev]; rng=np.random.default_rng(20260922)
            if ev=='source':
                groups,index=np.unique(d.sites,return_inverse=True)
                counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000).astype(float)[:,index]
            else:
                counts=rng.multinomial(len(d.y),np.full(len(d.y),1/len(d.y)),size=2000).astype(float)
            boot=np.load(base/ev/'paired_bootstrap.npz'); summary=pd.read_csv(base/ev/'performance.tsv',sep='\t').set_index('model')
            delta=pd.read_csv(base/ev/'paired_deltas.tsv',sep='\t')
            maximum=0.
            for model in sub.model.unique():
                q=sub[sub.model==model]; repetitions=[r.sort_values('row_index') for _,r in q.groupby('repeat')]
                cv=np.mean([e.metrics.slow_c(r) for r in repetitions])
                assert abs(cv-summary.loc[model,'C'])<1e-12
                for draw in [0,1,1999]:
                    direct=np.mean([e.metrics.slow_c(r,counts[draw]) for r in repetitions])
                    maximum=max(maximum,abs(direct-boot[model][draw]))
                    assert abs(direct-boot[model][draw])<1e-12
            for row in delta.itertuples():
                a,b=row.comparison.split('-')
                lo,hi=np.quantile(boot[a]-boot[b],[.025,.975])
                assert abs(lo-row.CI_low)<1e-12 and abs(hi-row.CI_high)<1e-12
            checks.append(dict(setting=setting,batch=batch,evaluation=ev,status='passed',models=len(summary),maximum_error=maximum))
            print(checks[-1],flush=True)
    f.write(ROOT/'results/metrics_audit.json',dict(status='passed',checks=checks,
        conditional_on_fixed_predictions=True,multiple_search_adjusted=False))


if __name__=='__main__':
    main()
