"""Within-fold concordance and same-source/cross-source pair diagnostics."""
import followup as f
from followup import np,pd,ROOT,e


def main():
    f.pin(56); d=e.load_data(); root=ROOT/'results/combined'
    pred=pd.read_parquet(root/'OOF_predictions.parquet'); folds=[]; pairs=[]
    for (ev,r,k,m),q in pred.groupby(['evaluation','repeat','fold','model']):
        ix=q.row_index.to_numpy(); a,b=e.coarse.prior.base.pair_matrices(d.y[ix],q.risk_tau.to_numpy(),q.Uno_event_weight.to_numpy())
        folds.append(dict(evaluation=ev,repeat=r,fold=k,model=m,C=float(a.sum()/b.sum()),
            pair_weight=float(b.sum()),numerator=float(a.sum()),patients=len(q),events=int(d.y['event'][ix].sum())))
    for (ev,r,m),q in pred.groupby(['evaluation','repeat','model']):
        q=q.sort_values('row_index'); a,b=e.coarse.prior.base.pair_matrices(d.y,q.risk_tau.to_numpy(),q.Uno_event_weight.to_numpy())
        source=d.sites; same=source[:,None]==source[None,:]
        for name,mask in [('same_source',same),('different_source',~same)]:
            pairs.append(dict(evaluation=ev,repeat=r,model=m,pair_type=name,C=float(a[mask].sum()/b[mask].sum()),
                pair_weight_fraction=float(b[mask].sum()/b.sum())))
    folds=pd.DataFrame(folds); pairs=pd.DataFrame(pairs)
    folds.to_csv(root/'by_outer_fold.tsv',sep='\t',index=False)
    pairs.to_csv(root/'source_pair_decomposition.tsv',sep='\t',index=False)
    comparisons=[]
    for m in [m for m in pred.model.unique() if m not in f.BASE_NAMES and not m.endswith('_ORIGINAL')]:
        kind='CT' if m.startswith('CT_') else 'T'
        for ref in [f.ANCHORS[kind],f.LATEST[kind]]:
            a=folds[folds.model==m].set_index(['evaluation','repeat','fold'])
            b=folds[folds.model==ref].set_index(['evaluation','repeat','fold'])
            for ev in ['development','source']:
                aa=a.loc[ev]; bb=b.loc[ev]; delta=aa.C-bb.C
                comparisons.append(dict(model=m,reference=ref,evaluation=ev,folds=len(aa),
                    positive_folds=int((delta>1e-12).sum()),negative_folds=int((delta < -1e-12).sum()),
                    mean_within_fold_delta=float(delta.mean()),
                    comparable_pair_weighted_delta=float((aa.numerator.sum()-bb.numerator.sum())/aa.pair_weight.sum())))
    pd.DataFrame(comparisons).to_csv(root/'within_fold_deltas.tsv',sep='\t',index=False)
    f.write(root/'diagnostic_scope.json',dict(patients=len(d.y),source_groups=len(set(d.sites)),
        interpretation='Descriptive only. Within-fold concordance and pair decomposition do not replace the registered pooled OOF metric.'))
    print('DIAGNOSTICS COMPLETE',flush=True)


if __name__=='__main__':
    main()
