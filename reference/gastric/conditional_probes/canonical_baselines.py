"""Reuse the one frozen A prediction per patient across all operation labels."""
from common import *
def main():
    constants=pd.read_csv(PRIOR/'results/fit_eta_constants.tsv',sep='\t');checks=[]
    for slot in range(30):
        frame=pd.read_parquet(OUT/f'risk_responses_s{slot:02d}.parquet')
        for (bg,rep),g in frame.groupby(['bg','representation']):
            b=load(RUN/f'models/final/s{slot:02d}/{bg}_{rep}.pkl');lookup={int(v):k for k,v in enumerate(b['test_rows'])};pos=np.array([lookup[int(v)] for v in g.row_index]);original=1-b['heldout_survival'][pos,-1];old=g.original_risk730.to_numpy();err=float(abs(original-old).max());assert err<1e-12
            const=float(constants[(constants.slot==slot)&(constants.model==('CT_PEAK_PLUS_AP_ON' if bg=='CT' else 'T_EXT_AP_ON'))].log_cumulative_hazard_constant.iloc[0]);eta=b['base_logH'][pos]+b['increment'][pos]-const
            assert float(abs(eta-g.original_eta).max())<1e-10
            frame.loc[g.index,'original_risk730']=original;frame.loc[g.index,'original_eta']=eta
            frame.loc[g.index,'delta_risk730_pp']=100*(g.perturbed_risk730.to_numpy()-original)
            noop=g.state_id.str.endswith('|original');idx=g.index[noop]
            frame.loc[idx,'perturbed_risk730']=frame.loc[idx,'original_risk730'];frame.loc[idx,'delta_risk730_pp']=0;frame.loc[idx,'perturbed_eta']=frame.loc[idx,'original_eta']
            checks.append(dict(slot=slot,bg=bg,representation=rep,rows=len(g),canonical_original_probability_max_adjustment=err,status='passed',scientific_predictions_unchanged_to_zero_tolerance=True))
        save(f'risk_responses_s{slot:02d}.parquet',frame)
    import pyarrow.parquet as pq
    writer=None
    try:
        for slot in range(30):
            table=pq.read_table(OUT/f'risk_responses_s{slot:02d}.parquet')
            if writer is None:writer=pq.ParquetWriter(OUT/'risk_responses.parquet',table.schema,compression='zstd')
            writer.write_table(table)
    finally:
        if writer is not None:writer.close()
    save('canonical_baseline_validation.tsv',checks);say('CANONICAL_BASELINES_PASSED',max_adjustment=max(x['canonical_original_probability_max_adjustment'] for x in checks))
if __name__=='__main__':main()
