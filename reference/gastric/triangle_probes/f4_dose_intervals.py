"""All prescribed doses: synchronized patient/source uncertainty; no new predictions."""
from f4_evidence import Stats
from representation import *
import pyarrow.parquet as pq

def main():
    ds=dataset();stat=Stats(ds);keys=['slot','model_identity','background','representation','role','composition','operation','pair_id','direction','budget_scope','donor_key','recipient_key'];cols=keys+['row_index','source_id','eligible','exact_q_aliases','delta_eta','delta_risk730_pp','L_amount','L_allocation','within_training_range','actual_k','actual_donor_fraction','actual_total_fraction'];path=OUT/'dose_response_intervals.tsv';first=True;rows=0;checked=[]
    for file in ['patient_responses.parquet','training_patient_responses.parquet']:
        pf=pq.ParquetFile(OUT/file)
        for j in range(pf.num_row_groups):
            b=pf.read_row_group(j,columns=cols).to_pandas();assert b[keys[:6]].drop_duplicates().shape[0]==1,'row group must contain a complete model/target/role scope';out=[]
            for q in [0.,.1,.25,.5,.75,1.]:
                pat=r'(?<![\d.])'+str(q).replace('.',r'\.')+r'(?![\d.])';z=b[b.exact_q_aliases.str.contains(pat,regex=True)]
                for key,g in z.groupby(keys,sort=False,dropna=False):
                    a=g[g.eligible]
                    for subset,h in [('all_valid',a),('within_training_range',a[a.within_training_range])]:
                        rec=dict(zip(keys,key),q=q,subset=subset,n_planned=len(g),**stat(h))
                        for name in ['delta_eta','delta_risk730_pp']:
                            for quant,prob in [('q025',.025),('q25',.25),('q75',.75),('q975',.975)]:rec[name+'_'+quant]=float(h[name].quantile(prob)) if len(h) else np.nan
                        out.append(rec)
            out=pd.DataFrame(out);out.to_csv(path,sep='\t',index=False,mode='w' if first else 'a',header=first);first=False;rows+=len(out);stat.den.clear();say('F4_ALL_DOSE_INTERVAL_PROGRESS',file=file,row_group=j,rows=rows)
    ci=frame(path);d=frame(OUT/'dose_range_audit.tsv');on=keys+['q'];z=d.merge(ci[ci.subset=='all_valid'],on=on,validate='one_to_one',suffixes=('_descriptive','_ci'));assert len(z)==len(d) and np.array_equal(z.n_eligible,z.n_patients)
    for name in ['delta_eta','delta_risk730_pp']:
        a=z['mean_'+name].to_numpy();b=z[name+'_mean'].to_numpy();assert np.array_equal(np.isnan(a),np.isnan(b));assert np.max(abs(a[np.isfinite(a)]-b[np.isfinite(b)]))<=1e-12
    js(OUT/'F4_DOSE_INTERVALS_COMPLETE.json',dict(completed_at=now(),status='passed',rows=rows,all_valid_strata=len(d),within_range_strata=len(d),replicates=2000,seed=CFG['seeds']['bootstrap'],same_patient_source_multiplicities_as_primary=True,all_requested_doses=[0,.1,.25,.5,.75,1],new_fits=0,new_predictions=0,all_counts_and_means_match_descriptive_table=True));say('F4_DOSE_INTERVALS_COMPLETE',rows=rows)
if __name__=='__main__':main()
