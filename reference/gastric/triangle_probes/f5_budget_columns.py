"""Make dose definitions explicit without changing scores or adding predictions."""
from representation import *
import pyarrow as pa,pyarrow.parquet as pq

def main():
    ds=dataset();lookup={}
    for slot in SLOTS:
        for g in group_counts(ds,slot):
            if g['target']:lookup[slot,g['composition']]=g['counts'].sum(1)
    files=['interventions','patient_responses','training_patient_responses','primary_responses','paired_context_responses','transfer_interaction_primary','three_state_identity'];rows=[]
    for name in files:
        path=OUT/(name+'.parquet');pf=pq.ParquetFile(path);tmp=OUT/(name+'_dose_fields.tmp.parquet');writer=None;n=0
        for j in range(pf.num_row_groups):
            t=pf.read_row_group(j);f=t.select([c for c in ['slot','composition','row_index','actual_k','total_original_count','actual_total_fraction'] if c in t.column_names]).to_pandas();N=np.array([lookup[int(s),c][int(i)] for s,c,i in zip(f.slot,f.composition,f.row_index)],float)
            if 'total_original_count' in f:assert np.array_equal(N,f.total_original_count)
            ratio=np.divide(f.actual_k.to_numpy(float),N,out=np.full(len(f),np.nan),where=N>0)
            for col,val in [('N_registered_original_count',N),('actual_k_over_N_registered',ratio)]:
                a=pa.array(val,from_pandas=True)
                if col in t.column_names:t=t.set_column(t.column_names.index(col),col,a)
                else:t=t.append_column(col,a)
            if 'actual_total_fraction' in f:
                a=pa.array(f.actual_total_fraction.to_numpy(float),from_pandas=True);col='net_registered_loss_fraction'
                if col in t.column_names:t=t.set_column(t.column_names.index(col),col,a)
                else:t=t.append_column(col,a)
            if writer is None:writer=pq.ParquetWriter(tmp,t.schema,compression='zstd',use_dictionary=True)
            writer.write_table(t);n+=len(t)
        if writer:writer.close()
        # Independent persisted ratio check and original total identity.
        actual=pq.ParquetFile(tmp);assert actual.metadata.num_rows==pf.metadata.num_rows
        for batch in actual.iter_batches(batch_size=200000,columns=['actual_k','N_registered_original_count','actual_k_over_N_registered']):
            a=batch.to_pandas();want=a.actual_k/a.N_registered_original_count.replace(0,np.nan);assert np.allclose(a.actual_k_over_N_registered,want,rtol=0,atol=0,equal_nan=True)
        del pf;tmp.replace(path);rows.append(dict(artifact=name+'.parquet',rows=n,ratio_explicit=True,existing_prediction_columns_untouched=True,new_predictions=0));say('F5_DOSE_FIELDS_EXPLICIT',table=name,rows=n)
    save('dose_budget_column_validation.tsv',rows);js(OUT/'F5_BUDGET_FIELDS_COMPLETE.json',dict(status='passed',completed_at=now(),tables=rows,k_over_N_registered_explicit=True,net_registered_loss_fraction_is_distinct=True,new_predictions=0,new_fits=0))
if __name__=='__main__':main()
