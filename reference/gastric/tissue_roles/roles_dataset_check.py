"""Native dataset read acceptance, with no scientific state mutation."""
from common import *
import pyarrow.dataset as arrow_dataset

def main():
    mid=read(OUT/'MASK_LOCK.json')['masks'][0]['mask_id'];checks=[]
    for name in ['motif_transitions','input_ledger','input_support']:
        path=OUT/(name+'.parquet');info=read(OUT/(name+'_DATASET.json'))
        schema=pq.read_schema(path/'_common_metadata')
        dataset=arrow_dataset.dataset(path,format='parquet',schema=schema)
        count=dataset.count_rows();assert count==info['total_rows']
        table=dataset.to_table(filter=arrow_dataset.field('mask_id')==mid,columns=['mask_id','patient_id'])
        expected=pq.ParquetFile(RUN/'cache/states'/mid/(name+'.parquet')).metadata.num_rows
        assert table.num_rows==expected and set(table['mask_id'].to_pylist())=={mid}
        checks.append(dict(dataset=name,passed=True,parts=info['parts'],full_rows_readable=count,filtered_mask_id=mid,filtered_rows=table.num_rows,filtered_rows_exactly_equal_original_state=True))
    js(OUT/'DATASET_READ_VALIDATION.json',dict(passed=True,at=now(),method='standard_pyarrow_dataset_count_and_filtered_materialization_against_original_state',checks=checks))
    say('DATASETS_STANDARD_READER_ACCEPTED',datasets=len(checks))

if __name__=='__main__':main()
