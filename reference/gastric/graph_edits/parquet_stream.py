"""Bounded-memory artifact assembly; mathematical inputs are unchanged."""
from common import *

def merge_parquet(paths,destination,batch_size=65536):
    schemas=[pq.read_schema(p).remove_metadata() for p in paths]
    schema=pa.unify_schemas(schemas)
    destination=Path(destination);pending=destination.with_name(destination.name+'.pending')
    with pq.ParquetWriter(pending,schema,compression='zstd') as writer:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
                tab=pa.Table.from_batches([batch]);arrays=[]
                for field in schema:
                    arrays.append(tab[field.name].cast(field.type) if field.name in tab.column_names else pa.nulls(tab.num_rows,type=field.type))
                writer.write_table(pa.Table.from_arrays(arrays,schema=schema))
    pending.replace(destination)

def coordinate_totals(path,columns,groupcols):
    totals=defaultdict(float)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=131072,columns=columns):
        df=batch.to_pandas();sums=df.groupby(groupcols,dropna=False).delta_eta.sum()
        for key,value in sums.items():totals[key]+=float(value)
    return pd.DataFrame([dict(zip(groupcols,key),independent_coordinate_sum=value) for key,value in totals.items()])
