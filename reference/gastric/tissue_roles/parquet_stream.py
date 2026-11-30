"""Bounded-memory artifact assembly; mathematical inputs are unchanged."""
from common import *
import shutil

def linked_parquet_dataset(paths,destination,mask_ids,index_path):
    """Exact complete-state shards: no filtering, recoding, or lossy compression."""
    paths=list(map(Path,paths));destination=Path(destination);mask_ids=list(mask_ids)
    assert len(paths)==len(mask_ids) and len(set(mask_ids))==len(mask_ids)
    expected=['part_%04d_%s.parquet'%(i,mid) for i,mid in enumerate(mask_ids)]
    if destination.exists():
        assert destination.is_dir() and Path(index_path).exists()
        receipt=read(index_path);assert receipt['parts']==len(paths)
        recorded={r['name']:r for r in receipt['files']}
        assert set(recorded)=={p.name for p in destination.iterdir()}
        for source,name in zip(paths,expected):
            target=destination/name
            assert target.samefile(source) and sha(target)==recorded[name]['sha256']
        return receipt
    pending=destination.with_name(destination.name+'.dataset_pending')
    if pending.exists():shutil.rmtree(pending)
    pending.mkdir(parents=True)
    files=[];schemas=[]
    for source,name in zip(paths,expected):
        target=pending/name;os.link(source,target)
        assert target.samefile(source)
        pf=pq.ParquetFile(source);schemas.append(pf.schema_arrow.remove_metadata())
        files.append(dict(name=name,bytes=target.stat().st_size,rows=pf.metadata.num_rows,sha256=sha(target)))
    schema=pa.unify_schemas(schemas);metadata=pending/'_common_metadata';pq.write_metadata(schema,metadata)
    files.append(dict(name=metadata.name,bytes=metadata.stat().st_size,rows=None,sha256=sha(metadata)))
    files=sorted(files,key=lambda r:r['name'])
    digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    pending.replace(destination)
    abandoned=destination.with_name(destination.name+'.pending')
    if abandoned.exists():abandoned.unlink()
    receipt=dict(at=now(),format='standard_parquet_dataset',path=str(destination),parts=len(paths),total_rows=sum(r['rows'] or 0 for r in files),total_bytes=sum(r['bytes'] for r in files),sha256=digest,hash_method='sha256_of_sorted_canonical_file_manifest',files=files,exact_hardlinks_to_complete_state_files=True,no_rows_removed_or_transformed=True,mask_ids=mask_ids)
    js(index_path,receipt);return receipt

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
