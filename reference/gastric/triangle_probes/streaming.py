from representation import *
import pyarrow as pa,pyarrow.parquet as pq
class Stream:
    def __init__(self,name):self.path=OUT/name;self.writer=None;self.schema=None;self.rows=0
    def add(self,df):
        if not len(df):return
        t=pa.Table.from_pandas(df,preserve_index=False)
        if self.writer is None:self.schema=t.schema;self.writer=pq.ParquetWriter(self.path,self.schema,compression='zstd',use_dictionary=True)
        elif t.schema!=self.schema:t=t.cast(self.schema)
        self.writer.write_table(t);self.rows+=len(df)
    def close(self):
        if self.writer:self.writer.close()

