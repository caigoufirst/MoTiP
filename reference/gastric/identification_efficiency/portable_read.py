"""Pure read-only relocated artifact reader. Does not import experiment runtime."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import pyarrow.parquet as pq

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--state',required=True);parser.add_argument('--prefix-map');parser.add_argument('--verify-hashes',action='store_true');a=parser.parse_args()
    root=Path(a.root).resolve();mapping=json.loads(Path(a.prefix_map).read_text()) if a.prefix_map else {}
    with (root/'results/STATE_INDEX.tsv').open() as f:rows=[r for r in csv.DictReader(f,delimiter='\t') if r['mask_id']==a.state]
    assert len(rows)==1;row=rows[0]
    folder=root/row['relative_folder'];assert folder.resolve().is_relative_to(root)
    arrays={};h=hashlib.sha256()
    with np.load(folder/'full_inputs.npz') as z:
        for name in sorted(z.files):
            v=np.ascontiguousarray(z[name]);arrays[name]=dict(shape=list(v.shape),dtype=str(v.dtype));h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    tables={}
    for name in ['loci.parquet','parents.parquet','all_pair_decisions.parquet','ap_instances.parquet','window_nodes.parquet','windows.parquet','motif_transitions.parquet','parent_transitions.parquet']:
        p=folder/name
        if p.exists():
            metadata=pq.ParquetFile(p);tables[name]=dict(rows=metadata.metadata.num_rows,columns=metadata.schema.names)
    verified=0
    if a.verify_hashes:
        manifest=json.loads((root/'results/DATASET_MANIFEST.json').read_text());prefix=str(folder.relative_to(root))+'/'
        for entry in manifest['outputs']:
            if entry['path'].startswith(prefix):assert sha(root/entry['path'])==entry['sha256'];verified+=1
    def remap(p):
        for old,new in sorted(mapping.items(),key=lambda x:-len(x[0])):
            if p==old or p.startswith(old.rstrip('/')+'/'):return new+p[len(old):]
        return p
    print(json.dumps(dict(root=str(root),state=a.state,patient_id=row['patient_id'],relative_state_folder=row['relative_folder'],
        input_array_digest=h.hexdigest(),arrays=arrays,tables=tables,verified_state_files=verified,
        external_source_references={k:remap(row[k]) for k in ['source_graph','source_geometry'] if k in row},
        features_available=(folder/'features.pkl.gz').exists(),read_only=True,experiment_runtime_imported=False),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
