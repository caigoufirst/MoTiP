from common import *
def brief(v):
    if isinstance(v,dict):return {str(k):brief(x) for k,x in list(v.items())[:25]}
    if isinstance(v,np.ndarray):return {'shape':v.shape,'dtype':str(v.dtype),'head':v.ravel()[:4].tolist()}
    if isinstance(v,(list,tuple)):return [brief(x) for x in v[:2]]
    return str(v)[:200]
p=OPT/'datasets/OPT4/TCGA-3M-AB46'
for name in ['features.pkl.gz','prediction_CT_CLOSURE_FULL111_slot25.pkl','prediction_T_CLOSURE_FULL111_slot25.pkl']:
    say(name,structure=brief(load(p/'00'/name)))
for name in ['parents','windows','window_nodes','all_pair_decisions','loci','ap_instances']:
    f=frame(p/'00'/(name+'.parquet'));say(name,shape=f.shape,columns=list(f),sample=f.head(1).to_dict('records'))
say('lock',content=read(OPT/'locks/OPT4_TCGA-3M-AB46_LOCK.json')['target'])
for name in ['edit_mask_labels.tsv','mask_responses.parquet','patient_responses.parquet','input_block_ledger.parquet','motif_transition_ledger.parquet','locus_reorganization_ledger.parquet']:
    f=pq.ParquetFile(track(V113/'results'/name)).read_row_group(0).slice(0,2).to_pandas() if name.endswith('.parquet') else frame(V113/'results'/name).head(2)
    say(name,columns=list(f),sample=f.head(1).to_dict('records'))
for r in frame(RUN/'protocol/MODEL_REFERENCES.tsv').head(1).itertuples():say('model',structure=brief(load(r.path)))
