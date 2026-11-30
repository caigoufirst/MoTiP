"""Restore the original batch=256 shape with repeats of the SAME 32 raw images.

No additional unique original patches; unchanged original FP32 calculation and
unchanged pre-response acceptance bounds. Arbitrary filler rows cannot interact
with target rows in the eval-mode ViT. Each target retains feature_row % 256.
"""
from runlib import *
import raw32, shutil, numpy as np

def main():
    import sys
    sys.path.insert(0,str(ROUTE/'src'))
    from contextmotifsurv_v16.v16_1_single_patch import engineering as base
    original_infer=base.infer_rgb_batch
    import pandas as pd
    rawplan=read(OPT/'results/RAW_IMAGE_CHAIN.json');m=read(next(c['manifest'] for c in read(OPT/'locks/OPT1_ENGINEERING_LOCK.json')['cases'] if c['patient_id']==rawplan['patient_id']))
    full_mapping=pd.read_parquet(Path(m['feature_path']).parent/'feature_mapping.parquet').set_index('patch_id')
    mapping=full_mapping.loc[rawplan['patch_ids']]
    offsets=mapping.feature_row.to_numpy(int)%256
    sizes=np.minimum(256,len(full_mapping)-(mapping.feature_row.to_numpy(int)//256)*256)
    groups=[]
    for index,(offset,size) in enumerate(zip(offsets,sizes)):
        g=next((g for g in groups if g['size']==int(size) and int(offset) not in g['rows']),None)
        if g is None:g=dict(size=int(size),rows={});groups.append(g)
        g['rows'][int(offset)]=index
    root=RUN/'raw32_original_batch';(root/'locks').mkdir(parents=True,exist_ok=True)
    for name in ['results','datasets']:(root/name).mkdir(exist_ok=True)
    shutil.copy2(RUN/'locks/RAW32_NUMERIC_LOCK.json',root/'locks/RAW32_NUMERIC_LOCK.json')
    js(root/'BATCH_LAYOUT_LOCK.json',dict(at=now(),before_encoding=True,unique_raw_patch_count=32,groups=groups,target_batch_rows=offsets.tolist(),padding='duplicates of the first selected raw image; no cross-example operations in eval ViT',thresholds_unchanged=True,reason='restore historical production batch shape after bounded32 comparison failed; no tolerance change',code_sha256=sha(__file__)))
    calls=[]
    def original_shape(model,images,device):
        selected=np.empty((32,1536),dtype=np.float32)
        for g in groups:
            padded=[images[0]]*g['size']
            for offset,index in g['rows'].items():padded[offset]=images[index]
            result=original_infer(model,padded,device)
            calls.append(dict(batch_rows=g['size'],target_patches=len(g['rows']),unique_input_images=len(set(g['rows'].values())|{0})))
            for offset,index in g['rows'].items():selected[index]=result[offset]
        return selected
    base.infer_rgb_batch=original_shape
    raw32.RUN=root
    try:raw32.main()
    finally:js(root/'CALL_LAYOUT.json',dict(at=now(),calls=calls,additional_unique_original_patch_ids=0,original_shape_replay_purpose=True))
if __name__=='__main__':main()
