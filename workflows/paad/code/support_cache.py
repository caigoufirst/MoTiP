"""Verified label-free run rectangles and support moments, stored once per WSI."""
from pathlib import Path
import hashlib,os,time
import numpy as np
from algorithms.geometry_primitives import rectangles_by_region
from common import sha,read,write,receipt_valid,room,log

def load(c,root,frame,mask):
    root=Path(root);folder=root/'support_layout';folder.mkdir(exist_ok=True)
    inputs=dict(mapping_sha256=sha(root/'feature_mapping.parquet'),QC_receipt_sha256=sha(root/'QC_COMPLETE.json'),
        algorithm_sha256=sha(Path(__file__)))
    receipt=folder/'COMPLETE.json'
    if not receipt_valid(receipt,inputs):
        q=read(root/'QC_COMPLETE.json');assert sha(root/'support.h5')==q['artifacts']['support.h5']
        xy=frame[['global_grid_row','global_grid_column']].to_numpy(int);n=len(xy)
        stats=np.zeros((n,3),np.int64);boundary=np.zeros((n,4,224),bool);boxes=np.zeros((n,4),np.int32);offsets=np.zeros(n+1,np.int64)
        digest=hashlib.sha256();started=time.monotonic();temp=folder/'rectangles.pending.bin'
        with temp.open('wb') as f:
            for i,(rr,cc) in enumerate(xy):
                m=mask(i);yy,xx=np.nonzero(m);assert len(xx)==int(frame.effective_support_pixels.iloc[i])
                stats[i]=[len(xx),int((2*(cc*224+xx)+1).sum()),int((2*(rr*224+yy)+1).sum())]
                boundary[i]=[m[:,0],m[:,-1],m[0],m[-1]]
                boxes[i]=[cc*224+xx.min(),rr*224+yy.min(),cc*224+xx.max()+1,rr*224+yy.max()+1]
                digest.update(np.packbits(m,bitorder='little').tobytes())
                rects=rectangles_by_region(np.where(m,0,-1).astype(np.int32),(cc*224,rr*224,(cc+1)*224,(rr+1)*224))[0]
                assert np.array_equal(rects,rects.astype(np.int32));rects.astype('<i4').tofile(f);offsets[i+1]=offsets[i]+len(rects)
                if i%2000==0:room(c);log('SUPPORT_LAYOUT',patient=frame.patient_id.iloc[0],patch=i,total=n,rectangles=int(offsets[i+1]))
            f.flush();os.fsync(f.fileno())
        temp.replace(folder/'rectangles.bin');np.savez_compressed(folder/'layout.npz',stats=stats,boundary=boundary,boxes=boxes,offsets=offsets)
        write(receipt,dict(passed=True,inputs=inputs,artifacts={f:sha(folder/f) for f in ['rectangles.bin','layout.npz']},
            support_hash=digest.hexdigest(),patches=n,rectangles=int(offsets[-1]),seconds=time.monotonic()-started))
    info=read(receipt)
    with np.load(folder/'layout.npz') as a:layout={k:a[k].copy() for k in a.files}
    layout['rectangles']=np.memmap(folder/'rectangles.bin',mode='r',dtype='<i4',shape=(info['rectangles'],4))
    layout['support_hash']=info['support_hash'];return layout
