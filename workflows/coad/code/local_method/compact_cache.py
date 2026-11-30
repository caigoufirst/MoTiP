"""Lossless compact model inputs and patch states; no GPU or graph objects."""
from .runtime import *
single_threads()
import gzip
import pickle
import numpy as np


def write(summary,assignment,destination):
    out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    path=out/'features.pkl.gz';tmp=path.with_name(path.name+'.pending')
    with tmp.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as compressed:pickle.dump(summary,compressed,protocol=5)
        raw.flush();os.fsync(raw.fileno())
    os.replace(tmp,path)
    labels=np.asarray(assignment['labels']);second=np.asarray(assignment['runner_up']);gap=np.asarray(assignment['gap'],np.float64)
    if labels.shape!=second.shape or labels.shape!=gap.shape or np.any(labels==second) or not np.isfinite(gap).all() or np.any(gap<0):raise ValueError('Invalid compact patch state inputs')
    patch=out/'patch_states.npz';tmp=patch.with_name(patch.name+'.pending')
    with tmp.open('wb') as h:
        np.savez_compressed(h,labels=labels.astype(np.int16),runner_up=second.astype(np.int16),gap=gap,feature_row=np.arange(len(labels),dtype=np.int32));h.flush();os.fsync(h.fileno())
    os.replace(tmp,patch)
    stored,states=load(out)
    if object_sha(stored)!=object_sha(summary) or not np.array_equal(states['labels'],labels) or not np.array_equal(states['runner_up'],second) or not np.array_equal(states['gap'],gap):raise AssertionError('Compact roundtrip changed model inputs or patch labels')
    return [artifact(path),artifact(patch)]


def load(directory):
    root=Path(directory)
    with gzip.open(root/'features.pkl.gz','rb') as h:summary=pickle.load(h)
    with np.load(root/'patch_states.npz',allow_pickle=False) as z:states={k:z[k] for k in z.files}
    if not np.array_equal(states['feature_row'],np.arange(len(states['labels']))):raise ValueError('Compact patch row mapping changed')
    return summary,states
