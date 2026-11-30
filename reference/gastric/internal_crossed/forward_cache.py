from frozen_forward import *
def fast_forward_install(ff):
    # Cache only frozen linear maps; no fitted parameter or feature is changed.
    original=ff.bank;maps={}
    def bank(st,name,features):
        key=(id(st),name)
        if key not in maps:
            raw,z,L=original(st,name,features);maps[key]=L
            return raw,z,L
        ids=st['ids'];pos=st['positions']
        if name=='area':
            ar=features['area'];den=features['den'];raw=np.broadcast_to(st['prior'],(*ar.shape[:-1],len(ids))).copy()
            np.divide(ar[...,ids],den[...,ff.ds.cg[ids]],out=raw,where=den[...,ff.ds.cg[ids]]>0);raw=np.sqrt(raw)
        else:raw=np.concatenate([features['coverage'][...,ids],features['concentration'][...,ids],features['valid'],features['empty']],axis=-1)
        return raw,(raw[...,pos]-st['mean'])/st['scale'],maps[key]
    ff.bank=bank
    forward=ff.forward_bone;cache={};current=[None]
    def bone(path,features,rows,ledger=False):
        if current[0] is not features:cache.clear();current[0]=features
        key=(str(path),tuple(np.atleast_1d(rows)))
        if key not in cache:cache[key]=forward(path,features,rows,ledger)
        return cache[key]
    ff.forward_bone=bone
    return ff
