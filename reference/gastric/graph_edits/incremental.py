"""Exact aggregation of changed loci, using the V1.12 enumerators and contracts.

The untouched-window observations remain immutable. H2 compares this aggregation
with the original full-scope summarizer and independent spatial components.
"""
from measurement import *

def contributions(g,loci):
    li=[];fi=[];gg=[];unknown=Counter()
    for i,r in enumerate(loci):
        ns=r[:3];v=r[3];code=r[4];ee=[code%3,(code//3)%3,(code//9)%3]
        dy=ns[2]<0;nedges=sum(e>0 for e in ee);block=v*3+(0 if dy else 2 if nedges==3 else 1)
        degree=[int(ee[0]>0)+int(ee[1]>0),int(ee[0]>0)+int(ee[2]>0),int(ee[1]>0)+int(ee[2]>0)]
        for j,p in enumerate(ns):
            if p<0 or (not dy and nedges==2 and degree[j]!=2):continue
            others=sorted(int(g.states[q]) for k,q in enumerate(ns) if q>=0 and k!=j)
            key=(block,int(g.states[p]),*others);idx=g.ds.lut.get(key,-1)
            group=g.ds.rootmap[(block,int(g.states[p]))]
            li.append(i);fi.append(idx);gg.append(group)
            if idx<0:unknown[key]+=1
    areas=np.array([r[7]*.25 for r in loci])
    xy=np.array([[r[8]/(4*r[7]),r[9]/(4*r[7])] for r in loci]).reshape(-1,2)
    return np.asarray(li,int),np.asarray(fi,int),np.asarray(gg,int),areas,xy,unknown

class DeltaAggregator:
    def __init__(self,g):
        self.g=g;self.base_by_key=defaultdict(list)
        for r in g.base_loci:self.base_by_key[r[:5]].append(r)
        li,fi,gg,areas,xy,unknown=contributions(g,g.base_loci);known=fi>=0
        self.grids=[];ng,nf=g.ds.ng,g.ds.nf
        for origin in [0,500]:
            bins=np.floor((xy-origin)/1000).astype(int)
            coords,bi=np.unique(bins,axis=0,return_inverse=True)
            root_ct=coo_matrix((np.ones(len(li)),(bi[li],gg)),shape=(len(coords),ng)).toarray()
            root_ar=coo_matrix((areas[li],(bi[li],gg)),shape=(len(coords),ng)).toarray()
            ca=coo_matrix((areas[li[known]],(bi[li[known]],fi[known])),shape=(len(coords),nf)).tocsr()
            self.grids.append((origin,coords,root_ct,root_ar,ca))

    def summarize(self,removed,added,aps,touched):
        g=self.g;ds=g.ds;nf,ng=ds.nf,ds.ng;base=g.base_features
        signed=removed+added;sign=np.r_[-np.ones(len(removed)),np.ones(len(added))]
        li,fi,gg,areas,xy,unknown=contributions(g,signed);known=fi>=0
        mass=areas[li]*sign[li]
        ar=base['area']+np.bincount(fi[known],weights=mass[known],minlength=nf)
        den=base['den']+np.bincount(gg,weights=mass,minlength=ng)
        local=[]
        for origin,coords,ct0,ar0,ca0 in self.grids:
            newbins=np.floor((xy-origin)/1000).astype(int)
            extra=sorted(set(map(tuple,newbins))-set(map(tuple,coords)))
            fullcoords=list(map(tuple,coords))+extra;bm={p:i for i,p in enumerate(fullcoords)}
            bi=np.array([bm[tuple(p)] for p in newbins],int);nb=len(fullcoords)
            ct=np.pad(ct0,((0,len(extra)),(0,0)))
            root_ar=np.pad(ar0,((0,len(extra)),(0,0)))
            ct+=coo_matrix((sign[li],(bi[li],gg)),shape=(nb,ng)).toarray()
            root_ar+=coo_matrix((mass,(bi[li],gg)),shape=(nb,ng)).toarray()
            if extra:ca=csr_matrix((ca0.data,ca0.indices,np.r_[ca0.indptr,np.full(len(extra),ca0.indptr[-1])]),shape=(nb,nf))
            else:ca=ca0
            ca=ca+coo_matrix((mass[known],(bi[li[known]],fi[known])),shape=(nb,nf)).tocsr()
            ca.eliminate_zeros();assert np.all(ct>=0) and np.all(root_ar>=0) and np.all(ca.data>0)
            valid=ct>=5;vd=np.where(valid,root_ar,0).sum(0);ad=root_ar.sum(0)
            c=ca.tocoo();groups=ds.cg[c.col];keep=valid[c.row,groups]
            col=c.col[keep];val=c.data[keep];dd=root_ar[c.row[keep],groups[keep]]
            covered=np.bincount(col,weights=dd,minlength=nf)
            m=np.bincount(col,weights=val,minlength=nf)
            second=np.bincount(col,weights=val*val/dd,minlength=nf)
            local.append((div(covered,vd[ds.cg]),div(second,m),div(vd,ad),(ct.sum(0)==0).astype(float)))
        coverage,conc,valid,empty=[np.mean([v[i] for v in local],axis=0) for i in range(4)]
        types=Counter(base['type_counts']);unk=Counter(base['unknown_coarse'])
        for s,ls in [(-1,removed),(1,added)]:
            for r in ls:types[r[5]]+=s
            u=contributions(g,ls)[-1]
            for k,v in u.items():unk[k]+=s*v
        ap=Counter(base['AP_all_counts']);opp=base['opportunities'].copy()
        for w in touched:
            for s,entry in [(-1,g.base_ap[w]),(1,aps[w])]:
                keys,_=entry;kk,nn=np.unique(keys,return_counts=True)
                for k,n in zip(kk,nn):ap[int(k)]+=s*int(n)
                for j,k in enumerate([4,5,6]):opp[j]+=s*int((keys>>np.uint64(60)==k).sum())
        assert min(types.values(),default=0)>=0 and min(ap.values(),default=0)>=0
        return dict(area=ar,den=den,coverage=coverage,concentration=conc,valid=valid,empty=empty,
            AP_counts=np.array([ap[int(k)] for k in ds.keys16],np.int64),opportunities=opp,
            type_counts=dict(+types),AP_all_counts=dict(+ap),unknown_coarse=dict(+unk),
            n_loci=base['n_loci']-len(removed)+len(added))

    def measure(self,edits,include_loci=False):
        g=self.g;touched=sorted({w for w,a,b in edits});obs=dict(g.base_obs);aps=dict(g.base_ap)
        for w in touched:
            rr,_=g.changed_graph(w,edits);obs[w]=g.enumerate23(w,rr);aps[w]=g.ap(w,rr)
        old=g.groups([g.base_obs[w] for w in touched]);new=g.groups([obs[w] for w in touched]);affected=set(old)|set(new)
        groups={};ts=set(touched)
        for k in affected:
            orig=g.base_groups.get(k);after=new.get(k);ws=set(orig[1] if orig else ())-ts
            if after:ws.update(after[1])
            if ws:groups[k]=((after or orig)[0],tuple(sorted(ws)))
        removed=[r for k in affected for r in self.base_by_key.get(k,[])];added=g.loci(groups)
        feat=self.summarize(removed,added,aps,touched)
        loci=([r for r in g.base_loci if r[:5] not in affected]+added) if include_loci else None
        return feat,loci,obs,aps,removed,added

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
