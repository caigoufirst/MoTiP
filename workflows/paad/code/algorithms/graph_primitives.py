from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
import ctypes, gzip, pickle
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .motif_primitives import iter_numeric_window, _window_locus_components, decode_type
from .geometry_primitives import rect_witness
from .nearest_primitives import nearest_minimum
from common import log as say,write as js
def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()
def div(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.zeros(a.shape,float),where=b!=0)
KERNEL_PATH=None
def numeric_key(n):
    v,ss,ee=decode_type(n)
    return v+'|'+'.'.join('S%02d'%s for s in ss)+'|'+''.join('0CP'[x] for x in ee)


class APKernal:
    def __init__(self):
        self.lib=ctypes.CDLL(str(KERNEL_PATH))
        self.ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        self.bp=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
        self.up=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
        self.hp=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS')
        self.lib.enumerate_graph.argtypes=[ctypes.c_int,self.ip,self.bp,self.bp,self.up,self.up,self.hp,self.hp]
        self.lib.enumerate_graph.restype=ctypes.c_int
    def enumerate(self,states,rr):
        n=len(states)
        if n<4:return np.empty(0,np.uint64),np.empty(0,np.uint64)
        assert n<=16
        cap=sum(math.comb(n,k) for k in [4,5,6] if n>=k)
        keys=np.empty(cap,np.uint64);masks=np.empty(cap,np.uint64)
        aa=np.empty(cap,np.uint16);mm=np.empty(cap,np.uint16)
        num=self.lib.enumerate_graph(n,np.ascontiguousarray(states,np.int32),np.ascontiguousarray(rr,np.uint8),np.zeros(n,np.uint8),keys,masks,aa,mm)
        assert 0<=num<=cap
        return keys[:num].copy(),masks[:num].copy()


class PatientGraph:
    def enumerate23(self,w,rr):
        if w>=self.coarse_nw:return np.empty((0,8),np.int64)
        ps=self.nodes[w]
        if len(ps)<2:return np.empty((0,8),np.int64)
        aa,bb=np.nonzero(np.triu(rr,1));rel={(int(ps[i]),int(ps[j])):'0CP'[int(rr[i,j])] for i,j in zip(aa,bb)}
        rows=list(iter_numeric_window({int(p):int(self.states[p]) for p in ps},rel,w))
        return np.concatenate(rows) if rows else np.empty((0,8),np.int64)
    def ap(self,w,rr):
        if w not in self.ap_window_set:return np.empty(0,np.uint64),np.empty(0,np.uint64)
        return self.kernel.enumerate(self.states[self.nodes[w]],rr)
    def groups(self,arrays):
        arrays=[x for x in arrays if len(x)]
        if not arrays:return {}
        a=np.concatenate(arrays)
        order=np.lexsort(tuple(a[:,k] for k in [6,4,3,2,1,0]));a=a[order]
        cuts=np.flatnonzero(np.r_[True,np.any(a[1:,:5]!=a[:-1,:5],axis=1),True])
        return {tuple(map(int,a[s,:5])):(int(a[s,5]),tuple(map(int,a[s:e,6]))) for s,e in zip(cuts[:-1],cuts[1:])}
    def components(self,ws):
        remaining=set(ws);out=[]
        while remaining:
            seed=min(remaining);remaining.remove(seed);todo=[seed];comp=[]
            while todo:
                w=todo.pop();comp.append(w);i,j=self.windows[w]['i'],self.windows[w]['j']
                for ii,jj in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                    u=self.coord_index.get((ii,jj))
                    if u in remaining:remaining.remove(u);todo.append(u)
            out.append(tuple(sorted(comp)))
        return out
    def support(self,nodes,ws):
        key=(nodes,ws)
        if key in self.support_cache:return self.support_cache[key]
        cells={(self.windows[w]['i']+di,self.windows[w]['j']+dj) for w in ws for di,dj in [(0,0),(1,0),(0,1),(1,1)]}
        ids=tuple(sorted(self.atom_lookup[(p,i,j)] for p in nodes for i,j in cells if (p,i,j) in self.atom_lookup))
        assert ids
        vals=self.atom_vals[list(ids)].sum(0)
        ans=(int(vals[0]),int(vals[1]),int(vals[2]),ids)
        self.support_cache[key]=ans;return ans
    def loci(self,groups):
        self.coord_index={(w['i'],w['j']):i for i,w in enumerate(self.windows)}
        result=[]
        for key,(num,ws) in groups.items():
            ns=tuple(x for x in key[:3] if x>=0)
            for cc in self.components(ws):
                ar,xm,ym,atoms=self.support(ns,cc)
                result.append((*key,num,cc,ar,xm,ym,atoms))
        return result
    def reference_loci(self,arrays):
        """Independent full-scope sparse component labelling, not fixed-locus reuse."""
        aa=[a for a in arrays if len(a)]
        if not aa:return []
        rows,lab,first,counts=_window_locus_components(np.concatenate(aa),self.windows)
        order=np.argsort(lab,kind='stable');offset=np.r_[0,np.cumsum(counts)]
        out=[]
        for l,start in enumerate(first):
            row=rows[start];key=tuple(map(int,row[:5]));num=int(row[5]);ws=tuple(sorted(map(int,rows[order[offset[l]:offset[l+1]],6])))
            ar,xm,ym,atoms=self.support(tuple(x for x in key[:3] if x>=0),ws)
            out.append((*key,num,ws,ar,xm,ym,atoms))
        return out
    def summarize(self,loci,aps):
        ds=self.ds;nf,ng=ds.nf,ds.ng
        n=len(loci);li=[];fi=[];gg=[];unknown=Counter();type_counts=Counter(r[5] for r in loci)
        for i,r in enumerate(loci):
            ns=r[:3];v=r[3];code=r[4];ee=[code%3,(code//3)%3,(code//9)%3]
            dy=ns[2]<0;nedges=sum(e>0 for e in ee);block=v*3+(0 if dy else 2 if nedges==3 else 1)
            degree=[(ee[0]>0)+(ee[1]>0),(ee[0]>0)+(ee[2]>0),(ee[1]>0)+(ee[2]>0)]
            for j,p in enumerate(ns):
                if p<0 or (not dy and nedges==2 and degree[j]!=2):continue
                others=sorted(int(self.states[q]) for k,q in enumerate(ns) if q>=0 and k!=j)
                key=(block,int(self.states[p]),*others);idx=ds.lut.get(key,-1);group=ds.rootmap.get((block,int(self.states[p])))
                if group is None:raise RuntimeError('Undefined original denominator root: '+str(key))
                li.append(i);fi.append(idx);gg.append(group)
                if idx<0:unknown[key]+=1
        li=np.array(li,int);fi=np.array(fi,int);gg=np.array(gg,int);known=fi>=0
        areas=np.array([r[7]*.25 for r in loci]);xy=np.array([[r[8]/(4*r[7]),r[9]/(4*r[7])] for r in loci]).reshape(-1,2)
        ar=np.bincount(fi[known],weights=areas[li[known]],minlength=nf)
        den=np.bincount(gg,weights=areas[li],minlength=ng)
        local=[]
        for origin in [0,500]:
            _,bi=np.unique(np.floor((xy-origin)/1000).astype(int),axis=0,return_inverse=True);nb=int(bi.max())+1 if len(bi) else 0
            root_ct=coo_matrix((np.ones(len(li)),(bi[li],gg)),shape=(nb,ng)).toarray()
            root_ar=coo_matrix((areas[li],(bi[li],gg)),shape=(nb,ng)).toarray()
            ca=coo_matrix((areas[li[known]],(bi[li[known]],fi[known])),shape=(nb,nf)).tocsr()
            valid=root_ct>=5;vd=np.where(valid,root_ar,0).sum(0);ad=root_ar.sum(0)
            c=ca.tocoo();g=ds.cg[c.col];keep=valid[c.row,g];col=c.col[keep];val=c.data[keep];dd=root_ar[c.row[keep],g[keep]]
            covered=np.bincount(col,weights=dd,minlength=nf);mass=np.bincount(col,weights=val,minlength=nf);second=np.bincount(col,weights=val*val/dd,minlength=nf)
            local.append((div(covered,vd[ds.cg]),div(second,mass),div(vd,ad),(root_ct.sum(0)==0).astype(float)))
        coverage,conc,valid,empty=[np.mean([v[i] for v in local],axis=0) for i in range(4)]
        apcounts=np.zeros(len(ds.keypos),np.int64);opp=np.zeros(3,np.int64);allap=Counter()
        for keys,masks in aps.values():
            kk,nn=np.unique(keys,return_counts=True)
            allap.update({int(k):int(n) for k,n in zip(kk,nn)})
            for k,j in ds.keypos.items():apcounts[j]+=int((keys==k).sum())
            for j,k in enumerate([4,5,6]):opp[j]+=int((keys>>np.uint64(60)==k).sum())
        return dict(area=ar,den=den,coverage=coverage,concentration=conc,valid=valid,empty=empty,AP_counts=apcounts,opportunities=opp,type_counts=dict(type_counts),AP_all_counts=dict(allap),unknown_coarse=dict(unknown),n_loci=n)


def partition(ids,states,edges):
    n=len(ids);roots=np.arange(n,dtype=np.int32)
    def root(i):
        while roots[i]!=i:roots[i]=roots[roots[i]];i=int(roots[i])
        return i
    for a,b in edges:
        if states[a]==states[b]:
            x,y=root(int(a)),root(int(b))
            if x!=y:roots[max(x,y)]=min(x,y)
    groups=defaultdict(list)
    for i in range(n):groups[root(i)].append(i)
    canonical=sorted((min(str(ids[i]) for i in g),g) for g in groups.values())
    labels=np.empty(n,np.int32)
    for j,(_,members) in enumerate(canonical):labels[members]=j
    ab=np.asarray(edges,dtype=int).reshape(-1,2);same=states[ab[:,0]]==states[ab[:,1]]
    graph=coo_matrix((np.ones(same.sum(),np.int8),(ab[same,0],ab[same,1])),shape=(n,n))
    count,oracle=connected_components(graph,directed=False)
    assert len(set(zip(labels,oracle)))==count==len(canonical)
    return labels


def feature_hash(features):
    rows=[]
    for k,v in sorted(features.items()):
        if isinstance(v,np.ndarray):rows.append((k,ah(v)))
        elif isinstance(v,dict):rows.append((k,sorted(v.items())))
        else:rows.append((k,v))
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def coalesced_union_rectangles(parts):
    """Exactly the original maximal horizontal runs / identical vertical runs.

    Sweep only changes in the original patch rectangles. Output rectangle order
    is the original raster scan order, including runs ending on the same row.
    """
    events=defaultdict(list)
    for rects in parts:
        for x0,y0,x1,y1 in rects:
            interval=(int(x0),int(x1));events[int(y0)].append((interval,1));events[int(y1)].append((interval,-1))
    active=Counter();previous={};out=[];ys=sorted(events)
    for k,y in enumerate(ys):
        for interval,sign in events[y]:
            active[interval]+=sign
            if active[interval]==0:del active[interval]
        intervals=[]
        for x0,x1 in sorted(active):
            assert active[(x0,x1)]==1
            if intervals and intervals[-1][1]==x0:intervals[-1]=(intervals[-1][0],x1)
            else:intervals.append((x0,x1))
        current={}
        end=ys[k+1] if k+1<len(ys) else y
        for interval in intervals:
            old=previous.pop(interval,None)
            current[interval]=(interval[0],old[1] if old else y,interval[1],end)
        out.extend(previous.values());previous=current
    out.extend(previous.values())
    return np.asarray(out,np.int64).reshape(-1,4)


def equal_features(a,b):
    errors={}
    for k in a:
        if isinstance(a[k],np.ndarray):
            error=float(abs(a[k]-b[k]).max(initial=0));errors[k]=error
            if k in ['AP_counts','opportunities','area','den','valid','empty']:assert np.array_equal(a[k],b[k]),(k,error)
            else:assert np.allclose(a[k],b[k],rtol=1e-12,atol=1e-10),(k,error)
        else:assert a[k]==b[k],k
    return errors


class Source:
    def support_bbox(self,patches):
        patches=tuple(patches)
        if patches not in self.support_bbox_cache:
            rects=[self.rectangles[p] for p in patches]
            self.support_bbox_cache[patches]=(min(int(v[:,0].min()) for v in rects),min(int(v[:,1].min()) for v in rects),max(int(v[:,2].max()) for v in rects),max(int(v[:,3].max()) for v in rects))
        return self.support_bbox_cache[patches]
    def original_threshold_decision(self,patches_a,patches_b):
        """Preserve the original parent-run spatial-index boundary convention.

        At exactly 224 px, GEOS's max-distance candidate gate can depend on run
        decomposition. Patchwise minimum is therefore insufficient at this
        boundary. Reconstruct the original parent-run decomposition and repeat
        the original query on the entire in-window support, with no tolerance.
        """
        key=(tuple(patches_a),tuple(patches_b))
        if key not in self.threshold_pair_cache:
            for patches in key:
                if patches not in self.union_rect_cache:self.union_rect_cache[patches]=coalesced_union_rectangles([self.rectangles[p] for p in patches])
            result=nearest_minimum(self.union_rect_cache[key[0]],self.union_rect_cache[key[1]],224)
            self.threshold_pair_cache[key]=None if result is None else int(result[0])
        return self.threshold_pair_cache[key]
    def rebuild(self,labels,tag):
        return RebuiltGraph(self,labels,tag)


class RebuiltGraph(PatientGraph):
    def __init__(self,src,labels,tag):
        self._perf_start=time.monotonic();self.performance={}
        self.src=src;self.ds=src.ds;self.patient=src.patient;self.pi=src.pi;self.tag=tag;self.labels=np.asarray(labels,np.int32).copy()
        assert self.labels.shape==src.states.shape
        self.patch_parent=partition(src.ids,self.labels,src.edges);self.np=int(self.patch_parent.max())+1
        self.parent_members=[tuple(np.flatnonzero(self.patch_parent==p)) for p in range(self.np)]
        self.parent_identity=[hashlib.sha256('\n'.join(sorted(src.ids[list(x)])).encode()).hexdigest() for x in self.parent_members]
        self.states=np.array([self.labels[x[0]] for x in self.parent_members],int)
        assert all(np.all(self.labels[list(x)]==self.states[p]) for p,x in enumerate(self.parent_members))
        self.parent_area=np.bincount(self.patch_parent,weights=src.pixels)*.25
        self.performance['region_rebuild_seconds']=time.monotonic()-self._perf_start;self._cp_start=time.monotonic()
        self.windows=src.windows;self.nw=len(self.windows);self.coarse_nw=src.coarse_nw;self.ap_window_set=src.ap_window_set
        self.kernel=APKernal();self.nodes={};self.matrices={};self.geometry_rows=[]
        self.support_cache={};self.coord_index={(w['i'],w['j']):i for i,w in enumerate(self.windows)}
        for w,ps in src.window_patches.items():
            if w%2000==0:say('FULL_CP_REBUILD',patient=self.patient,tag=tag,window=w,total=self.nw,threshold_geometries=len(src.threshold_pair_cache))
            nodes=np.unique(self.patch_parent[ps]);self.nodes[w]=nodes
            pos={p:i for i,p in enumerate(nodes)};c=defaultdict(int);dist={};witness={}
            for a,b in src.window_pairs[w]:
                pa,pb=int(self.patch_parent[a]),int(self.patch_parent[b])
                if pa==pb:continue
                pair=tuple(sorted((pa,pb)));length,d,ww,tie=src.geometry[(int(a),int(b))]
                if length:c[pair]+=length
                if d>=0 and (pair not in dist or d<dist[pair]):dist[pair]=d;witness[pair]=(int(a),int(b))
            rr=np.zeros((len(nodes),len(nodes)),np.uint8)
            nodepatch={int(p):tuple(int(i) for i in ps if self.patch_parent[i]==p) for p in nodes}
            for a,b in itertools.combinations(map(int,nodes),2):
                pair=(a,b);code=1 if c.get(pair,0)>0 else 2 if pair in dist else 0
                boundary_candidate=(code==2 and dist[pair]==224**2) or (code==0 and rect_witness(src.support_bbox(nodepatch[a]),src.support_bbox(nodepatch[b]))[0]<=224**2)
                if boundary_candidate:
                    aa,bb=nodepatch[a],nodepatch[b]
                    boundary=src.original_threshold_decision(aa,bb)
                    if boundary is None:code=0;dist.pop(pair,None)
                    else:code=2;dist[pair]=boundary
                if code==1:assert self.states[a]!=self.states[b]
                rr[pos[a],pos[b]]=rr[pos[b],pos[a]]=code
                self.geometry_rows.append((w,a,b,code,c.get(pair,0),dist.get(pair,-1)))
            self.matrices[w]=rr
        self.performance['CP_build_seconds']=time.monotonic()-self._cp_start
        # Recreate all label-dependent parent/cell atoms from unique patch support.
        atoms=defaultdict(lambda:np.zeros(3,np.int64))
        for i,(row,col) in enumerate(src.xy):atoms[(int(self.patch_parent[i]),int((col+1)//2),int((row+1)//2))]+=src.stats[i]
        keys=sorted(atoms);self.atom_lookup={key:i for i,key in enumerate(keys)}
        self.atom_vals=np.asarray([atoms[k] for k in keys],np.int64)
        assert int(self.atom_vals[:,0].sum())==int(src.pixels.sum())
        self.atom_patch_members=defaultdict(list)
        for i,(row,col) in enumerate(src.xy):self.atom_patch_members[self.atom_lookup[(int(self.patch_parent[i]),int((col+1)//2),int((row+1)//2))]].append(i)
        self.base_obs={};self.base_ap={};started=time.monotonic()
        for w in range(self.nw):
            if w%2000==0:say('FULL_INPUT_ENUMERATION',patient=self.patient,tag=tag,window=w,total=self.nw)
            self.base_obs[w]=self.enumerate23(w,self.matrices[w]);self.base_ap[w]=self.ap(w,self.matrices[w])
        self.base_groups=self.groups(self.base_obs.values());self.base_loci=self.loci(self.base_groups)
        self.performance['motif_enumeration_seconds']=time.monotonic()-started;self._sum_start=time.monotonic()
        self.base_features=self.summarize(self.base_loci,self.base_ap)
        self.performance['feature_summary_seconds']=time.monotonic()-self._sum_start
        self.input_hash=feature_hash(self.base_features)
        self.graph_hash=self.canonical_graph_hash()
        say('FULL_REBUILD',patient=self.patient,tag=tag,parents=self.np,windows=self.nw,loci=len(self.base_loci),AP=sum(self.base_features['AP_all_counts'].values()),seconds=time.monotonic()-started)
    def canonical_graph_hash(self):
        rows=[]
        for w,ps in self.nodes.items():
            names=[self.parent_identity[p] for p in ps]
            edges=sorted((min(names[i],names[j]),max(names[i],names[j]),int(self.matrices[w][i,j])) for i,j in itertools.combinations(range(len(ps)),2))
            rows.append((w,sorted((self.parent_identity[p],int(self.states[p])) for p in ps),edges))
        return hashlib.sha256(repr(rows).encode()).hexdigest()
    def canonical_loci(self):
        return sorted((tuple(sorted(self.parent_identity[p] for p in r[:3] if p>=0)),r[3],r[5],r[6],r[7],r[8],r[9]) for r in self.base_loci)
    def unit_support(self,r):
        return tuple(sorted(i for atom in r[10] for i in self.atom_patch_members[atom]))


def compare_features(a,b):
    errors={}
    for k in a:
        if k in ['type_counts','AP_all_counts','unknown_coarse']:
            assert a[k]==b[k],k
        elif isinstance(a[k],np.ndarray):
            if np.issubdtype(a[k].dtype,np.integer):assert np.array_equal(a[k],b[k]),k
            else:assert np.allclose(a[k],b[k],rtol=1e-12,atol=1e-10),(k,float(abs(a[k]-b[k]).max(initial=0)))
            errors[k]=float(abs(a[k]-b[k]).max(initial=0))
        else:assert a[k]==b[k],k
    return errors
