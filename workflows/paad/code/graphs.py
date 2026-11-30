"""Cohort-independent label-free support and exact state-dependent graphs."""
from pathlib import Path
from collections import OrderedDict
from types import SimpleNamespace
import ctypes,hashlib,itertools,json,os,subprocess,time
import numpy as np
import pandas as pd
from algorithms import graph_primitives as g
from algorithms.geometry_primitives import rectangles_by_region,rect_witness
from algorithms.nearest_primitives import nearest_minimum,STRtree,shapely
from common import sha,read,write,log,receipt_valid,room

def native(c):
    src=Path(__file__).parent/'algorithms/native/graph_kernel.cpp'
    folder=Path(c['work_root'])/'environment/native';folder.mkdir(exist_ok=True)
    dest=folder/'graph_kernel.so';receipt=folder/'BUILD.json'
    version=subprocess.run(['g++','--version'],capture_output=True,text=True,check=True).stdout
    inputs=dict(source_sha256=sha(src),compiler=version,flags=['-O3','-std=c++17','-shared','-fPIC'])
    if not receipt_valid(receipt,inputs):
        tmp=dest.with_suffix('.pending.so')
        subprocess.run(['g++',*inputs['flags'],str(src),'-o',str(tmp)],check=True)
        ctypes.CDLL(str(tmp));tmp.replace(dest)
        write(receipt,dict(passed=True,inputs=inputs,artifacts={dest.name:sha(dest)}))
    g.KERNEL_PATH=dest
    from union_geometry import configure
    configure(c)
    return receipt

def schema(ap_keys=()):
    """Predeclared complete rooted-state coordinates; training filters stay later."""
    keys=[];roots=[];cg=[]
    for block in range(9):
        for state in range(20):
            root=len(roots);roots.append((block,state))
            others=((s,) for s in range(20)) if block%3==0 else itertools.combinations_with_replacement(range(20),2)
            for ss in others:keys.append((block,state,*ss));cg.append(root)
    return SimpleNamespace(nf=len(keys),ng=len(roots),keys=keys,roots=roots,lut={k:i for i,k in enumerate(keys)},
        rootmap={k:i for i,k in enumerate(roots)},cg=np.array(cg,int),keypos={int(k):i for i,k in enumerate(ap_keys)})

class Rectangles:
    """Derive exact run decomposition lazily; bounded cache of 64 patches."""
    def __init__(self,source):self.source=source;self.cache=OrderedDict()
    def __getitem__(self,i):
        i=int(i)
        if self.source.layout is not None:
            offsets=self.source.layout['offsets'];return self.source.layout['rectangles'][offsets[i]:offsets[i+1]].astype(np.int64)
        if i not in self.cache:
            rr,cc=self.source.xy[i];mask=self.source.mask(i)
            self.cache[i]=rectangles_by_region(np.where(mask,0,-1).astype(np.int32),(cc*224,rr*224,(cc+1)*224,(rr+1)*224))[0]
        self.cache.move_to_end(i)
        while len(self.cache)>64:self.cache.popitem(last=False)
        return self.cache[i]

class Support(g.Source):
    def __init__(self,patient,frame,mask_reader,cache=None,c=None,layout=None):
        self.patient=str(patient);self.pi=0;self.frame=frame;self.mask=mask_reader
        self.ds=schema();self.ids=frame.patch_id.to_numpy(str)
        assert not frame.patch_id.duplicated().any()
        self.xy=frame[['global_grid_row','global_grid_column']].to_numpy(int)
        self.pixels=frame.effective_support_pixels.to_numpy(np.int64)
        self.states=np.zeros(len(frame),np.int32);self.lookup={tuple(v):i for i,v in enumerate(self.xy)}
        assert len(self.lookup)==len(frame) and len(frame)>0
        self.layout=layout;self.rectangles=Rectangles(self);self.union_rect_cache={};self.threshold_pair_cache={};self.support_bbox_cache={}
        self.cache=Path(cache) if cache else None;self.config=c
        if self.cache:self.cache.mkdir(exist_ok=True,parents=True)
        if layout is not None:
            self.stats=layout['stats'];self.boundary=layout['boundary'];b=layout['boxes']
            bbox=[b[:,0].min(),b[:,1].min(),b[:,2].max(),b[:,3].max()];self.support_hash=layout['support_hash']
            assert np.array_equal(self.stats[:,0],self.pixels)
        else:
            self.stats=np.zeros((len(frame),3),np.int64);self.boundary=np.zeros((len(frame),4,224),bool);bbox=[10**12,10**12,0,0];support_hash=hashlib.sha256()
            for i,(rr,cc) in enumerate(self.xy):
                mask=self.mask(i);yy,xx=np.nonzero(mask);assert len(xx)==self.pixels[i]
                support_hash.update(np.packbits(mask,bitorder='little').tobytes())
                self.stats[i]=[len(xx),int((2*(cc*224+xx)+1).sum()),int((2*(rr*224+yy)+1).sum())]
                self.boundary[i]=[mask[:,0],mask[:,-1],mask[0],mask[-1]]
                bbox=[min(bbox[0],cc*224+int(xx.min())),min(bbox[1],rr*224+int(yy.min())),max(bbox[2],cc*224+int(xx.max())+1),max(bbox[3],rr*224+int(yy.max())+1)]
                if i%4000==0:log('GEOMETRY_SUPPORT',patient=self.patient,patch=i,total=len(frame))
            self.support_hash=support_hash.hexdigest()
        self.contact={}
        for (rr,cc),a in self.lookup.items():
            for ij,l,r in [((rr,cc+1),1,0),((rr+1,cc),3,2)]:
                b=self.lookup.get(ij)
                if b is not None:
                    length=int((self.boundary[a,l]&self.boundary[b,r]).sum())
                    if length:self.contact[tuple(sorted((a,b)))]=length
        self.edges=np.array(sorted(self.contact),np.int64).reshape(-1,2)
        # Full coarse grid covering exact support, including empty windows.
        xmin,ymin,xmax,ymax=bbox
        imin,imax=(xmin-672)//448+1,(xmax+223)//448
        jmin,jmax=(ymin-672)//448+1,(ymax+223)//448
        coords=[(i,j) for i in range(imin,imax+1) for j in range(jmin,jmax+1)]
        self.coarse_nw=len(coords)
        # Nonoverlapping AP windows may include positive-support boundary windows.
        apcoords=sorted({(2*((int(cc)+1)//4),2*((int(rr)+1)//4)) for rr,cc in self.xy})
        known=set(coords);coords.extend(x for x in apcoords if x not in known)
        self.windows=[dict(window_id=f'{self.patient}__i{i}_j{j}',i=i,j=j,x0=-224+448*i,y0=-224+448*j,x1=672+448*i,y1=672+448*j,status='complete') for i,j in coords]
        apcoords=set(apcoords);self.ap_window_set={w for w,ij in enumerate(coords) if ij in apcoords}
        self.window_patches={};self.window_pairs={};pairs=set()
        for w,win in enumerate(self.windows):
            ps=sorted(self.lookup[(rr,cc)] for rr in range(win['y0']//224,win['y1']//224) for cc in range(win['x0']//224,win['x1']//224) if (rr,cc) in self.lookup)
            assert len(ps)<=16
            self.window_patches[w]=np.array(ps,int);ab=list(itertools.combinations(ps,2))
            self.window_pairs[w]=np.asarray(ab,int).reshape(-1,2);pairs.update(ab)
        self.all_pairs=sorted(pairs);self.geometry={}

    def rectangles_iter(self):
        for i in range(len(self.xy)):yield self.rectangles[i]

    def original_threshold_decision(self,patches_a,patches_b):
        # Only the exact integer run sweep is accelerated. The original GEOS
        # candidate gate, integer distance, run ordering and cache keys remain.
        from union_geometry import coalesced_union_rectangles
        key=(tuple(patches_a),tuple(patches_b))
        if key not in self.threshold_pair_cache:
            for patches in key:
                if patches not in self.union_rect_cache:self.union_rect_cache[patches]=coalesced_union_rectangles([self.rectangles[p] for p in patches])
            result=nearest_minimum(self.union_rect_cache[key[0]],self.union_rect_cache[key[1]],224)
            self.threshold_pair_cache[key]=None if result is None else int(result[0])
        return self.threshold_pair_cache[key]

    def support_bbox(self,patches):
        if self.layout is None:return super().support_bbox(patches)
        b=self.layout['boxes'][list(patches)]
        return (int(b[:,0].min()),int(b[:,1].min()),int(b[:,2].max()),int(b[:,3].max()))

    def geometry_inputs(self):
        import inspect
        return dict(mapping_sha256=hashlib.sha256(self.ids.tobytes()+self.xy.tobytes()+self.pixels.tobytes()).hexdigest(),
            support_stats_sha256=g.ah(self.stats),support_sha256=self.support_hash,
            pair_algorithm_sha256=hashlib.sha256(inspect.getsource(type(self).primitives).encode()).hexdigest(),reference_sha256=sha(Path(g.__file__)))

    def primitives(self):
        inputs=self.geometry_inputs()
        path=self.cache/'geometry.npz' if self.cache else None;receipt=self.cache/'GEOMETRY_COMPLETE.json' if self.cache else None
        if receipt and receipt_valid(receipt,inputs):
            with np.load(path) as a:
                for pair,value in zip(a['pairs'],a['values']):self.geometry[tuple(map(int,pair))]=(int(value[0]),int(value[1]),(),False)
            assert sorted(self.geometry)==self.all_pairs;return
        boxes=[self.support_bbox((i,)) for i in range(len(self.xy))]
        trees=OrderedDict();start=time.monotonic()
        for k,(a,b) in enumerate(self.all_pairs):
            contact=self.contact.get((a,b),0)
            if contact:value=(contact,0,(),False)
            elif rect_witness(boxes[a],boxes[b])[0]>224**2:value=(0,-1,(),False)
            else:
                if b not in trees:
                    v=self.rectangles[b];trees[b]=STRtree(shapely.box(v[:,0],v[:,1],v[:,2],v[:,3]))
                trees.move_to_end(b)
                while len(trees)>64:trees.popitem(last=False)
                result=nearest_minimum(self.rectangles[a],self.rectangles[b],224,trees[b])
                value=(0,-1,(),False) if result is None else (0,int(result[0]),(),False)
            self.geometry[(a,b)]=value
            if k%20000==0:
                if self.config:room(self.config)
                log('PAIR_GEOMETRY',patient=self.patient,pairs=k,total=len(self.all_pairs))
        if path:
            tmp=path.with_suffix('.pending.npz')
            np.savez_compressed(tmp,pairs=np.asarray(self.all_pairs,np.int32).reshape(-1,2),values=np.asarray([v[:2] for v in self.geometry.values()],np.int32).reshape(-1,2))
            tmp.replace(path)
            write(receipt,dict(passed=True,inputs=inputs,artifacts={path.name:sha(path)},seconds=time.monotonic()-start,patches=len(self.xy),pairs=len(self.all_pairs)))

    def rebuild(self,labels,tag,ds=None):
        from operators import auxiliary
        if ds is not None:self.ds=ds
        # Label-dependent graph and all measurements are rebuilt from scratch.
        result=super().rebuild(labels,tag)
        ap_windows={}
        for keys,masks in result.base_ap.values():
            for key in np.unique(keys):ap_windows[int(key)]=ap_windows.get(int(key),0)+1
        result.base_features.update(D_area_mm2=float(self.pixels.sum())*.25/1e6,AP_nwindows=len(self.ap_window_set),AP_window_counts=ap_windows,**auxiliary(result))
        result.input_hash=g.feature_hash(result.base_features)
        # These caches are geometry-only and safe to discard between states.
        self.union_rect_cache.clear()
        if len(self.threshold_pair_cache)>100000:self.threshold_pair_cache.clear()
        self.support_bbox_cache.clear()
        return result

def open_support(c,feature_root):
    import h5py
    root=Path(feature_root);frame=pd.read_parquet(root/'feature_mapping.parquet')
    h=h5py.File(root/'support.h5','r')
    mask=lambda i:np.unpackbits(h['packbits'][i],axis=1,count=224,bitorder='little').astype(bool)
    from support_cache import load
    layout=load(c,root,frame,mask)
    src=Support(frame.patient_id.iloc[0],frame,mask,root/'geometry',c,layout);src.handle=h
    return src
