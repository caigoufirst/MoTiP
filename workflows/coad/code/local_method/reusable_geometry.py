"""Lossless patch-pair geometry shared across dictionaries and label edits.

Every registered window starts and ends on the 224-pixel patch lattice. It
therefore contains complete qualified patches. A parent is a union of those
patches: contact is the union of positive contacts, and its minimum distance is
the minimum over constituent patch pairs. C takes priority over P. This cache
changes neither the physical graph nor connected induced enumeration.

No state ID, clinical outcome, fitted quantity or patient split enters this
cache. Original raster geometry remains the independent verification path.
"""
from .runtime import *
single_threads()
from collections import defaultdict
from functools import lru_cache
import fcntl
import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree
from .graph_build import prepare
from .graph_core import rectangles_by_region, rect_witness
from .geometry_exact import nearest_inclusive as _nearest_complete_families
from .motif_core import iter_numeric_window, _window_locus_components


def patch_pairs(row, destination=None):
    prepared=prepare(row)
    if prepared.support.origin != (0.,0.):raise ValueError('Cache requires registered origin zero')
    out=writable(destination or WORK/'datasets/patch_geometry_v2'/row['file_id']);out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        identity=dict(support_receipt=artifact(prepared.directory/'COMPLETE.json'),
                      code_sha256=sha(__file__),geometry_sha256=sha(Path(__file__).with_name('geometry.py')),
                      inclusive_query_sha256=sha(Path(__file__).with_name('geometry_exact.py')),
                      contract='complete_patch_pairs_C_priority_P_distance_le_224_v1')
        rp=out/'COMPLETE.json'
        if reusable(rp,identity):return out
        if rp.exists():raise ValueError('Committed patch geometry differs; preserve old cache')
        frame=prepared.frame;rr=frame.global_grid_row.to_numpy(int);cc=frame.global_grid_column.to_numpy(int)
        lookup={(int(r),int(c)):i for i,(r,c) in enumerate(zip(rr,cc))}
        contact={(int(r.patch_a),int(r.patch_b)):int(round(2*r.length_um)) for r in prepared.contacts.itertuples()}
        contact={tuple(sorted(k)):v for k,v in contact.items()}
        @lru_cache(maxsize=512)
        def rectangles(i):
            mask=prepared.support.patch(int(rr[i]),int(cc[i]))
            a=rectangles_by_region(np.where(mask,0,-1).astype(np.int32),(int(cc[i])*224,int(rr[i])*224,int(cc[i]+1)*224,int(rr[i]+1)*224))[0]
            bounds=(int(a[:,0].min()),int(a[:,1].min()),int(a[:,2].max()),int(a[:,3].max()))
            return a,bounds,STRtree(shapely.box(a[:,0],a[:,1],a[:,2],a[:,3]))
        # Reuse only already-positive exact integer pairs from the old cache;
        # missing pairs must be retested with the inclusive candidate query.
        legacy=WORK/'datasets/patch_geometry'/row['file_id'];known={}
        if (legacy/'COMPLETE.json').exists():
            lr=read(legacy/'COMPLETE.json')
            if reusable(legacy/'COMPLETE.json',lr['input']):
                if not pd.read_parquet(legacy/'patches.parquet').patch_id.equals(frame.patch_id):raise ValueError('Legacy patch identity differs')
                for e in pd.read_parquet(legacy/'pairs.parquet').itertuples():
                    known[int(e.patch_a),int(e.patch_b)]=(int(e.relation_code),int(e.distance_sq),int(e.contact_length_px))
        chunks=out/'chunks';chunks.mkdir(exist_ok=True);records=[];paths=[]
        for start in range(0,len(frame),256):
            room();stop=min(start+256,len(frame));name=f'{start:08d}_{stop:08d}'
            cr=chunks/(name+'.json');cp=chunks/(name+'.parquet');ip=dict(identity,start=start,stop=stop)
            if not reusable(cr,ip):
                if cr.exists():raise ValueError('Invalid committed patch pair chunk')
                edges=[];tested=0
                for i in range(start,stop):
                    for dr in range(-2,3):
                        for dc in range(-2,3):
                            j=lookup.get((int(rr[i]+dr),int(cc[i]+dc)))
                            if j is None or j<=i:continue
                            # Closed patch boxes already exclude every farther pair.
                            if max(0,abs(dr)-1)**2+max(0,abs(dc)-1)**2>1:continue
                            tested+=1;pair=(i,j)
                            if pair in contact:
                                edges.append((i,j,1,0,contact[pair]));continue
                            if pair in known:
                                edges.append((i,j,*known[pair]));continue
                            a,ba,_=rectangles(i);b,bb,tree=rectangles(j)
                            if rect_witness(ba,bb)[0]>224**2:continue
                            nearest=_nearest_complete_families(a,b,224,tree)
                            if nearest is not None:edges.append((i,j,2,int(nearest[0]),0))
                pd.DataFrame(edges,columns=['patch_a','patch_b','relation_code','distance_sq','contact_length_px']).to_parquet(cp,index=False)
                atomic_json(cr,dict(passed=True,input=ip,artifacts=[artifact(cp)],tested_near_pairs=tested,at=now()))
            records.append(read(cr));paths.append(cp)
            log('patch_geometry',patient_id=row['patient_id'],done=stop,total=len(frame))
        all_edges=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
        if all_edges.duplicated(['patch_a','patch_b']).any():raise AssertionError('Duplicate physical patch pair')
        all_edges.to_parquet(out/'pairs.parquet',index=False)
        frame[['patch_id','global_grid_row','global_grid_column','effective_support_pixels']].to_parquet(out/'patches.parquet',index=False)
        atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(out/'pairs.parquet'),artifact(out/'patches.parquet')],
                           patches=len(frame),edges=len(all_edges),tested_near_pairs=sum(r['tested_near_pairs'] for r in records),
                           excluded_far_pairs_proven_by_closed_patch_box_bound=True,at=now()))
        return out


class CachedGeometry:
    def __init__(self,task,cache_directory):
        self.task=task;self.cache=Path(cache_directory);receipt=read(self.cache/'COMPLETE.json')
        if not reusable(self.cache/'COMPLETE.json',receipt['input']):raise ValueError('Unverified immutable patch-pair cache')
        self.frame=pd.read_parquet(task['parent_patch_mapping']);base=pd.read_parquet(self.cache/'patches.parquet')
        cols=['patch_id','global_grid_row','global_grid_column','effective_support_pixels']
        if not self.frame[cols].reset_index(drop=True).equals(base.reset_index(drop=True)):raise ValueError('Patch geometry identity/order mismatch')
        self.parents=self.frame.region_id.to_numpy(int);self.labels=self.frame.final_global_state.to_numpy(int)
        self.area=self.frame.effective_support_pixels.to_numpy(np.int64)
        self.lookup={(int(r.global_grid_row),int(r.global_grid_column)):i for i,r in enumerate(self.frame.itertuples())}
        self.edges=defaultdict(dict)
        for e in pd.read_parquet(self.cache/'pairs.parquet').itertuples():
            self.edges[int(e.patch_a)][int(e.patch_b)]=(int(e.relation_code),int(e.distance_sq),int(e.contact_length_px))

    def window(self,box):
        x0,y0,x1,y1=map(int,box)
        if any(v%224 for v in box) or x1-x0!=896 or y1-y0!=896:raise ValueError('Lossless cache applies only to complete lattice-aligned windows')
        ids=[self.lookup[r,c] for r in range(y0//224,y1//224) for c in range(x0//224,x1//224) if (r,c) in self.lookup]
        present=set(ids);nodes=defaultdict(int);states={};pairs={}
        for i in ids:
            p=int(self.parents[i]);nodes[p]+=int(self.area[i]);states[p]=int(self.labels[i])
            for j,(code,distance,length) in self.edges[i].items():
                if j not in present:continue
                q=int(self.parents[j])
                if p==q:continue
                a,b=sorted((p,q));key=(a,b)
                old=pairs.get(key)
                if old is None:pairs[key]=[code,distance,length]
                elif code==1:pairs[key]=[1,0,old[2]+length]
                elif old[0]!=1:old[1]=min(old[1],distance)
        for (a,b),(code,_,_) in pairs.items():
            if code==1 and states[a]==states[b]:raise ValueError('Contacting same-state parents must be merged globally')
        edges=[dict(a=a,b=b,relation='C' if v[0]==1 else 'P',distance_sq=v[1],length_px=v[2] if v[0]==1 else None) for (a,b),v in sorted(pairs.items())]
        return dict(nodes=dict(nodes),states=states,edges=edges,completeness=dict(status='complete',unknown_pairs=0))


def windows_from_cache(task,destination,cache_directory,relation_overrides=None):
    """Optional P->0 intervention is scoped to physical original parent pairs."""
    out=writable(destination);out.mkdir(parents=True,exist_ok=True);cache=CachedGeometry(task,cache_directory)
    ww=pd.read_parquet(Path(task['parent_region_dir'])/'windows.parquet').to_dict('records')
    overrides={tuple(sorted(map(int,p))):int(v) for p,v in (relation_overrides or {}).items()}
    if any(v not in (0,2) for v in overrides.values()):raise ValueError('Only deletion/restoration of registered P is permitted')
    identity=dict(parent_receipt=artifact(Path(task['parent_region_dir'])/'COMPLETE.json'),cache_receipt=artifact(Path(cache_directory)/'COMPLETE.json'),
                  adapter_sha256=sha(__file__),enumeration_sha256=sha(Path(__file__).with_name('motif_core.py')),
                  relation_overrides=[list(k)+[v] for k,v in sorted(overrides.items())])
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(rp)
    if rp.exists():raise ValueError('Committed window state changed; immutable state destination required')
    chunks=out/'chunks';chunks.mkdir(exist_ok=True);allpaths=[];seen=set()
    for start in range(0,len(ww),32):
        room();stop=min(start+32,len(ww));cid=f'{start:08d}_{stop:08d}';cp=chunks/(cid+'.json');ip=dict(identity,start=start,stop=stop)
        if not reusable(cp,ip):
            if cp.exists():raise ValueError('Committed graph chunk failed checksum')
            obs=[];edges=[];nodes=[];local_seen=set()
            for wi in range(start,stop):
                w=ww[wi];g=cache.window(tuple(w[k] for k in ['x0_px','y0_px','x1_px','y1_px']))
                relations={}
                for e in g['edges']:
                    pair=(e['a'],e['b']);rel=e['relation']
                    if pair in overrides:
                        if rel!='P':raise ValueError('Relation intervention encountered original C; no silent C deletion')
                        local_seen.add(pair)
                        if overrides[pair]==0:continue
                    relations[pair]=rel
                obs.extend(iter_numeric_window(g['states'],relations,wi))
                nodes.extend(dict(window=wi,parent=p,state=g['states'][p],area_px=n) for p,n in g['nodes'].items())
                edges.extend(dict(window=wi,a=a,b=b,relation=v) for (a,b),v in relations.items())
            op=chunks/(cid+'.npy');np.save(op,np.concatenate(obs) if obs else np.empty((0,8),np.int64),allow_pickle=False)
            ep=chunks/(cid+'_edges.parquet');pd.DataFrame(edges,columns=['window','a','b','relation']).to_parquet(ep,index=False)
            npth=chunks/(cid+'_nodes.parquet');pd.DataFrame(nodes,columns=['window','parent','state','area_px']).to_parquet(npth,index=False)
            atomic_json(cp,dict(passed=True,input=ip,artifacts=[artifact(p) for p in (op,ep,npth)],overridden_pairs=sorted(local_seen),at=now()))
        seen.update(tuple(p) for p in read(cp).get('overridden_pairs',[]));allpaths.append(chunks/(cid+'.npy'))
    if set(overrides)-seen:raise ValueError('Requested physical relation absent from complete original windows')
    values=[np.load(p,allow_pickle=False) for p in allpaths];obs=np.concatenate(values) if values else np.empty((0,8),np.int64)
    if len(obs):ordered,labels,first,counts=_window_locus_components(obs,ww)
    else:ordered=obs;labels=np.empty(0,np.int32);first=np.empty(0,np.int64);counts=np.empty(0,np.int64)
    paths=[]
    for name,a in dict(observations=ordered,locus_labels=labels,locus_first_observation=first,locus_observation_counts=counts).items():
        p=out/(name+'.npy');np.save(p,a,allow_pickle=False);paths.append(p)
    result=dict(passed=True,input=identity,artifacts=[artifact(p) for p in paths],window_count=len(ww),observations=len(obs),physical_loci=len(first),
                includes_exact_AP_4_5_6=False,full_model_measurement_complete=False,at=now())
    atomic_json(rp,result);return result
