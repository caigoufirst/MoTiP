"""Exact complete local C/P graphs from component labels; all coordinates 0.5 um."""
from collections import defaultdict
from itertools import combinations
import math, json
import numpy as np
import shapely
from shapely.strtree import STRtree

def rectangles_by_region(labels, box):
    """Lossless horizontal runs, vertically coalesced only when identical."""
    x0,y0,x1,y1=map(int,box)
    out=defaultdict(list); active={}
    for y,row in enumerate(labels):
        cuts=np.flatnonzero(np.r_[True,row[1:]!=row[:-1],True])
        current={}
        for a,b in zip(cuts[:-1],cuts[1:]):
            rid=int(row[a])
            if rid<0: continue
            key=(rid,int(a),int(b))
            current[key]=active.pop(key,(x0+int(a),y0+y,x0+int(b),y0+y))[0:3]+(y0+y+1,)
        for (rid,_,_),rect in active.items(): out[rid].append(rect)
        active=current
    for (rid,_,_),rect in active.items(): out[rid].append(rect)
    return {r:np.asarray(v,dtype=np.int64) for r,v in out.items()}

def contact_segments(labels,box):
    """Only shared unit edges strictly inside window; coalesce identical pair runs."""
    x0,y0,_,_=box; result=defaultdict(list)
    for vertical in (True,False):
        a,b=(labels[:,:-1],labels[:,1:]) if vertical else (labels[:-1,:],labels[1:,:])
        hit=(a>=0)&(b>=0)&(a!=b)
        yy,xx=np.nonzero(hit)
        if not len(yy): continue
        lo=np.minimum(a[yy,xx],b[yy,xx]); hi=np.maximum(a[yy,xx],b[yy,xx])
        fixed=xx+1 if vertical else yy+1
        along=yy if vertical else xx
        order=np.lexsort((along,fixed,hi,lo))
        lo,hi,fixed,along=lo[order],hi[order],fixed[order],along[order]
        starts=np.flatnonzero(np.r_[True,(lo[1:]!=lo[:-1])|(hi[1:]!=hi[:-1])|(fixed[1:]!=fixed[:-1])|(along[1:]!=along[:-1]+1)])
        stops=np.r_[starts[1:],len(lo)]
        for u,v in zip(starts,stops):
            f=int(fixed[u]); s=int(along[u]); e=int(along[v-1])+1
            seg=[x0+f,y0+s,x0+f,y0+e] if vertical else [x0+s,y0+f,x0+e,y0+f]
            result[(int(lo[u]),int(hi[u]))].append(seg)
    return result

def rect_witness(a,b):
    """Lexicographically least (ax,ay,bx,by) closest endpoints of rectangles."""
    aa=[]; bb=[]; continuum=False
    for low,high in ((0,2),(1,3)):
        if a[high]<b[low]: aa.append(int(a[high])); bb.append(int(b[low]))
        elif b[high]<a[low]: aa.append(int(a[low])); bb.append(int(b[high]))
        else:
            k=max(int(a[low]),int(b[low])); aa.append(k); bb.append(k)
            continuum |= min(a[high],b[high])>k
    w=tuple(aa+bb)
    return (w[0]-w[2])**2+(w[1]-w[3])**2,w,continuum

def nearest_rectangles(a,b,threshold=224,tree=None):
    """STRtree is conservative search; predicate/witness verified with exact integers."""
    if tree is None: tree=STRtree(shapely.box(b[:,0],b[:,1],b[:,2],b[:,3]))
    ga=shapely.box(a[:,0],a[:,1],a[:,2],a[:,3])
    indices=tree.query_nearest(ga,max_distance=float(threshold),all_matches=True)
    if indices.size==0: return None
    best=None; representative=None; tie=False
    for ia,ib in indices.T:
        d,w,continuum=rect_witness(a[ia],b[ib])
        if d>threshold**2: continue
        if best is None or d<best: best=d; representative=w; tie=continuum
        elif d==best:
            tie |= continuum or w!=representative
            representative=min(representative,w)
    return None if best is None else (best,representative,bool(tie))

def bridge_attributes(w,labels,box,states,a,b):
    x0,y0,x1,y1=box; ax,ay,bx,by=w; dx=bx-ax; dy=by-ay
    dist=math.hypot(dx,dy)
    result={'D_complement_length_px':0.,'third_region_length_px':0.,'third_region_states':{},
            'QC_length_px':None,'missing_data_length_px':None,
            'source_attribution_status':'not_computed; D complement is not classified as QC or missing',
            'applies_to':'representative_bridge_only'}
    if dist==0: return result
    cuts={0.,1.}
    if dx:
        for x in range(min(ax,bx)+1,max(ax,bx)): cuts.add((x-ax)/dx)
    if dy:
        for y in range(min(ay,by)+1,max(ay,by)): cuts.add((y-ay)/dy)
    cuts=sorted(cuts)
    for t,u in zip(cuts[:-1],cuts[1:]):
        mid=(t+u)/2; x=int(math.floor(ax+dx*mid))-x0; y=int(math.floor(ay+dy*mid))-y0
        # A segment on the outer frame has no unique half-open square owner.
        if not (0<=y<labels.shape[0] and 0<=x<labels.shape[1]):
            result['D_complement_length_px']=None; result['third_region_length_px']=None
            result['third_region_states']=None; result['source_attribution_status']='bridge_on_window_frame_owner_unresolved'; return result
        rid=int(labels[y,x]); length=(u-t)*dist
        if rid<0: result['D_complement_length_px']+=length
        elif rid not in (a,b):
            result['third_region_length_px']+=length
            s=str(states[rid]); result['third_region_states'][s]=result['third_region_states'].get(s,0.)+length
    return result

def junction_events(labels,box,contacts):
    """Three pairwise positive contacts meeting at complete 2x2 support vertex."""
    x0,y0,_,_=box
    a,b,c,d=labels[:-1,:-1],labels[:-1,1:],labels[1:,:-1],labels[1:,1:]
    valid=(a>=0)&(b>=0)&(c>=0)&(d>=0)
    changed=valid&((a!=b)|(a!=c))
    yy,xx=np.nonzero(changed); out=[]
    for y,x in zip(yy,xx):
        tl,tr,bl,br=map(int,(a[y,x],b[y,x],c[y,x],d[y,x])); nodes=tuple(sorted({tl,tr,bl,br}))
        if len(nodes)!=3: continue
        pairs={tuple(sorted(p)) for p in ((tl,tr),(tl,bl),(tr,br),(bl,br)) if p[0]!=p[1]}
        if len(pairs)==3:
            out.append({'x_px':x0+int(x)+1,'y_px':y0+int(y)+1,'region_ids':nodes,'complete_adjacent_D':True})
    return out

def build_window(pixel_regions,states,box_px,threshold_px=224):
    labels=np.asarray(pixel_regions,dtype=np.int32); box=tuple(map(int,box_px))
    assert labels.shape==(box[3]-box[1],box[2]-box[0])
    ids,counts=np.unique(labels[labels>=0],return_counts=True)
    nodes={int(r):int(n) for r,n in zip(ids,counts)}
    segments=contact_segments(labels,box); edges=[]
    for (a,b),segs in sorted(segments.items()):
        assert states[a]!=states[b], 'same-state contact must be merged globally'
        length=sum(abs(s[2]-s[0])+abs(s[3]-s[1]) for s in segs)
        edges.append({'a':a,'b':b,'relation':'C','length_px':length,'distance_sq':0,
                      'witness_json':json.dumps({'segments_px':segs},separators=(',',':'))})
    rects=rectangles_by_region(labels,box) if len(nodes)>1 else {}
    boxes={r:(int(v[:,0].min()),int(v[:,1].min()),int(v[:,2].max()),int(v[:,3].max())) for r,v in rects.items()}
    trees={}
    candidate_count=0; bbox_excluded=0; exact_excluded=0
    for a,b in combinations(sorted(nodes),2):
        if (a,b) in segments: continue
        d,_,_=rect_witness(boxes[a],boxes[b])
        if d>threshold_px**2: bbox_excluded+=1; continue
        candidate_count+=1
        if b not in trees:
            v=rects[b]; trees[b]=STRtree(shapely.box(v[:,0],v[:,1],v[:,2],v[:,3]))
        result=nearest_rectangles(rects[a],rects[b],threshold_px,trees[b])
        if result is None: exact_excluded+=1; continue
        distance,w,tie=result
        witness={'endpoints_px':w,'tie':tie,'tie_rule':'lexicographic (ax,ay,bx,by), endpoint a is lesser region_id',
                 'point_touch':distance==0,
                 'window_truncated_witness':any((x in (box[0],box[2]) or y in (box[1],box[3])) for x,y in (w[:2],w[2:])),
                 'bridge':bridge_attributes(w,labels,box,states,a,b)}
        edges.append({'a':a,'b':b,'relation':'P','length_px':None,'distance_sq':distance,
                      'witness_json':json.dumps(witness,separators=(',',':'))})
    return {'nodes':nodes,'edges':edges,'junctions':junction_events(labels,box,segments),
            'completeness':{'status':'complete','node_pairs':len(nodes)*(len(nodes)-1)//2,
              'C':len(segments),'distance_candidates':candidate_count,'bbox_excluded':bbox_excluded,
              'exact_distance_excluded':exact_excluded,'unknown_pairs':0}}
