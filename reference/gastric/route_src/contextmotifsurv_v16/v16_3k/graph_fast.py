"""Equivalent engineering acceleration, independently compared before adoption.

All per-region rectangles and Shapely geometries are lossless.  For a target
region one STRtree query batches all candidate source rectangles; integer
distances and lexicographic witnesses still decide every edge and all ties.
"""
from collections import defaultdict
import json
import math

import numpy as np
import shapely
from shapely.strtree import STRtree

from .graph import rectangles_by_region,contact_segments,junction_events,rect_witness


def bridge_attributes_fast(w,labels,box,states,a,b,local_state_lookup=None):
    """Original bridge midpoint ownership and ordered sums, vectorized lookups."""
    x0,y0,x1,y1=box;ax,ay,bx,by=w;dx=bx-ax;dy=by-ay
    dist=math.hypot(dx,dy)
    result={'D_complement_length_px':0.,'third_region_length_px':0.,'third_region_states':{},
      'QC_length_px':None,'missing_data_length_px':None,
      'source_attribution_status':'not_computed; D complement is not classified as QC or missing',
      'applies_to':'representative_bridge_only'}
    if dist==0:return result
    parts=[np.array([0.,1.])]
    if dx:parts.append((np.arange(min(ax,bx)+1,max(ax,bx),dtype=np.float64)-ax)/dx)
    if dy:parts.append((np.arange(min(ay,by)+1,max(ay,by),dtype=np.float64)-ay)/dy)
    cuts=np.unique(np.concatenate(parts));mid=(cuts[:-1]+cuts[1:])/2
    x=np.floor(ax+dx*mid).astype(np.int64)-x0;y=np.floor(ay+dy*mid).astype(np.int64)-y0
    if np.any((x<0)|(x>=labels.shape[1])|(y<0)|(y>=labels.shape[0])):
        result['D_complement_length_px']=None;result['third_region_length_px']=None
        result['third_region_states']=None;result['source_attribution_status']='bridge_on_window_frame_owner_unresolved'
        return result
    owners=labels[y,x];lengths=(cuts[1:]-cuts[:-1])*dist
    outside=owners<0;third=(owners>=0)&(owners!=a)&(owners!=b)
    # accumulate follows the same left-to-right order as the reference loop.
    if np.any(outside):result['D_complement_length_px']=float(np.add.accumulate(lengths[outside])[-1])
    if np.any(third):
        result['third_region_length_px']=float(np.add.accumulate(lengths[third])[-1])
        third_owners=owners[third];third_lengths=lengths[third]
        if local_state_lookup is None:
            colors=np.array([states[int(r)] for r in third_owners],np.int16)
        else:
            local_ids,local_states=local_state_lookup
            colors=local_states[np.searchsorted(local_ids,third_owners)]
        unique,first=np.unique(colors,return_index=True)
        for index in np.argsort(first):
            state=int(unique[index]);result['third_region_states'][str(state)]=float(np.add.accumulate(third_lengths[colors==state])[-1])
    return result


def _nearest_batch_chunk(source_rectangles,source_geometries,source_owners,target_rectangles,target_tree,threshold):
    """Return each owner's exact nearest pair to target, including all ties."""
    if len(source_rectangles)*len(target_rectangles)<=32768:
        # For small exact products, integer array arithmetic is cheaper than
        # entering GEOS.  Every pair remains present, including all closest ties.
        source_index=np.repeat(np.arange(len(source_rectangles)),len(target_rectangles))
        target_index=np.tile(np.arange(len(target_rectangles)),len(source_rectangles))
    else:
        indices=target_tree.query_nearest(source_geometries,max_distance=float(threshold),all_matches=True)
        if indices.size==0:return {}
        source_index,target_index=indices
    a=source_rectangles[source_index];b=target_rectangles[target_index]
    witnesses=np.empty((len(a),4),np.int64);continuum=np.zeros(len(a),bool)
    for low,high in ((0,2),(1,3)):
        a_before=a[:,high]<b[:,low];b_before=b[:,high]<a[:,low]
        overlap=~(a_before|b_before);common=np.maximum(a[:,low],b[:,low])
        witnesses[:,low]=np.where(a_before,a[:,high],np.where(b_before,a[:,low],common))
        witnesses[:,low+2]=np.where(a_before,b[:,low],np.where(b_before,b[:,high],common))
        continuum|=overlap&(np.minimum(a[:,high],b[:,high])>common)
    distance=np.square(witnesses[:,0]-witnesses[:,2])+np.square(witnesses[:,1]-witnesses[:,3])
    owners=source_owners[source_index]
    valid=distance<=threshold**2
    if not valid.any():return {}
    owners,distance,witnesses,continuum=owners[valid],distance[valid],witnesses[valid],continuum[valid]
    unique_owners,inverse=np.unique(owners,return_inverse=True)
    owner_min=np.full(len(unique_owners),threshold**2+1,np.int64)
    np.minimum.at(owner_min,inverse,distance)
    closest=distance==owner_min[inverse]
    owners,distance,witnesses,continuum=owners[closest],distance[closest],witnesses[closest],continuum[closest]
    # Sorted owner/distance/endpoint groups expose only each owner's minima.
    order=np.lexsort((witnesses[:,3],witnesses[:,2],witnesses[:,1],witnesses[:,0],distance,owners))
    owners,distance,witnesses,continuum=owners[order],distance[order],witnesses[order],continuum[order]
    starts=np.flatnonzero(np.r_[True,owners[1:]!=owners[:-1]])
    stops=np.r_[starts[1:],len(owners)];result={}
    for first,last in zip(starts,stops):
        best=int(distance[first]);stop=first+int(np.searchsorted(distance[first:last],best,side='right'))
        w=tuple(map(int,witnesses[first]));tie=bool(np.any(continuum[first:stop]) or np.any(witnesses[first:stop]!=witnesses[first]))
        result[int(owners[first])]=(best,w,tie)
    return result


def nearest_batch(source_rectangles,source_geometries,source_owners,target_rectangles,target_tree,threshold):
    """Bound GEOS all-tie output while preserving every exact closest witness.

    Each source rectangle can match at most every target rectangle. Query
    chunks therefore cap that worst-case result product at 131072 pairs when
    the target itself has at most that many rectangles. A larger target uses
    one source at a time; the remaining upper bound is one finite window's
    <=896*896 exact rectangles, never a whole-WSI array.
    """
    chunk=max(1,131072//max(1,len(target_rectangles)))
    if len(source_rectangles)<=chunk:
        return _nearest_batch_chunk(source_rectangles,source_geometries,source_owners,target_rectangles,target_tree,threshold)
    result={}
    for start in range(0,len(source_rectangles),chunk):
        stop=start+chunk
        current=_nearest_batch_chunk(source_rectangles[start:stop],source_geometries[start:stop],
          source_owners[start:stop],target_rectangles,target_tree,threshold)
        for owner,(distance,witness,tie) in current.items():
            old=result.get(owner)
            if old is None or distance<old[0]:result[owner]=(distance,witness,tie)
            elif distance==old[0]:result[owner]=(distance,min(witness,old[1]),bool(tie or old[2] or witness!=old[1]))
    return result


def build_window(pixel_regions,states,box_px,threshold_px=224):
    labels=np.asarray(pixel_regions,dtype=np.int32);box=tuple(map(int,box_px))
    assert labels.shape==(box[3]-box[1],box[2]-box[0])
    ids,counts=np.unique(labels[labels>=0],return_counts=True)
    nodes={int(r):int(n) for r,n in zip(ids,counts)}
    local_state_lookup=(ids,np.asarray([states[int(r)] for r in ids],np.int16))
    segments=contact_segments(labels,box);edges=[]
    for (a,b),segs in sorted(segments.items()):
        assert states[a]!=states[b], 'same-state contact must be merged globally'
        length=sum(abs(s[2]-s[0])+abs(s[3]-s[1]) for s in segs)
        edges.append({'a':a,'b':b,'relation':'C','length_px':length,'distance_sq':0,
          'witness_json':json.dumps({'segments_px':segs},separators=(',',':'))})
    rects=rectangles_by_region(labels,box) if len(nodes)>1 else {}
    ordered=np.array(sorted(rects),np.int64)
    boxes=np.array([(int(rects[r][:,0].min()),int(rects[r][:,1].min()),int(rects[r][:,2].max()),int(rects[r][:,3].max())) for r in ordered],np.int64)
    geometry={r:shapely.box(v[:,0],v[:,1],v[:,2],v[:,3]) for r,v in rects.items()}
    contact_previous=defaultdict(set)
    for a,b in segments:contact_previous[b].add(a)
    candidate_count=bbox_excluded=exact_excluded=0;proximities={}
    for index,b_raw in enumerate(ordered):
        if index==0:continue
        b=int(b_raw);previous=ordered[:index];abox=boxes[:index];bbox=boxes[index]
        dx=np.maximum(np.maximum(abox[:,0]-bbox[2],bbox[0]-abox[:,2]),0)
        dy=np.maximum(np.maximum(abox[:,1]-bbox[3],bbox[1]-abox[:,3]),0)
        no_contact=~np.isin(previous,list(contact_previous[b]))
        close=dx*dx+dy*dy<=threshold_px**2
        bbox_excluded+=int(np.count_nonzero(no_contact&~close))
        candidates=previous[no_contact&close];candidate_count+=len(candidates)
        if not len(candidates):continue
        source_rectangles=np.concatenate([rects[int(a)] for a in candidates])
        source_geometries=np.concatenate([geometry[int(a)] for a in candidates])
        source_owners=np.concatenate([np.full(len(rects[int(a)]),a,np.int64) for a in candidates])
        result=nearest_batch(source_rectangles,source_geometries,source_owners,rects[b],STRtree(geometry[b]),threshold_px)
        exact_excluded+=len(candidates)-len(result)
        for a,value in result.items():proximities[(a,b)]=value
    for (a,b),(distance,w,tie) in sorted(proximities.items()):
        witness={'endpoints_px':w,'tie':tie,'tie_rule':'lexicographic (ax,ay,bx,by), endpoint a is lesser region_id',
          'point_touch':distance==0,
          'window_truncated_witness':any((x in (box[0],box[2]) or y in (box[1],box[3])) for x,y in (w[:2],w[2:])),
          'bridge':bridge_attributes_fast(w,labels,box,states,a,b,local_state_lookup)}
        edges.append({'a':a,'b':b,'relation':'P','length_px':None,'distance_sq':distance,
          'witness_json':json.dumps(witness,separators=(',',':'))})
    return {'nodes':nodes,'edges':edges,'junctions':junction_events(labels,box,segments),
      'completeness':{'status':'complete','node_pairs':len(nodes)*(len(nodes)-1)//2,
      'C':len(segments),'distance_candidates':candidate_count,'bbox_excluded':bbox_excluded,
      'exact_distance_excluded':exact_excluded,'unknown_pairs':0}}
