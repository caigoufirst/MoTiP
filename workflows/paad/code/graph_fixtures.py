"""Independent raster and permutation checks of the migrated graph algorithms."""
from pathlib import Path
from collections import Counter
import ctypes,itertools,time
import numpy as np
import pandas as pd
from graphs import Support,native,schema
from algorithms import graph_primitives as g
from algorithms.geometry_primitives import rectangles_by_region,contact_segments
from algorithms.nearest_primitives import nearest_minimum
from common import write,sha,now,log

def independent_window(src,graph,w):
    win=src.windows[w];x0,y0,x1,y1=[win[k] for k in ['x0','y0','x1','y1']]
    raster=np.full((y1-y0,x1-x0),-1,np.int32)
    for p in src.window_patches[w]:
        rr,cc=src.xy[p];r=rr*224-y0;c=cc*224-x0
        tile=raster[r:r+224,c:c+224];tile[src.mask(p)]=graph.patch_parent[p]
    nodes=np.unique(raster[raster>=0]);assert np.array_equal(nodes,graph.nodes[w])
    rects=rectangles_by_region(raster,(x0,y0,x1,y1));contacts=contact_segments(raster,(x0,y0,x1,y1))
    rr=np.zeros((len(nodes),len(nodes)),np.uint8)
    for i,j in itertools.combinations(range(len(nodes)),2):
        a,b=map(int,(nodes[i],nodes[j]));pair=(a,b)
        if pair in contacts:rr[i,j]=rr[j,i]=1
        elif nearest_minimum(rects[a],rects[b],224) is not None:rr[i,j]=rr[j,i]=2
    assert np.array_equal(rr,graph.matrices[w]),(w,rr,graph.matrices[w])
    # Independently reconstruct footprint pixels from each locus's actual windows.
    return raster

def canonical_ap(states,rr):
    n=len(states);best=None
    for p in itertools.permutations(range(n)):
        ss=tuple(int(states[i]) for i in p);edge=0
        for a,b in itertools.combinations(range(n),2):edge=(edge<<2)|int(rr[p[a],p[b]])
        color=0
        for s in ss:color=(color<<5)|s
        key=(n<<60)|(color<<(n*(n-1)))|edge
        best=key if best is None else min(best,key)
    return best

def run(c):
    native(c);checks=[]
    xy=np.array([(r,col) for r in range(3) for col in range(3)])
    masks=np.ones((9,224,224),bool)
    # Holes and boundary fragments exercise positive support and exact moments.
    masks[0,90:120,60:130]=False;masks[4,30:100,210:]=False;masks[7,0:20,:100]=False
    frame=pd.DataFrame(dict(patch_id=[f'p{i:03d}' for i in range(9)],global_grid_row=xy[:,0],global_grid_column=xy[:,1],effective_support_pixels=masks.sum((1,2))))
    src=Support('synthetic',frame,lambda i:masks[i]);src.primitives()
    labels=np.array([0,1,2,1,2,0,2,0,1],np.int32)
    graph=src.rebuild(labels,'baseline');rasters=[independent_window(src,graph,w) for w in range(len(src.windows))]
    checks.append('all_window_pairs_against_whole_window_raster')
    ref=graph.reference_loci(graph.base_obs.values())
    assert sorted(ref)==sorted(graph.base_loci);checks.append('locus_components_sparse_vs_graph_traversal')
    for locus in graph.base_loci:
        ns=set(p for p in locus[:3] if p>=0);pixels=set()
        for w in locus[6]:
            raster=rasters[w];yy,xx=np.nonzero(np.isin(raster,list(ns)));win=src.windows[w]
            pixels.update(zip((xx+win['x0']).tolist(),(yy+win['y0']).tolist()))
        assert len(pixels)==locus[7]
        assert sum(2*x+1 for x,y in pixels)==locus[8]
        assert sum(2*y+1 for x,y in pixels)==locus[9]
    checks.append('locus_footprint_union_area_and_moments_against_pixel_sets')
    zero=src.rebuild(labels.copy(),'zero');g.compare_features(graph.base_features,zero.base_features)
    assert graph.graph_hash==zero.graph_hash;checks.append('zero_graph_and_features_exact')
    edited=labels.copy();edited[1]=0;changed=src.rebuild(edited,'replace')
    assert changed.np<graph.np and changed.graph_hash!=graph.graph_hash
    for w in range(len(src.windows)):independent_window(src,changed,w)
    checks.append('label_replacement_merges_parents_and_rebuilds_all_pairs')
    restored=edited.copy();restored[1]=labels[1];restore=src.rebuild(restored,'restore')
    g.compare_features(graph.base_features,restore.base_features)
    assert graph.canonical_loci()==restore.canonical_loci() and graph.graph_hash==restore.graph_hash
    checks.append('actual_restore_from_edited_labels_exact')
    empty=src.rebuild(np.zeros(9,np.int32),'no_motifs')
    assert empty.np==1 and empty.base_features['n_loci']==0
    assert not empty.base_features['area'].any();checks.append('zero_locus_means_zero_not_failure')
    # All connected 4/5/6-node subsets in one six-node fixture, independent Python canon.
    states=np.array([0,1,2,0,1,2],np.int32);rr=np.zeros((6,6),np.uint8)
    for a,b in itertools.combinations(range(6),2):rr[a,b]=rr[b,a]=2 if states[a]==states[b] else 1 if (a+b)%2 else 0
    keys,masks_ap=g.APKernal().enumerate(states,rr);expected=[]
    for k in [4,5,6]:
        for ids in itertools.combinations(range(6),k):
            reached={ids[0]}
            for _ in ids:reached|={b for a in reached for b in ids if rr[a,b]}
            if len(reached)==k:expected.append((canonical_ap(states[list(ids)],rr[np.ix_(ids,ids)]),sum(1<<i for i in ids)))
    assert sorted(zip(map(int,keys),map(int,masks_ap)))==sorted(expected)
    checks.append('native_4to6_graphlets_exact_vs_python_permutations')
    result=dict(at=now(),passed=True,checks=checks,number=len(checks),full_training_and_perturbation_fixtures_pending=True,
        sources={p.name:sha(p) for p in [Path(__file__),Path(g.__file__)]})
    write(Path(c['work_root'])/'audit/GRAPH_FIXTURES.json',result);log('GRAPH_FIXTURES',passed=True,checks=len(checks))
