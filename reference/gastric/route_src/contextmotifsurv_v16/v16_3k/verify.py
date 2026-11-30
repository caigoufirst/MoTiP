"""Independent, bounded geometry and induced graphlet checks for V16-3K.

The small oracle expands actual unit squares.  It does not use production RLE
rectangles, spatial indexes, canonicalization or graphlet enumeration.  Units
are integer 0.5 micrometre lattice coordinates; no tolerance changes an edge.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sqlite3
from .witness import loads_witness

import numpy as np

VIEWS = ("contact_only", "proximity_only", "typed_union")


def four_components(pixels):
    """Flood-fill sparse (x,y)->state pixels, independently of patch CCL."""
    left = set(pixels)
    result = []
    while left:
        start = min(left, key=lambda p: (p[1], p[0]))
        left.remove(start)
        pending, component = [start], {start}
        while pending:
            x, y = pending.pop()
            for q in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if q in left and pixels[q] == pixels[start]:
                    left.remove(q)
                    pending.append(q)
                    component.add(q)
        result.append((pixels[start], component))
    return result


def _boundary_segments(pixels):
    segments = []
    for x, y in pixels:
        for q, segment in (((x-1, y), (x,y,x,y+1)),
                           ((x+1, y), (x+1,y,x+1,y+1)),
                           ((x, y-1), (x,y,x+1,y)),
                           ((x, y+1), (x,y+1,x+1,y+1))):
            if q not in pixels:
                segments.append(segment)
    return segments


def direct_segment_distance(left, right):
    """All segment pairs, exact integer squared distances and tie witnesses."""
    best, witnesses = None, set()
    for a in left:
        for b in right:
            ax0, ax1 = sorted((a[0], a[2])); ay0, ay1 = sorted((a[1], a[3]))
            bx0, bx1 = sorted((b[0], b[2])); by0, by1 = sorted((b[1], b[3]))
            if ax1 < bx0: xa, xb = ax1, bx0
            elif bx1 < ax0: xa, xb = ax0, bx1
            else: xa = xb = max(ax0, bx0)
            if ay1 < by0: ya, yb = ay1, by0
            elif by1 < ay0: ya, yb = ay0, by1
            else: ya = yb = max(ay0, by0)
            distance = (xa-xb)**2 + (ya-yb)**2
            witness = (xa, ya, xb, yb)
            if best is None or distance < best:
                best, witnesses = distance, {witness}
            elif distance == best:
                witnesses.add(witness)
    return best, min(witnesses) if witnesses else None, len(witnesses) > 1


def direct_window_oracle(pixel_regions, states, box_px, threshold_px=224):
    """Direct unit-square oracle. Raster box is (x0,y0,x1,y1)."""
    x0, y0, x1, y1 = map(int, box_px)
    arr = np.asarray(pixel_regions)
    assert arr.shape == (y1-y0, x1-x0)
    nodes = defaultdict(set)
    for iy, ix in zip(*np.nonzero(arr >= 0)):
        nodes[int(arr[iy, ix])].add((int(ix)+x0, int(iy)+y0))
    boundary = {r: _boundary_segments(p) for r,p in nodes.items()}
    edges = {}
    for a, b in combinations(sorted(nodes), 2):
        contact = []
        for x,y in nodes[a]:
            for q, segment in (((x-1,y),(x,y,x,y+1)), ((x+1,y),(x+1,y,x+1,y+1)),
                               ((x,y-1),(x,y,x+1,y)), ((x,y+1),(x,y+1,x+1,y+1))):
                if q in nodes[b]: contact.append(segment)
        if contact:
            edges[(a,b)] = {"relation":"C", "length_px":len(contact), "distance_sq":0}
        else:
            distance, witness, tie = direct_segment_distance(boundary[a], boundary[b])
            if distance <= threshold_px**2:
                edges[(a,b)] = {"relation":"P", "length_px":0, "distance_sq":distance,
                                "witness":witness, "tie":tie, "point_touch":distance == 0,
                                "window_truncated_witness":any(
                                    witness[k] in ((x0,x1) if k%2 == 0 else (y0,y1))
                                    for k in range(4))}
    return {"nodes":{r:len(p) for r,p in nodes.items()}, "edges":edges,
            "junctions":direct_junctions(arr, box_px)}


def direct_junctions(arr, box_px):
    """A fully observed grid vertex has four squares and exactly three owners."""
    x0,y0,_,_ = box_px
    out = []
    for iy in range(1, arr.shape[0]):
        for ix in range(1, arr.shape[1]):
            owners = tuple(map(int, (arr[iy-1,ix-1],arr[iy-1,ix],arr[iy,ix-1],arr[iy,ix])))
            distinct = set(owners)
            if min(distinct) < 0 or len(distinct) != 3: continue
            contact = {tuple(sorted((owners[a],owners[b]))) for a,b in ((0,1),(0,2),(1,3),(2,3))
                       if owners[a] != owners[b]}
            if len(contact) == 3:
                out.append((ix+x0,iy+y0,tuple(sorted(distinct))))
    return out


def semantic_key(nodes, states, relations, view):
    """Canonical content using structural center/leaf roles, not permutations."""
    pairs = {tuple(sorted(p)):e for p,e in relations.items()
             if e and (view == "typed_union" or e == ("C" if view == "contact_only" else "P"))}
    nodes = tuple(nodes)
    relevant = {p:e for p,e in pairs.items() if set(p) <= set(nodes)}
    if len(nodes) == 2:
        if len(relevant) != 1: return None
        return (view,2,"dyad",tuple(sorted(states[n] for n in nodes)),next(iter(relevant.values())))
    if len(relevant) < 2: return None
    if len(relevant) == 2:
        degrees = Counter(n for p in relevant for n in p)
        center = next(n for n in nodes if degrees[n] == 2)
        leaves = tuple(sorted((states[n],relevant[tuple(sorted((n,center)))]) for n in nodes if n != center))
        return (view,3,"open_path",states[center],leaves)
    # A triangle vertex is colored by S and its opposite edge.  On three
    # vertices this fully describes all six allowed node relabelings.
    vertices = []
    for n in nodes:
        other = tuple(sorted(set(nodes)-{n}))
        vertices.append((states[n],relevant[other]))
    return (view,3,"triangle",tuple(sorted(vertices)))


def brute_graphlets(nodes, states, edge_map):
    """Visit every 2/3-node combination; each induced view is separate."""
    result = {}
    relations = {p:(e["relation"] if isinstance(e,dict) else e) for p,e in edge_map.items()}
    for view in VIEWS:
        for order in (2,3):
            for chosen in combinations(sorted(nodes),order):
                key = semantic_key(chosen,states,relations,view)
                if key is not None: result[(view,chosen)] = key
    return result


def _raster(pixels, box):
    x0,y0,x1,y1 = box
    arr = np.full((y1-y0,x1-x0),-1,np.int32)
    for (x,y),r in pixels.items():
        if x0 <= x < x1 and y0 <= y < y1: arr[y-y0,x-x0] = r
    return arr


def _fixture_cases():
    # Very small sparse cases at the actual threshold, including long geometry
    # whose centroids fail although physical boundaries are close.
    yield "exact_112um_boundary",{(0,0):0,(225,0):1},(0,0,227,2),{0:2,1:14}
    yield "above_112um_boundary",{(0,0):0,(226,0):1},(0,0,228,2),{0:2,1:14}
    yield "diagonal_point_is_P",{(0,0):0,(1,1):1},(0,0,3,3),{0:2,1:2}
    yield "positive_shared_edge_is_C",{(0,0):0,(1,0):1},(0,0,3,2),{0:2,1:14}
    yield "zero_area_outside_node_dropped",{(-1,0):0,(0,0):1},(0,0,3,2),{0:2,1:14}
    yield "outside_branch_does_not_shorten_P",{(-1,0):0,(0,226):0,(1,0):1},(0,0,3,228),{0:2,1:14}
    pixels = {(x,0):0 for x in range(600)}; pixels[(824,0)] = 1
    yield "long_region_centroid_irrelevant",pixels,(0,0,826,2),{0:2,1:14}
    yield "three_way_vertex",{(0,0):0,(1,0):1,(0,1):2,(1,1):2},(0,0,2,2),{0:2,1:14,2:16}
    yield "four_way_vertex_not_junction",{(0,0):0,(1,0):1,(0,1):2,(1,1):3},(0,0,2,2),{0:2,1:14,2:16,3:5}
    yield "hole_vertex_not_junction",{(0,0):0,(1,0):1,(0,1):2},(0,0,2,2),{0:2,1:14,2:16}
    # Each pair contacts, with no shared three-region vertex.
    yield "remote_CCC_not_junction",{(0,0):0,(1,0):1,(4,0):1,(5,0):2,(8,0):2,(9,0):0},(0,0,10,2),{0:2,1:14,2:16}
    yield "two_actual_junction_positions",{(0,0):0,(1,0):1,(0,1):2,(1,1):2,
                                          (4,0):0,(5,0):1,(4,1):2,(5,1):2},(0,0,6,2),{0:2,1:14,2:16}


def compare_window_result(expected, actual):
    if isinstance(actual, tuple):
        nodes,edges,junctions = actual
        actual = {"nodes":nodes,"edges":edges,"junctions":junctions}
    got_edges = actual["edges"]
    if not isinstance(got_edges,dict):
        got_edges = {tuple(sorted((int(e["a"]),int(e["b"])))):e for e in got_edges}
    difference = []
    got_nodes = {int(k):int(v) for k,v in actual["nodes"].items()}
    if got_nodes != expected["nodes"]: difference.append("nodes_or_areas")
    if set(got_edges) != set(expected["edges"]): difference.append("edge_pair_set")
    for pair,e in expected["edges"].items():
        if pair not in got_edges: continue
        g = got_edges[pair]
        if e["relation"] != g["relation"]: difference.append(f"relation:{pair}")
        field = "length_px" if e["relation"] == "C" else "distance_sq"
        if e[field] != g[field]: difference.append(f"{field}:{pair}:{e[field]}!={g[field]}")
        if e["relation"] == "P":
            witness = json.loads(g["witness_json"])
            if tuple(witness["endpoints_px"]) != e["witness"]:
                difference.append(f"representative_witness:{pair}")
            if witness["point_touch"] != e["point_touch"]:
                difference.append(f"point_touch:{pair}")
            if witness["window_truncated_witness"] != e["window_truncated_witness"]:
                difference.append(f"window_truncation:{pair}")
    junctions = sorted((int(j["x_px"]),int(j["y_px"]),tuple(j["region_ids"])) for j in actual["junctions"])
    if junctions != sorted(expected["junctions"]): difference.append("junction_coordinate_and_region_set")
    return difference


def synthetic_verification(output_path=None, window_builder=None):
    records = []
    if window_builder is None:
        try:
            from .graph import build_window
            window_builder = build_window
        except ImportError:
            pass
    for name,pixels,box,states in _fixture_cases():
        arr = _raster(pixels,box)
        oracle = direct_window_oracle(arr,states,box)
        differences = [] if window_builder is None else compare_window_result(
            oracle,window_builder(arr,states,box,threshold_px=224))
        expected = {"exact_112um_boundary":"P", "above_112um_boundary":None,
                    "diagonal_point_is_P":"P", "positive_shared_edge_is_C":"C",
                    "long_region_centroid_irrelevant":"P"}
        if name in expected:
            relation = oracle["edges"].get((0,1),{}).get("relation")
            if relation != expected[name]: differences.append("fixture_relation")
        if name == "outside_branch_does_not_shorten_P" and (0,1) in oracle["edges"]:
            differences.append("outside_branch_zero_area_leaked")
        if name == "zero_area_outside_node_dropped" and 0 in oracle["nodes"]:
            differences.append("outside_node_leaked")
        wanted_junction = {"three_way_vertex":1,"four_way_vertex_not_junction":0,
                           "hole_vertex_not_junction":0,"remote_CCC_not_junction":0,
                           "two_actual_junction_positions":2}.get(name)
        if wanted_junction is not None and len(oracle["junctions"]) != wanted_junction:
            differences.append("junction_oracle")
        records.append({"fixture":name,"passed":not differences,"differences":differences,
                        "production_compared":window_builder is not None})
    component_cases = {
        "patch_internal_disconnected":({(0,0):2,(2,0):2},2),
        "cross_patch_positive_edge":({(223,0):2,(224,0):2},1),
        "same_S_diagonal_separate":({(0,0):2,(1,1):2},2),
        "different_S_shared_edge_separate":({(0,0):2,(1,0):14},2),
        "hole_preserved":({(x,y):2 for x in range(3) for y in range(3) if (x,y)!=(1,1)},1),
    }
    for name,(pixels,count) in component_cases.items():
        cc = four_components(pixels)
        from .components import label_patch
        x1=max(x for x,y in pixels)+1;y1=max(y for x,y in pixels)+1
        production=[]
        for state in set(pixels.values()):
            mask=np.zeros((y1,x1),bool)
            for (x,y),s in pixels.items():
                if s==state:mask[y,x]=True
            labels,n=label_patch(mask)
            for k in range(1,n+1):
                production.append((state,frozenset((int(x),int(y)) for y,x in zip(*np.nonzero(labels==k)))))
        independent={(s,frozenset(c)) for s,c in cc}
        records.append({"fixture":name,"passed":len(cc)==count and independent==set(production),
                        "production_compared":True,"scope":"direct sparse flood-fill vs production four-connected CCL"})
    # Exhaust all three-node edge maps (none/C/P), including repeated colors.
    tested = 0
    from .motifs import iter_window_graphlets
    production_keys, independent_keys = {}, {}
    production_graphlets = 0
    for colors in ((2,2,14),(2,14,2),(2,14,16)):
        states = dict(enumerate(colors))
        for labels in product((None,"C","P"),repeat=3):
            edges = {p:e for p,e in zip(combinations(range(3),2),labels) if e}
            graphs = brute_graphlets(range(3),states,edges)
            observed = {}
            for view in VIEWS:
                for item in iter_window_graphlets(states,edges,view,"verification_state_schema"):
                    identifier = (view,tuple(item["region_ids"]))
                    assert identifier not in observed, "duplicate induced observation"
                    expected_key = graphs[identifier]
                    actual_key = item["type_key"]
                    observed[identifier] = expected_key
                    assert production_keys.setdefault(actual_key,expected_key) == expected_key, "collapsed distinct typed graphlet"
                    assert independent_keys.setdefault(expected_key,actual_key) == actual_key, "split isomorphic graphlet"
                    production_graphlets += 1
            assert observed == graphs, "production missed or added induced graphlet"
            for perm in permutations(range(3)):
                moved_states = {perm[n]:s for n,s in states.items()}
                moved_edges = {tuple(sorted((perm[a],perm[b]))):e for (a,b),e in edges.items()}
                other = brute_graphlets(range(3),moved_states,moved_edges)
                assert Counter(graphs.values()) == Counter(other.values())
                tested += 1
    a = semantic_key(range(3),{0:2,1:14,2:2},{(0,1):"P",(1,2):"P"},"typed_union")
    b = semantic_key(range(3),{0:2,1:2,2:14},{(0,1):"P",(1,2):"P"},"typed_union")
    records.append({"fixture":"exhaustive_views_relabeling_and_repeated_color_center", "passed":a!=b,
                    "permutation_graph_checks":tested,"production_compared":True,
                    "production_graphlet_checks":production_graphlets})
    # Two fixed views of one actual pair: its contact is present only locally.
    local_pixels={(0,0):0,(1,0):1,(0,4):0,(2,4):1}
    if window_builder is not None:
        contact=window_builder(_raster(local_pixels,(0,0,4,2)),{0:2,1:14},(0,0,4,2))
        near=window_builder(_raster(local_pixels,(0,3,4,6)),{0:2,1:14},(0,3,4,6))
        records.append({'fixture':'same_global_pair_local_C_elsewhere_P','production_compared':True,
          'passed':contact['edges'][0]['relation']=='C' and near['edges'][0]['relation']=='P'})
    result = {"passed":all(r["passed"] for r in records),"checks":records,
              "oracle":"unit-square direct boundary segment pairs; independent all-combinations graphlets",
              "scope":"synthetic engineering verification, not PathPrism VirtualWSI or pathology validation"}
    if output_path:
        path = Path(output_path); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+"\n")
    return result


def verify_real_small_windows(region_dir, output_path, boxes=None):
    """Fixed bounded actual support windows: direct pixels/edges vs production.

    Default windows are 32x32 squares at first/middle/last patch centers and
    right patch seams, selected from the existing table before inspecting labels.
    These test real component payloads and geometry; they are not motif samples.
    """
    from .components import ComponentSupport
    from .graph import build_window
    from .motifs import iter_window_graphlets
    support=ComponentSupport(region_dir)
    states={int(r.region_id):int(r.state) for r in support.regions.itertuples()}
    if boxes is None:
        patches=support.patches
        indices=sorted({0,len(patches)//2,len(patches)-1})
        ox,oy=support.origin_px
        boxes=[]
        for idx in indices:
            patch=patches.iloc[idx]
            x=int(patch.global_grid_column)*224+ox
            y=int(patch.global_grid_row)*224+oy
            for cx,cy in ((x+112,y+112),(x+224,y+112)):
                boxes.append((cx-16,cy-16,cx+16,cy+16))
    rows=[]
    for box in boxes:
        x0,y0,x1,y1=box
        raster=support.read_global(y0,y1,x0,x1)
        oracle=direct_window_oracle(raster,states,box)
        actual=build_window(raster,states,box)
        differences=compare_window_result(oracle,actual)
        # In the same bounded actual local graph, visit all node combinations.
        relations={pair:e["relation"] for pair,e in oracle["edges"].items()}
        brute=brute_graphlets(oracle["nodes"],states,relations)
        observed={}
        for view in VIEWS:
            for item in iter_window_graphlets({r:states[r] for r in oracle["nodes"]},relations,view,"real_oracle"):
                key=(view,tuple(item["region_ids"]))
                if key in observed:differences.append("duplicate_graphlet")
                observed[key]=semantic_key(item["region_ids"],states,relations,view)
        if observed!=brute:differences.append("direct_brute_graphlet_set")
        rows.append({"box_px":list(box),"pixels":int(np.count_nonzero(raster>=0)),
          "nodes":len(oracle["nodes"]),"edge_pairs":len(oracle["edges"]),"graphlets":len(brute),
          "differences":differences,"passed":not differences})
    result={"passed":all(row["passed"] for row in rows),"region_dir":str(region_dir),"windows":rows,
      "selection":"first/middle/last persisted patch, 32x32 px center and right-seam boxes",
      "scope":"fixed small actual windows; exact expanded pixel square oracle; no WSI reads"}
    path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
    return result


def _merged_true_boundary(mask,box):
    """Exact oriented D boundary from square faces, independent of rectangles."""
    x0,y0,_,_=box;mask=np.asarray(mask,bool)
    padded=np.pad(mask,1)
    segments=[]
    # Horizontal and vertical faces both include the clipped support frame.
    horizontal=padded[1:,:]!=padded[:-1,:]
    for row in range(horizontal.shape[0]):
        values=horizontal[row,1:-1]
        changes=np.flatnonzero(np.r_[False,values,False][1:]!=np.r_[False,values,False][:-1])
        for a,b in zip(changes[::2],changes[1::2]):segments.append((x0+int(a),y0+row,x0+int(b),y0+row))
    vertical=padded[:,1:]!=padded[:,:-1]
    for column in range(vertical.shape[1]):
        values=vertical[1:-1,column]
        changes=np.flatnonzero(np.r_[False,values,False][1:]!=np.r_[False,values,False][:-1])
        for a,b in zip(changes[::2],changes[1::2]):segments.append((x0+column,y0+int(a),x0+column,y0+int(b)))
    return segments


def _direct_boundary_vector_distance(first,second):
    """All true boundary segment pairs in bounded blocks, exact int64."""
    first=np.asarray(first,np.int64);second=np.asarray(second,np.int64)
    best=None;witness=None
    for begin in range(0,len(first),64):
        a=first[begin:begin+64]
        dx=np.maximum(np.maximum(a[:,None,0]-second[None,:,2],second[None,:,0]-a[:,None,2]),0)
        dy=np.maximum(np.maximum(a[:,None,1]-second[None,:,3],second[None,:,1]-a[:,None,3]),0)
        d=dx*dx+dy*dy
        current=int(d.min())
        if best is None or current<=best:
            pairs=np.argwhere(d==current)
            witnesses=[]
            for ai,bi in pairs:
                _,w,_=direct_segment_distance([a[ai]],[second[bi]])
                witnesses.append(w)
            candidate=min(witnesses)
            if best is None or current<best:best,witness=current,candidate
            elif candidate<witness:witness=candidate
    return best,witness


def verify_persisted_windows(graph_db,region_dir,output_path):
    """Read up to three fixed complete windows; verify persisted pairs and motifs.

    The deterministic first/middle/last windows with 2..8 nodes bound independent
    oracle cost, while production still constructs every window and node pair.
    All distance candidates in each selected window are checked, including none.
    """
    from .components import ComponentSupport
    db=sqlite3.connect(str(graph_db));support=ComponentSupport(region_dir)
    states=dict(db.execute("SELECT region_id,state FROM regions"))
    candidates=list(db.execute("SELECT w.window_id,w.x0,w.y0,w.x1,w.y1 FROM windows w JOIN window_nodes n USING(window_id) "
      "WHERE w.status='complete' GROUP BY w.window_id HAVING COUNT(*) BETWEEN 2 AND 8 ORDER BY w.j,w.i"))
    selected=[] if not candidates else [candidates[i] for i in sorted({0,len(candidates)//2,len(candidates)-1})]
    rows=[]
    for wid,x0,y0,x1,y1 in selected:
        box=(x0,y0,x1,y1);arr=support.read_global(y0,y1,x0,x1)
        ids,counts=np.unique(arr[arr>=0],return_counts=True);nodes=dict(zip(map(int,ids),map(int,counts)))
        stored_nodes=dict(db.execute("SELECT region_id,area_px FROM window_nodes WHERE window_id=?",(wid,)))
        differences=[] if nodes==stored_nodes else ['persisted_nodes_area']
        stored={(int(a),int(b)):{'relation':r,'length_px':l,'distance_sq':d,'witness':loads_witness(w)}
                for a,b,r,l,d,w in db.execute("SELECT a,b,relation,length_px,distance_sq,witness_json FROM edges WHERE window_id=?",(wid,))}
        boundaries={n:_merged_true_boundary(arr==n,box) for n in nodes}
        oracle={};checked=[]
        for a,b in combinations(sorted(nodes),2):
            vertical=((arr[:,:-1]==a)&(arr[:,1:]==b))|((arr[:,:-1]==b)&(arr[:,1:]==a))
            horizontal=((arr[:-1,:]==a)&(arr[1:,:]==b))|((arr[:-1,:]==b)&(arr[1:,:]==a))
            length=int(np.count_nonzero(vertical)+np.count_nonzero(horizontal))
            if length:relation,distance,witness='C',0,None
            else:
                distance,witness=_direct_boundary_vector_distance(boundaries[a],boundaries[b])
                relation='P' if distance<=224**2 else 'none'
            if relation!='none':oracle[(a,b)]=relation
            got=stored.get((a,b));gotrel='none' if got is None else got['relation']
            if gotrel!=relation:differences.append(f'edge_relation:{a},{b}')
            if relation=='C' and got is not None and got['length_px']!=length:differences.append(f'contact_length:{a},{b}')
            if relation=='P' and got is not None:
                if got['distance_sq']!=distance:differences.append(f'distance:{a},{b}')
                if tuple(got['witness']['endpoints_px'])!=witness:differences.append(f'nearest_lex_witness:{a},{b}')
            checked.append({'a':a,'b':b,'relation':relation,'distance_sq':distance,'contact_length_px':length})
        brute=brute_graphlets(nodes,states,oracle)
        persisted={}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='window_graphlet_observations'").fetchone():
            for view,node_json in db.execute("SELECT view,region_ids_json FROM window_graphlet_observations WHERE window_id=?",(wid,)):
                key=(view,tuple(json.loads(node_json)))
                if key in persisted:differences.append('duplicate_persisted_graphlet')
                persisted[key]=semantic_key(key[1],states,oracle,view)
            if persisted!=brute:differences.append('persisted_brute_graphlet_set')
        else:
            compact_dir=Path(graph_db).parent/'compact'
            if (compact_dir/'complete.json').exists():
                from .compact import CompactReader
                reader=CompactReader(compact_dir)
                ordinal=next(k for k,w in enumerate(reader.windows) if w['window_id']==wid)
                for obs in reader.iter_window_observations(ordinal):
                    key=(obs['view'],tuple(obs['region_ids']))
                    if key in persisted:differences.append('duplicate_persisted_graphlet')
                    persisted[key]=semantic_key(key[1],states,oracle,key[0])
                if persisted!=brute:differences.append('persisted_brute_graphlet_set')
            else:differences.append('motifs_not_yet_persisted')
        rows.append({'window_id':wid,'box_px':box,'nodes':len(nodes),'checked_pairs':checked,
                     'graphlets':len(brute),'passed':not differences,'differences':differences})
    result={'passed':all(row['passed'] for row in rows),'graph_db':str(graph_db),'windows':rows,
      'selection':'first/middle/last complete persisted window with 2..8 nodes, ordered j,i',
      'oracle':'exact true boundary face segments, exhaustive bounded-block pair distance; direct all graphlet combinations',
      'production_parameter_changes':False}
    path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
    db.close();return result
