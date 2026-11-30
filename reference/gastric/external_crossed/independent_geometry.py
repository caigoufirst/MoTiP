"""Independent parent/window/pair audit from fixed patch-level geometry."""
from common import *
from exact_geometry import nearest_minimum

def sweep_runs(rectangles):
    """Reconstruct raster horizontal/vertical maximal runs with an independently implemented event sweep."""
    rects=np.concatenate(rectangles);events=defaultdict(list)
    for x0,y0,x1,y1 in rects:
        span=(int(x0),int(x1));events[int(y0)].append((span,1));events[int(y1)].append((span,-1))
    coordinates=sorted(events);coverage=Counter();previous={};finished=[]
    for position,y0 in enumerate(coordinates[:-1]):
        for span,change in events[y0]:
            coverage[span]+=change
            if coverage[span]==0:del coverage[span]
        y1=coordinates[position+1];merged=[]
        for x0,x1 in sorted(coverage):
            assert coverage[(x0,x1)]==1
            if merged and merged[-1][1]==x0:merged[-1]=(merged[-1][0],x1)
            else:merged.append((x0,x1))
        current={}
        for span in merged:
            old=previous.pop(span,None);current[span]=(span[0],old[1] if old else y0,span[1],y1)
        finished.extend(previous.values());previous=current
    finished.extend(previous.values());return np.asarray(finished,np.int64).reshape(-1,4)

def audit_relations(folder,patch,geometry,rectangles,cache=None):
    cache={} if cache is None else cache
    with np.load(Path(folder)/'full_inputs.npz') as z:pp=z['patch_parent'].copy()
    windows=frame(Path(folder)/'windows.parquet');nodes=frame(Path(folder)/'window_nodes.parquet');pairs=frame(Path(folder)/'all_pair_decisions.parquet')
    xy=patch[['global_grid_row','global_grid_column']].to_numpy(int)
    lookup={tuple(x):i for i,x in enumerate(xy)}
    wn={int(w):q.sort_values('position').parent_id.to_numpy(int) for w,q in nodes.groupby('window_ordinal')}
    expected={};boundaries=0
    for win in windows.itertuples():
        w=int(win.window_ordinal);ps=[lookup[(r,c)] for r in range(win.y0//224,win.y1//224) for c in range(win.x0//224,win.x1//224) if (r,c) in lookup]
        groups=defaultdict(list)
        for i in ps:groups[int(pp[i])].append(i)
        assert sorted(groups)==sorted(map(int,wn.get(w,[]))),('window parent membership',w)
        for a,b in itertools.combinations(sorted(groups),2):
            contact=0;dist=[]
            for i in groups[a]:
                for j in groups[b]:
                    v=geometry[tuple(sorted((i,j)))];contact+=int(v[0])
                    if int(v[1])>=0:dist.append(int(v[1]))
            d=min(dist) if dist else -1;code=1 if contact else 2 if d>=0 else 0
            aa=tuple(sorted(groups[a]));bb=tuple(sorted(groups[b]))
            if not contact:
                ra=np.concatenate([rectangles[i] for i in aa]);rb=np.concatenate([rectangles[i] for i in bb])
                dx=max(0,int(ra[:,0].min())-int(rb[:,2].max()),int(rb[:,0].min())-int(ra[:,2].max()))
                dy=max(0,int(ra[:,1].min())-int(rb[:,3].max()),int(rb[:,1].min())-int(ra[:,3].max()))
                if d==224**2 or (d<0 and dx*dx+dy*dy<=224**2):
                    key=(aa,bb)
                    if key not in cache:
                        result=nearest_minimum(sweep_runs([rectangles[i] for i in aa]),sweep_runs([rectangles[i] for i in bb]),224)
                        cache[key]=None if result is None else int(result[0])
                    value=cache[key];code=0 if value is None else 2;d=-1 if value is None else value;boundaries+=1
            expected[(w,a,b)]=(code,contact,d)
    actual={(int(r.window_ordinal),int(r.a),int(r.b)):(int(r.relation_code),int(r.contact_length_px),int(r.distance_sq)) for r in pairs.itertuples()}
    assert expected==actual,('independent exhaustive physical relation audit',folder)
    return dict(independent_relation_decisions=len(expected),boundary_queries=boundaries,window_membership_exact=True,all_relations_exact=True)
