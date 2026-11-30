"""Independent validation: exhaustive unordered triples and union-find loci.

Does not import graph_counts or any historical enumeration/measurement module.
"""
from core import *

def enumerate_full(parents,nodes,pair,windows):
    states=dict(zip(parents.parent_id.astype(int),parents.state.astype(int)))
    ns={int(w):sorted(map(int,d.parent_id)) for w,d in nodes.groupby('window_ordinal')}
    rr={int(w):{(int(r.a),int(r.b)):int(r.relation_code) for r in d.itertuples()} for w,d in pair.groupby('window_ordinal')}
    groups=defaultdict(list);types={}
    for row in windows[windows.is_coarse].itertuples():
        w=int(row.window_ordinal);r=rr.get(w,{})
        for triple in itertools.combinations(ns.get(w,[]),3):
            if sorted(states[p] for p in triple)!=[2,2,19]:continue
            a,b,c=triple;e=[r.get((a,b),0),r.get((a,c),0),r.get((b,c),0)]
            if sum(v>0 for v in e)<2:continue
            best=None
            for perm in itertools.permutations(range(3)):
                col=[states[triple[j]] for j in perm];edges={(0,1):e[0],(0,2):e[1],(1,2):e[2]}
                v=(col[0]*400+col[1]*20+col[2])*27+sum(edges[tuple(sorted((perm[i],perm[j])))]*weight for (i,j),weight in zip([(0,1),(0,2),(1,2)],[9,3,1]))
                best=v if best is None else min(best,v)
            numeric=2300000+best
            if numeric not in NUMERIC.values():continue
            key=(a,b,c,e[0]+3*e[1]+9*e[2]);groups[key].append(w);types[key]=next(k for k,v in NUMERIC.items() if v==numeric)
    xy={int(r.window_ordinal):(int(r.i),int(r.j)) for r in windows.itertuples()};out={};counts={k:0 for k in TYPES}
    for key,ws in groups.items():
        parent=list(range(len(ws)));positions={xy[w]:j for j,w in enumerate(ws)}
        def root(j):
            while parent[j]!=j:parent[j]=parent[parent[j]];j=parent[j]
            return j
        for j,w in enumerate(ws):
            i,k=xy[w]
            for neighbor in [(i+1,k),(i,k+1)]:
                u=positions.get(neighbor)
                if u is not None:parent[root(u)]=root(j)
        cc=defaultdict(list)
        for j,w in enumerate(ws):cc[root(j)].append(w)
        comps=tuple(sorted(tuple(sorted(c)) for c in cc.values()));out[key]=(types[key],comps);counts[types[key]]+=len(comps)
    return counts,out

