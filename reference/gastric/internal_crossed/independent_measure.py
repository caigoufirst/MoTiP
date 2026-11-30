"""Independent saved-state audit using scalar dictionaries, DFS and support atoms.

No production graph/measurement/forward or scoring module is imported.
"""
from common import *

@lru_cache(maxsize=250000)
def triangle_type(view,s0,s1,s2,e01,e02,e12):
    states=[s0,s1,s2];edge={(0,1):e01,(0,2):e02,(1,2):e12};minimum=None
    for order in itertools.permutations(range(3)):
        color=states[order[0]]*400+states[order[1]]*20+states[order[2]]
        a=edge[tuple(sorted((order[0],order[1])))];b=edge[tuple(sorted((order[0],order[2])))];c=edge[tuple(sorted((order[1],order[2])))]
        value=color*27+a*9+b*3+c
        minimum=value if minimum is None else min(minimum,value)
    return int(view)*1000000+300000+minimum

def independent_locus_enumeration(loci,nodes,pair,windows,states):
    """All 2/3-node subsets and coordinate-set DFS; independent of wedge enumeration."""
    groups={};types={};bywindow={int(w):q for w,q in pair.groupby('window_ordinal')};combos={}
    for window in windows[windows.is_coarse].itertuples():
        w=int(window.window_ordinal);ps=sorted(map(int,nodes.get(w,[])));n=len(ps)
        if n<2:continue
        position={p:j for j,p in enumerate(ps)};matrix=np.zeros((n,n),np.int8)
        for r in bywindow.get(w,[]).itertuples():matrix[position[int(r.a)],position[int(r.b)]]=matrix[position[int(r.b)],position[int(r.a)]]=int(r.relation_code)
        if n not in combos:combos[n]=np.array(list(itertools.combinations(range(n),3)),int).reshape(-1,3)
        triples=combos[n]
        for view in [0,1,2]:
            r=matrix.copy()
            if view<2:r[r!=view+1]=0
            ia,ib=np.nonzero(np.triu(r,1))
            for i,j in zip(ia,ib):
                a,b=ps[int(i)],ps[int(j)];e=int(r[i,j]);key=(a,b,-1,view,e)
                if key not in groups:
                    groups[key]=[];colors=sorted([states[a],states[b]]);types[key]=view*1000000+(colors[0]*20+colors[1])*27+e
                groups[key].append(w)
            if len(triples):
                ia,ib,ic=triples.T;x=r[ia,ib];y=r[ia,ic];z=r[ib,ic]
                connected=(x>0).astype(int)+(y>0).astype(int)+(z>0).astype(int)>=2
                for i,j,k,e0,e1,e2 in zip(ia[connected],ib[connected],ic[connected],x[connected],y[connected],z[connected]):
                    a,b,c=ps[int(i)],ps[int(j)],ps[int(k)];e0,e1,e2=map(int,[e0,e1,e2]);key=(a,b,c,view,e0+3*e1+9*e2)
                    if key not in groups:
                        groups[key]=[];types[key]=triangle_type(view,states[a],states[b],states[c],e0,e1,e2)
                    groups[key].append(w)
    actual=defaultdict(list)
    for r in loci.itertuples():
        key=tuple(map(int,[r.a,r.b,r.c,r.view,r.relation_code]));assert key in groups
        assert int(r.type_numeric)==types[key]
        actual[key].append(tuple(sorted(map(int,r.windows))))
    assert set(actual)==set(groups),('full induced group enumeration',len(actual),len(groups))
    coord={int(r.window_ordinal):(int(r.i),int(r.j)) for r in windows.itertuples()};ordinal={v:k for k,v in coord.items()}
    component_count=0;observations=0
    for key,ws in groups.items():
        assert len(ws)==len(set(ws));observations+=len(ws);pending=set(ws);components=[]
        while pending:
            seed=pending.pop();todo=[seed];component=[seed]
            while todo:
                w=todo.pop();i,j=coord[w]
                for xy in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                    neighbor=ordinal.get(xy)
                    if neighbor in pending:pending.remove(neighbor);todo.append(neighbor);component.append(neighbor)
            components.append(tuple(sorted(component)))
        assert len(actual[key])==len(components) and set(actual[key])==set(components),(key,'independent spatial locus components')
        component_count+=len(components)
    assert component_count==len(loci)
    return dict(independent_induced_observations=observations,independent_locus_groups=len(groups),independent_locus_components=component_count)

def components(labels,contacts):
    adjacency=[[] for _ in labels]
    for a,b in contacts:
        a=int(a);b=int(b)
        if labels[a]==labels[b]:adjacency[a].append(b);adjacency[b].append(a)
    unseen=set(range(len(labels)));groups=[]
    while unseen:
        root=min(unseen);unseen.remove(root);stack=[root];group=[]
        while stack:
            a=stack.pop();group.append(a)
            for b in adjacency[a]:
                if b in unseen:unseen.remove(b);stack.append(b)
        groups.append(tuple(sorted(group)))
    return set(groups)

def canonical_AP(states,relations):
    n=len(states);sorted_states=sorted(map(int,states));best=None
    for order in itertools.permutations(range(n)):
        if [int(states[i]) for i in order]!=sorted_states:continue
        value=0
        for i,j in itertools.combinations(range(n),2):value=(value<<2)|int(relations[order[i],order[j]])
        if best is None or value<best:best=value
    color=0
    for state in sorted_states:color=(color<<5)|state
    return (n<<60)|(color<<(n*(n-1)))|best

def inspect_state(ds,folder,source,patch_frame,contacts,stats,type_map):
    folder=Path(folder);features=load(folder/'features.pkl.gz')
    with np.load(folder/'full_inputs.npz') as z:
        labels=z['patch_labels'].copy();pp=z['patch_parent'].copy()
        for k,v in features.items():
            if isinstance(v,np.ndarray):assert np.array_equal(z[k],v),(folder.name,k)
    assert len(labels)==len(source['labels']) and np.array_equal(stats[:,0],source['pixels'])
    parents=frame(folder/'parents.parquet');states=dict(zip(parents.parent_id.astype(int),parents.state.astype(int)))
    declared={tuple(sorted(map(int,x))) for x in parents.patch_indices}
    assert declared==components(labels,contacts)
    for r in parents.itertuples():
        ix=np.array(r.patch_indices,int);assert np.all(pp[ix]==r.parent_id)
        assert np.all(labels[ix]==r.state) and int(source['pixels'][ix].sum())==r.support_pixels
        expected=hashlib.sha256('\n'.join(sorted(source['patch_ids'][ix])).encode()).hexdigest()
        assert expected==r.support_identity
    pair=frame(folder/'all_pair_decisions.parquet');assert not pair.duplicated(['window_ordinal','a','b']).any()
    assert set(pair.relation_code.unique())<={0,1,2}
    physical=set()
    for r in pair[pair.relation_code.eq(2)].itertuples():
        if states[int(r.a)]==states[int(r.b)]==2:physical.add(tuple(sorted((int(r.a),int(r.b)))))
    windows=frame(folder/'windows.parquet');wn=frame(folder/'window_nodes.parquet')
    coords={int(r.window_ordinal):(int(r.i),int(r.j)) for r in windows.itertuples()}
    nodes={int(w):g.sort_values('position').parent_id.to_numpy(int) for w,g in wn.groupby('window_ordinal')}
    # All physical pair decisions must be exhaustive, including original none.
    for w,g in pair.groupby('window_ordinal'):
        assert len(g)==math.comb(len(nodes[int(w)]),2)
        assert {tuple(sorted((int(r.a),int(r.b)))) for r in g.itertuples()}==set(itertools.combinations(sorted(map(int,nodes[int(w)])),2))
    cells=defaultdict(list)
    for i,r in enumerate(patch_frame.itertuples()):
        cells[(int(pp[i]),int((r.global_grid_column+1)//2),int((r.global_grid_row+1)//2))].append(i)
    loci=frame(folder/'loci.parquet');type_counts=Counter(map(int,loci.type_numeric))
    assert dict(type_counts)==features['type_counts'] and len(loci)==features['n_loci']
    enumeration=independent_locus_enumeration(loci,nodes,pair,windows,states)
    area=np.zeros(ds.nf);den=np.zeros(ds.ng);unknown=Counter();local=[(defaultdict(lambda:[0,0.]),defaultdict(float)) for _ in [0,500]]
    support_rows=0
    for r in loci.itertuples():
        ns=[int(r.a),int(r.b)]+([int(r.c)] if r.c>=0 else [])
        ws=tuple(map(int,r.windows));support_cells=set()
        for w in ws:
            i,j=coords[w]
            for di,dj in [(0,0),(1,0),(0,1),(1,1)]:support_cells.add((i+di,j+dj))
        ix=set()
        for p in ns:
            for i,j in support_cells:ix.update(cells.get((p,i,j),()))
        val=stats[sorted(ix)].sum(axis=0)
        assert tuple(map(int,val))==(int(r.area_px),int(r.x_moment2),int(r.y_moment2)),(folder.name,r.locus_id,'independent support')
        support_rows+=1
        edges=[int(r.relation_code)%3,(int(r.relation_code)//3)%3,(int(r.relation_code)//9)%3]
        if len(ns)==2:block=int(r.view)*3;roots=[0,1]
        else:
            degree=[int(edges[0]>0)+int(edges[1]>0),int(edges[0]>0)+int(edges[2]>0),int(edges[1]>0)+int(edges[2]>0)]
            count=sum(e>0 for e in edges);assert count in [2,3]
            block=int(r.view)*3+(2 if count==3 else 1)
            roots=list(range(3)) if count==3 else [i for i,v in enumerate(degree) if v==2]
        ar=int(r.area_px)*.25;xy=(r.x_moment2/(4*r.area_px),r.y_moment2/(4*r.area_px))
        for i in roots:
            state=states[ns[i]];others=sorted(states[p] for j,p in enumerate(ns) if j!=i)
            group=ds.rootmap[(block,state)];family=ds.lut.get((block,state,*others))
            den[group]+=ar
            if family is not None:area[family]+=ar
            else:unknown[(block,state,*others)]+=1
            for k,origin in enumerate([0,500]):
                bx=math.floor((xy[0]-origin)/1000);by=math.floor((xy[1]-origin)/1000)
                info=local[k][0][(bx,by,group)];info[0]+=1;info[1]+=ar
                if family is not None:local[k][1][(bx,by,family)]+=ar
    assert np.array_equal(area,features['area']) and np.array_equal(den,features['den'])
    assert dict(unknown)==features['unknown_coarse']
    local_values=[]
    for roots,families in local:
        valid_area=np.zeros(ds.ng);all_area=np.zeros(ds.ng);root_counts=np.zeros(ds.ng,int)
        covered=np.zeros(ds.nf);mass=np.zeros(ds.nf);second=np.zeros(ds.nf)
        for (bx,by,g),(count,a) in roots.items():
            root_counts[g]+=count;all_area[g]+=a
            if count>=5:valid_area[g]+=a
        for (bx,by,f),a in families.items():
            g=int(ds.cg[f]);count,d=roots[(bx,by,g)]
            if count>=5:covered[f]+=d;mass[f]+=a;second[f]+=a*a/d
        def ratio(a,b):
            z=np.zeros_like(a,dtype=float);np.divide(a,b,out=z,where=np.asarray(b)>0);return z
        local_values.append((ratio(covered,valid_area[ds.cg]),ratio(second,mass),ratio(valid_area,all_area),(root_counts==0).astype(float)))
    errors={}
    for j,k in enumerate(['coverage','concentration','valid','empty']):
        value=(local_values[0][j]+local_values[1][j])/2
        err=float(abs(value-features[k]).max(initial=0));errors[k]=err
        assert np.allclose(value,features[k],rtol=1e-12,atol=1e-10),(folder.name,k,err)
    aps=frame(folder/'ap_instances.parquet');apcounts=Counter(map(int,aps.canonical_key))
    assert dict(apcounts)==features['AP_all_counts']
    exact=np.array([apcounts[int(k)] for k in ds.keys16],np.int64)
    assert np.array_equal(exact,features['AP_counts'])
    orders=(aps.canonical_key.to_numpy(np.uint64)>>np.uint64(60)).astype(int)
    assert np.array_equal(np.array([(orders==k).sum() for k in [4,5,6]]),features['opportunities'])
    # Canonical-key verification is independently enumerated for a fixed first three instances of each order.
    sampled=[]
    for k in [4,5,6]:sampled.extend(aps[orders==k].head(3).to_dict('records'))
    pair_by={int(w):d for w,d in pair.groupby('window_ordinal')}
    for r in sampled:
        w=int(r['window_ordinal']);ps=nodes[w];chosen=[j for j in range(len(ps)) if int(r['node_mask'])>>j&1]
        rr=np.zeros((len(ps),len(ps)),int);pos={int(p):j for j,p in enumerate(ps)}
        for e in pair_by[w].itertuples():rr[pos[int(e.a)],pos[int(e.b)]]=rr[pos[int(e.b)],pos[int(e.a)]]=int(e.relation_code)
        expected=canonical_AP([states[int(ps[i])] for i in chosen],rr[np.ix_(chosen,chosen)])
        assert expected==int(r['canonical_key']),(folder.name,'independent AP key',w)
    six={k:type_counts[type_map['S02.S02.S19|'+k]] for k in ['PCP','PCC','PPP','0CP','0CC','0PP']}
    factors=dict(A=float(source['pixels'][labels==2].sum()/source['pixels'].sum()),
        L=len(physical)/(source['pixels'].sum()*.25/1e6),T=(six['PCP']-six['PCC'])/(1+sum(six.values())),
        **{'N_'+k:int(v) for k,v in six.items()})
    return dict(factors=factors,features=features,labels=labels,parents=pp,
        counts_and_opportunities_exact=True,independent_parent_partition=True,independent_support_rows=support_rows,
        independent_AP_canonical_keys=len(sampled),continuous_errors=errors,**enumeration)
