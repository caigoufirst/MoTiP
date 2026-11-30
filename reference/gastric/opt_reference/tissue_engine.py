"""Full patch-label -> connected parents -> C/P windows -> loci -> model inputs.

Only label-independent exact patch supports and pair geometry are cached. No
parent, relation, observation, locus, or input is carried across label states.
Aligned half-open windows contain entire patches. Distance of two unions is
the minimum of all constituent patch distances; contact has strict priority.
"""
from measurement import PatientGraph, APKernal, numeric_key
from repository import *
from packed_support import PackedSupport
from original_geometry_functions import rectangles_by_region,rect_witness
from exact_geometry import nearest_minimum,STRtree,shapely
from types import SimpleNamespace
from scipy.sparse.csgraph import connected_components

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
    def __init__(self,ds,record):
        self.ds=ds;self.record=record;self.patient=record.patient_id;self.pi=int(record.row_index)
        self.cache=RUN/'cache'/self.patient;self.cache.mkdir(exist_ok=True)
        self.task=read(record.task_path)
        assert self.task['assignment_path']==record.assignment_path
        assert sha(record.assignment_path)==record.assignment_sha256
        self.frame=frame(Path(self.task['prepared_dir'])/'valid_patch_support.parquet').reset_index(drop=True)
        self.assignment=frame(record.assignment_path).set_index('patch_id').loc[self.frame.patch_id].reset_index()
        self.old=frame(record.parent_mapping).set_index('patch_id').loc[self.frame.patch_id].reset_index()
        assert not self.frame.patch_id.duplicated().any() and len(self.frame)==self.task['n_patches']
        for col in ['patch_id','global_grid_row','global_grid_column']:
            assert np.array_equal(self.frame[col],self.assignment[col]) and np.array_equal(self.frame[col],self.old[col]),col
        self.states=self.assignment.probe_state.to_numpy(np.int32)
        assert np.array_equal(self.assignment.probe_state_key,np.array(['probe:S%d'%s for s in self.states]))
        assert np.array_equal(self.states,self.old.final_global_state)
        assert set(self.assignment.dictionary_id)=={self.task['dictionary_id']}
        self.ids=self.frame.patch_id.to_numpy(str);self.xy=self.frame[['global_grid_row','global_grid_column']].to_numpy(int)
        self.lookup={tuple(v):i for i,v in enumerate(self.xy)}
        self.pixels=self.frame.effective_support_pixels.to_numpy(np.int64)
        self.contacts=frame(Path(self.task['prepared_dir'])/'actual_patch_contacts.parquet')
        assert self.contacts.length_um.gt(0).all()
        self.edges=self.contacts[['patch_a','patch_b']].to_numpy(int)
        self.contact={tuple(sorted((int(r.patch_a),int(r.patch_b)))):int(round(2*r.length_um)) for r in self.contacts.itertuples()}
        assert len(self.contact)==len(self.contacts)
        inventory=frame(CFG['sources']['graph_inventory']);scope=inventory[inventory.patient_id.eq(self.patient)]
        assert len(scope)==1 and scope.wsi_id.iloc[0]==record.wsi_id
        assert int(self.pixels.sum())==self.task['support_pixels']
        assert self.pixels.sum()*.25/1e6==ds.m['areas'][self.pi]
        for b in ds.bundles.values():
            assert (self.pi in b['training_rows']) == (record.cohort=='development48')
            assert (self.pi in b['test_rows']) == (record.cohort=='evaluation59')
        self.ref=PatientGraph(ds,record)
        self.windows=self.ref.windows;self.coarse_nw=self.ref.coarse_nw;self.ap_window_set=self.ref.ap_window_set
        self.window_patches={};self.window_pairs={};pairs=set()
        for w,win in enumerate(self.windows):
            x0,y0,x1,y1=[int(win[k]) for k in ['x0','y0','x1','y1']]
            assert x0%224==y0%224==x1%224==y1%224==0
            assert x1-x0==y1-y0==896
            ps=sorted(self.lookup[(rr,cc)] for rr in range(y0//224,y1//224) for cc in range(x0//224,x1//224) if (rr,cc) in self.lookup)
            assert len(ps)<=16
            self.window_patches[w]=np.array(ps,int)
            ab=list(itertools.combinations(ps,2));self.window_pairs[w]=np.asarray(ab,int).reshape(-1,2);pairs.update(ab)
        self.all_pairs=sorted(pairs)
        self.union_rect_cache={};self.threshold_pair_cache={};self.support_bbox_cache={}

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

    def primitives(self):
        with (self.cache/'primitive_build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:return self._primitives()
            finally:fcntl.flock(lock,fcntl.LOCK_UN)

    def _primitives(self):
        path=self.cache/'patch_primitives.pkl.gz'
        if not path.exists():
            historical=next((BASE/v/'cache'/self.patient/'patch_primitives.pkl.gz' for v in ['baseline_motif_global_channel_v1_19_20261018_185709','baseline_motif_value_v1_16_20261017_182608','baseline_motif_heldout_v1_17_20261017_215449','baseline_motif_tissue_roles_v1_15_20261017_154333','baseline_motif_tissue_pilot_v1_14_20261017_132624'] if (BASE/v/'cache'/self.patient/'patch_primitives.pkl.gz').exists()),BASE/'baseline_motif_tissue_pilot_v1_14_20261017_132624/cache'/self.patient/'patch_primitives.pkl.gz')
            if historical.exists():
                path=track(historical)
                js(self.cache/'geometry_reuse.json',dict(source=str(path),sha256=sha(path),label_independent=True,read_only=True))
        if path.exists():
            with gzip.open(path,'rb') as f:data=pickle.load(f)
            self.stats,self.rectangles,self.geometry,self.patch_support_hash=data
            return
        support=PackedSupport.open(self.task['acquisition_dir']);assert support.origin==(0.,0.)
        stats=[];rectangles=[];boundary=[];hashes=[];started=time.monotonic()
        for i,(rr,cc) in enumerate(self.xy):
            mask=support.patch(rr,cc);yy,xx=np.nonzero(mask)
            assert len(xx)==self.pixels[i]
            stats.append([len(xx),int((2*(cc*224+xx)+1).sum()),int((2*(rr*224+yy)+1).sum())])
            labels=np.where(mask,0,-1).astype(np.int32);box=(cc*224,rr*224,(cc+1)*224,(rr+1)*224)
            rectangles.append(rectangles_by_region(labels,box)[0])
            boundary.append([mask[:,0],mask[:,-1],mask[0],mask[-1]])
            hashes.append(hashlib.sha256(np.packbits(mask,bitorder='little').tobytes()).hexdigest())
            if i%3000==0:say('PATCH_SUPPORT',patient=self.patient,patch=i,total=len(self.xy))
        self.stats=np.asarray(stats,np.int64);self.rectangles=rectangles;self.patch_support_hash=hashes
        boundary=np.asarray(boundary);actual={}
        for (rr,cc),a in self.lookup.items():
            for ij,l,r in [((rr,cc+1),1,0),((rr+1,cc),3,2)]:
                b=self.lookup.get(ij)
                if b is not None:
                    length=int((boundary[a,l]&boundary[b,r]).sum())
                    if length:actual[tuple(sorted((a,b)))]=length
        assert actual==self.contact,'prepared contact cache does not reproduce true support'
        geometry={};trees={};boxes=[(int(v[:,0].min()),int(v[:,1].min()),int(v[:,2].max()),int(v[:,3].max())) for v in rectangles]
        for k,(a,b) in enumerate(self.all_pairs):
            contact=self.contact.get((a,b),0)
            if contact:geometry[(a,b)]=(contact,0,(),False)
            elif rect_witness(boxes[a],boxes[b])[0]>224**2:geometry[(a,b)]=(0,-1,(),False)
            else:
                if b not in trees:
                    v=rectangles[b];trees[b]=STRtree(shapely.box(v[:,0],v[:,1],v[:,2],v[:,3]))
                result=nearest_minimum(rectangles[a],rectangles[b],224,trees[b])
                geometry[(a,b)]=(0,-1,(),False) if result is None else (0,int(result[0]),tuple(result[1]),bool(result[2]))
            if k%20000==0:say('PATCH_PAIR_GEOMETRY',patient=self.patient,pairs=k,total=len(self.all_pairs))
        self.geometry=geometry
        pending=path.with_name(path.name+'.pending')
        with gzip.open(pending,'wb',compresslevel=3) as f:pickle.dump((self.stats,self.rectangles,self.geometry,self.patch_support_hash),f,protocol=5)
        pending.replace(path)
        self.frame.assign(original_state=self.states,original_parent=self.old.region_id.to_numpy(),support_sha256=hashes,x_moment2=self.stats[:,1],y_moment2=self.stats[:,2]).to_parquet(self.cache/'source_units.parquet',index=False,compression='zstd')
        pd.DataFrame([dict(patch_a=a,patch_b=b,contact_length_px=v[0],distance_sq=v[1],witness=list(v[2]),tie=v[3]) for (a,b),v in geometry.items()]).to_parquet(self.cache/'patch_pair_geometry.parquet',index=False,compression='zstd')
        say('PRIMITIVES_COMPLETE',patient=self.patient,patches=len(stats),pairs=len(geometry),seconds=time.monotonic()-started)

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

    def persist_state(self,folder):
        folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/'full_inputs.npz',**{k:v for k,v in self.base_features.items() if isinstance(v,np.ndarray)},patch_labels=self.labels,patch_parent=self.patch_parent,parent_states=self.states)
        with gzip.open(folder/'features.pkl.gz','wb',compresslevel=3) as f:pickle.dump(self.base_features,f,protocol=5)
        pd.DataFrame(self.geometry_rows,columns=['window_ordinal','a','b','relation_code','contact_length_px','distance_sq']).to_parquet(folder/'all_pair_decisions.parquet',index=False,compression='zstd')
        pd.DataFrame([dict(locus_id=i,a=r[0],b=r[1],c=r[2],view=r[3],relation_code=r[4],type_numeric=r[5],windows=list(r[6]),area_px=r[7],x_moment2=r[8],y_moment2=r[9],atoms=list(r[10])) for i,r in enumerate(self.base_loci)]).to_parquet(folder/'loci.parquet',index=False,compression='zstd')
        pd.DataFrame([dict(parent_id=p,state=self.states[p],support_identity=self.parent_identity[p],patch_indices=list(x),support_pixels=int(self.parent_area[p]*4)) for p,x in enumerate(self.parent_members)]).to_parquet(folder/'parents.parquet',index=False,compression='zstd')
        js(folder/'identity.json',dict(graph_hash=self.graph_hash,input_hash=self.input_hash,labels_hash=ah(self.labels),full_rebuild=True))

def validate_original(src,g):
    ref=src.ref
    relation=pd.DataFrame({'new':g.patch_parent,'old':src.old.region_id}).drop_duplicates()
    assert not relation.new.duplicated().any() and not relation.old.duplicated().any()
    remap=dict(zip(relation.new,relation.old))
    assert g.np==ref.np
    for w,ps in g.nodes.items():
        old=np.array([remap[p] for p in ps]);assert set(old)==set(ref.nodes[w])
        ix=[ref.pos[w][int(p)] for p in old]
        assert np.array_equal(g.matrices[w],ref.matrices[w][np.ix_(ix,ix)]),(src.patient,w,'C/P/full-pair replay')
    for w,a,b,code,length,dist in g.geometry_rows:
        if code:
            aa,bb=sorted((int(remap[a]),int(remap[b])));edge=ref.edge_witness[(w,aa,bb)]
            assert edge['relation']=='0CP'[code]
            if code==1:assert edge['length_px']==length
            else:assert edge['distance_sq']==dist
    # All historic locus memberships and exact integer footprints, ID independent.
    expected=[]
    for path in sorted((ref.here/'compact/loci').glob('*.parquet')):
        expected+=frame(path,columns=['a','b','c','view','type_numeric','window_ordinals','locus_id']).to_dict('records')
    foot={k:np.load(track(ref.here/'support'/(k+'.npy')),mmap_mode='r') for k in ['footprint_area_px','x_moment2','y_moment2']}
    historical=sorted((tuple(sorted(int(r[k]) for k in ['a','b','c'] if r[k]>=0)),int(r['view']),int(r['type_numeric']),tuple(map(int,r['window_ordinals'])),*[int(foot[k][int(r['locus_id'])]) for k in ['footprint_area_px','x_moment2','y_moment2']]) for r in expected)
    actual=sorted((tuple(sorted(int(remap[p]) for p in r[:3] if p>=0)),r[3],r[5],r[6],r[7],r[8],r[9]) for r in g.base_loci)
    assert actual==historical,'independent reconstructed loci/footprints mismatch'
    errors={}
    for k,v in src.ds.original_features(src.pi).items():
        err=float(abs(g.base_features[k]-v).max(initial=0));errors[k]=err
        assert np.allclose(g.base_features[k],v,rtol=1e-12,atol=1e-10),(src.patient,k,err)
    assert np.array_equal(g.base_features['AP_counts'][:9],src.ds.m['fixed_instances'][src.pi])
    assert np.array_equal(g.base_features['opportunities'],src.ds.m['opportunities'][src.pi])
    inst=load(Path(CFG['sources']['AP_instances'])/src.patient/'instances.pkl')
    assert Counter(map(int,inst['key']))==Counter(g.base_features['AP_all_counts'])
    return dict(parent_partition_exact=True,all_C_P_decisions_exact=True,contact_length_and_P_distance_exact=True,loci_membership_and_integer_support_exact=True,AP_all_types_exact=True,opportunities_exact=True,errors=errors)
