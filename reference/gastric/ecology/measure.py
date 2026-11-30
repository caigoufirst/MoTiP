"""Outcome-free pure-tissue measurements with unchanged parent, edge and locus identities."""
from runtime import *
f=legacy();np=f.np;pd=f.pd
import sqlite3, math
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,str(PROJECT/'src'))
from contextmotifsurv_v16.v16_3o.geometry_support import ParentSupport
from contextmotifsurv_v16.v16_3l_geometry import build_window
H_KEYS=['log1p_area_um2','log1p_perimeter_um','log1p_complexity','log1p_inertia_axis_ratio',
        'sqrt_area_bbox_fraction','log1p_D_fragment_count','sqrt_local_window_D_fraction']
G_KEYS=['C_degree_normalized','C_component_fraction','C_clustering',
        'P_degree_normalized','P_component_fraction','P_clustering','union_betweenness']
G_KEYS += [f'C_length_to_S{s:02d}_over_true_local_boundary' for s in range(20)]
G_KEYS += [f'P_neighbor_S{s:02d}_fraction' for s in range(20)]
G_KEYS += ['P_min_distance_over_112um','P_mean_distance_over_112um','C_low_degree','P_low_degree','P_absent','true_boundary_absent']
G_C_IDS=[i for i,k in enumerate(G_KEYS) if k.startswith('C_') or k=='true_boundary_absent']
G_P_IDS=[i for i,k in enumerate(G_KEYS) if k.startswith('P_')]
GROUPS=[(v,s) for v in ('contact_only','proximity_only','typed_union') for s in ('dyad','open_path','triangle')]

def patient_summary(x,state,area,keys):
    out=[];names=[];indicators=[]
    for s in range(20):
        ix=np.flatnonzero(state==s)
        for j,k in enumerate(keys):
            valid=ix[np.isfinite(x[ix,j])];w=area[valid]
            if len(valid):
                v=x[valid,j];order=np.argsort(v,kind='stable')
                mean=float(np.dot(w,v)/w.sum());q=float(v[order[np.searchsorted(np.cumsum(w[order]),.9*w.sum())]])
            else:mean=q=np.nan
            out.extend([mean,q]);names.extend([f'S{s:02d}:{k}:area_mean',f'S{s:02d}:{k}:area_q90']);indicators.extend([False,False])
        out.append(float(len(ix)>0));names.append(f'S{s:02d}:present');indicators.append(True)
    return np.asarray(out),names,np.asarray(indicators)

def centralities(adj):
    n=len(adj);degree=adj.sum(1)
    _,cc=connected_components(coo_matrix(adj),directed=False)
    size=np.bincount(cc)[cc]/n
    triangles=np.diag(adj.astype(float)@adj@adj)
    cluster=np.divide(triangles,degree*(degree-1),out=np.zeros(n),where=degree>1)
    return degree/max(n-1,1),size,cluster

def betweenness(adj):
    # Brandes, unweighted undirected graph; normalized to the [0,1] convention.
    n=len(adj);bc=np.zeros(n);neighbors=[np.flatnonzero(r) for r in adj]
    if n<=2:return bc
    from collections import deque
    for s in range(n):
        stack=[];pred=[[] for _ in range(n)];sigma=np.zeros(n);sigma[s]=1;dist=np.full(n,-1);dist[s]=0;queue=deque([s])
        while queue:
            v=queue.popleft();stack.append(v)
            for w in neighbors[v]:
                if dist[w]<0:queue.append(w);dist[w]=dist[v]+1
                if dist[w]==dist[v]+1:sigma[w]+=sigma[v];pred[w].append(v)
        delta=np.zeros(n)
        while stack:
            w=stack.pop()
            for v in pred[w]:delta[v]+=sigma[v]/sigma[w]*(1+delta[w])
            if w!=s:bc[w]+=delta[w]
    return bc/((n-1)*(n-2))

def topology(ids,states,boundary,edges):
    n=len(ids);lookup={int(r):i for i,r in enumerate(ids)}
    C=np.zeros((n,n),bool);P=C.copy();length=np.zeros((n,n));distance=np.full((n,n),np.nan)
    for edge in edges:
        a,b=lookup[int(edge['a'])],lookup[int(edge['b'])]
        if edge['relation']=='C':
            segments=json.loads(edge['witness_json'])['segments_px']
            assert f.e.nf.union_length(segments)==edge['length_px'] and edge['length_px']>0
            C[a,b]=C[b,a]=True;length[a,b]=length[b,a]=edge['length_px']*.5
        else:
            assert edge['relation']=='P' and 0<=edge['distance_sq']<=224**2
            P[a,b]=P[b,a]=True;distance[a,b]=distance[b,a]=np.sqrt(edge['distance_sq'])/224
    assert not np.any(C&P)
    out=np.full((n,len(G_KEYS)),np.nan)
    out[:,:3]=np.column_stack(centralities(C));out[:,3:6]=np.column_stack(centralities(P));out[:,6]=betweenness(C|P)
    for i in range(n):
        for s in range(20):
            out[i,7+s]=length[i,states==s].sum()/boundary[i] if boundary[i]>0 else np.nan
            out[i,27+s]=P[i,states==s].sum()/P[i].sum() if P[i].any() else 0.
        if P[i].any():out[i,47:49]=np.nanmin(distance[i]),np.nanmean(distance[i])
        out[i,49:]=[C[i].sum()<2,P[i].sum()<2,not P[i].any(),boundary[i]==0]
    assert np.nanmax(out[:,7:27].sum(1),initial=0)<=1+1e-10
    return out

def measure(patient,*,verify=False):
    room();started=time.monotonic();out=ROOT/'features/patients'/patient
    if (out/'complete.json').exists():return read(out/'complete.json')
    tasks=pd.read_csv(TISSUE/'manifests/completed.tsv',sep='\t');row=tasks[tasks.patient_id==patient]
    assert len(row)==1 and row.iloc[0].status=='complete'
    wsi=row.iloc[0].wsi_id;here=Path(row.iloc[0].result_dir)
    task=read(TISSUE/'manifests/wsis'/wsi/'resolved_task.json')
    assert task['kind']=='baseline' and task['variant']=='original' and task['patient_id']==patient
    assert task['dictionary_id']=='v16_2i_full_P356_seed011'
    support=ParentSupport(task);parents=support.regions.sort_values('region_id')
    rid=parents.region_id.to_numpy(int);nr=len(rid);assert np.array_equal(rid,np.arange(nr))
    pstate=parents.final_global_state.to_numpy(int)
    atoms=pd.read_parquet(here/'support/atoms.parquet').sort_values('atom_id')
    assert np.array_equal(atoms.atom_id,np.arange(len(atoms)))
    assert (atoms.area_px>0).all() and atoms.area_px.sum()==task['support_pixels']
    # Grid phase is absolute physical index, including negative edge indices.
    cells=atoms[['cell_i','cell_j']].to_numpy(int)
    wx,aw=np.unique(np.floor_divide(cells,2),axis=0,return_inverse=True);nw=len(wx)
    boxes=np.column_stack([-224+wx[:,0]*896,-224+wx[:,1]*896,672+wx[:,0]*896,672+wx[:,1]*896])
    ab=atoms[['x0_px','y0_px','x1_px','y1_px']].to_numpy()
    assert np.all(ab[:,:2]>=boxes[aw,:2]) and np.all(ab[:,2:]<=boxes[aw,2:])
    wa=np.bincount(aw,weights=atoms.area_px,minlength=nw)
    composition=np.zeros((nw,20));np.add.at(composition,(aw,pstate[atoms.region_id.to_numpy()]),atoms.area_px)
    assert np.array_equal(composition.sum(1),wa);p=composition/wa[:,None]
    fragments=pd.read_parquet(here/'support/fragments.parquet',columns=['fragment_id','atom_id'])
    assert np.array_equal(fragments.fragment_id,np.arange(len(fragments)))
    fa=fragments.atom_id.to_numpy(int);fr=atoms.region_id.to_numpy()[fa]
    fe=np.load(here/'support/fragment_edges.npy',mmap_mode='r');fw=aw[fa]
    we=np.sort(fw[fe],axis=1);we=np.unique(we[we[:,0]!=we[:,1]],axis=0)
    assert np.all(np.abs(wx[we[:,0]]-wx[we[:,1]]).sum(1)==1)
    same=fe[fr[fe[:,0]]==fr[fe[:,1]]]
    adj=coo_matrix((np.ones(len(same)),(same[:,0],same[:,1])),shape=(len(fa),len(fa)))
    _,cc=connected_components(adj,directed=False)
    groups=np.unique(np.column_stack([fr,cc]),axis=0);fragments_per_parent=np.bincount(groups[:,0],minlength=nr)
    # Per-window fractional locus equivalents are a lossless linear reduction of CSR intersections.
    types=pd.read_parquet(here/'compact/types.parquet').sort_values('type_numeric')
    numbers=np.load(here/'support/locus_type_numeric.npy',mmap_mode='r');positions=np.searchsorted(types.type_numeric.to_numpy(),numbers)
    assert np.array_equal(types.type_numeric.to_numpy()[positions],numbers)
    group_by_type=np.array([GROUPS.index((r.view,r.shape)) for r in types.itertuples()]);lgroup=group_by_type[positions]
    footprint=np.load(here/'support/footprint_area_px.npy',mmap_mode='r');offset=np.load(here/'support/locus_atom_offsets.npy',mmap_mode='r')
    la=np.memmap(here/'support/locus_atoms.i32',mode='r',dtype=np.int32)
    assert len(footprint)==len(numbers) and len(offset)==len(numbers)+1 and offset[-1]==len(la)
    eq=np.zeros((nw,9));weight_error=0.
    atom_area=atoms.area_px.to_numpy()
    for start in range(0,len(numbers),4096):
        stop=min(start+4096,len(numbers));o=offset[start:stop+1];a=la[int(o[0]):int(o[-1])]
        lids=np.repeat(np.arange(start,stop),np.diff(o));areas=atom_area[a]
        sums=np.bincount(lids-start,weights=areas,minlength=stop-start)
        assert np.array_equal(sums,footprint[start:stop])
        weights=areas/footprint[lids]
        err=np.max(abs(np.bincount(lids-start,weights=weights,minlength=stop-start)-1),initial=0);weight_error=max(weight_error,float(err))
        eq+=np.bincount(aw[a]*9+lgroup[lids],weights=weights,minlength=nw*9).reshape(nw,9)
    count=np.bincount(lgroup,minlength=9);assert np.allclose(eq.sum(0),count,rtol=1e-12,atol=1e-8)
    assert weight_error<1e-12
    # Join UNI through actual patch identities and the frozen within-WSI basis.
    patch=support.frame.sort_values('patch_index');assert np.array_equal(patch.patch_index,np.arange(len(patch)))
    mapping=pd.read_parquet(task['feature_mapping_path'])
    assert not mapping.patch_id.duplicated().any()
    joined=patch[['patch_id']].merge(mapping[['patch_id','feature_row']],on='patch_id',how='left',validate='one_to_one')
    assert joined.feature_row.notna().all()
    uni=np.load(task['feature_path'],mmap_mode='r')
    shared=PROJECT/'results/v16_2i_within_wsi_pca_v1/full/shared'
    mu=np.load(shared/'scaler_mean.float64.npy');sd=np.load(shared/'scaler_std.float64.npy');basis=np.load(shared/'pca_basis_32.float64.npy')
    assert basis.shape==(32,1536) and mu.shape==sd.shape==(1536,)
    z=np.empty((len(patch),32))
    for start in range(0,len(patch),256):
        ix=joined.feature_row.to_numpy(int)[start:start+256]
        z[start:start+len(ix)]=((np.asarray(uni[ix])-mu)/sd)@basis.T
    pr=patch.region_id.to_numpy(int);pa=patch.effective_support_pixels.to_numpy(float)
    px=support.origin_px[0]+patch.global_grid_column.to_numpy()*224
    py=support.origin_px[1]+patch.global_grid_row.to_numpy()*224
    pwxy=np.column_stack([(px+224)//896,(py+224)//896]);lookup={tuple(v):i for i,v in enumerate(wx)}
    pw=np.array([lookup[tuple(v)] for v in pwxy])
    observations,oi=np.unique(np.column_stack([pw,pr]),axis=0,return_inverse=True);no=len(observations)
    oa=np.bincount(oi,weights=pa,minlength=no);ou=np.zeros((no,32));np.add.at(ou,oi,z*pa[:,None]);ou/=oa[:,None]
    assert oa.sum()==wa.sum()
    expected_atoms=np.zeros(no);olook={tuple(v):i for i,v in enumerate(observations)}
    atom_obs=np.array([olook[(int(w),int(r))] for w,r in zip(aw,atoms.region_id)])
    np.add.at(expected_atoms,atom_obs,atom_area);assert np.array_equal(oa,expected_atoms)
    # Bounded exact-D raster operations for moments and true boundary lengths only.
    moment=np.zeros((nr,6));perim=np.zeros(nr);boundary=np.zeros(no);G=np.full((no,len(G_KEYS)),np.nan)
    conn=sqlite3.connect('file:'+str(here/'graph.sqlite')+'?mode=ro&immutable=1',uri=True);conn.row_factory=sqlite3.Row
    window_records={(int(r['i']),int(r['j'])):dict(r) for r in conn.execute('SELECT window_id,i,j,x0,y0,x1,y1,status FROM windows')}
    selected={tuple(2*v):i for i,v in enumerate(wx)};edges_by_window={}
    window_keys={r['window_id']:k for k,r in window_records.items() if k in selected}
    for edge in conn.execute('SELECT window_id,a,b,relation,length_px,distance_sq,witness_json FROM edges'):
        if edge['window_id'] in window_keys:edges_by_window.setdefault(window_keys[edge['window_id']],[]).append(dict(edge))
    rebuilt=[];checked_areas=0;actual_we=[];xyindex=np.arange(896,dtype=float)+.5
    for w,box in enumerate(boxes):
        x0,y0,x1,y1=map(int,box);labels,_=support.read_window((x0-1,y0-1,x1+1,y1+1));center=labels[1:-1,1:-1]
        ob=np.flatnonzero(observations[:,0]==w);ids=observations[ob,1]
        counts=np.bincount(center[center>=0],minlength=nr);assert counts.sum()==wa[w] and np.array_equal(counts[ids],oa[ob])
        checked_areas+=int(counts.sum())
        # Exact moments of each 0.5um square include its within-square second moment 1/12 px².
        yy,xx=np.nonzero(center>=0);r=center[yy,xx];xc=xx+x0+.5;yc=yy+y0+.5
        for j,weight in enumerate([np.ones(len(r)),xc,yc,xc*xc+1/12,yc*yc+1/12,xc*yc]):
            moment[:,j]+=np.bincount(r,weights=weight,minlength=nr)
        local_perim=np.zeros(nr)
        for neighbor in [labels[1:-1,:-2],labels[1:-1,2:],labels[:-2,1:-1],labels[2:,1:-1]]:
            changed=(center>=0)&(center!=neighbor)
            local_perim+=np.bincount(center[changed],minlength=nr)*.5
        boundary[ob]=local_perim[ids];perim+=local_perim
        key=tuple(2*wx[w])
        if key not in window_records:
            graph=build_window(center,support.states,tuple(box));edges=graph['edges'];rebuilt.append(dict(indices=key,box=box,reason='positive_D_edge_window_missing_from_old_list',graph=graph))
        else:
            record=window_records[key];assert record['status']=='complete'
            assert np.array_equal([record[k] for k in ['x0','y0','x1','y1']],box)
            nodes=conn.execute('SELECT region_id,area_px FROM window_nodes WHERE window_id=? ORDER BY region_id',(record['window_id'],)).fetchall()
            assert np.array_equal([n['region_id'] for n in nodes],ids)
            assert np.array_equal([n['area_px'] for n in nodes],oa[ob])
            edges=edges_by_window.get(key,[])
        G[ob]=topology(ids,pstate[ids],boundary[ob],edges)
        # Independent exact D-side verification of factored W.
        for delta,side,other in [((1,0),center[:,-1],labels[1:-1,-1]),((0,1),center[-1,:],labels[-1,1:-1])]:
            v=lookup.get(tuple(wx[w]+delta))
            if v is not None and np.any((side>=0)&(other>=0)):actual_we.append(sorted([w,v]))
        if w%100==0:write(out/'progress.json',dict(patient=patient,windows=w+1,total=nw,seconds=time.monotonic()-started))
    conn.close();actual_we=np.array(sorted(actual_we),dtype=int).reshape(-1,2)
    assert np.array_equal(we,actual_we), 'factored W does not match exact positive-length D boundary'
    assert checked_areas==task['support_pixels'] and np.array_equal(moment[:,0],parents.effective_support_pixels)
    # Parent global morphology. No cropped window edge contributes to perimeter.
    area=moment[:,0]*.25;cx=moment[:,1]/moment[:,0];cy=moment[:,2]/moment[:,0]
    cov=np.empty((nr,2,2));cov[:,0,0]=moment[:,3]/moment[:,0]-cx*cx;cov[:,1,1]=moment[:,4]/moment[:,0]-cy*cy
    cov[:,0,1]=cov[:,1,0]=moment[:,5]/moment[:,0]-cx*cy
    vals=np.linalg.eigvalsh(cov);axis=np.full(nr,np.nan);good=vals[:,0]>1e-12;axis[good]=np.sqrt(vals[good,1]/vals[good,0])
    bbox=np.zeros((nr,4));bbox[:,:2]=np.inf;bbox[:,2:]=-np.inf
    for j in range(2):np.minimum.at(bbox[:,j],atoms.region_id,ab[:,j]);np.maximum.at(bbox[:,j+2],atoms.region_id,ab[:,j+2])
    fraction=area/((bbox[:,2]-bbox[:,0])*(bbox[:,3]-bbox[:,1])*.25);assert (fraction<=1+1e-12).all()
    rawH=np.column_stack([area,perim,perim**2/(4*np.pi*area),axis,fraction,fragments_per_parent])
    hp=np.column_stack([np.log1p(rawH[:,:4]),np.sqrt(fraction),np.log1p(fragments_per_parent)])
    H=np.column_stack([hp[observations[:,1]],np.sqrt(oa/wa[observations[:,0]])]);ostate=pstate[observations[:,1]]
    hhet=np.full(20,np.nan);ps=patch.final_global_state.to_numpy()
    for s in range(20):
        ii=np.flatnonzero(ps==s)
        if len(ii)>=2:
            mean=np.average(z[ii],weights=pa[ii],axis=0);hhet[s]=np.average(np.sum((z[ii]-mean)**2,axis=1),weights=pa[ii])
    raw=dict(patient=patient,wsi=wsi,window_indices=wx,window_area_um2=wa*.25,composition=p,W_edges=we,
             window_locus_equivalents=eq,locus_counts=count,groups=GROUPS,observation_window=observations[:,0],
             observation_parent=observations[:,1],observation_state=ostate,observation_area_um2=oa*.25,
             H=H,G=G,UNI32=ou,H_keys=H_KEYS,G_keys=G_KEYS,G_C_ids=G_C_IDS,G_P_ids=G_P_IDS,
             parent_area_um2=area,parent_perimeter_um=perim,parent_raw_morphology=rawH,parent_inertia_eigenvalues_px2=vals,
             parent_bbox_px=bbox,parent_state=pstate,local_true_boundary_um=boundary,
             state_UNI32_covariance_trace=hhet,D_area_mm2=float(area.sum()/1e6),parent_count=nr)
    block={}
    for key,x,names in [('H',H,H_KEYS),('G',G,G_KEYS),('G_C',G[:,G_C_IDS],[G_KEYS[i] for i in G_C_IDS]),('G_P',G[:,G_P_IDS],[G_KEYS[i] for i in G_P_IDS])]:
        v,keys,ind=patient_summary(x,ostate,oa,names);block[key]=dict(values=v,keys=keys,indicator=ind)
    ctrl=np.r_[np.sqrt(composition.sum(0)/wa.sum()),np.log1p(area.sum()/1e6),np.log1p(nr/(area.sum()/1e6)),np.log1p(count/(area.sum()/1e6))]
    block['CTRL']=dict(values=ctrl,keys=[f'sqrt_S{s:02d}_area_fraction' for s in range(20)]+['log1p_D_mm2','log1p_parent_per_mm2']+[f'log1p_{v}_{s}_locus_per_mm2' for v,s in GROUPS],indicator=np.zeros(len(ctrl),bool))
    raw['blocks']=block;dump(out/'raw.pkl',raw)
    if rebuilt:dump(out/'reconstructed_boundary_window_graphs.pkl',rebuilt)
    paths=[here/'complete.json',here/'parents/complete.json',here/'compact/complete.json',here/'support/complete.json',here/'support/atoms.parquet',here/'support/locus_atom_offsets.npy',here/'support/locus_atoms.i32',Path(task['feature_path']),Path(task['feature_mapping_path']),Path(task['acquisition_dir'])/'support_raster.json']
    receipt=dict(status='complete',patient=patient,wsi=wsi,windows=nw,observations=no,parents=nr,atoms=len(atoms),loci=len(numbers),
        D_area_um2=float(area.sum()),window_coverage_quantiles=np.quantile(wa/(896**2),[0,.1,.5,.9,1]),
        grid_partition_exact=True,atom_membership_exact=True,W_exact=True,area_conservation=True,
        locus_weight_max_abs_error=weight_error,nine_group_count_error=eq.sum(0)-count,
        C_P_identity_preserved=True,rebuilt_edge_windows=len(rebuilt),input_complete=True,
        low_old_atom_completeness=int((atoms.input_complete==0).sum()),
        area_unit='um2',density_unit='unrooted_deduplicated_locus_equivalents_per_mm2',
        inputs=[identity(p) for p in paths],seconds=time.monotonic()-started,
        peak_rss_GiB=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss/1024**2,
        raw_file=str(out/'raw.pkl'),raw_sha256=sha(out/'raw.pkl'))
    write(out/'complete.json',receipt);return receipt
