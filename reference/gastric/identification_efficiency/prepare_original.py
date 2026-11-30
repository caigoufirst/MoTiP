"""V1.16 J0/J1 and genuine zero/sham gates; no nonzero inference here."""
from tissue_engine import *
from forward_cache import FrozenForward, fast_forward_install
from input_support import create_ranges
from support_audit import coordinate_map
import shutil, platform
from collections import deque

V114=BASE/'baseline_motif_tissue_pilot_v1_14_20261017_132624'
ROLE_TYPES={2323216:'PCP',2323215:'PCC',2323219:'PPP'}

def single_removal_components(src, pp):
    """Tarjan components within each original S02 parent, independent of edits."""
    sys.setrecursionlimit(200000)
    adj=defaultdict(list)
    for a,b in src.edges:
        if src.states[a]==src.states[b]==2:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
    disc={};low={};separating=Counter();children=Counter();roots=set();clock=[0]
    def dfs(a,parent=-1):
        disc[a]=low[a]=clock[0];clock[0]+=1
        for b in adj[a]:
            if b==parent:continue
            if b not in disc:
                children[a]+=1;dfs(b,a);low[a]=min(low[a],low[b])
                if low[b]>=disc[a]:separating[a]+=1
            else:low[a]=min(low[a],disc[b])
    for i in np.flatnonzero(src.states==2):
        if int(i) not in disc:roots.add(int(i));dfs(int(i))
    out={}
    for i in np.flatnonzero(src.states==2):out[int(i)]=int(children[i] if i in roots else 1+separating[i])
    return out,adj

def prepare_patient(patient):
    prepare_started=time.monotonic()
    assert read(OUT/'P0_COMPLETE.json')['passed']
    ds=Repository(tissue=True);ff=fast_forward_install(FrozenForward(ds))
    rec=next(ds.training_cases[ds.training_cases.patient_id.eq(patient)].itertuples());src=Source(ds,rec)
    receipt=src.cache/'PREPARED.json'
    if receipt.exists():say('PREPARED_ALREADY',patient=patient);return
    old=V114/'cache'/patient/'patch_primitives.pkl.gz'
    if old.exists() and not (src.cache/'patch_primitives.pkl.gz').exists():
        shutil.copy2(track(old),src.cache/'patch_primitives.pkl.gz')
        js(src.cache/'geometry_reuse.json',dict(source=str(old),sha256=sha(old),label_independent=True,all_selected_zero_sham_independent=True))
    src.primitives()
    zero=src.rebuild(src.states.copy(),'J1_independent_zero');validation=validate_original(src,zero);zero.persist_state(src.cache/'zero')
    pd.DataFrame([dict(window_ordinal=w,position=j,parent_id=int(p)) for w,ps in zero.nodes.items() for j,p in enumerate(ps)]).to_parquet(src.cache/'zero/window_nodes.parquet',index=False,compression='zstd')
    pd.DataFrame([dict(window_ordinal=w,**{k:int(row[k]) for k in ['i','j','x0','y0','x1','y1']},is_AP=w in zero.ap_window_set,is_coarse=w<zero.coarse_nw) for w,row in enumerate(zero.windows)]).to_parquet(src.cache/'zero/windows.parquet',index=False,compression='zstd')
    rows=[(w,int(k),int(m)) for w,(kk,mm) in zero.base_ap.items() for k,m in zip(kk,mm)]
    pd.DataFrame(rows,columns=['window_ordinal','canonical_key','node_mask']).astype({'canonical_key':'uint64'}).to_parquet(src.cache/'zero/ap_instances.parquet',index=False,compression='zstd')
    labels=src.states.copy();labels[src.states==2]=2;sham=src.rebuild(labels,'J1_actual_S02_to_S02')
    equal_features(zero.base_features,sham.base_features)
    assert zero.graph_hash==sham.graph_hash and zero.canonical_loci()==sham.canonical_loci()
    preds=[]
    for key,b in ds.bundles.items():
        a=ff.model(b,zero.base_features,src.pi);c=ff.model(b,sham.base_features,src.pi)
        expected=b.get('original_raw',None)
        if expected is not None:assert np.allclose(a['raw'],expected[src.pi],atol=1e-10,rtol=1e-12)
        else:assert np.array_equal(zero.base_features['AP_counts'][:9],ds.m['fixed_instances'][src.pi])
        assert abs(a['eta']-c['eta'])<=1e-10 and abs(a['risk730']-c['risk730'])<=1e-10
        preds.append(dict(patient_id=patient,model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]),independent_zero=True,actual_sham=True,all_discrete_exact=True,eta_error=abs(a['eta']-c['eta']),risk_error=abs(a['risk730']-c['risk730']),original_eta=a['eta'],original_risk730=a['risk730'],input_hash=zero.input_hash,graph_hash=zero.graph_hash))
    pd.DataFrame(preds).to_csv(src.cache/'zero_sham.tsv',sep='\t',index=False)
    js(src.cache/'zero/validation.json',dict(passed=True,at=now(),patient_id=patient,independent_full_sham=True,**validation))
    del sham
    role_members=[];footprints=[];hist={}
    for path in sorted((src.ref.here/'compact/loci').glob('*.parquet')):
        d=frame(path,filters=[('type_numeric','in',list(ROLE_TYPES)),('view','=',2)],columns=['a','b','c','type_numeric','window_ordinals','locus_id'])
        for x in d.itertuples():hist[(tuple(sorted([x.a,x.b,x.c])),int(x.type_numeric),tuple(x.window_ordinals))]=int(x.locus_id)
    canonical_to_old={int(p):int(src.old.region_id.iloc[m[0]]) for p,m in enumerate(zero.parent_members)}
    for lid,r in enumerate(zero.base_loci):
        if r[3]!=2 or r[5] not in ROLE_TYPES:continue
        ns=list(r[:3]);i19=[j for j,p in enumerate(ns) if zero.states[p]==19];assert len(i19)==1
        matrix=np.zeros((3,3),int);code=r[4]
        for (a,b),e in zip(PAIRS,[code%3,code//3%3,code//9%3]):matrix[a,b]=matrix[b,a]=e
        units=zero.unit_support(r);assert int(src.pixels[list(units)].sum())==r[7]
        hid=hist[(tuple(sorted(canonical_to_old[p] for p in ns)),r[5],r[6])]
        for j,p in enumerate(ns):
            if zero.states[p]!=2:continue
            role=('PCP_C_S02' if matrix[j,i19[0]]==1 else 'PCP_P_S02') if ROLE_TYPES[r[5]]=='PCP' else ROLE_TYPES[r[5]]+'_S02'
            us=[i for i in units if zero.patch_parent[i]==p];pixels=int(src.pixels[us].sum());assert pixels>0
            fid=f'{patient}|U{hid}|{role}|p{canonical_to_old[p]}'
            footprints.append(dict(patient_id=patient,wsi_id=rec.wsi_id,role_id=role,footprint_id=fid,original_locus_id=hid,canonical_locus_id=lid,original_parent=canonical_to_old[p],canonical_parent=p,type_numeric=r[5],windows=list(r[6]),support_pixels=pixels,patch_indices=us))
            for i in us:role_members.append(dict(patient_id=patient,wsi_id=rec.wsi_id,patch_index=i,patch_id=src.ids[i],original_parent=canonical_to_old[p],canonical_parent=p,original_locus_id=hid,canonical_locus_id=lid,role_id=role,footprint_id=fid,role_support_pixels=pixels,patch_support_pixels=int(src.pixels[i])))
    pd.DataFrame(role_members,columns=['patient_id','wsi_id','patch_index','patch_id','original_parent','canonical_parent','original_locus_id','canonical_locus_id','role_id','footprint_id','role_support_pixels','patch_support_pixels']).to_parquet(src.cache/'memberships.parquet',index=False,compression='zstd')
    pd.DataFrame(footprints,columns=['patient_id','wsi_id','role_id','footprint_id','original_locus_id','canonical_locus_id','original_parent','canonical_parent','type_numeric','windows','support_pixels','patch_indices']).to_parquet(src.cache/'role_footprints.parquet',index=False,compression='zstd')
    # Unique original parent neighbors, retaining C/P co-occurrence and heterogeneous windows.
    neighbors=defaultdict(set);C=defaultdict(set);P=defaultdict(set);hetero=Counter()
    for (a,b),profile in src.ref.profiles.items():
        codes=set(profile.values())
        for u,v in [(a,b),(b,a)]:
            if codes&{1,2}:neighbors[u].add(v)
            if 1 in codes:C[u].add(v)
            if 2 in codes:P[u].add(v)
            if len(codes)>1:hetero[u]+=1
    removal,adj=single_removal_components(src,zero.patch_parent)
    # Domain boundary = positive-length actual tissue perimeter facing unobserved space.
    support=PackedSupport.open(src.task['acquisition_dir']);boundary=np.zeros(len(src.ids),bool);contactlen=np.zeros(len(src.ids),int)
    for (a,b),length in src.contact.items():contactlen[a]+=length;contactlen[b]+=length
    for i,(rr,cc) in enumerate(src.xy):
        mask=support.patch(rr,cc)
        perimeter=int(np.count_nonzero(mask[:,1:]!=mask[:,:-1])+np.count_nonzero(mask[1:,:]!=mask[:-1,:])+mask[0].sum()+mask[-1].sum()+mask[:,0].sum()+mask[:,-1].sum())
        boundary[i]=perimeter>contactlen[i]
    hops=np.full(len(src.ids),np.nan);queue=deque()
    alladj=defaultdict(set)
    for a,b in src.edges:alladj[int(a)].add(int(b));alladj[int(b)].add(int(a))
    for i in np.flatnonzero(src.states==2):
        if boundary[i] or any(src.states[j]!=2 for j in alladj[int(i)]):hops[i]=0;queue.append(int(i))
    while queue:
        a=queue.popleft()
        for b in adj[a]:
            if not np.isfinite(hops[b]):hops[b]=hops[a]+1;queue.append(b)
    unitrows=[]
    for i in np.flatnonzero(src.states==2):
        op=int(src.old.region_id.iloc[i]);nbs=sorted(neighbors[op]);parts=np.zeros(20)
        for p in nbs:parts[src.ref.states[p]]+=src.ref.parent_area[p]
        if parts.sum():parts/=parts.sum()
        s19={int(zero.patch_parent[j]) for j in alladj[int(i)] if src.states[j]==19}
        unitrows.append(dict(patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,selection_rank=rec.selection_rank,patch_index=int(i),patch_id=src.ids[i],stable_key=rec.wsi_id+'|'+src.ids[i],original_parent=op,canonical_parent=int(zero.patch_parent[i]),unit_spec='224px_grid_half_micron_actual_support',unit_area=float(src.pixels[i]*.25),unit_support_pixels=int(src.pixels[i]),parent_area=float(src.ref.parent_area[op]),parent_units=int((src.old.region_id==op).sum()),parent_single_patch=int((src.old.region_id==op).sum())==1,C_degree=len(C[op]),P_degree=len(P[op]),relation_heterogeneous_neighbor_pairs=hetero[op],parent_C_to_S19=any(src.ref.states[j]==19 for j in C[op]),parent_P_to_S02=any(src.ref.states[j]==2 for j in P[op]),S02_boundary_hops=hops[i],boundary_hops_missing=not np.isfinite(hops[i]),observation_boundary=bool(boundary[i]),S02_articulation=removal[int(i)]>1,S02_remaining_components=removal[int(i)],patch_S19_contact=bool(s19),adjacent_S19_components=len(s19),center_x_um=float((src.xy[i,1]*224+112)*.5),center_y_um=float((src.xy[i,0]*224+112)*.5),**{f'neighbor_S{s:02d}':parts[s] for s in range(20)}))
    for u in unitrows:
        ii=u['patch_index'];u['runner_up_state']=int(src.assignment.runner_up_state.iloc[ii]);u['gap']=float(src.assignment.nearest_runner_up_squared_gap.iloc[ii]);u['gap_u']=float(np.log1p(u['gap']/141.39334986992986));u['parent_support_identity']=zero.parent_identity[int(zero.patch_parent[ii])]
    unitdf=pd.DataFrame(unitrows)
    if not unitrows:
        columns=['patient_id','wsi_id','source_id','selection_rank','patch_index','patch_id','stable_key','original_parent','canonical_parent','unit_spec','unit_area','unit_support_pixels','parent_area','parent_units','parent_single_patch','C_degree','P_degree','relation_heterogeneous_neighbor_pairs','parent_C_to_S19','parent_P_to_S02','S02_boundary_hops','boundary_hops_missing','observation_boundary','S02_articulation','S02_remaining_components','patch_S19_contact','adjacent_S19_components','center_x_um','center_y_um','runner_up_state','gap','gap_u','parent_support_identity']+[f'neighbor_S{s:02d}' for s in range(20)]
        unitdf=pd.DataFrame(columns=columns)
    unitdf.to_parquet(src.cache/'unit_covariates.parquet',index=False,compression='zstd')
    np.savez_compressed(src.cache/'source_array_identity.npz',labels=src.states,patch_ids=src.ids,pixels=src.pixels,old_parents=src.old.region_id.to_numpy())
    js(src.cache/'PREPARED_STATS.json',dict(seconds=time.monotonic()-prepare_started,peak_rss_bytes=__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss*1024,total_area=float(src.pixels.sum()*.25),S02_pixels=int(src.pixels[src.states==2].sum())))
    js(receipt,dict(passed=True,at=now(),patient_id=patient,source_labels_hash=ah(src.states),zero_input_hash=zero.input_hash,zero_graph_hash=zero.graph_hash,role_memberships=len(role_members),role_footprints=len(footprints),units=len(unitrows)))
    say('PATIENT_PREPARED',patient=patient,units=len(unitrows),memberships=len(role_members))

if __name__=='__main__':
 patient=sys.argv[1];case_cache=RUN/'cache'/patient;case_cache.mkdir(parents=True,exist_ok=True)
 with (case_cache/'prepare_run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  prepare_patient(patient)

