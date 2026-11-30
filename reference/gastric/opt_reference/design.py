"""Original-only deterministic query construction. No response file is read."""
from common import *
from channel_oracle import gap_labels,full20_labels
from fractions import Fraction
H=Path('/data1/yixuandai/baseline_motif_three_evidence_v1_20_20261018_211500')
V113=BASE/'baseline_motif_graph_validation_v1_13_20261017_114452'
Q=[.001,.0025,.005,.01,.025]
SEEDS=[20261015,20261016,20261017]
TYPES={'PCP':2323216,'PCC':2323215,'PPP':2323219}

def hash_order(*parts):return hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()
def allowed(pixels,total,q):
    f=Fraction(str(q));return int(pixels)*f.denominator<=int(total)*f.numerator

def distances(rec,source):
    own=RUN/'datasets/assignments'/rec.patient_id;own.mkdir(parents=True,exist_ok=True)
    existing=own/'frozen_distances.npz';history=H/'datasets/assignments'/rec.patient_id/'frozen_distances.npz'
    if existing.exists():path=existing
    elif history.exists():
        receipt=read(history.parent/'COMPLETE.json');assert receipt['passed'] and receipt['assignment_sha256']==rec.assignment_sha256
        assert sha(history)==receipt['distances_sha256'];path=track(history)
        js(own/'REUSE.json',dict(source=str(history),sha256=sha(history),original_assignment_exact=True,frozen_channel_asset_lock=str(OUT/'FROZEN_CHANNEL_ASSETS.tsv'),read_only=True))
    else:
        conf=read(RUN/'protocol/CHANNEL_SOURCE_CONFIG.json')
        assets={k:np.load(track(Path(conf['sources']['route'])/rel),allow_pickle=False) for k,rel in conf['sources']['frozen_assets_relative_to_route'].items()}
        mean,std,basis,centers=[assets[k] for k in ['mean','std','basis','centers']]
        a=frame(rec.assignment_path).sort_values('feature_row',kind='stable').reset_index(drop=True)
        task=read(rec.task_path);x=np.load(track(task['feature_path']),mmap_mode='r',allow_pickle=False)
        assert x.shape==(len(a),1536) and x.dtype==np.float64
        norm=np.einsum('ij,ij->i',centers,centers);d2=np.empty((len(a),20),float);maxerr=0.
        for start in range(0,len(a),256):
            end=min(start+256,len(a));z=((np.asarray(x[start:end])-mean)/std)@basis.T
            d=np.einsum('ij,ij->i',z,z)[:,None]+norm[None,:]-2*z@centers.T;np.maximum(d,0,out=d)
            direct=np.zeros_like(d,dtype=np.longdouble)
            for j in range(32):
                diff=z[:,j,None].astype(np.longdouble)-centers[None,:,j].astype(np.longdouble);direct+=diff*diff
            gamma=72*np.finfo(float).eps/(1-72*np.finfo(float).eps)
            bound=gamma*(np.einsum('ij,ij->i',z,z)[:,None]+norm[None,:]+2*abs(z)@abs(centers).T)+np.finfo(float).eps*abs(direct.astype(float))
            assert np.all(abs(d-direct.astype(float))<=bound)
            assert np.array_equal(np.argmin(d,axis=1),np.argmin(direct,axis=1))
            maxerr=max(maxerr,float(abs(d-direct.astype(float)).max()));d2[start:end]=d
        rank=np.argsort(d2,axis=1,kind='stable');labels=rank[:,0].astype(np.int32);runner=rank[:,1].astype(np.int32)
        ix=np.arange(len(a));gap=d2[ix,runner]-d2[ix,labels]
        assert np.array_equal(labels,a.probe_state) and np.array_equal(runner,a.runner_up_state)
        assert np.allclose(gap,a.nearest_runner_up_squared_gap,rtol=1e-12,atol=1e-12)
        order=a.set_index('patch_id').loc[source['patch_ids']].feature_row.to_numpy(int)
        np.savez_compressed(existing,squared_distances=d2[order],labels=labels[order],runner_up=runner[order],gap=gap[order],pixels=source['pixels'],patch_ids=source['patch_ids'])
        js(own/'COMPLETE.json',dict(passed=True,at=now(),patient_id=rec.patient_id,assignment_sha256=rec.assignment_sha256,distances_sha256=sha(existing),all20=True,independent_longdouble_check=True,max_distance_error=maxerr))
        path=existing
    with np.load(track(path)) as z:data={k:z[k].copy() for k in z.files}
    for a,b in [('labels','labels'),('patch_ids','patch_ids'),('pixels','pixels')]:assert np.array_equal(data[a],source[b])
    assert np.array_equal(full20_labels(data['squared_distances'],0.),source['labels'])
    return data,str(path)

def original_edge_candidates(rec,source):
    parentstates={int(p):int(s) for p,s in zip(source['old_parents'],source['labels'])}
    candidates={k:set() for k in TYPES};locuscounts=Counter();coverage=defaultdict(lambda:Counter())
    folder=Path(rec.graph_path).parent/'compact/loci'
    for p in sorted(folder.glob('*.parquet')):
        d=frame(p,filters=[('view','=',2),('type_numeric','in',list(TYPES.values()))],columns=['a','b','c','type_numeric'])
        for r in d.itertuples():
            op=next(k for k,v in TYPES.items() if v==r.type_numeric)
            ns=[int(n) for n in [r.a,r.b,r.c] if parentstates[int(n)]==2];assert len(ns)==2
            edge=tuple(sorted(ns));candidates[op].add(edge);coverage[edge][op]+=1;locuscounts[op]+=1
    return candidates,coverage,locuscounts

def build_patient(patient,phase):
    cases=frame(OUT/'actual_cases.tsv');rec=next(cases[cases.patient_id.eq(patient)].itertuples())
    assert read(RUN/'cache'/patient/'PREPARED.json')['passed']
    folder=RUN/'datasets/design';folder.mkdir(parents=True,exist_ok=True)
    output=folder/(patient+'.json')
    if output.exists():return read(output)
    with np.load(RUN/'cache'/patient/'source_array_identity.npz') as z:source={k:z[k].copy() for k in z.files}
    labels=source['labels'];pixels=source['pixels'];total=int(pixels[labels==2].sum())
    member=frame(RUN/'cache'/patient/'memberships.parquet');target=member[member.role_id.eq('PCP_C_S02')]
    eligible=total>0 and len(target)>0
    aliases=[];masks={};parentorders=[];platforms=[];edges=[]
    def register(label,arm,seed,q,**meta):
        changed=np.flatnonzero(label!=labels);edited=int(pixels[changed].sum())
        digest=hash_order('V1.21',patient,rec.wsi_id,ah(labels),ah(label),ah(source['patch_ids']))
        mid=patient+'_T_'+digest[:18]
        if mid not in masks:
            dest=RUN/'datasets/masks'/mid;dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/'labels.npz',original=labels,edited=label,patch_ids=source['patch_ids'],pixels=pixels)
            matrix=np.zeros((20,20),np.int64);np.add.at(matrix,(labels,label),pixels)
            np.save(dest/'transition_pixels.npy',matrix)
            masks[mid]=dict(mask_id=mid,patient_id=patient,kind='tissue',changed_pixels=edited,changed_area_um2=edited*.25,
                q_actual_S02=edited/total if total else None,changed_patches=len(changed),labels_hash=ah(label),
                labels_path=str(dest/'labels.npz'),labels_sha256=sha(dest/'labels.npz'),transition_sha256=sha(dest/'transition_pixels.npy'))
        row=dict(patient_id=patient,source_id=rec.source_id,cohort=rec.cohort,arm=arm,seed=seed,q=q,mask_id=mid,
            changed_pixels=edited,q_actual_S02=edited/total if total else None,status='legal_nonzero' if edited else 'no_action_within_budget',**meta)
        aliases.append(row);return mid
    if eligible:
        data,distance_path=distances(rec,source)
        # First legal patch within each original parent, then fixed parent hash order.
        for seed in SEEDS:
            selected=[]
            for parent,d in target.groupby('original_parent'):
                units=sorted(set(map(int,d.patch_index)),key=lambda i:hash_order('V1.21','patch',seed,rec.wsi_id,int(parent),source['patch_ids'][i]))
                for i in units:
                    assert labels[i]==2 and source['old_parents'][i]==parent
                    if allowed(pixels[i],total,Q[-1]):
                        selected.append((int(parent),i));break
            selected.sort(key=lambda z:hash_order('V1.21','parent',seed,rec.wsi_id,z[0]))
            parentorders.append(dict(seed=seed,parent_patch_sequence=selected,
                unavailable_patch_indices=[int(i) for i in sorted(set(map(int,target.patch_index))) if not allowed(pixels[i],total,Q[-1])]))
            for q in Q:
                chosen=[];area=0
                for parent,i in selected:
                    if not allowed(area+int(pixels[i]),total,q):break
                    chosen.append(i);area+=int(pixels[i])
                m=labels.copy();m[chosen]=19
                register(m,'M19',seed,q,selected_patch_indices=chosen)
                if seed==SEEDS[0]:
                    bridge=labels.copy();bridge[chosen]=data['runner_up'][chosen]
                    register(bridge,'Mnext',seed,q,selected_patch_indices=chosen)
        # Exact floating boundary: runner below S02 wins equality, otherwise nextafter.
        steps=defaultdict(list)
        for i in np.flatnonzero(labels==2):
            gap=float(data['gap'][i]);h=gap if data['runner_up'][i]<2 else float(np.nextafter(gap,np.inf))
            if h==0:h=float(np.nextafter(0.,np.inf))
            steps[h].append(int(i))
        cumulative=0;enumeration=[dict(h=0.,h_hex=0..hex(),cumulative_pixels=0,added_patch_indices=[])]
        for h,units in sorted(steps.items()):
            cumulative+=int(pixels[units].sum());enumeration.append(dict(h=h,h_hex=float(h).hex(),cumulative_pixels=cumulative,added_patch_indices=units))
        for q in Q:
            feasible=[p for p in enumeration if allowed(p['cumulative_pixels'],total,q)]
            best=max(feasible,key=lambda p:(p['cumulative_pixels'],-p['h']))
            h=best['h'];m=gap_labels(labels,data['runner_up'],data['gap'],h)
            oracle=full20_labels(data['squared_distances'],h)
            assert np.array_equal(m,oracle),(patient,q,'independent full20 boundary')
            assert int(pixels[m!=labels].sum())==best['cumulative_pixels']
            register(m,'W',None,q,h=h,h_hex=float(h).hex(),distance_path=distance_path)
            platforms.append(dict(q=q,h=h,h_hex=float(h).hex(),chosen_pixels=best['cumulative_pixels'],complete_platform=True))
        js(RUN/'datasets/assignments'/patient/'PLATFORMS.json',dict(original_S02_pixels=total,platforms=enumeration,selection=platforms,uses_risk=False))
        candidates,exposure,counts=original_edge_candidates(rec,source)
        historical=frame(V113/'results/edit_mask_labels.tsv');hm=frame(V113/'results/edit_masks.tsv')
        for op in ['PCP','PCC','PPP']:
            oid='G_TRI_'+op+'_OPEN'
            selected=historical[historical.patient_id.eq(patient)&historical.slot.eq(25)&historical.experiment.eq('T')&historical.tier.eq('all_target')&historical.k.eq(1)&historical.seed.eq(2026101701)&historical.operation_id.eq(oid)&historical.mask_id.notna()]
            oldid=None
            if len(selected):
                oldids=selected.mask_id.unique();assert len(oldids)==1
                oldid=oldids[0];row=hm[hm.mask_id.eq(oldid)];assert len(row)==1
                pair=json.loads(row.edges.iloc[0]);assert len(pair)==1;edge=tuple(map(int,pair[0]));assert edge in candidates[op]
                identity=json.loads(row.original_identity.iloc[0]);selection='registered_V113_exact_identity'
            elif candidates[op]:
                edge=min(candidates[op],key=lambda p:hash_order('V1.21','edge',oid,patient,rec.wsi_id,*p));identity=None;selection='fixed_hash_first_legal_original_physical_edge'
            else:
                edges.append(dict(operation=oid,query_slot=3+['PCP','PCC','PPP'].index(op),status='original_background_absent',mask_id=None));continue
            mid=patient+'_E_'+hash_order('V1.21','P_to_none',patient,rec.wsi_id,*edge)[:18]
            masks.setdefault(mid,dict(mask_id=mid,patient_id=patient,kind='relation',edges=[edge],changed_pixels=0,
                changed_area_um2=0.,q_actual_S02=None,changed_patches=0,original_identity=identity,historical_mask_id=oldid))
            edges.append(dict(operation=oid,query_slot=3+['PCP','PCC','PPP'].index(op),status='available',mask_id=mid,edges=[edge],
                selection=selection,historical_mask_id=oldid,multi_background_exposure=dict(exposure[edge]),original_identity=identity))
        assert len(aliases)==25
    else:
        distance_path=None
        for arm,seeds in [('M19',SEEDS),('Mnext',[SEEDS[0]]),('W',[None])]:
            for seed in seeds:
                for q in Q:aliases.append(dict(patient_id=patient,source_id=rec.source_id,cohort=rec.cohort,arm=arm,seed=seed,q=q,mask_id=None,status='not_applicable_original_target_absent',q_actual_S02=None,changed_pixels=None))
        edges=[dict(operation='G_TRI_'+op+'_OPEN',query_slot=3+j,status='not_applicable_original_target_absent',mask_id=None) for j,op in enumerate(['PCP','PCC','PPP'])]
    record=dict(at=now(),patient_id=patient,source_id=rec.source_id,cohort=rec.cohort,phase=phase,original_S02_pixels=total,
        eligible=eligible,actual_PCP_C_S02_footprint_rows=len(target),aliases=aliases,masks=list(masks.values()),
        parent_orders=parentorders,W_selections=platforms,edge_queries=edges,source_array_sha256=sha(RUN/'cache'/patient/'source_array_identity.npz'),
        responses_read=False,geometry_modified=False)
    js(output,record);say('QUERY_PLAN_LOCKED',patient=patient,eligible=eligible,unique_masks=len(masks),phase=phase)
    return record

def main():
    patient=sys.argv[1];phase=sys.argv[2];assert phase in ['P1','P2']
    build_patient(patient,phase)

if __name__=='__main__':main()
