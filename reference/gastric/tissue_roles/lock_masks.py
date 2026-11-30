from tissue_engine import *

def articulation(states,edges):
    sys.setrecursionlimit(200000)
    adj=defaultdict(list)
    for a,b in edges:
        if states[a]==states[b]==2:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
    disc={};low={};found=set();clock=[0]
    def visit(a,parent=-1):
        disc[a]=low[a]=clock[0];clock[0]+=1;children=0
        for b in adj[a]:
            if b==parent:continue
            if b not in disc:
                children+=1;visit(b,a);low[a]=min(low[a],low[b])
                if parent>=0 and low[b]>=disc[a]:found.add(a)
            else:low[a]=min(low[a],disc[b])
        if parent<0 and children>1:found.add(a)
    for a in np.flatnonzero(states==2):
        if int(a) not in disc:visit(int(a))
    return found

def main():
    assert read(OUT/'I2_COMPLETE.json')['passed']
    ds=Repository(tissue=True);cfg=read(RUN/'protocol/TISSUE_PILOT_CONFIG.json')
    masks={};labels=[];unitrows=[];sentinels=[];candidates=defaultdict(list);sources={};rng_receipts=[];windowaudit=[]
    def register(src,indices,kind,q=None,seed=None,sentinel_class=None):
        indices=np.sort(np.asarray(indices,int));keys=sorted(src.ids[indices]);assert np.all(src.states[indices]==2)
        identity=hashlib.sha256((src.patient+'\nS02_to_S19\n'+'\n'.join(keys)).encode()).hexdigest()
        mid='tissue_'+identity[:24] if len(indices) else 'zero_'+src.patient
        actual_pixels=int(src.pixels[indices].sum());total=int(src.pixels[src.states==2].sum())
        label=dict(mask_id=mid,patient_id=src.patient,wsi_id=src.record.wsi_id,source_id=src.record.source_id,selection_rank=src.record.selection_rank,kind=kind,q_nominal=q,seed=seed,sentinel_class=sentinel_class,
            edited_units=len(indices),edited_support_pixels=actual_pixels,edited_area_um2=actual_pixels*.25,A_S02_pixels=total,A_S02_um2=total*.25,q_actual=actual_pixels/total,
            original_parent_exposure=len(set(src.old.region_id.to_numpy()[indices])),status='NA_no_actual_edit' if q and not len(indices) else 'reference' if not len(indices) else 'executable')
        labels.append(label)
        if mid not in masks:
            masks[mid]=dict(label,patch_indices=indices.tolist(),stable_keys=keys,mask_sha256=identity)
            for i in indices:unitrows.append(dict(mask_id=mid,patient_id=src.patient,wsi_id=src.record.wsi_id,patch_index=int(i),patch_id=src.ids[i],original_state=2,edited_state=19,effective_support_pixels=int(src.pixels[i]),area_um2=float(src.pixels[i]*.25),original_parent=int(src.old.region_id.iloc[i])))
        return label
    for r in ds.training_cases.sort_values('selection_rank').itertuples():
        src=Source(ds,r);sources[src.patient]=src
        expected_ap={(2*((int(col)+1)//4),2*((int(row)+1)//4)) for row,col in src.xy}
        actual_ap={(src.windows[w]['i'],src.windows[w]['j']) for w in src.ap_window_set}
        assert expected_ap==actual_ap,('AP domain is not all positive-support aligned tiles',src.patient,len(expected_ap),len(actual_ap))
        windowaudit.append(dict(patient_id=src.patient,AP_windows=len(actual_ap),expected_positive_D_AP_tiles=len(expected_ap),AP_domain_is_label_independent=True,coarse_windows=src.coarse_nw,all_original_boundary_windows_preserved=True))
        src.contacts.to_parquet(src.cache/'original_patch_contacts.parquet',index=False,compression='zstd')
        states=src.states;pp=partition(src.ids,states,src.edges);sizes=np.bincount(pp)
        merge=set();adj=defaultdict(set)
        for a,b in src.edges:
            adj[int(a)].add(int(b));adj[int(b)].add(int(a))
            if states[a]==2 and states[b]==19:merge.add(int(a))
            if states[b]==2 and states[a]==19:merge.add(int(b))
        split=articulation(states,src.edges)
        preserve=[int(i) for i in np.flatnonzero(states==2) if sizes[pp[i]]==1 and not any(states[j]==19 for j in adj[int(i)])]
        for cls,indices in [('merge_with_original_S19',merge),('split_original_S02_via_articulation',split),('topology_preserving_state_change',preserve)]:
            for i in sorted(indices,key=lambda i:src.ids[i]):candidates[cls].append((int(r.selection_rank),r.wsi_id,src.ids[i],src.patient,int(i)))
        ordered=np.array(sorted(np.flatnonzero(states==2),key=lambda i:src.ids[i]),int)
        assert len(ordered)==r.S02_units and int(src.pixels[ordered].sum())==r.S02_support_pixels
        register(src,[],'SEM01',0,None)
        for seed in cfg['dose']['seeds']:
            rng=np.random.Generator(np.random.PCG64(seed));permuted=ordered[rng.permutation(len(ordered))];cum=np.cumsum(src.pixels[permuted],dtype=np.int64)
            rng_receipts.append(dict(patient_id=src.patient,seed=seed,generator='numpy.random.Generator(PCG64)',numpy_version=np.__version__,stable_order_sha256=ah(ordered),permutation_sha256=ah(permuted)))
            previous=set()
            for num,den in [(1,10),(1,2)]:
                budget=(int(cum[-1])*num)//den;n=int(np.searchsorted(cum,budget,side='right'));chosen=permuted[:n]
                assert previous.issubset(set(chosen));previous=set(chosen)
                assert int(src.pixels[chosen].sum())<=budget
                if n<len(permuted):assert int(cum[n])>budget
                register(src,chosen,'SEM01',num/den,seed)
        register(src,ordered,'SEM01',1,None)
    # Explicit original patch -> original canonical parent -> original target
    # instance memberships. Support atoms are rebuilt from complete patch cells.
    targetnums=set(frame(OUT/'tissue_target_catalog.tsv').type_numeric.astype(int));memberships=[];instances=[];parentmaps=[]
    for patient,src in sources.items():
        with np.load(src.cache/'zero/full_inputs.npz') as f:pp=f['patch_parent'].copy()
        parents=frame(src.cache/'zero/parents.parquet').set_index('parent_id')
        for p in np.unique(pp):
            oldids=src.old.region_id.to_numpy()[pp==p];assert len(np.unique(oldids))==1
            parentmaps.append(dict(patient_id=patient,historical_parent=int(oldids[0]),canonical_original_parent=int(p),support_identity=parents.loc[p,'support_identity'],support_pixels=int(src.pixels[pp==p].sum())))
        atomkeys=sorted({(int(pp[i]),int((col+1)//2),int((row+1)//2)) for i,(row,col) in enumerate(src.xy)})
        aid={key:i for i,key in enumerate(atomkeys)};atompatch=defaultdict(list)
        for i,(row,col) in enumerate(src.xy):atompatch[aid[(int(pp[i]),int((col+1)//2),int((row+1)//2))]].append(i)
        loci=frame(src.cache/'zero/loci.parquet');loci=loci[loci.type_numeric.isin(targetnums)]
        for r in loci.itertuples():
            units=sorted(i for a in r.atoms for i in atompatch[int(a)])
            instance='locus_%d'%r.locus_id
            instances.append(dict(patient_id=patient,instance_id=instance,type_numeric=int(r.type_numeric),view=int(r.view),windows=list(map(int,r.windows)),support_pixels=int(r.area_px),units=len(units)))
            for i in units:memberships.append(dict(patient_id=patient,wsi_id=src.record.wsi_id,patch_index=i,patch_id=src.ids[i],original_parent=int(src.old.region_id.iloc[i]),canonical_original_parent=int(pp[i]),instance_id=instance,type_numeric=int(r.type_numeric),effective_support_pixels=int(src.pixels[i])))
    save('original_target_instances.parquet',instances);save('original_unit_target_memberships.parquet',memberships)
    save('original_parent_identity_map.tsv',parentmaps)
    clinical=ds.co[ds.co.patient_id.isin(ds.training_cases.patient_id)][['patient_id','row_index','age','male','stage']].copy()
    clinical['unchanged_for_all_masks']=True;clinical['source']=CFG['sources']['cohort'];save('clinical_fixed_inputs.tsv',clinical)
    for cls in cfg['sentinels']['classes']:
        selected=sorted(candidates[cls])[:2]
        if not selected:sentinels.append(dict(sentinel_class=cls,status='no_real_sentinel',selection_uses_risk=False))
        for rank,wsi,key,patient,i in selected:
            label=register(sources[patient],[i],'sentinel',None,None,cls)
            sentinels.append(dict(sentinel_class=cls,status='locked',mask_id=label['mask_id'],patient_id=patient,wsi_id=wsi,patch_id=key,patch_index=i,selection_rank=rank,selection_uses_risk=False))
    unique=[m for m in masks.values() if m['edited_units']>0]
    assert len(unique)<=48 and len([m for m in unique if m['kind']=='SEM01'])<=42
    save('tissue_edit_masks.tsv',labels);save('tissue_edit_units.parquet',unitrows);save('sentinel_selection.tsv',sentinels);save('mask_rng_receipts.tsv',rng_receipts)
    save('window_domain_audit.tsv',windowaudit)
    codehash={str(p.relative_to(RUN)):sha(p) for p in (RUN/'code').glob('*') if p.is_file() and p.suffix in ['.py','.cpp']}
    assets=read(RUN/'inputs_manifest.json')['inputs'];assets.update(INPUTS)
    js(OUT/'MASK_LOCK.json',dict(at=now(),before_all_nonzero_tissue_predictions=True,semantic_dictionary='v16_2i_full_P356_seed011',S='S02',T='S19',masks=list(masks.values()),
        unique_nonzero_masks=len(unique),unique_nonzero_model_states=4*len(unique),label_records=len(labels),dose_rule=cfg['dose'],sentinel_selection_rule=cfg['sentinels'],models=ds.models.to_dict('records'),
        code_sha256=codehash,source_asset_sha256={p:v['sha256'] for p,v in assets.items()},AP_kernel_sha256=sha(CFG['sources']['AP_kernel']),
        mask_manifest_sha256=sha(OUT/'tissue_edit_masks.tsv'),unit_masks_sha256=sha(OUT/'tissue_edit_units.parquet'),original_target_memberships_sha256=sha(OUT/'original_unit_target_memberships.parquet'),no_response_selection=True,new_training=False))
    say('I3_MASKS_LOCKED',unique_nonzero_masks=len(unique),sentinel_records=len(sentinels))

if __name__=='__main__':main()
