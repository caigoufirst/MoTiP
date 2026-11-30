from tissue_engine import *
from support_audit import classify

def input_ledger(ds,b,p0,p1,identity,mid,patient,mapping,ranges):
    rows=[];groups=b['state'].get('groups',[]);target=set()
    for g in groups:
        if g['composition']=='S02_S02_S19':target.update([int(g['a_col']),*map(int,g['x_cols'])])
    mm=mapping[mapping.model_identity.eq(identity)&mapping.retained_model_coordinate]
    values={'AP_registered_raw':(np.asarray(p0['raw']).ravel(),np.asarray(p1['raw']).ravel())}
    for a,c in zip(p0['bone']['parts'],p1['bone']['parts']):values[a['bank']+'_standardized']=(np.asarray(a['standardized']).ravel(),np.asarray(c['standardized']).ravel())
    for component,group in mm.groupby('component',sort=False):
        group=group.sort_values('coordinate_index').copy();ix=group.coordinate_index.to_numpy(int);a,c=values[component]
        group['before']=a[ix];group['after']=c[ix]
        group=group.merge(ranges[ranges.model_identity.eq(identity)&ranges.component.eq(component)][['coordinate_index','training_min','training_max']],on='coordinate_index',validate='one_to_one')
        group['mask_id']=mid;group['patient_id']=patient
        group['changed']=group.before!=group.after
        group['before_exceedance']=np.maximum(np.maximum(group.training_min-group.before,group.before-group.training_max),0.)
        group['after_exceedance']=np.maximum(np.maximum(group.training_min-group.after,group.after-group.training_max),0.)
        group['before_outside']=group.before_exceedance>1e-12;group['after_outside']=group.after_exceedance>1e-12
        group['support_category']=classify(group);group['delta_eta']=(group.after-group.before)*group.contribution_coefficient
        group['absolute_delta_eta']=abs(group.delta_eta)
        group['block']='coarse_global' if component=='area_standardized' else 'coarse_local_and_flags' if component=='area_local_standardized' else 'other_AP_or_composition'
        if component=='AP_registered_raw':group.loc[group.raw_index.isin(target),'block']='target_block'
        rows.append(group)
    d=pd.concat(rows,ignore_index=True);total=float(d.absolute_delta_eta.sum());d['absolute_contribution_share']=d.absolute_delta_eta/total if total>0 else np.nan
    d['exceedance_direction']=np.select([d.after_exceedance>d.before_exceedance,d.after_exceedance<d.before_exceedance],['increased','decreased'],default='unchanged')
    delta=p1['eta']-p0['eta'];error=abs(delta-d.delta_eta.sum());assert error<=1e-10,(identity,mid,error)
    parts={k:float(d.loc[d.block.eq(k),'delta_eta'].sum()) for k in ['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']}
    has_target=b['representation']=='CLOSURE_FULL111'
    diff=(d.after-d.before).to_numpy(float);newoutside=d.after_outside&~d.before_outside
    component_magnitude={name:dict(changed=int(g.changed.sum()),L1=float(abs(g.after-g.before).sum()),L2=float(np.linalg.norm(g.after-g.before)),Linf=float(abs(g.after-g.before).max())) for name,g in d.groupby('component')}
    summary=dict(before_any_outside=bool(d.before_outside.any()),after_any_outside=bool(d.after_outside.any()),newly_any_outside=bool((d.after_outside&~d.before_outside).any()),changed_input_coordinates=int(d.changed.sum()),input_delta_L1=float(abs(diff).sum()),input_delta_L2=float(np.linalg.norm(diff)),input_delta_Linf=float(abs(diff).max(initial=0)),component_input_change_magnitudes=json.dumps(component_magnitude,separators=(',',':')),sum_absolute_coordinate_delta_eta=total,newly_outside_signed_delta_eta=float(d.loc[newoutside,'delta_eta'].sum()),newly_outside_absolute_contribution_share=float(d.loc[newoutside,'absolute_delta_eta'].sum()/total) if total>0 else np.nan,
        before_outside_coordinates=int(d.before_outside.sum()),after_outside_coordinates=int(d.after_outside.sum()),newly_outside_coordinates=int((d.after_outside&~d.before_outside).sum()),
        unchanged_preexisting_outside_coordinates=int((d.before_outside&~d.changed).sum()),full_input_dimensions=len(d),ledger_error=float(error),
        delta_eta_target_block=parts['target_block'] if has_target else np.nan,target_block_representation='registered_amount_and_allocation' if has_target else 'not_represented',
        delta_eta_clinical_fixed=0.,range_schema='registered_AP_and_backbone_coarse_inputs; fixed_clinical_saved_separately',
        **{'delta_eta_'+k:v for k,v in parts.items() if k!='target_block'})
    return d,summary

def parent_ledger(before,after,mid):
    s=before.src;d=pd.DataFrame({'old_parent':before.patch_parent,'new_parent':after.patch_parent,'pixels':s.pixels,'edited':before.labels!=after.labels})
    overlaps=d.groupby(['old_parent','new_parent'],sort=True).agg(overlap_pixels=('pixels','sum'),units=('pixels','size'),edited_units=('edited','sum')).reset_index()
    od=overlaps.groupby('old_parent').new_parent.nunique();nd=overlaps.groupby('new_parent').old_parent.nunique()
    s02_remaining={p:len({int(q) for q in overlaps.loc[overlaps.old_parent.eq(p),'new_parent'] if after.states[int(q)]==2}) for p in np.flatnonzero(before.states==2)}
    rows=[]
    for r in overlaps.itertuples():
        old,new=r.old_parent,r.new_parent;split=od[old]>1;merge=nd[new]>1;exact=before.parent_identity[old]==after.parent_identity[new]
        kind='split_and_merge' if split and merge else 'split' if split else 'merge' if merge else 'identity_retained' if exact and before.states[old]==after.states[new] else 'one_to_one_state_change' if exact else 'one_to_one_support_change'
        rows.append(dict(mask_id=mid,patient_id=s.patient,old_parent=old,new_parent=new,old_state=int(before.states[old]),new_state=int(after.states[new]),old_identity=before.parent_identity[old],new_identity=after.parent_identity[new],
            overlap_pixels=int(r.overlap_pixels),units=r.units,edited_units=r.edited_units,old_parent_pixels=int(before.parent_area[old]*4),new_parent_pixels=int(after.parent_area[new]*4),
            old_descendants=int(od[old]),old_S02_remaining_components=s02_remaining.get(old,None),new_ancestors=int(nd[new]),transition=kind,support_partition_exact=exact))
    assert sum(r['overlap_pixels'] for r in rows)==int(s.pixels.sum())
    return pd.DataFrame(rows),dict(original_parents=before.np,edited_parents=after.np,split_old_parents=int((od>1).sum()),merged_new_parents=int((nd>1).sum()),parent_delta=after.np-before.np,
        original_S02_parents=int((before.states==2).sum()),edited_S02_parents=int((after.states==2).sum()),original_S19_parents=int((before.states==19).sum()),edited_S19_parents=int((after.states==19).sum()),fragmented_original_S02_parents=sum(n>1 for n in s02_remaining.values()),emptied_original_S02_parents=sum(n==0 for n in s02_remaining.values()),original_S02_remaining_components_total=sum(s02_remaining.values()))

def descriptors(g):
    records=[]
    for i,r in enumerate(g.base_loci):
        units=g.unit_support(r);support=hashlib.sha256(np.array(units,dtype='<i4').tobytes()).hexdigest();nodes=tuple(p for p in r[:3] if p>=0)
        nodeids=tuple(sorted(g.parent_identity[p] for p in nodes))
        key=(nodeids,r[3],r[5],r[6],support)
        records.append(dict(instance_id='locus_%d'%i,kind='coarse23',view='CPU'[r[3]],type_key=numeric_key(r[5]),type_numeric=int(r[5]),support_identity=support,
            node_support_identities=list(nodeids),parent_ids=list(nodes),windows=list(r[6]),support_pixels=int(r[7]),unit_count=len(units),patch_indices=list(units),_identity=key,_group=('coarse23',r[3],support)))
    for w,(keys,masks) in g.base_ap.items():
        for i in range(len(keys)):
            parents=tuple(int(g.nodes[w][j]) for j in range(len(g.nodes[w])) if int(masks[i])>>j&1)
            units=tuple(sorted(p for p in g.src.window_patches[w] if g.patch_parent[p] in parents));support=hashlib.sha256(np.array(units,dtype='<i4').tobytes()).hexdigest()
            nodeids=tuple(sorted(g.parent_identity[p] for p in parents));key=(nodeids,w,int(keys[i]),support)
            records.append(dict(instance_id='ap_%d_%d'%(w,i),kind='AP_all_4to6',view='AP',type_key=str(int(keys[i])),type_numeric=int(keys[i]),support_identity=support,
                node_support_identities=list(nodeids),parent_ids=list(parents),windows=[w],support_pixels=int(g.src.pixels[list(units)].sum()),unit_count=len(units),patch_indices=list(units),_identity=key,_group=('AP_all_4to6',w,support)))
    return records

def motif_transitions(before,after,mid,old_descriptors=None):
    old=old_descriptors if old_descriptors is not None else descriptors(before);new=descriptors(after)
    oldid=defaultdict(list);newid=defaultdict(list)
    for i,r in enumerate(old):oldid[r['_identity']].append(i)
    for i,r in enumerate(new):newid[r['_identity']].append(i)
    status0={};status1={};link0={};link1={}
    for key in oldid.keys()&newid.keys():
        assert len(oldid[key])==len(newid[key])==1
        a,b=oldid[key][0],newid[key][0];status0[a]=status1[b]='identity_retained';link0[a]=[new[b]['instance_id']];link1[b]=[old[a]['instance_id']]
    og=defaultdict(list);ng=defaultdict(list)
    for i,r in enumerate(old):
        if i not in status0:og[r['_group']].append(i)
    for i,r in enumerate(new):
        if i not in status1:ng[r['_group']].append(i)
    for key in og.keys()&ng.keys():
        aa,bb=og[key],ng[key];status='one_to_one_transformation' if len(aa)==len(bb)==1 else 'many_to_many_ambiguous_same_support'
        for a in aa:status0[a]=status;link0[a]=[new[b]['instance_id'] for b in bb]
        for b in bb:status1[b]=status;link1[b]=[old[a]['instance_id'] for a in aa]
    rows=[]
    old_to_new=defaultdict(set);new_to_old=defaultdict(set)
    for a,b in zip(before.patch_parent,after.patch_parent):old_to_new[int(a)].add(int(b));new_to_old[int(b)].add(int(a))
    edited_set=set(np.flatnonzero(before.labels!=after.labels))
    for side,rr,status,links in [('before',old,status0,link0),('after',new,status1,link1)]:
        for i,r in enumerate(rr):
            parents=r['parent_ids'];splitmerge=any(len(old_to_new[p])>1 or any(len(new_to_old[q])>1 for q in old_to_new[p]) for p in parents) if side=='before' else any(len(new_to_old[p])>1 or any(len(old_to_new[q])>1 for q in new_to_old[p]) for p in parents)
            lineage=sorted({q for p in parents for q in (old_to_new[p] if side=='before' else new_to_old[p])})
            rows.append(dict(mask_id=mid,patient_id=before.patient,side=side,**{k:v for k,v in r.items() if not k.startswith('_')},transition=status.get(i,'disappeared_no_unique_successor' if side=='before' else 'born_no_unique_predecessor'),
                representation_key=('type_counts:' if r['kind']=='coarse23' else 'AP_all_counts:')+str(r['type_numeric']),representation_status_reference='tissue_type_representation.parquet',
                matched_instance_ids=links.get(i,[]),parent_split_merge_context=splitmerge,other_state_parent_lineage=lineage,edited_unit_count=len(edited_set.intersection(r['patch_indices'])),edited_support_pixels=int(before.src.pixels[list(edited_set.intersection(r['patch_indices']))].sum()),
                correspondence_rule='exact instance first; unique identical physical footprint second; ambiguous or unmatched kept without forced pairing'))
    return pd.DataFrame(rows)

def changed_inputs(before,after,mid,patient):
    rows=[]
    for key,v in before.items():
        new=after[key]
        if isinstance(v,np.ndarray):
            for j in np.flatnonzero(v!=new):rows.append(dict(mask_id=mid,patient_id=patient,input_family=key,coordinate=str(j),before=float(v[j]),after=float(new[j]),delta=float(new[j]-v[j])))
        elif isinstance(v,dict):
            for j in sorted(set(v)|set(new)):
                a,b=v.get(j,0),new.get(j,0)
                if a!=b:rows.append(dict(mask_id=mid,patient_id=patient,input_family=key,coordinate=str(j),before=float(a),after=float(b),delta=float(b-a)))
        elif v!=new:rows.append(dict(mask_id=mid,patient_id=patient,input_family=key,coordinate='scalar',before=float(v),after=float(new),delta=float(new-v)))
    return pd.DataFrame(rows)
