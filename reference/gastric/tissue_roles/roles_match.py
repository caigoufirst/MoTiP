"""Original-only J2: full caliper candidates, optimal parent matching, mask lock."""
from common import *
from parquet_stream import merge_parquet
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import pdist

NCFG=read(RUN/'protocol/NODE_ROLE_CONFIG.json')
QUESTIONS={'Q_PCPC':('PCP_C_S02',[1,4]),'Q_PCC':('PCC_S02',[1])}
NEIGH=[f'neighbor_S{s:02d}' for s in range(20)]
COST=['log1p_parent_area','log1p_C_degree','log1p_P_degree',*NEIGH,'S02_boundary_hops','adjacent_S19_components','S02_remaining_components','observation_boundary']
R0=['original_S02_area_fraction','original_S19_area_fraction','log1p_total_area','original_risk730','log1p_edited_area','k','q_global','q_global_squared']
R1=['mean_log1p_parent_area','mean_log1p_C_degree','mean_log1p_P_degree',*['mean_'+s for s in NEIGH],'mean_S02_boundary_hops','boundary_hops_missing_fraction','fraction_observation_boundary','fraction_S02_articulation','mean_single_removal_S02_remaining_components','fraction_patch_S19_contact','mean_adjacent_S19_component_count','mean_pairwise_patch_distance','max_pairwise_patch_distance','single_patch_flag']
R2=['log1p_E_PCPC','log1p_E_PCPP','log1p_E_PCC','log1p_E_PPP','F_target','q_global_times_log1p_E_target']

def large(name):
    target=SCRATCH/'artifacts'/name;target.parent.mkdir(parents=True,exist_ok=True)
    link=OUT/name
    link.parent.mkdir(parents=True,exist_ok=True)
    if not link.exists() and not link.is_symlink():link.symlink_to(target)
    return target

def stable(*v):return int(hashlib.sha256('|'.join(map(str,v)).encode()).hexdigest()[:16],16)
def rng_for(seed,patient,question,arm):return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,stable(patient)%2**32,stable(question)%2**32,stable(arm)%2**32])))
def distance(df):
    d=pdist(df[['center_x_um','center_y_um']].to_numpy(float))
    return (float(d.mean()),float(d.max())) if len(d) else (0.,0.)

def feature_manifest():
    rows=[]
    for rule,names in [('R0',R0),('R1',R1),('R2',R2)]:
        for name in names:rows.append(dict(feature=name,introduced_at=rule,available_before_nonzero_prediction=True,source='original_graph_and_locked_mask_or_original_zero_risk',arm_label_input=False,edited_features_input=False,train_partition_imputation_and_scaling_required=True))
    save('rule_feature_manifest.tsv',rows)

def main():
    assert read(OUT/'J1_COMPLETE.json')['passed']
    assert not list((RUN/'cache').glob('states/*/COMPLETE.json'))
    units=frame(OUT/'original_unit_covariates.parquet');members=frame(OUT/'unit_role_memberships.parquet')
    cases=frame(RUN/'protocol/NODE_ROLE_CASES.tsv');feature_manifest()
    for v in ['parent_area','C_degree','P_degree']:units['log1p_'+v]=np.log1p(units[v])
    weights=units.patient_id.map(1/units.groupby('patient_id').size()).to_numpy(float)/len(cases)
    medians={};means={};scales={}
    z=units[COST].to_numpy(float)
    for j,name in enumerate(COST):
        finite=np.isfinite(z[:,j]);ix=np.argsort(z[finite,j],kind='stable');values=z[finite,j][ix];ww=weights[finite][ix]
        median=float(values[np.searchsorted(np.cumsum(ww),ww.sum()/2)]) if len(values) else 0.
        medians[name]=median;z[~finite,j]=median
        means[name]=float(np.sum(weights*z[:,j]));scales[name]=float(np.sqrt(np.sum(weights*(z[:,j]-means[name])**2)))
        z[:,j]=(z[:,j]-means[name])/scales[name] if scales[name]>1e-14 else 0.
    js(OUT/'matching_scales.json',dict(at=now(),fields=COST,median=medians,mean=means,scale=scales,weighting='patient_equal_then_all_original_S02_units_equal',zero_variance_weight=0,not_reused_for_rule_cv=True))
    units['_global_row']=np.arange(len(units));allpairs=[];support=[];candidatepaths=[];balance=[]
    for rec in cases.itertuples():
        u=units[units.patient_id.eq(rec.patient_id)].copy();mem=members[members.patient_id.eq(rec.patient_id)]
        for question,(role,ks) in QUESTIONS.items():
            target_parents=set(mem.loc[mem.role_id.eq(role),'original_parent']);target_units=set(mem.loc[mem.role_id.eq(role),'patch_index'])
            M=u[u.patch_index.isin(target_units)].sort_values('stable_key');L=u[~u.original_parent.isin(target_parents)].sort_values('stable_key')
            dest=large(f'candidates/{rec.patient_id}_{question}.parquet');writer=None;best={};reject=Counter();nlegal=0
            l=L.reset_index(drop=True);lz=z[l._global_row.to_numpy(int)];ln=l[NEIGH].to_numpy(float);la=l.unit_area.to_numpy(float)
            for m in M.itertuples():
                n=len(l)
                if not n:continue
                errors=np.zeros(n,np.uint16)
                rules=[('unit_area',abs(la-m.unit_area)/m.unit_area<=.01),('parent_single_patch',l.parent_single_patch.to_numpy()==m.parent_single_patch),('S02_articulation',l.S02_articulation.to_numpy()==m.S02_articulation),('direct_S19_contact',l.patch_S19_contact.to_numpy()==m.patch_S19_contact),('both_low_order_relations',l.parent_C_to_S19.to_numpy()&l.parent_P_to_S02.to_numpy()&m.parent_C_to_S19&m.parent_P_to_S02),('parent_area_ratio',(l.parent_area.to_numpy()/m.parent_area>=.25)&(l.parent_area.to_numpy()/m.parent_area<=4)),('C_degree',abs(l.C_degree.to_numpy()-m.C_degree)<=np.maximum(2,.5*np.maximum(l.C_degree.to_numpy(),m.C_degree))),('P_degree',abs(l.P_degree.to_numpy()-m.P_degree)<=np.maximum(2,.5*np.maximum(l.P_degree.to_numpy(),m.P_degree))),('neighbor_L1',abs(ln-np.array([getattr(m,k) for k in NEIGH])).sum(1)<=.75),('same_wsi_spec',(l.wsi_id.to_numpy()==m.wsi_id)&(l.unit_spec.to_numpy()==m.unit_spec))]
                for bit,(name,ok) in enumerate(rules):errors[~ok]|=1<<bit;reject[name]+=int((~ok).sum())
                cost=((lz-z[m._global_row])**2).sum(1) if hasattr(m,'_global_row') else ((lz-z[int(u.loc[u.patch_index.eq(m.patch_index),'_global_row'].iloc[0])])**2).sum(1)
                passed=errors==0;nlegal+=int(passed.sum())
                d=pd.DataFrame(dict(patient_id=rec.patient_id,question_id=question,M_parent=m.original_parent,M_patch=m.patch_index,L_parent=l.original_parent.to_numpy(int),L_patch=l.patch_index.to_numpy(int),rejection_bits=errors,passed=passed,cost=cost))
                table=pa.Table.from_pandas(d,preserve_index=False)
                if writer is None:writer=pq.ParquetWriter(dest,table.schema,compression='zstd')
                writer.write_table(table)
                for j in np.flatnonzero(passed):
                    ll=l.iloc[j];key=(int(m.original_parent),int(ll.original_parent));value=(float(cost[j]),stable(NCFG['matching']['matching_seed'],m.stable_key,ll.stable_key),int(m.patch_index),int(ll.patch_index))
                    if key not in best or value<best[key]:best[key]=value
            if writer is not None:writer.close();candidatepaths.append(dest)
            mp=sorted({k[0] for k in best},key=lambda x:stable(NCFG['matching']['matching_seed'],rec.patient_id,question,'M',x));lp=sorted({k[1] for k in best},key=lambda x:stable(NCFG['matching']['matching_seed'],rec.patient_id,question,'L',x));pairs=[]
            if best:
                mi={p:i for i,p in enumerate(mp)};li={p:i for i,p in enumerate(lp)};penalty=(max(v[0] for v in best.values())+1)*(min(len(mp),len(lp))+1)
                cost=np.full((len(mp),len(lp)+len(mp)),penalty);cost[:,:len(lp)]=2*penalty
                aa=[];bb=[]
                for (a,b),v in best.items():cost[mi[a],li[b]]=v[0];aa.append(mi[a]);bb.append(li[b])
                ix,jx=linear_sum_assignment(cost)
                for i,j in zip(ix,jx):
                    if j>=len(lp) or (mp[i],lp[j]) not in best:continue
                    v=best[mp[i],lp[j]];pairs.append(dict(patient_id=rec.patient_id,wsi_id=rec.wsi_id,source_id=rec.source_id,selection_rank=rec.selection_rank,question_id=question,role_id=role,M_parent=mp[i],L_parent=lp[j],M_patch=v[2],L_patch=v[3],cost=v[0]))
                graph=coo_matrix((np.ones(len(aa)),(aa,bb)),shape=(len(mp),len(lp))).tocsr();maxcard=int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum());assert len(pairs)==maxcard
            allpairs.extend(pairs)
            support.append(dict(patient_id=rec.patient_id,source_id=rec.source_id,selection_rank=rec.selection_rank,question_id=question,target_role_parents=len(target_parents),target_footprint_units=len(M),non_target_parent_units=len(L),all_patch_pairs=len(M)*len(L),legal_patch_pairs=nlegal,legal_parent_pairs=len(best),matched_parent_pairs=len(pairs),status='common_support' if pairs else 'no_common_support',rejection_counts=json.dumps(reject)))
            if pairs:
                dm=u.set_index('patch_index').loc[[p['M_patch'] for p in pairs]];dl=u.set_index('patch_index').loc[[p['L_patch'] for p in pairs]]
                for name in COST:
                    m=float(dm[name].mean());lmean=float(dl[name].mean());before_m=float(M[name].mean());before_l=float(L[name].mean());balance.append(dict(patient_id=rec.patient_id,question_id=question,feature=name,M_mean=m,L_mean=lmean,standardized_mean_difference=(m-lmean)/scales[name] if scales[name]>1e-14 else 0.,before_M_mean=before_m,before_L_mean=before_l,before_standardized_mean_difference=(before_m-before_l)/scales[name] if scales[name]>1e-14 else 0.,pairs=len(pairs)))
            say('MATCHED',patient=rec.patient_id,question=question,parent_pairs=len(pairs),legal_patches=nlegal)
    if candidatepaths:merge_parquet(candidatepaths,large('matching_candidates.parquet'))
    save('matching_pairs.tsv',allpairs);save('matching_balance.tsv',balance);save('common_support.tsv',support)
    js(OUT/'matching_rejection_dictionary.json',{str(i):name for i,name in enumerate(['unit_area','parent_single_patch','S02_articulation','direct_S19_contact','both_low_order_relations','parent_area_ratio','C_degree','P_degree','neighbor_L1','same_wsi_spec'])})
    lock_masks(units,members,cases,pd.DataFrame(allpairs))

def lock_masks(units,members,cases,pairs):
    masks={};labels=[];editunits=[];receipts=[];features=[];restore_ids=set();overlap=[]
    def register(rec,q,k,seed,arm,indices,status,attempt):
        u=units[units.patient_id.eq(rec.patient_id)].set_index('patch_index');indices=sorted(map(int,indices));d=u.loc[indices] if indices else u.iloc[:0];area=float(d.unit_area.sum());total=float(rec.S02_area_um2)
        mid='role_'+hashlib.sha256((rec.patient_id+'\nS02_to_S19\n'+'\n'.join(sorted(d.stable_key))).encode()).hexdigest()[:24] if indices else None
        row=dict(patient_id=rec.patient_id,wsi_id=rec.wsi_id,source_id=rec.source_id,selection_rank=rec.selection_rank,question_id=q,k=k,seed=seed,arm=arm,mask_id=mid,status=status,attempt=attempt,edited_units=len(indices) if indices else None,edited_area_um2=area if indices else None,edited_support_pixels=int(area*4) if indices else None,A_original_S02_um2=total,q_global=area/total if indices else None,original_parent_exposure=d.original_parent.nunique() if indices else None)
        labels.append(row)
        if indices:
            assert len(indices)==k and d.original_parent.nunique()==k and area/total<=.025
            if mid not in masks:
                masks[mid]=dict(row,patch_indices=indices,stable_keys=sorted(d.stable_key),mask_sha256=hashlib.sha256((rec.patient_id+'\n'+'\n'.join(sorted(d.stable_key))).encode()).hexdigest())
                for i,r in d.iterrows():editunits.append(dict(mask_id=mid,patient_id=rec.patient_id,wsi_id=rec.wsi_id,patch_index=i,patch_id=r.patch_id,original_parent=r.original_parent,original_state=2,edited_state=19,edited_support_pixels=r.unit_support_pixels,edited_area_um2=r.unit_area))
            features.append(planned_features(rec,q,k,mid,d,members[members.patient_id.eq(rec.patient_id)]))
        return row
    for rec in cases.itertuples():
        u=units[units.patient_id.eq(rec.patient_id)].set_index('patch_index');ordered=u.sort_values('stable_key').index.to_numpy(int)
        for q,(role,ks) in QUESTIONS.items():
            pool=pairs[pairs.patient_id.eq(rec.patient_id)&pairs.question_id.eq(q)].sort_values(['M_parent','L_parent']).reset_index(drop=True) if len(pairs) else pairs
            for seed in NCFG['dose']['seeds']:
                rng=rng_for(seed,rec.patient_id,q,'ML');initial=rng.permutation(len(pool));sequence=initial;accepted=None
                attempts=100 if 4 in ks and len(pool)>=4 else 1
                for attempt in range(attempts):
                    perm=initial if attempt==0 else rng.permutation(len(pool));chosen=pool.iloc[perm[:4]] if 4 in ks else pool.iloc[perm[:1]]
                    ok=len(chosen)>0
                    for k in ks:
                        if len(chosen)<k:ok=False;continue
                        dm=u.loc[chosen.M_patch.iloc[:k]];dl=u.loc[chosen.L_patch.iloc[:k]];am=dm.unit_area.sum();al=dl.unit_area.sum()
                        ok=ok and am/rec.S02_area_um2<=.025 and al/rec.S02_area_um2<=.025 and abs(al-am)/am<=.01
                        if k==4:
                            md=distance(dm)[0];ld=distance(dl)[0];ok=ok and md>0 and .5<=ld/md<=2
                    receipts.append(dict(patient_id=rec.patient_id,question_id=q,seed=seed,stream='ML',attempt=attempt,permutation_sha256=ah(perm),permutation=perm.tolist(),accepted=bool(ok)))
                    if ok:sequence=perm;accepted=attempt;break
                selections={}
                for k in ks:
                    chosen=pool.iloc[sequence[:k]];ok=len(chosen)==k and (k==1 or accepted is not None)
                    if ok:
                        dm=u.loc[chosen.M_patch];dl=u.loc[chosen.L_patch];am=dm.unit_area.sum();al=dl.unit_area.sum();ok=am/rec.S02_area_um2<=.025 and al/rec.S02_area_um2<=.025 and abs(am-al)/am<=.01
                    if ok:
                        selections[k]=(chosen.M_patch.tolist(),chosen.L_patch.tolist())
                        register(rec,q,k,seed,'M',selections[k][0],'executable',accepted if accepted is not None else 0);register(rec,q,k,seed,'L',selections[k][1],'executable',accepted if accepted is not None else 0)
                    else:
                        reason='NA_no_common_support' if not len(pool) else 'NA_insufficient_matched_parent_pairs' if len(pool)<k else 'NA_area_or_dispersion_budget'
                        register(rec,q,k,seed,'M',[],reason,None);register(rec,q,k,seed,'L',[],reason,None)
                rrng=rng_for(seed,rec.patient_id,q,'R');rselected={};first_k1=None
                for attempt in range(100):
                    perm=ordered[rrng.permutation(len(ordered))];unique=[];seen=set()
                    for i in perm:
                        p=int(u.loc[i,'original_parent'])
                        if p not in seen:seen.add(p);unique.append(int(i))
                        if len(unique)==max(ks):break
                    feasible={}
                    for k in ks:
                        if k not in selections:continue
                        chosen=unique[:k];am=u.loc[selections[k][0],'unit_area'].sum();ar=u.loc[chosen,'unit_area'].sum()
                        feasible[k]=len(chosen)==k and ar/rec.S02_area_um2<=.025 and abs(am-ar)/am<=.01
                    receipts.append(dict(patient_id=rec.patient_id,question_id=q,seed=seed,stream='R',attempt=attempt,permutation_sha256=ah(perm),permutation=unique,accepted=bool(feasible and all(feasible.values()))))
                    if feasible.get(1) and first_k1 is None:first_k1=(unique[:1],attempt)
                    if feasible and all(feasible.values()):
                        rselected={k:(unique[:k],attempt) for k in feasible};break
                if 1 not in rselected and first_k1 is not None:rselected[1]=first_k1
                for k in ks:
                    if k in rselected:register(rec,q,k,seed,'R',rselected[k][0],'executable',rselected[k][1])
                    else:register(rec,q,k,seed,'R',[],'NA_ML_unavailable' if k not in selections else 'NA_R_area_budget_after_100_attempts',None)
            # Independently rebuild recovery for first feasible seed, k4 preferred, per arm.
            for arm in ['M','L','R']:
                candidates=[r for r in labels if r['patient_id']==rec.patient_id and r['question_id']==q and r['arm']==arm and r['mask_id']]
                if candidates:restore_ids.add(sorted(candidates,key=lambda r:(-r['k'],r['seed']))[0]['mask_id'])
    d=pd.DataFrame(labels);save('edit_masks.tsv',d);save('edit_units.parquet',editunits)
    # CSV stores exact accepted/failed random choices; long ML permutation is explicit JSON.
    for row in receipts:row['permutation']=json.dumps(row['permutation'],separators=(',',':'))
    save('mask_rng_receipts.tsv',receipts)
    feat=pd.DataFrame(features).drop_duplicates(['mask_id','question_id']);save('planned_rule_features.tsv',feat)
    for (p,q,k,seed),group in d.groupby(['patient_id','question_id','k','seed']):
        yes=group[group.status.eq('executable')].set_index('arm')
        if 'M' in yes.index:
            for arm in ['L','R']:
                if arm in yes.index:
                    assert abs(yes.loc[arm,'edited_area_um2']-yes.loc['M','edited_area_um2'])/yes.loc['M','edited_area_um2']<=.01
        sets={a:set(masks[r.mask_id]['patch_indices']) for a,r in yes.iterrows()}
        for a,b in itertools.combinations(sets,2):overlap.append(dict(patient_id=p,question_id=q,k=k,seed=seed,arm_a=a,arm_b=b,overlap_units=len(sets[a]&sets[b]),same_mask=sets[a]==sets[b]))
    save('mask_overlap.tsv',overlap)
    all_overlap=[];exposures=[]
    for patient,group in d[d.status.eq('executable')].groupby('patient_id'):
        records=list(group.to_dict('records'));mm=members[members.patient_id.eq(patient)]
        for a,b in itertools.combinations(records,2):
            ua=set(masks[a['mask_id']]['patch_indices']);ub=set(masks[b['mask_id']]['patch_indices'])
            all_overlap.append(dict(patient_id=patient,question_a=a['question_id'],question_b=b['question_id'],k_a=a['k'],k_b=b['k'],seed_a=a['seed'],seed_b=b['seed'],arm_a=a['arm'],arm_b=b['arm'],mask_a=a['mask_id'],mask_b=b['mask_id'],overlap_units=len(ua&ub),same_actual_mask=a['mask_id']==b['mask_id']))
        for a in records:
            chosen=set(masks[a['mask_id']]['patch_indices'])
            for role in ['PCP_C_S02','PCP_P_S02','PCC_S02','PPP_S02']:
                selected=mm[mm.role_id.eq(role)&mm.patch_index.isin(chosen)]
                exposures.append(dict(patient_id=patient,question_id=a['question_id'],k=a['k'],seed=a['seed'],arm=a['arm'],mask_id=a['mask_id'],exposure_role=role,selected_role_units=selected.patch_index.nunique(),selected_units=len(chosen),fraction_selected_units_in_role=selected.patch_index.nunique()/len(chosen),unique_original_role_footprints=selected.footprint_id.nunique()))
    save('all_label_mask_overlap.tsv',all_overlap);save('mask_role_exposure.tsv',exposures)
    for (p,q,seed,arm),group in d.groupby(['patient_id','question_id','seed','arm']):
        group=group[group.status.eq('executable')].set_index('k')
        if 1 in group.index and 4 in group.index:assert set(masks[group.loc[1,'mask_id']]['patch_indices']).issubset(masks[group.loc[4,'mask_id']]['patch_indices'])
    assert len(masks)<=1125
    codehash={str(p.relative_to(RUN)):sha(p) for p in (RUN/'code').glob('*.py')}
    for m in masks.values():m['independent_full_restore_required']=m['mask_id'] in restore_ids
    estimates=dict(unique_nonzero_masks=len(masks),four_model_states=4*len(masks),independent_full_restores=len(restore_ids),predicted_scratch_GB=round(len(masks)*.075+5,2),data_disk_free_GB=round(shutil.disk_usage(RUN).free/1e9,2),scratch_free_GB=round(shutil.disk_usage(SCRATCH).free/1e9,2),parallel_patient_workers=12,estimated_worker_memory_GB=5,baseline_shared_read_only=True)
    js(OUT/'RESOURCE_ESTIMATE.json',estimates)
    locked=dict(at=now(),version='1.15',before_first_nonzero_prediction=True,questions=NCFG['questions'],dose=NCFG['dose'],matching=NCFG['matching'],masks=list(masks.values()),unique_nonzero_masks=len(masks),unique_nonzero_model_states=4*len(masks),labels=len(labels),independent_full_restore_mask_ids=sorted(restore_ids),code_sha256=codehash,AP_kernel_sha256=sha(CFG['sources']['AP_kernel']),artifacts_sha256={n:sha(OUT/n) for n in ['edit_masks.tsv','edit_units.parquet','matching_pairs.tsv','common_support.tsv','planned_rule_features.tsv','rule_feature_manifest.tsv','mask_rng_receipts.tsv','matching_scales.json','original_unit_covariates.parquet','unit_role_memberships.parquet','canonical_role_audit.tsv','mask_overlap.tsv','all_label_mask_overlap.tsv','mask_role_exposure.tsv']},no_response_selection=True,features_locked_before_nonzero=True)
    js(OUT/'MASK_LOCK.json',locked);js(OUT/'J2_COMPLETE.json',dict(passed=True,at=now(),**estimates))
    say('J2_LOCK_COMPLETE',**estimates)

def planned_features(rec,q,k,mid,d,members):
    total_area=float(json.loads((RUN/'cache'/rec.patient_id/'PREPARED.json').read_text()).get('total_area',0))
    # Read exact physical total from saved labels/pixels, not coarse footprint mass.
    with np.load(RUN/'cache'/rec.patient_id/'source_array_identity.npz') as f:total_area=float(f['pixels'].sum()*.25)
    area=float(d.unit_area.sum());qg=area/rec.S02_area_um2;mean_dist,max_dist=distance(d)
    selected=members[members.patch_index.isin(d.index)];counts={};coverage={}
    for short,role in [('PCPC','PCP_C_S02'),('PCPP','PCP_P_S02'),('PCC','PCC_S02'),('PPP','PPP_S02')]:
        rr=selected[selected.role_id.eq(role)];counts[short]=rr.footprint_id.nunique()
        coverage[short]=float((rr.groupby('footprint_id').patch_support_pixels.sum()/rr.groupby('footprint_id').role_support_pixels.first()).sum())
    target='PCPC' if q=='Q_PCPC' else 'PCC'
    return dict(mask_id=mid,patient_id=rec.patient_id,question_id=q,k=k,original_S02_area_fraction=rec.S02_area_um2/total_area,original_S19_area_fraction=rec.S19_area_um2/total_area,log1p_total_area=np.log1p(total_area),log1p_edited_area=np.log1p(area),q_global=qg,q_global_squared=qg*qg,mean_log1p_parent_area=np.log1p(d.parent_area).mean(),mean_log1p_C_degree=np.log1p(d.C_degree).mean(),mean_log1p_P_degree=np.log1p(d.P_degree).mean(),**{'mean_'+s:float(d[s].mean()) for s in NEIGH},mean_S02_boundary_hops=float(d.S02_boundary_hops.mean()),boundary_hops_missing_fraction=float(d.boundary_hops_missing.mean()),fraction_observation_boundary=float(d.observation_boundary.mean()),fraction_S02_articulation=float(d.S02_articulation.mean()),mean_single_removal_S02_remaining_components=float(d.S02_remaining_components.mean()),fraction_patch_S19_contact=float(d.patch_S19_contact.mean()),mean_adjacent_S19_component_count=float(d.adjacent_S19_components.mean()),mean_pairwise_patch_distance=mean_dist,max_pairwise_patch_distance=max_dist,single_patch_flag=int(k==1),**{'log1p_E_'+s:np.log1p(v) for s,v in counts.items()},F_target=coverage[target],q_global_times_log1p_E_target=qg*np.log1p(counts[target]))

if __name__=='__main__':
    import shutil
    main()
