"""Outcome-free reading and spatial comparison of existing tissue dictionaries."""
from runtime import *
pin(32); protect()
OUT = DATA_ROOT/'ecology_evidence_20261009'
CODE = ROOT/'audit/ecology_evidence_20261009'
os.environ['MPLCONFIGDIR'] = str(OUT/'mplconfig')
def output_guard(event, args):
    paths=[]
    if event=='open' and isinstance(args[0], (str, bytes, os.PathLike)):
        flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND): paths=args[:1]
    elif event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink'):
        paths=args[:2] if event=='os.rename' else args[:1]
    for p in paths:
        if isinstance(p,(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(p)).resolve()
            if event=='os.mkdir' and p.is_dir(): continue
            if not any(p.is_relative_to(q) for q in (OUT,Path('/tmp'),Path('/dev'))):
                raise PermissionError('Ecology evidence is read-only outside new output: '+str(p))
sys.addaudithook(output_guard)
f=legacy();np=f.np;pd=f.pd
from roles import assign_roles
from modules import correlation
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from collections import Counter
from datetime import datetime,timezone
INPUTS={};CHECKS=Counter()
def track(p):
    p=Path(p).resolve()
    if str(p) not in INPUTS: INPUTS[str(p)]=identity(p)
    return p
def jread(p): return read(track(p))
def pload(p): return undump(track(p))
def save(name,rows):
    q=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    q.to_csv(OUT/(name+'.tsv'),sep='\t',index=False);return q
def stamp(event,**kw): print(json.dumps(clean(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**kw))),flush=True)
def nofit(frame,event,arg):
    if event=='call' and frame.f_code.co_name in ('fit','fit_transform','partial_fit','fit_modules','learn_roles','fit_node','fit_original','ward'):
        raise RuntimeError('New fitting prohibited: '+frame.f_code.co_name)
sys.setprofile(nofit)
def close(a,b,name,tol=1e-10):
    assert np.allclose(a,b,rtol=0,atol=tol,equal_nan=True),name
    CHECKS[name]+=1
def ari(a,b):
    # Exact unweighted-window ARI, aggregated across patients separately.
    ka,kb=int(np.max(a))+1,int(np.max(b))+1
    c=np.bincount(a.astype(int)*kb+b,minlength=ka*kb).reshape(ka,kb).astype(float)
    pair=lambda x: np.sum(x*(x-1)/2)
    n=len(a);nn=n*(n-1)/2
    if not nn:return 1.
    aa,bb=pair(c.sum(1)),pair(c.sum(0));expected=aa*bb/nn;maximum=(aa+bb)/2
    return 1. if maximum==expected else float((pair(c)-expected)/(maximum-expected))

def main():
    assert shutil.disk_usage(DATA_ROOT).free>75*1024**3
    started=time.time()
    manifest=jread(ROOT/'features/raw_measurement_manifest.json');patients=manifest['patients'];n=len(patients)
    cohort=pd.read_csv(track(ROOT/'inputs/cohort.tsv'),sep='\t',usecols=['patient_id','row_index','source_id']).sort_values('row_index')
    assert n==345 and cohort.patient_id.tolist()==patients
    sites=cohort.source_id.to_numpy();splits=jread(ROOT/'inputs/scope_index.json')['outer'];assert len(splits)==30
    atlas_info=jread(ROOT/'results/atlas/dictionary.json');atlas_dir=ROOT/'representations'/atlas_info['scope']/'ROLE_MT'
    atlas=pload(atlas_dir/'features.pkl');mod=pload(atlas_dir/'modules.pkl');roles=pload(atlas_dir/'roles.pkl')
    assert np.array_equal(mod['training_rows'],np.arange(n)) and mod['selected_k']==3
    keys=mod['leaf_keys'];K=len(keys);L=len(mod['module_keys']);assert K==41 and L==4
    module_names=['M01','M02','M03','OTHER']
    selected=next(c for c in mod['candidates'] if c['k']==mod['selected_k'])
    write(OUT/'registration.json',dict(utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=sha(ROOT/'protocol/ecology_evidence_20261009.md'),code_sha256=sha(CODE/'evidence.py'),
        outcome_used=False,new_fits=0,PT4_started=False,atlas_scope=atlas_info['scope'],patients=n,outer_dictionaries=120))
    # All 41 roles are assigned using the already frozen atlas transforms only.
    ps=[];areas=[];coords=[];labels=[];obs_labels=[];corrs=[];cov0=[];cov1=[];role_patient=[];spatial=[]
    hard=np.zeros((n,L));soft=hard.copy();role_area=np.zeros((n,K));sources=[];morph_sums=[];morph_weights=[]
    for i,patient in enumerate(patients):
        raw=pload(ROOT/'features/patients'/patient/'raw.pkl')
        p,leaf,obs=assign_roles(raw,roles);assert leaf==keys
        a=raw['window_area_um2'];g=np.zeros((len(p),L))
        for j,k in enumerate(mod['leaf_to_module']):g[:,k]+=p[:,j]
        q=atlas['measurements'][i]
        close(g,q['window_soft_scores'],'frozen_atlas_assignment')
        lab=np.argmax(g>=g.max(1)[:,None]-1e-12,axis=1).astype(np.uint8)
        assert np.array_equal(lab,q['assigned'])
        hard[i]=q['A_um2']/1e6;soft[i]=np.sum(g*a[:,None],axis=0)/1e6;role_area[i]=np.sum(p*a[:,None],axis=0)/1e6
        close(hard[i].sum(),raw['D_area_mm2'],'hard_area_conservation')
        close(soft[i].sum(),raw['D_area_mm2'],'member_area_conservation')
        corrs.append(correlation(p,raw['W_edges']))
        present=(p>0).astype(float);substantial=(p>=.01).astype(float)
        cov0.append(present.T@(present*a[:,None])/a.sum())
        cov1.append(substantial.T@(substantial*a[:,None])/a.sum())
        edges=raw['W_edges'];used=np.unique(edges);counts=np.bincount(lab[used],minlength=L)
        same=float(np.mean(lab[edges[:,0]]==lab[edges[:,1]])) if len(edges) else np.nan
        exp=float(np.sum(counts*(counts-1))/(len(used)*(len(used)-1))) if len(used)>1 else np.nan
        for m,name in enumerate(module_names):
            spatial.append(dict(patient_id=patient,source_id=sites[i],module=name,hard_area_mm2=hard[i,m],
                hard_R=q['R'][m],member_area_mm2=soft[i,m],Moran_I=q['Moran'][m],
                same_module_edge_fraction=same,permuted_label_expected_fraction=exp,adjacency_excess=same-exp))
        # Read actual geometry scalars, not PCA directions, for role descriptions.
        par=raw['observation_parent'];morph=raw['parent_raw_morphology'][par]
        vals=np.column_stack([morph,raw['observation_area_um2']/a[raw['observation_window']],raw['G'][:,:7]])
        sums=np.zeros((K,vals.shape[1]));ww=sums.copy()
        for col in range(vals.shape[1]):
            good=np.isfinite(vals[:,col]);weights=raw['observation_area_um2']*good
            sums[:,col]=np.bincount(obs,weights=np.nan_to_num(vals[:,col])*weights,minlength=K)
            ww[:,col]=np.bincount(obs,weights=weights,minlength=K)
        value=np.full_like(sums,np.nan);np.divide(sums,ww,out=value,where=ww>0)
        morph_sums.append(value);morph_weights.append(ww)
        ps.append(p);areas.append(a);coords.append(raw['window_indices']);labels.append(lab);obs_labels.append(obs.astype(np.uint8))
        if (i+1)%60==0:stamp('atlas_read',patients=i+1)
    corrs=np.asarray(corrs);cov0=np.asarray(cov0);cov1=np.asarray(cov1);totals=hard.sum(1)
    valid=np.isfinite(corrs);support=valid.sum(0);avg=np.divide(np.nansum(corrs,axis=0),support,out=np.full((K,K),np.nan),where=support>=35)
    close(avg,mod['mean_correlation'],'original_spatial_matrix_reproduced',tol=1e-12)
    coverage=[]
    for m,name in enumerate(module_names):
        coverage.append(dict(module=name,leaf_count=int(np.sum(mod['leaf_to_module']==m)),
            hard_present_patients=int((hard[:,m]>0).sum()),hard_R_ge_0p001_patients=int((hard[:,m]/totals>=.001).sum()),
            member_R_ge_0p001_patients=int((soft[:,m]/totals>=.001).sum()),
            hard_area_mm2=hard[:,m].sum(),hard_pooled_area_fraction=hard[:,m].sum()/totals.sum(),
            hard_equal_patient_mean_R=np.mean(hard[:,m]/totals),member_area_mm2=soft[:,m].sum(),
            member_pooled_area_fraction=soft[:,m].sum()/totals.sum(),
            sources_with_hard_presence=len(set(sites[hard[:,m]>0]))))
    save('atlas_module_coverage',coverage);save('patient_module_measurements',spatial)
    member_rows=[];role_rows=[]
    for j,leaf in enumerate(keys):
        state=int(leaf[1:3]);model=roles['models'][state];ch=next((c for c in model['candidates'] if c['k']==model['k']),{})
        member_rows.append(dict(leaf=leaf,module=module_names[mod['leaf_to_module'][j]],state=f'S{state:02d}',
            patients_present=int((role_area[:,j]>0).sum()),area_mm2=role_area[:,j].sum()))
        if leaf.endswith('R00'):
            role_rows.append(dict(state=f'S{state:02d}',roles=model['k'],status=model['status'],
                bootstrap_ARI_median=ch.get('median_ARI'),silhouette=ch.get('silhouette'),valid_bootstraps=ch.get('valid_bootstraps')))
    save('atlas_module_members',member_rows);save('atlas_role_stability',role_rows)
    morph_names=['parent_area_um2','parent_perimeter_um','parent_complexity','parent_inertia_axis_ratio','parent_bbox_fraction','parent_D_fragments',
                 'local_window_D_fraction','C_degree_normalized','C_component_fraction','C_clustering','P_degree_normalized','P_component_fraction','P_clustering','union_betweenness']
    morph=np.asarray(morph_sums)
    save('atlas_role_geometry', [dict(leaf=leaf,**{name:float(np.nanmean(morph[:,j,c])) for c,name in enumerate(morph_names)}) for j,leaf in enumerate(keys)])
    pair_rows=[]
    for i in range(K):
        for j in range(i+1,K):
            pair_rows.append(dict(leaf_a=keys[i],leaf_b=keys[j],module_a=module_names[mod['leaf_to_module'][i]],
                module_b=module_names[mod['leaf_to_module'][j]],same_module=mod['leaf_to_module'][i]==mod['leaf_to_module'][j],
                W_spatial_correlation=avg[i,j],measurable_patients=int(support[i,j]),
                same_window_positive_area_fraction_mean=cov0[:,i,j].mean(),
                same_window_each_ge1pct_area_fraction_mean=cov1[:,i,j].mean(),
                spatial_profile_distance=float(np.linalg.norm(mod['clustering_profiles'][i]-mod['clustering_profiles'][j]))))
    pair_df=save('atlas_member_pair_evidence',pair_rows)
    module_pairs=[]
    for name in module_names[:3]:
        q=pair_df[(pair_df.module_a==name)&pair_df.same_module]
        module_pairs.append(dict(module=name,pairs=len(q),positive_spatial_pairs=int((q.W_spatial_correlation>0).sum()),
            negative_spatial_pairs=int((q.W_spatial_correlation<0).sum()),zero_spatial_pairs=int((q.W_spatial_correlation==0).sum()),
            unmeasurable_pairs=int(q.W_spatial_correlation.isna().sum()),spatial_correlation_min=q.W_spatial_correlation.min(),
            spatial_correlation_median=q.W_spatial_correlation.median(),spatial_correlation_max=q.W_spatial_correlation.max(),
            same_window_area_fraction_pair_median=q.same_window_positive_area_fraction_mean.median()))
    save('atlas_within_module_pair_summary',module_pairs)
    # All sources, including small groups, retain their support and missingness.
    source_rows=[];source_pair_rows=[]
    for site in sorted(set(sites)):
        ix=np.flatnonzero(sites==site);ss=np.isfinite(corrs[ix]).sum(0);threshold=max(5,int(np.ceil(.1*len(ix))))
        cm=np.divide(np.nansum(corrs[ix],axis=0),ss,out=np.full((K,K),np.nan),where=ss>=threshold)
        for m,name in enumerate(module_names):
            source_rows.append(dict(source_id=site,patients=len(ix),module=name,hard_present_patients=int((hard[ix,m]>0).sum()),
                hard_area_mm2=hard[ix,m].sum(),pooled_area_fraction=hard[ix,m].sum()/totals[ix].sum(),
                equal_patient_mean_R=np.mean(hard[ix,m]/totals[ix]),member_area_mm2=soft[ix,m].sum()))
        for a in range(K):
            for b in range(a+1,K):
                source_pair_rows.append(dict(source_id=site,patients=len(ix),leaf_a=keys[a],leaf_b=keys[b],
                    required_measurable_patients=threshold,measurable_patients=int(ss[a,b]),W_spatial_correlation=cm[a,b]))
    save('atlas_module_coverage_by_source',source_rows);save('atlas_pair_evidence_by_source',source_pair_rows)
    # Representatives chosen from all observed windows by a fixed geometric rule.
    representatives=[]
    for m,name in enumerate(module_names[:3]):
        centers=[np.average(p[lab==m],weights=a[lab==m],axis=0) for p,a,lab in zip(ps,areas,labels) if np.any(lab==m)]
        center=np.mean(centers,axis=0);best=None
        for i,(p,a,lab) in enumerate(zip(ps,areas,labels)):
            ix=np.flatnonzero(lab==m)
            if not len(ix):continue
            dist=np.sum((np.sqrt(p[ix])-np.sqrt(center))**2,axis=1)
            for j in np.flatnonzero(dist<=dist.min()+1e-15):
                w=int(ix[j]);key=(float(dist[j]),-float(a[w]),patients[i],w)
                if best is None or key<best[0]:best=(key,i,w)
        _,i,w=best
        representatives.append(dict(module=name,patient_id=patients[i],patient_index=i,window_id=w,
            window_indices=coords[i][w],D_area_um2=areas[i][w],coverage=areas[i][w]/448**2,
            role_composition=ps[i][w],composition_centroid=center,squared_Hellinger_distance=best[0][0],
            selection='nearest square-root composition to equal-patient module-domain centroid; no outcomes'))
    write(OUT/'representative_regions.json',representatives)
    dump(OUT/'atlas_fixed_assignments.pkl',dict(patients=patients,sites=sites,leaf_keys=keys,module_names=module_names,
        compositions=ps,areas_um2=areas,window_indices=coords,window_modules=labels,observation_roles=obs_labels,
        raw_role_area_mm2=role_area,hard_area_mm2=hard,member_area_mm2=soft))
    write(OUT/'atlas_dictionary_evidence.json',dict(atlas_scope=atlas_info['scope'],module_members=mod['module_members'],
        selected_k=mod['selected_k'],selected_candidate=selected,role_counts=[r['k'] for r in roles['models']],
        total_area_mm2=totals.sum(),patients=n,all_source_count=len(set(sites)),outcome_used=False))
    stamp('atlas_evidence_complete',module_coverage=coverage,within_module_pairs=module_pairs)

    version=sha(ROOT/'features/raw_measurement_manifest.json')+':'+':'.join(sha(ROOT/'source'/p) for p in ['modules.py','roles.py','representations.py','null_kernel.cpp','null_kernel.so'])
    dictionary_rows=[];role_fold_rows=[];matches=[];agreements=[];fold_maps=[];fold_keys=[];source_oof=[];eco_rows=[]
    for slot,spec in enumerate(splits):
        tr=np.asarray(spec['train']);te=np.asarray(spec['test']);scope=scope_key(tr,None,version)
        assert set(tr).isdisjoint(te)
        if spec['evaluation']=='source':assert set(sites[tr]).isdisjoint(sites[te])
        for mode in ['MEM0','ROLE_M','ROLE_T','ROLE_MT']:
            dic=jread(ROOT/'representations'/scope/mode/'dictionary.json');md=dic['modules']
            assert np.array_equal(dic['training_rows'],tr) and np.array_equal(md['training_rows'],tr)
            cand=next((c for c in md['candidates'] if c['k']==md['selected_k'] and c.get('qualified')), {})
            dictionary_rows.append(dict(slot=slot,evaluation=spec['evaluation'],repeat=spec['repeat'],fold=spec['fold'],scope=scope,mode=mode,
                training_patients=len(tr),modules=md['selected_k'],status=md['status'],bootstrap_ARI_median=cand.get('median_ARI'),
                valid_bootstraps=cand.get('valid_bootstraps'),silhouette=cand.get('silhouette'),
                module_members=json.dumps(md['module_members']),role_count_total=sum(dic['role_counts'] or [])))
            if dic['role_status']:
                for r in dic['role_status']:
                    c=next((v for v in r['candidates'] if v['k']==r['k'] and v.get('qualified')), {})
                    role_fold_rows.append(dict(slot=slot,evaluation=spec['evaluation'],mode=mode,state=r['state'],roles=r['k'],status=r['status'],
                        bootstrap_ARI_median=c.get('median_ARI'),silhouette=c.get('silhouette')))
            if mode=='ROLE_MT':
                features=pload(ROOT/'representations'/scope/mode/'features.pkl');fm=features['measurements'];kk=md['selected_k']
                labs=[x['assigned'].astype(np.uint8) for x in fm]
                overlap=np.zeros((kk,3))
                for i in tr:
                    aa=areas[i]/areas[i].sum()
                    full=np.bincount(labs[i].astype(int)*4+labels[i],weights=aa,minlength=(kk+1)*4).reshape(kk+1,4)
                    overlap+=full[:kk,:3]
                fi,ai=linear_sum_assignment(-overlap);mapping={int(x):int(y) for x,y in zip(fi,ai)};mapping[kk]=3
                for k in range(kk):
                    matches.append(dict(slot=slot,evaluation=spec['evaluation'],fold_module=k,atlas_module=module_names[mapping[k]] if k in mapping else 'UNMATCHED',
                        matched=k in mapping,training_equal_patient_overlap=overlap[k,mapping[k]]/len(tr) if k in mapping else 0,
                        fold_members=json.dumps(md['module_members'][k]),atlas_is_full_development_reference=True))
                for dataset,ids in [('train',tr),('heldout',te)]:
                    for i in ids:
                        translated=np.array([mapping.get(k,4) for k in labs[i]],int)
                        aa=areas[i];agreement=float(aa[translated==labels[i]].sum()/aa.sum())
                        for m in range(3):
                            xx=translated==m;yy=labels[i]==m;union=float(aa[xx|yy].sum())
                            agreements.append(dict(slot=slot,evaluation=spec['evaluation'],dataset=dataset,patient_id=patients[i],source_id=sites[i],module=module_names[m],
                                area_Jaccard=float(aa[xx&yy].sum()/union) if union>0 else np.nan,area_agreement=agreement,
                                unmatched_area_fraction=float(aa[translated==4].sum()/aa.sum()),
                                window_ARI=ari(labs[i],labels[i]),atlas_reference_not_independent=True))
                        if dataset=='heldout' and spec['evaluation']=='source':
                            for m,name in enumerate(module_names+['UNMATCHED']):
                                source_oof.append(dict(patient_id=patients[i],source_id=sites[i],fold=spec['fold'],atlas_matched_module=name,
                                    area_mm2=float(aa[translated==m].sum()/1e6),R=float(aa[translated==m].sum()/aa.sum())))
                fold_maps.append(labs);fold_keys.append(dict(slot=slot,scope=scope,evaluation=spec['evaluation'],train=tr,test=te,k=kk))
        eco=pload(ROOT/'representations'/scope/'ECOTYPE.pkl')
        eco_rows.append(dict(slot=slot,evaluation=spec['evaluation'],repeat=spec['repeat'],fold=spec['fold'],k=eco['k'],status=eco.get('status','')))
        stamp('outer_dictionaries_read',slot=slot,scope=scope)
    save('outer_dictionary_stability',dictionary_rows);save('outer_role_stability',role_fold_rows)
    save('fold_module_matching',matches);save('atlas_fold_map_agreement',agreements);save('source_heldout_module_coverage',source_oof);save('outer_ecotype_counts',eco_rows)
    pair_stability=[]
    for i in range(30):
        for j in range(i+1,30):
            for dataset in ['train','test']:
                common=np.intersect1d(fold_keys[i][dataset],fold_keys[j][dataset])
                for r in common:
                    v=ari(fold_maps[i][r],fold_maps[j][r])
                    if CHECKS['ARI_library_equivalence']<20:
                        close(v,adjusted_rand_score(fold_maps[i][r],fold_maps[j][r]),'ARI_library_equivalence',tol=1e-12)
                    pair_stability.append(dict(slot_a=i,slot_b=j,evaluation_a=fold_keys[i]['evaluation'],evaluation_b=fold_keys[j]['evaluation'],
                        dataset=dataset,patient_id=patients[r],window_ARI=v,k_a=fold_keys[i]['k'],k_b=fold_keys[j]['k']))
    stab=save('pairwise_fold_patient_ARI',pair_stability)
    st=stab.groupby(['slot_a','slot_b','evaluation_a','evaluation_b','dataset'],sort=False).window_ARI.agg(['mean','median','min','count']).reset_index()
    save('pairwise_fold_ARI_summary',st)
    write(OUT/'fold_map_index.json',fold_keys)
    # The maps permit review without ever recomputing a dictionary.
    dump(OUT/'frozen_outer_module_maps.pkl',dict(fold_keys=fold_keys,labels=fold_maps))
    for p,old in INPUTS.items():assert identity(p)==old,p
    write(OUT/'input_identity_manifest.json',INPUTS)
    write(OUT/'verification.json',dict(status='passed',patients=n,atlas_roles=K,atlas_modules=3,outer_dictionaries=len(dictionary_rows),
        outcome_used=False,new_fits=0,PT4_started=False,checks=dict(CHECKS),inputs_unchanged=len(INPUTS),
        elapsed_seconds=time.time()-started,code_sha256=sha(CODE/'evidence.py')))
    stamp('ECOLOGY_EVIDENCE_TABLES_COMPLETE',outer_dictionaries=len(dictionary_rows),elapsed_seconds=time.time()-started)

if __name__=='__main__':main()
