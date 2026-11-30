"""S0 exact legacy replay, S1 verified physical aliases and fixed analysis locks."""
from common import *
from recover_legacy import recover

SOURCE=Path(CFG['source_run'])
V121=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333')
MIGRATION=[]
def snapshot(src,dst,purpose):
    src=Path(src);dst=INP/dst;dst.parent.mkdir(parents=True,exist_ok=True)
    before=sha(src)
    if not dst.exists():shutil.copyfile(src,dst)
    assert sha(dst)==before
    MIGRATION.append(dict(source=str(src),destination=str(dst.relative_to(RUN)),bytes=src.stat().st_size,
                          sha256=before,purpose=purpose))
    return dst
def snapshot_inputs():
    names=['QUERY_LOCK.json','MASK_LOCK.json','ANALYSIS_LOCK.json','REUSED_QUERY_LOCK.json','REUSED_DESIGN_LOCK.json',
           'REUSED_FACTOR_SCALE_LOCK.json','REUSED_FACTORS.tsv','NEW_FACTORS.tsv','STATE_INDEX.tsv','PATIENT_LOCK.tsv',
           'L_SUPPORT_LOCK.tsv','MATCHING_BALANCE.tsv','MATCH_PATIENT_BALANCE.tsv','MATCH_SCALE_LOCK.json',
           'COVARIATE_DEFINITIONS.json','MATCH_COVARIATES.parquet','CANDIDATE_EDGE_POOL.parquet',
           'PATIENT_SEED_SUMMARY.tsv','PATIENT_MEAN_SEED_SUMMARY.tsv','PRIMARY_ESTIMATES.tsv',
           'IDENTIFICATION_RESULTS.parquet','IDENTIFICATION_SOLVERS.tsv','VALIDATION_COMPLETE.json']
    for n in names:snapshot(SOURCE/'results'/n,'historical/'+n,'locked_V123_inputs_and_replay_reference')
    snapshot(SOURCE/'protocol/TEACHERS.tsv','historical/TEACHERS.tsv','fifteen_unchanged_rules')
    snapshot(SOURCE/'code/recover_only.py','historical/recover_only.py','legacy_decoder_provenance')
    snapshot(V121/'results/STATE_INDEX.tsv','historical/V121_STATE_INDEX.tsv','historical_saved_state_paths')
    q=read(INP/'historical/QUERY_LOCK.json')['cases']
    oldindex=table(INP/'historical/V121_STATE_INDEX.tsv').set_index('mask_id')
    for p in q:
        pid=p['patient_id']
        for f in (SOURCE/'datasets/original_metadata'/pid).iterdir():
            if f.is_file():snapshot(f,'original_metadata/'+pid+'/'+f.name,'unchanged_original_graph_identity')
        mids={s['mask_id'] for a in p['arms'] for s in a['queries'] if s.get('mask_id')}
        for mid in sorted(mids):
            if '_T_' in mid:
                for n in ['labels.npz','transition_pixels.npy']:
                    snapshot(V121/'datasets/masks'/mid/n,'saved_masks/'+mid+'/'+n,'historical_tissue_state_identity_only')
            elif mid in oldindex.index:
                # Saved relation observations are read, never reconstructed or executed.
                snapshot(Path(oldindex.loc[mid,'all_pair_decisions']),'saved_relation_pairs/'+mid+'.parquet','historical_M_relation_state_identity')
        log('S0_INPUT_SNAPSHOT',patient=pid)
    for n in ['M-R','M-L']:
        snapshot(SOURCE/'datasets'/('BOOTSTRAP_'+n+'.npz'),'historical/BOOTSTRAP_'+n+'.npz','exact_legacy_resampling_indices')
    save('MIGRATION_INPUTS.tsv',MIGRATION)

def all_factors():
    a=table(INP/'historical/REUSED_FACTORS.tsv');b=table(INP/'historical/NEW_FACTORS.tsv')
    both=pd.concat([a,b],ignore_index=True)
    for _,d in both.groupby(['patient_id','mask_id']):
        assert np.array_equal(d[['A','L','T']].to_numpy(),np.repeat(d[['A','L','T']].to_numpy()[:1],len(d),axis=0))
    return both.drop_duplicates(['patient_id','mask_id']).set_index(['patient_id','mask_id'])
def score_legacy(ans,coeff,families):
    correct=ans==np.sign(coeff).T
    weight=family_weights(families)
    score=correct@weight
    fpr=np.mean([np.mean(np.isfinite(ans[2,families==f])&(ans[2,families==f]!=0)) for f in ['abundance','low_order','null']])
    return score,fpr
def s0():
    snapshot_inputs()
    q=read(INP/'historical/QUERY_LOCK.json')['cases'];lock=read(INP/'historical/ANALYSIS_LOCK.json')
    assert len(q)==30 and len(lock['L_supported'])==25
    assert sorted(p['patient_id'] for p in q)==sorted(lock['full_MR'])
    t,coeff,families=teachers();f=all_factors()
    scale=np.array([x['scale'] for x in read(INP/'historical/REUSED_FACTOR_SCALE_LOCK.json')['factors']])
    olddetail=table(INP/'historical/IDENTIFICATION_RESULTS.parquet')
    oldsummary=table(INP/'historical/PATIENT_SEED_SUMMARY.tsv')
    oldsolvers=table(INP/'historical/IDENTIFICATION_SOLVERS.tsv').set_index(['patient_id','method','seed','prefix'])
    rows=[];checks=[];calls=0
    for p in q:
        pid=p['patient_id'];base=f.loc[(pid,'baseline'),FACTORS].to_numpy(float)
        for a in p['arms']:
            X=[];ids=[];seen=set();invalid=False
            for s in a['queries']:
                mid=s.get('mask_id');prefix=s['slot'];method=a['method'];seed=a['seed']
                if mid and mid not in seen:
                    seen.add(mid);dx=(f.loc[(pid,mid),FACTORS].to_numpy(float)-base)/scale
                    if np.any(dx!=0):X.append(dx);ids.append(mid)
                if method=='L-edge' and s['status'] in ['no_caliper_matched_alternative','mandatory_original_metadata_missing']:invalid=True
                xx=np.array(X,float).reshape(-1,3);yy=xx@coeff.T
                prior=oldsolvers.loc[(pid,method,seed,prefix)]
                assert bool(prior.design_supported)==(not invalid)
                if not invalid:
                    rec=recover(xx,yy);calls+=1
                    d=olddetail[(olddetail.patient_id==pid)&(olddetail.method==method)&(olddetail.seed==seed)&(olddetail.prefix==prefix)]
                    expected=np.stack([d[d.factor==factor].set_index('teacher_id').loc[t.teacher_id,'answer'].to_numpy(float) for factor in FACTORS])
                    assert np.array_equal(rec['answers'],expected,equal_nan=True),(pid,method,seed,prefix)
                    assert rec['rank']==int(prior['rank'])
                    assert np.array_equal(rec['singular_values'],np.array(json.loads(prior.singular_values_json)))
                    oldnp=SOURCE/str(prior.npz)
                    before=sha(oldnp);z=np.load(oldnp)
                    for n,v in [('X',xx),('y',yy),('answers',rec['answers']),('beta',rec['beta'])]:
                        assert np.array_equal(z[n],v,equal_nan=True),(pid,method,seed,prefix,n)
                    MIGRATION.append(dict(source=str(oldnp),destination='reconstruct_from_locked_factors_queries_and_legacy_decoder',
                                          bytes=oldnp.stat().st_size,sha256=before,purpose='legacy_exact_NPZ_reference_not_needed_for_noise_rerun'))
                    score,fpr=score_legacy(rec['answers'],coeff/.01,families)
                    # Match historical family reduction order exactly for scalar score equality.
                    score=np.mean([np.mean((rec['answers']==np.sign(coeff).T)[:,families==fam],axis=1) for fam in sorted(set(families))],axis=0)
                    row=dict(patient_id=pid,source_id=p['source_id'],method=method,seed=seed,prefix=prefix,
                             supported=True,A_correctness=score[0],L_correctness=score[1],T_correctness=score[2],
                             structure_answer_coverage=float(rec['identifiable'][2]),false_structure_claim_rate=fpr)
                    oldrow=oldsummary[(oldsummary.patient_id==pid)&(oldsummary.method==method)&(oldsummary.seed==seed)&(oldsummary.prefix==prefix)].iloc[0]
                    for n in ['A_correctness','L_correctness','T_correctness','structure_answer_coverage','false_structure_claim_rate']:
                        assert row[n]==oldrow[n],(pid,method,seed,prefix,n,row[n],oldrow[n])
                else:
                    row=dict(patient_id=pid,source_id=p['source_id'],method=method,seed=seed,prefix=prefix,supported=False,
                             **{n:np.nan for n in ['A_correctness','L_correctness','T_correctness','structure_answer_coverage','false_structure_claim_rate']})
                rows.append(row);checks.append(dict(patient_id=pid,method=method,seed=seed,prefix=prefix,answers_exact=not invalid,
                                                     support_exact=True,NA_preserved=invalid))
        log('S0_EXACT_REPLAY',patient=pid)
    res=save('ZERO_NOISE_PATIENT_SEED.tsv',rows)
    final=res[res.prefix==5].groupby(['patient_id','source_id','method'],as_index=False).mean(numeric_only=True)
    intervalchecks=[]
    prior=table(INP/'historical/PRIMARY_ESTIMATES.tsv')
    for comp,control,pop in [('M-R','R-edge',lock['full_MR']),('M-L','L-edge',lock['L_supported'])]:
        ids=sorted(pop);m=final[final.method=='M-ID'].set_index('patient_id').loc[ids];c=final[final.method==control].set_index('patient_id').loc[ids]
        draws=np.load(INP/'historical'/('BOOTSTRAP_'+comp+'.npz'))
        for metric in ['T_correctness','structure_answer_coverage','false_structure_claim_rate','A_correctness','L_correctness']:
            v=(m[metric]-c[metric]).to_numpy()
            for kind,key in [('paired_patient','patient_weights'),('paired_source_cluster','cluster_patient_weights')]:
                w=draws[key];lo,hi=np.quantile(w@v/w.sum(1),[.0125,.9875]);orig=prior[(prior.comparison==comp)&(prior.metric==metric)&(prior.bootstrap==kind)].iloc[0]
                np.testing.assert_allclose([v.mean(),lo,hi],[orig.estimate,orig.lower,orig.upper],atol=1e-10,rtol=1e-12)
                intervalchecks.append(dict(comparison=comp,metric=metric,bootstrap=kind,estimate=v.mean(),lower=lo,upper=hi,passed=True))
    # Independent re-aggregation of retained historical matching covariates is in S1.
    save('ZERO_NOISE_BRIDGE.tsv',checks);save('ZERO_NOISE_INTERVAL_BRIDGE.tsv',intervalchecks)
    save('MIGRATION_INPUTS.tsv',MIGRATION)
    finish('S0',legacy_SVD_calls=calls,design_prefixes=len(rows),exact_answer_replay=True,exact_saved_numeric_arrays=True,
           prior_intervals_replayed=True,patients=30,L_patients=25,V123_registered_gain_not_established_preserved=True)

def relation_edit_rows(pairs,edge):
    a,b=sorted(map(int,edge))
    # Historical portable pair table uses the explicit integer relation code.
    cols=pairs.columns
    wc='window_ordinal' if 'window_ordinal' in cols else 'window'
    rc='relation' if 'relation' in cols else ('code' if 'code' in cols else 'relation_code')
    d=pairs[(pairs.a==a)&(pairs.b==b)&(pairs[rc]==2)]
    assert len(d)>0,(edge,cols.tolist())
    return sorted([[int(x[0]),a,b,2,0] for x in d[[wc]].to_numpy()],key=lambda x:x[0])
def maximum_matching(options):
    used={}
    def visit(slot,seen):
        for edge in options[slot]:
            if edge in seen:continue
            seen.add(edge)
            if edge not in used or visit(used[edge],seen):used[edge]=slot;return True
        return False
    return sum(visit(slot,set()) for slot in sorted(options))
def support_audit(q):
    cov=table(INP/'historical/MATCH_COVARIATES.parquet');pool=table(INP/'historical/CANDIDATE_EDGE_POOL.parquet')
    scales=read(INP/'historical/MATCH_SCALE_LOCK.json');names=scales['covariates'];sd=np.array(scales['sd'])
    geom=list(range(9));extra=[names.index(n) for n in CFG['L_metadata_audit']['additional_covariates']]
    counts=[];patients=[];candidate_ledger=[]
    Lset=set(read(INP/'historical/ANALYSIS_LOCK.json')['L_supported'])
    for p in q:
        pid=p['patient_id'];d=cov[cov.patient_id==pid].sort_values('edge_id');byid=d.set_index('edge_id')
        m=next(a for a in p['arms'] if a['method']=='M-ID')
        for gate in [.2,.5,1.]:
            options={}
            for s in m['queries'][2:]:
                slot=s['slot']
                if not s.get('mask_id'):
                    counts.append(dict(patient_id=pid,source_id=p['source_id'],caliper=gate,slot=slot,active=False,candidate_count=0));continue
                a,b=sorted(s['edges'][0]);target=d[(d.a==a)&(d.b==b)].iloc[0];tv=target[names].to_numpy(float)
                allow=[]
                if np.isfinite(tv[:9]).all():
                    for row in d.to_dict('records'):
                        if row['edge_id']==target.edge_id or row['wsi_id']!=target.wsi_id:continue
                        rv=np.array([row[n] for n in names]);finite=np.isfinite(tv)&np.isfinite(rv)
                        if not np.array_equal(np.isnan(tv),np.isnan(rv)):continue
                        if np.any(tv[(sd==0)&finite]!=rv[(sd==0)&finite]):continue
                        delta=np.zeros(len(sd));nz=(sd>0)&finite;delta[nz]=(rv[nz]-tv[nz])/sd[nz]
                        if np.any(abs(delta[geom])>1) or np.any(abs(delta[extra])>gate):continue
                        allow.append(row['edge_id']);candidate_ledger.append(dict(patient_id=pid,slot=slot,caliper=gate,edge_id=row['edge_id']))
                options[slot]=allow
                counts.append(dict(patient_id=pid,source_id=p['source_id'],caliper=gate,slot=slot,active=True,target_edge_id=target.edge_id,candidate_count=len(allow)))
            matched=maximum_matching(options)
            patients.append(dict(patient_id=pid,source_id=p['source_id'],caliper=gate,active_slots=len(options),
                                 maximum_matching_size=matched,all_active_slots_feasible=matched==len(options),original_L_supported=pid in Lset))
    save('L_ORIGINAL_SUPPORT_SLOT_COUNTS.tsv',counts);save('L_ORIGINAL_SUPPORT_AUDIT.tsv',patients)
    save('L_ORIGINAL_SUPPORT_CANDIDATES.parquet',candidate_ledger)
    # Recalculate V1.23 imbalance from the unchanged selected original edges.
    balances=[]
    for p in q:
        if p['patient_id'] not in Lset:continue
        d=cov[cov.patient_id==p['patient_id']].set_index('edge_id');seed_diffs=[]
        for arm in p['arms']:
            if arm['method']!='L-edge':continue
            ds=[]
            for s in arm['queries'][2:]:
                if not s.get('mask_id'):continue
                tv=d.loc[s['target_edge_id'],names].to_numpy(float);rv=d.loc[s['edge_id'],names].to_numpy(float)
                diff=np.divide(tv-rv,sd,out=np.zeros(len(sd)),where=sd>0);ds.append(diff)
            seed_diffs.append(np.mean(ds,axis=0))
        balances.append(np.mean(seed_diffs,axis=0))
    smd=np.mean(balances,axis=0);prior=table(INP/'historical/MATCHING_BALANCE.tsv').set_index('covariate').loc[names]
    np.testing.assert_allclose(smd,prior.paired_standardized_mean_difference,atol=1e-10,rtol=1e-12)
    save('L_IMBALANCE_REPLAY.tsv',[dict(covariate=n,paired_SMD=s,prior_paired_SMD=prior.loc[n,'paired_standardized_mean_difference'],passed=True) for n,s in zip(names,smd)])
    return float(abs(smd).max())

def s1():
    assert read(OUT/'S0_COMPLETE.json')['passed']
    q=read(INP/'historical/QUERY_LOCK.json')['cases'];lock=read(INP/'historical/ANALYSIS_LOCK.json');f=all_factors()
    scales=np.array([x['scale'] for x in read(INP/'historical/REUSED_FACTOR_SCALE_LOCK.json')['factors']])
    masks={m['mask_id']:m for m in read(INP/'historical/MASK_LOCK.json')['masks']}
    aliases=[];states={};queryrows=[];designs=[];bridge=[]
    for p in q:
        pid=p['patient_id'];folder=INP/'original_metadata'/pid;identity=read(folder/'IDENTITY.json')
        for name,h in identity['local_files'].items():assert sha(folder/name)==h
        src=np.load(folder/'source_arrays.npz');pairs=table(folder/'all_pair_decisions.parquet')
        base=f.loc[(pid,'baseline'),FACTORS].to_numpy(float)
        base_identity=dict(patient_id=pid,wsi_id=p['wsi_id'],original_pair_hash=identity['pair_hash'],
                           original_labels_hash=identity['labels_hash'],original_parents_hash=identity['parents_hash'],original_areas_hash=identity['areas_hash'])
        baseline_id='baseline_'+digest(base_identity)
        def register(mid,physical,kind,evidence):
            sid=baseline_id if physical.get('is_baseline',False) else 'state_'+digest(physical)
            dx=(f.loc[(pid,mid),FACTORS].to_numpy(float)-base)/scales
            if sid==baseline_id:assert np.array_equal(dx,np.zeros(3))
            if sid in states:np.testing.assert_allclose(states[sid]['delta_X'],dx,atol=1e-10,rtol=1e-12)
            else:states[sid]=dict(canonical_physical_state_id=sid,patient_id=pid,kind=kind,is_baseline=sid==baseline_id,
                                  delta_X=dx.tolist(),physical_identity=physical)
            aliases.append(dict(patient_id=pid,mask_id=mid,canonical_physical_state_id=sid,kind=kind,
                                is_baseline=sid==baseline_id,zero_factor_delta=not np.any(dx!=0),evidence=evidence))
            return sid
        register('baseline',dict(base_identity,is_baseline=True),'baseline','original_identity_and_source_arrays')
        mids=sorted({s['mask_id'] for a in p['arms'] for s in a['queries'] if s.get('mask_id')})
        amap={}
        for mid in mids:
            if '_T_' in mid:
                fp=INP/'saved_masks'/mid/'labels.npz';z=np.load(fp)
                for n,sn in [('original','labels'),('patch_ids','patch_ids'),('pixels','pixels')]:assert np.array_equal(z[n],src[sn]),(pid,mid,n)
                isbase=np.array_equal(z['edited'],src['labels'])
                physical=dict(base_identity,edited_labels_hash=ah(z['edited']),patch_ids_hash=ah(z['patch_ids']),pixels_hash=ah(z['pixels']),is_baseline=isbase)
                sid=register(mid,physical,'tissue','saved_labels_exact_original_patch_ids_pixels_verified')
            else:
                if mid in masks:
                    mask=masks[mid];edge=(mask['a'],mask['b']);assert mask['original_relation_hash']==identity['pair_hash']
                else:
                    s=next(s for a in p['arms'] for s in a['queries'] if s.get('mask_id')==mid);edge=s['edges'][0]
                edits=relation_edit_rows(pairs,edge)
                if mid in masks:
                    saved=sorted([[int(x['window_ordinal']),int(x['a']),int(x['b']),int(x['before']),int(x['after'])] for x in masks[mid]['windows'] if x['applied']])
                    assert edits==saved,(mid,edits,saved)
                else:
                    oldpairs=table(INP/'saved_relation_pairs'/(mid+'.parquet'))
                    # Verification is a read-only comparison of saved before/after rows.
                    verify_saved_relation(pairs,oldpairs,edits,mid)
                physical=dict(base_identity,all_P_window_edits=edits,is_baseline=False)
                sid=register(mid,physical,'relation','original_graph_WSI_all_P_windows_and_saved_state_verified')
            amap[mid]=sid
        for a in p['arms']:
            # L remains NA outside its pre-existing locked 25, even if an early prefix was valid.
            use=a['method']!='L-edge' or pid in lock['L_supported']
            seen=set();legacyseen=set();oldX=[];X=[];stateids=[];legacy_ids=[]
            for s in a['queries']:
                mid=s.get('mask_id');sid=amap.get(mid);dup=sid in seen if sid else False
                dx=np.array(states[sid]['delta_X']) if sid else None
                used=bool(sid and sid!=baseline_id and not dup)
                if sid:seen.add(sid)
                if used:X.append(dx);stateids.append(sid)
                if mid and mid not in legacyseen:
                    legacyseen.add(mid)
                    if np.any(dx!=0):oldX.append(dx);legacy_ids.append(mid)
                queryrows.append(dict(patient_id=pid,source_id=p['source_id'],method=a['method'],seed=a['seed'],slot=s['slot'],
                                      mask_id=mid,canonical_physical_state_id=sid,status=s['status'],duplicate_physical_state=dup,
                                      baseline_state=sid==baseline_id,zero_factor_nonbaseline=bool(sid and sid!=baseline_id and not np.any(dx!=0)),
                                      positive_noise_observation_used=used,in_noise_population=use))
                if use:
                    xx=np.array(X,float).reshape(-1,3);legacy=np.array(oldX,float).reshape(-1,3)
                    t,coeff,families=teachers();ans=recover(xx,xx@coeff.T)['answers'];oldans=recover(legacy,legacy@coeff.T)['answers']
                    assert np.array_equal(ans,oldans,equal_nan=True),(pid,a['method'],a['seed'],s['slot'],'augmented_bridge')
                    bridge.append(dict(patient_id=pid,method=a['method'],seed=a['seed'],prefix=s['slot'],answers_unchanged=True))
                    designs.append(dict(design_id=f'{pid}__{a["method"]}__{a["seed"]}__{s["slot"]}',patient_id=pid,source_id=p['source_id'],
                                        method=a['method'],seed=a['seed'],prefix=s['slot'],baseline_id=baseline_id,state_ids=list(stateids),X=xx.tolist(),
                                        legacy_state_ids=list(legacy_ids),legacy_X=legacy.tolist()))
        log('S1_PHYSICAL_ALIAS_VERIFIED',patient=pid,original_pair_columns=pairs.columns.tolist())
    assert len(designs)==335*5
    maximb=support_audit(q)
    save('SHARED_STATE_ALIAS_LOCK.tsv',aliases);js(OUT/'SHARED_STATE_ALIAS_LOCK.json',dict(at=now(),states=list(states.values()),
        aliases=aliases,identity_not_based_on_factor_vector=True,all_aliases_resolved=True))
    save('OBSERVATION_LOCK.tsv',queryrows);js(OUT/'OBSERVATION_LOCK.json',dict(at=now(),designs=designs,
        nonbaseline_zero_factor_states=sum(not s['is_baseline'] and not np.any(s['delta_X']) for s in states.values()),
        baseline_excluded=True,repeated_physical_state_not_extra_observation=True))
    js(OUT/'PATIENT_LOCK.json',dict(at=now(),full30=lock['full_MR'],L25=lock['L_supported'],
        patient_sources={p['patient_id']:p['source_id'] for p in q},new_independent_patients=0))
    js(OUT/'NOISE_LOCK.json',dict(at=now(),**CFG['noise'],canonical_JSON=dict(sort_keys=True,separators=[',',':'],ensure_ascii=False),
        decoder=CFG['noisy_decoder'],state_key_excludes=['method','seed','slot','sigma']))
    js(OUT/'ANALYSIS_LOCK.json',dict(at=now(),primary=CFG['primary_score'],statistics=CFG['statistics'],
        integration_weights=trap_weights(),L_scope='descriptive_only_original25',per_prefix_population_fixed=True,
        conditional_accuracy='ratio_of_family_weighted_correct_to_determined_answers',
        false_positive='determined_T_sign_nonzero_in_abundance_low_order_null_equal_family',
        zero_accuracy='near_zero_answer_in_true_zero_factors_conditional_truth_zero_family_weights_renormalized',
        MC_SE='SD_across_512_common_noise_replicate_patient_equal_paired_contrasts/sqrt(512)',
        bootstrap='patient_equal_source_cluster_resample_with_cluster_sizes_retained',
        interval_quantiles=[.0125,.9875],max_matching_imbalance_replayed=maximb,
        numerical_audit=dict(default_atol=1e-10,default_rtol=1e-12,
            ill_condition_threshold=1e4,
            declared_roundoff_bound='100*machine_epsilon*retained_condition*max(1,max_abs(reference)); only if condition>1e4; every exception logged; integer answers always exact'),
        figure_slices=dict(failure_example_sigma=.001,primary_prefix=5,all_sigma_results_retained=True)))
    save('ZERO_NOISE_AUGMENTED_BRIDGE.tsv',bridge)
    codefiles={str(p.relative_to(RUN)):sha(p) for p in sorted((RUN/'code').glob('*.py'))}
    js(OUT/'CODE_LOCK.json',dict(at=now(),files=codefiles,all_scientific_code_locked_before_new_noise=True))
    names=['SHARED_STATE_ALIAS_LOCK.json','SHARED_STATE_ALIAS_LOCK.tsv','OBSERVATION_LOCK.json','OBSERVATION_LOCK.tsv',
           'PATIENT_LOCK.json','NOISE_LOCK.json','ANALYSIS_LOCK.json','CODE_LOCK.json',
           'L_ORIGINAL_SUPPORT_AUDIT.tsv','L_ORIGINAL_SUPPORT_SLOT_COUNTS.tsv','L_ORIGINAL_SUPPORT_CANDIDATES.parquet']
    finish('S1',locks={str((OUT/n).relative_to(RUN)):sha(OUT/n) for n in names},full_designs=335,design_prefixes=1675,
           physical_states=len(states),all_aliases_resolved=True,new_noisy_response_values=0,max_L_imbalance=maximb)

def verify_saved_relation(original,saved,edits,mid):
    # Historical V1.21 pair column names are explicitly resolved, never inferred from factor values.
    def normalized(d):
        names=d.columns
        wc=next(n for n in ['window_ordinal','window','window_id'] if n in names)
        rc=next(n for n in ['relation','code','relation_code'] if n in names)
        return d[[wc,'a','b',rc]].rename(columns={wc:'w',rc:'r'}).sort_values(['w','a','b']).reset_index(drop=True)
    a=normalized(original);b=normalized(saved)
    assert np.array_equal(a[['w','a','b']].to_numpy(),b[['w','a','b']].to_numpy()),(mid,'saved_pair_identity')
    changed=a.r.to_numpy()!=b.r.to_numpy()
    actual=sorted([[int(w),int(x),int(y),int(r),int(s)] for (w,x,y,r),s in zip(a.loc[changed].to_numpy(),b.loc[changed,'r'])])
    assert actual==edits,(mid,'all_window_mask_verification',actual,edits)

if __name__=='__main__':{'S0':s0,'S1':s1}[sys.argv[1]]()
