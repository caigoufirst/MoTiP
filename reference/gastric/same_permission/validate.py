"""R5 independently recomputes registered counts, scores and paired intervals.

Does not import production graph_counts, recover_only, oracle_interface,
identify, or analyze. A different SVD LAPACK driver and scalar scoring are used.
"""
from core import *
from independent_counts import enumerate_full
from scipy.linalg import svd

def independent_recover(X,y):
    u,s,vh=svd(X,full_matrices=False,lapack_driver='gesvd')
    cutoff=s[0]*1e-8 if len(s) else 0;rank=sum(s>cutoff);v=vh[:rank].T
    beta=v@((u[:,:rank].T@y)/s[:rank,None]) if rank else np.zeros((3,y.shape[1]))
    residual=np.sqrt(np.sum((np.eye(3)-v@v.T)**2,axis=0));ident=residual<=1e-8
    answers=np.full(beta.shape,np.nan)
    for k in range(3):
        if ident[k]:
            for j,b in enumerate(beta[k]):answers[k,j]=1 if b>.001 else -1 if b<-.001 else 0
    return beta,answers,ident,rank,s,residual

def validate():
    check_locks('R5');assert read(OUT/'R4_COMPLETE.json')['passed']
    stats=read(OUT/'R1_COMPLETE.json');masks=read(OUT/'MASK_LOCK.json')['masks'];query=read(OUT/'QUERY_LOCK.json')['cases']
    candidates=sum(bool(q.get('mask_id')) for p in query for arm in p['arms'] if arm['method'] in ['R-edge','L-edge'] for q in arm['queries'][2:])
    assert candidates==stats['candidate_relation_states_before_dedup']<=900 and len(masks)==stats['unique_relation_states']
    for key in ['new_tissue_masks','new_survival_forwards','new_training','new_auxiliary_predictor_fits']:assert read(OUT/'R2_COMPLETE.json')[key]==0
    # All actual original state mutations are reconstructed independently from local portable inputs.
    selected={};not_applicable=[]
    for p in query:
        for method in ['R-edge','L-edge']:
            ids=sorted({q['mask_id'] for a in p['arms'] if a['method']==method for q in a['queries'][2:] if q.get('mask_id')})
            if ids:selected[(p['patient_id'],method)]=ids[0]
            else:not_applicable.append(dict(patient_id=p['patient_id'],method=method,mask_id=None,passed=True,applicable=False,
                counts_exact=None,restored=None,reason='NA_no_legal_locked_relation_state; matching support failure is not zero response'))
    factors=table(OUT/'NEW_FACTORS.tsv').set_index(['patient_id','mask_id']);state_index=table(OUT/'STATE_INDEX.tsv').set_index('mask_id')
    counter_records=list(not_applicable);mask_checks=[]
    for patient in sorted({m['patient_id'] for m in masks}):
        folder=RUN/'datasets/original_metadata'/patient
        pair=table(folder/'all_pair_decisions.parquet').sort_values(['window_ordinal','a','b']).reset_index(drop=True)
        parents=table(folder/'parents.parquet');nodes=table(folder/'window_nodes.parquet');windows=table(folder/'windows.parquet')
        original=pair[['window_ordinal','a','b','relation_code']].to_numpy(np.int64);original_hash=ah(original)
        state=dict(zip(parents.parent_id.astype(int),parents.state.astype(int)))
        basecounts,basegroups=enumerate_full(parents,nodes,pair,windows)
        for typ in TYPES:assert basecounts[typ]==factors.loc[(patient,'baseline'),'N_'+typ]
        counter_records.append(dict(patient_id=patient,method='zero_edit',mask_id='baseline',passed=True,counts_exact=True,restored=True))
        for m in [v for v in masks if v['patient_id']==patient]:
            mid=m['mask_id'];arr=original.copy();ix=np.flatnonzero((arr[:,1]==m['a'])&(arr[:,2]==m['b']));assert len(ix)==len(m['windows'])
            for idx,r in zip(ix,m['windows']):assert tuple(arr[idx])==(r['window_ordinal'],r['a'],r['b'],r['before'])
            changed=ix[arr[ix,3]==2];arr[changed,3]=0
            assert ah(arr)==state_index.loc[mid,'edited_relation_hash']
            physical={(int(a),int(b)) for w,a,b,r in arr if r==2 and state[int(a)]==state[int(b)]==2}
            assert len(physical)==factors.loc[(patient,mid),'physical_S02_S02_P_pairs']
            assert factors.loc[(patient,mid),'physical_S02_S02_P_pairs']==factors.loc[(patient,'baseline'),'physical_S02_S02_P_pairs']-1
            methods=[method for (pat,method),sid in selected.items() if pat==patient and sid==mid]
            if methods:
                edited=pair.copy();edited.relation_code=arr[:,3];counts,groups=enumerate_full(parents,nodes,edited,windows)
                for typ in TYPES:assert counts[typ]==factors.loc[(patient,mid),'N_'+typ]
                # Compare full induced component memberships to persisted production transition reconstruction.
                reconstructed={tuple([r['a'],r['b'],r['c'],r['relation_code']]):(r['type'],tuple(tuple(x) for x in r['components'])) for r in read(folder/'BASELINE_SIX_LOCI.json')}
                for r in read(RUN/'datasets/states'/mid/'LOCUS_TRANSITIONS.json'):
                    key=(r['a'],r['b'],r['c'],r['relation_code'])
                    if r['after_components']:reconstructed[key]=(r['after_type'],tuple(tuple(x) for x in r['after_components']))
                    else:reconstructed.pop(key,None)
                assert reconstructed==groups,(patient,mid,'persisted complete locus reconstruction')
            for idx,r in zip(ix,m['windows']):arr[idx,3]=r['before']
            assert ah(arr)==original_hash==m['original_relation_hash']
            if methods:
                restored=pair.copy();restored.relation_code=arr[:,3];counts,groups=enumerate_full(parents,nodes,restored,windows);assert counts==basecounts and groups==basegroups
                for method in methods:counter_records.append(dict(patient_id=patient,method=method,mask_id=mid,passed=True,counts_exact=True,restored=True))
            mask_checks.append(dict(patient_id=patient,mask_id=mid,manifest_covers_all_original_windows=True,physical_P_delta=-1,edited_hash_exact=True,restore_hash_exact=True))
        log('R5_INDEPENDENT_COUNTS',patient=patient)
    save('R5_INDEPENDENT_FULL_COUNTS.tsv',counter_records);save('R5_INDEPENDENT_MASK_AUDIT.tsv',mask_checks)
    # Re-score all prefixes using a different SVD driver, without production score/recovery imports.
    teachers=table(RUN/'protocol/TEACHERS.tsv',keep_default_na=False);truth=np.sign(teachers[['bA','bL','bT']].to_numpy(float)).T
    coeff=teachers[['bA','bL','bT']].to_numpy(float);families=teachers.family.to_numpy(str)
    solvers=table(OUT/'IDENTIFICATION_SOLVERS.tsv');expected=table(OUT/'PATIENT_SEED_SUMMARY.tsv').set_index(['patient_id','method','seed','prefix'])
    independent=[];score_checks=[]
    for r in solvers.itertuples():
        key=(r.patient_id,r.method,r.seed,r.prefix);d=np.load(RUN/r.npz);X=d['X'];y=d['y']
        direct=np.array([[sum(float(X[i,k])*.01*float(coeff[j,k]) for k in range(3)) for j in range(len(teachers))] for i in range(len(X))]).reshape(-1,15)
        assert np.allclose(direct,y,rtol=1e-12,atol=1e-10)
        if not r.design_supported:
            assert pd.isna(expected.loc[key,'S_A']);score_checks.append(dict(patient_id=r.patient_id,method=r.method,seed=r.seed,prefix=r.prefix,passed=True,design_support_failure_is_NA=True));continue
        beta,ans,ident,rank,s,residual=independent_recover(X,y)
        assert np.array_equal(ans,d['answers'],equal_nan=True),(key,'independent answers')
        assert np.array_equal(ident,d['identifiable']) and rank==r.rank
        assert np.allclose(beta,d['beta'],rtol=1e-12,atol=1e-10),(key,'beta')
        correctness=[]
        for k in range(3):
            fam=[]
            for family in FAMILIES:
                js_=np.flatnonzero(families==family);fam.append(sum(bool(ans[k,j]==truth[k,j]) for j in js_)/len(js_))
            correctness.append(sum(fam)/5)
        false=[]
        for family in ['abundance','low_order','null']:
            jj=np.flatnonzero(families==family);false.append(sum(bool(np.isfinite(ans[2,j]) and ans[2,j]!=0) for j in jj)/len(jj))
        fpr=sum(false)/3;old=expected.loc[key]
        for col,val in [('S_A',correctness[2]),('A_correctness',correctness[0]),('L_correctness',correctness[1]),('T_correctness',correctness[2]),('structure_answer_coverage',float(ident[2])),('false_structure_claim_rate',fpr)]:
            assert val==old[col],(key,col,val,old[col])
        independent.append(dict(patient_id=r.patient_id,source_id=r.source_id,method=r.method,seed=r.seed,prefix=r.prefix,S_A=correctness[2],
            structure_answer_coverage=float(ident[2]),false_structure_claim_rate=fpr,A_correctness=correctness[0],L_correctness=correctness[1],T_correctness=correctness[2]))
        score_checks.append(dict(patient_id=r.patient_id,method=r.method,seed=r.seed,prefix=r.prefix,passed=True,rank=rank,answers_exact=True,score_exact=True))
    ip=save('R5_INDEPENDENT_PATIENT_SCORES.tsv',independent);save('R5_INDEPENDENT_SCORE_AUDIT.tsv',score_checks)
    # Independent interval calculation from stored draw indices, directly resampling patients/source clusters.
    estimates=table(OUT/'PRIMARY_ESTIMATES.tsv');intervals=[];endpoints=table(OUT/'PATIENT_PAIRED_ENDPOINTS.tsv')
    for comparison in ['M-R','M-L']:
        e=endpoints[endpoints.comparison.eq(comparison)].sort_values('patient_id');path=RUN/'datasets'/('BOOTSTRAP_'+comparison+'.npz')
        if not len(e):continue
        draws=np.load(path);assert list(draws['patient_ids'])==e.patient_id.tolist()
        control='R-edge' if comparison=='M-R' else 'L-edge'
        for metric in ['S_A','structure_answer_coverage','false_structure_claim_rate','A_correctness','L_correctness','T_correctness']:
            values=[]
            for patient in e.patient_id:
                mm=ip[ip.patient_id.eq(patient)&ip.method.eq('M-ID')&ip.prefix.eq(5)][metric].mean()
                cc=ip[ip.patient_id.eq(patient)&ip.method.eq(control)&ip.prefix.eq(5)][metric].mean();values.append(float(mm-cc))
            v=np.array(values);assert np.array_equal(v,e['difference_'+metric].to_numpy(float))
            patient_draw=v[draws['patient_indices']].mean(axis=1)
            clusters=[np.flatnonzero(draws['patient_source_indices']==j) for j in range(len(draws['sources']))]
            sums=np.array([v[ix].sum() for ix in clusters]);sizes=np.array([len(ix) for ix in clusters])
            ci=draws['source_indices'];cluster_draw=sums[ci].sum(axis=1)/sizes[ci].sum(axis=1)
            for kind,dist in [('paired_patient',patient_draw),('paired_source_cluster',cluster_draw)]:
                lo,hi=np.quantile(dist,[.0125,.9875]);saved=estimates[estimates.comparison.eq(comparison)&estimates.metric.eq(metric)&estimates.bootstrap.eq(kind)].iloc[0]
                assert np.allclose([v.mean(),lo,hi],[saved.estimate,saved.lower,saved.upper],atol=1e-10,rtol=1e-12)
                intervals.append(dict(comparison=comparison,metric=metric,bootstrap=kind,estimate=v.mean(),lower=lo,upper=hi,independently_reproduced=True))
    save('R5_INDEPENDENT_INTERVALS.tsv',intervals)
    # Input end hashes include all original models, original graphs and protected historical outputs.
    start=table(OUT/'SOURCE_MANIFEST_START.tsv');end=[]
    for r in start.itertuples():
        p=Path(r.path);h=sha(p);unchanged=(h==r.sha256 and p.stat().st_size==r.bytes and p.stat().st_mtime_ns==r.mtime_ns)
        assert unchanged,('historical asset modified',r.path);end.append(dict(path=r.path,sha256=h,bytes=p.stat().st_size,unchanged=True,read_only=True))
    save('SOURCE_MANIFEST_END.tsv',end)
    plan=Path('/data/yixuandai/pure_tissue_ecology_20261008/paper_blueprint_20261019/next_round_v1_23')
    plan_checks=[]
    for p in plan.iterdir():
        if p.is_file():
            assert sha(p)==sha(RUN/'protocol'/p.name);plan_checks.append(dict(path=str(p),sha256=sha(p),unchanged=True))
    pending=plan.parent/'PAPER_PENDING_EXPERIMENTS.tsv';assert sha(pending)==sha(RUN/'protocol/PAPER_PENDING_EXPERIMENTS.tsv')
    plan_checks.append(dict(path=str(pending),sha256=sha(pending),unchanged=True));save('PLAN_SOURCE_UNCHANGED.tsv',plan_checks)
    # Verify independent implementation has no production recovery/count dependencies.
    imports=[]
    for name in ['validate.py','independent_counts.py']:
        for node in ast.walk(ast.parse((RUN/'code'/name).read_text())):
            if isinstance(node,ast.ImportFrom):imports.append(node.module)
            elif isinstance(node,ast.Import):imports += [v.name for v in node.names]
    assert not set(imports)&{'graph_counts','recover_only','oracle_interface','identify','analyze'}
    js(OUT/'R5_NUMERICAL_COMPLETE.json',dict(at=now(),passed=True,independent_count_checks=len(counter_records)-len(not_applicable),
        independent_count_ledger_rows=len(counter_records),independent_count_not_applicable=len(not_applicable),mask_reconstruction_checks=len(mask_checks),
        independent_scoring_design_prefixes=len(score_checks),independent_SVD_calls=len(independent),independent_interval_rows=len(intervals),historical_assets_unchanged=len(end),
        independent_imports=imports,counts_integer_exact=True,continuous_atol=1e-10,continuous_rtol=1e-12,technical_failures=0,
        new_tissue_masks=0,new_survival_forwards=0,new_training=0,new_auxiliary_predictor_fits=0))
    record_reads('R5');log('R5_NUMERICAL_COMPLETE',independent_counts=len(counter_records),independent_scores=len(score_checks),unchanged=len(end))

if __name__=='__main__':validate()
