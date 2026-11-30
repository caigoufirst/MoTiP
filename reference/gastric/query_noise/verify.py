"""S5 independent numerical and statistical audit; never imports the production decoder/scorer."""
from common import *
from independent import independent_prepare,independent_classify,independent_trapezoid
import itertools

def closeness(a,b,condition,kind,design,records):
    a=np.asarray(a);b=np.asarray(b)
    default=np.allclose(a,b,atol=1e-10,rtol=1e-12,equal_nan=True)
    finite=np.isfinite(a)&np.isfinite(b);err=float(np.max(abs(a[finite]-b[finite]),initial=0))
    scale=float(np.max(abs(b[finite]),initial=0))
    bound=max(1e-10,100*np.finfo(float).eps*condition*max(1,scale))
    if not default:assert condition>1e4 and err<=bound,(design,kind,err,bound,condition)
    records.append(dict(design_id=design,quantity=kind,default_tolerance_pass=bool(default),maximum_absolute_difference=err,
                        retained_condition=condition,declared_roundoff_bound=bound,passed=True))
def main():
    check_locks();assert read(OUT/'S4_COMPLETE.json')['passed']
    dl=read(OUT/'OBSERVATION_LOCK.json')['designs'];pl=read(OUT/'PATIENT_LOCK.json');ids=sorted(pl['full30'])
    t,coeff,families=teachers();truth=np.sign(coeff).T[:,:,None]
    independent_reps=np.full((30,4,5,8,5,512),np.nan)
    comparisons=[];unit_diagnostics=[];scorechecks=[];keychecks=[];covchecks=[];calls=0;answer_values=0
    main_solvers=table(OUT/'GLS_SOLVERS.tsv').set_index('design_id')
    for pi,pid in enumerate(ids):
        z=np.load(RUN/'datasets'/pid/'STATE_NOISE.npz')
        with np.load(RUN/'datasets'/pid/'RECOVERY.npz') as handle:rec={name:handle[name] for name in handle.files}
        stateids=z['state_ids'].tolist();states={s:i for i,s in enumerate(stateids)};assert stateids[0].startswith('baseline_')
        mu=z['true_delta_g'];std=z['standard_normal'];eps=std-std[0]
        np.testing.assert_allclose(z['delta_X']@coeff.T,mu,atol=1e-10,rtol=1e-12)
        # Independent noise-key reconstruction, including baseline and first/last replicate of every state.
        for si,sid in enumerate(stateids):
            for ti,teacher in enumerate(t.teacher_id):
                for ri in ([0,1,511] if si else range(512)):
                    k={'master_seed':2026101924,'patient_id':pid,'teacher_id':teacher,'replicate_index':ri,'canonical_physical_state_id':sid}
                    raw=json.dumps(k,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
                    seed=int.from_bytes(hashlib.sha256(raw).digest()[:16],byteorder='little')
                    want=np.random.Generator(np.random.PCG64(seed)).standard_normal()
                    assert want==std[si,ti,ri]
                    keychecks.append((pid,si,ti,ri))
        designs=[d for d in dl if d['patient_id']==pid];savedids=rec['design_ids'].tolist()
        local=[]
        for d in designs:
            di=savedids.index(d['design_id']);X=np.array(d['X'],float).reshape(-1,3);p=independent_prepare(X);calls+=1
            ii=[states[s] for s in d['state_ids']];m=len(ii)
            assert len(set(ii))==len(ii) and 0 not in ii
            D=np.zeros((m,len(stateids)))
            if m:D[np.arange(m),ii]=1;D[:,0]=-1
            assert np.array_equal(D@D.T,np.eye(m)+np.ones((m,m)))
            covchecks.append(dict(design_id=d['design_id'],unique_states=m,theoretical_covariance_exact=True,
                                  no_duplicate_observation=True,baseline_excluded=True))
            assert np.array_equal(p['identifiable'],rec['identifiable'][di])
            # Use retained spectrum condition (finite on rank-deficient designs).
            row=main_solvers.loc[d['design_id']]
            cond=float(row.retained_condition);cond=cond if np.isfinite(cond) else 1.
            # Actual coefficient covariance is sigma^2 V, in the same units as the
            # fixed scientific tolerance. Preserve unscaled cross-term roundoff
            # as a diagnostic; do not reinterpret unestimable nuisance coordinates.
            savedV=rec['covariance_unit'][di]
            unit_diagnostics.append(dict(design_id=d['design_id'],rank=p['rank'],retained_condition=cond,
                maximum_absolute_unit_difference=float(np.max(abs(p['V']-savedV),initial=0)),
                raw_unit_default_tolerance_pass=bool(np.allclose(p['V'],savedV,atol=1e-10,rtol=1e-12)),
                actual_covariance_sigma_max=float(SIGMAS[-1]),
                actual_covariance_maximum_absolute_difference=float(np.max(abs((p['V']-savedV)*SIGMAS[-1]**2),initial=0))))
            closeness(np.diag(p['V']),np.diag(savedV),cond,'unit_coefficient_variance_diagonal',d['design_id'],comparisons)
            closeness(SIGMAS[-1]**2*p['V'],SIGMAS[-1]**2*savedV,cond,'actual_coefficient_covariance_at_max_sigma',d['design_id'],comparisons)
            closeness(p['H']@mu[ii],rec['beta_mean'][di],cond,'mean_coefficient',d['design_id'],comparisons)
            closeness(SIGMAS[-1]*(p['H']@eps[ii].reshape(m,7680)).reshape(3,15,512),SIGMAS[-1]*rec['beta_noise_unit'][di],cond,
                      'actual_noise_coefficient_at_max_sigma',d['design_id'],comparisons)
            reps=[]
            for si,sigma in enumerate(SIGMAS):
                saved=rec['answers'][di,si]
                if si:
                    y=(mu[ii,:,None]+sigma*eps[ii]).reshape(m,7680)
                    b=(p['H']@y).reshape(3,15,512);se=sigma*np.sqrt(np.maximum(np.diag(p['V']),0))[:,None,None]
                    ans=independent_classify(b,se,p['identifiable'])
                    assert np.array_equal(ans,saved),(d['design_id'],sigma,'independent_answers')
                else:ans=saved
                answer_values+=ans.size
                family_score=np.mean([np.mean(ans==truth,axis=2)[:,families==fam].mean(axis=1) for fam in FAMILIES],axis=0)
                det=np.isin(ans,[-1,0,1]);family_cov=np.mean([det[:,families==fam].mean(axis=(1,2)) for fam in FAMILIES],axis=0)
                scorechecks.append(dict(design_id=d['design_id'],sigma=float(sigma),A_accuracy=family_score[0],L_accuracy=family_score[1],T_accuracy=family_score[2],
                                        A_coverage=family_cov[0],L_coverage=family_cov[1],T_coverage=family_cov[2]))
                score=np.mean([(ans[2,families==fam]==truth[2,families==fam]).mean(0) for fam in FAMILIES],axis=0)
                cover=np.mean([det[2,families==fam].mean(0) for fam in FAMILIES],axis=0)
                fp=np.mean([np.isin(ans[2,families==fam],[-1,1]).mean(0) for fam in ['abundance','low_order','null']],axis=0)
                unc=np.mean([(ans[2,families==fam]==2).mean(0) for fam in FAMILIES],axis=0)
                non=np.mean([(ans[2,families==fam]==3).mean(0) for fam in FAMILIES],axis=0)
                reps.append(np.stack([score,cover,fp,unc,non]))
            local.append(np.stack(reps))
        local=np.stack(local)
        for mi,method in enumerate(METHODS):
            for prefix in range(1,6):
                take=[i for i,d in enumerate(designs) if d['method']==method and d['prefix']==prefix]
                if take:independent_reps[pi,mi,prefix-1]=sum(local[i] for i in take)/len(take)
        log('S5_INDEPENDENT_PATIENT',patient=pid,design_prefixes=len(designs))
    stored=np.load(RUN/'datasets/REPLICATE_METRICS.npz')['values']
    np.testing.assert_allclose(independent_reps,stored,atol=1e-10,rtol=1e-12,equal_nan=True)
    seedsummary=table(OUT/'PATIENT_SEED_NOISE_SUMMARY.parquet').set_index(['patient_id','method','seed','prefix','sigma','factor'])
    designbyid={d['design_id']:d for d in dl}
    for r in scorechecks:
        d=designbyid[r['design_id']]
        for factor in FACTORS:
            old=seedsummary.loc[(d['patient_id'],d['method'],d['seed'],d['prefix'],r['sigma'],factor)]
            np.testing.assert_allclose([r[factor+'_accuracy'],r[factor+'_coverage']],[old.accuracy,old.determined_coverage],atol=1e-10,rtol=1e-12)
    # Independent log integral, patient/source resampling, MC SE and primary comparisons.
    primary=table(OUT/'PRIMARY_ESTIMATES.tsv');allintervals=table(OUT/'SIGMA_AND_PREFIX_ESTIMATES.tsv')
    mct=table(OUT/'MONTE_CARLO_DIAGNOSTICS.tsv');interval_audit=[];mc_audit=[]
    for comparison,control,pop in [('M-W','W-ID',pl['full30']),('M-R','R-edge',pl['full30']),('M-L','L-edge',pl['L25'])]:
        pop=sorted(pop);ix=[ids.index(x) for x in pop];ci=METHODS.index(control);sources=[pl['patient_sources'][p] for p in pop];levels=sorted(set(sources))
        rng=np.random.default_rng(2026101925);pi=rng.integers(0,len(pop),size=(10000,len(pop)));cs=rng.integers(0,len(levels),size=(10000,len(levels)))
        saved=np.load(RUN/'datasets'/('BOOTSTRAP_'+comparison+'.npz'))
        assert np.array_equal(pi,saved['patient_indices']) and np.array_equal(cs,saved['source_indices'])
        for prefix in range(1,6):
            delta=independent_reps[ix,0,prefix-1]-independent_reps[ix,ci,prefix-1]
            for mi,metric in enumerate(['T_accuracy','T_determined_coverage','T_false_structure_claim_rate','T_uncertain','T_nonidentifiable']):
                ir=independent_trapezoid(np.moveaxis(delta[:,1:,mi,:],1,-1),SIGMAS[1:]);iv=ir.mean(1)
                entries=[('normalized_log_sigma_integral',None,iv,ir)]+[('single_sigma_descriptive',float(sig),delta[:,si,mi].mean(1),delta[:,si,mi]) for si,sig in enumerate(SIGMAS)]
                for endpoint,sig,vals,rep in entries:
                    targets=(primary if endpoint=='normalized_log_sigma_integral' and prefix==5 else allintervals)
                    targets=targets[(targets.comparison==comparison)&(targets.metric==metric)&(targets.prefix==prefix)&(targets.endpoint==endpoint)]
                    if sig is not None:targets=targets[targets.sigma==sig]
                    for bootstrap in ['paired_patient','paired_source_cluster']:
                        if bootstrap=='paired_patient':drawvals=vals[pi].mean(1)
                        else:
                            sums=np.array([vals[np.array(sources)==s].sum() for s in levels]);ns=np.array([np.sum(np.array(sources)==s) for s in levels])
                            drawvals=sums[cs].sum(1)/ns[cs].sum(1)
                        result=np.r_[vals.mean(),np.quantile(drawvals,[.0125,.9875])]
                        target=targets[targets.bootstrap==bootstrap].iloc[0]
                        np.testing.assert_allclose(result,[target.estimate,target.lower,target.upper],atol=1e-10,rtol=1e-12)
                        interval_audit.append(dict(comparison=comparison,prefix=prefix,metric=metric,endpoint=endpoint,sigma=sig,bootstrap=bootstrap,
                                                   estimate=result[0],lower=result[1],upper=result[2],passed=True))
                    mcr=mct[(mct.comparison==comparison)&(mct.prefix==prefix)&(mct.metric==metric)&(mct.endpoint==endpoint)]
                    if sig is not None:mcr=mcr[mcr.sigma==sig]
                    se=rep.mean(0).std(ddof=1)/np.sqrt(512)
                    np.testing.assert_allclose(se,mcr.MC_SE.iloc[0],atol=1e-10,rtol=1e-12)
                    mc_audit.append(dict(comparison=comparison,prefix=prefix,metric=metric,endpoint=endpoint,sigma=sig,MC_SE=se,passed=True))
    support_independent()
    hashes=[]
    migration=table(OUT/'MIGRATION_INPUTS.tsv')
    offline='--offline' in sys.argv
    for r in migration.drop_duplicates('source').itertuples():
        if offline:
            candidate=RUN/str(r.destination)
            if not candidate.is_file():continue
            passed=sha(candidate)==r.sha256;assert passed,(str(candidate),'snapshot_changed')
            hashes.append(dict(path=str(candidate),sha256=r.sha256,unchanged=passed,check_scope='copied_input_bytes'))
        else:
            passed=sha(r.source)==r.sha256;assert passed,(r.source,'source_changed')
            hashes.append(dict(path=r.source,sha256=r.sha256,unchanged=passed,check_scope='external_original'))
    if not offline:
        for r in table(RUN/'protocol/SOURCES.tsv').itertuples():
            assert sha(r.path)==r.sha256
            hashes.append(dict(path=r.path,sha256=r.sha256,unchanged=True,check_scope='external_original'))
    save('SOURCE_HASHES_END.tsv',hashes);save('INDEPENDENT_GLS_AUDIT.tsv',comparisons);save('INDEPENDENT_SCORE_AUDIT.parquet',scorechecks)
    save('INDEPENDENT_UNIT_COVARIANCE_DIAGNOSTIC.tsv',unit_diagnostics)
    save('INDEPENDENT_COVARIANCE_AUDIT.tsv',covchecks);save('INDEPENDENT_INTERVAL_AUDIT.tsv',interval_audit);save('INDEPENDENT_MC_AUDIT.tsv',mc_audit)
    actual_lstsq=2*sum(len(d['X'])>0 for d in dl)
    finish('S5_NUMERICAL',independent_GLS_mappings=calls,independent_lstsq_solves=actual_lstsq,independent_factor_answer_values=answer_values,
           independent_noise_key_checks=len(keychecks),independent_interval_checks=len(interval_audit),
           independent_MC_checks=len(mc_audit),exact_independent_answers=True,source_hashes_unchanged=True,external_source_verification=not offline,
           explicit_conditioned_tolerance_exceptions=sum(not r['default_tolerance_pass'] for r in comparisons),
           independent_implementation='symmetric_whitening_lstsq_vs_Cholesky_whitening_SVD; separately implemented scoring integration bootstrap and Hall support test')

def support_independent():
    cov=table(INP/'historical/MATCH_COVARIATES.parquet');s=read(INP/'historical/MATCH_SCALE_LOCK.json');names=s['covariates'];sd=np.array(s['sd'])
    extra=[names.index(x) for x in CFG['L_metadata_audit']['additional_covariates']]
    q=read(INP/'historical/QUERY_LOCK.json')['cases'];old=table(OUT/'L_ORIGINAL_SUPPORT_SLOT_COUNTS.tsv');patients=table(OUT/'L_ORIGINAL_SUPPORT_AUDIT.tsv');rows=[]
    for p in q:
        d=cov[cov.patient_id==p['patient_id']];arr=d[names].to_numpy(float);m=next(a for a in p['arms'] if a['method']=='M-ID')
        for gate in [.2,.5,1.]:
            options=[]
            for slot in m['queries'][2:]:
                if not slot.get('mask_id'):continue
                a,b=sorted(slot['edges'][0]);target=d[(d.a==a)&(d.b==b)].iloc[0];tv=target[names].to_numpy(float)
                delta=np.divide(arr-tv,sd,out=np.zeros_like(arr),where=sd>0)
                valid=(d.edge_id!=target.edge_id).to_numpy()&(d.wsi_id==target.wsi_id).to_numpy()
                valid &= np.array([np.array_equal(np.isnan(v),np.isnan(tv)) for v in arr])
                valid &= np.all(np.isfinite(arr[:,:9]),axis=1) & np.isfinite(tv[:9]).all()
                valid &= np.all((arr[:,sd==0]==tv[sd==0])|(~np.isfinite(arr[:,sd==0])),axis=1)
                valid &= np.all(abs(delta[:,:9])<=1,axis=1)&np.all(abs(delta[:,extra])<=gate,axis=1)
                edges=set(d.loc[valid,'edge_id']);options.append(edges)
                prior=old[(old.patient_id==p['patient_id'])&(old.caliper==gate)&(old.slot==slot['slot'])].iloc[0]
                assert len(edges)==int(prior.candidate_count)
            # Hall deficiency gives maximum matching size; no matching is selected or executed.
            deficiency=0
            for n in range(1,len(options)+1):
                for subset in itertools.combinations(options,n):deficiency=max(deficiency,n-len(set.union(*subset)))
            size=len(options)-deficiency
            prior=patients[(patients.patient_id==p['patient_id'])&(patients.caliper==gate)].iloc[0]
            assert size==prior.maximum_matching_size
            rows.append(dict(patient_id=p['patient_id'],caliper=gate,maximum_matching_size=size,passed=True))
    save('INDEPENDENT_L_SUPPORT_AUDIT.tsv',rows)
if __name__=='__main__':main()
