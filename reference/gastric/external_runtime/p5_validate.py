"""Independent P5 audit. Never imports production graph, response, solver or analysis code."""
from common import *
from repository import Repository
from independent_forward import predict_single
from independent_measure import inspect_state
from independent_linear import recover_eigen
from fractions import Fraction
from worker_policy import WorkerGate
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,gc,resource

PRIMARY='CT/CLOSURE_FULL111/slot25'
FAMILIES=['abundance','low_order','structure','mixed','null']

def verify_lock():
    lock=read(OUT/'CODE_LOCK.json')
    for name,h in lock['scientific_files'].items():assert sha(RUN/'code'/name)==h,name
    for name,h in lock['protocol_files'].items():assert sha(RUN/'protocol'/name)==h,name
    for name,h in read(OUT/'P2_COMPLETE.json')['locks'].items():assert sha(OUT/name)==h,name

def shastr(s):return hashlib.sha256(s.encode()).hexdigest()

def mask_checks(rec,plan,source):
    total=int(source['pixels'][source['labels']==2].sum());members=frame(RUN/'cache'/rec.patient_id/'memberships.parquet')
    target=members[members.role_id.eq('PCP_C_S02')];eligible=total>0 and len(target)>0
    assert eligible==plan['eligible']
    if not eligible:
        assert not plan['masks'] and all(a['status']=='not_applicable_original_target_absent' for a in plan['aliases'])
        return dict(eligible=False,checked_masks=0)
    W=next(a for a in plan['aliases'] if a['arm']=='W')
    with np.load(track(W['distance_path'])) as z:dist={k:z[k].copy() for k in z.files}
    cost=dist['squared_distances']-dist['squared_distances'].min(axis=1)[:,None]
    assert np.array_equal(np.argmin(cost,axis=1),source['labels'])
    stable=np.argsort(cost,axis=1,kind='stable');runner=stable[:,1]
    assert np.array_equal(runner,dist['runner_up'])
    for seed in [20261015,20261016,20261017]:
        choices=[];max_area=total//40
        for parent,g in target.groupby('original_parent'):
            candidates=[int(i) for i in set(g.patch_index) if int(source['pixels'][int(i)])<=max_area]
            if not candidates:continue
            i=min(candidates,key=lambda i:shastr(f'V1.21|patch|{seed}|{rec.wsi_id}|{int(parent)}|{source["patch_ids"][i]}'))
            choices.append((int(parent),i))
        choices.sort(key=lambda z:shastr(f'V1.21|parent|{seed}|{rec.wsi_id}|{z[0]}'))
        order=next(o for o in plan['parent_orders'] if o['seed']==seed)
        assert [list(t) for t in choices]==order['parent_patch_sequence']
        prior=set()
        cumulative=np.cumsum([int(source['pixels'][i]) for p,i in choices],dtype=np.int64)
        for a in [a for a in plan['aliases'] if a['arm']=='M19' and a['seed']==seed]:
            f=Fraction(str(a['q']));budget=total*f.numerator//f.denominator
            n=int(np.searchsorted(cumulative,budget,side='right'));selected=[i for p,i in choices[:n]]
            expect=source['labels'].copy();expect[selected]=19
            with np.load(RUN/'datasets/masks'/a['mask_id']/'labels.npz') as z:actual=z['edited'].copy()
            assert np.array_equal(actual,expect) and prior<=set(selected)
            prior=set(selected);assert len({int(source['old_parents'][i]) for i in selected})==len(selected)
            assert set(selected)<=set(target.patch_index) and sum(int(source['pixels'][i]) for i in selected)<=budget
            if seed==20261015:
                bridge=next(b for b in plan['aliases'] if b['arm']=='Mnext' and b['q']==a['q'])
                expect=source['labels'].copy();expect[selected]=runner[selected]
                with np.load(RUN/'datasets/masks'/bridge['mask_id']/'labels.npz') as z:assert np.array_equal(z['edited'],expect)
    # Independently enumerate representable whole-channel transitions from the full distance table.
    thresholds=defaultdict(int)
    for i in np.flatnonzero(source['labels']==2):
        g=float(cost[i,int(runner[i])]);h=g if runner[i]<2 else math.nextafter(g,math.inf)
        if h==0:h=math.nextafter(0.,math.inf)
        thresholds[h]+=int(source['pixels'][i])
    candidates=[(0.,0)];area=0
    for h,pixels in sorted(thresholds.items()):area+=pixels;candidates.append((h,area))
    for a in [a for a in plan['aliases'] if a['arm']=='W']:
        f=Fraction(str(a['q']));budget=total*f.numerator//f.denominator
        best=sorted([(area,h) for h,area in candidates if area<=budget],key=lambda x:(-x[0],x[1]))[0]
        assert float.fromhex(a['h_hex'])==best[1] and a['changed_pixels']==best[0]
        changedcost=cost.copy();changedcost[:,2]+=a['h']
        expect=np.argmin(changedcost,axis=1).astype(np.int32)
        with np.load(RUN/'datasets/masks'/a['mask_id']/'labels.npz') as z:assert np.array_equal(z['edited'],expect)
    for m in plan['masks']:
        if m['kind']!='tissue':continue
        with np.load(m['labels_path']) as z:
            actual=z['edited'];assert np.array_equal(z['original'],source['labels']) and np.array_equal(z['patch_ids'],source['patch_ids'])
            assert int(source['pixels'][actual!=source['labels']].sum())==m['changed_pixels']
            matrix=np.zeros((20,20),np.int64)
            for x,y,pixels in zip(source['labels'],actual,source['pixels']):matrix[int(x),int(y)]+=int(pixels)
            assert np.array_equal(matrix,np.load(Path(m['labels_path']).parent/'transition_pixels.npy'))
            assert int(matrix.sum())==int(source['pixels'].sum())
    return dict(eligible=True,checked_masks=len(plan['masks']),all20_full_oracle_exact=True,W_budget_platform_optimal=True,M_prefix_and_nesting_exact=True,one_patch_per_original_parent=True,all20_area_conservation=True)

def validate_case(patient):
    verify_lock();ds=Repository();rec=next(ds.cases[ds.cases.patient_id.eq(patient)].itertuples())
    plan=read(RUN/'datasets/design'/(patient+'.json'));cache=RUN/'cache'/patient
    with np.load(cache/'source_array_identity.npz') as z:source={k:z[k].copy() for k in z.files}
    checks=mask_checks(rec,plan,source)
    task=read(rec.task_path);patch=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet')
    assert np.array_equal(patch.patch_id.to_numpy(str),source['patch_ids'])
    contacts=frame(Path(task['prepared_dir'])/'actual_patch_contacts.parquet')[['patch_a','patch_b']].to_numpy(int)
    primitive=cache/'patch_primitives.pkl.gz'
    if not primitive.exists():primitive=Path(read(cache/'geometry_reuse.json')['source'])
    data=load(primitive);stats=np.array(data[0],np.int64);del data;gc.collect()
    typemap=read(OUT/'RAW_TRIANGLE_KEY_MAP.json')['keys']
    zero=inspect_state(ds,cache/'zero',source,patch,contacts,stats,typemap)
    sham=frame(cache/'zero_sham.tsv');assert len(sham)==4 and sham.independent_zero.all() and sham.actual_sham.all()
    assert (sham.eta_error<=1e-10).all() and (sham.risk_error<=1e-10).all()
    zero_predictions={};independent_risk=[];independent_factors=[dict(mask_id='baseline',**zero['factors'])]
    for key,b in ds.bundles.items():
        name='%s/%s/slot%d'%(key[1],key[2],key[0]);pred=predict_single(ds,b,zero['features'],int(rec.row_index),typemap);zero_predictions[name]=pred
        with np.load(RUN/'inputs'/('baseline_'+key[1]+'_'+key[2]+'.npz')) as original:
            assert abs(pred['eta']-original['eta'][int(rec.row_index)])<=1e-10
            assert abs(pred['risk730']-(1-original['survival'][int(rec.row_index),-1]))<=1e-10
    if checks['eligible']:
        response=frame(RUN/'datasets/patients'/patient/'P3_responses.tsv').set_index(['mask_id','model_identity'])
    errors=defaultdict(float);state_records=[];mapping=frame(OUT/'support_coordinate_mapping.tsv')
    for m in plan['masks']:
        mid=m['mask_id'];folder=RUN/'datasets/states'/mid
        assert read(folder/'COMPLETE.json')['passed']
        state=inspect_state(ds,folder,source,patch,contacts,stats,typemap)
        stored=read(folder/'FACTORS.json')
        for k,v in state['factors'].items():assert abs(v-stored[k])<=1e-10,(mid,k)
        independent_factors.append(dict(mask_id=mid,**state['factors']))
        if m['kind']=='relation':
            assert np.array_equal(state['labels'],source['labels'])
            original=frame(cache/'zero/all_pair_decisions.parquet',columns=['window_ordinal','a','b','relation_code'])
            after=frame(folder/'all_pair_decisions.parquet',columns=['window_ordinal','a','b','relation_code'])
            oldmap={int(a):int(b) for a,b in zip(zero['parents'],source['old_parents'])}
            expected={};original_codes={}
            edited_edges={tuple(sorted(map(int,e))) for e in m['edges']}
            for r in original.itertuples():
                a,b=sorted((oldmap[int(r.a)],oldmap[int(r.b)]));code=int(r.relation_code)
                original_codes[(int(r.window_ordinal),a,b)]=code
                expected[(int(r.window_ordinal),a,b)]=0 if (a,b) in edited_edges and code==2 else code
            actual_codes={(int(r.window_ordinal),int(r.a),int(r.b)):int(r.relation_code) for r in after.itertuples()}
            assert expected==actual_codes
            manifest=frame(folder/'window_relation_overrides.parquet')
            for r in manifest.itertuples():
                key=(int(r.window_ordinal),int(r.a),int(r.b))
                assert int(r.before)==original_codes[key] and int(r.after)==actual_codes[key]
                actual_codes[key]=int(r.before)
            assert actual_codes==original_codes
        for key,b in ds.bundles.items():
            name='%s/%s/slot%d'%(key[1],key[2],key[0]);before=zero_predictions[name]
            after=predict_single(ds,b,state['features'],int(rec.row_index),typemap);r=response.loc[(mid,name)]
            for field,target in [('eta','edited_eta'),('risk730','edited_risk730')]:
                error=abs(after[field]-float(r[target]));errors[field]=max(errors[field],error);assert error<=1e-10,(mid,name,field,error)
            dr=after['risk730']-before['risk730'];de=after['eta']-before['eta']
            assert abs(dr-r.delta_risk730)<=1e-10 and abs(de-r.delta_eta)<=1e-10
            independent_risk.append(dict(mask_id=mid,model_identity=name,delta_risk730=dr,delta_eta=de))
            ledger=frame(folder/('input_ledger_'+key[1]+'_'+key[2]+'.parquet'))
            assert not ledger.duplicated(['component','coordinate_index']).any()
            mapped=mapping[mapping.model_identity.eq(name)&mapping.retained_model_coordinate]
            assert len(ledger)==len(mapped)
            bv={'AP_registered_raw':before['raw'],**{p['bank']+'_standardized':p['standardized'] for p in before['bone_parts']}}
            av={'AP_registered_raw':after['raw'],**{p['bank']+'_standardized':p['standardized'] for p in after['bone_parts']}}
            for component,q in ledger.groupby('component'):
                ix=q.coordinate_index.to_numpy(int)
                assert np.allclose(q.before,bv[component][ix],rtol=1e-12,atol=1e-10)
                assert np.allclose(q.after,av[component][ix],rtol=1e-12,atol=1e-10)
            error=abs(float(ledger.delta_eta.sum())-de);errors['ledger_sum']=max(errors['ledger_sum'],error);assert error<=1e-10
            assert np.max(abs(ledger.delta_eta-(ledger.after-ledger.before)*ledger.contribution_coefficient))<=1e-10
            for side in ['before','after']:
                excess=np.maximum(np.maximum(ledger.training_min-ledger[side],ledger[side]-ledger.training_max),0.)
                assert np.array_equal(excess.to_numpy()>1e-12,ledger[side+'_outside'].to_numpy(bool))
            blocks=ledger.groupby('block').delta_eta.sum()
            for block in ['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']:
                value=r['delta_eta_'+block]
                if pd.notna(value):assert abs(value-blocks.get(block,0.))<=1e-10
        restore=read(folder/'restore.json')
        if m['kind']=='tissue':assert restore['exact_label_restore']
        else:assert restore['exact_window_relation_restore'] and restore['exact_labels_preserved']
        if restore['independent_full_restore']:
            assert restore['full_graph_exact'] and restore['full_inputs_exact'] and restore['max_forward_error']<=1e-10
            assert restore['restore_model_forwards']==4
            if m['kind']=='tissue':
                with np.load(folder/'restored_full_inputs.npz') as z:
                    assert np.array_equal(z['restored_labels'],source['labels'])
                    for k,v in zero['features'].items():
                        if isinstance(v,np.ndarray):assert np.allclose(z[k],v,rtol=1e-12,atol=1e-10)
        state_records.append(dict(mask_id=mid,kind=m['kind'],independent_support_rows=state['independent_support_rows'],
            independent_AP_canonical_keys=state['independent_AP_canonical_keys'],continuous_errors=state['continuous_errors'],
            independent_induced_observations=state['independent_induced_observations'],independent_locus_components=state['independent_locus_components'],passed=True))
        del state;gc.collect()
    for arm in ['M19','Mnext','W']:
        candidates=[a for a in plan['aliases'] if a['arm']==arm and (arm=='W' or a['seed']==20261015) and a['status']=='legal_nonzero']
        if candidates:
            mid=max(candidates,key=lambda a:a['q'])['mask_id'];assert read(RUN/'datasets/states'/mid/'restore.json')['independent_full_restore']
    output=OUT/'P5_CASES';output.mkdir(exist_ok=True)
    js(output/(patient+'.json'),dict(passed=True,at=now(),patient_id=patient,source_id=rec.source_id,
        mask_checks=checks,zero_sham=True,independent_baseline_model_replay=True,
        states=state_records,factors=independent_factors,risk=independent_risk,max_errors=dict(errors),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    say('P5_CASE_PASS',patient=patient,states=len(state_records))

def validate_metrics(records):
    teachers=frame(RUN/'protocol/TEACHERS.tsv',keep_default_na=False);coeff=teachers[['bA','bL','bT']].to_numpy(float)
    assert set(teachers.family)==set(FAMILIES)
    scales=np.array([r['scale'] for r in read(OUT/'FACTOR_SCALE_LOCK.json')['factors']])
    queries={r['patient_id']:r for r in read(OUT/'QUERY_LOCK.json')['cases']};A=[];B=[]
    saved_A=frame(OUT/'IDENTIFICATION_RESULTS.parquet');saved_B=frame(OUT/'EFFICIENCY_RESULTS.parquet')
    for record in records:
        patient=record['patient_id']
        if not record['mask_checks']['eligible']:continue
        factors={r['mask_id']:r for r in record['factors']};scores={};fprs={}
        for method,key in [('M-ID','M_ID'),('W-ID','W_ID')]:
            rows=[];seen=set();base=np.array([factors['baseline'][k] for k in ['A','L','T']])
            for q in queries[patient][key]:
                mid=q['mask_id']
                if not mid or mid in seen:continue
                seen.add(mid);delta=(np.array([factors[mid][k] for k in ['A','L','T']])-base)/scales
                if np.any(delta!=0):rows.append(delta)
            X=np.array(rows,float).reshape(-1,3);y=(X@coeff.T)*.01
            with np.load(RUN/'datasets/identification'/patient/(method+'.npz')) as stored:
                assert np.array_equal(X,stored['X']) and np.allclose(y,stored['y'],rtol=1e-12,atol=1e-10)
                # Audit the three numeric basis responses independently, then check all
                # fifteen columns by linearity. Truth remains outside the production solver.
                assert np.array_equal(coeff[[0,2,4]],np.eye(3))
                alternate=recover_eigen(X,stored['y'][:,[0,2,4]])
                beta=alternate['beta']@coeff.T;rank=alternate['rank'];identifiable=alternate['identifiable']
                answers=np.where(beta>.001,1,np.where(beta<-.001,-1,0)).astype(float);answers[~identifiable]=np.nan
                assert np.allclose(beta,stored['beta'],rtol=1e-12,atol=1e-10)
                assert np.array_equal(answers,stored['answers'],equal_nan=True)
            correct=answers==np.sign(coeff).T
            scores[method]=float(np.mean([correct[2,teachers.family.eq(f)].mean() for f in FAMILIES]))
            fprs[method]=float(np.mean([np.mean(np.isfinite(answers[2,teachers.family.eq(f)])&(answers[2,teachers.family.eq(f)]!=0)) for f in ['abundance','low_order','null']]))
        A.append(dict(patient_id=patient,D_A=scores['M-ID']-scores['W-ID'],FPR_difference=fprs['M-ID']-fprs['W-ID']))
        plan=read(RUN/'datasets/design'/(patient+'.json'));risk={(r['mask_id'],r['model_identity']):r for r in record['risk']}
        values={}
        for model in sorted({r['model_identity'] for r in record['risk']}):
            for arm,seeds in [('M19',[20261015,20261016,20261017]),('W',[None]),('Mnext',[20261015])]:
                for seed in seeds:
                    path=[a for a in plan['aliases'] if a['arm']==arm and a['seed']==seed]
                    for endpoint,column,threshold,decrease in [('risk730_abs_0.05pp','delta_risk730',.0005,False),('risk730_abs_0.1pp','delta_risk730',.001,False),('risk730_abs_0.2pp','delta_risk730',.002,False),('eta_abs_0.005','delta_eta',.005,False),('risk730_decrease_only_0.1pp','delta_risk730',.001,True)]:
                        actual=[a['q_actual_S02'] for a in path if (risk[(a['mask_id'],model)][column]<=-threshold if decrease else abs(risk[(a['mask_id'],model)][column])>=threshold)]
                        minimum=min(actual) if actual else None;score=1-minimum/.025 if minimum is not None else 0.
                        saved=saved_B[saved_B.patient_id.eq(patient)&saved_B.model_identity.eq(model)&saved_B.arm.eq(arm)&saved_B.endpoint.eq(endpoint)]
                        saved=saved[saved.seed.eq(seed)] if seed is not None else saved[saved.seed.isna()]
                        assert len(saved)==1 and abs(float(saved.score.iloc[0])-score)<=1e-10
                        assert bool(saved.hit_within_qmax.iloc[0])==bool(actual)
                        if minimum is None:assert pd.isna(saved.a_star.iloc[0])
                        else:assert abs(saved.a_star.iloc[0]-minimum)<=1e-10
                        if model==PRIMARY and endpoint=='risk730_abs_0.1pp':values[(arm,seed)]=score
        B.append(dict(patient_id=patient,D_B=np.mean([values[('M19',s)] for s in [20261015,20261016,20261017]])-values[('W',None)]))
    p=frame(OUT/'PATIENT_ENDPOINTS.tsv');ind=pd.DataFrame(A).merge(pd.DataFrame(B),on='patient_id');joined=p[['patient_id','source_id']].merge(ind,on='patient_id',validate='one_to_one')
    assert len(joined)==len(p)
    for name in ['D_A','D_B','FPR_difference']:assert np.max(abs(joined[name].to_numpy()-p[name].to_numpy()))<=1e-10
    save('P5_INDEPENDENT_PATIENT_ENDPOINTS.tsv',joined)
    rng=np.random.Generator(np.random.PCG64(2026101921));n=len(p);sources=sorted(p.source_id.unique());m=len(sources)
    pi=rng.integers(0,n,size=(10000,n));si=rng.integers(0,m,size=(10000,m));sourcepos=np.array([sources.index(s) for s in p.source_id])
    comparison=frame(OUT/'PRIMARY_ESTIMATES.tsv');independent_intervals=[]
    for name in ['D_A','FPR_difference','D_B']:
        value=joined[name].to_numpy();patient_draws=value[pi].mean(axis=1)
        cluster_draws=[]
        for row in si:
            weights=np.array([(row==sourcepos[i]).sum() for i in range(n)])
            cluster_draws.append(float(np.sum(weights*value)/weights.sum()))
        for label,draws in [('paired_patient',patient_draws),('paired_source_cluster',cluster_draws)]:
            lo,hi=np.quantile(draws,[.0125,.9875]);q=comparison[comparison.endpoint.eq(name)&comparison.bootstrap.eq(label)].iloc[0]
            assert max(abs(lo-q.lower),abs(hi-q.upper),abs(value.mean()-q.estimate))<=1e-10
            independent_intervals.append(dict(endpoint=name,bootstrap=label,estimate=float(value.mean()),lower=float(lo),upper=float(hi),passed=True))
    save('P5_INDEPENDENT_INTERVALS.tsv',independent_intervals)
    return dict(passed=True,patients=len(p),intervals=len(independent_intervals),all_A_coefficients_and_answers_independently_verified=True,
        A_audit='80_digit_eigen_recovery_of_three_numeric_basis_response_columns_then_all15_recipe_outputs_checked_by_linearity',
        A_independent_numeric_basis_recoveries=6*len(p),
        all_B_minimum_areas_scores_and_nohits_independently_recomputed=True,patient_and_source_bootstrap_10000_independently_recomputed=True)

def main():
    verify_lock();assert read(OUT/'P4_COMPLETE.json')['passed']
    patients=read(OUT/'DESIGN_LOCK.json')['patients'];gate=WorkerGate('P5_VALIDATION');records=[]
    def task(patient):
        with gate.patient(patient),(RUN/'logs'/('P5_'+patient+'.log')).open('a') as f:
            r=subprocess.run([sys.executable,'-B','-u',str(RUN/'code/p5_validate.py'),'--patient',patient],stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Independent P5 failure: '+patient)
        return read(OUT/'P5_CASES'/(patient+'.json'))
    with ThreadPoolExecutor(max_workers=gate.workers) as pool:
        for future in as_completed([pool.submit(task,p) for p in patients]):
            records.append(future.result());say('P5_VALIDATED_PROGRESS',completed=len(records),total=len(patients),patient=records[-1]['patient_id'])
    js(OUT/'P5_WORKERS.json',dict(passed=True,at=now(),**gate.receipt()))
    metric=validate_metrics(records)
    claim_check=read(OUT/'CLAIM_MATRIX.json');e=frame(OUT/'P5_INDEPENDENT_INTERVALS.tsv')
    enough=metric['patients']>=20 and frame(OUT/'PATIENT_ENDPOINTS.tsv').source_id.nunique()>=3
    expected_A=bool(enough and (e[e.endpoint.eq('D_A')].lower>0).all() and (e[e.endpoint.eq('FPR_difference')].upper<=.05).all())
    expected_B=bool(enough and (e[e.endpoint.eq('D_B')].lower>0).all())
    assert claim_check['identification_advantage_supported']==expected_A
    assert claim_check['risk_efficiency_advantage_supported']==expected_B
    protected=[]
    for r in read(RUN/'protocol/SOURCES.json')['protected_files']:
        h=sha(r['path']);assert h==r['sha256'];protected.append(dict(path=r['path'],sha256=h,unchanged=True))
    save('PROTECTED_INPUTS_END.tsv',protected)
    actual_states=sum(len(r['states']) for r in records);assert actual_states==read(OUT/'P2_COMPLETE.json')['unique_masks']
    # Every new relation operator has at least one independently complete sentinel restore.
    restored=set()
    for rec in frame(OUT/'actual_cases.tsv').itertuples():
        if not rec.anchor_v119:continue
        plan=read(RUN/'datasets/design'/(rec.patient_id+'.json'))
        for query in plan['edge_queries']:
            if query['mask_id']:
                restore=read(RUN/'datasets/states'/query['mask_id']/'restore.json')
                if restore['independent_full_restore'] and restore['full_inputs_exact']:restored.add(query['operation'])
    assert restored=={'G_TRI_PCP_OPEN','G_TRI_PCC_OPEN','G_TRI_PPP_OPEN'}
    claims=read(OUT/'CLAIM_MATRIX.json');claims['independent_acceptance_pending']=False;js(OUT/'CLAIM_MATRIX.json',claims)
    result=dict(passed=True,at=now(),stage='P5',candidate_patients=59,eligible_patients=metric['patients'],
        all_candidate_zero_sham_baselines_verified=True,unique_states=actual_states,all_eligible_states_completed=True,
        independent_parent_support_coarse_local_AP_count_factor_and_four_model_audit=True,
        independent_complete_2_3node_induced_enumeration_and_spatial_locus_grouping=True,
        AP_canonical_key_scope='all_counts_exact; fixed_first_three_instances_per_order_per_state_independent_Python_canonicalization; frozen_native_kernel_identity_preserved',
        independent_metric_validation=metric,all_restore_requirements_verified=True,protected_history_unchanged=True,
        resource_gates_passed=True,technical_failures_unresolved=0,
        identification_benchmark_complete=claims['identification_benchmark_complete'],risk_efficiency_complete=claims['risk_efficiency_complete'],
        identification_advantage_supported=claims['identification_advantage_supported'],risk_efficiency_advantage_supported=claims['risk_efficiency_advantage_supported'],
        no_new_survival_representation_G_R_fit=True,stop_after='P5',automatic_extra_experiments=False)
    js(OUT/'VALIDATION_COMPLETE.json',result);js(OUT/'P5_NUMERICAL_COMPLETE.json',dict(passed=True,at=now(),report_and_packaging_pending=True))
    say('P5_NUMERICAL_ACCEPTANCE_PASS',states=actual_states,patients=59)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--patient':validate_case(sys.argv[2])
    else:main()
