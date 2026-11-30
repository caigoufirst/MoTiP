"""Registered external analyses with explicit denominators and branch-local NA."""
from external_science import *
from recover_only import recover
from oracle_interface import responses,score_answers
from external_mechanism import cancellation

FACTOR_SCALE=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333/results/FACTOR_SCALE_LOCK.json')
SEEDS=[20261015,20261016,20261017]

def table(name,rows,columns=None):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.suffix=='.parquet':d.to_parquet(p,index=False,compression='zstd')
    else:d.to_csv(p,sep='\t',index=False,na_rep='NA')
    return d

def estimate(values,patient_ids,name,confidence=.975,scope='primary'):
    a=np.asarray(values,float);ids=np.asarray(patient_ids,str);ok=np.isfinite(a);a=a[ok];ids=ids[ok];order=np.argsort(ids);a=a[order];ids=ids[order];n=len(a)
    if not n:return dict(endpoint=name,scope=scope,status='NA_no_complete_pairs',n=0,estimate=None,lower=None,upper=None,confidence=confidence,replicates=10000,seed=2026102202)
    rng=np.random.default_rng(2026102202);draws=np.empty(10000);index=np.empty((10000,n),np.int32)
    for lo in range(0,10000,1000):
        ii=rng.integers(0,n,size=(min(1000,10000-lo),n));index[lo:lo+len(ii)]=ii;draws[lo:lo+len(ii)]=a[ii].mean(1)
    alpha=(1-confidence)/2;lower,upper=np.quantile(draws,[alpha,1-alpha]);safe=name.replace('/','_')
    np.savez_compressed(RUN/'datasets/statistics'/(safe+'.npz'),patient_ids=ids,indices=index,draws=draws,values=a)
    return dict(endpoint=name,scope=scope,status='estimated' if n>=20 else 'descriptive_below_minimum20',n=n,estimate=float(a.mean()),lower=float(lower),upper=float(upper),confidence=confidence,replicates=10000,seed=2026102202,bootstrap='paired_patient',source_cluster='pending_true_hospital_IDs')

def accepted_states(plan):
    out={}
    for m in plan['masks']:
        p=RUN/'datasets/states'/m['mask_id']/'COMPLETE.json'
        if p.exists():out[m['mask_id']]=read(p)
    return out

def original_ranges(plans):
    ranges=load(RUN/'inputs/frozen_input_ranges.pkl');rows=[];predrows=[]
    for plan in plans:
        patient=plan['patient_id'];pp=predictions(RUN/'datasets/originals'/patient/'original')
        for identity,p in pp.items():
            _,summary=audit(identity,p,p,ranges,'original',patient);rows.append(summary)
            predrows.append(dict(patient_id=patient,model_identity=identity,eta=p['eta'],risk730=p['risk730'],survival_grid_days=json.dumps(np.linspace(730/12,730,12).tolist()),survival=json.dumps(np.asarray(p['survival']).ravel().tolist()),branch='prespecified_T_sensitivity_only',CT='pending_verified_source_semantics',OS_evaluation='pending_verified_endpoint_dictionary'))
    table('ORIGINAL_INPUT_RANGES.tsv',rows)
    table('ORIGINAL_MODEL_PREDICTIONS.tsv',predrows)
    return {r['patient_id']:r['both_before_after_within_range'] for r in rows if r['model_identity']=='T/CLOSURE_FULL111/slot25'}

def identification(plans):
    teachers=frame(RUN/'protocol/TEACHERS.tsv',keep_default_na=False);assert len(teachers)==15 and teachers.family.nunique()==5
    coeff=teachers[['bA','bL','bT']].to_numpy(float);scale=np.array([v['scale'] for v in read(FACTOR_SCALE)['factors']]);assert np.all(scale>0)
    pats=[];answers=[];solvers=[];slots=[]
    for plan in plans:
        if not plan['AB_applicable']:continue
        patient=plan['patient_id'];states=accepted_states(plan);baseline=np.array([plan['baseline_factors'][f] for f in ['A','L','T']]);folder=RUN/'datasets/identification'/patient;folder.mkdir(parents=True,exist_ok=True)
        for method,queries in plan['identification_queries'].items():
            assert len(queries)==5;X=[];ids=[];seen=set();failed=[]
            for query in queries:
                mid=query.get('state_id');row={**query,'patient_id':patient,'method':method,'query_operator_method':query.get('method')}
                row['logical_query_budget']=5
                if mid and mid!='original' and mid not in states:failed.append(mid);row['execution']='technical_missing_state'
                else:row['execution']='available_or_originally_absent'
                if mid and mid!='original' and mid in states and mid not in seen:
                    seen.add(mid);delta=(np.array([states[mid]['factors'][f] for f in ['A','L','T']])-baseline)/scale
                    if np.any(delta!=0):X.append(delta);ids.append(mid)
                slots.append(row)
            common=not any(q['status'] in ['no_caliper_matched_alternative','mandatory_original_metadata_missing'] for q in queries)
            if failed:
                pats.append(dict(patient_id=patient,method=method,status='NA_technical_missing_query',S_A=np.nan,false_structure_claim_rate=np.nan,L_original_common_support=common));continue
            X=np.asarray(X,float).reshape(-1,3);Y=responses(X,coeff);recovered=recover(X,Y);scores=score_answers(recovered['answers'],coeff,teachers.family.to_numpy(str))
            np.savez_compressed(folder/(method.replace('/','_')+'.npz'),X=X,y=Y,state_ids=np.array(ids,str),**{k:v for k,v in recovered.items() if k not in ['nonidentifiable_reason']})
            score=scores['score_all_factors'];pats.append(dict(patient_id=patient,method=method,status='complete',S_A=float(score[2]),false_structure_claim_rate=scores['false_structure_claim_rate'],structure_answer_coverage=float(recovered['identifiable'][2]),structure_conditional_accuracy=float(score[2]) if recovered['identifiable'][2] else np.nan,A_correctness=float(score[0]),L_correctness=float(score[1]),L_original_common_support=common,**{'T_accuracy_'+f:float(v[2]) for f,v in scores['family_correctness'].items()}))
            solvers.append(dict(patient_id=patient,method=method,rank=recovered['rank'],singular_values=json.dumps(recovered['singular_values'].tolist()),coordinate_residuals=json.dumps(recovered['coordinate_projection_residuals'].tolist()),condition_number=recovered['condition_number'],retained_condition=recovered['retained_spectrum_condition_number'],information_states=len(ids),logical_queries=5,max_residual=float(recovered['residual_norm'].max(initial=0)),A_identifiable=bool(recovered['identifiable'][0]),L_identifiable=bool(recovered['identifiable'][1]),T_identifiable=bool(recovered['identifiable'][2])))
            for j,t in enumerate(teachers.itertuples()):
                for i,f in enumerate(['A','L','T']):
                    a=recovered['answers'][i,j];truth=int(np.sign(coeff[j,i]));answers.append(dict(patient_id=patient,method=method,teacher_id=t.teacher_id,family=t.family,factor=f,true_coefficient=.01*coeff[j,i],estimated_coefficient=recovered['beta'][i,j],answer=a,truth=truth,correct=bool(a==truth),identifiable=bool(recovered['identifiable'][i]),evidence='fixed noiseless simulation on real edited graphs; not biological truth'))
    return table('IDENTIFICATION_PATIENTS.tsv',pats),table('IDENTIFICATION_TEACHERS.parquet',answers),table('IDENTIFICATION_SOLVERS.tsv',solvers),table('IDENTIFICATION_QUERY_SLOTS.tsv',slots)

def efficiency(plans,original_within):
    paths=[];curves=[];paired=[];logicalblocks=[]
    for plan in plans:
        if not plan['AB_applicable']:continue
        patient=plan['patient_id'];states=accepted_states(plan)
        within_all=True;path_records=[]
        for method,seeds in [('M19',SEEDS),('W',[None])]:
            for seed in seeds:
                aliases=sorted([r for r in plan['tissue_aliases'] if r['method']==method and r['seed']==seed],key=lambda r:r['q']);assert len(aliases)==5;observed=[];failed=[]
                for a in aliases:
                    sid=a['state_id'];rr=None;bb=None;within=True
                    if sid=='original':delta_eta=delta_risk=0.;within=original_within[patient]
                    elif sid in states:
                        rr=next((r for r in states[sid]['responses'] if r['model_identity']=='T/CLOSURE_FULL111/slot25'),None)
                        if rr is None:failed.append(sid);continue
                        delta_eta=rr['delta_eta'];delta_risk=rr['delta_risk730'];bb=next(b for b in states[sid]['blocks'] if b['model_identity']==rr['model_identity'])
                        rg=frame(RUN/'datasets/states'/sid/'RANGE_SUMMARY.tsv');rgg=rg[rg.model_identity.eq(rr['model_identity'])];within=bool(rgg.both_before_after_within_range.all())
                    else:failed.append(sid);continue
                    observed.append(dict(a,delta_eta=delta_eta,delta_risk730=delta_risk,within=within))
                    curves.append(dict(patient_id=patient,method=method,seed=seed,q=a['q'],state_id=sid,status=a['status'],actual_fraction_S02=a['actual_fraction_S02'],delta_eta=delta_eta,delta_risk730=delta_risk,delta_risk730_pp=100*delta_risk,primary_hit=abs(delta_risk)>=.001,within_training_marginal_ranges=within))
                    logicalblocks.append(dict(patient_id=patient,task=method,seed=seed,q=a['q'],state_id=sid,model_identity='T/CLOSURE_FULL111/slot25',**({k:bb[k] for k in BLOCKS} if bb else {k:0. for k in BLOCKS}),delta_risk730_pp=100*delta_risk))
                if failed:record=dict(status='NA_technical_missing_query',score=np.nan,hit=None,a_star=np.nan,no_action_path=None,all_queries_within=False)
                else:
                    hit=[r for r in observed if abs(r['delta_risk730'])>=.001]
                    best=min(hit,key=lambda r:(r['actual_fraction_S02'],r['q'])) if hit else None
                    record=dict(status='complete',score=1-best['actual_fraction_S02']/.025 if best else 0.,hit=bool(hit),a_star=best['actual_fraction_S02'] if best else np.nan,selected_state=best['state_id'] if best else None,selected_delta_risk730_pp=100*best['delta_risk730'] if best else np.nan,selected_delta_eta=best['delta_eta'] if best else np.nan,selected_within=best['within'] if best else None,no_action_path=all(r['state_id']=='original' for r in observed),all_queries_within=all(r['within'] for r in observed))
                path_records.append(dict(patient_id=patient,method=method,seed=seed,model_identity='T/CLOSURE_FULL111/slot25',scope='prespecified_T_sensitivity_only',**record))
        paths+=path_records;m=[r for r in path_records if r['method']=='M19'];w=next(r for r in path_records if r['method']=='W')
        good=all(r['status']=='complete' for r in path_records)
        paired.append(dict(patient_id=patient,status='complete' if good else 'NA_technical_failure',E_M_seed_mean=float(np.mean([r['score'] for r in m])) if good else np.nan,E_W=w['score'],D_B_T=float(np.mean([r['score'] for r in m])-w['score']) if good else np.nan,all_original_and_queries_within=all(r['all_queries_within'] for r in path_records)))
    return table('EFFICIENCY_PATHS.tsv',paths),table('AREA_RISK_CURVES.parquet',curves),table('PATIENT_B_T_SENSITIVITY.tsv',paired),logicalblocks

def structure(plans,logicalblocks):
    graphrows=[];inputrows=[];fourrows=[];stateblocks=[];ranges=[];stateindex=[];factors=[]
    for plan in plans:
        patient=plan['patient_id'];states=accepted_states(plan)
        factors.append(dict(patient_id=patient,state_id='original',**plan['baseline_factors']))
        for sid,s in states.items():
            stateindex.append(dict(patient_id=patient,state_id=sid,kind=s['mask']['kind'],folder=str(RUN/'datasets/states'/sid),graph_hash=s['graph_hash'],input_hash=s['input_hash'],models=len(s['responses'])))
            factors.append(dict(patient_id=patient,state_id=sid,**s['factors']))
            for b in s['blocks']:stateblocks.append(b)
            rp=RUN/'datasets/states'/sid/'RANGE_SUMMARY.tsv'
            if s['responses']:ranges+=frame(rp).to_dict('records')
        for row in plan['edge_queries']:
            sid=row.get('state_id');b=next((b for b in states.get(sid,{}).get('blocks',[]) if b['model_identity']=='T/CLOSURE_FULL111/slot25'),None)
            if b:
                graphrows.append({**b,'operation_id':'G_TRI_'+row['background']+'_OPEN'});logicalblocks.append(dict(patient_id=patient,task='G_TRI_'+row['background']+'_OPEN',seed=2026101701,q=1,state_id=sid,**{k:b[k] for k in BLOCKS},delta_risk730_pp=b['delta_risk730_pp']))
        for arm in ['target','matched']:
            sid=plan['C02_graph'].get(arm+'_state_id');b=next((b for b in states.get(sid,{}).get('blocks',[]) if b['model_identity']=='T/EXT16/slot25'),None)
            if b:
                graphrows.append({**b,'operation_id':'G_C02_BC_CP','arm':arm});logicalblocks.append(dict(patient_id=patient,task='G_C02_BC_CP/'+arm,seed=2026101701,q=1,state_id=sid,**{k:b[k] for k in BLOCKS},delta_risk730_pp=b['delta_risk730_pp']))
        pair=RUN/'datasets/input_pairs'/patient/'COMPLETE.json'
        if pair.exists():inputrows+=read(pair).get('responses',[])
        four=RUN/'datasets/four_state'/patient/'COMPLETE.json'
        if four.exists():fourrows.append(read(four)['response'])
    table('STATE_INDEX.tsv',stateindex,columns=None if stateindex else ['patient_id','state_id','kind','folder'])
    table('FACTORS.tsv',factors);table('RISK_BLOCKS.tsv',stateblocks,columns=None if stateblocks else ['patient_id','model_identity','delta_eta'] )
    table('RANGE_SUMMARY.tsv',ranges,columns=None if ranges else ['patient_id','model_identity','before_any_outside','after_any_outside'])
    table('STRUCTURE_GRAPH_RESPONSES.tsv',graphrows,columns=None if graphrows else ['patient_id','operation_id','delta_eta'])
    table('C02_C03_INPUT_RESPONSES.tsv',inputrows,columns=None if inputrows else ['patient_id','operation_id','delta_eta'])
    table('FOUR_STATE_RESPONSES.tsv',fourrows,columns=None if fourrows else ['patient_id','E_CC','E_CP','I_eta','I_risk_pp'])
    if stateblocks:table('M2_UNIQUE_STATE_METRICS.tsv',cancellation(pd.DataFrame(stateblocks)))
    else:table('M2_UNIQUE_STATE_METRICS.tsv',[],columns=['patient_id','state_id','K'])
    if logicalblocks:
        d=cancellation(pd.DataFrame(logicalblocks));table('M2_LOGICAL_SEED_METRICS.parquet',d)
        metrics=BLOCKS+['d_total','d_accompanying','sum_abs','C_abs','K','small_components','directed_disagreement','directed_target_total_near_zero','raw_sign_disagreement','delta_risk730_pp']
        pat=d.groupby(['patient_id','task','q'],as_index=False)[metrics].mean();counts=d.groupby(['patient_id','task','q'],as_index=False).agg(logical_seeds=('seed','size'),unique_states=('state_id','nunique'),valid_K_seeds=('K','count'))
        table('M2_PATIENT_METRICS.tsv',pat.merge(counts,on=['patient_id','task','q'],validate='one_to_one'))
    else:table('M2_PATIENT_METRICS.tsv',[],columns=['patient_id','task','K'])
    return graphrows,inputrows,fourrows

def matching_reports(plans):
    scale=read(LROOT/'results/MATCH_SCALE_LOCK.json');names=scale['covariates'];sd=np.asarray(scale['sd']);support=[];balance=[];availability=[];c02=[]
    for plan in plans:
        patient=plan['patient_id'];cc=plan['C02_graph'];row=dict(patient_id=patient,applicable=cc['applicable'],matching_status=cc['matching_status'],target_edge=json.dumps(cc['target']['pair']) if cc.get('target') else None);row.update(cc.get('capacity') or {});row.update({k:v for k,v in (cc.get('matched') or {}).items() if k!='patient_id'});c02.append(row)
        if not plan['AB_applicable']:continue
        d=frame(RUN/'cache'/patient/'edge_covariates.parquet');pool={r['edge_id']:r for r in d.to_dict('records')};by_pair={(int(r['a']),int(r['b'])):r for r in pool.values()}
        mp=RUN/'cache'/patient/'match_availability.tsv'
        if mp.stat().st_size>1:
            a=frame(mp);availability += [dict(patient_id=patient,**r) for r in a.to_dict('records')]
        lqueries=[q for name,qs in plan['identification_queries'].items() if name.startswith('L-edge/') for q in qs[2:]]
        support.append(dict(patient_id=patient,original_candidate_edges=len(pool),M_active_relation_slots=sum(bool(q['state_id']) for q in plan['edge_queries']),L_supported_all_five_seeds=not any(q['status'] in ['mandatory_original_metadata_missing','no_caliper_matched_alternative'] for q in lqueries),L_missing_slots=sum(q['status'] in ['mandatory_original_metadata_missing','no_caliper_matched_alternative'] for q in lqueries)))
        for name,queries in plan['identification_queries'].items():
            if not name.startswith(('R-edge/','L-edge/')):continue
            for query,target in zip(queries[2:],plan['edge_queries']):
                if not query.get('edge_id') or not target.get('pair'):continue
                t=by_pair[tuple(target['pair'])];v=pool[query['edge_id']];tv=np.array([t[k] for k in names]);vv=np.array([v[k] for k in names]);finite=np.isfinite(tv)&np.isfinite(vv);z=np.zeros(len(sd));nz=finite&(sd>0);z[nz]=(vv[nz]-tv[nz])/sd[nz]
                row=dict(patient_id=patient,method=name.split('/')[0],seed=int(name.split('/')[1]),slot=query['slot'],M_target_edge_id=t['edge_id'],selected_edge_id=v['edge_id'],geometry_max_abs_standardized_difference=float(abs(z[:9]).max()),geometry_MSD=float(np.mean(z[:9]**2)),composition_MSD=float(np.mean(z[9:]**2)),same_missingness=bool(np.array_equal(np.isnan(tv),np.isnan(vv))),zero_SD_exact=bool(np.all(tv[finite&(sd==0)]==vv[finite&(sd==0)])),original_SDs_not_refit=True)
                if name.startswith('L-edge/'):
                    assert row['same_missingness'] and row['zero_SD_exact'] and row['geometry_max_abs_standardized_difference']<=1
                    assert abs(row['geometry_MSD']+row['composition_MSD']-query['distance'])<=1e-12
                balance.append(row)
    table('MATCHING_SUPPORT.tsv',support,columns=None if support else ['patient_id','L_supported_all_five_seeds'])
    table('MATCH_AVAILABILITY.tsv',availability,columns=None if availability else ['patient_id','seed','slot','status'])
    table('MATCHING_BALANCE.tsv',balance,columns=None if balance else ['patient_id','method','slot'])
    table('C02_TARGET_MATCHING.tsv',c02)

def readout_tables(plans):
    branches=[];m1={name:[] for name in ['RESPONSES.tsv','BLOCK_LEDGER.tsv','MECHANISM_LEDGER.tsv','LOCAL_PRECURSOR_VALIDATION.tsv','MEMBER_PRECURSOR_AUDIT.tsv']}
    for plan in plans:
        patient=plan['patient_id'];root=RUN/'datasets/M1'/patient;complete=root/'COMPLETE.json'
        status='passed' if complete.exists() else 'technical_failure' if plan['four_state'] else 'not_applicable_original_PCC_absent'
        branches.append(dict(patient_id=patient,branch='M1',status=status))
        for name in m1:
            if status=='passed' and (root/name).exists():m1[name]+=frame(root/name).to_dict('records')
    table('READOUT_BRANCH_STATUS.tsv',branches)
    for name,records in m1.items():table('M1_'+name,records,columns=None if records else ['patient_id','status'])

def main():
    lock=verify_locks();plans=read(RUN/'locks/QUERY_LOCK.json')['cases'];(RUN/'datasets/statistics').mkdir(exist_ok=True)
    within=original_ranges(plans);matching_reports(plans);A,_,_,_=identification(plans);B,curves,pairedB,blocks=efficiency(plans,within);graphrows,inputrows,fourrows=structure(plans,blocks);readout_tables(plans)
    endpoints=[];pairs=[];secondary=[]
    if len(A):
        for patient,d in A.groupby('patient_id',sort=True):
            rows={r['method']:r for r in d.to_dict('records')};m,w=rows['M-ID'],rows['W'];good=m['status']=='complete' and w['status']=='complete'
            pairs.append(dict(patient_id=patient,status='complete' if good else 'NA_technical_failure',S_A_M=m['S_A'],S_A_W=w['S_A'],D_A=m['S_A']-w['S_A'] if good else np.nan,FPR_difference=m['false_structure_claim_rate']-w['false_structure_claim_rate'] if good else np.nan))
            for method in ['R-edge','L-edge']:
                rr=[v for key,v in rows.items() if key.startswith(method+'/')];common=len(rr)==5 and all(r['status']=='complete' and r['L_original_common_support'] for r in rr)
                secondary.append(dict(patient_id=patient,comparison='M-ID_minus_'+method,status='complete' if common and m['status']=='complete' else 'NA_not_original_common_support_or_technical',difference=m['S_A']-np.mean([r['S_A'] for r in rr]) if common and m['status']=='complete' else np.nan,seed_count=len(rr)))
        pp=table('PATIENT_A_ENDPOINTS.tsv',pairs)
        for name in ['D_A','FPR_difference']:endpoints.append(estimate(pp[name],pp.patient_id,name))
    else:
        table('PATIENT_A_ENDPOINTS.tsv',[],columns=['patient_id','D_A','FPR_difference']);endpoints += [estimate([],[],name) for name in ['D_A','FPR_difference']]
    endpoints.append(dict(endpoint='D_B_CT_primary',scope='co_primary',status='pending_verified_clinical_dictionary',n=0,estimate=None,lower=None,upper=None,confidence=.975,primary_family_size=2))
    endpoints.append(estimate(pairedB.D_B_T,pairedB.patient_id,'D_B_T_sensitivity',.975,'prespecified_T_sensitivity') if len(pairedB) else estimate([],[],'D_B_T_sensitivity',.975,'prespecified_T_sensitivity'))
    if len(pairedB):
        within=pairedB[pairedB.all_original_and_queries_within];endpoints.append(estimate(within.D_B_T,within.patient_id,'D_B_T_all_queries_in_range',.95,'descriptive_training_marginal_range_subset'))
    secondary=table('SAME_PERMISSION_PATIENT_COMPARISONS.tsv',secondary)
    if len(secondary):
        for name,d in secondary.groupby('comparison'):endpoints.append(estimate(d.difference,d.patient_id,name,.95,'secondary_common_original_support'))
    fd=pd.DataFrame(fourrows)
    if len(fd):
        for name in ['E_CC','E_CP','I_eta','I_risk_pp']:endpoints.append(estimate(fd[name],fd.patient_id,'four_'+name,.95,'secondary_T_sensitivity'))
    ip=pd.DataFrame(inputrows)
    if len(ip):
        pp=ip.pivot(index='patient_id',columns='operation_id',values='delta_eta').dropna();endpoints.append(estimate(pp.CP02_BC-pp.CP03_BC,pp.index,'C02_minus_C03_common_k_eta',.95,'secondary_T_sensitivity_input_count_transfer'))
        pp=ip.pivot(index='patient_id',columns='operation_id',values='delta_risk730_pp').dropna();endpoints.append(estimate(pp.CP02_BC-pp.CP03_BC,pp.index,'C02_minus_C03_common_k_risk_pp',.95,'secondary_T_sensitivity_input_count_transfer'))
    gg=pd.DataFrame(graphrows)
    if len(gg):
        for operation,d in gg.groupby('operation_id'):
            target=d[d.arm.eq('target')] if operation=='G_C02_BC_CP' else d
            for measurement in ['delta_eta','delta_risk730_pp']:
                endpoints.append(estimate(target[measurement],target.patient_id,operation+'_'+measurement,.95,'secondary_T_sensitivity_frozen_target_response'))
                if operation=='G_C02_BC_CP':
                    pp=d.pivot(index='patient_id',columns='arm',values=measurement)
                    if 'matched' in pp:
                        pp=pp.dropna();endpoints.append(estimate(pp.target-pp.matched,pp.index,operation+'_target_minus_anchor_'+measurement,.95,'secondary_T_sensitivity_original_matched_support'))
    table('ENDPOINT_ESTIMATES.tsv',endpoints)
    a=next(r for r in endpoints if r['endpoint']=='D_A');f=next(r for r in endpoints if r['endpoint']=='FPR_difference');t=next(r for r in endpoints if r['endpoint']=='D_B_T_sensitivity')
    claims=dict(at=now(),A_identification_advantage_supported=bool(a['n']>=20 and a['lower']>0 and f['upper']<=.05) if a['n'] else False,A_evidence='prespecified_noiseless_simulation_on_actual_graphs_not_biological_truth',B_CT_primary='pending_legal_age_sex_stage_mapping',B_T_sensitivity_positive=bool(t['n']>=20 and t['lower']>0) if t['n'] else False,primary_family_size=2,CT_and_OS_pending=True,T_never_promoted_to_CT=True,hospital_count=None,hospital_cluster_analysis='pending_verified_hospital_IDs',source_independence='user_reported_nonoverlap; operational_patient_IDs_not_cross_cohort_person_linkage_proof',raw_numeric_difference='retained_in_RAW32_reports_and_explicitly_admitted_by_user',risk_effect='frozen_model_computational_response_not_clinical_benefit',risk_probability_blocks_additive=False,new_global_or_survival_fits=0,new_states_for_M1_M2=0)
    hits=B[(B.status=='complete')&(B.hit==True)] if len(B) else pd.DataFrame()
    claims['fraction_selected_hit_states_outside_training_marginal_ranges']=float((~hits.selected_within.astype(bool)).mean()) if len(hits) else None
    if len(B):
        bb=B[B.status=='complete'];weight=np.where(bb.method.eq('M19'),1/3,1.);mass=bb.score.to_numpy(float)*weight;outside=~bb.selected_within.fillna(True).astype(bool).to_numpy()
        claims['method_weighted_success_score_mass_outside_training_ranges']=float(mass[outside].sum()/mass.sum()) if mass.sum()>0 else None
    claims['risk_response_scope']='extrapolative_computational_response' if len(hits) and (~hits.selected_within.astype(bool)).any() else 'conditional_frozen_model_response'
    js(OUT/'CLAIM_MATRIX.json',claims);js(OUT/'ANALYSIS_COMPLETE.json',dict(at=now(),passed=True,originals=len(plans),AB_applicable=sum(p['AB_applicable'] for p in plans),endpoints=endpoints,scope='all_estimable_admitted_A_and_T_branches; CT_OS_pending'))
    say('EXTERNAL_ANALYSIS_COMPLETE',originals=len(plans),AB=sum(p['AB_applicable'] for p in plans))
