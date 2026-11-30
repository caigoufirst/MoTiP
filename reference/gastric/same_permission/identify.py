"""R3: locked noiseless responses, unchanged blind V1.21 decoder, all prefixes."""
from core import *
from recover_only import recover
from oracle_interface import responses,score_answers

def main():
    check_locks('R3');assert read(OUT/'R2_COMPLETE.json')['passed']
    teachers=table(RUN/'protocol/TEACHERS.tsv',keep_default_na=False);coeff=teachers[['bA','bL','bT']].to_numpy(float);families=teachers.family.to_numpy(str)
    assert len(teachers)==15 and set(families)==set(FAMILIES)
    scales=np.array([x['scale'] for x in read(OUT/'REUSED_FACTOR_SCALE_LOCK.json')['factors']])
    reused=table(OUT/'REUSED_FACTORS.tsv');new=table(OUT/'NEW_FACTORS.tsv')
    detailed=[];summaries=[];solvers=[];aliases=[];factor_responses=[];calls=0;new_response_states=0
    for p in read(OUT/'QUERY_LOCK.json')['cases']:
        patient=p['patient_id'];of=reused[reused.patient_id.eq(patient)].set_index('mask_id');nf=new[new.patient_id.eq(patient)].set_index('mask_id')
        baseline=of.loc['baseline',['A','L','T']].to_numpy(float)
        assert np.allclose(nf.loc['baseline',['A','L','T']].to_numpy(float),baseline,rtol=1e-12,atol=1e-10)
        factors={};kinds={}
        for arm in p['arms']:
            for q in arm['queries']:
                mid=q.get('mask_id')
                if mid and mid not in factors:
                    source=nf if mid in nf.index else of;factors[mid]=source.loc[mid,['A','L','T']].to_numpy(float)
                    kinds[mid]='new_relation' if mid in nf.index else 'historical_reuse'
        for mid,value in factors.items():
            delta=(value-baseline)/scales;yy=responses(delta.reshape(1,3),coeff)[0]
            if kinds[mid]=='new_relation':new_response_states+=1
            for j,t in enumerate(teachers.itertuples()):
                factor_responses.append(dict(patient_id=patient,mask_id=mid,state_origin=kinds[mid],teacher_id=t.teacher_id,family=t.family,
                    A=value[0],L=value[1],T=value[2],delta_zA=delta[0],delta_zL=delta[1],delta_zT=delta[2],delta_g=yy[j],
                    evidence_kind='prespecified_noiseless_simulation_not_OS_risk_or_biological_truth'))
        for arm in p['arms']:
            method=arm['method'];seed=arm['seed'];X=[];ids=[];seen=set();invalid=False;duplicates=0;zero_states=0
            for q in arm['queries']:
                slot=q['slot'];mid=q.get('mask_id');duplicate=bool(mid and mid in seen);used=False;iszero=False
                if duplicate:duplicates+=1
                if mid and mid not in seen:
                    seen.add(mid);delta=(factors[mid]-baseline)/scales;iszero=not np.any(delta!=0)
                    if iszero:zero_states+=1
                    else:X.append(delta);ids.append(mid);used=True
                if method=='L-edge' and q['status'] in ['no_caliper_matched_alternative','mandatory_original_metadata_missing']:invalid=True
                aliases.append(dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,slot=slot,mask_id=mid,status=q['status'],
                    duplicate_physical_state=duplicate,exact_baseline_factor_state=iszero,used_unique_nonbaseline_state=used,prefix_design_support=not invalid,
                    physical_edge_id=q.get('edge_id'),target_edge_id=q.get('target_edge_id')))
                xx=np.array(X,float).reshape(-1,3);yy=responses(xx,coeff)
                folder=RUN/'datasets/identification'/patient;folder.mkdir(exist_ok=True)
                filename=f'{method}_{seed}_prefix{slot}.npz'
                if not invalid:
                    rec=recover(xx,yy);calls+=1;scored=score_answers(rec['answers'],coeff,families);score=scored['score_all_factors']
                    coverage=bool(rec['identifiable'][2]);condition_accuracy=float(score[2]) if coverage else np.nan
                    np.savez_compressed(folder/filename,X=xx,y=yy,beta=rec['beta'],answers=rec['answers'],singular_values=rec['singular_values'],
                        coordinate_residuals=rec['coordinate_projection_residuals'],identifiable=rec['identifiable'],state_ids=np.array(ids,str))
                    solvers.append(dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,prefix=slot,design_supported=True,
                        rank=rec['rank'],singular_values_json=json.dumps(rec['singular_values'].tolist()),condition_number=rec['condition_number'],
                        retained_spectrum_condition_number=rec['retained_spectrum_condition_number'],coordinate_residuals_json=json.dumps(rec['coordinate_projection_residuals'].tolist()),
                        A_identifiable=bool(rec['identifiable'][0]),L_identifiable=bool(rec['identifiable'][1]),T_identifiable=coverage,
                        actual_unique_nonbaseline_information_states=len(ids),duplicate_queries=duplicates,baseline_queries=zero_states,
                        residual_max=float(rec['residual_norm'].max(initial=0)),npz=str((folder/filename).relative_to(RUN))))
                    row=dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,prefix=slot,design_supported=True,
                        S_A=float(score[2]),structure_answer_coverage=float(coverage),structure_conditional_accuracy=condition_accuracy,
                        false_structure_claim_rate=scored['false_structure_claim_rate'],A_correctness=float(score[0]),L_correctness=float(score[1]),T_correctness=float(score[2]),
                        **{'T_accuracy_'+f:float(scored['family_correctness'][f][2]) for f in FAMILIES})
                    for j,t in enumerate(teachers.itertuples()):
                        for k,factor in enumerate(['A','L','T']):
                            ans=rec['answers'][k,j];truth=int(np.sign(coeff[j,k]));detailed.append(dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,prefix=slot,
                                teacher_id=t.teacher_id,family=t.family,factor=factor,known_simulation_truth=truth,answer=ans,correct=bool(ans==truth),
                                identifiable=bool(rec['identifiable'][k]),estimated_coefficient=float(rec['beta'][k,j]),true_coefficient=float(.01*coeff[j,k]),
                                failure_reason='' if rec['identifiable'][k] else 'coordinate_not_in_actual_query_rowspace'))
                else:
                    np.savez_compressed(folder/filename,X=xx,y=yy,state_ids=np.array(ids,str))
                    solvers.append(dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,prefix=slot,design_supported=False,
                        actual_unique_nonbaseline_information_states=len(ids),duplicate_queries=duplicates,baseline_queries=zero_states,npz=str((folder/filename).relative_to(RUN))))
                    row=dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,prefix=slot,design_supported=False,
                        **{c:np.nan for c in ['S_A','structure_answer_coverage','structure_conditional_accuracy','false_structure_claim_rate','A_correctness','L_correctness','T_correctness']},
                        **{'T_accuracy_'+f:np.nan for f in FAMILIES})
                    for j,t in enumerate(teachers.itertuples()):
                        for factor in ['A','L','T']:detailed.append(dict(patient_id=patient,source_id=p['source_id'],method=method,seed=seed,prefix=slot,
                            teacher_id=t.teacher_id,family=t.family,factor=factor,answer=np.nan,correct=np.nan,identifiable=np.nan,failure_reason='L_design_support_failure_NA_not_zero_response'))
                summaries.append(row)
            if method in ['M-ID','W-ID']:
                saved=table(OUT/'REUSED_IDENTIFICATION_PATIENTS.tsv');z=saved[saved.patient_id.eq(patient)&saved.method.eq(method)].iloc[0]
                for col in ['S_A','false_structure_claim_rate','structure_answer_coverage','A_correctness','L_correctness','T_correctness']:assert row[col]==z[col],(patient,method,col)
        log('R3_PATIENT_COMPLETE',patient=patient)
    save('FACTOR_RESPONSES.parquet',factor_responses);save('IDENTIFICATION_RESULTS.parquet',detailed)
    save('PATIENT_SEED_SUMMARY.tsv',summaries);save('IDENTIFICATION_SOLVERS.tsv',solvers);save('LOGICAL_QUERY_ALIASES.tsv',aliases)
    # Contract fixtures only use locked matrices and synthetic zero rows; no new physical state.
    zero=recover(np.zeros((0,3)),np.zeros((0,15)));assert not np.any(zero['identifiable']) and np.isnan(zero['answers']).all()
    toy=np.diag([1.,2.,3.]);a=recover(toy,responses(toy,coeff));assert np.array_equal(a['answers'],np.sign(coeff).T)
    js(OUT/'ORACLE_INTERFACE_AUDIT.json',dict(at=now(),passed=True,decoder_inputs_only=['X','numeric_y'],
        decoder_sha256=sha(RUN/'code/recover_only.py'),decoder_exact_historical_copy=sha(RUN/'code/recover_only.py')==sha(RUN/'code_provenance/v121/recover_only.py'),
        teacher_metadata_passed_to_decoder=False,zero_rows_unidentifiable=True,full_rank_fixture_exact=True,contract_fixture_states=0))
    js(OUT/'R3_COMPLETE.json',dict(at=now(),passed=True,blind_SVD_recovery_calls=calls,contract_fixture_recovery_calls=2,
        simulation_response_new_unique_states=new_response_states,new_state_rule_responses=new_response_states*15,answer_rows=len(detailed),
        original_M_W_final_scores_exact=True,query_prefixes=[1,2,3,4,5],new_survival_forwards=0,new_training=0,new_auxiliary_predictor_fits=0))
    record_reads('R3');log('R3_COMPLETE',solver_calls=calls,answer_rows=len(detailed))

if __name__=='__main__':main()

