"""Final current-scope acceptance: every registered branch, with scientific limits."""
from common4 import *
import py_compile
REQUIRED=['TABLE_BASED_MAPPING.tsv','TABLE_CONFLICTS.tsv','CT_STRUCTURAL_ETA.tsv','CT_FOUR_STATE.tsv','CT_M1_M2.tsv','ORIGINAL_PREDICTIONS_CT_TABLE.tsv','CT_RISK_BLOCKS.tsv','PATIENT_B_CT_TABLE.tsv','CT_INPUT_RANGE_SUMMARY.tsv','OS_COHORT_FLOW.tsv','OS_METRICS_O0.tsv','OS_SENSITIVITY_O1_O2_O3.tsv','OS_CALIBRATION_O0.tsv','OS_CENSOR_SUPPORT.tsv','OS_MODEL_PAIRS_O0.tsv']
def main():
    for name in ['Z0_ACCEPTANCE','ZERO_EDIT_ACCEPTANCE','CT_SHARED_INPUTS_COMPLETE','S_STRUCTURES_COMPLETE','OS_ALL_SCENARIOS_COMPLETE','INDEPENDENT_FORWARD_ACCEPTANCE','INDEPENDENT_STATISTICS_ACCEPTANCE','OS_SCENARIO_ROUTING_ACCEPTANCE']:assert read(RUN/'results'/(name+'.json'))['passed'],name
    assert read(RUN/'CLINICAL_OFFSET_INVARIANCE.json')['passed'];assert read(RUN/'TABLE_EVIDENCE_ADMISSION.json')['source_semantics_confirmed'] is False
    source=read(RUN/'SOURCE_HASHES.json')
    for row in source['files']:assert sha(row['path'])==row['sha256'],row['path']
    ids=read(RUN/'ANALYSIS_LOCK.json')['original_patient_ids'];mapping=frame(RUN/'TABLE_BASED_MAPPING.tsv');assert len(mapping)==len(set(ids))==300 and set(mapping.patient_id)==set(ids)
    four=frame(RUN/'CT_FOUR_STATE.tsv').set_index('patient_id');assert len(four)==243;coordcount=0;maxerror=0.;maxlocal=0.;recs=[]
    for pid in sorted(four.index):
        dest=RUN/'datasets/M1'/pid;assert read(dest/'COMPLETE.json')['passed'];coord=frame(dest/'COORDINATE_LEDGER.parquet');component=float(coord.I_component.sum());expected=float(four.loc[pid,'I_eta']);err=abs(component-expected);assert err<=1e-10;coordcount+=len(coord);maxerror=max(maxerror,err)
        local=frame(dest/'LOCAL_PRECURSOR_VALIDATION.tsv');assert local.max_error.max()<=1e-10;maxlocal=max(maxlocal,float(local.max_error.max()));lineage=frame(dest/'FEATURE_LINEAGE.parquet');assert not lineage.local_raw_gap.any();assert set(coord.model_identity)=={'CT/CLOSURE_FULL111/slot25'};assert set(coord.coordinate)==set(lineage.coordinate)
        saved=frame(dest/'RESPONSES.tsv').iloc[0];assert abs(saved.I_eta-expected)<=1e-10;recs.append(dict(patient_id=pid,coordinates=len(coord),ledger_error=err,local_max_error=float(local.max_error.max()),source_SM_unchanged=True))
    assert coordcount==243*32172
    endpoints=frame(RUN/'results/CT_ENDPOINT_ESTIMATES.tsv');assert endpoints.source_semantics_confirmed.eq(False).all()
    df=frame(RUN/'results/CT_C02_C03_SOURCE_RECEIVER.tsv');assert len(df)==260
    for operation,role in [('CP02_BC','source'),('CP02_BC','receiver'),('CP03_BC','source'),('CP03_BC','receiver')]:
        rows_=df[df.operation_id.eq(operation)&df.role.eq(role)];assert len(rows_)==65 and (rows_.count_change<0).all() if role=='source' else len(rows_)==65 and (rows_.count_change>0).all()
    original=frame(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv');risk=frame(RUN/'CT_RISK_BLOCKS.tsv');assert len(original)==600 and len(risk)==4866 and len(frame(RUN/'PATIENT_B_CT_TABLE.tsv'))==239
    assert frame(RUN/'OS_METRICS_O0.tsv').n.eq(295).all() and frame(RUN/'OS_METRICS_O0.tsv').events.eq(127).all();sens=frame(RUN/'OS_SENSITIVITY_O1_O2_O3.tsv');assert set(sens.scenario)=={'O1','O2','O3'} and sens.events.eq(127).all()
    call=read(RUN/'CALL_ACCOUNTING.json');assert call['attempts']['validation']==48 and call['attempts']['original_CT']==600 and call['attempts']['nonzero_CT']==4865
    for p in (RUN/'code').glob('*.py'):py_compile.compile(str(p),cfile=str(RUN/'cache'/(p.name+'c')),doraise=True)
    js(RUN/'locks/FINAL_IMPLEMENTATION_LOCK.json',dict(at=now(),base_analysis_lock_sha256=sha(RUN/'ANALYSIS_LOCK.json'),mapping_lock_sha256=sha(RUN/'MAPPING_LOCK.json'),code_sha256={p.name:sha(p) for p in sorted((RUN/'code').glob('*.py'))},source_semantics_confirmed=False,model_parameters_or_scientific_rules_changed=False,engineering_serialization_fix_log='logs/Z2_Z3_structure.log',fix='logical seed representation normalized to string for Parquet; seeds and sampling unchanged'))
    result=dict(at=now(),passed=True,EXT5_registered_computations_complete=True,technical_completion=True,technical_scope='all_registered_Z0_Z5_current_EXT5_computations',source_semantics_confirmed=False,all_cause_definition_confirmed=False,strict_EXT4_pending_unchanged=True,S=dict(status='completed',evidence_identity='clinical_offset_invariant',clinical_offset_invariance_verified=True,four_state_patients=243,M1_coordinate_rows=coordcount,M1_max_ledger_error=maxerror,local_precursor_max_error=maxlocal),B=dict(status='completed',evidence_identity='table_mapped_CT',primary=read(RUN/'results/B_PRIMARY_ESTIMATE.json'),two_endpoint_primary_family_maintained=True),O=dict(status='completed',evidence_identity='table_recorded_survival',groups=16,O0_n=295,O1_n=297,recorded_events=127,full_all_cause_OS_confirmation_claimed=False),scientific_support_separate_from_technical_completion=True,call_accounting=call,original_embedding_numeric_threshold_passed=False,user_numeric_exception_admitted=True,new_WSI_or_graph_or_fit=0,manuscript_changes=0,findings_maintenance='authorized_after_this_acceptance',out_of_scope_dependencies=['confirmed clinical semantics','real hospital IDs','physician review'])
    js(RUN/'results/CT_M1_COORDINATE_READBACK_ACCEPTANCE.json',dict(at=now(),passed=True,patients=recs,coordinates=coordcount,max_ledger_error=maxerror))
    js(RUN/'VALIDATION_COMPLETE.json',result);stage('Z5','all_registered_EXT5_computations_independently_accepted',EXT5_registered_computations_complete=True,source_semantics_confirmed=False,technical_completion=True,scientific_support_is_separate=True)
    return result
