"""Z0 source audit and transparent table-convention admission, never confirmation."""
from common4 import *
import shutil,runpy,csv
def truth(v):return str(v).lower() in ['true','1']
def main():
    assert not (RUN/'ANALYSIS_LOCK.json').exists()
    index=read(PLAN/'SOURCE_INDEX.json');source=[]
    for row in index['source_files']:
        assert sha(row['path'])==row['sha256'],row['path'];source.append(dict(row,authorized_post_acceptance_findings_maintenance=row['role'].startswith('findings_')))
    inherited=read(EXT4/'SOURCE_HASHES.json')
    for row in inherited['files']:
        assert sha(row['path'])==row['sha256'];source.append(dict(row,authorized_post_acceptance_findings_maintenance=False))
    for p in sorted(PLAN.rglob('*')):
        if p.is_file():source.append(dict(path=str(p),sha256=sha(p),role='EXT5_plan',authorized_post_acceptance_findings_maintenance=False))
    js(RUN/'SOURCE_HASHES.json',dict(at=now(),files=source,old_results_models_protocols_read_only=True))
    target=RUN/'datasets/table_recomputed';target.mkdir()
    ns=runpy.run_path(str(PLAN/'code/prepare_table_evidence.py'));ns['main'].__globals__['ROOT']=target;ns['main']()
    assert sha(target/'TABLE_BASED_MAPPING.tsv')==sha(RUN/'TABLE_BASED_MAPPING.tsv')==read(RUN/'PLAN_CONFIG.json')['table_mapping']['mapping_sha256']
    assert sha(target/'TABLE_CONFLICTS.tsv')==sha(RUN/'TABLE_CONFLICTS.tsv')
    mapping=rows(RUN/'TABLE_BASED_MAPPING.tsv');old={r['patient_id']:r for r in rows(EXT4/'CLINICAL_MAPPING_VALIDATED.tsv')};ids=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['original_patient_ids']
    assert len(ids)==len(set(ids))==len(mapping)==300 and [m['patient_id'] for m in mapping]==ids
    validated=[];serial=[];scenarios=read(RUN/'PLAN_CONFIG.json')['branches']['O']['scenarios']
    for m in mapping:
        assert truth(m['CT_M0_eligible']) and not truth(m['source_semantics_confirmed']) and not truth(m['all_cause_definition_confirmed'])
        for k in ['source_row','raw_age','raw_sex','raw_stage','raw_event','raw_time','raw_capped36']:assert str(m[k])==str(old[m['patient_id']][k]),(m['patient_id'],k)
        validated.append(dict(m,age_years=m['age_years_under_convention'],male_known_mapping=m['male_under_header'],stage=m['stage_recorded_major'],CT_status='admitted_table_mapping',OS_status='scenario_specific_recorded_endpoint'))
        serial.append(dict(patient_id=m['patient_id'],source_row=m['source_row'],XML_raw=m['raw_death_last_followup'],EXT4_openpyxl_value=old[m['patient_id']]['raw_death_last_followup'],interpretation='same_source_cell_different_serialization_not_a_clinical_correction'))
    for name,scenario in scenarios.items():
        m=[r for r in mapping if truth(r[scenario['eligible_column']])];assert len(m)==scenario['n'];assert sum(int(r['OS_event_recorded']) for r in m)==127
        for r in m:assert float(r[scenario['time_column']])==(float(r['raw_time'])+scenario['month_shift'])*30.4375
    excluded=[m for m in mapping if not truth(m['O0_main_eligible'])];assert len(excluded)==5 and all(int(m['OS_event_recorded'])==0 for m in excluded)
    assert sum(truth(m['stage_conflict']) for m in mapping)==3 and not any(truth(m['major_stage_conflict']) for m in mapping)
    table(RUN/'CLINICAL_MAPPING_VALIDATED.tsv',validated);table(RUN/'results/SOURCE_CELL_SERIALIZATION_CHECK.tsv',serial)
    events=[json.loads(x) for x in (EXT4/'logs/FORWARD_EVENTS.jsonl').read_text().splitlines()];assert sum(e['kind']=='attempt' for e in events)==16 and all(e['category']=='validation' for e in events)
    js(RUN/'locks/INHERITED_FORWARD_EVENTS.json',dict(parent_run=str(EXT4),sha256=sha(EXT4/'logs/FORWARD_EVENTS.jsonl'),events=events))
    js(RUN/'BUDGET_INHERITANCE.json',dict(at=now(),parent_run=str(EXT4),validation_inherited=16,validation_cumulative_cap=48,new_validation_cap=32,allocation=dict(clinical_probe=12,zero_edit=6,independent=14),original_CT_cap=600,nonzero_CT_logical_cap=4866,new_nonzero_unique_input_cap=4865,retry_cap=48,max_retry_per_state=1))
    ct=dict(status='admitted_table_mapping',eligible=True,patients_admitted=ids,evidence_identity='table_mapped_CT')
    admission=dict(at=now(),source_semantics_confirmed=False,all_cause_definition_confirmed=False,clinical_unit_or_origin_provider_confirmed=False,CT=ct,S=dict(status='admitted_clinical_offset_invariant_pending_Z1_check',evidence_identity='clinical_offset_invariant'),B=ct,O=dict(status='admitted_recorded_endpoint_convention',evidence_identity='table_recorded_survival',scenarios=scenarios),unknown_metadata=read(RUN/'PLAN_CONFIG.json')['table_mapping']['unknown_definitions'],legacy_pending_not_rewritten=True,unknowns_do_not_block_EXT5=True)
    js(RUN/'TABLE_EVIDENCE_ADMISSION.json',admission);js(RUN/'BRANCH_ADMISSION.json',admission)
    mappinglock=dict(at=now(),mapping_sha256=sha(RUN/'TABLE_BASED_MAPPING.tsv'),derived_mapping_sha256=sha(RUN/'CLINICAL_MAPPING_VALIDATED.tsv'),source_workbook_sha256=read(RUN/'PLAN_CONFIG.json')['table_mapping']['source_workbook_sha256'],table_convention=read(RUN/'PLAN_CONFIG.json')['table_mapping'],branches=dict(CT=ct),parent_EXT4_lock_sha256=sha(EXT4/'CT_OS_ANALYSIS_LOCK.json'),source_semantics_confirmed=False)
    for p in [RUN/'MAPPING_LOCK.json',RUN/'locks/MAPPING_LOCK.json']:js(p,mappinglock);p.chmod(0o444)
    plans=read(SOURCE/'locks/QUERY_LOCK.json')['cases'];manifest=rows(RUN/'CT_STATE_REUSE_MANIFEST.tsv');sentinels=[x['patient_id'] for x in read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['independent_saved_replay_sentinels']]
    tissue={q['state_id'] for p in plans for q in p['tissue_aliases'] if q['state_id']!='original'};edge={q['state_id'] for p in plans for q in p['edge_queries'] if q.get('state_id')}
    pairs=[]
    for category,valid,rep in [('FULL_tissue',tissue,'CLOSURE_FULL111'),('FULL_relation',edge,'CLOSURE_FULL111'),('EXT16_C02_input',None,'EXT16')]:
        candidates=[r for r in manifest if r['model_identity']=='CT/'+rep+'/slot25' and ((r['state_id'] in valid) if valid is not None else r['kind']=='input_transfer' and r['state_id'].endswith('CP02_BC'))]
        candidate=sorted(candidates,key=lambda r:(r['patient_id'] not in sentinels,r['input_hash'],r['patient_id']))[0]
        original=next(r for r in manifest if r['kind']=='original' and r['patient_id']==candidate['patient_id'] and r['model_identity']==candidate['model_identity'])
        pairs.append(dict(category=category,before=original,after=candidate))
    js(RUN/'locks/PROBE_INPUT_LOCK.json',dict(at=now(),pairs=pairs,clinical_probes=[dict(age=40.,male=0,stage='I'),dict(age=75.,male=1,stage='III')],engineering_values_not_patient_facts=True,chosen_before_new_effects=True))
    lock=dict(at=now(),config=read(RUN/'PLAN_CONFIG.json'),mapping_lock_sha256=sha(RUN/'MAPPING_LOCK.json'),query_lock_sha256=sha(SOURCE/'locks/QUERY_LOCK.json'),original_patient_ids=ids,source_hashes_sha256=sha(RUN/'SOURCE_HASHES.json'),probe_lock_sha256=sha(RUN/'locks/PROBE_INPUT_LOCK.json'),budget_sha256=sha(RUN/'BUDGET_INHERITANCE.json'),core_code_sha256={p.name:sha(p) for p in sorted((RUN/'code').glob('*.py'))},source_semantics_confirmed=False,all_cause_definition_confirmed=False,science_identity='transparent_EXT5_table_convention_addendum',new_scientific_calls_at_lock=0)
    js(RUN/'ANALYSIS_LOCK.json',lock);(RUN/'ANALYSIS_LOCK.json').chmod(0o444)
    js(RUN/'results/Z0_ACCEPTANCE.json',dict(at=now(),passed=True,mapping_recomputed_byte_exact=True,CT_patients=300,O0_n=295,O1_n=297,all_scenarios_recorded_events=127,O0_exclusions_recorded_alive=5,stage_subtype_conflicts=3,major_stage_conflicts=0,source_semantics_confirmed=False,new_scientific_calls=0))
    stage('Z0','table_convention_admitted_and_locked',CT_patients=300,O0_n=295,O1_n=297,source_semantics_confirmed=False)
if __name__=='__main__':main()
