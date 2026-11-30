"""Create a versioned successor; no overwrite of old locks or budget reset.

This entrypoint accepts documented source facts, not engineering assumptions.
It is deliberately stdlib-only so validation precedes any model import.
"""
import argparse,csv,json,pathlib,hashlib,shutil,datetime,subprocess,os,sys
PARENT=pathlib.Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(pathlib.Path(p).read_text())
def write(p,x):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mapping',required=True);parser.add_argument('--evidence',required=True);parser.add_argument('--output-dir',required=True);parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    out=pathlib.Path(a.output_dir).resolve();assert out.parent==PARENT.parent and not out.exists(),'new sibling run directory required'
    evidence=load(a.evidence);assert evidence['status']=='source_confirmed'
    documents=evidence['source_documents'];assert documents
    for d in documents:assert digest(d['path'])==d['sha256']
    with open(a.mapping) as f:incoming=list(csv.DictReader(f,delimiter='\t'))
    with (PARENT/'CLINICAL_MAPPING_VALIDATED.tsv').open() as f:previous=list(csv.DictReader(f,delimiter='\t'))
    previous={r['patient_id']:r for r in previous};assert len(incoming)==len(previous)==300 and {r['patient_id'] for r in incoming}==set(previous)
    immutable=['source_sheet','source_row','raw_age','raw_sex','male_known_mapping','raw_stage','raw_event','raw_time','raw_capped36','raw_death_last_followup']
    for r in incoming:
        for key in immutable:assert r.get(key)==previous[r['patient_id']].get(key),(r['patient_id'],key,'source literals changed')
    clinical=[r['patient_id'] for r in incoming if r['CT_status']=='admitted'];osids=[r['patient_id'] for r in incoming if r['OS_status']=='admitted'];assert clinical or osids,'no source-admitted branch'
    if clinical:
        for k in ['age_unit','age_timepoint','stage_system','stage_edition','stage_attribute','stage_mapping']:assert evidence['CT'][k]
        for r in incoming:
            if r['patient_id'] not in clinical:continue
            if r['age_years'] in ['','NA']:assert r.get('age_is_true_missing') in ['true','True','1']
            else:assert 0<=float(r['age_years'])<=130
            assert r['stage'] in ['I','II','III','IV','unknown'] and r['male_known_mapping'] in ['0','1']
            assert r['mapping_version']!=previous[r['patient_id']]['mapping_version']
    if osids:
        for k in ['event_definition','event_pairing','time_unit','origin','censoring_rule','followup_scope']:assert evidence['OS'][k]
        assert evidence['OS']['followup_scope'] in ['full_followup','36_month_administrative_truncation']
        for r in incoming:
            if r['patient_id'] in osids:assert float(r['time_days'])>0 and r['event'] in ['0','1'] and r['origin'] and r['censoring_rule']
    out.mkdir();at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    for name in ['code','protocol','vendor_reference','reference_wheels']:
        shutil.copytree(PARENT/name,out/name,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['results','logs','locks','datasets','figures','checkpoints','cache']:(out/name).mkdir()
    for name in ['SOURCE_HASHES.json','CT_STATE_REUSE_MANIFEST.tsv','CLINICAL_SOURCE_MAP.tsv']:shutil.copy2(PARENT/name,out/name)
    receipts=['Y0_ACCEPTANCE','Y1_FORWARD_ACCEPTANCE','OS_STATISTICAL_UNIT_ACCEPTANCE','CT_AGGREGATION_UNIT_ACCEPTANCE','CT_MECHANISM_ADAPTER_ACCEPTANCE','CT_LEDGER_RANGE_ACCEPTANCE','CLINICAL_RANGE_PROVENANCE','ISOLATED_REFERENCE_LIBRARY','RUNTIME_VERSIONS']
    for name in receipts:shutil.copy2(PARENT/'results'/(name+'.json'),out/'results'/(name+'.json'))
    shutil.copy2(a.mapping,out/'CLINICAL_MAPPING_VALIDATED.tsv');shutil.copy2(a.evidence,out/'SOURCE_CONFIRMED_SEMANTICS.json')
    events=[]
    if (PARENT/'locks/INHERITED_FORWARD_EVENTS.json').exists():events+=load(PARENT/'locks/INHERITED_FORWARD_EVENTS.json')['events']
    if (PARENT/'logs/FORWARD_EVENTS.jsonl').exists():events += [json.loads(line) for line in (PARENT/'logs/FORWARD_EVENTS.jsonl').read_text().splitlines()]
    assert not any(e['kind']=='attempt' and e['category'] in ['original_CT','nonzero_CT','retry'] for e in events),'successor from partially executed science requires prediction reuse audit; no automatic budget reset'
    write(out/'locks/INHERITED_FORWARD_EVENTS.json',dict(parent_run=str(PARENT),events=events,budget_scope='entire_EXT4_continuation'))
    admission=dict(at=at,version='source_confirmed_successor',CT=dict(status='admitted' if clinical else 'pending_source_semantics',patients_admitted=clinical),OS=dict(status='admitted' if osids else 'pending_source_semantics',patients_admitted=osids,followup_scope=evidence.get('OS',{}).get('followup_scope')),source_evidence_sha256=digest(a.evidence),no_patient_or_query_reselection=True)
    write(out/'BRANCH_ADMISSION.json',admission);write(out/'locks/MAPPING_LOCK.json',dict(at=at,version='source_confirmed_successor',mapping_sha256=digest(out/'CLINICAL_MAPPING_VALIDATED.tsv'),admission_sha256=digest(out/'BRANCH_ADMISSION.json'),branches={k:admission[k] for k in ['CT','OS']},parent_mapping_lock=dict(path=str(PARENT/'locks/MAPPING_LOCK.json'),sha256=digest(PARENT/'locks/MAPPING_LOCK.json'))))
    write(out/'PARENT_RUN.json',dict(at=at,path=str(PARENT),analysis_lock_sha256=digest(PARENT/'CT_OS_ANALYSIS_LOCK.json'),confirmed_source_evidence_sha256=digest(a.evidence),inherited_validation_calls=sum(e['kind']=='attempt' and e['category']=='validation' for e in events)))
    write(out/'BRANCH_STATUS.json',dict(at=at,stages={'Y0':dict(status='inherited_all_saved_assets_verified',receipt='results/Y0_ACCEPTANCE.json')}))
    code="import sys\nsys.path.insert(0,"+repr(str(out/'code'))+")\nfrom pipeline4 import main\nmain()\n"
    (out/'RUN_SUCCESSOR.py').write_text(code)
    print(str(out),flush=True)
    if a.execute:
        launcher='/data/yixuandai/project/routes/contextmotifsurv_v1_6/scripts/run_python_v16_3p.sh'
        with (out/'logs/pipeline.log').open('w') as log:subprocess.run(['bash',launcher],input=code,text=True,stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,V16_CPU_AFFINITY='19'))
if __name__=='__main__':main()
