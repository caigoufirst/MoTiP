"""Y0: bind saved states, verify reused inputs, audit literal clinical evidence."""
from common4 import *
import shutil,concurrent.futures as cf,zipfile

def setup():
    for name in ['MODELS.tsv','PORTABLE_DICTIONARY.json','GRAPH_VALIDATION_CONFIG.json','FAMILY_DICTIONARY.tsv','ROOT_GROUPS.json']:
        shutil.copy2(EXT/'protocol'/name,RUN/'protocol'/name)
    for p in PLAN.iterdir():
        if p.is_file():shutil.copy2(p,RUN/'protocol'/p.name)
    js(RUN/'locks/RESOURCE_LOCK.json',dict(at=now(),initial_workers=4,maximum_workers=48,numeric_threads=1,GPU_workers=0,WSI_reads=0,new_graphs=0,new_masks=0,new_encodings=0,new_predictor_fits=0,validation_forward_cap=48,retry_cap=48,retry_per_state=1))

def clinical():
    import openpyxl
    book=Path('/data/yixuandai/dyx/2875胃癌-2023年1月10日-排序后 - 编辑.xlsx')
    assert sha(book)=='e9f4e6510cbb3b63a2febaf630f5a0c86cfad1b656d48264ef859e8ea91a155b'
    w=openpyxl.load_workbook(book,read_only=True,data_only=True)
    def norm(v):return str(int(v)) if isinstance(v,(int,float)) and math.isfinite(v) and int(v)==v else str(v or '').strip().upper()
    selected=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['original_patient_ids'];data={};sheet2={}
    for sheet,dest in [('Sheet1',data),('Sheet2',sheet2)]:
        it=w[sheet].iter_rows(values_only=True);header=list(next(it))
        for rn,values in enumerate(it,2):
            pid=norm(values[0])
            if pid not in selected:continue
            assert pid not in dest,('duplicate selected operational key',sheet,pid)
            dest[pid]=dict(source_row=rn,**dict(zip(header,values)))
    assert set(data)==set(selected)
    output=[];evidence=[]
    for pid in selected:
        d=data[pid];s=sheet2.get(pid,{})
        output.append(dict(patient_id=pid,source_sheet='Sheet1',source_row=d['source_row'],raw_age=d.get('age'),raw_sex=d.get('Sex (1=M. 2=F)'),male_known_mapping=1 if d.get('Sex (1=M. 2=F)')==1 else 0 if d.get('Sex (1=M. 2=F)')==2 else None,raw_stage=d.get('tumor stage'),raw_event=d.get('Follow-up Status  (1=dead, 0=alive)'),raw_time=d.get('Follow-up time'),raw_capped36=d.get('Survival time end 36months'),raw_death_last_followup=d.get('Time of Death （Last follow-up)'),Sheet2_row=s.get('source_row'),CT_status='pending_verified_age_and_stage_semantics',OS_status='pending_verified_endpoint_time_semantics',age_years=None,stage=None,time_days=None,event=None,mapping_version='v1_table_literals_only'))
        # Retain source metadata evidence; never infer units from magnitude or T/N.
        for field in ['临床诊断','病理诊断','检查所见']:
            text=str(d.get(field) or '')
            if text:evidence.append(dict(patient_id=pid,source_row=d['source_row'],field=field,text=text))
    table(RUN/'CLINICAL_MAPPING_VALIDATED.tsv',output)
    table(RUN/'datasets/SELECTED_SOURCE_TEXT.tsv',evidence,columns=['patient_id','source_row','field','text'])
    meanings=[dict(field='sex',source='Sheet1 header: Sex (1=M. 2=F)',status='coding_verified',mapping='1->male=1; 2->male=0',source_sha256=sha(book)),dict(field='age',source='Sheet1 age; no units or measurement origin in header/comments',status='semantic_unverified',required='unit and measurement time'),dict(field='stage',source='Sheet1 tumor stage; Sheet2 has three conflicting stage values',status='semantic_unverified',required='system edition c/p/yp and source precedence'),dict(field='OS_event',source='Follow-up Status (1=dead,0=alive)',status='coding_known_endpoint_unverified',required='all-cause event and valid pairing'),dict(field='OS_time',source='Follow-up time',status='semantic_unverified',required='unit origin censoring rule'),dict(field='36_month',source='Survival time end 36months',status='conditional_unused',required='paired truncated event only if this time is used'),dict(field='patient_ID',source='Sheet1 ID exact locked mapping',status='operational_key_preserved_no_detected_duplicates',required='patient identity semantic confirmation; no reselecting'),dict(field='hospital',source='no explicit hospital ID',status='pending_nonblocking_patient_analysis',required='true hospital IDs')]
    table(RUN/'CLINICAL_SOURCE_MAP.tsv',meanings)
    admission=dict(at=now(),version='v1',source_sha256=sha(book),basis='literal workbook plus available metadata; engineering delegation is not factual confirmation',latest_user_instruction='我有的信息只有表格里的，你就按表格里的做，具体细节自己决定',no_further_dictionary_requests=True,CT=dict(status='pending_source_semantics',patients_admitted=[],missing=['age unit/time','stage system/edition/c-p-yp mapping']),OS=dict(status='pending_source_semantics',patients_admitted=[],missing=['all-cause event and pair','full follow-up unit/origin/censoring']),hospital=dict(status='pending_not_block_patient_analysis'),patient_ID='locked operational keys retained; no detected duplicate selected keys')
    js(RUN/'BRANCH_ADMISSION.json',admission)
    js(RUN/'locks/MAPPING_LOCK.json',dict(at=now(),version='v1_table_literals_only',mapping_sha256=sha(RUN/'CLINICAL_MAPPING_VALIDATED.tsv'),admission_sha256=sha(RUN/'BRANCH_ADMISSION.json'),branches={'CT':admission['CT'],'OS':admission['OS']},no_unverified_time_event_pairs_constructed=True,source_corrections_require_new_version=True))

def main():
    setup()
    from frozen_api import feature_hash,CODE_RECEIPTS
    references=read(PLAN/'READ_ONLY_SOURCE_INDEX.json');checks=[]
    for path,r in references.items():
        assert sha(path)==r['sha256'],('source index identity changed',path);checks.append(dict(path=path,sha256=r['sha256'],role='read_only_source_index'))
    old=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json');query=read(SOURCE/'locks/QUERY_LOCK.json');assert sha(SOURCE/'locks/QUERY_LOCK.json')==old['query_sha256']
    assert len(old['original_patient_ids'])==len(set(old['original_patient_ids']))==300
    # Only frozen parameter/dependency files; no WSI or UNI checkpoint scans.
    for path,digest in old['dependency_closure'].items():
        assert sha(path)==digest,('frozen dependency changed',path);checks.append(dict(path=path,sha256=digest,role='inherited_frozen_dependency'))
    checks += [dict(path=str(p),sha256=sha(p),role='frozen_adapter_source') for p in [EXT/'code'/n for n in CODE_RECEIPTS]]
    clinical()
    risk=frame(EXT/'results/RISK_BLOCKS.tsv');assert len(risk)==4736
    pairs=frame(EXT/'results/C02_C03_INPUT_RESPONSES.tsv');assert len(pairs)==130
    wanted={(r.patient_id,r.mask_id if hasattr(r,'mask_id') else r.state_id):r.model_identity for r in risk.itertuples()}
    # Keep all source risk rows, including states that may serve more than one head.
    bystate=collections.defaultdict(list)
    sidcol='mask_id' if 'mask_id' in risk else 'state_id'
    for row in risk.to_dict('records'):bystate[row[sidcol]].append(row['model_identity'])
    jobs=[]
    for case in query['cases']:
        pid=case['patient_id'];folder=EXT/'datasets/originals'/pid/'original';meta=read(EXT/'datasets/inputs'/pid/'explicit_manifest.json');pixels=int(meta['physical_support']['support_pixels'])
        jobs.append(dict(patient_id=pid,state_id='original',kind='original',folder=str(folder),expected_input_hash=case['original_input_hash'],expected_feature_sha256=None,total_support_pixels=pixels,models=['CT/CLOSURE_FULL111/slot25','CT/EXT16/slot25']))
        for mask in {m['mask_id']:m for m in case['masks']}.values():
            sid=mask['mask_id'];folder=EXT/'datasets/states'/sid;done=read(folder/'COMPLETE.json');assert done['passed'] and done['mask']==mask
            jobs.append(dict(patient_id=pid,state_id=sid,kind='physical_graph' if sid in bystate else 'A_only_control',folder=str(folder),expected_input_hash=done['input_hash'],expected_feature_sha256=done['sha256']['features.pkl.gz'],total_support_pixels=pixels,models=[x.replace('T/','CT/',1) for x in bystate.get(sid,[])]))
        if case['C02_C03_pair']['applicable']:
            for op in case['C02_C03_pair']['operations']:
                oid=op['operation_id'];folder=EXT/'datasets/input_pairs'/pid/oid;done=read(folder/'COMPLETE.json')
                jobs.append(dict(patient_id=pid,state_id=pid+'_'+oid,kind='input_transfer',folder=str(folder),expected_input_hash=done['input_hash'],expected_feature_sha256=None,total_support_pixels=pixels,models=['CT/EXT16/slot25']))
    assert sum(j['kind'] in ['physical_graph','A_only_control'] for j in jobs)==10057
    def inspect(job):
        p=Path(job['folder'])/'features.pkl.gz';x=dict(job)
        try:
            digest=sha(p);assert not job['expected_feature_sha256'] or digest==job['expected_feature_sha256']
            f=load(p);ih=feature_hash(f);assert ih==job['expected_input_hash'];x.update(status='verified',features_path=str(p),feature_file_sha256=digest,input_hash=ih,feature_keys=sorted(f),read_only_reuse=True)
        except Exception as e:x.update(status='pending_missing_or_corrupt_saved_input',features_path=str(p),error=repr(e))
        return x
    inspected=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for x in pool.map(inspect,jobs):
            inspected.append(x)
            if len(inspected)%200==0:js(RUN/'checkpoints/Y0_INPUT_AUDIT_PROGRESS.json',dict(at=now(),terminal=len(inspected),planned=len(jobs),verified=sum(r['status']=='verified' for r in inspected)))
    manifest=[];seen={}
    for job in inspected:
        for identity in job['models'] or ['none_A_only']:
            key='|'.join([job['patient_id'],job.get('input_hash',job['expected_input_hash']),identity]);first=key not in seen;ref=seen.setdefault(key,job['state_id'])
            manifest.append({k:v for k,v in job.items() if k not in ['models','feature_keys']}|dict(model_identity=identity,science_prediction_key=key,first_unique_model_input=first if identity!='none_A_only' else False,reuse_prediction_state_id=ref,scientific_CT_eligible=identity!='none_A_only'))
    table(RUN/'CT_STATE_REUSE_MANIFEST.tsv',manifest)
    summary=dict(at=now(),passed=all(j['status']=='verified' for j in inspected),original_model_rows=sum(r['kind']=='original' for r in manifest),physical_risk_model_rows=sum(r['kind']=='physical_graph' for r in manifest),input_transfer_model_rows=sum(r['kind']=='input_transfer' for r in manifest),all_physical_states=10057,feature_assets_verified=sum(j['status']=='verified' for j in inspected),feature_assets_pending=[j for j in inspected if j['status']!='verified'],new_images_or_graphs_or_fits=0,unique_nonzero_CT_inputs=sum(r['kind'] in ['physical_graph','input_transfer'] and r['first_unique_model_input'] for r in manifest),all_queries_inherited=True,WSI_files_opened=0)
    assert summary['original_model_rows']==600 and summary['physical_risk_model_rows']==4736 and summary['input_transfer_model_rows']==130
    js(RUN/'SOURCE_HASHES.json',dict(at=now(),files=checks,source_feature_manifest_sha256=sha(RUN/'CT_STATE_REUSE_MANIFEST.tsv'),original_analysis_lock_sha256=sha(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json'),query_lock_sha256=sha(SOURCE/'locks/QUERY_LOCK.json'),raw_migration_amendment_sha256=sha(SOURCE/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json')))
    js(RUN/'results/Y0_ACCEPTANCE.json',summary);js(RUN/'results/AST_MIGRATION_IDENTITY.json',CODE_RECEIPTS)
    stage('Y0','reuse_assets_audited_independent_branches_continue',**summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
