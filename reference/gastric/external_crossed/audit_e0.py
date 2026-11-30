from common import *
from concurrent.futures import ThreadPoolExecutor

def main():
    resource_gate('E0',PLAN['resources']['estimated_new_state_bytes']+3_000_000_000)
    refs={r['path']:dict(path=r['path'],bytes=r['bytes'],sha256=r['sha256'],role=r.get('role','plan_reference')) for r in read(RUN/'plan/REFERENCE_SOURCES.json')['files']}
    def add(p,expected=None,role='runtime_dependency'):
        p=Path(p).resolve();r=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p),role=role)
        if expected:assert r['sha256']==expected,('hash',p)
        if str(p) in refs:assert r['sha256']==refs[str(p)]['sha256'],p
        refs[str(p)]=r
    model=rows(RUN/'plan/MODEL.tsv')[0];add(model['path'],model['sha256'],'frozen_CT_model')
    deps=set()
    def bone(path):
        if str(path) in deps:return
        deps.add(str(path));add(path);b=load(path);ctx=Path(b['context']);f=b['features']
        if 'generators' in f:
            add(ctx/'clinical.pkl')
            for name in f['generators']:
                p=ctx/'generators'/(name+'.pkl');add(p);g=load(p);bone(g['full_model_path'])
        else:
            for name in f['banks']:add(ctx/'transforms'/(name+'.pkl'))
    b=load(model['path']);bone(b['bone_path'])
    for p in [Path(CFG['sources']['family_dictionary']),Path('/data1/yixuandai/contextmotifsurv_v16_tissue_next_six_v1_20260923/inputs/asset_manifest.json'),EXT/'protocol/PORTABLE_DICTIONARY.json',EXT/'protocol/GRAPH_VALIDATION_CONFIG.json',EXT/'code/native/graph_kernel.so',EXT5/'protocol/FROZEN_CT_INPUT_RANGES.pkl',EXT5/'MAPPING_LOCK.json',EXT5/'CLINICAL_MAPPING_VALIDATED.tsv',EXT5/'TABLE_BASED_MAPPING.tsv',EXT3/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json']:
        add(p)
    mapping=read(EXT5/'MAPPING_LOCK.json');assert mapping['source_semantics_confirmed'] is False
    assert sha(EXT5/'CLINICAL_MAPPING_VALIDATED.tsv')==PLAN['clinical_mapping_sha256']
    query=read(EXT3/'locks/QUERY_LOCK.json');selected=sorted(x['patient_id'] for x in query['cases'] if x['AB_applicable']);assert selected==PATIENTS and len(query['cases'])==300
    pmap={x['patient_id']:x for x in query['cases']}
    ledger=rows(RUN/'plan/HISTORICAL_REUSE_LEDGER.tsv');tasks=[];same_input_receipts=[]
    for c in CASES:
        pid=c['patient_id'];folder=EXT/'datasets/originals'/pid
        for p in [folder/'COMPLETE.json',folder/'original_runtime.pkl.gz',EXT/'datasets/inputs'/pid/'explicit_manifest.json']:
            add(p)
        m=read(EXT/'datasets/inputs'/pid/'explicit_manifest.json')
        for key in ['support_path','contacts_path','feature_mapping_path']:add(m[key])
        done=read(folder/'COMPLETE.json');assert done['passed'] and done['input_hash']==c['original_input_hash'] and done['graph_hash']==c['original_graph_hash']
        for p in (folder/'original').iterdir():
            if p.is_file():tasks.append((p,None,'original_graph_asset'))
        assert pmap[pid]['original_manifest_sha256']==c['original_manifest_sha256']
    for r in ledger:
        cr=read(r['prediction_complete_path']);assert cr['passed']
        pred=Path(r['prediction_complete_path']).parent/'prediction.pkl';tasks.append((pred,cr['prediction_sha256'],'accepted_CT_prediction'))
        assert cr['response']['model_identity']==PRIMARY and cr['response']['clinical_mapping_sha256']==PLAN['clinical_mapping_sha256']
        assert cr['response']['input_hash']==r['input_hash'] and cr['response']['patient_id']==r['patient_id']
        # EXT5 deduplicated identical complete tissue inputs within a patient.
        # Different gzip serializations/physical states can share that full input.
        if cr['feature_input_sha256']!=r['feature_sha256']:
            first=Path(cr['source_state_path'])/'features.pkl.gz';add(first,cr['feature_input_sha256'])
            a,b=load(first),load(r['features_path']);assert set(a)==set(b)
            for k in a:
                if isinstance(a[k],np.ndarray):assert np.array_equal(a[k],b[k]),(r['patient_id'],k)
                else:assert a[k]==b[k],(r['patient_id'],k)
            same_input_receipts.append(dict(patient_id=r['patient_id'],state_id=r['state_id'],referenced_prediction_state=cr['response']['state_id'],input_hash=r['input_hash'],complete_input_exact=True))
        if r['state_id']!='original':
            folder=EXT/'datasets/states'/r['state_id'];done=read(folder/'COMPLETE.json');assert done['passed'] and done['input_hash']==r['input_hash']
            tasks.append((folder/'COMPLETE.json',None,'historical_graph_receipt'))
            # Only consumed graph dependencies are opened. Legacy T predictions,
            # relation-edit ledgers and unrelated analyses are not runtime inputs.
            for name,digest in done['sha256'].items():
                if name in ['features.pkl.gz','full_inputs.npz','identity.json']:tasks.append((folder/name,digest,'historical_graph_artifact'))
    unique={str(p):(p,h,role) for p,h,role in tasks}
    def audit(t):
        p,h,role=t;got=sha(p);assert not h or got==h,('artifact',p)
        return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=got,role=role)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(audit,unique.values()),1):
            if r['path'] in refs:assert refs[r['path']]['sha256']==r['sha256'],r['path']
            refs[r['path']]=r
            if i%5000==0:say('E0_RUNTIME_HASHES',count=i,total=len(unique))
    # All files of the plan sources and frozen paper/submission/five-set delivery folders are read-only witnesses.
    paper=Path('/data/yixuandai/dyx')
    for root in [paper/'paper_latest',paper/'.paper_work/code',paper/'MedIA/submission_materials']:
        if root.exists():
            for p in root.rglob('*'):
                if p.is_file():add(p,role='protected_paper_or_submission')
    for r in list(refs.values()):assert Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256'],r['path']
    table(OUT/'PROTECTED_INPUTS_START.tsv',sorted(refs.values(),key=lambda r:r['path']))
    js(OUT/'EXACT_HISTORICAL_INPUT_DEDUP.json',dict(passed=True,checks=same_input_receipts))
    js(OUT/'MODEL_LOCK.json',dict(model=model,transitive_model_files=sorted(deps),single_predictor=True,new_fits=0))
    js(OUT/'CLINICAL_LOCK.json',dict(evidence_identity='table_mapped_CT',clinical_mapping_sha256=PLAN['clinical_mapping_sha256'],source_semantics_confirmed=False,hospital_ids_confirmed=False,hospital_bootstrap=False,inherited_mapping_lock=mapping,raw_migration_admission=read(EXT3/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json')))
    js(OUT/'INPUT_AUDIT.json',dict(passed=True,at=now(),n_patients=239,original_cohort=300,accepted_CT_reuse_states=len(ledger),protected_files=len(refs),protected_bytes=sum(x['bytes'] for x in refs.values()),runtime_artifacts_verified=len(unique),clinical_mapping_preserved=True,source_semantics_confirmed=False,read_only_history=True,raw_images_not_opened=True,model_predictions=0))
    js(OUT/'E0_COMPLETE.json',dict(passed=True,at=now(),input_audit_sha256=sha(OUT/'INPUT_AUDIT.json')))
    say('E0_COMPLETE',protected_files=len(refs))
if __name__=='__main__':main()
