"""Complete original-only pools, freeze analysis/query identities before nonzero."""
from runlib import *
import subprocess,concurrent.futures as cf,shutil,queue

def main():
    ext=RUN/'external_runtime';cohort=rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv');accepted=[];failures=[]
    if (RUN/'locks/GPU_EXPANSION_STARTED.json').exists():
        import time
        while not (RUN/'results/GPU_EXPANSION_COMPLETE.json').exists():
            assert not (RUN/'results/GPU_EXPANSION_FAILURE.json').exists(),'Inspect expansion failure without losing accepted case checkpoints'
            time.sleep(2)
        assert read(RUN/'results/GPU_EXPANSION_COMPLETE.json')['passed']
        js(RUN/'results/X1_GPU_HANDOVER_EXIT_RESOLUTION.json',dict(at=now(),passed=True,old_two_encoder_exit_minus9_was_completed_case_handover=True,proof_sha256=sha(RUN/'results/GPU_ENCODER_HANDOVER.json'),four_queue_completion_sha256=sha(RUN/'results/GPU_EXPANSION_COMPLETE.json')))
    assert read(RUN/'STAGE_GATE_STATUS.json')['stages']['X0']['status']=='passed_with_recorded_raw_numeric_discrepancy'
    for r in cohort:
        p=ext/'datasets/originals'/r['patient_id']/'COMPLETE.json'
        if p.exists() and read(p).get('passed'):accepted.append(r['patient_id'])
        else:failures.append(dict(patient_id=r['patient_id'],status='technical_or_upstream_not_qualified',not_zero_effect=True))
    (ext/'inputs').mkdir(exist_ok=True);source=OPT/'inputs/frozen_input_ranges.pkl';shutil.copy2(source,ext/'inputs/frozen_input_ranges.pkl');assert sha(source)==sha(ext/'inputs/frozen_input_ranges.pkl')
    sm=BASE/'motif_structure_mechanism_SM1_run_20261023_133532'
    for name in ['FAMILY_DICTIONARY.tsv','ROOT_GROUPS.json','UPSTREAM_GRAPH_CONFIG.json']:
        shutil.copy2(sm/'protocol'/name,ext/'protocol'/name)
    refs=[r for r in rows(sm/'protocol/MODEL_REFERENCES.tsv') if r['model_identity']=='T/CLOSURE_FULL111/slot25']
    assert len(refs)==1;tsv(ext/'protocol/MODEL_REFERENCES.tsv',refs)
    dependencies={r['path']:r['sha256'] for r in rows(RUN/'results/FROZEN_DEPENDENCIES.tsv')}
    for p in list((ext/'protocol').glob('*'))+[Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333/results/FACTOR_SCALE_LOCK.json'),BASE/'baseline_motif_graph_validation_v1_13_20261017_114452/results/matching_scales.json',Path('/data/yixuandai/baseline_motif_same_permission_v1_23_20261019_170231/results/MATCH_SCALE_LOCK.json')]+[sm/'code'/name for name in ['sm1.py','sm2.py','trace_local.py','trace_members.py']]:
        if p.is_file():dependencies[str(p)]=sha(p)
    for name,digest in dependencies.items():assert sha(name)==digest,('frozen dependency changed',name)
    cpu_slots=queue.Queue()
    for cpu in range(18,26):cpu_slots.put(cpu)
    def one(patient):
        cpu=cpu_slots.get()
        code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom prepare_cohort_plans import prepare\nfrom external_plan_audit import validate\nprepare('+repr(patient)+')\nvalidate('+repr(patient)+')\n'
        with (RUN/'logs'/('query_plan_'+patient+'.log')).open('a') as out:
            p=subprocess.run(['bash',str(LAUNCHER)],input=code,env=dict(os.environ,V16_CPU_AFFINITY=str(cpu)),stdout=out,stderr=subprocess.STDOUT,text=True)
        cpu_slots.put(cpu)
        if p.returncode:raise RuntimeError('Original query lock failed for '+patient+'; diagnose without nonzero states')
        return read(ext/'datasets/design'/(patient+'.json'))
    with cf.ThreadPoolExecutor(max_workers=8) as pool:plans=list(pool.map(one,accepted))
    by_patient={p['patient_id']:p for p in plans};flow=[]
    for r in cohort:
        patient=r['patient_id'];qc=RUN/'datasets/engineering_pixel_QC'/patient/'COMPLETE.json';encoded=ext/'datasets/inputs'/patient/'ENCODING_COMPLETE.json';orig=ext/'datasets/originals'/patient/'COMPLETE.json';p=by_patient.get(patient);q=read(qc) if qc.exists() else {};g=read(orig) if orig.exists() else {}
        flow.append(dict(patient_rank=r['patient_rank'],patient_id=patient,wsi_path=r['wsi_path'],mpp_x=r['mpp_x'],mpp_y=r['mpp_y'],pixel_QC_accepted=qc.exists(),nominal_cores=q.get('nominal_cores'),valid_cores=q.get('valid_cores'),read_errors=q.get('read_errors'),encoded=encoded.exists(),original_accepted=orig.exists(),original_local_K50=(ext/'datasets/inputs'/patient/'local/local_summary.json').exists(),S02_pixels=g.get('S02_pixels'),PCP=g.get('PCP'),PCC=g.get('PCC'),PPP=g.get('PPP'),C02=g.get('C02'),C03=g.get('C03'),AB_applicable=p['AB_applicable'] if p else None,PCP_role_parents=p['PCP_role_parents'] if p else None,PCP_role_unique_patches=p['PCP_role_unique_patches'] if p else None,four_state_holder=bool(p['four_state']) if p else None,C02_graph_target=p['C02_graph']['applicable'] if p else None,C02_graph_matching_status=p['C02_graph']['matching_status'] if p else None,C02_C03_common_holder=p['C02_C03_pair']['applicable'] if p else None,no_action_tissue_queries=sum(a['state_id']=='original' for a in p['tissue_aliases']) if p else None,CT='pending_verified_source_semantics',OS='pending_endpoint_dictionary',source_hospital='unknown_not_inferred'))
    tsv(RUN/'results/PATIENT_FLOW_COVERAGE.tsv',flow)
    nab=sum(p['AB_applicable'] for p in plans);nfour=sum(bool(p['four_state']) for p in plans);nshared=sum(bool(p['four_state'] and p['four_state']['shares_A_X']) for p in plans);nc02=sum(p['C02_graph']['applicable'] for p in plans);npair=sum(p['C02_C03_pair']['applicable'] for p in plans)
    capg=53*nab+3*nfour-nshared+2*nc02;caprisk=46*nab+2*(3*nfour-nshared)+4*nc02+4*npair
    assert capg<=17400 and caprisk<=18000
    planned=sum(len({m['mask_id'] for m in p['masks']}) for p in plans);assert planned<=capg,(planned,capg)
    query=dict(at=now(),status='locked_before_first_external_nonzero',selected_patients=300,accepted_originals=len(accepted),failure_flow=failures,pools=dict(N_AB=nab,N_four=nfour,N_shared=nshared,N_C02_graph=nc02,N_C02_pair=npair),graph_upper=capg,nonzero_risk_forward_upper=caprisk,planned_unique_graph_masks=planned,cases=plans,new_nonzero_before_lock=0,source_selection_sha256=read(PLAN/'COHORT_SELECTION_LOCK.json')['manifest_sha256'],raw_numeric_user_admission=sha(RUN/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json'))
    js(RUN/'locks/QUERY_LOCK.json',query);js(ext/'locks/QUERY_LOCK.json',query)
    scientific_files={str(p.relative_to(ext)):sha(p) for p in sorted((ext/'code').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    lock=dict(at=now(),status='locked_before_first_external_nonzero',query_sha256=sha(RUN/'locks/QUERY_LOCK.json'),selected_manifest_sha256=read(PLAN/'COHORT_SELECTION_LOCK.json')['manifest_sha256'],original_patient_ids=accepted,original_failures=failures,pools=query['pools'],graph_upper=capg,risk_forward_upper=caprisk,scientific_code_sha256=scientific_files,models=rows(EXT2/'FROZEN_MODEL_REFERENCES.tsv'),input_range_sha256=sha(ext/'inputs/frozen_input_ranges.pkl'),statistics=read(RUN/'protocol/PRE_RESPONSE_SPECIFICATION.json')['statistics'],M1_M2=read(RUN/'protocol/PRE_RESPONSE_SPECIFICATION.json'),clinical_gates=dict(A='admitted',T_sensitivity='admitted',CT='pending_verified_source_semantics',OS='pending_endpoint_dictionary'),primary_family_size=2,T_never_promoted_to_CT=True,EXT6=False,physician_review='retained_unexecuted',CPU_workers_max=48,numeric_threads=1,GPU_max=4,new_global_or_survival_fits=0,external_nonzero_so_far=0)
    lock['dependency_closure']=dependencies
    if (RUN/'results/GPU_EXPANSION_COMPLETE.json').exists():
        lock['image_execution_expansion']={str(p.relative_to(RUN)):sha(p) for p in [RUN/'locks/GPU_EXPANSION_CONFIG.json',RUN/'results/GPU_EXPANSION_ADMISSION_2.json',RUN/'results/GPU_EXPANSION_ADMISSION_3.json',RUN/'results/GPU_ENCODER_HANDOVER.json',RUN/'results/GPU_EXPANSION_COMPLETE.json',RUN/'code/external_encoder.py',RUN/'code/external_encoder_queue.py',RUN/'code/gpu_expansion_admission.py',RUN/'code/expand_gpu_pipeline.py']}
    if (RUN/'locks/ORIGINAL_CAPACITY_BOOST_STARTED.json').exists():
        lock['original_execution_capacity']={str(p.relative_to(RUN)):sha(p) for p in [RUN/'locks/ORIGINAL_CAPACITY_BOOST_STARTED.json',RUN/'code/boost_originals.py',ext/'code/original_prefetch_one.py']}
    candidates={m['mask_id']:dict(patient_id=p['patient_id'],state_id=m['mask_id'],kind=m['kind']) for p in plans for m in p['masks']}
    strata={name:set() for name in ['M19','W','four_11','C02_target','A_only_control']}
    for p in plans:
        risk_ids={r['state_id'] for r in p['tissue_aliases']+p['edge_queries'] if r.get('state_id')}
        for method in ['M19','W']:
            strata[method].update(r['state_id'] for r in p['tissue_aliases'] if r['method']==method and r['q']==.025 and r['state_id']!='original' and (method=='W' or r['seed']==20261015))
        if p['four_state']:
            strata['four_11'].add(p['four_state']['states']['11']);risk_ids.update(p['four_state']['states'].values())
        for arm in ['target','matched']:
            sid=p['C02_graph'].get(arm+'_state_id')
            if sid:risk_ids.add(sid)
            if arm=='target' and sid:strata['C02_target'].add(sid)
        strata['A_only_control'].update(m['mask_id'] for m in p['masks'] if m['mask_id'] not in risk_ids)
    rank=lambda sid:__import__('hashlib').sha256(('EXT3_saved_replay|'+sid).encode()).hexdigest()
    sentinels={}
    for name,ids in strata.items():
        if ids:
            sid=min(ids,key=rank);sentinels.setdefault(sid,dict(candidates[sid],selection_strata=[]))['selection_strata'].append(name)
    for sid in sorted(candidates,key=rank):
        if len(sentinels)>=6:break
        sentinels.setdefault(sid,dict(candidates[sid],selection_strata=['hash_first_fill']))
    lock['independent_saved_replay_sentinels']=list(sentinels.values())
    lock['independent_saved_replay_selection']='original-only hash-first by M19 qmax first seed, W qmax, four11, C02 target, A-only control; deduplicate and hash-fill to six; missing prospective sentinel not replaced by observed response'
    lock['only_T_risk_models_admitted']=True
    lock['R_L_additional_states_risk_forwards']=0
    lock['M2_seed_aggregation']='original M19 three seeds, W one, relation one; no added SM experimental seeds'
    lock['bootstrap_patient_order']='ascending operational patient ID within endpoint-complete pairs; same ordering and seed for D_A and FPR guard'
    lock['new_external_relation_selector']='unchanged V1.21 original-only fallback: minimum SHA256(V1.21|edge|operator_id|patient_id|wsi_id|a|b) over legal original physical pairs; no historical mask lookup for new IDs'
    lock['relation_seed_registration']=2026101701
    lock['patient_parent_IDs']='original explicit source components, canonical IDs and support identities persisted before any nonzero response'
    risk_forward_plan=0
    for p in plans:
        needs={}
        for a in p['tissue_aliases']+p['edge_queries']:
            if a.get('state_id') and a['state_id']!='original':needs.setdefault(a['state_id'],set()).add('CLOSURE_FULL111')
        if p['four_state']:
            for sid in p['four_state']['states'].values():
                if sid!='original':needs.setdefault(sid,set()).add('CLOSURE_FULL111')
        for arm in ['target','matched']:
            sid=p['C02_graph'].get(arm+'_state_id')
            if sid:needs.setdefault(sid,set()).add('EXT16')
        risk_forward_plan+=sum(map(len,needs.values()))+2*p['C02_C03_pair']['applicable']
    assert 2*risk_forward_plan<=caprisk
    lock['planned_T_scientific_nonzero_risk_forwards']=risk_forward_plan
    lock['prospective_original_role_mask_relation_audits']={p['patient_id']:sha(ext/'datasets/design'/(p['patient_id']+'_AUDIT.json')) for p in plans}
    # Estimate state persistence conservatively from actual accepted original artifacts.
    saved_bytes={patient:sum(p.stat().st_size for p in (ext/'datasets/originals'/patient/'original').rglob('*') if p.is_file()) for patient in accepted}
    disk_bytes=sum(saved_bytes.values())
    state_allowance=sum(saved_bytes[p['patient_id']]*len({m['mask_id'] for m in p['masks']})*3 for p in plans)
    readout_allowance=sum(max(64_000_000,saved_bytes[p['patient_id']]*20) for p in plans if p['four_state'])
    expected_new_bytes=int(state_allowance+readout_allowance)
    free=shutil.disk_usage(RUN).free
    js(RUN/'locks/SCIENCE_STORAGE_GATE.json',dict(at=now(),original_saved_bytes=disk_bytes,planned_unique_states=planned,case_weighted_state_allowance=state_allowance,M1_readout_allowance=readout_allowance,estimated_new_bytes=expected_new_bytes,safety_factor=1.2,free_bytes=free,reserve_bytes=20_000_000_000,passed=free>=expected_new_bytes*1.2+20_000_000_000))
    assert free>=expected_new_bytes*1.2+20_000_000_000,'Science storage gate failed; preserve original locks/pools, do not expand scope'
    js(RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json',lock);js(ext/'locks/EXTERNAL_ANALYSIS_LOCK.json',lock)
    for p in [RUN/'locks/QUERY_LOCK.json',RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json',ext/'locks/QUERY_LOCK.json',ext/'locks/EXTERNAL_ANALYSIS_LOCK.json']:p.chmod(0o444)
    js(RUN/'results/X1_COMPLETE.json',dict(at=now(),processed_selected=300,accepted_originals=len(accepted),failures=failures,pools=query['pools'],analysis_lock_sha256=sha(RUN/'locks/EXTERNAL_ANALYSIS_LOCK.json'),query_lock_sha256=sha(RUN/'locks/QUERY_LOCK.json'),automatic_continue=True))
    stage=read(RUN/'STAGE_GATE_STATUS.json');stage['at']=now();stage['stages']['X1']=dict(status='completed_all_original_flow_and_analysis_query_locks',accepted_originals=len(accepted),technical_or_upstream_failures=len(failures),pools=query['pools']);stage['stages']['X2']=dict(status='ready_automatically_continue',CT='pending',A_and_T='admitted');js(RUN/'STAGE_GATE_STATUS.json',stage);js(RUN/'checkpoints/X1_CHECKPOINT.json',stage['stages']['X1']);log('X1_LOCK_COMPLETE',pools=query['pools'],automatic_continue=True)
if __name__=='__main__':main()
