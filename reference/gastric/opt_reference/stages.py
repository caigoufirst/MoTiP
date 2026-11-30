"""V1.21 bounded P1/P2/P3 driver. No automatic stage beyond P5."""
from common import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from original_pipeline import run_case
import shutil,resource
from worker_policy import WorkerGate,policy

def memory_gate():
    mem={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines())}
    peaks=[read(p)['peak_rss_bytes'] for p in (RUN/'datasets/patients').glob('*/P1_COMPLETE.json')]
    per=max([20*2**30,*[1.6*p for p in peaks]])
    workers=min(2,int((mem['MemAvailable']-20*2**30)//per))
    assert workers>=1,('RAM resource gate',mem['MemAvailable'],per)
    return dict(workers=workers,workers_max=2,numeric_threads=1,available_RAM_bytes=mem['MemAvailable'],per_worker_estimate_bytes=per,reserve_RAM_bytes=20*2**30)

def run_many(patients,script,extra=(),phase='case'):
    gate=WorkerGate(phase);done=[]
    def task(patient):
        with gate.patient(patient):return run_case(patient,script,extra)
    with ThreadPoolExecutor(max_workers=gate.workers) as pool:
        for fut in as_completed([pool.submit(task,p) for p in patients]):
            done.append(fut.result());say(phase+'_PROGRESS',completed=len(done),total=len(patients),patient=done[-1])
    js(OUT/(phase+'_WORKERS.json'),dict(passed=True,at=now(),**gate.receipt(),patients=done))
    return done

def science_lock():
    files={p.name:sha(p) for p in (RUN/'code').glob('*.py') if p.name not in ['p5_validate.py','report.py','package.py','reproduce.py']}
    js(OUT/'CODE_LOCK.json',dict(at=now(),scientific_files=files,protocol_files={p.name:sha(p) for p in (RUN/'protocol').iterdir() if p.is_file()},
        truth_blind_recovery=True,all_query_and_endpoint_algorithms_fixed=True,case_workers_max=policy()['max_case_workers'],numeric_threads=1,worker_override='RUNTIME_WORKER_CONFIG.json'))

def p1():
    assert read(OUT/'P1_ORIGINAL_COMPLETE.json')['passed'] and read(OUT/'ORACLE_INTERFACE_TEST.json')['passed']
    cases=frame(OUT/'actual_cases.tsv');patients=cases[cases.anchor_v119].patient_id.tolist();assert len(patients)==6
    from engine import initialize_frozen_audit
    initialize_frozen_audit()
    run_many(patients,'design.py',('P1',),'P1_DESIGN')
    # First nonzero case is serial, with an independent complete restore, before two workers.
    run_case(patients[0],'engine.py',('P1',))
    run_many(patients[1:],'engine.py',('P1',),'P1_EXECUTION')
    records=[read(RUN/'datasets/patients'/p/'P1_COMPLETE.json') for p in patients]
    assert all(r['passed'] for r in records)
    states=[read(x) for p in patients for x in (RUN/'datasets/states').glob(p+'_*/COMPLETE.json')]
    observed=max((sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in (RUN/'datasets/states').iterdir() if p.is_dir()),default=0)
    js(OUT/'ENGINE_VALIDATION.json',dict(passed=True,at=now(),patients=patients,original_zero_and_sham=True,
        complete_nonzero_rebuilds=len(states),all_four_models=True,all_ledger_errors_le_1e_10=True,
        full_relation_reference_and_changed_window_equivalence=True,exact_label_and_relation_restoration=True,
        independent_complete_restores=True,known_rule_fixtures=str(OUT/'ORACLE_INTERFACE_TEST.json'),
        observed_peak_state_bytes=observed,peak_rss_bytes=max(r['peak_rss_bytes'] for r in records),new_fits=0))
    science_lock();shutil.copy2(OUT/'CODE_LOCK.json',OUT/'P1_CODE_LOCK.json')
    js(OUT/'P1_COMPLETE.json',dict(passed=True,at=now(),engineering_patients=6,evaluation_nonzero_edits=0))
    say('P1_COMPLETE',states=len(states),peak_state_bytes=observed)

def p2():
    assert read(OUT/'ENGINE_VALIDATION.json')['passed'] and read(OUT/'P2_ORIGINAL_COMPLETE.json')['passed']
    assert read(OUT/'ENGINE_INDEPENDENT_SAVED_STATE_FIXTURE.json')['passed']
    if not read(OUT/'ENGINE_INDEPENDENT_SAVED_STATE_FIXTURE.json').get('complete_2_3_node_enumeration_and_spatial_components',False):
        assert read(OUT/'ENGINE_INDEPENDENT_ENUMERATION.json')['passed']
    from engine import initialize_frozen_audit
    initialize_frozen_audit()
    from exposure_refine import main as refine_exposure
    refine_exposure()
    from source_identity import main as check_source_identity
    check_source_identity()
    cases=frame(OUT/'actual_cases.tsv');evaluation=cases[cases.cohort.eq('evaluation59')];patients=evaluation.patient_id.tolist()
    run_many(patients,'design.py',('P2',),'P2_DESIGN')
    plans=[read(RUN/'datasets/design'/(p+'.json')) for p in patients]
    assert len(plans)==59 and len({p['patient_id'] for p in plans})==59
    aliases=[a for p in plans for a in p['aliases']];masks=[m for p in plans for m in p['masks']]
    allplans=plans+[read(RUN/'datasets/design'/(p+'.json')) for p in cases[cases.anchor_v119].patient_id]
    allmasks=[m for p in allplans for m in p['masks']]
    nonzero=[m for m in allmasks if m['kind']=='relation' or m['changed_pixels']>0]
    assert len(nonzero)<=1820
    save('LOCKED_ALIASES.tsv',aliases);save('LOCKED_MASKS.tsv',masks)
    js(OUT/'DESIGN_LOCK.json',dict(at=now(),patients=patients,eligible_patients=[p['patient_id'] for p in plans if p['eligible']],
        all59_retained=True,prior_operator_exposure_not_external_confirmation=True,
        design_files={p:sha(RUN/'datasets/design'/(p+'.json')) for p in patients},responses_read=False))
    js(OUT/'BUDGET_PATH_LOCK.json',dict(at=now(),q=[.001,.0025,.005,.01,.025],seeds=[20261015,20261016,20261017],
        cases=[dict(patient_id=p['patient_id'],parent_orders=p['parent_orders'],W_selections=p['W_selections']) for p in plans],
        M_nested_longest_prefix=True,W_complete_untrimmed_platform=True,risk_used_for_selection=False))
    query=[]
    for p in plans:
        M=[];W=[]
        for q in [.005,.025]:
            a=next(a for a in p['aliases'] if a['arm']=='M19' and a['seed']==20261015 and a['q']==q)
            M.append(dict(slot=len(M)+1,mask_id=a['mask_id'],status=a['status']))
        M+=p['edge_queries']
        for a in p['aliases']:
            if a['arm']=='W':W.append(dict(slot=len(W)+1,mask_id=a['mask_id'],status=a['status']))
        assert len(M)==len(W)==5
        for design in [M,W]:
            seen=set()
            for a in design:
                a['duplicate_physical_state']=bool(a['mask_id'] and a['mask_id'] in seen)
                if a['mask_id']:seen.add(a['mask_id'])
        query.append(dict(patient_id=p['patient_id'],eligible=p['eligible'],M_ID=M,W_ID=W))
    js(OUT/'QUERY_LOCK.json',dict(at=now(),query_budget_per_design=5,shared_baseline=True,duplicate_states_not_independent_information=True,cases=query))
    js(OUT/'MASK_LOCK.json',dict(at=now(),masks=masks,total_logical_tissue_aliases=len(aliases),evaluation_unique_masks=len(masks),
        all_scoped_nonzero_candidate_count=len(nonzero),nonzero_cap=1820))
    cfg=read(RUN/'protocol/CONFIG.json')
    js(OUT/'EVALUATION_LOCK.json',dict(at=now(),primary_model='CT/CLOSURE_FULL111/slot25',
        eligible_original_patients=[p['patient_id'] for p in plans if p['eligible']],all_evaluation_candidates=patients,
        efficiency=cfg['efficiency'],identification=cfg['identification'],statistics=cfg['statistics'],
        actual_risk_queries_not_yet_run=True,teacher_sha256=sha(RUN/'protocol/TEACHERS.tsv'),factor_scale_sha256=sha(OUT/'FACTOR_SCALE_LOCK.json'),
        source_cluster_bootstrap='sample_sources_with_replacement_keep_all_patients_in_selected_sources_patient_equal_mean',
        interval_quantiles=[.0125,.9875],nonstructural_FPR='equal_abundance_low_order_null_family_weighting',technical_failure='incomplete_not_zero',
        no_success_only_primary=True,no_best_seed=True,no_response_search=True))
    support=frame(OUT/'SUPPORT_AUDIT.tsv')
    eligible_by={p['patient_id']:p['eligible'] for p in allplans}
    support['actual_role_footprint_verified']=support.patient_id.isin(eligible_by)
    support['final_original_eligible']=support.patient_id.map(eligible_by)
    save('SUPPORT_AUDIT_FINAL.tsv',support)
    peak=max(read(OUT/'RESOURCE_GATE.json')['peak_historical_state_bytes'],read(OUT/'ENGINE_VALIDATION.json')['observed_peak_state_bytes'])
    remaining=[m for p in plans for m in p['masks'] if m['kind']=='relation' or m['changed_pixels']>0]
    # Per-case state sizes from all original snapshots supply another conservative bound.
    original_sizes=[sum(f.stat().st_size for f in (RUN/'cache'/p/'zero').rglob('*') if f.is_file()) for p in patients]
    peak=max(peak,max(original_sizes,default=0)*1.5)
    required=int(1.2*(len(remaining)*peak+5*10**9)+20*10**9)
    free=shutil.disk_usage(RUN).free;passed=free>=required
    js(OUT/'RESOURCE_GATE_P2.json',dict(passed=passed,at=now(),free_bytes=free,estimated_remaining_bytes=required,
        unique_nonzero_evaluation_masks=len(remaining),all_nonzero_candidate_count=len(nonzero),peak_state_bytes=peak,
        margin=1.2,reserve_bytes=20*10**9,shortfall_bytes=max(0,required-free),
        max_workers=policy()['max_case_workers'],numeric_threads=1,case_RAM_gate=WorkerGate('P3_PRECHECK').receipt(),no_case_or_dose_truncation=True))
    assert passed,('Final P2 storage gate failed',free,required)
    eligible_count=sum(p['eligible'] for p in plans)
    fixture_log=read(OUT/'ENGINE_FIXTURE_ATTEMPTS.json')
    svd_total=fixture_log['fixture_SVD_total']+2*eligible_count
    recovery_total=fixture_log['fixture_numeric_rule_recovery_total']+30*eligible_count+6*eligible_count
    assert svd_total<=130 and recovery_total<=1950
    js(OUT/'A_COMPUTATION_PLAN_LOCK.json',dict(at=now(),production_SVD_systems=2*eligible_count,
        fixture_SVDs_conservative_including_lstsq_and_nullspace=fixture_log['fixture_SVD_total'],total_SVD_upper=svd_total,SVD_cap=130,
        production_numeric_rule_recoveries=30*eligible_count,independent_three_numeric_basis_recoveries=6*eligible_count,
        fixture_numeric_recoveries_all_attempts=fixture_log['fixture_numeric_rule_recovery_total'],
        numeric_rule_recovery_total_upper=recovery_total,numeric_rule_recovery_cap=1950,
        all15_independent_output_checks_by_linearity=True,independent_audit_reads_truth_only_outside_production_solver=True,new_OS_fits=0))
    science_lock()
    names=['DESIGN_LOCK.json','BUDGET_PATH_LOCK.json','QUERY_LOCK.json','MASK_LOCK.json','EVALUATION_LOCK.json','CODE_LOCK.json','FACTOR_SCALE_LOCK.json','RAW_TRIANGLE_KEY_MAP.json','A_COMPUTATION_PLAN_LOCK.json']
    js(OUT/'P2_COMPLETE.json',dict(passed=True,at=now(),evaluation_candidates=59,eligible_patients=sum(p['eligible'] for p in plans),
        unique_masks=len(masks),nonzero_unique_masks=len(remaining),locks={n:sha(OUT/n) for n in names},
        resource_gate_passed=True,no_evaluation_nonzero_response_yet=True))
    say('P2_COMPLETE',patients=59,eligible=sum(p['eligible'] for p in plans),masks=len(masks),free_GB=free/1e9,required_GB=required/1e9)

def p3():
    assert read(OUT/'P2_COMPLETE.json')['passed']
    plans=read(OUT/'DESIGN_LOCK.json');patients=plans['eligible_patients']
    run_many(patients,'engine.py',('P3',),'P3_EXECUTION')
    records=[read(RUN/'datasets/patients'/p/'P3_COMPLETE.json') for p in patients]
    responses=[];indices=[];restore=[];factors=[];six=[];transitions=[]
    for record in records:
        p=record['patient_id'];responses+=frame(RUN/'datasets/patients'/p/'P3_responses.tsv').to_dict('records')
        indices+=frame(RUN/'datasets/patients'/p/'P3_state_index.tsv').to_dict('records')
        restore+=read(RUN/'datasets/patients'/p/'P3_RESTORES.json')
        factors.append(dict(patient_id=p,mask_id='baseline',**read(RUN/'cache'/p/'BASELINE_FACTORS.json')))
        for mid in record['masks']:
            folder=RUN/'datasets/states'/mid
            factors.append(dict(patient_id=p,mask_id=mid,**read(folder/'FACTORS.json')))
            six+=frame(folder/'six_type_counts.tsv').to_dict('records')
            state=read(folder/'COMPLETE.json');mask=read(RUN/'datasets/design'/(p+'.json'))
            mask=next(m for m in mask['masks'] if m['mask_id']==mid)
            paths={'motif_instances':folder/'motif_transitions.parquet','motif_summary':folder/'transition_summary.parquet',
                'parent_instances':folder/'parent_transitions.parquet','state_index':folder/'STATE_INDEX.json'}
            if state['kind']=='tissue':paths['label_area_matrix']=RUN/'datasets/masks'/mid/'transition_pixels.npy'
            else:paths['window_relation_overrides']=folder/'window_relation_overrides.parquet'
            transitions.append(dict(patient_id=p,mask_id=mid,kind=state['kind'],actual_changed_pixels=mask['changed_pixels'],
                **{name:str(path.relative_to(RUN)) if path.exists() else None for name,path in paths.items()}))
    response=save('RISK_RESPONSES.parquet',responses);save('STATE_INDEX.tsv',indices);js(OUT/'RESTORE_LOG.json',restore)
    save('FACTORS.tsv',factors);save('SIX_TYPE_CHANGES.tsv',six)
    save('ACTUAL_TRANSITIONS.tsv',transitions)
    ledgercols=['mask_id','patient_id','source_id','model_identity','kind','delta_eta','delta_risk730_pp','delta_eta_target_block','delta_eta_other_AP_or_composition','delta_eta_coarse_global','delta_eta_coarse_local_and_flags','delta_eta_clinical_fixed','ledger_error','before_any_outside','after_any_outside','newly_any_outside','newly_outside_absolute_contribution_share']
    save('ETA_LEDGER.tsv',response[ledgercols])
    n_nonzero=sum(1 for m in read(OUT/'MASK_LOCK.json')['masks'] if m['kind']=='relation' or m['changed_pixels']>0)
    assert len(indices)==read(OUT/'P2_COMPLETE.json')['unique_masks'] and len(responses)==4*len(indices)
    assert n_nonzero*4<=7280
    js(OUT/'P3_COMPLETE.json',dict(passed=True,at=now(),patients=len(patients),unique_states=len(indices),
        nonzero_unique_states=n_nonzero,nonzero_model_forwards=4*n_nonzero,
        zero_action_model_forwards=4*(len(indices)-n_nonzero),baseline_replay_model_forwards=4*len(patients),
        restore_model_forwards=sum(r['restore_model_forwards'] for r in records),
        all_states_measured=True,logical_B_queries_per_patient=dict(M19=15,W=5,Mnext=5),W_reused_across_M_seeds=True,new_fits=0))
    say('P3_COMPLETE',patients=len(patients),states=len(indices))

if __name__=='__main__':
    {'P1':p1,'P2':p2,'P3':p3}[sys.argv[1]]()
