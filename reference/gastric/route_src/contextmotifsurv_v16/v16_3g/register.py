"""Record this user-authorized run without modifying F drafts or candidate assets."""
import hashlib
import os
import platform
import resource
import shutil
from pathlib import Path
import psutil
import yaml
from . import common as c

def run():
    if c.CONFIG.exists(): raise RuntimeError('Preserve original registration; use same-configuration recovery')
    stamp = c.now()
    before = c.ROOT/'provenance'/c.RUN_ID/'before'
    before.mkdir(parents=True, exist_ok=True)
    for name in ('AGENTS.md','PROJECT_STATUS.md','README.md','ROADMAP.md'):
        shutil.copy2(c.ROOT/name,before/name)
    protected = [
        'protocol/DEVELOPMENT_CANDIDATE.yaml',
        'protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_REGISTERED.md',
        'protocol/V16_3F_SINGLE_METHOD_WORK_ORDER_DRAFT.md',
        'protocol/V16_3F_TISSUE_MOTIF_OBJECT_SPEC_DRAFT.md',
        'results/v16_3f_tissue_motif_method_design_v1/decisions.json']
    c.write_json(c.RESULT/'protected_history.json',{
        p:hashlib.sha256((c.ROOT/p).read_bytes()).hexdigest() for p in protected})
    conf = {
        'schema_version':'contextmotifsurv.v16.v16_3g.registration.1', 'run_id':c.RUN_ID,
        'registered_at_UTC':stamp,'execution_authorized':True,
        'authorization':'User dispatched V16_3G_NEW_WINDOW_PROMPT.md and explicitly authorized one bounded real-cache experiment, engineering verification, summary and delivery, then stop.',
        'source_prompt':'handoff/V16_3G_NEW_WINDOW_PROMPT.md',
        'source_design':'protocol/V16_3F_SINGLE_METHOD_WORK_ORDER_DRAFT.md',
        'F_history_adopted_and_execution_authorized_remain_false':True,
        'assignment_contract_id':c.ASSIGNMENT_ID,
        'state_identity':['v16_2i_full_P356_seed011',c.ASSIGNMENT_ID,'probe:Sj'],
        'candidate':{'id':'v16_2i_full_P356_seed011','representative_seed':11,'P':356,'G':20,
            'PCA':'within_WSI_basis_32','frozen_assets_contract':'protocol/DEVELOPMENT_CANDIDATE.yaml'},
        'formula':'z=((x-m)/s)@V.T; argmin_j squared Euclidean distance to frozen center j',
        'input':'existing per-patch L2 normalized 1536D float64',
        'only_scientific_change':'remove one-state-per-local-cluster broadcast constraint',
        'exact_tie':'smaller center index; no tolerance-based merging or relabeling',
        'scope':{'development_patients':356,'baseline_assignments':356,'existing_shift_assignments':9,
            'max_assignments':365,'initial_geometry':12,'conditional_geometry':353,'max_geometry':365,
            'panel_patients':list(c.PANEL),'offsets_um':[[0,56],[56,0],[56,56]],
            'old_reference_included':False,'other_353_old_geometry':'scalar controls only; no full old tokens'},
        'input_manifest':'manifests/'+c.RUN_ID+'/tasks_365.tsv',
        'input_binding':'356 original development order; 9 training shifts from 3C completed attempts; longest path-component migration mapping; no fallback acquisition',
        'numerical_verification':{
            'registered_before_main_batch':True,'chunk_rows':256,
            'same_formula_replay_rtol':1e-12,'same_formula_replay_atol':1e-12,
            'basis':'inherited migration/frontend float64 replay contract; not result-derived',
            'blocks':'deterministic first, middle and last actual blocks of the first allowed baseline task',
            'independent_distance':'direct coordinatewise squared differences against frozen centers; separate error from same-formula replay',
            'near_ties':'report nearest/runner-up gap and float64 summation error bounds; never modify argmin to force agreement'},
        'geometry':{'contract':'protocol/V16_3C_TISSUE_ROLE_CONTRACT_V3_REGISTERED.md',
            'query_spacing_um':0.5,'radius_um':100,'token_chunk_patches':64,
            'D':'reuse prepared support, contacts, source bits, clearance; no support edits',
            'rebuild':'regions, RAG and actual interface segments from probe labels',
            'owner':'interior actual region; interface unordered actual region pair; same-pair fragments normalized; different pairs remain multi',
            'preflight':'synthetic counterexamples and bounded old-label real blocks, old tokens/roles/areas unchanged',
            'continuous_arbitrary_barycenter_query_implemented':False},
        'comparison_cache_plan':{
            'initial_12':'complete 0.5um-center tokens and actual owners, compressed chunks of 64 patches with begin/end/filename index',
            'stream':'all original baseline D centers, one baseline patch and bounded LRU target chunks; physical origin difference divided by 0.5 and half-open patch query',
            'baseline_sets':['old v3 Core fixed baseline -> old shift','same old v3 Core fixed baseline -> probe baseline/shift','probe own fixed Core baseline -> probe shift'],
            'support_invariant':'old and probe common D coverage counts exactly equal',
            'aggregation':'patient internal true area; three patients equal weight separately for each offset; all 210 types including NA',
            'no_cross_shift_instance_identity_by_integer':True},
        'research':{'context':'local structure plus specific state combination','Q_min':100,
            'individual_fraction':0.8,'joint_fraction':0.7,'fixed_development_denominator':356,
            'individual_necessary_n':285,'joint_necessary_n':250,'E_conditional_population_adopted':False},
        'conditional_D_all_required':{
            'B_at_least_one_distinct_Core_pair_possible':True,
            'each_shift_patient_equal_common_D_state_agreement_min':0.8,
            'each_shift_common_D_coverage_min':0.9,
            'each_baseline_or_shift_small_region_area_patient_mean_max':0.35,
            'each_baseline_or_shift_small_region_area_any_patient_max':0.75,
            'all_required_inputs_and_verification_complete':True,
            'source':'original route section 2.13; workload stops, not formal acceptance'},
        'resources':{'initial_workers':1,'CPU_worker_tree_max':32,'per_PID_CPU_percent_max':200,
            'affinity_count':1,'library_threads':1,'GPU_count':0,'comm':'python','cmdline':['python'],
            'launcher':'scripts/run_python_migrated.sh via stdin','projection_chunk_rows':256,
            'wall_hard_cap':None,'RAM_hard_cap':None,'disk_hard_cap':None,'cost_estimate':None,
            'unknown_budget_is_not_a_blocker':True,'actual_resource_policy':'protocol/AMENDMENT_EXECUTION_POLICY_V1.md'},
        'scientific_nulls':{k:None for k in ('patch_mean_calibration_protocol','semantic_validation_protocol',
            'semantic_tolerance','measurement_error_tolerance','sufficient_repeat_patient_n')},
        'new_geometry_authorized':True,'new_fit_authorized':False,'new_WSI_header_pixel_authorized':False,
        'new_bootstrap_authorized':False,'parameter_search_authorized':False,
        'confirmation_access_authorized':False,'V16_4_execution_authorized':False,
        'cell_motif_OQF_OS_authorized':False,'freeze_A_B':False,'production_method_adopted':False,
        'v3_formally_adopted':False,'selected_G':None,
        'prior_failures_preserved':['ARI','support72','matching','shift'],
        'stop_after_one_bounded_delivery':True,'automatic_next_phase':False}
    for path in (c.CONFIG,c.ROOT/'protocol/registrations'/f'{c.RUN_ID}.yaml'):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(yaml.safe_dump(conf,sort_keys=False,allow_unicode=True))
    c.write_json(c.RESULT/'registration_receipt.json',conf)
    quotas = {}
    for p in ('/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/memory.max',
              '/sys/fs/cgroup/cpu/cpu.cfs_quota_us','/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        quotas[p] = Path(p).read_text().strip() if Path(p).is_file() else None
    c.write_json(c.RESULT/'resource_initial.json',{'UTC':stamp,'python':platform.python_version(),
        'affinity':sorted(os.sched_getaffinity(0)),'original_allowed_CPUs':os.environ.get('V16_ORIGINAL_ALLOWED_CPUS'),
        'memory_available_bytes':psutil.virtual_memory().available,'disk_free_bytes':shutil.disk_usage(c.ROOT).free,
        'visible_cgroup_limits':quotas,'rlimit_AS':resource.getrlimit(resource.RLIMIT_AS),
        'rlimit_CPU':resource.getrlimit(resource.RLIMIT_CPU),'user_budget':None,
        'missing_or_unlimited_quota_is_unknown_not_new_budget':True})
    work = f'''# V16-3G 冻结原型逐patch分配机制试验工作单

实际登记UTC：{stamp}。用户已明确授权一次真实缓存试验、必要工程核验、汇总和交付后停止。

本工作单以 [G完整执行提示词](../handoff/V16_3G_NEW_WINDOW_PROMPT.md) 为完整操作要求，承接F设计但不回写其历史false。机器登记为 [唯一配置](../configs/stages/{c.RUN_ID}.yaml)。

唯一科学改动：每patch既有L2 1536D float64输入，经冻结seed11 m/s/V及20原型最近距离分配，解除local广播。并列小索引；不fit、不平滑、不改G/seed/尺度/QC/取材。

全部原356基线与原3开发者9已有偏移，共365分配。先完成首中末实际块float64数值核验，再主批次；同公式重放rtol=atol=1e-12，独立逐坐标距离的不同求和误差单列，不用容差改argmin。输入路径和complete回执绑定在tasks_365.tsv，缺依赖不能换人/重新采集。

由新标签重建region/RAG/界面，复用D/实际接触/来源/clearance。新增实际region与region对owner先做合成及有界旧标签对照。仅查询原0.5µm中心；12配置每64patch保存完整token/owner块，通过有界LRU流式比较全部原基线D物理锚点。旧Core固定基线与probe自基线分表；每偏移3患者等权，失support单列，新旧共同D覆盖整数必须相等。

B保留20状态、190共存对与210Core必要集，检查全部21945不同类型对：各≥285、共同≥250。即使B排除仍完成12几何。只有B留下可能对、C每shift一致率≥.80和共同覆盖≥.90、baseline及每shift小于3patch区域实际面积比例均值≤.35且任一患者≤.75、输入/核验完整时，执行其余353基线几何；否则not_run。若D执行，报告全356几何必要集和碎片化，不作全356逐位置旧新比较。

保持具体着色context、Q≥100及80%/70%固定分母。正面积、SSE下降、local-seed不变及3人面板通过均不能称Q、语义或OS通过。科学校准/语义/误差/充分独立重复人数继续null。

单worker起步、单核、库线程1、GPU=0、无参数stdin python；全树worker≤32及每PID≤200%。记录实际资源、逐PID和attempt，资源估计unknown不阻断。普通工程故障同配置恢复留痕，真实资源耗尽或用户停止则保留未完成。

交付新namespace标签/距离、必要几何、支持/迁移/集中度/12配置比较、未执行清单、数值与资源回执，以及V16_3G_PATCH_ASSIGNMENT_MECHANISM_REPORT.md、V16_3G_HANDOFF.md和decisions.json。v3正式采用=false、selected_G=null、唯一既有seed11不变；确认6全部WSI封存；不启动其他方法、V16-4/Freeze A/B、细胞/高阶motif/OQF/null/OS。完成后停止。
'''
    (c.ROOT/'protocol/V16_3G_EXECUTION_WORK_ORDER.md').write_text(work)
    for name in ('AGENTS.md','PROJECT_STATUS.md'):
        path=c.ROOT/name
        prefix=f'# V16-3G 已授权并登记一次冻结原型逐patch试验\n\n{stamp} 用户明确授权执行365份新分配、12份初始几何及条件性353份基线几何。见 [工作单](protocol/V16_3G_EXECUTION_WORK_ORDER.md)、[登记](protocol/registrations/{c.RUN_ID}.yaml)。完成核验、汇总与交付后停止；F历史false保持。原研究目标、具体着色context、Q≥100、单独80%/共同70%不变。v3正式采用=false、selected_G=null、唯一既有seed11及确认6全部WSI封存保持；不启动后续阶段。导航原文备份在provenance/{c.RUN_ID}/before/。下方均为历史导航。\n\n'
        temp=path.with_name(path.name+'.v16_3g.tmp'); temp.write_text(prefix+path.read_text()); temp.replace(path)
    return {'registered':True,'UTC':stamp,'run_id':c.RUN_ID}
