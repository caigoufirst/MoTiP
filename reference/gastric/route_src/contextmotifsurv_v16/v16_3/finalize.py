"""Assemble the authorized V16-3 handoff; never change final acceptance."""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from . import common as c
from . import frontend as f

def _table(columns, rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join('---' for _ in columns)+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])

def _yes(value):
    return '是' if value else '否'

def _number(value, digits=6):
    return '不可评价' if value is None else f'{float(value):.{digits}f}'

def finalize():
    conf=c.assert_authorized()
    boot=c.load_json(c.RESULT/'bootstrap/bootstrap_summary.json')
    spatial=c.load_json(c.RESULT/'spatial/spatial_summary.json')
    resource=c.load_json(c.RESULT/'verification/resource_audit.json')
    global_verify=c.load_json(c.RESULT/'verification/global_output_independent.json')
    diag_verify=c.load_json(c.RESULT/'verification/global_diagnostics_independent.json')
    shift_verify=c.load_json(c.RESULT/'verification/shift_frontend_independent/summary.json')
    space_verify=c.load_json(c.RESULT/'spatial_verification/latest_summary.json')
    chain_verify=c.load_json(c.RESULT/'spatial/prototype_chain_verification.json')
    local_verify=pd.read_csv(c.RESULT/'local_seed_fixed_global_results.tsv',sep='\t')
    visualization=c.load_json(c.RESULT/'visualization/visualization_summary.json')
    prior_status=yaml.safe_load((c.ROOT/'protocol/STATUS.yaml').read_text())
    fixed=c.fixed_six();ledger=[];attempts=[];acquisitions=[];encoders=[];locals_=[];diags=[]
    for b in range(100):
        value=c.load_json(c.RESULT/f'bootstrap/b{b:03d}/slot_summary.json')
        ledger.append({'kind':'bootstrap','task':f'b{b:03d}','status':value['status'],'attempt':value.get('attempt'),'output':value.get('output'),
                       'fit_success':value.get('fit_success',False),'failure_phase':value.get('failure_phase'),'failure_message':value.get('failure_message')})
    for row in fixed.itertuples():
        for seed in (23,37):
            task=f'local_seed/{row.wsi_id}/seed{seed:03d}';out=f.latest_completed(task)
            value=c.load_json(out/'local_fit_summary.json');locals_.append(value)
            ledger.append({'kind':'local_seed','task':task,'status':'complete','attempt':c.load_json(out/'attempt.json')['attempt'],'output':str(out)})
        for offset in f.OFFSETS:
            key=f.shift_key(offset)
            for kind,filename,target in [('acquisition','acquisition_summary.json',acquisitions),('features','encoder_summary.json',encoders),('local_shift','local_fit_summary.json',locals_)]:
                task=f'{kind}/{row.wsi_id}/{key}';out=f.latest_completed(task);value=c.load_json(out/filename);target.append(value)
                ledger.append({'kind':kind,'task':task,'status':'complete','attempt':c.load_json(out/'attempt.json')['attempt'],'output':str(out)})
    for seed in (23,37):
        task=f'global_diagnostic/seed{seed:03d}';out=f.latest_completed(task);diags.append(c.load_json(out/'diagnostic_summary.json'))
        ledger.append({'kind':'global_diagnostic','task':task,'status':'complete','attempt':c.load_json(out/'attempt.json')['attempt'],'output':str(out)})
    for directory in [c.RESULT/'frontend',c.RESULT/'spatial']:
        for path in directory.rglob('attempt.json'):
            attempts.append(c.load_json(path)|{'receipt_path':str(path)})
    failure_rows=[a for a in attempts if a['status']=='failed']
    registered_bootstrap=boot['registered_technical_conditions']
    aggregates=spatial['aggregates'];shifts=[a for a in aggregates if a['kind']=='shift']
    assert len(ledger)==168 and len(shifts)==3 and len(encoders)==18 and len(locals_)==30
    assert spatial['bootstrap_regions']==600 and space_verify['explicit_region_denominator']==648 and space_verify['explicit_geometry_denominator']==48
    completed = all(x['status']=='complete' for x in ledger) and spatial['status']=='complete'
    checks = {'global_independent':global_verify['all_passed'],'diagnostics_independent':diag_verify.get('all_passed',False),
              'local12_independent':len(local_verify)==12 and local_verify.verification_passed.astype(str).str.lower().eq('true').all(),
              'shift_frontend_independent':shift_verify['denominator']==18 and shift_verify['passed']==18 and shift_verify['status']=='passed',
              'spatial_independent':space_verify.get('all_passed',False) and space_verify['passed']==648 and space_verify['failed']==0 and space_verify['missing']==0,
              'prototype_chain_independent':chain_verify['all_passed'] and chain_verify['tables']==648,
              'resource_no_observed_violation':resource['no_observed_actual_resource_violation'],
              'owned_GPU_processes_released':resource['GPU'].get('final_owned_GPU_processes_released') is True,
              'visualization_complete_fixed_scope':not visualization['not_rendered_incomplete_modules']}
    # These are delivery-integrity checks, not new scientific acceptance gates.
    # Weak scientific metrics remain reportable; missing work or failed
    # implementation verification cannot be described as verified completion.
    if not completed or not all(checks.values()):
        raise RuntimeError(f'final delivery prerequisites incomplete: completed={completed}; checks={checks}')
    if any(a.get('status')=='running' for a in attempts):
        raise RuntimeError('cannot finalize while a registered frontend/spatial attempt is still running')
    resource_open=[identity for identity in resource.get('ongoing_or_unclosed_resource_intervals',[])
                   if not ('resource' in identity.lower() and 'audit' in identity.lower())]
    if resource_open:
        raise RuntimeError(f'final resource audit retains unclosed non-auditor task intervals: {resource_open}')
    if pd.Timestamp(resource['audit_UTC']) < pd.Timestamp(visualization['UTC']):
        raise RuntimeError('final resource audit predates delivered visualization; account for its completed PID before finalization')
    geometry_checks=spatial['all_geometry_area_conservation'] and spatial['all_geometry_mutual_exclusivity'] and spatial['all_region_area_conservation']
    if not geometry_checks:
        raise RuntimeError('saved spatial conservation/exclusivity evidence did not pass')
    c.write_tsv(c.MANIFEST/'final_task_ledger.tsv',ledger)
    c.write_tsv(c.MANIFEST/'all_attempts.tsv',pd.json_normalize(attempts))
    c.write_tsv(c.MANIFEST/'failed_attempts_preserved.tsv',pd.json_normalize(failure_rows))
    c.write_tsv(c.RESULT/'shift_acquisition_18.tsv',pd.DataFrame(acquisitions).drop(columns=['header','reason_counts_nonexclusive'],errors='ignore'))
    c.write_tsv(c.RESULT/'shift_encoder_18.tsv',pd.json_normalize(encoders))
    c.write_tsv(c.RESULT/'local_K50_30.tsv',pd.json_normalize(locals_))
    c.write_tsv(c.RESULT/'global_diagnostic_2.tsv',pd.json_normalize(diags))
    gates=dict(registered_bootstrap)
    baseline_aggregate=next(a for a in aggregates if a['kind']=='baseline')
    gates['baseline_small_regions']=baseline_aggregate['small_region_registered_conditions_pass']
    for row in aggregates:
        gates[f"small_regions/{row['kind']}/{row['variant']}"]=row['small_region_registered_conditions_pass']
    for row in shifts:gates[f"shift_agreement_coverage/{row['variant']}"]=row['shift_registered_conditions_pass']
    new_pixel_reads=sum(v['new_pixel_reads'] for v in acquisitions)
    extracted=sum(v['positions'] for v in encoders)
    bounded_pixels=resource['attempt_costs_including_failures']['bounded_compatibility_actual_pixel_reads']
    failed_pixels=resource['attempt_costs_including_failures']['failed_attempt_new_pixel_reads']
    scientific_failed_fits=sum(not bool(row.get('fit_success',True)) for row in ledger)
    bootstrap_failed_conditions=[key for key,value in registered_bootstrap.items() if not value]
    shift_failed_conditions=[row['variant'] for row in shifts if not row['shift_registered_conditions_pass']]
    spatial_small_table=_table(['空间范围','变体','小域患者均值','最差患者','已登记小域条件'],[
        [a['kind'],a['variant'],_number(a['patient_balanced_small_region_area_fraction']),_number(a['worst_patient_small_region_area_fraction']),_yes(a['small_region_registered_conditions_pass'])] for a in aggregates])
    baseline_geometry=pd.read_csv(c.RESULT/'spatial/geometry_summary_all48.tsv',sep='\t').query("kind=='baseline'")
    baseline_core_min=float(baseline_geometry.core_coverage.min());baseline_core_max=float(baseline_geometry.core_coverage.max())
    baseline_anchor_count=int(baseline_geometry.pixel_count.sum())
    source_local_min={seed:local_verify.loc[local_verify.local_seed.eq(seed)].sort_values('same_S_effective_area_agreement',kind='stable').iloc[0] for seed in (23,37)}
    resource_unknown_types=sorted({item['type'] for item in resource.get('unknowns',[])})
    gpu_resource=resource['GPU']
    gpu_peak_table=_table(['GPU UUID','自有进程峰MiB','卡总量峰MiB','Torch已分配峰GiB'],[
        [uuid,_number(gpu_resource['peak_owned_process_memory_MiB_by_UUID'].get(uuid),0),
         _number(gpu_resource['peak_allocated_card_total_memory_MiB_by_UUID'].get(uuid),0),
         _number(gpu_resource.get('peak_torch_allocated_GPU_bytes_by_UUID',{}).get(uuid)/2**30,3)
         if gpu_resource.get('peak_torch_allocated_GPU_bytes_by_UUID',{}).get(uuid) is not None else '未记录']
        for uuid in gpu_resource['production_allocation_UUIDs']])
    summary={'run_id':c.RUN_ID,'completed_UTC':c.now(),'status':'completed_registered_work','candidate_unchanged':conf['candidate'],
             'task_completion':{'bootstrap':100,'local_seed_K50':12,'global_diagnostic':2,'real_shift_grids':18,'shift_K50':18,'region_RAG_groups':648,'geometry100_groups':48,'anchor_comparisons':42},
             'new_shift_pixel_reads':new_pixel_reads,'new_shift_valid_UNI_features':extracted,'bounded_frontend_pixel_reads_all_attempts':bounded_pixels,
             'registered_technical_conditions':gates,'all_registered_technical_conditions_pass':all(gates.values()),'independent_verification':checks,
             'completed_authorized_work':completed,'bootstrap':boot,'spatial':spatial,'resource_audit':'verification/resource_audit.json',
             'engineering_failed_attempts':len(failure_rows),'scientific_failed_fits':scientific_failed_fits,'candidate_replacement':False,
             'geometry_coverage_acceptance_threshold':None,'geometry_coverage_status':'measured_threshold_unregistered',
             'execution_sequence_deviations':'verification/execution_sequence_deviations.json','execution_sequence_adjudication_pending':True,
             'ready_to_execute_V16_4':False,'recommendation':'return negative V16-3 stability evidence to controller; do not unseal or start V16-4; administrative V16-4 drafting only if separately directed',
             'final_tissue_acceptance':False,'selected_G':prior_status.get('selected_G'),'confirmation_access':False,'freeze_A_B':False,'cell_motif_OS':False}
    c.write_json(c.RESULT/'run_summary.json',summary)
    conditions=_table(['已登记条件','结果','是否达到'],[
        ['拟合成功≥95/100',f"{boot['fit_successes']}/100",_yes(gates['fit_success_at_least_95_of_100'])],['参考ARI中位数≥.70',_number(boot['ARI_median']),_yes(gates['ARI_median_at_least_0p70'])],
        ['参考ARI P10≥.50',f"{boot['ARI_P10']:.6f}",'是' if gates['ARI_P10_at_least_0p50'] else '否'],
        ['支持保留≥80/100',f"{boot['support_passes_denominator100']}/100",_yes(gates['support_at_least_80_of_100'])],['合法匹配保留≥80/100',f"{boot['matching_passes_denominator100']}/100",_yes(gates['matching_at_least_80_of_100'])],
        ['原网格小域患者均值≤.35且任一≤.75',f"{next(a for a in aggregates if a['kind']=='baseline')['patient_balanced_small_region_area_fraction']:.6f}",'是' if gates['baseline_small_regions'] else '否']])
    shift_table=_table(['真实偏移µm','患者等权agreement','共同coverage','agreement≥.80且coverage≥.90'],[
        [a['variant'],f"{a['patient_balanced_agreement']:.6f}",f"{a['patient_balanced_coverage']:.6f}",'是' if a['shift_registered_conditions_pass'] else '否'] for a in shifts])
    gpu=resource['GPU'];local_summary=pd.read_csv(c.RESULT/'local_seed_patient_equal_summary.tsv',sep='\t')
    local_all=local_summary[local_summary.evaluation_role=='all_fixed_six']
    local_table=_table(['局部seed','固定全局：六患者面积agreement','全局诊断：固定52896参考ARI','全局诊断：训练锁定面积agreement'],[
        [s,f"{float(local_all[local_all.local_seed==s].patient_equal_same_S_area_agreement.iloc[0]):.6f}",f"{d['ordinary_unweighted_reference_ARI']:.6f}",f"{d['training_aligned_reference_area_agreement']:.6f}"] for s,d in zip((23,37),diags)])
    report=f'''# V16-3 固定候选验证报告

V16-3登记任务已完成，关键实现独立核验通过；患者bootstrap未达到{len(bootstrap_failed_conditions)}项已登记稳定性条件，{len(shift_failed_conditions)}种真实偏移未达到已登记agreement/coverage联合条件。本轮证据不足以建议进入V16-4确认执行。唯一候选仍为 mean-only / within-WSI PCA32 / G20 / P356 / full seed11，不从任何扰动模型选替代候选。最终组织验收、selected_G、确认封存及Freeze A/B均不改变。

完成{boot['completed_slots']}/100 bootstrap、12/12原网格局部K50、2/2全局诊断、18/18真实偏移像素/QC/冻结UNI与K50。空间完成648组region/RAG、48组100µm几何、42组完整物理锚点比较。18新网格实际读取{new_pixel_reads:,}个界内视野，提取{extracted:,}个合格patch；另有界前端三次attempt共{bounded_pixels}次真实patch读取（两次失败{failed_pixels}次、恢复{bounded_pixels-failed_pixels}次）。无确认header/像素/特征读取，无细胞、motif、O/Q/F、null或OS。

## 事前登记与实现

本次专项授权在 `protocol/V16_3_EXECUTION_WORK_ORDER.md`、`configs/stages/{c.RUN_ID}.yaml`、`protocol/registrations/{c.RUN_ID}.yaml`单独登记。迁移及旧草稿execution_authorized=false保留为历史；更新前活动导航保存至 `provenance/{c.RUN_ID}/before/`。新机路径通过显式映射解析，不重跑迁移全审计/大缓存哈希链。

登记顺序存在两项偏差，详见 `reports/V16_3_EXECUTION_SEQUENCE_DEVIATIONS.md`：事前锁定了固定六张、原有效支持与全部像素中心的锚点规则，但逐WSI压缩索引在空间阶段物化，晚于首bootstrap fit；登记列出的 `physical_anchor_manifest.tsv` 是交付时新增索引，保留真实创建时间。工作单“所有物理锚点在首科学fit前落盘”的表述不符合该索引的实际时间，原文保留且在此纠正。旧缓存CPU拟合也与有界GPU兼容核验并行，未严格等待前端核验成功；18个真实偏移生产均在同配置有界前端通过后才启动。未改变锚点/患者/配置或重跑以改写顺序。该流程偏差交总窗口裁决，不等同于数值核验失败。

356开发患者按ID字典序锁定抽样；每槽RandomState(160300+b)抽356次，KMeans seed=170300+b。全部35,600抽序及100×356重数已在首fit前保存。唯一local键只一次，权重m/356×local实际面积/患者全部纳入WSI面积。逐槽重拟合全局weighted μ/σ，WSI自身均值按实际面积重新归一化；PCA仅方向学习使用WSI残差，实际KMeans/分配用全局中心投影。float64完整SVD32、G20 n_init20、lloyd、tol1e-4、max_iter300保持，无whitening/额外L2/种子搜索。

参考52896固定位置来自6名反复暴露旧参考，只评价不拟合。原seed11固定E为{len(boot['fixed_E'])}/20状态，患者均衡参考面积覆盖{boot['E_reference_area']:.6f}。匹配两侧≥100位置且≥2患者、整数Jaccard≥.50；最大合法匹配数后按左S顺序字典序最小右向量，unmatched末尾。支持与匹配分母始终100；ARI仅有限成功参考槽，n={boot['ARI_valid_n']}，h=(n−1)q线性分位。

## 患者bootstrap

{conditions}

R_match={boot['R_match_denominator100']:.6f}；匹配基线参考面积覆盖100槽均值{boot['matched_baseline_reference_area_mean_all100_failure_zero']:.6f}，匹配交集面积均值{boot['matched_intersection_reference_area_mean_all100_failure_zero']:.6f}。每槽支持state比例中位数{boot['slot_support_state_fraction_median_successful_fit']:.6f}，支持训练面积中位数{boot['slot_supported_training_area_median_successful_fit']:.6f}。支持要求固定≥10 unique local、≥72 unique患者、最大患者贡献≤.35；没有按抽后患者数降低72。所有20状态保留。{boot['fit_successes']}槽拟合成功，无补抽；弱指标属于真实稳定性结果。

全部bootstrap各回填同一固定六张并重建region/RAG，共600组。训练支持统计覆盖每槽抽中的完整开发集合；空间结果只覆盖固定六患者，不是356人全部空间验收。bootstrap未做100µm全几何，范围已登记为region/RAG。

## 局部与全局诊断

{local_table}

局部12fit复用原完整逐patch L2特征和原抽样manifest，没有同时重抽patch；K50无面积sample_weight；描述使用全部成员L2特征实际面积加权mean，不是中心、raw UNI mean或再次L2。原局部seed23最低患者为{source_local_min[23].patient_id}，same-S面积agreement={source_local_min[23].same_S_effective_area_agreement:.6f}；seed37最低患者为{source_local_min[37].patient_id}，值为{source_local_min[37].same_S_effective_area_agreement:.6f}。该部分没有登记独立agreement门，不套用shift门。上表局部指标来自固定六张空间患者；全局诊断参考指标来自另行固定的六名旧参考患者，二者人群与分母不同。

两槽同时替换三张training字典，353张其它训练WSI保持。三张old-reference扰动字典只评价；其它三旧参考保持。共享fit global seed11，training物理patch交叠学习并锁定匹配，再评价参考；没有按变动local_id或行号计算重叠。353未变WSI用等价local实际面积压缩，三张变动WSI按共同patch_id精确连接。两槽全部20状态保留并匹配，原始state用于region构建，训练映射只用于比较。不能与固定全局结果混报。

## 真实半格平移与空间

{shift_table}

每种偏移均为新的112µm视野、stride112µm、0.5µm/px、224² RGB，原QC与冻结UNI权重不变；本WSI局部seed11，冻结全局seed11只分配。不平移旧标签、不取最近中心、不重匹配S提高一致率。新网格QC后按原确定性规则在UNI/K50之前锁定fit sample。

原支持固定{baseline_anchor_count:,}个真实0.5µm像素中心，每点0.25µm²；以packed mask+transform+每patch计数无损登记。覆盖分母为原有效锚点、agreement分母为共同有效支持，按半开物理变换精确查询；患者内真实面积汇总后等权平均。逐WSI/患者/偏移表保留。各空间变体的小于3patch区域面积按同一已登记条件完整报告：

{spatial_small_table}

bootstrap每槽固定六张的小域均值、最差患者与阈值比较另见 `spatial/bootstrap_patient_balanced_regions.tsv`；没有登记“多少bootstrap槽必须达到小域条件”的总体验收规则，因此不另加100/100或80/100小域门。

同状态真实正长度四邻接成region，RAG须正共享长度；背景/QC孔洞/缺图/ROI外缘保留，不进行多数投票/小域吸收。每组交付patch→local→state→region链、region/RAG、真实边界类型及面积加权/最大原型距离，全部648组保留。

100µm按每个同region对的连续共享界面片段缓冲，多个不同片段重叠归歧义排除；单界面为interface；无缓冲且距状态/有效支持外缘>100µm为interior，其余外缘排除。采用像素方格边界的精确距离，不直接用像素中心EDT冒充。全部48组面积守恒与互斥通过，语义host/角色稳定及common-Core host稳定单列，避免大量exclusion一致掩盖Core弱点。

原六Core覆盖{baseline_core_min:.2%}–{baseline_core_max:.2%}，患者均值{baseline_aggregate['patient_balanced_100um_core_coverage']:.2%}。**100µm覆盖已测量，验收阈值未登记**；低覆盖交总窗口裁决，不临时创造阈值，也不借用下游Q条件。不将此项宣称完整空间或最终组织验收通过。

## 独立核验与恢复

100槽抽样/支持/参考ARI/合法匹配全数独立核验；固定b0/49/99独立重算scaler、WSI残差能量、投影与全部18100标签，未重复SVD/fit。局部12及偏移18全部标签、成员均值/总体std、面积、sample主键、L2和冻结S分配独立核验。新shift全部RGB的有效支持由独立公式核对，未新增UNI推理或WSI读取。

空间独立用真实mask重建接触与SciPy连通分量核对全部648组region/RAG；baseline6全部29.81亿真锚点token/support及面积计数守恒核对；48组各固定first/mid/last有效patch用独立双倍格方格距离/逐界面线段oracle，覆盖144patch，不冒充所有锚点的独立距离重算。18shift用独立半格片段交叠重算全部原锚点coverage/agreement。精确数值通过不等于病理语义准确。

首次两次有界前端在GPU-9b9d70f0-cf68-eb21-1b20-f97d13b84476上，8patch像素/QC均复现，但模型搬GPU发生CUDA timeout，无forward通过；两次attempt/traceback/CPU/RSS/像素成本完整保留。同步定位后在另一实时空闲GPU恢复同8patch配置通过，第三次同batch重放bitwise相同；与历史跨设备/批次raw UNI最大差4.11272e-6，仅作差异诊断。生产使用实时空闲GPU1/2各任务batch32并保存逐patch设备/批次，同batch重放通过。实际数值设置为模型float32、autocast=false、TF32=false及deterministic algorithms；配置和权重在18网格间固定。未重置失败卡、未改模型/QC/seed。

## 资源与剩余裁决

包括controller的保守独立PID并发峰{resource['CPU_concurrency_including_controllers_conservative']['peak']}≤32；每PID实测CPU峰{resource['peak_PID_CPU_percent_valid_intervals']:.2f}%≤200%，最大affinity {resource['max_PID_affinity_count']}核，所有已完成PID可用库线程记录均为1，原始comm/cmdline均python。GPU并发峰为{gpu_resource['peak_concurrent_UUIDs_including_engineering_intervals']}张，原始GPU Command仅python；实时空闲UUID和最终自有进程释放已核对，证据为 `{gpu_resource['final_host_release_snapshot']}`。累计监控区间CPU {resource['CPU_hours_measured_monitor_intervals']:.3f}小时，单PID峰RSS {resource['peak_PID_RSS_bytes']/2**30:.3f}GiB。该CPU总量截至 `{resource['audit_UTC']}`；终审自身末端与本交付进程的增量另由各自runtime summary留存，未伪称快照包含其未来成本。

{gpu_peak_table}

工程尝试及独立核验成本均保留；短端点CPU率保留null，失败前端GPU峰缺测保留unknown，不填0。资源审计未解决字段类别为 `{', '.join(resource_unknown_types) or '无'}`，其中当前auditor最终库线程/末端计数由其随后生成summary补证。失败回执 `manifests/{c.RUN_ID}/failed_attempts_preserved.tsv` 不改写；含前两次各8次像素读取的恢复成本见 `verification/resource_attempt_costs.tsv`。完整进程身份按资源文件+UTC区间区分，避免不同sandbox重复PID合并，详见 `verification/resource_process_intervals.tsv`。

最终GPU只读快照首次直接启动脚本因无可执行权限退出126，未启动Python/GPU计算；用bash执行同一启动器恢复。单独记录在 `logs/{c.RUN_ID}/final_gpu_snapshot_launch_recovery.json`，不计为科学fit或前端推理失败。

病理准确率未测、无人工评分；旧参考反复用于开发，全部356开发患者已暴露，P100外256人不构成独立验证。silhouette及来源压力的既有权衡仍在，状态重现不证明生物语义或OS关联，6张空间检查不证明全部患者泛化。确认6患者全部WSI持续封存，历史QC暴露事实不改写。

当前稳定性技术条件未全通过，建议总窗口先裁决负bootstrap证据与100µm低覆盖及未登记阈值。可以在另行指派下整理V16-4登记草案，但本结果不支持自动进入一次确认执行；确认指标/容差/不可评价/失败/一次裁决规则仍须事前锁定。本窗口不自行解封、不宣布最终组织验收、不修改selected_G=null、不进入细胞/motif/OS或Freeze A/B。

交付索引：`reports/V16_3_HANDOFF.md`、`results/{c.RUN_ID}/run_summary.json`、`visualization/index.html`；所有精确结果、失败与资源账本在本namespace，原历史资产只读。
'''
    (c.ROOT/'reports/V16_3_VALIDATION_REPORT.md').write_text(report)
    handoff=f'''# V16-3 总窗口交付

登记工作已完成；bootstrap {len(bootstrap_failed_conditions)}项稳定性条件未通过，{len(shift_failed_conditions)}种真实偏移未达到已登记联合条件。候选仍为I full seed11，确认全部WSI未解封。

- 科学报告：`reports/V16_3_VALIDATION_REPORT.md`。
- 交互浏览页：`results/{c.RUN_ID}/visualization/index.html`；精确表优先于网格色块示意。
- 工作单/配置/事前登记：`protocol/V16_3_EXECUTION_WORK_ORDER.md`、`configs/stages/{c.RUN_ID}.yaml`、`protocol/registrations/{c.RUN_ID}.yaml`。
- 抽样与固定E：`manifests/{c.RUN_ID}/bootstrap_draws.tsv`、`bootstrap_multiplicity.tsv`、`fixed_E.tsv`；原物理锚点见`spatial_original_anchors/`。
- 100槽与模型：`results/{c.RUN_ID}/bootstrap/100_slot_fit_ledger.tsv`、`100x20_reference_matching.tsv`及每槽receipt指定的`attemptNN/`；固定分母100。
- 局部/重拟合/偏移分表：`local_seed_fixed_global_results.tsv`、`global_diagnostic_2.tsv`、`shift_acquisition_18.tsv`、`shift_encoder_18.tsv`、`local_K50_30.tsv`。
- 空间：`spatial/region_summary_all48.tsv`、`bootstrap_region_summary_all600.tsv`、`geometry_summary_all48.tsv`、`anchor_comparison_all42.tsv`、`patient_balanced_spatial_metrics.tsv`及全部648组字典键/region/RAG/原型距。
- 独立核验（均相对`results/{c.RUN_ID}/`）：`verification/global_output_independent.json`、`verification/global_diagnostics_independent.json`、`local_seed_fixed_global_results.tsv`、`verification/shift_frontend_independent/summary.json`、`spatial_verification/latest_summary.json`。
- 资源与恢复：`results/{c.RUN_ID}/verification/resource_audit.json`、同目录`resource_attempt_costs.tsv`，`manifests/{c.RUN_ID}/failed_attempts_preserved.tsv`、`logs/{c.RUN_ID}/resources/`和GPU原始监控。
- 核验说明：`reports/V16_3_FRONTEND_INDEPENDENT_VERIFICATION.md`、`reports/V16_3_SPATIAL_INDEPENDENT_VERIFICATION.md`；原型距离与四层键链见`results/{c.RUN_ID}/spatial/prototype_chain_verification.json`。
- 流程偏差：`reports/V16_3_EXECUTION_SEQUENCE_DEVIATIONS.md`。锚点规则事前锁定，但逐WSI索引晚于首fit；旧缓存CPU fit与有界GPU核验并行。真实偏移生产全部在前端通过后，原登记/时间回执未改写。

实际完成：{boot['completed_slots']} bootstrap、12局部、2全局诊断、18真实网格/UNI/K50、648 region/RAG、48几何、42全锚点比较。科学fit失败{scientific_failed_fits}；工程失败attempt {len(failure_rows)}次且同配置恢复，原记录保留。

ARI中位数{boot['ARI_median']:.6f}，P10 {boot['ARI_P10']:.6f}；支持{boot['support_passes_denominator100']}/100、匹配{boot['matching_passes_denominator100']}/100，R_match {boot['R_match_denominator100']:.6f}。原六小域条件达到：{_yes(gates['baseline_small_regions'])}。全部空间变体小域与shift每偏移结果见科学报告，bootstrap槽小域比较仅诊断，不新增通过槽数门。100µm覆盖已测量但阈值未登记，不能称完整组织验收。病理/来源/外推限制保持。

{shift_table}

资源审计包含controller，并发峰{resource['CPU_concurrency_including_controllers_conservative']['peak']}、perPID CPU峰{resource['peak_PID_CPU_percent_valid_intervals']:.2f}%、RSS峰{resource['peak_PID_RSS_bytes']/2**30:.3f}GiB，GPU并发峰{gpu_resource['peak_concurrent_UUIDs_including_engineering_intervals']}且自有GPU进程已释放。失败成本及unknown均单列保留；快照之后的审计/交付小额成本见各自runtime summary。

总窗口需裁决负稳定性与100µm低Core覆盖。当前不建议启动V16-4；若只准备文书，仍需另行派工。V16-4、确认访问、细胞/motif/OS和Freeze A/B均未授权；selected_G最终验收状态保持null。
'''
    (c.ROOT/'reports/V16_3_HANDOFF.md').write_text(handoff)
    active={'task':'V16-3','run_id':c.RUN_ID,'status':'completed_awaiting_controller_adjudication','execution_authorized':True,'authorized_scope_completed':True,'report':'reports/V16_3_VALIDATION_REPORT.md','handoff':'reports/V16_3_HANDOFF.md','new_work_not_auto_authorized':True,'V16_4_execution_authorized':False,'confirmation_access_authorized':False,'analysis_authorized':False}
    (c.ROOT/'protocol/ACTIVE_WORK_ORDER.yaml').write_text(yaml.safe_dump(active,sort_keys=False,allow_unicode=True))
    status=yaml.safe_load((c.ROOT/'protocol/STATUS.yaml').read_text());status['v16_3_execution']=active
    status['stage_status']['V16-3']={'execution_status':'complete_registered_work_negative_stability','engineering_status':'independent_verification_passed','measurement_status':'complete_fixed_scope','run_authorized':False,'result':f'results/{c.RUN_ID}/run_summary.json','all_registered_technical_conditions_pass':bool(all(gates.values())),'geometry_coverage_threshold':None}
    status['real_tissue_execution_authorized']=False
    status['next_action']='controller_adjudicate_V16_3_negative_stability_and_unregistered_geometry_coverage'
    (c.ROOT/'protocol/STATUS.yaml').write_text(yaml.safe_dump(status,sort_keys=False,allow_unicode=True))
    intro=f'''# V16-3 已交付，等待总窗口裁决

本次授权任务已完整完成：{boot['completed_slots']}患者bootstrap、12局部seed、2全局诊断、18真实偏移、648region/RAG、48几何。独立实现核验通过，bootstrap ARI中位数{boot['ARI_median']:.6f}、支持{boot['support_passes_denominator100']}/100、匹配{boot['matching_passes_denominator100']}/100，{len(bootstrap_failed_conditions)}项登记稳定性条件未达。100µm覆盖已测量、阈值未登记。报告 `reports/V16_3_VALIDATION_REPORT.md`，交付 `reports/V16_3_HANDOFF.md`。唯一候选保持I full seed11，selected_G最终验收状态保持原值，确认6患者全部WSI封存；V16-4/细胞/motif/OS/Freeze A/B未授权。以下旧活动段落保留为历史。

'''
    for name in ['AGENTS.md','PROJECT_STATUS.md']:
        path=c.ROOT/name
        previous=path.read_text()
        if not previous.startswith('# V16-3 已交付，等待总窗口裁决'):
            path.write_text(intro+previous)
    snapshot=c.ROOT/'provenance'/c.RUN_ID/'delivered_code'
    for path in (c.ROOT/'src/contextmotifsurv_v16/v16_3').glob('*.py'):
        target=snapshot/path.relative_to(c.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    for path in (c.ROOT/'scripts').glob('*v16_3*'):
        if path.is_file():
            target=snapshot/path.relative_to(c.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    return summary
