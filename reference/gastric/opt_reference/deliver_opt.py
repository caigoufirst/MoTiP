"""OPT6 deliverables and explicit stop; never starts another experiment."""
from common import *
import html,base64,platform,shutil,importlib.metadata

def main():
    stages={s:read(OUT/(s+'_COMPLETE.json')) for s in ['OPT0','OPT1','OPT2a','OPT2b','OPT3','OPT4','OPT5']};counts=read(RUN/'STATE_COUNTS.json');protocol=read(RUN/'validation/PROTOCOL_AUDIT.json');raw=read(OUT/'RAW_IMAGE_CHAIN.json');targets=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets'];ci=frame(OUT/'DESCRIPTIVE_INTERVALS.tsv');sens=frame(OUT/'OPT3_SENSITIVITY_SUMMARY.tsv');fact=frame(OUT/'OPT4_PATIENT_RESPONSES.tsv');pair=frame(OUT/'OPT5_PAIRED_RESPONSES.tsv');bal=frame(OUT/'OPT2b_BALANCE.tsv');dose=frame(OUT/'OPT2a_DOSE_SUMMARY.tsv');ranges=frame(OUT/'ALL_RANGE_SUMMARIES.tsv')
    validation=[]
    for p in sorted((RUN/'validation').glob('*.json')):
        if p.name in ['PROTOCOL_AUDIT.json'] or p.name.endswith('_FAILED.json'):continue
        data=read(p)
        if 'passed' in data and 'saved_states' in data and 'forwards' in data:validation.append(dict(path=str(p.relative_to(RUN)),passed=data['passed'],independent_forwards=len(data.get('forwards',[])),states=len(data.get('saved_states',[]))))
    range_audit=read(RUN/'validation/INPUT_RANGE_AUDIT.json');expected=6+stages['OPT3']['patients_selected']+20+stages['OPT5']['patients_selected'];allpassed=protocol['passed'] and range_audit['passed'] and len(validation)==expected and all(r['passed'] for r in validation)
    complete=dict(at=now(),stage='OPT6',status='completed_with_raw_branch_blocked' if allpassed else 'completed_negative',technical_saved_asset_checks_passed=allpassed,raw_image_to_feature_verified=False,feature_to_risk_verified=stages['OPT1']['feature_to_risk_verified'],raw_branch_status='blocked_asset',all_scientific_modules_finished=all(stages[s]['patients_selected']==stages[s]['patients_completed'] for s in ['OPT3','OPT4','OPT5']),module_statuses={s:v['status'] for s,v in stages.items()},independent_programs=['code/validate_saved.py','code/validate_saved_design.py','code/validate_protocol.py'],independent_receipts=validation,protocol_checks=protocol['checks'],state_counts=counts,scientific_positive_result_required=False,independent_external_validation=False,stop_after='OPT6',automatic_next_experiment=False,artifact_packaging_complete=False)
    js(RUN/'VALIDATION_COMPLETE.json',complete);js(OUT/'VALIDATION_COMPLETE.json',complete)
    if not allpassed:raise RuntimeError('Independent acceptance incomplete; retain current artifacts and finish validation, no new experiments')
    cpp=Path('/data1/yixuandai/baseline_motif_identification_efficiency_v1_21_20261019_004333/code/native/graph_kernel.cpp');shutil.copy2(track(cpp),RUN/'code/native/graph_kernel.cpp')
    packages=sorted({(d.metadata['Name'],d.version) for d in importlib.metadata.distributions() if d.metadata['Name']},key=lambda p:p[0].lower());(RUN/'ENVIRONMENT_LOCK.txt').write_text('Python '+sys.version+'\nExecutable '+sys.executable+'\nPlatform '+platform.platform()+'\n\n'+'\n'.join(name+'=='+version for name,version in packages)+'\n')
    # Keep legacy exposure snapshot and append verified frozen model partitions for all source patients.
    from repository import Repository
    ds=Repository();exposure=[]
    for r in ds.cases.itertuples():
        if r.cohort!='development48' and r.patient_id not in read(OUT/'OPT2a_COMPLETE.json')['changed_at_main_setting'] and r.patient_id not in set(frame(OUT/'OPT2a_PATIENT_SUMMARY.tsv').patient_id):continue
        for key,b in ds.bundles.items():exposure.append(dict(patient_id=r.patient_id,wsi_id=r.wsi_id,source_id=r.source_id,cohort=r.cohort,model_identity='%s/%s/slot25'%(key[1],key[2]),historical_row_index=int(r.row_index),training_row=int(r.row_index) in set(b['training_rows']),test_row=int(r.row_index) in set(b['test_rows']),reused_historical_development_or_evaluation=True,independent_external=False,prior_response_exposure='previous development / motif perturbation work; original role and prior exposure fields retained in actual_cases.tsv'))
    save('EXPOSURE_AUDIT_VERIFIED_MODELS.tsv',exposure);shutil.copy2(OUT/'EXPOSURE_AUDIT_VERIFIED_MODELS.tsv',RUN/'EXPOSURE_AUDIT.tsv')
    cfg=read(RUN/'protocol/OPT1_CONFIG.json');cfg['status']='executed_completed_OPT6_with_raw_branch_blocked';cfg['execution_status']='completed_OPT6_stop';cfg['run_root']=str(RUN);cfg['completed_at']=now();cfg['actual_execution_resources']=dict(max_cpu_workers=32,user_authorized=True,capacity_gate='results/RESOURCE_GATE_WORKERS32.json',numeric_library_threads=1,HiGHS_internal_threads='not independently instrumented');js(RUN/'CONFIG.json',cfg)
    status=[dict(stage=s,status=v['status'],evidence=str((OUT/(s+'_COMPLETE.json')).relative_to(RUN))) for s,v in stages.items()]+[dict(stage='OPT6',status='completed',evidence='VALIDATION_COMPLETE.json')];save('STAGE_STATUS.tsv',status)
    paragraphs=[]
    def add(t):paragraphs.append(t)
    add('OPT1 方法优化与有限科学补充：实际执行报告\n执行目录：'+str(RUN)+'\n完成时间：'+now())
    add('范围：本轮只使用历史开发池48人和历史优化池30人；原总方案、外部协议及定稿图表保持只读。历史病例重用、ID别名与本轮描述性区间均不构成新外部验证。完成OPT6即停止。')
    add('资源：初始最多2个CPU worker；六例工程验收与容量门通过后增至4，再按用户明确授权及内存/存储门增至32。NumPy/BLAS/Arrow数值线程为1。HiGHS内部线程未独立计量，不能从OMP/BLAS环境推断为1；求解器使用threads=0、parallel=choose默认选项，已在证书中纠正元数据，未重复求解。')
    add('OPT0：核验计划资产哈希、原始病例/图/特征与真实模型分区，固定原生S00—S19、slot25四个模型、种子、预算和停止条件。每批新响应之前均保存病例、原始足迹、完整操作、模型、软件和分析LOCK。')
    e=stages['OPT1'];add(f"OPT1：6/6历史anchor的显式输入接口、原ID/新别名、6份旧非零掩膜和6次独立实际恢复完成；独立程序重读保存资产并复核冻结前向。覆盖拆分、合并及跨窗口。feature_to_risk_verified={e['feature_to_risk_verified']}。raw_image_to_feature_verified=False：本地UNI2-h权重哈希与登记一致，但NVIDIA驱动不可用；原协议CUDA条件不满足，实际原图编码0块。固定32个待核查patch ID已保存。")
    add('显式接口另以同6例原始特征核对仅含feature_row/patch_id的映射输入，不提供历史状态标签作赋值oracle；最近与次近原型状态逐块精确一致。该检查新模型前向0、非原始状态0。可迁移示例见datasets/explicit_inputs_direct；临床、支持、MPP、窗口与冻结字典仍需显式提供。')
    add('工程性能只作诊断：分开记录加载/状态赋值、父区域、全窗口C/P、motif枚举、汇总、前向和写盘；OS页缓存未清空，几何缓存复用。旧路径计时从已加载Source开始，新显式路径计时包含显式加载和赋值；不据总时长作同工作量加速结论。采用显式接口作为迁移准备；全SVS端到端及吞吐仍未验收。')
    a=stages['OPT2a'];add(f"OPT2a：450/450原M设置和掩膜面积精确重放。后续仍能容纳候选37个设置，其中8个原无动作。患者内先平均5剂量×3种子，再患者等权：利用率{a['mean_utilization_old']:.6%}→{a['mean_utilization_new']:.6%}；无动作{a['old_no_action']}/450→{a['new_no_action']}/450。整数/有理数预算、嵌套和一原parent一候选全部通过，预定OPT5门槛通过。预算改善不代表风险效率更优。")
    add('逐剂量保留改善与退化：\n'+dose.to_string(index=False))
    add('整体利用率患者配对差的中位数为0；描述性95%区间与逐剂量区间如下。最高剂量q=.025平均利用率由65.0139%降至64.8833%；不能称各剂量均改善。\n'+ci[ci.stage.eq('OPT2a')].to_string(index=False))
    l=stages['OPT2b'];cert=l['certificate'];add(f"OPT2b：固定25名完整L支持者、原五种子、完整查询槽和全部{len(bal)}个协变量。仅做元数据优化；新L编辑/解码/风险均0。最大绝对标准化差旧版{abs(bal.old_standardized_difference).max():.6f}，候选版{abs(bal.new_standardized_difference).max():.6f}（门槛0.2）。独立重算合法性与平衡通过。求解耗时{cert['seconds']:.3f}s，状态为{cert['message']}，incumbent目标{cert['objective']:.6f}、dual bound {cert['mip_dual_bound']:.6f}；可行性已证实，最优性未证实。时间用尽后未启动第二阶段或追加求解。L_balance值得作为未来另行冻结的设计候选；旧L结论和外部主协议保留。")
    add('OPT3：C02与PCP各10个预选患者—任务单元，V0/V05/V10全部保留在分母。近原型边界状态变化是确定性判定歧义压力测试，不是已校准的扫描/染色误差。每变体按真实组织面积上限取最长前缀；全标签编辑均完整重建。目标/角色跟踪使用固定原足迹、双向≥0.9与一对一映射；丢失、无动作及NA未当作零效应。响应均为编辑变体相对自己的未编辑变体，基线漂移另列。')
    add(sens.to_string(index=False))
    add('OPT3的患者描述性区间（每任务单独统计；NA不进入有效响应差，但始终留在预选分母）：\n'+ci[ci.stage.eq('OPT3')].to_string(index=False))
    add('OPT3能界定当前实例解释对状态判定的适用条件与失败边界；不能从保留子集或小样本方向一致率推断普遍可靠性。此次测试建议保留为方法敏感性附录，同时明确全预选分母与合法响应分母。')
    add('OPT4：固定20名旧开发患者，每人一个原始PCC实例，实际实现PCC/0CC/PCP/0CP。两条物理边按原关系条件作用于全部共享窗口；双操作交换顺序一致。完整输入、目标及连带结构和分块η贡献已重测。主要量I_eta=(η11−η01)−(η10−η00)。')
    fci=ci[(ci.stage=='OPT4')&ci.metric.isin(['E_CC','E_CP','I_eta','risk730_interaction_pp'])];add(fci.to_string(index=False))
    rev=fact.groupby('model_identity').direction_reversal.sum();add('逐患者方向反转人数：'+str(rev.to_dict())+'。来源整簇敏感性及逐来源方向另表保存；来源代码不自动等于独立医院。可解释同实例背景关系下的条件模型效应，不能称单一motif排他因果、已实现几何组织改造或生物学因果。建议以η与完整贡献账本作为图5拟补内容。')
    add('OPT5：通过无响应门槛后，仅固定q=.005、seed20261015的6名物理选择不同者做新旧M配对，不扩到10人，不重算五剂量B。新旧实际面积并列，差异不能全归于纯选址。\n'+pair.to_string(index=False))
    add(ci[ci.stage.eq('OPT5')].to_string(index=False))
    add('OPT5只评估有限设置的可实施性与响应代价，不能据此宣告新版风险效率或整体方法优越。预算装入规则可保留为开发版本；500例仍按原冻结M/W及原L主协议执行，新版本须在外部响应前另立固定版本。')
    add('6例M_pack中5份为实际新掩膜，1份与已存历史完整状态逐项同一，仅作只读引用；独立验收仍重读该保存资产。原M另有2例合法无动作基线、4份非零重放。所有6例均完成实际恢复。CT配对均值−0.004319，T配对均值−0.009955且其描述性区间跨0；两例新面积还低于旧面积。')
    if len(ranges):
        rg=ranges.groupby(['stage','model_identity']).agg(states=('mask_id','size'),baseline_outside=('before_any_outside','sum'),after_outside=('after_any_outside','sum'),newly_outside=('newly_any_outside','sum'),within_both=('both_before_after_within_range','sum')).reset_index();rg.to_csv(OUT/'RANGE_SUMMARY_BY_MODULE.tsv',sep='\t',index=False);add('冻结输入范围：基线已越界、测量引起的变化及附加干预新增越界分别保存；未剪裁或扩大边界。空共同范围集为NA，不能用小的越界贡献消除全输入支持不足。\n'+rg.to_string(index=False))
    common_range=frame(OUT/'COMMON_RANGE_SUMMARY.tsv');add('完整比较的患者共同范围分母：OPT3及OPT5均为空集，范围内结果为NA。OPT4四格共同集仅CT 2/20、T 5/20，均值分别−0.000138、−0.000532；该少量子集不升级全样本解释。这里使用各对应训练输入的边际min/max，范围内也不代表联合分布支持充分。\n'+common_range.to_string(index=False))
    add('失败与重试：早期5名OPT3患者在独立全枚举/恢复时暴露旧PatientGraph序列化复制丢失kernel句柄的问题；保留全部FAILED资产及原调用日志，修复运行时复制后仅重跑相同锁定病例、目标和操作，现均完成。另一次元数据选址实现改写发生于目标锁定与新响应前，未更换规则；末端验收脚本一次把baseline目录误写作original，修正后只重读保存资产，没有新增实验或模型调用。科学重复构建20次、重复模型调用30次均独立计入，不以去重隐去。实现修正记录见logs。')
    add('状态与实际调用：\n'+json.dumps(counts,ensure_ascii=False,indent=2))
    add('独立验收：保存状态的离散计数/支持、完整连续输入、独立冻结前向、实际恢复、η账本、四状态、预算、模型/时间锁与历史哈希已复核。原图编码链路仍为blocked_asset；所有其他预定模块完成。\n不启动后备桥接、结构目的新选址、通用标签增量引擎、新拟合、外部患者或医生核验。未修改历史验收、总方案、外部协议和定稿五图四表。停止于OPT6。')
    add('验收实现范围：2/3节点关系及空间组合作独立完整枚举；4—6节点AP的全部保存实例重新汇总计数与机会数，每个状态每阶固定前三个实例另用独立Python规范化核对，且冻结原生核身份保持。关系增量另与全窗口重新枚举对照。AP规范化的独立Python复核为固定样本，并非全部AP实例的第二套规范化实现；不扩大这一验收声明。原生核源码和二进制均交付，环境版本见ENVIRONMENT_LOCK.txt。')
    evidence={
        'A01':'validation/PROTOCOL_AUDIT.json; results/PROTECTED_START.tsv; inputs_manifest.json',
        'A02':'STATE_COUNTS.json; results/ALL_EXECUTION_EVENTS.parquet',
        'A03':'locks; validation/PROTOCOL_AUDIT.json',
        'A04':'protocol/MODELS.tsv; validation/PROTOCOL_AUDIT.json',
        'A05':'results/OPT1_COMPLETE.json; results/OPT1_DIRECT_MAPPING_COMPLETE.json; validation/engineering_*.json',
        'A06':'results/RAW_IMAGE_CHAIN.json',
        'A07':'validation/SAVED_DESIGN_AUDIT.json; results/OPT2a_450_SETTINGS.tsv',
        'A08':'validation/SAVED_DESIGN_AUDIT.json; locks/OPT2a_SELECTIONS_LOCK.json',
        'A09':'validation/PROTOCOL_AUDIT.json; results/OPT2a_COMPLETE.json',
        'A10':'validation/SAVED_DESIGN_AUDIT.json; results/OPT2b_CANDIDATE_COVERAGE.tsv',
        'A11':'validation/PROTOCOL_AUDIT.json; results/OPT2b_SOLVER_CERTIFICATE.json',
        'A12':'validation/SAVED_DESIGN_AUDIT.json; datasets/OPT3/*/*_MEASUREMENT.npz',
        'A13':'validation/SAVED_DESIGN_AUDIT.json; results/OPT3_TARGET_TRACKING.tsv',
        'A14':'validation/SAVED_DESIGN_AUDIT.json; results/OPT3_PATIENT_RESPONSES.tsv',
        'A15':'validation/SAVED_DESIGN_AUDIT.json; validation/OPT4_*.json',
        'A16':'validation/SAVED_DESIGN_AUDIT.json; logs/events_OPT4_*.jsonl',
        'A17':'validation/engineering_*.json; validation/OPT3_*.json; validation/OPT4_*.json; validation/OPT5_*.json',
        'A18':'validation/PROTOCOL_AUDIT.json; results/ALL_BLOCK_LEDGERS.tsv',
        'A19':'validation/SAVED_DESIGN_AUDIT.json; validation/*_TCGA-*.json',
        'A20':'results/OPT3_SENSITIVITY_SUMMARY.tsv; results/DESCRIPTIVE_INTERVALS.tsv; validation/SAVED_DESIGN_AUDIT.json',
        'A21':'results/COMMON_RANGE_SUMMARY.tsv; results/ALL_RANGE_SUMMARIES.tsv; results/INPUT_SUPPORT_CONTRIBUTIONS.tsv',
        'A22':'STATE_COUNTS.json; validation/PROTOCOL_AUDIT.json',
        'A23':'code/validate_saved.py; code/validate_saved_design.py; code/validate_protocol.py; validation',
        'A24':'DATASET_MANIFEST.json; validation/ARTIFACT_MANIFEST_AUDIT.json; PAPER_UPDATE_PROPOSAL.tsv; EXTERNAL_HANDOFF.txt'}
    evidence['A21']+='; validation/INPUT_RANGE_AUDIT.json';complete['independent_input_range_audit']='validation/INPUT_RANGE_AUDIT.json';complete['independent_programs'].append('code/validate_range_support.py');js(RUN/'VALIDATION_COMPLETE.json',complete);js(OUT/'VALIDATION_COMPLETE.json',complete)
    acceptance=frame(RUN/'protocol/OPT1_ACCEPTANCE.tsv');acceptance['outcome']=['blocked_asset_allowed_separate_chain' if i=='A06' else 'passed' if i!='A24' else 'pending_final_artifact_hash_pass' for i in acceptance.id];acceptance['evidence']=acceptance.id.map(evidence);acceptance.to_csv(RUN/'ACCEPTANCE_RESULTS.tsv',sep='\t',index=False)
    text='\n\n'.join(paragraphs)+'\n';(RUN/'RESULTS.txt').write_text(text)
    figsections=''
    for p in sorted((RUN/'figures').glob('G*.png')):figsections+=f'<figure><img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" alt="{html.escape(p.stem)}"><figcaption>{html.escape(p.stem)} · <a href="figures/{p.stem}.svg">SVG</a></figcaption></figure>'
    tables=''
    for title,path in [('逐患者 OPT3','OPT3_PATIENT_RESPONSES.tsv'),('逐患者 OPT4','OPT4_PATIENT_RESPONSES.tsv'),('M_pack 配对','OPT5_PAIRED_RESPONSES.tsv')]:tables+='<details><summary>'+title+'</summary><a href="results/'+path+'">下载源数据</a>'+frame(OUT/path).to_html(index=False,classes='data',border=0)+'</details>'
    body=''.join('<p>'+html.escape(p).replace('\n','<br>')+'</p>' for p in paragraphs)
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OPT1 实际执行报告</title><style>body{font:15px/1.65 system-ui,sans-serif;max-width:1240px;margin:32px auto;padding:0 22px;color:#172d36;background:#f6f8f8}p{white-space:normal;overflow-wrap:anywhere}figure{background:white;padding:14px;margin:30px 0;border:1px solid #dde4e6}img{width:100%;height:auto}details{overflow:auto;background:white;padding:16px;margin:14px 0}td,th{text-align:left;padding:7px;border-bottom:1px solid #e1e6e8;white-space:nowrap}summary{cursor:pointer;font-weight:bold}input{padding:9px;width:300px}a{color:#087f78}header{border-bottom:3px solid #087f78}</style><header><h1>OPT1 方法优化与有限科学补充</h1><p>实际执行 · 独立验收 · OPT6 停止</p><a href="RESULTS.txt">完整文本报告</a> · <a href="VALIDATION_COMPLETE.json">独立验收</a> · <a href="EXTERNAL_HANDOFF.txt">外部移交</a></header>'+figsections+'<input id="filter" placeholder="输入患者 ID 筛选展开表格">'+tables+'<details><summary>完整报告与限制</summary>'+body+'</details><script>document.getElementById("filter").addEventListener("input",e=>{const q=e.target.value.toLowerCase();document.querySelectorAll("table.data tbody tr").forEach(r=>{r.style.display=r.textContent.toLowerCase().includes(q)?"":"none"})});</script></html>'
    (RUN/'RESULTS.html').write_text(page)
    proposal=[dict(target='表2/方法补充',candidate_update='M_pack_v1 450设置整数预算、利用率及各剂量退化',source='results/OPT2a_450_SETTINGS.tsv; figures/G1_budget.svg',preserve='旧M/W与B五剂量结论',limit='预算利用不等于风险效率'),dict(target='表2/对照设计补充',candidate_update='L_balance 25人固定完整槽可行匹配与最优性未知',source='results/OPT2b_SELECTED_MATCHES.tsv; figures/G2_matching_interface.svg',preserve='旧L不平衡及原A同权限增益未确立',limit='零新L响应；不得替换外部协议'),dict(target='表4/补充图',candidate_update='固定足迹的状态判定压力测试、目标留存和NA分母',source='results/OPT3_PATIENT_RESPONSES.tsv; figures/G3_assignment_sensitivity.svg',preserve='原论文框架',limit='非校准测量误差；小样本旧开发'),dict(target='图5拟补',candidate_update='同实例四状态、I_eta和目标/连带贡献',source='results/OPT4_PATIENT_RESPONSES.tsv; figures/G4_same_instance.svg',preserve='不直接改定稿图5',limit='条件模型解释；非几何/生物学因果'),dict(target='方法补充/表4候选',candidate_update='门槛触发后6例M_pack新旧配对及面积代价',source='results/OPT5_PAIRED_RESPONSES.tsv; figures/G5_mpack_paired.svg',preserve='五剂量B及旧版本身份',limit='单设置描述性开发验证'),dict(target='外部方法准备',candidate_update='显式ID接口通过、raw链路blocked',source='datasets/explicit_inputs; results/RAW_IMAGE_CHAIN.json',preserve='500例原外部主协议和24例医生盲核计划',limit='别名不是外部患者验证')];save('PAPER_UPDATE_PROPOSAL.tsv',proposal);shutil.copy2(OUT/'PAPER_UPDATE_PROPOSAL.tsv',RUN/'PAPER_UPDATE_PROPOSAL.tsv')
    handoff='''外部移交：OPT1补充执行结束，停止于OPT6。
已验证：6名历史anchor的显式manifest→冻结特征状态赋值→全父区域/C/P/motif→完整输入→slot25 CT/T风险；原ID与别名等价，6份历史非零掩膜及实际恢复、独立保存资产验收。
未验证：真实新患者、完整SVS端到端、外部临床字典映射及500例吞吐。原图链路因原协议CUDA驱动条件不可用而blocked_asset；本地UNI2-h权重与登记SHA一致，0块实际编码，未以历史embedding代替。固定32 patch清单见RAW_IMAGE_CHAIN.json。
接口：code/infer_explicit.py 接收显式manifest，禁止历史graph/input缓存读取及历史ID/row_index回退。无需历史状态oracle的manifest示例见datasets/explicit_inputs_direct，仅提供feature_row/patch_id映射；支持/MPP=.5/窗口、特征、冻结临床age/male/stage和资产身份均显式提供。historical_trace字段只溯源。生产外部映射仍需在新响应前核对。
模型：slot25 CT/EXT16与T/EXT16仅用于C02；CT/CLOSURE_FULL111与T/CLOSURE_FULL111用于三角、PCP组织编辑与M_pack。权重、上游backbone、临床与基线生存冻结；20原型为seed011，保留S00—S19原生编码。完整模型和投影哈希见protocol/MODELS.tsv、inputs_manifest.json。
运行：初始2个worker以内，经工程验收、容量门和用户32 CPU worker授权后逐级升至32，数值库线程1；HiGHS内部线程数未独立计量，不能声称为1。峰值内存与分段耗时见各PERFORMANCE.json。全C/P重建为主要成本；不宣称统计加速。容量门见RESOURCE_GATE_SCIENCE.json与RESOURCE_GATE_WORKERS32.json，至少预留20GB并满足1.2倍写入估计。数据依赖须按DATASET_MANIFEST.json和EXTERNAL_DEPENDENCIES.tsv迁移，避免将旧绝对路径误当已迁移资产。
版本：保留原M/W、原L、旧A未确立与原B范围共同集空的结论。M_pack_v1和L_balance均是历史病例开发候选；500例继续保留原冻结主协议，不自动使用本轮较好版本。未来采用新候选必须在查看外部响应之前另立固定版本。
输入支持：本轮OPT3与OPT5的完整比较共同范围集为空，范围内结果为NA；OPT4四格共同集CT 2/20、T 5/20。保留全部越界与贡献账本，不剪裁、不扩大历史训练边际范围。技术一致性不消除输入支持限制。
医生24例盲法组织学核验计划继续保留；本轮没有联系医生，也没有完成医生核验。后备桥接、新选址、新训练和额外方法搜索均0；本轮结束后无自动实验。
''';(RUN/'EXTERNAL_HANDOFF.txt').write_text(handoff)
    (RUN/'README_REPRODUCE.txt').write_text('使用冻结Python：'+sys.executable+'\n完整复跑（创建新时间戳目录，不回写本目录；本轮交付后不会自动执行）：\n'+sys.executable+' -B '+str(RUN/'code/rerun.py')+'\n默认2个CPU worker、数值线程1；增并发必须满足工程和内存/存储门，不能改变病例与调用预算。\n独立验收：code/run_validation.py、validate_saved.py、validate_saved_design.py、validate_range_support.py、validate_protocol.py。已完成状态的检查点不得按效果换人；实现补丁需保留旧失败与调用记录。所有源依赖见EXTERNAL_DEPENDENCIES.tsv，全部安装版本见ENVIRONMENT_LOCK.txt。\n原生AP核源码/二进制见code/native，使用冻结二进制并核对SHA256；更换ABI后重编译需重新验收，不能冒用旧二进制身份。\n迁移时先按DATASET_MANIFEST.json及EXTERNAL_DEPENDENCIES.tsv复制与核对资产，再重绑manifest和上游模型路径，保持权重/字典/输入身份；保存资产核验与整轮复跑会分别记账。\n外部显式接口仅按manifest运行；本轮未调用任何外部病例。原图编码链仍blocked_asset，不能把重放历史embedding视为原图核验。\n')
    deps=read(RUN/'inputs_manifest.json')['inputs'];save('EXTERNAL_DEPENDENCIES.tsv',[dict(path=p,**r,access='read_only',copy_required_for_migration=True) for p,r in sorted(deps.items())]);shutil.copy2(OUT/'EXTERNAL_DEPENDENCIES.tsv',RUN/'EXTERNAL_DEPENDENCIES.tsv')
    # Final artifact manifest excludes itself and hashes every persisted output.
    assets=[]
    for p in sorted(RUN.rglob('*')):
        if p.is_file() and p.name not in ['DATASET_MANIFEST.json'] and '__pycache__' not in p.parts:assets.append(dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)))
    js(RUN/'DATASET_MANIFEST.json',dict(at=now(),run_root=str(RUN),artifacts=assets,external_dependencies=str(RUN/'EXTERNAL_DEPENDENCIES.tsv'),historical_sources_read_only=True,relocation='copy persisted assets; rebind explicit manifest paths and frozen upstream model paths with identical hashes; rerun independent acceptance'))
    js(OUT/'OPT6_PACKAGING_REQUEST.json',dict(at=now(),status='saved_asset_checks_passed_final_hash_packaging_required',independent_acceptance=True,stop=True,next_experiment=False));say('OPT6_REPORTS_READY',run=str(RUN),states=counts['new_scientific_state_attempts'],model_attempts=counts['new_CT_T_model_attempts'])

if __name__=='__main__':main()
