#!/usr/bin/env python3
"""Publish an explicitly incomplete status bundle; never imply C6 passed."""
from local_method.runtime import *
single_threads()
import csv
import html
import subprocess
import sys
import tarfile


def optional(path):
    p=WORK/path
    return read(p) if p.exists() else None


def main():
    subprocess.run([sys.executable,str(WORK/'code/run_cross_cancer.py'),'status'],check=True,capture_output=True)
    output=writable(CONFIG['output_root']);output.mkdir(parents=True,exist_ok=True)
    for name in ['records','source_tables','figures']: (output/name).mkdir(exist_ok=True)
    code=[artifact(p) for p in sorted((WORK/'code').rglob('*')) if p.is_file() and p.suffix in {'.py','.cpp','.so'}]
    code_identity=dict(at=now(),files=code,aggregate_sha256=object_sha({str(Path(r['path']).relative_to(WORK)):r['sha256'] for r in code}),
                       requires_PAAD_matching_code_hash=False)
    atomic_json(WORK/'locks/LOCAL_CODE_HASHES.json',code_identity)
    status=read(WORK/'EXECUTION_STATUS.json');cohort=read(WORK/'audit/cohort_audit.json');counts=cohort['counts']
    if status['stages']['C3_training']!='not_started':raise RuntimeError('Use actual scientific delivery writer after fitting, not this incomplete status writer')
    if (output/'FINAL_ACCEPTANCE.json').exists() and read(output/'FINAL_ACCEPTANCE.json').get('passed'):
        raise RuntimeError('Refuse to replace successful final acceptance with a preparation snapshot')
    issues=read(WORK/'locks/PROTOCOL_EXTRACTION.json')['unresolved']
    readiness=optional('audit/ANALYSIS_READINESS.json') or {}
    if readiness.get('design_rules_frozen'):
        issues=[dict(id=str(i),status='pending',affected=v) for i,v in enumerate(readiness.get('pending',[]),1)]
    elif optional('locks/SAME_PERMISSION_SEEDS_RESOLUTION.json'):
        issues=[r for r in issues if r['id']!='same_permission_five_seeds']
    tables=['patient_intake.tsv','patient_slide_map.tsv','exclusions.tsv','physical_scale_exclusions.tsv',
            'gdc_clinical_agreement.tsv','clinical_discrepancies.tsv','gdc_annotations.tsv']
    for name in tables:shutil.copy2(WORK/'audit'/name,output/'source_tables'/name)
    for name in ['SLIDE_PROGRESS.tsv','PATIENT_PROGRESS.tsv','ASSET_FAILURES.tsv','FOLD_COVERAGE_STATUS.tsv']:
        if (WORK/'audit'/name).exists():shutil.copy2(WORK/'audit'/name,output/'source_tables'/name)
    records=['EXECUTION_STATUS.json','PREPARATION_ACCEPTANCE.json','locks/USER_EXECUTION_AMENDMENT.json',
        'locks/PROTOCOL_EXTRACTION.json','locks/ACQUISITION_LOCK.json','locks/pilot_plan.json','locks/LOCAL_CODE_HASHES.json',
        'locks/REFERENCE_PORT_MANIFEST.json','audit/cohort_audit.json','audit/CLINICAL_DEFINITION_EVIDENCE.json',
        'audit/wsi_integrity.json','audit/NUMERIC_ENVIRONMENT.json','audit/NUMERIC_VALIDATION.json',
        'audit/DICTIONARY_NUMERIC_VALIDATION.json','audit/GRAPH_REBUILD_VALIDATION.json',
        'audit/SURVIVAL_METRICS_VALIDATION.json',
        'audit/ACQUISITION_RECOVERY.json','audit/PIXEL_SUPPORT_VALIDATION.json','audit/PILOT_ACCEPTANCE.json',
        'audit/CONTACT_VALIDATION.json',
        'audit/PILOT_VISUAL_REVIEW.json','audit/GPU_LATEST.json']
    records+=['audit/ENGINEERING_CONTINUATION.json','audit/GPU_MONITOR.json','audit/GPU_MONITOR_VALIDATION.json',
              'audit/GPU_MONITOR_LAUNCH.json','audit/GPU_OOM_RECOVERY_VALIDATION.json','locks/GPU_MONITOR_AUTHORIZATION.json',
              'audit/FOUR_GPU_RUN.json','locks/FOUR_GPU_AUTHORIZATION.json','locks/FEATURE_EXTRACTION_GATE.json','locks/FULL_FEATURE_QUEUE.json',
              'audit/GPU_SYNTHETIC_0.json','audit/GPU_SYNTHETIC_1.json','audit/GPU_SYNTHETIC_2.json','audit/GPU_SYNTHETIC_3.json','audit/GPU_CPU_REFERENCE.json',
              'audit/FOUR_GPU_NUMERICAL_CHECK.json','audit/FULL_FEATURE_QUEUE_VALIDATION.json',
              'audit/THREE_PILOT_GPU_ENCODING_VALIDATION.json','audit/FEATURE_INTEGRITY_SUMMARY.json','audit/SESSION_GUARD.json',
              'audit/INTEGRITY_SIDECAR_VALIDATION.json','audit/SCIENTIFIC_TASK_MATRIX.json','audit/PROTOCOL_SUPPLEMENT_COMPARISON.json',
              'audit/ANALYSIS_READINESS.json','audit/CANDIDATE_SELECTION_VALIDATION.json','audit/TWO_GPU_RUN.json',
              'locks/ACTIVE_GPU_SESSION.json','locks/USER_SUPPLEMENT_20261102.json','locks/TWO_GPU_AUTHORIZATION.json',
              'locks/SAME_PERMISSION_SEEDS_RESOLUTION.json','locks/ANALYSIS_DESIGN_LOCK_V1.json','locks/ANALYSIS_LOCK.json',
              'audit/TRAINING_ENVIRONMENT.json','audit/RESOURCE_ESTIMATE.json','audit/MISSING_REFERENCE_RULES.txt']
    records += [str(p.relative_to(WORK)) for p in (WORK/'audit').glob('*VALIDATION.json')]
    records += [str(p.relative_to(WORK)) for p in (WORK/'locks').glob('*ADDENDUM*.json')]
    records += ['audit/GRAPH_PILOT_INDEPENDENT_ACCEPTANCE.json','audit/PERTURBATION_PILOT_INDEPENDENT_ACCEPTANCE.json',
                'audit/SUPPORT_INTEGRITY_SUMMARY.json','audit/GEOMETRY_PRECOMPUTE.json',
                'locks/NUMERICAL_ERRATUM_GEOMETRY_V1.json','audit/MODEL_IDENTITY_MIGRATION_V1.json',
                'audit/FORMAL_PIPELINE.json','audit/FORMAL_PIPELINE_LAUNCH.json','audit/COHORT_PREVIEW.json','audit/STORAGE_CAPACITY_V2.json','audit/STORAGE_TOTAL_COMPONENTS_V1.json']
    records += ['locks/ENGINEERING_ERRATUM_SUPPORT_CONCURRENCY_V1.json','audit/SUPPORT_RECEIPT_MISMATCH_SCAN.json','audit/SUPPORT_CPU_HANDOFF.json','audit/SUPPORT_GUARD_VALIDATION.json','audit/GEOMETRY_RECEIPT_REPLAY_STATUS.json']
    for rel in records:
        src=WORK/rel
        if src.exists():shutil.copy2(src,output/'records'/src.name)
    for rel in ['env/local_training/uv.lock','env/local_training/pyproject.toml','env/local_training.lock.txt',
                'env/numeric.lock.txt','env/numeric.local.lock.txt']:
        shutil.copy2(WORK/rel,output/'records'/Path(rel).name)
    pilot=[]
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        a=optional('datasets/acquisition/'+row['file_id']+'/COMPLETE.json')
        e=optional('datasets/features/'+row['file_id']+'/COMPLETE.json')
        pilot.append(dict(patient_id=row['patient_id'],file_id=row['file_id'],QC_complete=bool(a and a['passed']),
            nominal_grid=a['nominal_positions'] if a else '',valid_patches=a['valid_positions'] if a else '',
            valid_area_mm2=a['effective_area_um2']/1e6 if a else '',QC_seconds=a['elapsed_seconds'] if a else '',
            encoder_complete=bool(e and e['passed'])))
    with (output/'source_tables/PILOT_PATIENT_STATUS.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(pilot[0]),delimiter='\t');w.writeheader();w.writerows(pilot)
    # Actual attrition only; no artificial model or endpoint values.
    flow=[('Local image patients',counts['image_patients']),('Clinical/image overlap',counts['clinical_image_overlap']),
          ('Positive-time candidates',counts['preliminary_survival_candidates']),('Verified-MPP candidates',counts['verified_scale_survival_candidates'])]
    with (output/'source_tables/COHORT_FLOW.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['stage','n_patients','final_pixel_QC_complete']);w.writerows((s,n,False) for s,n in flow)
    os.environ['MPLCONFIGDIR']=str(WORK/'cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.2));ax.barh([x[0] for x in flow],[x[1] for x in flow],color=['#345a7c','#477596','#6190ad','#8bb4bf'])
    for i,(_,n) in enumerate(flow):ax.text(n+3,i,str(n),va='center')
    ax.invert_yaxis();ax.set_xlim(0,max(n for _,n in flow)*1.12);ax.set_xlabel('Patients; final pixel QC pending')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout()
    for ext in ['svg','png','pdf']:fig.savefig(output/'figures'/('COHORT_FLOW.'+ext),dpi=160)
    plt.close(fig)
    numeric_names=['NUMERIC_VALIDATION','DICTIONARY_NUMERIC_VALIDATION','GRAPH_REBUILD_VALIDATION','SURVIVAL_METRICS_VALIDATION']
    numeric=[optional('audit/'+name+'.json') for name in numeric_names]
    nchecks=sum(len(x['checks']) for x in numeric if x and x['passed'])
    monitor=optional('audit/GPU_MONITOR.json') or {}
    continuation=optional('audit/ENGINEERING_CONTINUATION.json') or {}
    fresh=bool(monitor.get('at') and (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(monitor['at'])).total_seconds()<180)
    monitoring=bool(monitor.get('active') and fresh)
    gpu_text=('后台 GPU 监控正在运行，每 60 秒检查；空闲后自动接续固定三例编码及局部 K50。' if monitoring else
              '后台 GPU 监控当前没有新鲜的运行心跳；以运行根中的实时状态记录为准。')
    gpu_text+=' 最近记录：'+str(monitor.get('at','暂无'))+'；工程阶段：'+str(continuation.get('stage','暂无'))+'。'
    if optional('locks/FOUR_GPU_AUTHORIZATION.json'):
        gpu_text='已按用户新指令切换为四张 GPU 的常驻工作进程，固定三例通过特征处理检查后自动接续候选切片 QC、冻结编码及局部 K50。模型保持驻留，不主动退出。最近监控记录：'+str(monitor.get('at','暂无'))+'；当前阶段：'+str(continuation.get('stage','暂无'))+'。这不代表图/模型或 C6 已验收。'
    if optional('locks/TWO_GPU_AUTHORIZATION.json'):
        current=optional('audit/TWO_GPU_RUN.json') or {}
        gpu_text='最新指令仅使用 0、1 两张物理 GPU。原 0/1 编码进程保留；原 2/3 待办按完成分块移交到这两卡。旁路持续检查资源与特征，正常检查不结束 CUDA 会话。最近状态：'+str(current.get('at','暂无'))+'。'
    integrity=optional('audit/FEATURE_INTEGRITY_SUMMARY.json') or {}
    progress_text=('旁路全量扫描：'+str(integrity.get('validated_feature_slides',0))+' 张切片的编码、局部字典及完整性已验证；'+
        str(integrity.get('invalid_slides',0))+' 张已发现损坏；尚待处理或验证 '+str(integrity.get('remaining_encoding_or_verification_slides','未知'))+' 张。')
    resource_block=('No unoccupied GPU at latest monitor check' if monitoring and continuation.get('stage')=='waiting_for_GPU' and not monitor.get('idle_devices') else None)
    def table(rows):
        if not rows:return '<p>暂无记录。</p>'
        keys=list(rows[0]);return '<table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>' for r in rows)+'</tbody></table>'
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>COAD 独立执行：当前状态</title>
<style>body{{max-width:1120px;margin:40px auto;font:16px/1.65 system-ui;color:#243443;padding:0 20px}}h1,h2{{line-height:1.3}}.status{{border-left:5px solid #ac6d12;background:#fff5e6;padding:18px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border:1px solid #d5dce2;padding:7px;text-align:left;overflow-wrap:anywhere}}img{{max-width:100%}}code{{background:#f1f4f6}}a{{color:#245d87}}</style>
<h1>COAD 本服务器独立执行记录</h1><p>更新：{html.escape(now())}</p>
<div class="status"><strong>完整实验尚未完成，C6 未通过。</strong>本页记录已实际执行的数据核验、数值检查和工程试跑；没有 COAD 模型预测、扰动效应或统计显著性结果。缺少 PAAD 共同发布版不是执行前提。</div>
<h2>已完成证据</h2><p>451 张原始切片完整 MD5/SHA256 核验通过；C0 技术准备独立验收通过。四组基础数值核验共 {nchecks} 条检查通过；完整嵌套训练、单患者扰动、统计、紧凑重建与调度衔接另有通过回执。这些工程验证不代表正式 COAD 模型已训练。</p>
<p><a href="records/PREPARATION_ACCEPTANCE.json">准备验收</a> · <a href="records/NUMERIC_VALIDATION.json">数值检查</a> · <a href="records/DICTIONARY_NUMERIC_VALIDATION.json">字典检查</a> · <a href="records/GRAPH_REBUILD_VALIDATION.json">图重建检查</a> · <a href="records/ACQUISITION_RECOVERY.json">真实恢复记录</a></p>
<h2>数据与临床定义</h2><img src="figures/COHORT_FLOW.svg" alt="当前候选患者数量，尚未完成最终像素QC"><p>上述人数均为最终像素质控前的候选数量。16 张切片缺少可核实 MPP，其中涉及 15 名正随访候选患者；未猜测倍率。421 名正随访候选的事件/时间与原始 GDC 归档逐患者一致。GDC 字段字典支持自初次病理诊断起计天；原表整理流程、全队列染色元数据及部分临床语义仍未全面核实。</p>
<p><a href="records/CLINICAL_DEFINITION_EVIDENCE.json">临床证据与局限</a> · <a href="source_tables/patient_intake.tsv">逐患者纳入核验</a> · <a href="source_tables/patient_slide_map.tsv">患者—切片映射</a> · <a href="source_tables/physical_scale_exclusions.tsv">尺度缺失</a> · <a href="source_tables/gdc_annotations.tsv">原始临床/病理标注</a></p>
<h2>固定三例工程试跑</h2>{table(pilot)}<p>图像读取、像素 QC、编码和完整图/扰动试跑是不同完成项。首例有明显彩色笔迹，保留原固定选择并使用既定像素 QC。没有增加第四例试跑。</p>
<h2>正在进行的切片与旁路验收</h2><p>{html.escape(progress_text)} 当前尚不是最终分析队列，低有效 patch 数、未完成、损坏与模型任务未执行分别记录。</p><p><a href="source_tables/SLIDE_PROGRESS.tsv">逐切片检查</a> · <a href="source_tables/PATIENT_PROGRESS.tsv">逐患者进度</a> · <a href="source_tables/FOLD_COVERAGE_STATUS.tsv">逐折覆盖状态（未计算不记零）</a> · <a href="records/SCIENTIFIC_TASK_MATRIX.json">完整扰动任务清单</a></p>
<h2>协议和当前缺项</h2><p>沿用患者级 5×3 嵌套划分、训练侧字典与候选、730 天风险阈值、5 个面积预算及患者配对 bootstrap。motif 每原父区域最多 1 个 patch；global 保留完整阈值平台且不设父区域上限。正式分析锁尚未完成，也未使用 COAD 测试响应选方法。</p>{table(issues)}
<p>{html.escape(gpu_text)} 不据瞬时 0% 利用率把已占用显存的 GPU 视为空闲。详细记录见 <a href="records/GPU_MONITOR.json">GPU 监控快照</a>、<a href="records/ENGINEERING_CONTINUATION.json">自动接续快照</a>、<a href="records/LOCAL_CODE_HASHES.json">本机代码哈希</a>、<a href="records/REFERENCE_PORT_MANIFEST.json">参考函数来源</a>、<a href="records/NUMERIC_ENVIRONMENT.json">实际数值环境</a>、<a href="records/uv.lock">完整环境锁</a>。</p>
<h2>后续必需项与复现</h2><p>R/L 五种子、训练侧候选、模型与扰动规则已冻结；完整训练和扰动适配已通过工程检查。后台续跑入口已启动，等待本机全部候选切片、支持域和基础几何完成后封存最终患者与训练范围，进入五折正式训练、扰动、统计和独立验收。无需 PAAD 发布包。</p>
<h2>紧凑存储</h2><p>基础资产按切片共享；深层范围保存独立字典、压缩完整输入及 patch 第一/第二状态，临时图通过校验后退回缓存空间。三例精确重建与 CT/T 预测一致性检查通过。每个实际扰动状态另存编辑记录、压缩测量、CT/T 读数和完整贡献账本。</p><p><a href="records/COMPACT_INPUT_VALIDATION.json">三例重建检查</a> · <a href="records/STATE_ARCHIVE_VALIDATION.json">扰动归档检查</a> · <a href="records/STORAGE_TOTAL_COMPONENTS_V1.json">容量分项估算</a> · <a href="records/FORMAL_PIPELINE.json">正式流程续跑状态</a></p>
<p><a href="README_REPRODUCE.txt">复现说明</a> · <a href="FINAL_ACCEPTANCE.json">当前验收状态：不通过/未完成</a> · <a href="source_tables/PILOT_PATIENT_STATUS.tsv">试跑源数据</a> · <a href="source_tables/COHORT_FLOW.tsv">流程图源数据</a></p>
<p>未修改论文，未重新运行胃癌数据；没有把窗口、种子或规则当作独立患者。</p></html>'''
    (output/'RESULTS.html').write_text(report)
    acceptance=dict(status='incomplete',passed=False,at=now(),full_experiment_completed=False,
        stage_status=status['stages'],technical_preparation_passed=status['preparation_acceptance_passed'],
        synthetic_reference_checks_passed=nchecks,formal_COAD_model_fits=0,heldout_patient_perturbations=0,
        full_C6_all_patient_independent_acceptance=False,analysis_lock_complete=False,
        unresolved=issues,resource_block=resource_block,resource_monitor_active_at_snapshot=monitoring,
        scientific_direction_required_for_acceptance=False,manuscript_modified=False,
        local_code_aggregate_sha256=code_identity['aggregate_sha256'],
        explanation='This is an honest incomplete delivery snapshot, not successful final experiment acceptance.')
    atomic_json(output/'FINAL_ACCEPTANCE.json',acceptance)
    atomic_json(output/'records/MODEL_STATUS.json',dict(at=now(),status='not_fitted',formal_models=[],
        OOF_predictions_available=False,heldout_perturbation_endpoints_available=False,
        explanation='No cohort model or scientific endpoint is represented by synthetic fixtures'))
    text=f'''COAD 本服务器独立执行与断点复现
状态：完整实验未完成；FINAL_ACCEPTANCE.json passed=false。RESULTS.html 为当前实际状态记录。
原方案及参考包只读，最新用户独立执行要求已记录；不等待 PAAD 发布包。

运行根：{WORK}
参考包：{BUNDLE}
交付根：{output}
原图：/ics/yixuandai/MOTIF-TCGA-DATA/TCGA-COAD/

从运行根执行：
  env/numeric/bin/python code/run_cross_cancer.py status
  env/numeric/bin/python code/run_cross_cancer.py continue-formal
  env/numeric/bin/python code/run_cross_cancer.py audit-environment
  env/numeric/bin/python code/run_cross_cancer.py validate-numerics
  env/numeric/bin/python code/validate_dictionary.py
  env/numeric/bin/python code/validate_graph_rebuild.py
  env/numeric/bin/python code/validate_survival_metrics.py
  env/numeric/bin/python code/run_cross_cancer.py validate-recovery
  env/numeric/bin/python code/run_cross_cancer.py pilot-qc --workers 4
  env/numeric/bin/python code/validate_pixel_support.py
  env/numeric/bin/python code/run_cross_cancer.py pilot-support
  env/numeric/bin/python code/validate_contacts.py
  env/training/bin/python code/run_cross_cancer.py pilot-encode --batch 8
  env/numeric/bin/python code/run_cross_cancer.py pilot-local
  env/numeric/bin/python code/run_cross_cancer.py verify-pilot
  env/numeric/bin/python code/write_status_report.py

重要执行条件：
1. 完整训练环境、实际 GPU 编码及三例独立回放已通过。已有会话中不得重新执行 pilot-encode 或启动旧调度器；上面的历史命令用于理解阶段和离线复核。
2. C3-C6 主流程与衔接工程检查已通过；continue-formal 后台进程已启动，先等本机实际编码/QC齐全再封存患者范围。不要重复启动已有调度器；整套正式实验尚未完成。
3. 用户已授权独立补齐参考中未定义的规则。训练侧候选生成器已实现，十项流程检查通过；新增排序、阈值、并列及角色规则明确登记为 COAD 适配细节。
   原 R/L 五种子已从 HISTORICAL_EXTERNAL_PLAN.txt 提取：2026102301 至 2026102305。
   ANALYSIS_DESIGN_LOCK_V1.json 及执行/存储补充锁已冻结；ANALYSIS_LOCK.json 当前 frozen=false，仅待最终 QC/主切片和患者训练范围封存。
4. 原始图像只读；已通过哈希的完成分块会直接复用。validate-recovery 已有通过记录时只复用，不再次故意中断。
5. 所有已完成实物资产保留在 datasets/；参考源码保持不变。未删除其他项目缓存、未终止其他用户进程。
6. 本交付暂时没有科学模型、OOF 预测、逐患者扰动终点或 CI 表，因为这些步骤尚未执行；不以空表冒充成功结果。

环境：Python 3.11.18；数值环境实测记录见 records/NUMERIC_ENVIRONMENT.json。
完整训练依赖与来源哈希见 records/uv.lock；实际安装及核验见本机 audit/TRAINING_ENVIRONMENT.json（如记录名有差异，以 audit 中实际环境核验回执为准）。
数值环境实际安装还使用 env/numeric.local.lock.txt：仅将相同 SHA256 的 wheel 指向本地缓存。
训练大 wheel 分块下载脚本：code/download_locked_wheels.py；每个最终 wheel 必须符合原 uv.lock SHA256。
日志目录：{WORK/'logs'}
当前运行只使用用户指定的物理 GPU 0、1。UUID、PID、进程创建时间与运行目录见 locks/ACTIVE_GPU_SESSION.json。
原 GPU 0、1 常驻进程继续运行；旧 2、3 号卡的队列由 resume_two_gpu_worker.py 接续到 0、1，已提交分块复用。
资源状态以 audit/TWO_GPU_RUN.json、audit/SESSION_GUARD.json 为准；旧 FOUR_GPU_RUN/GPU_MONITOR 是历史调度记录，不代表当前分配。
新 CUDA 上下文须等待本次保留分配内的显存及竞争检查；已有模型保持驻留，不因 CPU 等待或例行核验退出，也不占用其他 GPU。
进程故障恢复前先校验 PID 身份、原队列与所有完成回执；不得盲目重复运行调度入口，不得把文件存在视为完成。
旁路检查：code/monitor_integrity.py 与 code/audit_support_assets.py；进度见 audit/FEATURE_INTEGRITY_SUMMARY.json、SUPPORT_INTEGRITY_SUMMARY.json、SLIDE_PROGRESS.tsv、PATIENT_PROGRESS.tsv。
资源上限为 2 张 GPU、32 CPU，数值库单线程；保留至少 50 GiB 磁盘及 32 GiB RAM。资源紧张只暂停受影响的自有任务并保留上下文。
FEATURE_EXTRACTION_GATE 仅许可既定切片 QC、冻结编码及单片 K50，不代替完整模型/扰动试跑和 C6 验收。
未触碰原论文。完成所有实验及独立 C6 后才可将最终验收置为 passed=true。
'''
    if optional('locks/FOUR_GPU_AUTHORIZATION.json') and not optional('locks/TWO_GPU_AUTHORIZATION.json'):
        text+='''\n最新资源与接续指令覆盖以上旧单卡调度说明：\n当前调度入口为 code/run_four_gpu.py；当前进程及每卡状态见 audit/FOUR_GPU_RUN.json 和 audit/GPU_WORKER_0..3.json。\n四张 GPU / 16 CPU 上限、单线程数值库；固定三例测试后通过独立 FEATURE_EXTRACTION_GATE 自动转入候选切片 QC、冻结 UNI2 编码及单片 K50。\n409 张后续候选切片加原三例的队列并非最终分析队列，患者纳入和主切片选择仍需按原方案冻结。\n常驻 GPU 工作进程复用模型，不在切片之间主动释放设备。完整图/扰动试跑和正式模型分析锁仍单独验收，不由特征门槛代替。\n本次入口创建新队列；如进程故障，先检查已存在队列、门槛和工作进程，不可盲目重复启动。\n'''
    (output/'README_REPRODUCE.txt').write_text(text)
    manifest=[artifact(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name not in {'RESULTS_HANDOFF.tar.gz','RESULTS_HANDOFF.tar.pending','HANDOFF_MANIFEST.json'}]
    atomic_json(output/'HANDOFF_MANIFEST.json',dict(at=now(),full_experiment_complete=False,files=manifest))
    target=output/'RESULTS_HANDOFF.tar.gz';temp=output/'RESULTS_HANDOFF.tar.pending'
    with tarfile.open(temp,'w:gz') as archive:
        for p in sorted(output.rglob('*')):
            if p.is_file() and p not in [target,temp]:archive.add(p,arcname=str(Path('COAD_v1')/p.relative_to(output)),recursive=False)
        for p in sorted((WORK/'code').rglob('*')):
            if p.is_file() and p.suffix in {'.py','.cpp'}:archive.add(p,arcname=str(Path('COAD_v1/code')/p.relative_to(WORK/'code')),recursive=False)
    os.replace(temp,target)
    log('incomplete_status_bundle_written',path=str(output),numeric_checks=nchecks,passed=False)


if __name__=='__main__':main()
