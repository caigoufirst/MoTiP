"""Final X5 package of actual admitted results; pending branches stay explicit."""
from runlib import *
import subprocess,html,collections,shutil,math

def main():
    ext=RUN/'external_runtime';out=ext/'results'
    code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom external_acceptance import main\nmain()\n'
    with (RUN/'logs/external_independent_acceptance.log').open('a') as f:p=subprocess.run(['bash',str(LAUNCHER)],input=code,env=dict(os.environ,V16_CPU_AFFINITY='18'),stdout=f,stderr=subprocess.STDOUT,text=True)
    assert p.returncode==0,'Independent replay failed; preserve artifacts, diagnose affected branch'
    protected=read(RUN/'locks/PROTECTED_FILES_BEFORE.json')['files']
    for row in protected:assert sha(row['path'])==row['sha256'],('Protected original modified',row['path'])
    rawchain=read(OPT/'results/RAW_IMAGE_CHAIN.json')
    assert sha(rawchain['checkpoint'])==read(RUN/'results/RAW32_ENCODING_ACCEPTANCE.json')['model_sha256'],'Raw UNI checkpoint identity changed'
    verify_source=[]
    for row in rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv'):
        st=Path(row['wsi_path']).stat();assert st.st_size==int(row['size_bytes']) and st.st_mtime_ns==int(row['mtime_ns']);verify_source.append(row['patient_id'])
    # Count actual events by category, retaining science retries/restores separately.
    counts=collections.Counter();attempts=0
    for path in (ext/'logs').glob('events_*.jsonl'):
        for line in path.read_text().splitlines():
            event=json.loads(line);counts[event.get('category','unspecified')+'|'+event['kind']]+=1
    encoder_receipts=[read(p) for p in (ext/'datasets/inputs').glob('*/ENCODING_COMPLETE.json')]
    rawdiag=read(RUN/'results/RAW32_CROSS_EXECUTION_DIAGNOSTIC.json')
    encoding=dict(external_unique_cases=len(encoder_receipts),external_original_unique_patch_rows=sum(r['original_patch_encoder_rows'] for r in encoder_receipts),external_same_batch_replay_rows=sum(r['replay_patch_encoder_rows'] for r in encoder_receipts),external_internal_calls=sum(len(read(p.parent/'ENCODER_CURSOR.json')['chunks'])+1 for p in (ext/'datasets/inputs').glob('*/ENCODING_COMPLETE.json')),historical_unique_raw_patches=rawdiag['new_unique_historical_raw_patches'],historical_internal_encoder_rows=rawdiag['total_internal_encoder_rows'],historical_internal_encoder_calls=rawdiag['total_internal_encoder_calls'])
    expansion=[read(p) for p in (RUN/'results').glob('GPU_EXPANSION_ADMISSION_*.json')]
    encoding['GPU_expansion_admission_calls']=sum(r['encoder_calls'] for r in expansion)
    encoding['GPU_expansion_admission_rows']=sum(r['internal_encoder_rows'] for r in expansion)
    encoding['GPU_expansion_new_unique_patches']=sum(r['unique_new_historical_patches']+r['unique_new_external_patches'] for r in expansion)
    encoding['actual_external_GPU_UUIDs']=sorted({r['GPU_UUID'] for r in encoder_receipts})
    engineering_independent_forwards=sum(len(read(p)['T_models']) for p in (ext/'datasets/originals').glob('*/COMPLETE.json') if read(p).get('engineering'))
    historical_saved_states=sum(len(read(p).get('saved_states',[])) for p in (RUN/'historical_runtime/validation').glob('engineering_*.json'))
    js(RUN/'results/CALL_ACCOUNTING_FINAL.json',dict(at=now(),events=dict(counts),encoder=encoding,X0_external_independent_prediction_replays=engineering_independent_forwards,historical6_saved_states=historical_saved_states,historical6_production_forwards=4*historical_saved_states,historical6_independent_prediction_replays=4*historical_saved_states,historical6_acceptance=read(RUN/'results/HISTORICAL6_ACCEPTANCE.json'),scientific_budget=read(RUN/'results/X2_X3_COMPLETE.json'),original_zero_restore_and_retries_are_separate=True))
    # Use the frozen analysis outputs, not recomputed or tuned endpoints.
    results=read(out/'ANALYSIS_COMPLETE.json');claims=read(out/'CLAIM_MATRIX.json');pools=read(RUN/'locks/QUERY_LOCK.json')['pools'];accept=read(out/'INDEPENDENT_EXTERNAL_ACCEPTANCE.json')
    # Plotting runs in the same frozen launcher, without importing the graph runtime.
    plot='import sys\nsys.path.insert(0,'+repr(str(RUN/'code'))+')\nfrom plot_final import main\nmain()\n'
    with (RUN/'logs/plot_final.log').open('a') as f:p=subprocess.run(['bash',str(LAUNCHER)],input=plot,env=dict(os.environ,V16_CPU_AFFINITY='18'),stdout=f,stderr=subprocess.STDOUT,text=True)
    assert p.returncode==0,'Actual-data figure generation failed'
    flow=dict(received_slides=505,exactly_mapped_slides=493,operational_unique_IDs=492,unmatched_slides=12,selected_patients=300,unselected_remainder_patients=192,pixel_QC=len(list((RUN/'datasets/engineering_pixel_QC').glob('*/COMPLETE.json'))),encoded=len(list((ext/'datasets/inputs').glob('*/ENCODING_COMPLETE.json'))),accepted_originals=results['originals'],**pools)
    js(RUN/'results/FINAL_COHORT_FLOW.json',flow)
    endpoints=rows(out/'ENDPOINT_ESTIMATES.tsv')
    def e(x):return html.escape(str(x))
    def display(row,key):
        v=row.get(key);return 'NA' if v in [None,'','NA','nan'] else e(v)
    tab=''.join('<tr>'+''.join('<td>'+display(row,key)+'</td>' for key in ['endpoint','scope','n','estimate','lower','upper','confidence','status'])+'</tr>' for row in endpoints)
    links=[('阶段与分支状态','STAGE_GATE_STATUS.json'),('队列流程','results/FINAL_COHORT_FLOW.json'),('查询锁','locks/QUERY_LOCK.json'),('科学分析锁','locks/EXTERNAL_ANALYSIS_LOCK.json'),('逐患者 A','external_runtime/results/PATIENT_A_ENDPOINTS.tsv'),('逐患者 T-B','external_runtime/results/PATIENT_B_T_SENSITIVITY.tsv'),('全部统计及区间','external_runtime/results/ENDPOINT_ESTIMATES.tsv'),('四状态结果','external_runtime/results/FOUR_STATE_RESPONSES.tsv'),('C02/C03 输入替换','external_runtime/results/C02_C03_INPUT_RESPONSES.tsv'),('完整输入范围','external_runtime/results/RANGE_SUMMARY.tsv'),('原始输入范围','external_runtime/results/ORIGINAL_INPUT_RANGES.tsv'),('M2 种子→患者抵消','external_runtime/results/M2_PATIENT_METRICS.tsv'),('逐状态索引','external_runtime/results/STATE_INDEX.tsv'),('固定 teacher 结果','external_runtime/results/IDENTIFICATION_TEACHERS.parquet'),('逐方法可识别性','external_runtime/results/IDENTIFICATION_SOLVERS.tsv'),('原始编码误差','results/RAW32_ENCODING_ACCEPTANCE.json'),('用户准入补录','locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json'),('源 SVS 哈希','results/SOURCE_WSI_SHA256.tsv'),('实际调用与重试','results/CALL_ACCOUNTING_FINAL.json'),('独立保存资产重放','external_runtime/results/INDEPENDENT_EXTERNAL_ACCEPTANCE.json'),('临床字典缺口','results/CLINICAL_DICTIONARY.json'),('完整状态和局部机制文件','external_runtime/datasets/'),('复核入口','REPRODUCE.txt'),('未就绪分支续跑入口','CONTINUE_PENDING.txt')]
    links += [('逐患者队列与目标覆盖','results/PATIENT_FLOW_COVERAGE.tsv'),('合法分支原始预测','external_runtime/results/ORIGINAL_MODEL_PREDICTIONS.tsv'),('原始匹配支持与缺口','external_runtime/results/MATCHING_SUPPORT.tsv'),('原始匹配平衡','external_runtime/results/MATCHING_BALANCE.tsv'),('C02 目标与锚点匹配','external_runtime/results/C02_TARGET_MATCHING.tsv'),('M1 逐层机制汇总','external_runtime/results/M1_MECHANISM_LEDGER.tsv'),('M1 分支验收状态','external_runtime/results/READOUT_BRANCH_STATUS.tsv'),('全部风险状态的 M2 读数','external_runtime/results/M2_UNIQUE_STATE_METRICS.tsv')]
    nav=''.join('<li><a href="'+path+'">'+e(label)+'</a></li>' for label,path in links)
    numeric=read(RUN/'results/RAW32_ENCODING_ACCEPTANCE.json')
    stage=read(RUN/'STAGE_GATE_STATUS.json');stage['at']=now();stage.pop('new_fits',None);stage['new_global_or_survival_fits']=0;stage['original_local_K50_per_WSI_fits']=len(list((ext/'datasets/inputs').glob('*/local/local_summary.json')));stage['stages']['X5']=dict(status='all_executable_branches_delivered',independent_saved_replay=True,protected_originals_unchanged=True,pending=['CT risk mapping','OS endpoints','true hospital cluster analysis','physician24 unavailable'],stop='X5');js(RUN/'STAGE_GATE_STATUS.json',stage)
    final=dict(at=now(),passed=True,scope='X0_X5_all_executable_A_T_and_structural_tasks_terminal',all_external_validation_complete=False,flow=flow,pending=stage['stages']['X5']['pending'],raw_numeric_threshold_test_passed=False,raw_numeric_admitted_by_explicit_user_amendment=True,independent_saved_acceptance=accept,protected_original_files=len(protected),selected_source_metadata_unchanged=len(verify_source),new_global_or_survival_fits=0,models_or_selection_or_manuscript_modified=False,EXT6=False,stop='X5')
    js(RUN/'results/FINAL_ACCEPTANCE.json',final);js(RUN/'checkpoints/X5_CHECKPOINT.json',final)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EXT3 · 固定300例外部复核</title><style>body{font:16px/1.65 system-ui,sans-serif;color:#173047;background:#f5f7fa;margin:0}main{max-width:1180px;margin:auto;padding:30px 22px}table{border-collapse:collapse;font-size:13px;width:100%;background:white}td,th{border-bottom:1px solid #d9e3e9;padding:8px;text-align:left}figure{background:white;padding:14px;margin:24px 0}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#087c85}.note{border-left:4px solid #cc8b28;background:#fff6e4;padding:14px}.scroll{overflow-x:auto}</style><main><h1>EXT3 · 固定300例外部复核</h1><p>'''+e(now())+''' · X0—X5 可执行分支统一交付</p><p>图像与工程核验、A 固定规则识别、T 敏感性及既定结构任务已形成完整病例流和保存状态。CT 风险主分支与真实 OS 评价仍待源字段字典；没有将 T 敏感性提升为 CT 主结果，也没有把 pending 记为零效应。</p><div class="note">历史32 patch 当前重复编码一致，原生状态及 runner-up 一致；与旧缓存存在数值误差，原预设误差测试未通过。依据用户明确更新继续准入；误差原值、旧阈值和补录全部保留。该工程准入不等于主要科学假设成立。</div><h2>队列与适用性</h2><pre>'''+e(json.dumps(flow,ensure_ascii=False,indent=2))+'''</pre><figure><img src="figures/COHORT_FLOW.svg" alt="实际队列流程"></figure><h2>配对结果</h2><p>主要家族始终保留 D_A 与 D_B 两项。主要配对区间为双侧97.5%、10,000次患者 bootstrap、seed2026102202。次要结果为95%描述性区间。缺真实医院ID，因此医院聚类分析 pending。300为筛定总人数，不保证每个目标有300名持有者，也不代表效能保证。</p><div class="scroll"><table><tr><th>指标</th><th>证据角色</th><th>n</th><th>估计</th><th>下限</th><th>上限</th><th>置信水平</th><th>状态</th></tr>'''+tab+'''</table></div><figure><img src="figures/PAIRED_RESULTS.svg" alt="实际A和T敏感性配对结果"></figure><figure><img src="figures/STRUCTURE_MECHANISM.svg" alt="实际四状态及贡献读数"></figure><h2>解释边界</h2><p>A是预先指定的无噪声已知规则模拟，衡量可识别性，不是生物学真值。B衡量固定模型对离散计算编辑的响应效率，不是临床获益。原始输入与编辑后输入越界分别记录，边际范围并不证明联合支持。η各块可按完整账本相加，风险概率不能按分块转换后相加。</p><pre>'''+e(json.dumps(claims,ensure_ascii=False,indent=2))+'''</pre><h2>原始数据与复核文件</h2><ul>'''+nav+'''</ul><p>原SVS、选择锁、历史模型和论文保持原身份；未向论文回填，未新增路线或扩大队列。发送端校验和未获得，当前SVS SHA256只锁定本次接收文件。跨队列患者非重叠依据提供方声明；编号不同不证明不存在重编号的同一人。</p></main></html>'''
    (RUN/'RESULTS.html').write_text(page)
    (RUN/'REPRODUCE.txt').write_text('EXT3 保存资产复核\n运行根目录：'+str(RUN)+'\n先核对 locks/EXTERNAL_ANALYSIS_LOCK.json、QUERY_LOCK.json 和 USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json。\n采用原 launcher，以显式代码导入 external_runtime/code/external_acceptance.py 的 main()；无需重新编码、重新编辑或拟合。原始与非零预测只使用冻结参数。\n独立重放已于 external_runtime/results/INDEPENDENT_EXTERNAL_ACCEPTANCE.json 保存；调用分项在 results/CALL_ACCOUNTING_FINAL.json。\n小型冻结资产副本与哈希位于 portable_assets/ 和 results/PORTABLE_ASSET_MAP.tsv。原始WSI、UNI权重及历史上下文路径不重复打包，逐项依赖见锁；不宣称脱离这些依赖的离线完整包。\n所有图表源数据在 figures/*_SOURCE.tsv 与 external_runtime/results/；完整物理状态在 external_runtime/datasets/states/。\n')
    (RUN/'CONTINUE_PENDING.txt').write_text('本轮已到X5，禁止自动扩展到192人余量、12张未匹配切片或新路线。\nCT：补充并核实年龄单位/取材时点、sex冻结编码、分期体系版本及c/p/yp。先保存带时间戳的分支准入补录，冻结来源映射；按同slot25模型复用已保存原始/编辑完整特征，只新增CT冻结前向及其账本，不重选查询、不重学变换、不重校准。\nOS：补充全因死亡定义、完整随访单位/起点、事件时点、36月截断匹配事件及730天支持后，按原协议评价C-index/Brier/校准。不得混用全随访事件和36月截断时间。\n医院：补真实医院ID/医院数，再按原规则做聚类敏感性，不从扫描仪或文件名推断医院。\n医生24例：保留方案，医生可用后另行执行；本轮未联系任何人。\n状态与病例级恢复位置：STAGE_GATE_STATUS.json、checkpoints/、external_runtime/datasets/science/、external_runtime/datasets/states/。先验证资产/代码/源身份，复用已验收同状态，技术重试单列。\n')
    # Manifest the concrete deliverables and all immutable lock/state receipts.
    paths=[RUN/'RESULTS.html',RUN/'REPRODUCE.txt',RUN/'CONTINUE_PENDING.txt',RUN/'STAGE_GATE_STATUS.json',RUN/'results/FINAL_ACCEPTANCE.json']
    paths+=list((RUN/'locks').glob('*'))+list(out.glob('*'))+list((RUN/'figures').glob('*'))+list((ext/'datasets/states').glob('*/COMPLETE.json'))
    manifest=[dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(paths)) if p.is_file()]
    tsv(RUN/'DELIVERY_MANIFEST.tsv',manifest)
    # HTML local links are required to resolve; a separate independent replay has already passed.
    for label,path in links:assert (RUN/path).exists(),('Broken delivery link',path)
    check=subprocess.run(['python3',str(RUN/'code/check_delivery.py')],capture_output=True,text=True)
    (RUN/'logs/check_delivery.log').write_text(check.stdout+check.stderr)
    assert check.returncode==0,'Final artifact/link/hash acceptance failed'
    log('X5_DELIVERED',originals=flow['accepted_originals'],pools=pools,manifest_files=len(manifest),CT_OS='pending')
if __name__=='__main__':main()
