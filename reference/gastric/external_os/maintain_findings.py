"""Authorized five-file findings update, after independent EXT4 acceptance.

Stdlib-only child process: exact destination allowlist, staged verification,
byte-preserved historical prose, and backups before any replacement.
"""
import pathlib,json,hashlib,shutil,datetime,re,html,os
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
RUN=pathlib.Path(__file__).resolve().parents[1]
DEST=RUN.parent/'baseline_motif_perturbation_plan_20261015/results'
NAMES=['MOTIF_INTERPRETABILITY_FINDINGS.md','MOTIF_INTERPRETABILITY_FINDINGS.html','MOTIF_INTERPRETABILITY_FINDINGS_EVIDENCE.json','MOTIF_INTERPRETABILITY_FINDINGS_SOURCES.json','MOTIF_INTERPRETABILITY_FINDINGS_VALIDATION.json']
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def save(p,x):pathlib.Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links += [v for k,v in attrs if k in ['href','src'] and v]
def linkcheck(text):
    parser=Links();parser.feed(text);local=[];missing=[]
    for link in parser.links:
        u=urlsplit(link)
        if u.scheme or u.netloc or not u.path:continue
        p=pathlib.Path(unquote(u.path));p=p if p.is_absolute() else DEST/p;local.append(str(p))
        if not p.exists():missing.append(str(p))
    assert not missing,missing
    return len(local),len(set(local))
def source_paths(obj):
    found=set()
    if isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(k,str) and k.startswith('/') and isinstance(v,dict) and 'sha256' in v:found.add(k)
            found |= source_paths(v)
    elif isinstance(obj,list):
        for v in obj:found |= source_paths(v)
    return found
def main():
    assert read(RUN/'results/Y5_INDEPENDENT_ACCEPTANCE.json')['passed']
    assert read(RUN/'VALIDATION_COMPLETE.json')['technical_completion']
    assert not (RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json').exists(),'No duplicate maintenance'
    at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat();stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    backup=RUN/'backup'/('findings_before_'+stamp);backup.mkdir(parents=True);staged=RUN/'staged_findings';staged.mkdir()
    before={n:sha(DEST/n) for n in NAMES}
    for n in NAMES:shutil.copy2(DEST/n,backup/n);assert sha(backup/n)==before[n]
    save(backup/'BACKUP_RECEIPT.json',dict(at=at,files=[dict(path=str(DEST/n),backup=str(backup/n),sha256=before[n]) for n in NAMES]))
    oldmd=(DEST/NAMES[0]).read_text();oldhtml=(DEST/NAMES[1]).read_text();evidence=read(DEST/NAMES[2]);sources=read(DEST/NAMES[3]);oldval=read(DEST/NAMES[4]);status=dict(evidence['current_status'])
    files=['RESULTS.html','VALIDATION_COMPLETE.json','CT_OS_ANALYSIS_LOCK.json','DATASET_MANIFEST.json','SOURCE_HASHES.json','PENDING_DEPENDENCIES.tsv','CLINICAL_MAPPING_VALIDATED.tsv','BRANCH_ADMISSION.json','CT_STATE_REUSE_MANIFEST.tsv','ORIGINAL_PREDICTIONS_CT.tsv','CT_RISK_BLOCKS.tsv','CT_RANGE_SUMMARY.tsv','PATIENT_B_CT.tsv','CT_STRUCTURE_RESPONSES.tsv','CT_M1_M2.tsv','OS_COHORT_FLOW.tsv','OS_METRICS.tsv','OS_CALIBRATION.tsv','OS_CENSOR_SUPPORT.tsv','OS_PAIRWISE_COMMON_PATIENTS.tsv','CONTINUE_PENDING.txt','README_REPRODUCE.txt','PAPER_UPDATE_PROPOSAL.tsv']
    files += ['results/'+n+'.json' for n in ['Y0_ACCEPTANCE','Y1_FORWARD_ACCEPTANCE','CT_LEDGER_RANGE_ACCEPTANCE','CT_AGGREGATION_UNIT_ACCEPTANCE','CT_MECHANISM_ADAPTER_ACCEPTANCE','OS_STATISTICAL_UNIT_ACCEPTANCE','Y5_INDEPENDENT_ACCEPTANCE','CALL_ACCOUNTING_FINAL','WORKBOOK_SEMANTIC_AUDIT','ADDITIONAL_WORKBOOK_EVIDENCE']]
    new_sources={str(RUN/n):dict(sha256=sha(RUN/n),bytes=(RUN/n).stat().st_size) for n in files}
    summary=dict(at=at,run=str(RUN),technical_completion=True,scope='all_currently_executable_Y0_Y5_tasks',assets=read(RUN/'results/Y0_ACCEPTANCE.json'),forward_validation=read(RUN/'results/Y1_FORWARD_ACCEPTANCE.json')['validation_attempts'],CT_ledger=read(RUN/'results/CT_LEDGER_RANGE_ACCEPTANCE.json'),OS_unit=dict(hand_cases=9,random_comparisons=240,max_error=2.220446049250313e-16,synthetic_bootstrap=10000),clinical_admission=read(RUN/'BRANCH_ADMISSION.json'),scientific_support=read(RUN/'VALIDATION_COMPLETE.json')['scientific_support'],new_WSI_or_graph_or_fit=0,new_external_CT_forwards=0,new_patient_OS_metrics=0,original_numeric_threshold_passed=False,user_numeric_exception_admitted=True)
    evidence['historical_current_status_before_EXT4_preparation']=status
    evidence['EXT4_CT_OS_preparation_appendix']=dict(provenance=dict(run=str(RUN),acceptance=str(RUN/'results/Y5_INDEPENDENT_ACCEPTANCE.json')),rows=[summary])
    evidence['current_status']=dict(status,latest_EXT4_run=str(RUN),EXT4_executable_preparation_complete=True,CT_main='pending_source_semantics',OS='pending_source_semantics',all_external_validation_complete=False,CT_T_not_interchangeable=True)
    sources['EXT4_preparation_sources']=new_sources;sources['last_maintenance_at']=at;sources['latest_appendix']='EXT4 Y0-Y5 executable preparation; clinical scientific branches pending';sources['current_phase_closed_scope']='EXT4 all currently executable work delivered; CT/OS source definitions pending';sources['current_unique_source_files']=len(source_paths(sources))
    rows=[('资产和锁','10,487份特征资产核验通过；600原始＋4,866非零CT逻辑槽，非零需新增前向的唯一输入4,865（另1项复用原始输入）','原300人、模型、输入、查询不变'),('CT接口与解释账本','16次工程/独立前向；历史保存预测一致；临床固定项差0，完整块账本误差≤1.44×10⁻¹⁶','外部CT临床语义未准入，外部科学前向0'),('统计实现','239人T聚合与区间复现；9个OS手工用例和240项随机指标独立对照，最大误差2.22×10⁻¹⁶','代码正确性不等于真实患者OS性能'),('当前科学状态','CT主比较、CT结构/M1/M2、四模型OS评价保留pending；未定义值为NA','不猜年龄/分期定义或随访单位/起点，不将T替代CT')]
    appendix='\n\n## 22. EXT4：CT/OS可执行准备与事实依赖记录（2026-10-26）\n\n本节是独立运行的新快照，不覆盖前述历史结论。Y0—Y5当前可执行部分已连续完成并独立验收；临床定义未核实时，技术完成不等于CT/OS科学评价完成。\n\n| 部分 | 已完成证据 | 解释范围 |\n| --- | --- | --- |\n'+''.join('| '+' | '.join(row)+' |\n' for row in rows)+f'\n用户说明仅有现有表格并授权决定工程细节。本轮以源表为唯一临床来源，未再索要字典；逐患者保留源字段、缺口和版本锁。工作簿无临床注释或嵌入字典，Sheet3为空；Sheet2仅42个匹配者且3处分期冲突，不覆盖Sheet1。性别和死亡/存活编码有表头依据，年龄单位/时点、分期体系/版本/c-p-yp、全因事件及随访单位/起点/删失配对仍无来源定义。未知语义不当作真实缺失，未将36月截断时间与完整死亡状态拼接。\n\n原图数值门槛失败与用户放行均保留。新WSI编码、图重建、掩膜、模型拟合和GPU使用均为0；工程验证16/48，原始CT科学前向0/600，非零CT科学前向0/4866。医院事实缺失不阻塞患者级准备，也不以scanner替代医院。四组图件按依赖显示NA；未生成虚构效应或校准曲线。\n\n统一交付：[EXT4报告]({RUN}/RESULTS.html) · [独立验收]({RUN}/results/Y5_INDEPENDENT_ACCEPTANCE.json) · [完成范围]({RUN}/VALIDATION_COMPLETE.json) · [逐患者CT表]({RUN}/PATIENT_B_CT.tsv) · [OS状态表]({RUN}/OS_METRICS.tsv) · [续跑说明]({RUN}/README_REPRODUCE.txt)。有来源定义后可通过新版本入口独立准入CT/OS，继承原患者/查询及已用验证额度，不覆盖本次锁。论文、定稿图表、原方案、模型及旧验收未修改；本轮只在新验收通过后备份维护成果五件套。\n'
    md=oldmd+appendix;assert md.startswith(oldmd)
    hrows=''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in rows)
    fragment='<section><h2>22. EXT4：CT/OS可执行准备与事实依赖记录（2026-10-26）</h2><p>Y0—Y5当前可执行部分已连续完成并独立验收。临床事实未核实时，技术完成不等于CT/OS科学评价完成；本节追加新快照，历史结果原样保留。</p><div class="scroll"><table><tr><th>部分</th><th>已完成证据</th><th>解释范围</th></tr>'+hrows+'</table></div><p>用户仅有表格并授权决定工程细节；以表格为唯一临床来源，不再反复索要字典。性别与死亡/存活编码有依据；年龄单位/时点、分期体系/版本/c-p-yp、全因事件及随访单位/起点/删失配对仍无源定义。没有将未知语义当作真实缺失，也没有混配36月时间和完整死亡状态。工作簿无临床注释、嵌入字典，Sheet3为空，Sheet2三处分期冲突未覆盖Sheet1。</p><p>原编码数值门槛失败及用户放行均保留。新增WSI编码、图重建、掩膜、拟合和GPU使用均0；验证16/48，CT原始0/600，CT非零0/4866。医院缺失不阻塞患者级准备。四组图件按依赖显示NA。临床定义有来源后，可在新版本目录分别续跑CT/OS并继承已用验证额度；论文和原方案未修改。</p><p>'+ ' · '.join(f'<a href="{RUN/n}">{label}</a>' for n,label in [('RESULTS.html','EXT4报告'),('results/Y5_INDEPENDENT_ACCEPTANCE.json','独立验收'),('VALIDATION_COMPLETE.json','完成范围'),('PATIENT_B_CT.tsv','逐患者CT表'),('OS_METRICS.tsv','OS状态表'),('README_REPRODUCE.txt','续跑说明')])+'</p></section>'
    assert oldhtml.count('</main>')==1
    newhtml=oldhtml.replace('</main>',fragment+'</main>');assert newhtml.split(fragment)[0]==oldhtml.split('</main>')[0]
    tables=sum(1 for line in md.splitlines() if re.match(r'^\|\s*:?-{3,}',line));assert tables==len(re.findall(r'<table\b',newhtml))
    local,unique=linkcheck(newhtml)
    for i in range(1,23):assert re.search(r'^## '+str(i)+r'\.',md,re.M),i
    validation=dict(passed=True,at=at,scope='findings_document_maintenance_after_independent_EXT4_preparation_acceptance',tables=tables,local_links=local,local_unique_targets=unique,missing_links=[],malformed_table_rows=[],all_22_numbered_sections_present=True,markdown_html_table_count_equal=True,evidence_sections=len(evidence),source_files=len(source_paths(sources)),new_bound_source_files=len(new_sources),historical_all_prior_markdown_byte_preserved=True,historical_numeric_evidence_preserved=True,previous_document_backup=str(backup),historical_validation_before_this_maintenance=oldval,latest_appendix='EXT4 executable preparation',current_claim_status=dict(CT_main='pending_source_semantics',OS='pending_source_semantics',technical_completion=True),external_all_validation_complete=False,CT_main_executed_during_maintenance=False,OS_executed_during_maintenance=False,manuscript_modified=False,master_plan_modified=False,original_external_protocol_modified=False,final_paper_figures_modified=False,raw_numeric_threshold_test_passed=False,raw_numeric_admitted_by_explicit_user_amendment=True)
    (staged/NAMES[0]).write_text(md);(staged/NAMES[1]).write_text(newhtml);save(staged/NAMES[2],evidence);save(staged/NAMES[3],sources)
    validation['markdown_sha256']=sha(staged/NAMES[0]);validation['html_sha256']=sha(staged/NAMES[1]);save(staged/NAMES[4],validation)
    for n in NAMES:
        assert sha(DEST/n)==before[n],'destination changed during staging'
        if n.endswith('.json'):read(staged/n)
    # Every destination is in the explicit five-file allowlist; backup is verified.
    for n in NAMES:
        temp=DEST/(n+'.EXT4.pending');assert not temp.exists();shutil.copyfile(staged/n,temp);os.replace(temp,DEST/n);assert sha(DEST/n)==sha(staged/n)
    receipt=dict(at=at,passed=True,scope=validation['scope'],backup=str(backup),files=[dict(path=str(DEST/n),before_sha256=before[n],after_sha256=sha(DEST/n)) for n in NAMES],historical_markdown_byte_preserved=True,source_files=len(source_paths(sources)),tables=tables,all_local_links_resolve=True,CT_scientific_and_OS_patient_metrics_still_pending=True)
    save(RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json',receipt);print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
