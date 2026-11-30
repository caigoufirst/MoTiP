"""Authorized findings maintenance after accepted J5; master/history stay read-only."""
from pathlib import Path
import ast,datetime,hashlib,html,json,re,shutil

RUN=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    out=RUN/'results';valid=json.loads((out/'VALIDATION_COMPLETE.json').read_text());assert valid['passed'] and valid['NODE01_training_complete'] and not valid['layer3_complete'];assert json.loads((out/'FINAL_ARTIFACT_VERIFICATION.json').read_text())['passed']
    cfg=json.loads((RUN/'protocol/NODE_ROLE_CONFIG.json').read_text());dest=Path(cfg['sources']['findings']);current=dest.read_text();add=(out/'MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md').read_text();marker='## 9. V1.15：'
    if marker in current:
        receipt=out/'FINDINGS_UPDATE.json'
        if receipt.exists():assert json.loads(receipt.read_text())['run']==str(RUN);print(receipt.read_text());return
        raise RuntimeError('V1.15 findings already exist in another accepted run; review instead of duplicate append')
    expected=json.loads((RUN/'inputs/protected_initial_hashes.json').read_text())[str(dest)]['sha256'];assert sha(dest)==expected
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');backup=RUN/'backups'/('findings_before_v115_'+stamp);backup.mkdir();old=[]
    for p in dest.parent.glob(dest.stem+'*'):
        if p.is_file():shutil.copy2(p,backup/p.name);old.append(dict(original=str(p),backup=str(backup/p.name),sha256=sha(p)))
    renderer=RUN.parent/'baseline_motif_perturbation_plan_20261015/code/build_confirmed_findings.py';source=renderer.read_text();tree=ast.parse(source);functions=[ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['inline','render']];namespace={'re':re,'html':html};exec('\n\n'.join(functions),namespace)
    updated=current.replace('证据截止：V1.13 H0–H5。','证据截止：V1.15 J0–J5；训练组织比较已完成，辅助规则状态见第9节，外层留出组织与规则验证未启动。',1)
    updated=updated.replace('尚未完成的组织编辑 | 构图前 S→T 标签替换、parent 合并/拆分后的全量重建尚未启动 | 目前不能回答真实组织替换的模型响应，更不能宣称 motif 编辑优于组织编辑','组织编辑的当前状态 | V1.14 六例试点与 V1.15 固定25人训练侧角色编辑已执行，完整重建及账本见第8–9节 | 可解释冻结模型对计算标签替换的响应；尚无外层留出 motif 增量优势证据',1)
    updated=updated.replace('第 1、2 部分主要是 L1；第 3 部分目前完成的是关系掩膜验证。','第 1、2 部分主要是 L1；第 3 部分已完成关系掩膜验证及限定训练侧组织编辑，外层留出组织与规则评价仍待后续。',1)
    updated=updated.rstrip()+'\n\n'+add.lstrip();dest.write_text(updated);dest.with_suffix('.html').write_text(namespace['render'](updated))
    for suffix,key,value in [('_EVIDENCE.json','V115_appendix',dict(run=str(RUN),validation=valid,structural_explanations=str(out/'structural_explanations.md'),rule_lock=str(out/'RULE_LOCK.json'),scope='fixed enriched training pool; no outer heldout tissue edit or superiority claim')),('_SOURCES.json','V115_appendix_sources',{str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in [out/'VALIDATION_COMPLETE.json',out/'structural_explanations.md',out/'paired_comparison_summary.tsv',out/'RULE_LOCK.json',out/'MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md']})]:
        path=dest.parent/(dest.stem+suffix);data=json.loads(path.read_text()) if path.exists() else {};data[key]=value;js(path,data)
    path=dest.parent/(dest.stem+'_VALIDATION.json');data=json.loads(path.read_text()) if path.exists() else {};data.update(passed=True,markdown_sha256=sha(dest),html_sha256=sha(dest.with_suffix('.html')),latest_appendix='V1.15 J0-J5',latest_appendix_run=str(RUN),previous_document_backup=str(backup),scope_notes='Findings maintenance only; original experiment acceptance is linked separately.');js(path,data)
    updated_files={str(p):sha(p) for p in dest.parent.glob(dest.stem+'*') if p.is_file()}
    receipt=dict(passed=True,at=stamp,run=str(RUN),authorized_action='backup accepted findings, update current status summary, append V1.15 and synchronize reading version',previous_files=old,updated_sha256=updated_files,master_plan_and_historical_runs_unchanged=True,layer3_complete=False);js(out/'FINDINGS_UPDATE.json',receipt)
    report=out/'RESULTS.html';text=report.read_text();text=text.replace('</body>','<p>成果文档已备份并同步：<a href="FINDINGS_UPDATE.json">更新回执</a> · <a href="../../baseline_motif_perturbation_plan_20261015/results/MOTIF_INTERPRETABILITY_FINDINGS.html">成果阅读版</a>。</p></body>');report.write_text(text)
    final=json.loads((out/'FINAL_ARTIFACT_VERIFICATION.json').read_text());final.update(findings_published=True,findings_backup_files=len(old),findings_update_receipt_sha256=sha(out/'FINDINGS_UPDATE.json'),results_html_sha256=sha(report));js(out/'FINAL_ARTIFACT_VERIFICATION.json',final)
    manifest=json.loads((out/'ARTIFACT_MANIFEST.json').read_text())
    for entry in manifest['artifacts']:
        if entry['artifact']=='RESULTS.html':entry.update(sha256=sha(report),bytes=report.stat().st_size)
    manifest['artifacts'].append(dict(artifact='FINDINGS_UPDATE.json',path=str(out/'FINDINGS_UPDATE.json'),resolved_path=str((out/'FINDINGS_UPDATE.json').resolve()),bytes=(out/'FINDINGS_UPDATE.json').stat().st_size,sha256=sha(out/'FINDINGS_UPDATE.json')));manifest['findings_synchronized']=True;js(out/'ARTIFACT_MANIFEST.json',manifest)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
