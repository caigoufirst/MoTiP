"""I5 authorized append only, after concrete delivery has passed verification."""
from pathlib import Path
import ast,datetime,hashlib,html,json,re,shutil,sys

RUN=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    valid=json.loads((RUN/'results/VALIDATION_COMPLETE.json').read_text());assert valid['passed'] and valid['tissue_pilot_complete'] and valid['layer3_complete'] is False
    assert json.loads((RUN/'results/FINAL_ARTIFACT_VERIFICATION.json').read_text())['passed']
    cfg=json.loads((RUN/'protocol/TISSUE_PILOT_CONFIG.json').read_text());dest=Path(cfg['sources']['existing_findings']);stem=dest.stem
    current=dest.read_text();addendum=(RUN/'results/MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md').read_text()
    assert '## 8. V1.14' not in current, 'V1.14 already appended; inspect the prior update receipt instead of appending twice'
    expected=json.loads((RUN/'inputs/protected_initial_hashes.json').read_text())[str(dest)]['sha256'];assert sha(dest)==expected
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    backup=RUN/'backups'/('findings_before_v114_'+stamp);backup.mkdir(parents=True,exist_ok=False);records=[]
    for path in dest.parent.glob(stem+'*'):
        if path.is_file():
            shutil.copy2(path,backup/path.name);records.append({'original':str(path),'backup':str(backup/path.name),'sha256':sha(path)})
    # Copy only the existing pure renderer functions, with no experiment import
    # or document table-regeneration entrypoint.
    renderer=RUN.parent/'baseline_motif_perturbation_plan_20261015/code/build_confirmed_findings.py'
    source=renderer.read_text();tree=ast.parse(source);functions=[ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ['inline','render']]
    namespace={'re':re,'html':html};exec('\n\n'.join(functions),namespace)
    updated=current.rstrip()+'\n\n'+addendum.lstrip()
    assert updated.startswith(current.rstrip())
    dest.write_text(updated);htmlpath=dest.with_suffix('.html');htmlpath.write_text(namespace['render'](updated))
    evidence_path=dest.parent/(stem+'_EVIDENCE.json');evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else {}
    evidence['V114_appendix']={'run':str(RUN),'validation':valid,'q1_patient_results':str(RUN/'results/q1_patient_model_results.tsv'),'scope':'six frozen-model training cases; no heldout tissue edit or causal claim'};js(evidence_path,evidence)
    sources_path=dest.parent/(stem+'_SOURCES.json');sources=json.loads(sources_path.read_text()) if sources_path.exists() else {}
    sources['V114_appendix_sources']={str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in [RUN/'results/VALIDATION_COMPLETE.json',RUN/'results/q1_patient_model_results.tsv',RUN/'results/I0_COMPLETE.json',RUN/'results/MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md']};js(sources_path,sources)
    validation_path=dest.parent/(stem+'_VALIDATION.json');document_validation=json.loads(validation_path.read_text()) if validation_path.exists() else {}
    document_validation.update(passed=True,markdown_sha256=sha(dest),html_sha256=sha(htmlpath),latest_appendix='V1.14 I0-I5',latest_appendix_run=str(RUN),previous_document_backup=str(backup),scope_notes='Document synchronization only; experiment acceptance is linked separately.')
    js(validation_path,document_validation)
    receipt={'passed':True,'at':stamp,'authorized_action':'append accepted V1.14 findings and synchronize reading version','append_only_old_markdown_preserved':True,'previous_files':records,'markdown':str(dest),'markdown_sha256':sha(dest),'html':str(htmlpath),'html_sha256':sha(htmlpath),'renderer_source_sha256':sha(renderer),'layer3_complete':False}
    js(RUN/'results/FINDINGS_UPDATE.json',receipt)
    report=RUN/'results/RESULTS.html';doc=report.read_text();note='<section><h2>成果文档已同步</h2><p>验收通过后已保存旧版并追加本轮结果。保护资产核验先于这项获准的文档更新；旧版哈希、备份及更新身份见 <a href="FINDINGS_UPDATE.json">更新回执</a>。<a href="../../baseline_motif_perturbation_plan_20261015/results/MOTIF_INTERPRETABILITY_FINDINGS.html">成果阅读版</a></p></section>'
    report.write_text(doc.replace('</body>',note+'</body>'))
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
