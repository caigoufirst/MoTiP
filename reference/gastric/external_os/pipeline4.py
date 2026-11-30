"""Continuous Y0--Y5 driver; semantic holds are branch-local, never zero effects."""
from common4 import *
import py_compile
ACCEPTANCES=['Y0_ACCEPTANCE','Y1_FORWARD_ACCEPTANCE','OS_STATISTICAL_UNIT_ACCEPTANCE','CT_AGGREGATION_UNIT_ACCEPTANCE','CT_MECHANISM_ADAPTER_ACCEPTANCE','CT_LEDGER_RANGE_ACCEPTANCE']
def freeze():
    for name in ACCEPTANCES:assert read(RUN/'results'/(name+'.json'))['passed'],name
    for p in (RUN/'code').glob('*.py'):py_compile.compile(str(p),cfile=str(RUN/'cache'/(p.name+'c')),doraise=True)
    source=read(RUN/'SOURCE_HASHES.json')
    for x in source['files']:assert sha(x['path'])==x['sha256'],('source changed',x['path'])
    protected=read(SOURCE/'locks/PROTECTED_FILES_BEFORE.json')['files'];snap=[]
    for row in protected:
        p=Path(row['path'])
        if p.exists() and not p.name.startswith('MOTIF_INTERPRETABILITY_FINDINGS'):snap.append(dict(path=str(p),sha256=sha(p)))
    for name in ['MANUSCRIPT.docx','MANUSCRIPT.pdf','SUPPLEMENTARY.docx','SUPPLEMENTARY.pdf']:
        p=Path('/data/yixuandai/dyx/paper_latest')/name;snap.append(dict(path=str(p),sha256=sha(p)))
    js(RUN/'locks/PROTECTED_INPUTS_BEFORE.json',dict(at=now(),files=snap,authorized_findings_five_files_excluded=True))
    config=read(PLAN/'PLAN_CONFIG.json');lock=dict(at=now(),status='frozen_before_external_CT_science_or_OS_metrics',protocol_config=config,source_analysis_lock_sha256=sha(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json'),source_query_lock_sha256=sha(SOURCE/'locks/QUERY_LOCK.json'),reuse_manifest_sha256=sha(RUN/'CT_STATE_REUSE_MANIFEST.tsv'),mapping_lock_sha256=sha(RUN/'locks/MAPPING_LOCK.json'),clinical_mapping_sha256=sha(RUN/'CLINICAL_MAPPING_VALIDATED.tsv'),admission_sha256=sha(RUN/'BRANCH_ADMISSION.json'),source_hashes_sha256=sha(RUN/'SOURCE_HASHES.json'),clinical_input_ranges_sha256=sha(RUN/'protocol/FROZEN_CT_INPUT_RANGES.pkl'),source_models=rows(RUN/'protocol/MODELS.tsv'),code_sha256={p.name:sha(p) for p in sorted((RUN/'code').glob('*.py'))},acceptance_sha256={n:sha(RUN/'results'/(n+'.json')) for n in ACCEPTANCES},primary_family_size=2,primary_confidence=.975,primary_bootstrap_seed=2026102202,OS_confidence=.95,OS_bootstrap_seed=2026102601,bootstrap_replicates=10000,CT_branches=read(RUN/'BRANCH_ADMISSION.json')['CT'],OS_branch=read(RUN/'BRANCH_ADMISSION.json')['OS'],numeric_threads=1,GPU_workers=0,new_graphs=0,new_encodings=0,new_predictor_fits=0,raw_exception_preserved=sha(SOURCE/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json'),scientific_scope_unchanged=True)
    for p in [RUN/'CT_OS_ANALYSIS_LOCK.json',RUN/'locks/CT_OS_ANALYSIS_LOCK.json']:js(p,lock);p.chmod(0o444)
    stage('Y1','historical_CT_interface_and_statistical_implementations_validated',historical_forward_receipt='results/Y1_FORWARD_ACCEPTANCE.json',external_CT_zero_edit='pending_source_semantics',validation_forward_attempts=16,CT_gate=lock['CT_branches']['status'],OS_gate=lock['OS_branch']['status'])
def main():
    assert not (RUN/'locks/PIPELINE_STARTED.json').exists(),'Do not start duplicate pipeline'
    js(RUN/'locks/PIPELINE_STARTED.json',dict(at=now(),pid=os.getpid(),continuous_Y0_Y5=True))
    freeze()
    from ct_engine import main as ct
    from ct_analysis import main as ct_analysis
    from run_os_evaluation import main as os_eval
    from deliver4 import main as deliver
    from external_sentinels import main as sentinels
    sentinels();ct();ct_analysis();os_eval();deliver()
    gate=read(RUN/'BRANCH_ADMISSION.json')
    js(RUN/'results/CONTINUOUS_Y0_Y5_COMPLETE.json',dict(at=now(),passed=True,scope='all_currently_executable_tasks',CT_scientific=gate['CT']['status'],OS_scientific=gate['OS']['status'],stop='Y5'))
if __name__=='__main__':main()
