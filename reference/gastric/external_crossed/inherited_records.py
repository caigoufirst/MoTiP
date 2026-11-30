"""Retain original failed raw migration observations and user admission."""
from common import *
def main():
    sources=[EXT3/'locks/RAW32_NUMERIC_LOCK.json',EXT3/'results/RAW32_ENCODING_ACCEPTANCE.json',EXT3/'results/RAW32_CROSS_EXECUTION_DIAGNOSTIC.json',EXT3/'results/RAW_HISTORICAL_ASSET_AUDIT.json',EXT3/'locks/USER_RAW_MIGRATION_ADMISSION_AMENDMENT.json']
    findings=BASE/'baseline_motif_perturbation_plan_20261015/results'
    names=['MOTIF_INTERPRETABILITY_FINDINGS.md','MOTIF_INTERPRETABILITY_FINDINGS.html','MOTIF_INTERPRETABILITY_FINDINGS_EVIDENCE.json','MOTIF_INTERPRETABILITY_FINDINGS_SOURCES.json','MOTIF_INTERPRETABILITY_FINDINGS_VALIDATION.json']
    protection=sources+[findings/n for n in names]+[EXT5/'logs/FORWARD_EVENTS.jsonl']+[p for p in (EXT5/'locks').iterdir() if p.is_file()]
    rr=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p),role='inherited_raw_admission_or_protected_five_set_and_old_budget') for p in protection]
    table(OUT/'PROTECTED_INHERITED_START.tsv',rr)
    js(OUT/'INHERITED_RAW_MIGRATION.json',dict(at=now(),prior_numerical_failure_preserved=True,original_encoding_acceptance=read(sources[1]),cross_execution_diagnostic=read(sources[2]),user_admission=read(sources[4]),files=rr,new_encodings=0,old_error_not_reapplied_as_blocking_gate=True,protected_findings_files=[str(findings/n) for n in names],old_EXT5_budget_snapshot_preserved=True))
if __name__=='__main__':main()
