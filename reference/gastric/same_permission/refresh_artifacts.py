"""R5 presentation-only QA refresh; no state/response/score/statistics execution."""
from core import *
from report import main as report_main
from finish import Links
from urllib.parse import unquote

def main():
    check_locks('R5');assert read(OUT/'R5_NUMERICAL_COMPLETE.json')['passed']
    protected_names=['NEW_FACTORS.tsv','FACTOR_RESPONSES.parquet','IDENTIFICATION_RESULTS.parquet','PATIENT_SEED_SUMMARY.tsv','PRIMARY_ESTIMATES.tsv','SOURCE_SENSITIVITY.tsv','MATCHING_BALANCE.tsv','QUERY_LOCK.json','MASK_LOCK.json','ANALYSIS_LOCK.json','L_SUPPORT_LOCK.tsv']
    before={n:sha(OUT/n) for n in protected_names}
    report_main()
    assert all(sha(OUT/n)==h for n,h in before.items())
    evidence=dict(at=now(),passed=True,presentation_only=True,reason='Separate full30 M/R/W from locked25 M/L in fixed-prefix figure; use already registered source tables',
        states_responses_scores_statistics_unchanged=before,new_states=0,new_responses=0,new_recovery_calls=0,new_fits=0,new_forwards=0,stopped_at='R5')
    js(OUT/'R5_PRESENTATION_QA.json',evidence)
    for n in ['VALIDATION_COMPLETE.json','R5_COMPLETE.json']:
        d=read(OUT/n);d['presentation_QA']=dict(passed=True,at=evidence['at'],record='R5_PRESENTATION_QA.json',new_experiments=0);js(OUT/n,d)
    excluded={'results/DATASET_MANIFEST.json','results/FINAL_ARTIFACT_VERIFICATION.json','results/MIGRATION_MANIFEST.tsv'}
    files=[];migration=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file():continue
        rel=str(p.relative_to(RUN))
        if rel.startswith(('logs/','cache/')) or rel in excluded:continue
        r=dict(path=rel,bytes=p.stat().st_size,sha256=sha(p));files.append(r)
        purpose='report_or_source_table'
        if rel.startswith('datasets/original_metadata/'):purpose='portable_original_graph_or_original_metadata'
        elif rel.startswith('datasets/states/'):purpose='portable_exact_sparse_relation_state_and_full_locus_delta'
        elif rel.startswith('datasets/identification/'):purpose='portable_numeric_blind_decoder_input_and_answer'
        elif rel.startswith('code'):purpose='reproduction_or_provenance_code'
        elif rel.startswith('protocol/'):purpose='registered_protocol_snapshot'
        migration.append(dict(r,purpose=purpose,external_file_required_for_local_read=False))
    save('MIGRATION_MANIFEST.tsv',migration);p=OUT/'MIGRATION_MANIFEST.tsv';files.append(dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)))
    js(OUT/'DATASET_MANIFEST.json',dict(at=now(),portable=True,files=files,exclusions=['logs/','cache/','results/FINAL_ARTIFACT_VERIFICATION.json','self'],
        sparse_state_reconstruction='original patient graph + exact independent all-window MASK entries; restore before codes',
        external_dependencies='SOURCE_MANIFEST_START.tsv; for full source audit/full rerun, not local numerical read'))
    parser=Links();parser.feed((RUN/'RESULTS.html').read_text())
    for path in parser.paths:assert (RUN/unquote(path)).is_file(),path
    for r in files:assert sha(RUN/r['path'])==r['sha256'] and (RUN/r['path']).stat().st_size==r['bytes']
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',dict(at=now(),passed=True,report_links_verified=len(parser.paths),portable_files_verified=len(files),
        dataset_manifest_sha256=sha(OUT/'DATASET_MANIFEST.json'),technical_acceptance=True,presentation_QA=True,stopped_at='R5'))
    log('R5_PRESENTATION_QA_COMPLETE',portable_files=len(files),new_experiments=0,stopped_at='R5')

if __name__=='__main__':main()
