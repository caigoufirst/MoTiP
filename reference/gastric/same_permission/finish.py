"""R5 acceptance, portable manifests, figures/report, then unconditional stop."""
from core import *
from validate import validate
from report import main as report_main
from html.parser import HTMLParser
from urllib.parse import unquote

class Links(HTMLParser):
    def __init__(self):super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ['href','src'] and v and not v.startswith(('#','https:','http:','data:')):self.paths.append(v.split('#')[0])

def main():
    validate()
    r0=read(OUT/'R0_COMPLETE.json');r1=read(OUT/'R1_COMPLETE.json');r2=read(OUT/'R2_COMPLETE.json');r3=read(OUT/'R3_COMPLETE.json');r5=read(OUT/'R5_NUMERICAL_COMPLETE.json')
    gates=read(OUT/'R4_COMPLETE.json')['comparisons']
    budget=dict(at=now(),max_candidate_relation_states_before_dedup=900,candidate_relation_states_before_dedup=r1['candidate_relation_states_before_dedup'],
        unique_new_relation_states=r2['unique_states'],technical_sentinel_extra_states=0,new_development_nonzero_states=0,
        new_tissue_masks=0,new_survival_forwards=0,new_training=0,new_auxiliary_response_predictor_fits=0,new_independent_patients=0,
        new_nonlinear_or_noise_experiments=0,B_curve_extension=0,external_validation=0,
        original_patients=30,screened_reference=59,development_original_metadata=48,seeds_per_new_arm=5,
        R0_historical_design_replay_SVD_calls=60,R3_blind_SVD_calls=r3['blind_SVD_recovery_calls'],R3_interface_fixture_SVD_calls=2,
        R5_independent_SVD_calls=r5['independent_SVD_calls'],R5_independently_audited_design_prefixes=r5['independent_scoring_design_prefixes'],
        R5_independent_full_count_checks=r5['independent_count_checks'],new_unique_state_rule_responses=r3['new_state_rule_responses'],
        note='Recovery/independent numerical solves explicitly counted; these are not trained response predictors. Re-enumeration/restore of a locked state does not create a new candidate state.')
    js(OUT/'COMPUTATION_BUDGET.json',budget)
    (RUN/'README.txt').write_text('''V1.23 R0–R5: same-permission relation query attribution

Open RESULTS.html. Protocol snapshot: protocol/PLAN.html and CONFIG.json.
Original historical assets are read only. No new independent patients.

Runtime: Python 3.11, numpy/pandas/pyarrow/scipy/matplotlib from the original
V1.21 environment recorded in results/ENVIRONMENT.json. BLAS threads=1;
patient workers=1. The original runtime common/engine/design is never imported.
Only the standalone numpy-only decoder and oracle are copied verbatim after
output binding audit. core.py rejects all writes outside the new run.

Verify a relocated complete bundle (read only; no historical paths needed):
  python code/reproduce.py --verify-bundle

Full registered R0–R5 rerun, with historical sources still available:
  python code/reproduce.py --destination /PERSISTENT/NEW_TIMESTAMPED_DIRECTORY
The destination must not exist. All candidate/matching/mask/support locks are
created before any new edited state or new simulation response. It stops at R5.
Original absolute dependencies and hashes: SOURCE_MANIFEST_START/END.tsv.
The scope is six registered counts plus A/L/T; not all survival inputs.

Portable scientific inputs:
  datasets/original_metadata/<patient>/: original parents, all window pair
    decisions, all coarse/AP window definitions and nodes for evaluation cases,
    original source arrays, identity and baseline six-type locus groups.
  results/QUERY_LOCK.json + MASK_LOCK.json: all physical mask/slot identities.
  datasets/states/<mask>/: exact sparse all-window P->0 mask, six factors,
    changed-window observations and all changed spatial locus components.
    Reconstruct a full state by applying MASK.json entries to its patient
    original all_pair_decisions; each state starts from the original graph.
    Restore by assigning each entry's before code. Labels/parents/areas and
    geometry are unchanged. C windows remain C.
  datasets/identification/: X/y/answers/spectra for each fixed prefix and design.
  results/REUSED_FACTORS.tsv, REUSED_FACTOR_SCALE_LOCK.json and
    protocol/TEACHERS.tsv: original shared inputs for scoring and replay.
  MATCH_COVARIATES.parquet and MATCH_SCALE_LOCK.json: all original candidates
    and development-only matching scale; no response is needed for selection.
  datasets/BOOTSTRAP_*.npz: exact patient/source cluster resampling indices.

All TSV, parquet, JSON and NPZ source tables are retained. DATASET_MANIFEST.json
hashes portable files. MIGRATION_MANIFEST.tsv maps their purposes. Logs/cache
are retained but excluded from portable scientific identity (mutable run log
and matplotlib cache); FINAL_ARTIFACT_VERIFICATION.json is the nonrecursive
manifest verification receipt. No original WSI raster or model is necessary
for local six-count/score reconstruction; full source identity audit requires
the original external files.

Technical validation: R5_NUMERICAL_COMPLETE.json and VALIDATION_COMPLETE.json.
Scientific directional support: SCIENTIFIC_GAIN_GATES.tsv and CLAIM_MATRIX.tsv.
NA matching support is distinct from an unidentifiable valid design. Historical
M/W whole-tool scores remain 29/30 and 21/30, with no repeated superiority test.
Strict stop: R5. No automatic noise/nonlinear/B/C/new-patient continuation.
''')
    import platform
    js(OUT/'ENVIRONMENT.json',dict(python=sys.executable,python_version=sys.version,platform=platform.platform(),
        packages={k:__import__(k).__version__ for k in ['numpy','pandas','pyarrow','scipy','matplotlib']},BLAS_threads=1,patient_workers=1))
    report_main()
    # Check every report hyperlink after its expected final targets exist.
    checks=dict(at=now(),passed=True,technical_acceptance=True,scientific_gain=gates,stages_completed=['R0','R1','R2','R3','R4','R5'],
        stopped_at='R5',automatic_continuation=False,scope='P01_A_same_permission_historical_method_attribution',
        zero_edit_pass=True,restore_pass=True,independent_full_six_count_pass=True,independent_scoring_pass=True,
        independent_intervals_pass=True,original_M_W_answers_exact=True,source_hashes_unchanged=True,
        source_protection_files=r5['historical_assets_unchanged'],new_independent_confirmation=False,
        budget=budget,limitations=['noiseless linear 3-factor task','historical 30 patients','four small source clusters','L depends on target M design','six counts only, not all survival inputs'])
    js(OUT/'VALIDATION_COMPLETE.json',checks);js(OUT/'R5_COMPLETE.json',checks)
    files=[]
    exclude={'results/DATASET_MANIFEST.json','results/FINAL_ARTIFACT_VERIFICATION.json','results/MIGRATION_MANIFEST.tsv'}
    for p in sorted(RUN.rglob('*')):
        if not p.is_file():continue
        rel=str(p.relative_to(RUN))
        if rel.startswith(('logs/','cache/')) or rel in exclude:continue
        files.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    rows=[]
    for r in files:
        name=r['path'];purpose='report_or_source_table'
        if name.startswith('datasets/original_metadata/'):purpose='portable_original_graph_or_original_metadata'
        elif name.startswith('datasets/states/'):purpose='portable_exact_sparse_relation_state_and_full_locus_delta'
        elif name.startswith('datasets/identification/'):purpose='portable_numeric_blind_decoder_input_and_answer'
        elif name.startswith('code'):purpose='reproduction_or_provenance_code'
        elif name.startswith('protocol/'):purpose='registered_protocol_snapshot'
        rows.append(dict(r,purpose=purpose,external_file_required_for_local_read=False))
    save('MIGRATION_MANIFEST.tsv',rows)
    mp=OUT/'MIGRATION_MANIFEST.tsv';files.append(dict(path=str(mp.relative_to(RUN)),bytes=mp.stat().st_size,sha256=sha(mp)))
    js(OUT/'DATASET_MANIFEST.json',dict(at=now(),portable=True,files=files,exclusions=['logs/','cache/','results/FINAL_ARTIFACT_VERIFICATION.json','self'],
        sparse_state_reconstruction='original patient graph + all-window exact MASK entries; restore before codes; each state independent',
        external_dependencies='SOURCE_MANIFEST_START.tsv; needed only for full source audit/full rerun, not portable numerical read'))
    parser=Links();parser.feed((RUN/'RESULTS.html').read_text())
    for path in parser.paths:assert (RUN/unquote(path)).is_file(),('broken report link',path)
    for r in files:
        p=RUN/r['path'];assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',dict(at=now(),passed=True,report_links_verified=len(parser.paths),portable_files_verified=len(files),
        dataset_manifest_sha256=sha(OUT/'DATASET_MANIFEST.json'),technical_acceptance=True,stopped_at='R5'))
    log('R5_COMPLETE_STOP',report=str(RUN/'RESULTS.html'),technical_acceptance=True,scientific_gain=gates,portable_files=len(files))

if __name__=='__main__':main()
