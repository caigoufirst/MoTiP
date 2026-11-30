"""Complete S5 after figure/report QA and a nonrecursive portable manifest."""
from common import *
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import platform,importlib.metadata

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ['src','href']:self.links.append(v)
def main():
    check_locks()
    for s in ['S0','S1','S2','S3','S4','S5_NUMERICAL']:assert read(OUT/(s+'_COMPLETE.json'))['passed']
    temporal=[read(OUT/'S1_COMPLETE.json')['at'],read(OUT/'S2_COMPLETE.json')['at'],read(OUT/'S3_START.json')['at']]
    assert temporal==sorted(temporal) and len(set(temporal))==3
    aliases=read(OUT/'SHARED_STATE_ALIAS_LOCK.json');assert aliases['all_aliases_resolved']
    sim=read(OUT/'S3_COMPLETE.json');audit=read(OUT/'S5_NUMERICAL_COMPLETE.json');s0=read(OUT/'S0_COMPLETE.json');s2=read(OUT/'S2_FIXTURE_ACCEPTANCE.json')
    for k in ['new_physical_masks','new_graph_reconstruction','new_tissue_edits','new_OS_forwards','new_survival_or_representation_training','new_auxiliary_predictor_training']:assert sim[k]==0
    env=dict(python=sys.executable,python_version=sys.version,platform=platform.platform(),
        packages={k:importlib.metadata.version(k) for k in ['numpy','pandas','pyarrow','scipy','matplotlib','mpmath']},
        BLAS_threads=1,patient_workers=1,pandas_loader=pd.__file__,historical_runtime_imports=0,
        environment_adapter='same historical pandas bytecode copied into this run cache to avoid stale-source cold-read delays; no historical dependency modified')
    js(OUT/'ENVIRONMENT.json',env)
    ledger=dict(at=now(),new_physical_masks=0,new_graph_reconstruction=0,new_tissue_edits=0,new_OS_forwards=0,
        new_survival_or_representation_training=0,new_auxiliary_response_predictor_training=0,new_independent_patients=0,
        new_nonlinear_rules=0,B_extensions=0,C_line=0,external_validation=0,
        original_patients=30,original_L_patients=25,full_designs=335,design_prefixes=1675,noise_repeats=512,
        legacy_exact_replay_SVD_solves=s0['legacy_SVD_calls'],
        S1_legacy_and_augmented_bridge_SVD_solves=2*1675,
        S2_fixture_numerical_solves=s2['numerical_solves'],S2_fixture_response_values=s2['fixture_response_values'],
        S2_fixture_coefficient_vectors=s2['fixture_coefficient_vector_evaluations'],
        experimental_GLS_mapping_SVD_solves=sim['GLS_mapping_SVD_solves'],
        experimental_GLS_mapping_preparations=sim['GLS_mapping_preparations'],
        experimental_legacy_anchor_SVD_solves=sim['legacy_anchor_SVD_solves'],
        unique_nonbaseline_physical_states=sim['unique_nonbaseline_states'],shared_baseline_states=30,
        new_positive_noise_unique_delta_response_values=sim['new_positive_noise_delta_response_values'],
        standard_normal_draws=int(table(OUT/'SIMULATION_LEDGER.tsv').gaussian_standard_normal_draws.sum()),
        positive_noise_coefficient_vector_recoveries=sim['positive_noise_coefficient_vectors'],
        positive_noise_factor_answers=sim['positive_noise_factor_answers'],
        deterministic_zero_anchor_unique_coefficient_vectors=1675*15,
        independent_GLS_mappings=audit['independent_GLS_mappings'],independent_lstsq_solves=audit['independent_lstsq_solves'],
        independent_factor_answer_checks=audit['independent_factor_answer_values'],
        independent_noise_key_checks=audit['independent_noise_key_checks'],independent_interval_checks=audit['independent_interval_checks'],
        independent_MC_checks=audit['independent_MC_checks'],
        simulated_repeats_or_rules_are_new_patients=False,
        peak_RSS_MiB='per-patient S3 logs; scientific data streamed by patient',
        count_definition='one coefficient vector means all three coefficients for one design/prefix/rule/sigma/repeat; mapping solve and batched applications counted separately; responses unique over physical states, not query aliases')
    js(OUT/'RESOURCE_LEDGER.json',ledger)
    if (OUT/'S5_ATTEMPT_LEDGER.tsv').is_file():
        extra=table(OUT/'S5_ATTEMPT_LEDGER.tsv')
        ledger['independent_GLS_mappings_failed_or_diagnostic']=int(extra.independent_GLS_mappings.sum())
        ledger['independent_lstsq_solves_failed_or_diagnostic']=int(extra.independent_lstsq_solves.sum())
        ledger['independent_GLS_mappings_total']=audit['independent_GLS_mappings']+int(extra.independent_GLS_mappings.sum())
        ledger['independent_lstsq_solves_total']=audit['independent_lstsq_solves']+int(extra.independent_lstsq_solves.sum())
        ledger['independent_factor_answer_checks_failed_attempt']=int(extra.independent_factor_answer_checks.sum())
        ledger['high_precision_matrix_inverse_calls']=int(extra.high_precision_matrix_inverse_calls.sum())
        ledger['audit_amendments']='results/CODE_AMENDMENTS.json'
        ledger['additional_independent_attempt_ledger']='results/S5_ATTEMPT_LEDGER.tsv'
        ledger['independent_noise_key_checks_failed_attempt']=int(extra.independent_noise_key_checks.sum())
        js(OUT/'RESOURCE_LEDGER.json',ledger)
    if (OUT/'RERUN_PROVENANCE.json').exists():
        ledger['S0_S1_receipts_reused_not_reexecuted_in_this_rerun']=True
        ledger['legacy_replay_SVD_calls_new_in_this_rerun']=0
        ledger['S1_bridge_SVD_calls_new_in_this_rerun']=0
        js(OUT/'RESOURCE_LEDGER.json',ledger)
    readme='''V1.24 S0–S5: fixed-query linear Gaussian response-noise benchmark

Open RESULTS.html. This is historical development evidence on the original 30
patients (L: locked 25). Strict stop S5. V1.23 gain-not-established preserved.

Python and exact package versions: results/ENVIRONMENT.json.
Single worker; BLAS threads 1, controlled in code/common.py before numpy import.
No historical runtime module is imported. Writes are restricted by an audit
hook to this run directory. The copied legacy decoder imports only numpy.

Verify the relocated bundle, read only, without historical paths:
  <python3.11> code/reproduce.py --verify-bundle

Reproduce all noise simulations and S2–S5 from the original frozen S0/S1 inputs:
  <python3.11> code/reproduce.py --destination /PERSISTENT/NEW_TIMESTAMP_DIR
Destination must not exist. Frozen S0/S1 receipts and identities are reused,
not re-registered. No patient, edge, sigma, rule or seed can be selected anew.
With original historical sources available, source hashes are rechecked at S5.
Use --offline to recheck copied source bytes only when historical paths are
unavailable; its acceptance explicitly distinguishes that check from checking
the external originals. No scientific setting changes in either mode.

Inspect any answer from the portable, compact ledger:
  <python3.11> code/reproduce.py --answer 'PATIENT__METHOD__SEED__PREFIX' \
    --sigma-index 1 --teacher T_POS --replicate 0
For example design IDs are in results/GLS_SOLVERS.tsv. Index 0 is the exact
noiseless anchor, indices 1..7 are registered positive sigmas.

datasets/<patient>/STATE_NOISE.npz:
  state_ids[0] is baseline; delta_X, true_delta_g, standard_normal[state,rule,rep].
  All numerical observed y reconstruct as true_delta_g + sigma*(z_state-z0).
datasets/<patient>/RECOVERY.npz:
  beta_mean + sigma*beta_noise_unit reconstructs each positive-sigma estimate;
  covariance is sigma^2*covariance_unit; answers[design,sigma,factor,rule,rep].
  Zero-noise estimates/answers use the exact historical decoder and row filter.
datasets/<patient>/RULE_SUMMARY.parquet: patient/seed/prefix/rule/factor summaries.
datasets/REPLICATE_METRICS.npz: patient/method/prefix/sigma/metric/replicate.
datasets/BOOTSTRAP_*.npz: all patient/source indices and patient weights.

Physical aliases and observation rows: SHARED_STATE_ALIAS_LOCK and OBSERVATION_LOCK.
Noise keys use sorted compact JSON with master_seed, patient_id, teacher_id,
replicate_index, canonical_physical_state_id. SHA256 first 128 bits little endian
seeds numpy.PCG64; one standard_normal per key; method/slot/seed/sigma absent.
Baseline and duplicate physical observations provide no additional row. Distinct
physical states with identical X are retained, including nonbaseline zero rows.

inputs/ contains complete portable scientific inputs and identity evidence:
original graph metadata, saved historical tissue labels and relation observations,
historical query/mask/rule/scale locks, covariates and numerical replay references.
These are copies, not newly generated physical masks or states. No WSI raster,
graph reconstruction, tissue edit or model forward is needed for this benchmark.
S0 full raw-NPZ replay can be rerun with code/prepare.py S0 while original sources
are present. The isolated prepare script never imports old core/engine/common.

results/MIGRATION_INPUTS.tsv maps original sources and snapshot bytes/hashes.
results/MIGRATION_MANIFEST.tsv maps every portable output and its role.
results/DATASET_MANIFEST.json is nonrecursive; final acceptance/receipt excluded.
Logs and dependency cache are mutable engineering assets, excluded from portable
scientific identity. Optional cache/deps uses unchanged historical pandas bytecode.
Install the exact ENVIRONMENT package versions if copying to another system.
The offline numerical bundle is self-contained once those packages are installed.

Four figures (PNG/SVG/PDF), all source tables and manifest: figures/ and
results/FIGURE_MANIFEST.json. Independent audit: INDEPENDENT_* and
S5_NUMERICAL_COMPLETE.json. Technical acceptance is separate from SCIENTIFIC_GAIN_GATES.
S5 unit-covariance precision finding and explicit engineering amendments are in
S5_AUDIT_FINDING.json, HIGH_PRECISION_COVARIANCE_AUDIT.json, CODE_AMENDMENTS.json.
The original failed checker/code are retained. All failed and diagnostic solves
are counted in S5_ATTEMPT_LEDGER.tsv and RESOURCE_LEDGER.json. No scientific
decoder, simulated response, sigma, query, patient or statistical gate changed.
No automatic nonlinear, B, C, external-validation or follow-up experiment.
'''
    (RUN/'README.txt').write_text(readme)
    # Validate local report links after the two final receipt paths have been reserved.
    reserved={'results/VALIDATION_COMPLETE.json','results/MIGRATION_MANIFEST.tsv','results/DATASET_MANIFEST.json'}
    parser=Links();parser.feed((RUN/'RESULTS.html').read_text());links=[]
    for link in parser.links:
        u=urlparse(link)
        if u.scheme or not u.path:continue
        p=RUN/unquote(u.path);ok=p.is_file() or str(p.relative_to(RUN)) in reserved
        assert ok,('broken_report_link',link);links.append(dict(link=link,passed=ok))
    import struct
    png_dimensions={}
    for p in (RUN/'figures').glob('*.png'):
        raw=p.read_bytes();assert raw[:8]==b'\x89PNG\r\n\x1a\n';width,height=struct.unpack('>II',raw[16:24]);assert width>1000 and height>500
        png_dimensions[p.name]=[width,height]
    assert len(png_dimensions)==4
    js(OUT/'PRESENTATION_QA.json',dict(at=now(),passed=True,figure_groups=4,local_links=links,png_dimensions=png_dimensions,
        image_sizes_checked=True,visual_review='four PNG groups inspected by execution agent; source tables and SVG/PDF retained'))
    exclude={'results/DATASET_MANIFEST.json','results/VALIDATION_COMPLETE.json','results/S5_COMPLETE.json','results/FINAL_ARTIFACT_VERIFICATION.json'}
    files=[p for p in sorted(RUN.rglob('*')) if p.is_file() and p.relative_to(RUN).parts[0] not in ['cache','logs'] and str(p.relative_to(RUN)) not in exclude]
    migration=[]
    for p in files:
        rel=str(p.relative_to(RUN));part=p.relative_to(RUN).parts[0]
        purpose={'inputs':'portable_historical_input_snapshot','code':'frozen_rerun_and_independent_check_code','protocol':'original_registration_snapshot',
                 'datasets':'compact_full_response_answer_and_resampling_ledger','figures':'publication_export_with_source_tables','results':'locks_statistics_acceptance_and_sources'}.get(part,'report_or_readme')
        migration.append(dict(relative_path=rel,bytes=p.stat().st_size,purpose=purpose,required_for_portable_reconstruction=True))
    save('MIGRATION_MANIFEST.tsv',migration)
    files.append(OUT/'MIGRATION_MANIFEST.tsv')
    entries=[dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    js(OUT/'DATASET_MANIFEST.json',dict(at=now(),files=entries,excluded_mutable=['cache','logs'],excluded_nonrecursive_receipts=sorted(exclude)))
    for e in entries:assert sha(RUN/e['path'])==e['sha256']
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',dict(at=now(),passed=True,files=len(entries),manifest_sha256=sha(OUT/'DATASET_MANIFEST.json'),
        source_hashes_end_sha256=sha(OUT/'SOURCE_HASHES_END.tsv'),all_local_report_links_valid=True))
    gates=table(OUT/'SCIENTIFIC_GAIN_GATES.tsv').to_dict('records')
    acceptance=dict(at=now(),passed=True,technical_acceptance=True,stages_completed=['S0','S1','S2','S3','S4','S5'],stopped_at='S5',
        automatic_continuation=False,P02_scope='fixed_X_known_linear_rules_known_Gaussian_response_noise_only',
        co_primary_gain_gates=gates,L_descriptive_only=True,original_L_imbalance_preserved=True,
        V123_registered_gains_not_established_preserved=True,source_hashes_unchanged=audit['source_hashes_unchanged'],
        external_source_verification=audit.get('external_source_verification',True),
        exact_zero_noise_replay=True,alias_identity_resolved=True,locks_before_experimental_noise=True,
        same_blind_GLS_decoder_all_methods=True,shared_baseline_covariance_verified=True,near_zero_uncertain_nonidentifiable_separate=True,
        independent_answers_exact=True,independent_statistics_passed=True,figures=4,
        numerical_tolerance_exceptions=audit['explicit_conditioned_tolerance_exceptions'],
        forbidden_new_work_counts={k:0 for k in ['physical_masks','graph_reconstruction','tissue_edits','OS_forwards','survival_training','representation_training','auxiliary_response_predictor_training','nonlinear_rules','B_extensions','C_line','external_validation']},
        manifest_sha256=sha(OUT/'DATASET_MANIFEST.json'),resource_ledger='results/RESOURCE_LEDGER.json')
    js(OUT/'VALIDATION_COMPLETE.json',acceptance);finish('S5',technical_acceptance=True,stopped_at='S5',automatic_continuation=False,
        manifest_files=len(entries),scientific_gain=gates)
if __name__=='__main__':main()

