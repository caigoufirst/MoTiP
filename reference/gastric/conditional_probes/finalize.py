"""Terminal dependency audit, artifact dictionary, link and output-hash receipts."""
from common import *
from html.parser import HTMLParser
import urllib.parse,ast
REQUIRED=['C0_COMPLETE.json','C1_COMPLETE.json','C2_C4_COMPLETE.json','C5_PAIRS_COMPLETE.json','C5_STATISTICS_COMPLETE.json','VALIDATION_COMPLETE.json','FOCUSED_COMPONENT_TRACE_COMPLETE.json']
class Links(HTMLParser):
    def __init__(self):super().__init__();self.refs=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if 'id' in d:self.ids.add(d['id'])
        for a in ['href','src']:
            if a in d:self.refs.append(d[a])
def prepare():
    lock=json.loads((RUN/'locks/INTERVENTION_LOCK.json').read_text())
    for name,key in [('interventions.tsv','interventions_sha256'),('paired_contrast_definitions.tsv','paired_sha256'),('input_states.parquet','state_sha256')]:assert sha(OUT/name)==lock[key],name
    for name in REQUIRED:assert json.loads((OUT/name).read_text())['status']=='passed',name
    manifest=json.loads((OUT/'inputs_manifest.json').read_text());original=set(manifest['files']);dependencies=json.loads((RUN/'inputs/backbone_dependency_manifest.json').read_text());merged=manifest['files'];rows=[]
    for p,meta in dependencies['files'].items():
        if p in merged:assert merged[p]['sha256']==meta['sha256']
        else:merged[p]=meta
    for p,meta in merged.items():
        digest=sha(p);assert digest==meta['sha256'],p
        rows.append(dict(path=p,captured_sha256=meta['sha256'],terminal_sha256=digest,unchanged=True,scope='first_read_training_or_replay_input' if p in original else 'supplemental_actual_constructor_dependency',historical_asset_hash_verified=dependencies['files'].get(p,{}).get('historical_asset_hash_verified',False)))
    save('terminal_input_recheck.tsv',rows);manifest['supplemental_actual_backbone_dependencies']=dict(path=str(RUN/'inputs/backbone_dependency_manifest.json'),capture=dependencies['captured_at'],historical_asset_hash_verified=dependencies['historical_assets_verified']);manifest['terminal_rechecked_files']=len(rows);manifest['terminal_rechecked_at']=now();js(OUT/'inputs_manifest.json',manifest)
    freeze=json.loads((RUN/'locks/MODEL_FREEZE.json').read_text())
    for entry in freeze['files']:assert sha(entry['path'])==entry['sha256'],entry['path']
    v=json.loads((OUT/'VALIDATION_COMPLETE.json').read_text());v.update(terminal_input_hashes_rechecked=len(rows),supplemental_dependencies=len(dependencies['files']),historical_backbone_asset_hashes_verified=dependencies['historical_assets_verified'],terminal_model_hashes_rechecked=len(freeze['files']),terminal_rechecked_at=now(),focused_four_component_trace=json.loads((OUT/'FOCUSED_COMPONENT_TRACE_COMPLETE.json').read_text()));js(OUT/'VALIDATION_COMPLETE.json',v)
    (RUN/'ARTIFACTS.txt').write_text('''C02/C03 V1.6 C0-C5 artifact dictionary

Run the report at results/RESULTS.html. All outputs are local and offline.
Run bash REPRODUCE.sh [fresh_absolute_sibling_directory] to reproduce. The
default creates a timestamped sibling; existing destinations are refused.
Required original assets and Python environment are linked in inputs_manifest
and environment.json; assets are not repackaged as new training results.

Model identity: bg CT/T, representation OLD9/MATCH9/EXT16, outer slot 0-29.
Slots 0-24 are 5x5 patient CV, slots 25-29 are source-group CV. Each development
patient has 5 held-out fits; each source-evaluation patient has one. All new
doses and edges reuse the same frozen final model in each slot/bg/representation.
Do not compare raw eta across fits: primary endpoints are delta_eta and
delta_risk730_pp, computed within fits before patient aggregation.

interventions.tsv: unique intervention_id for labelled operations and doses.
input_states.parquet: unique state_id for actual count input states.
One state can serve multiple operation labels and nominal dose aliases.
risk_responses.parquet key: slot,bg,representation,intervention_id.
feature_change_ledger.parquet key: slot,bg,representation,state_id,type,coordinate.
Join on slot,bg,representation,state_id to recover every changed coordinate.
Unchanged and zero-dose coordinates are absent from the normalized ledger.
Input counts before/after are stored in each response as JSON, including zeros.
For an ordinary transfer, donor/recipient A/P_num fields sum to delta_eta.
For JOINT co-reduction there is no receiver; donor/recipient convenience fields
do not encode the two co-reduced types. Use the normalized type ledger, total
delta_eta_A/P_num, or focused_count_component_trace.parquet, which explicitly
lists both types' four coordinates and validates their summed contribution.
Probability deltas must not be added across coordinates: risk is nonlinear.

patient_responses.parquet: development probabilities/deltas averaged over five
actual held-out predictions, source values from one held-out fit. Every label
preserves actual integer k, original donor/recipient counts and dose aliases.
summary.tsv: endpoint descriptions for all operations, half/full nominal q,
full population and within-training-range sensitivity. Targets without holders
are marked no_donor in full responses rather than negative evidence.
paired_contrasts.parquet: raw same-patient,fit,baseline,k contrasts.
patient_paired_contrasts.parquet: patient-first paired contrasts.
paired_contrasts.tsv: summary statistics, all prescribed receiver/count strata.
Patient and source-cluster intervals use shared 2000 global draws and are
conditional on frozen models. Empty subgroups retain explicit zero coverage.
baseline risk is reused from A original held-out saved predictions to avoid
batch-dependent last-bit floating errors; no model changes or recalibration.

OLD9 historical AP01/AP02 input states are marked existing replay; new budget
states are explicitly marked OLD9_new_prespecified_budget_point. C0 old shape
diagnostics are historical-response reanalysis. MATCH9/EXT16 are new training.
Canonical diagrams define exact targets; no real graph or tissue edit occurred.
Figure cases are chosen by original donor-count rank with patient-ID ties.

Failed attempts remain in logs and attempts/anchor_float_v0. Numerical policies
record Brier tail handling and stable logH replay; no hard tolerance was relaxed.
Scopes, all candidate scores, offsets, training rows and hashes are saved.
outputs_manifest.json excludes itself and disposable cache, and includes
code/protocol/inputs/models/locks/results/figures/logs plus archived attempts.
COMPLETE.json marks completion only after all gates, links and artefacts pass.
The window ends at C5. No triangle followup, mother-graph/tissue edits or the
remaining seven deletion target types were run.
''')
    js(RUN/'protocol/BASELINE_IDENTITY_RULE.json',dict(rule='reuse A-phase heldout_survival and AP increment for each patient/fit across all operation batches; zero input state pinned to saved original',observed_prior_batch_roundoff_max=4.440892098500626e-16,threshold_for_canonical_validation=1e-12,no_refit=True))
    js(OUT/'TERMINAL_PREPARE_COMPLETE.json',dict(status='passed',completed_at=now(),input_hashes=len(rows),frozen_model_hashes=len(freeze['files']),no_writes_to_historical_assets=True))
    say('TERMINAL_DEPENDENCIES_AND_MODELS_PASSED',inputs=len(rows),models=len(freeze['files']))
def finish():
    assert (OUT/'TERMINAL_PREPARE_COMPLETE.json').exists()
    for name in REQUIRED:assert json.loads((OUT/name).read_text())['status']=='passed'
    for p in (RUN/'code').glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    parser=Links();parser.feed((OUT/'RESULTS.html').read_text());checked=[]
    terminal={'COMPLETE.json','outputs_manifest.json'}
    for ref in parser.refs:
        uri=urllib.parse.urlsplit(ref)
        if uri.scheme:raise AssertionError('Offline report must not load an external dependency: '+ref)
        if not uri.path:
            assert uri.fragment in parser.ids,ref
        else:
            target=(OUT/urllib.parse.unquote(uri.path)).resolve();assert RUN==target or RUN in target.parents,ref
            assert target.exists() or uri.path in terminal,ref
        checked.append(dict(reference=ref,status='passed' if not uri.path or (OUT/uri.path).exists() else 'created_in_terminal_step'))
    save('report_link_validation.tsv',checked)
    assert len(list((RUN/'figures').glob('*.png')))==9
    for ext in ['.png','.svg','.pdf']:
        for p in (RUN/'figures').glob('*'+ext):assert p.stat().st_size>1000
    frozen=json.loads((RUN/'locks/MODEL_FREEZE.json').read_text());statistics=json.loads((OUT/'C5_STATISTICS_COMPLETE.json').read_text());v=json.loads((OUT/'VALIDATION_COMPLETE.json').read_text())
    js(OUT/'COMPLETE.json',dict(status='complete',version='1.6',completed_at=now(),run_directory=str(RUN),completed_phases=['C0','C1','C2','C3','C4','C5'],new_final_AP_fits=frozen['new_final_AP_fits'],new_inner_AP_fits=frozen['new_inner_AP_fits'],final_model_views=180,unique_state_fit_predictions=v['all_model_fit_intervention_states_checked'],labelled_fold_responses=v['labelled_responses'],patient_responses=statistics['patient_rows'],labelled_fold_paired_comparisons=v['paired_rows'],patient_paired_comparisons=statistics['paired_patient_rows'],primary_operations=7,supplementary_operations=4,plot_families=9,report='results/RESULTS.html',validation='results/VALIDATION_COMPLETE.json',historical_assets_read_only=True,models_frozen_after_C1=True,new_fits_after_freeze=0,no_unresolved_failure=True,deferred='all triangle followups, original graph/tissue editing, other seven deletion targets',stop_at_C5=True))
    # Hash every durable output, including COMPLETE, but avoid a circular hash.
    entries=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file() or RUN/'cache' in p.parents or '__pycache__' in p.parts or p==OUT/'outputs_manifest.json':continue
        entries.append(dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)))
    js(OUT/'outputs_manifest.json',dict(created_at=now(),algorithm='SHA256',files=entries,excluded=['cache/ temporary replay/materialization files','__pycache__/','results/outputs_manifest.json (self)'],all_durable_outputs_included=True))
    for ref in parser.refs:
        path=urllib.parse.urlsplit(ref).path
        if path:assert (OUT/urllib.parse.unquote(path)).exists(),ref
    say('C0_C5_COMPLETE',outputs_hashed=len(entries),report=str(OUT/'RESULTS.html'),primary=7,supplementary=4)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','finish']);args=p.parse_args();prepare() if args.stage=='prepare' else finish()
