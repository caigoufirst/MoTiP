"""Complete portable delivery, hash verification, and explicit P5 stop."""
from common import *
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import shutil,subprocess,platform,re,importlib.metadata as metadata

class Links(HTMLParser):
    def __init__(self):super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key in ['src','href'] and value:self.paths.append(value)

def verify_report(path):
    parser=Links();parser.feed(path.read_text());missing=[]
    for item in parser.paths:
        parsed=urlparse(item)
        if parsed.scheme or item.startswith('#'):continue
        file=(path.parent/unquote(parsed.path)).resolve()
        if not file.is_file():missing.append(item)
    return missing

def main():
    assert read(OUT/'P5_NUMERICAL_COMPLETE.json')['passed'] and read(OUT/'REPORT_FILES.json')['figures']
    assert read(OUT/'SOURCE_IDENTITY_COMPLETE.json')['passed']
    # Delivery validation: exact embedded curve data and every selector combination.
    report_text=(RUN/'RESULTS.html').read_text();match=re.search(r'<script>(.*?)</script>',report_text,re.S)
    assert match is not None
    embedded,_=json.JSONDecoder().raw_decode(match.group(1).split('const rows=',1)[1])
    expected=frame(OUT/'AREA_RISK_CURVES.parquet').to_dict('records')
    assert len(embedded)==len(expected)
    for actual,want in zip(embedded,expected):
        assert set(actual)==set(want)
        for key,value in want.items():
            if pd.isna(value):assert actual[key] is None,('embedded report null mismatch',key)
            else:assert actual[key]==value,('embedded report data mismatch',key)
    ui=dict(passed=True,embedded_curve_data_exact=True,curve_rows=len(embedded),browser_rendering_claim=False)
    node=shutil.which('node')
    if node:
        check=subprocess.run([node,str(RUN/'code/report_ui_check.js'),str(RUN/'RESULTS.html')],capture_output=True,text=True)
        assert check.returncode==0,('report script failed',check.stderr[-1000:])
        ui.update(json.loads(check.stdout))
    else:ui['script_execution']='not_available_no_Node'
    js(OUT/'REPORT_INTERACTION_ACCEPTANCE.json',dict(at=now(),**ui))
    p3=read(OUT/'P3_COMPLETE.json');p4=read(OUT/'P4_COMPLETE.json');fixture=read(OUT/'ENGINE_FIXTURE_ATTEMPTS.json')
    engineering=[read(p) for p in (RUN/'datasets/patients').glob('*/P1_COMPLETE.json')]
    engineering_nonzero=sum(r['unique_states'] for r in engineering)
    independent_nonzero=read(OUT/'ENGINE_INDEPENDENT_SAVED_STATE_FIXTURE.json')['nonzero_independent_audit_model_forwards']
    main_nonzero=4*engineering_nonzero+p3['nonzero_model_forwards']
    audit_nonzero=independent_nonzero+p3['nonzero_unique_states']*4
    svds=fixture['fixture_SVD_total']+p4['SVD_systems']
    recoveries=fixture['fixture_numeric_rule_recovery_total']+p4['known_rule_recoveries']+6*p4['primary_patients']
    assert svds<=130 and recoveries<=1950 and main_nonzero+audit_nonzero<=7280
    assert read(OUT/'MASK_LOCK.json')['all_scoped_nonzero_candidate_count']<=1820
    budget=dict(at=now(),case_worker_authorization=read(OUT/'RUNTIME_WORKER_CONFIG.json'),
        evaluation_logical_queries_per_patient=dict(M19_tissue=15,W_tissue=5,Mnext_tissue=5,A_M_ID=5,A_W_ID=5),
        physical_measurements_shared_between_A_B=True,W_deterministic_path_reused_without_extra_patient_weight=True,
        planned_nonzero_physical_candidates=read(OUT/'MASK_LOCK.json')['all_scoped_nonzero_candidate_count'],physical_candidate_cap=1820,
        engineering_unique_measured_nonzero_states=engineering_nonzero,evaluation_unique_nonzero_states=p3['nonzero_unique_states'],
        nonzero_main_model_forwards=main_nonzero,nonzero_independent_audit_model_forwards=audit_nonzero,
        total_nonzero_model_forwards=main_nonzero+audit_nonzero,nonzero_model_forward_cap=7280,
        baseline_reference_batch_calls=8,baseline_reference_original_patient_model_evaluations=8*345,
        original_zero_and_sham_patient_model_forwards=(6+59)*8,
        engine_baseline_model_forwards=sum(r['baseline_model_forwards'] for r in engineering)+p3['baseline_replay_model_forwards'],
        evaluation_zero_action_main_model_forwards=p3['zero_action_model_forwards'],
        evaluation_zero_action_independent_model_forwards=p3['zero_action_model_forwards'],
        P5_independent_original_model_forwards=59*4,
        full_restore_model_forwards=sum(r['restore_model_forwards'] for r in engineering)+p3['restore_model_forwards'],
        benchmark_SVD_systems=p4['SVD_systems'],fixture_SVDs_all_attempts_conservatively_counted=fixture['fixture_SVD_total'],
        total_SVDs=svds,SVD_cap=130,benchmark_numeric_rule_recoveries=p4['known_rule_recoveries'],
        independent_numeric_basis_recoveries=6*p4['primary_patients'],fixture_numeric_recoveries_all_attempts=fixture['fixture_numeric_rule_recovery_total'],
        total_numeric_rule_recoveries=recoveries,numeric_rule_recovery_cap=1950,
        additional_all15_recipe_output_comparisons_by_linearity=p4['known_rule_recoveries'],
        new_survival_fits=0,new_representation_fits=0,new_G_R_fits=0,compute_speed_comparison_claim=False)
    js(OUT/'COMPUTATION_BUDGET.json',budget)
    # Preserve source code lineage without changing any historical file.
    lineage=[]
    for p in (RUN/'code').glob('*.py'):
        old=RUN/'code_provenance/v120'/p.name
        lineage.append(dict(file=p.name,sha256=sha(p),historical_same_name_sha256=sha(old) if old.exists() else None,
            exact_historical_copy=old.exists() and sha(old)==sha(p),isolated_output_binding=True))
    save('IMPLEMENTATION_PROVENANCE.tsv',lineage)
    env=dict(python=sys.executable,python_version=sys.version,platform=platform.platform(),packages={})
    for name in ['numpy','pandas','pyarrow','scipy','shapely','mpmath','matplotlib']:
        env['packages'][name]=metadata.version(name)
    js(OUT/'ENVIRONMENT.json',env)
    (RUN/'code/requirements.lock.txt').write_text('\n'.join(k+'=='+v for k,v in env['packages'].items())+'\n')
    readme=f'''V1.21 — completed registered P0–P5 scope; stop after P5.

Primary report: ../RESULTS.html. Numerical acceptance, source data, code locks,
all masks, graph states, risk/eta ledgers, restores and figure source tables are
under ../results and ../datasets. The protocol snapshot is immutable.

Python: {sys.executable}
Print the exact rerun order without executing:
  {sys.executable} -B code/reproduce.py --destination /data1/yixuandai/NEW_V121_REPLAY
Execute the frozen pipeline in a NEW persistent directory:
  {sys.executable} -B code/reproduce.py --destination /data1/yixuandai/NEW_V121_REPLAY --execute
Existing destinations are refused. A failed resource/identity/engine gate stops
the rerun; do not drop cases/doses or score a technical failure as zero.

The current user explicitly authorized a ceiling of 32 CPU case workers. Each
numeric worker uses one thread; RAM admission controls actual concurrency.
RUNTIME_WORKER_CONFIG.json records this override without rewriting CONFIG.json.

Read a relocated state WITHOUT importing a write-bound runtime:
  {sys.executable} -B code/portable_read.py --root RELOCATED_ROOT --state MASK_ID --verify-hashes
Optional --prefix-map MAP.json maps old absolute EXTERNAL source prefixes to
their relocated paths. Internal state data use STATE_INDEX.relative_folder.
Move/copy the run directory as a whole; dataset artifacts are ordinary NPZ,
Parquet, TSV, JSON, gzip-pickle, SVG, PNG and HTML. The read-only reader uses
NPZ/Parquet and never imports pickle runtime classes or writes an old root.

Full recomputation needs the read-only external dependencies listed, with
SHA256/bytes, in EXTERNAL_DEPENDENCIES.json and WSI_SOURCE_IDENTITY.tsv. These
include frozen models and transforms, original source graphs, labels, packed
pixel supports, PCA/prototypes and patch feature arrays; the large source
archive is not duplicated. Raw WSI patient/slide/source/path/bytes were checked;
raw image contents were not re-extracted or rehashed. Actual model inputs and
their derived sources were hashed. Keep the recorded paths, or restore those
paths to the exact verified dependencies before a full rerun. No alternate
model, training offset, patient subset, threshold or response rule is allowed.

The native AP kernel source and binary are in code/native. Independent audit
recounts every saved AP type/opportunity and checks a fixed first three keys per
order per state by Python canonicalization. It recomputes all parent partitions,
all induced 2/3-node C/P/U observations and cross-window locus components,
locus pixel/moment supports, coarse/global/local inputs, A/L/T factors and all
four model predictions independently. Independent A verification uses 80-digit
eigendecomposition on three numeric basis response columns, then checks all
15 recipe outputs by linearity. The production solver sees only numeric X/y.
Fixture reruns (including the repaired default-NA parsing of the literal null
family) are preserved in ENGINE_FIXTURE_ATTEMPTS and counted in the budget.

Historical V1.20 conclusions and six not_verified invariants remain unchanged.
A is a simulated-rule identification benchmark, B a frozen-model computational
area-efficiency task. Neither is new external confirmation or clinical benefit.

Manifest hash exclusions are explicit: live runtime logs, the input-tracking
manifest, the dataset manifest itself and closing control receipts are excluded
to avoid circular/self-changing hashes. All substantive source data, scientific
code, figures, reports and protocol files are enumerated with relative paths.

The embedded curve rows are compared exactly to AREA_RISK_CURVES.parquet.
When Node is available, report_ui_check.js executes the offline script with a
minimal DOM and checks all 120 patient/model selector combinations (3000 query
points). REPORT_INTERACTION_ACCEPTANCE.json records this limited execution
scope; it does not claim browser rendering. Run this check independently with:
  node code/report_ui_check.js RESULTS.html
'''
    (RUN/'code/README.txt').write_text(readme)
    (OUT/'NEXT_EXECUTION.txt').write_text('V1.21 P0–P5 已完成并在 P5 停止。\n不自动扩患者、换目标、加噪声、调算法/阈值/剂量或继续其他阶段。\n完成标志与优势成立分别见 CLAIM_MATRIX.json 和 VALIDATION_COMPLETE.json。\n重训生存/表示/G/R 模型次数均为 0；历史资产及总方案未改写。\n复跑入口仅供明确启动新的持久化运行，不会自动执行。\n')
    save('TECHNICAL_FAILURES.tsv',pd.DataFrame(columns=['patient_id','stage','error','unresolved']))
    fixes=[dict(stage='P1',issue='literal_null_family_parsed_as_default_NA',resolution='keep_default_na=False; all5 families and exact NULL zero rule verified',scientific_rule_changed=False),
        dict(stage='P1',issue='independent_accepted_state_reader_requires_explicit_window_node_order',resolution='persist window nodes and AP window metadata; no labels or measurements changed',scientific_rule_changed=False)]
    save('ENGINEERING_FIXES.tsv',fixes)
    external=json.loads(MANIFEST.read_text())['inputs'];dependencies=[]
    for path,r in external.items():
        actual=sha(path);assert actual==r['sha256'],('external dependency changed',path)
        dependencies.append(dict(path=path,bytes=Path(path).stat().st_size,sha256=actual,read_only=True))
    js(OUT/'EXTERNAL_DEPENDENCIES.json',dict(at=now(),files=dependencies,all_hashes_reverified=True,
        migration='relative internal artifacts; optional external source prefix map for reader; full rerun needs exact recorded source dependencies'))
    # Relocation smoke test: copy one fixed first state into another root and compare independent read digests.
    idx=frame(OUT/'STATE_INDEX.tsv');transitions=frame(OUT/'ACTUAL_TRANSITIONS.tsv')
    assert set(transitions.mask_id)==set(idx.mask_id) and len(transitions)==len(idx)
    for column in ['motif_instances','parent_instances','state_index','label_area_matrix','window_relation_overrides']:
        for path in transitions[column].dropna():assert (RUN/path).is_file(),path
    row=idx.iloc[0];relocated=RUN/'cache/MIGRATION_READER_FIXTURE'
    if not relocated.exists():
        (relocated/'results').mkdir(parents=True)
        shutil.copy2(OUT/'STATE_INDEX.tsv',relocated/'results/STATE_INDEX.tsv')
        shutil.copytree(RUN/row.relative_folder,relocated/row.relative_folder)
    def reader(root):
        r=subprocess.run([sys.executable,'-B',str(RUN/'code/portable_read.py'),'--root',str(root),'--state',row.mask_id],capture_output=True,text=True)
        assert r.returncode==0,r.stderr;return json.loads(r.stdout)
    original=reader(RUN);moved=reader(relocated)
    assert original['input_array_digest']==moved['input_array_digest'] and original['tables']==moved['tables']
    js(OUT/'MIGRATION_ACCEPTANCE.json',dict(passed=True,at=now(),state=row.mask_id,relative_paths_work=True,input_array_digest=original['input_array_digest'],
        read_only_reader_does_not_import_runtime=True,relocated_root=str(relocated),external_dependencies_explicit=True))
    # Create the manifest before checking report links to its final location.
    excluded={'results/DATASET_MANIFEST.json','results/VALIDATION_COMPLETE.json','results/FINAL_ARTIFACT_VERIFICATION.json','results/P5_COMPLETE.json','inputs_manifest.json'}
    outputs=[]
    for p in sorted(RUN.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(RUN).as_posix()
        if rel in excluded or rel.startswith('logs/') or rel.startswith('cache/MIGRATION_READER_FIXTURE/'):continue
        outputs.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    js(OUT/'DATASET_MANIFEST.json',dict(at=now(),root_at_execution=str(RUN),format='V1.21_relative_artifact_manifest',outputs=outputs,
        external_dependencies='results/EXTERNAL_DEPENDENCIES.json',external_source_identity='results/WSI_SOURCE_IDENTITY.tsv',
        hash_exclusions=sorted(excluded)+['logs/**','cache/MIGRATION_READER_FIXTURE/**'],
        states=len(idx),all_original_candidate_patients=59,complete_registered_scope=True))
    missing=verify_report(RUN/'RESULTS.html')+verify_report(OUT/'RESULTS.html');assert not missing,('broken report links',missing)
    for row in frame(OUT/'FIGURE_MANIFEST.tsv').itertuples():
        for ext in ['svg','png']:assert (RUN/'figures'/(row.figure+'.'+ext)).stat().st_size>100
        for name in row.sources.split(';'):assert (OUT/name).is_file()
    disk=shutil.disk_usage(RUN);assert disk.free>=20*10**9
    # Native and immutable historical measurement implementations retain their identity.
    for name in ['measurement.py','original_numeric.py','original_geometry_functions.py','exact_geometry.py','packed_support.py','frozen_forward.py','forward_cache.py','tissue_ledgers.py']:
        assert sha(RUN/'code'/name)==sha(RUN/'code_provenance/v120'/name),name
    validation=read(OUT/'VALIDATION_COMPLETE.json');validation.update(artifact_package_complete=True,report_links_verified=True,
        six_figure_groups_and_sources=True,portable_reader_passed=True,all_external_dependencies_rehashed=True,
        computation_budget_passed=True,source_identity_complete=True,final_free_bytes=disk.free,
        embedded_curve_data_exact=True,report_interaction_acceptance='results/REPORT_INTERACTION_ACCEPTANCE.json',
        report='RESULTS.html',dataset_manifest='results/DATASET_MANIFEST.json',stopped_after='P5')
    js(OUT/'VALIDATION_COMPLETE.json',validation)
    final=dict(passed=True,at=now(),outputs=len(outputs),substantive_bytes=sum(x['bytes'] for x in outputs),
        dataset_manifest_sha256=sha(OUT/'DATASET_MANIFEST.json'),validation_sha256=sha(OUT/'VALIDATION_COMPLETE.json'),
        broken_links=0,figures=6,all_sources_present=True,external_dependency_files=len(dependencies),
        historical_sources_unchanged=True,free_bytes=disk.free,stage='P5',stop=True)
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',final);js(OUT/'P5_COMPLETE.json',dict(passed=True,at=now(),stopped=True,next_stage_started=False))
    say('P5_COMPLETE_STOP',report=str(RUN/'RESULTS.html'),outputs=len(outputs),free_GB=disk.free/1e9)

if __name__=='__main__':main()
