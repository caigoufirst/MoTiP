"""One source release shared by both cohorts; no native binaries or WSI assets."""
from pathlib import Path
import ast,hashlib,importlib.metadata as metadata,json,tarfile,io,os
from common import read,write,sha,now,log

GATES=['FRONTEND_FIXTURES.json','GRAPH_FIXTURES.json','MODEL_COMPONENT_FIXTURES.json','PERTURBATION_FIXTURES.json','NESTED_FIXTURES.json','INTEGRATION_FIXTURES.json','CACHE_EQUIVALENCE.json','SVD_FIXTURES.json','SVD_COMPATIBILITY.json','UNION_FIXTURES.json','GEOMETRY_COMPATIBILITY.json','TARGET_SELECTION_FIXTURES.json']
SCIENCE_KEYS=['pretrained_encoder','geometry','representation','validation','editing','endpoints','inference','target_selection','cohort_screening']

def science(c):
    from identification import teachers,SIGMAS
    from matching import COVARIATES,SEEDS
    from probes import DOSES
    return dict(protocol_science={k:c['protocol'][k] for k in SCIENCE_KEYS},
        local_K50=dict(seed=11,n_init=20,max_iter=300,tolerance=1e-4,training_sample_cap=20000,algorithm='lloyd',area_weighted_fit=False),
        global_dictionary=dict(states=20,SVD_dimensions=32,scope='each_registered_training_scope',weights='each_patient_equal; within_patient_area_proportional',
            scaling='global_train_weighted; SVD_on_within_WSI_residual; prediction_projects_absolute_scaled_patch_features',seed=11,n_init=20),
        clinical=dict(age='training_median_plus_missing_indicator',gender='training_categorical_with_unknown',stage='verbatim_training_categorical_with_unknown',ridge=0.,ties='Breslow'),
        backbone=dict(CT='CT_WEAK_LOCAL_ON',CT_candidates={'local_penalties':[1.6,.4,.16,.04],'fusion_lambdas':[10.,1.,.1,.01]},
            candidate_order='fusion_lambda_outer_then_local_penalty',T='M0_REG_ON',T_candidates={'ranks':[2,4],'ridge':.003},
            selection='maximum_mean_inner_risk730_Uno_C; ties_within_1e-10_original_candidate_order',
            clinical_tissue_offsets='own_3fold_crossfits; all_nested_learned_components_training_owned'),
        AP=dict(selection='original_R9: >=10 and >=10% active patients, >=3 TSS, >=3 distinct connected U triangles; top20/order; 100 source-stratified bootstraps hits>=80; all leave-one-TSS-out; top<=9',
            seed=20261008,triangle_selection='V2: reserve primary from full training-operable repeated-state pool; top20 coarse gross contribution then budget-guaranteed PCP patient coverage, complete background coverage, gross contribution and canonical ties; fill four remaining slots from original N2/Dglobal1/Djoint1/H1 shortlist',
            lambdas=[100.,10.,1.,.1,.01],selection_rule='paired-difference one-SE; choose largest eligible ridge; one upward extension because all V1 CT folds selected the previous upper boundary',
            representation='original selected AP count-density/opportunity plus registered family amount and mass-weighted Helmert allocation',
            new_open_coordinates='primary repeated-source family same-source P-to-zero three types; all six coordinates declared before fit',
            baseline='frozen_selected_backbone_baseline; AP increment jointly refit using crossfit backbone offset; no new AP baseline'),
        identification=dict(teachers=teachers(),factor_scale='training_patient_equal_IQR_else_population_SD; zero scale unavailable',
            factors=['source_valid_area/total_valid_area','unique_physical_source_source_P_pairs/D_mm2','(N_PCP-N_PCC)/(1+sum_registered_six_counts)'],
            query_budget=5,M_queries=['motif_fixed_q.005_seed20261015','motif_fixed_q.025_seed20261015','PCP_source_pair_P_to_0','PCC_source_pair_P_to_0','PPP_source_pair_P_to_0'],
            W_queries='five_global_runnerup_budgets',relative_SVD_cutoff=1e-8,coordinate_tolerance=1e-8,zero_band=.001,teacher_family_weighting='five_equal_families'),
        controls=dict(seeds=SEEDS,covariates=COVARIATES,scale='training_patient_equal_population_moments',caliper='each of 9 geometry coordinates <=1 training SD',
            distance='mean squared 9 geometry z differences plus mean squared 40 neighbor marginal z differences',nearest_top_k=10,without_replacement=True,
            missingness='exact pattern; mandatory geometry finite; zero-SD coordinates exactly equal; L unavailable if any required slot in any seed fails',
            balance_threshold=.2,balance_role='descriptive; no re-matching after responses'),
        noise=dict(sigmas=SIGMAS,repeats=512,master_seed=2026101924,state_identity='physical state; no method/seed/sigma in Gaussian key',
            covariance='I+ones shared baseline',positive_noise_decoder='known-covariance GLS',CI_z=1.959963984540054,
            zero_noise_decoder='original SVD excluding exact zero factor changes',prefixes=[1,2,3,4,5],integration='normalized trapezoid over positive log10 sigma'),
        conditional=dict(doses=[str(q) for q in DOSES],integer_rule='exact rational ceil(q*N_donor); all integer k when donor<=20',
            fixed_total=True,soft_controls_separately_labeled=True,graph_realizability_claim=False),
        same_instance=dict(original='PCC fixed original locus',target_order='SHA256 OPT4_PCC original parent support identities and windows',
            X='same-source P_to_0 all windows',Z='fixed_second_source_to_recipient C_to_P all windows',states=['PCC','0CC','PCP','0CP'],Q='00-10-01+11',risk_additive=False),
        tolerances=dict(graph_integer_counts='exact',restored_graph_and_loci='exact',feature_rtol=1e-12,feature_atol=1e-10,
            forward_rtol=1e-10,forward_atol=1e-10,ledger_atol=1e-10,bootstrap_independent_atol=1e-10),
        deviations_from_historical_assets=['No gastric patients, slots, state meanings, fitted dictionaries, or predictors reused. PAAD V2 reuses the source-screened subset of V1 per-slide label-free assets; all cross-patient dictionaries and predictors are refitted.',
            'Candidate selection and all transforms are re-learned within every inner and crossfit training scope.',
            'Per-user resolution: motif <=1 patch per original parent; global retains complete threshold plateaus.',
            'All three original tissue seeds are used for both recipients; global seed aliases reuse identical physical states.',
            'Clinical Stage uses observed categorical labels, without a guessed continuous or histologic meaning.',
            'No first-20-patient historical cap; all eligible outer-test patients are evaluated.'])

def build(c):
    root=Path(c['work_root']);handoff=root/'handoff';handoff.mkdir(exist_ok=True);environment=read(root/'environment/ACTUAL_ENVIRONMENT.json');assert environment['ready']
    if (handoff/'SHARED_IMPLEMENTATION_RELEASE.tar.gz').exists():
        from common import clean
        previous=verify_release(c)
        assert read(root/'config/SCIENCE_CONFIG.json')==clean(science(c)),'Science settings differ from released configuration'
        return previous
    fixtures={}
    for name in GATES:
        record=read(root/'audit'/name);assert record['passed'];fixtures[name]=sha(root/'audit'/name)
    science_path=root/'config/SCIENCE_CONFIG.json';write(science_path,science(c))
    # The scientific source identity excludes host paths/resources and includes
    # every runtime/fixture source plus exact migrated algorithm provenance.
    files=sorted(p for p in (root/'code').rglob('*') if p.is_file() and p.suffix in ['.py','.cpp','.json'] and '__pycache__' not in p.parts)
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
    source_hashes={str(p.relative_to(root)):sha(p) for p in files};source_hashes['config/SCIENCE_CONFIG.json']=sha(science_path)
    identity=hashlib.sha256(json.dumps(source_hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest=dict(format_version=3,code_identity=identity,source_hashes=source_hashes,packages=environment['packages'],protocol_science={k:c['protocol'][k] for k in SCIENCE_KEYS},
        numerical_fixture_receipts=fixtures,runner='code/run_cross_cancer.py',formal_fit_requires_exact_code_identity=True,
        native_source_compiled_locally=True,encoder_and_raw_images_included=False,reference_runners_imported=False,
        numerical_implementation=dict(global_full_SVD='Original NumPy GESDD; only LinAlgError uses complete SciPy GESVD with checked reconstruction and orthogonality; no altered input, dimension, weight, or seed',
            support_run_union='Exact integer native sweep preserving every original rectangle and raster output order; original GEOS threshold gate and integer minimum unchanged'),
        predecessor_release_sha256=read(root/'audit/GEOMETRY_COMPATIBILITY.json')['predecessor_release_sha256'])
    write(handoff/'IMPLEMENTATION_MANIFEST.json',manifest)
    doc='''SHARED_IMPLEMENTATION_RELEASE — PAAD V2 successor implementation

This release implements the authorized source-screened PAAD revision after V1
inspection. It is exploratory, retains V1 unchanged, and does not automatically
replace a COAD run's frozen protocol or implementation. Its trained dictionaries
and prognostic models are new; only unchanged per-slide label-free assets are reused.

This archive contains the common implementation, scientific settings, actual
package versions, source provenance and passed numerical fixtures. It does not
contain the encoder, raw slides, clinical source tables, a PAAD predictor, or .so
binaries. Each cohort learns its own dictionaries and survival models.

Transfer SHARED_IMPLEMENTATION_RELEASE.tar.gz, its .sha256, and
SHARED_IMPLEMENTATION_RELEASE.json together. Verify SHA256 before extraction.
Extract into a NEW run directory. Keep the archive and companion files under
that run's handoff/ directory. Copy the cohort configuration from the original
transfer bundle; set work_root/output_root/runtime_python/bundle_root and actual
local source paths. shared_protocol must refer to this release's shared protocol.
Only paths, cohort/source metadata and lower resource limits may differ.

Create a Python 3.11 environment; install the versions in
environment/requirements-actual.txt. The recorded import paths describe the
authoring host, not directories to recreate. Provide the system OpenSlide and
C++ compiler libraries; compile the supplied kernel locally via graph-fixtures.
No historical route directory may be added to PYTHONPATH.

Run the original bundle integrity and preflight tools first, saving
audit/BUNDLE_VERIFICATION.json and audit/preflight.json in the new run.
Then use: python3 code/launch.py config/COHORT.json --stage STAGE
Stages: environment, intake, fixtures, graph-fixtures, model-fixtures,
perturbation-fixtures, nested-fixtures, integration-fixtures, svd-fixtures, union-fixtures, pilot, pilot-graph,
cohort-qc, cohort-encode, geometry, local, analysis-lock, dictionaries, measurements,
train, perturb, statistics, accept, report.
PAAD owns releases. COAD must not independently modify scientific functions.
Any engineering repair must become a common successor release with numerical
compatibility records before affected formal tasks continue.

This successor accelerates the exact integer support-run sweep. Rectangles,
their raster output order, the original GEOS candidate gate and integer minimum
are unchanged. Both synthetic raster comparisons and actual complete patient
graphs are checked against the preceding release, including bitwise input arrays.
See release_fixtures/UNION_FIXTURES.json and GEOMETRY_COMPATIBILITY.json.
The previous complete-SVD numerical recovery remains unchanged: successful
NumPy full SVD results are preserved bit for bit; only nonconvergence invokes
full SciPy GESVD with checked reconstruction and orthogonality. The earlier
605-scope SVD compatibility receipt is retained together with fresh SVD fixtures
and explicit unchanged-component hashes. Scientific settings are byte identical.

Upgrade both cohorts to this same release. Preserve the preceding archive,
analysis lock and every failed-task receipt. Verify this package in a new
directory first. The frozen encoder and geometry component source identities
are unchanged; reuse those artifacts only through their normal receipt checks.
The dictionary, encoder, local K50 and label-free geometry source components
are unchanged in this successor. Run their normal receipt checks and preserve
the source and patient/fold registry exactly when creating the successor
analysis lock. Only implementation identities change. Keep previous dictionary,
measurement and model namespaces, and generate successor formal artifacts under
the new code identity. Do not mix fitted assets across release identities.
'''
    (handoff/'README_SHARED_IMPLEMENTATION.txt').write_text(doc)
    selected=files+[science_path,root/'config/SHARED_PROTOCOL.json',root/'environment/ACTUAL_ENVIRONMENT.json',root/'environment/requirements-actual.txt',handoff/'IMPLEMENTATION_MANIFEST.json',handoff/'README_SHARED_IMPLEMENTATION.txt']
    archive=handoff/'SHARED_IMPLEMENTATION_RELEASE.tar.gz';tmp=archive.with_name(archive.name+'.pending')
    with tarfile.open(tmp,'w:gz',compresslevel=9) as tar:
        for p in sorted(selected):tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
        for name in GATES:tar.add(root/'audit'/name,arcname='release_fixtures/'+name,recursive=False)
    tmp.replace(archive);digest=sha(archive);(handoff/'SHARED_IMPLEMENTATION_RELEASE.tar.gz.sha256').write_text(digest+'  '+archive.name+'\n')
    result=dict(at=now(),**manifest,release_sha256=digest,archive_bytes=archive.stat().st_size,release_file=archive.name)
    write(handoff/'SHARED_IMPLEMENTATION_RELEASE.json',result);log('SHARED_IMPLEMENTATION_RELEASE',sha256=digest,bytes=archive.stat().st_size,code_identity=identity);return result

def verify_release(c):
    root=Path(c['work_root']);folder=root/'handoff';record=read(folder/'SHARED_IMPLEMENTATION_RELEASE.json')
    archive=Path(c.get('shared_release_archive',folder/record['release_file']))
    assert sha(archive)==record['release_sha256'],'Shared archive SHA256 mismatch'
    for relative,digest in record['source_hashes'].items():assert sha(root/relative)==digest,'Released scientific source changed: '+relative
    assert {k:c['protocol'][k] for k in SCIENCE_KEYS}==record['protocol_science'],'Shared scientific protocol changed'
    for package,version in record['packages'].items():assert metadata.version(package)==version,f'Release environment mismatch: {package}'
    return record
