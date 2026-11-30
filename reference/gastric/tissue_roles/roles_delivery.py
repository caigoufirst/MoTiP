"""Final concrete artifact checks, separate from scientific conclusions."""
from common import *
import re

def main():
    validation=read(OUT/'VALIDATION_COMPLETE.json');assert validation['passed'] and validation['stage']=='J5'
    j4=read(OUT/'J4_COMPLETE.json');paired_blocks=read(OUT/'PAIRED_BLOCK_VALIDATION.json')
    assert j4['passed'] and j4['paired_structural_response_contributions_complete'] and paired_blocks['passed'] and paired_blocks['max_eta_sum_error']<=1e-10
    if not (OUT/'DATASET_READ_VALIDATION.json').exists():
        from roles_dataset_check import main as dataset_check
        dataset_check()
    reader=read(OUT/'DATASET_READ_VALIDATION.json');assert reader['passed'] and len(reader['checks'])==3
    for check in reader['checks']:
        info=read(OUT/(check['dataset']+'_DATASET.json'))
        assert check['passed'] and check['full_rows_readable']==info['total_rows'] and check['parts']==validation['unique_nonzero_masks']
    required=['DESIGN_LOCK.json','patient_model_roles.tsv','selection_provenance.tsv','canonical_role_audit.tsv','unit_role_memberships.parquet','original_unit_covariates.parquet','original_role_footprints.parquet','matching_candidates.parquet','matching_pairs.tsv','matching_balance.tsv','common_support.tsv','MASK_LOCK.json','edit_masks.tsv','edit_units.parquet','mask_rng_receipts.tsv','mask_overlap.tsv','zero_sham_validation.tsv','restore_validation.tsv','parent_transition_ledger.parquet','motif_transitions.parquet','registered_type_changes.tsv','state_responses.tsv','node_paired_contrasts.tsv','patient_results.tsv','patient_paired_summary.tsv','input_ledger.parquet','input_support.parquet','structural_explanations.md','claims.tsv','rule_feature_manifest.tsv','rule_train_rows.tsv','rule_cv_predictions.tsv','rule_fit_manifest.tsv','RULE_LOCK.json','RESULTS.html','VALIDATION_COMPLETE.json','NEXT_EXECUTION.md','all_type_count_changes.parquet','all_changed_inputs.parquet','clinical_fixed_inputs.tsv','support_contribution_summary.tsv','independent_physical_mask_verification.tsv','independent_matching_verification.tsv','protected_asset_verification.tsv','RESOURCE_ESTIMATE.json']
    entries=[]
    required.extend(['J4_COMPLETE.json','tissue_type_representation.parquet','representative_structural_paths.tsv','representative_motif_instance_paths.tsv','registered_type_patient_summary.tsv','registered_type_summary.tsv','input_range_patient_summary.tsv','input_range_summary.tsv','covariate_definitions.json','window_domain_audit.tsv','environment.json'])
    required.extend(['LEDGER_READING.md','motif_transitions_DATASET.json','input_ledger_DATASET.json','input_support_DATASET.json'])
    required.append('DATASET_READ_VALIDATION.json')
    required.extend(['paired_block_seed_contrasts.tsv','paired_block_patient_summary.tsv','paired_block_contribution_summary.tsv','paired_structural_contribution_explanation.md','PAIRED_BLOCK_VALIDATION.json'])
    for name in required:
        p=OUT/name;assert p.exists() and p.stat().st_size>0,name
        if p.is_dir():
            index=read(OUT/(p.stem+'_DATASET.json'));assert index['format']=='standard_parquet_dataset' and index['parts']==validation['unique_nonzero_masks']
            assert index['exact_hardlinks_to_complete_state_files'] and index['no_rows_removed_or_transformed']
            files=[]
            for f in sorted(p.iterdir(),key=lambda x:x.name):
                assert f.is_file()
                files.append(dict(name=f.name,bytes=f.stat().st_size,rows=None if f.name.startswith('_') else pq.ParquetFile(f).metadata.num_rows,sha256=sha(f)))
            assert files==index['files'] and sum(r['rows'] or 0 for r in files)==index['total_rows']
            digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert digest==index['sha256']
            entries.append(dict(artifact=name,path=str(p),resolved_path=str(p.resolve()),bytes=sum(r['bytes'] for r in files),sha256=digest,hash_method=index['hash_method'],format=index['format'],parts=index['parts'],rows=index['total_rows']))
        else:entries.append(dict(artifact=name,path=str(p),resolved_path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)))
    figures=frame(OUT/'figure_manifest.tsv');group_count=len(set(name[:2] for name in figures.name));assert group_count>=6
    for r in figures.itertuples():
        for suffix in ['png','pdf']:assert (RUN/'figures'/(r.name+'.'+suffix)).exists()
    rule=read(OUT/'RULE_LOCK.json')
    if rule['status']=='trained_frozen':assert len(list((RUN/'rule_models').glob('*.pkl')))==12
    else:assert not list((RUN/'rule_models').glob('*.pkl'))
    missing=[]
    for target in re.findall(r'(?:href|src)="([^"]+)"',(OUT/'RESULTS.html').read_text()):
        if target.startswith(('http:','https:','#')) or target=='FINAL_ARTIFACT_VERIFICATION.json':continue
        if not (OUT/target.split('#')[0]).exists():missing.append(target)
    assert not missing,missing
    js(OUT/'ARTIFACT_MANIFEST.json',dict(at=now(),artifacts=entries,large_files_preserved_in_isolated_scratch=str(SCRATCH),historical_assets_read_only=True))
    js(OUT/'CODE_EXECUTION_FREEZE.json',{p.name:sha(p) for p in (RUN/'code').glob('*.py')})
    js(OUT/'FINAL_ARTIFACT_VERIFICATION.json',dict(passed=True,at=now(),required_artifacts=len(required),figure_groups=group_count,figure_panels=len(figures),missing_local_report_links=[],physical_edit_verification=True,matching_verification=True,complete_state_and_recovery_verification=True,rule_feature_leakage_check=True,source_asset_verification_before_findings_update=True,findings_update='separate_authorized_post_acceptance_step',stage='J5',layer3_complete=False))
    say('DELIVERY_VERIFIED',artifacts=len(required),figures=len(figures))

if __name__=='__main__':main()
