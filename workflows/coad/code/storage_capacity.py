#!/usr/bin/env python3
"""Disk accounting by shared, compact, model, intervention and peak assets."""
from local_method.runtime import *
import gzip
import pickle
import numpy as np
import pandas as pd


def size(path):return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file() and not p.is_symlink())


def main():
    summary=read(WORK/'audit/FEATURE_INTEGRITY_SUMMARY.json');n=summary['expected_patients'];slides=summary['expected_slides'];gate=read(WORK/'audit/COMPACT_INPUT_VALIDATION.json')
    if not gate['passed']:raise ValueError('Current verified compact format required')
    shared={}
    for name in ('acquisition','features','local_dictionary','support','patch_geometry_v2'):
        root=WORK/'datasets'/name;done=len(list(root.glob('*/COMPLETE.json')));actual=size(root)
        shared[name]=dict(current_bytes=actual,completed_slides=done,projected_bytes_at_all_candidate_slides=actual/max(done,1)*slides,projection_is_approximate=True)
    pairs={}
    for a in gate['retained_compact_assets']:pairs.setdefault(str(Path(a['path']).parent),[]).append(a)
    compact=[sum(a['bytes'] for a in aa) for aa in pairs.values()]
    roots=[Path(a['receipt']['path']).parent.parent for a in gate['exact_graph_reconstruction']]
    graph_sizes=[size(p) for p in roots];full_sizes=[]
    for p in roots:
        with (p/'measurement/measurements.json').open() as h:m=json.load(h)
        full_sizes.append(len(gzip.compress(pickle.dumps(m,protocol=5),mtime=0)))
    dictionaries=800;full_scopes=20;deep=dictionaries-full_scopes
    deep_mean=float(np.mean(compact));full_mean=float(np.mean(full_sizes));max_graph=max(graph_sizes)
    # Bound physical state counts, not aliases, and do not multiply dense
    # graphs by every historical nested task as required permanent storage.
    per_patient_state_bound=83;temporary_workers=25
    result=dict(at=now(),passed=True,unit='bytes',method='measured on three fixed engineering slides; patient-size distribution remains uncertain',
        shared_base=shared,candidate_slides=slides,preliminary_patients=n,final_patient_count_pending=True,
        compact_measurements=dict(scope_bound=dictionaries,deep_scopes=deep,full_measurement_scopes=full_scopes,measured_per_deep_patient=compact,
            projected_deep_bytes=deep*n*deep_mean,projected_full_measurement_bytes=full_scopes*n*full_mean,
            includes_patch_first_second_states=True,scope_label_graphs_separately_computed=True),
        models=dict(current_bytes=size(WORK/'models'),projection_pending_first_formal_fold=True),
        formal_perturbations=dict(max_unique_states_per_patient=per_patient_state_bound,projected_compact_measurement_bytes=n*per_patient_state_bound*full_mean,
            predictions_ledgers_and_edit_records_extra=True,existing_engineering_assets_retained=True,
            optional_dense_audit_cache_upper_bytes=n*per_patient_state_bound*max_graph,optional_dense_cache_is_not_required_permanent_storage=True),
        concurrent_temporary_peak=dict(worker_bound=temporary_workers,measured_dense_slide_graph_bytes=graph_sizes,estimated_graph_bytes=temporary_workers*max_graph,
            RAM_accounted_separately=True,not_multiplied_by_all_completed_tasks=True),
        free_disk_bytes=shutil.disk_usage(WORK).free,no_patch_JPEG_collection=True,no_shared_fitted_dictionary=True,
        gate=artifact(WORK/'audit/COMPACT_INPUT_VALIDATION.json'),formal_model_or_response_used=False)
    required=sum(x['projected_bytes_at_all_candidate_slides'] for x in shared.values())+result['compact_measurements']['projected_deep_bytes']+result['compact_measurements']['projected_full_measurement_bytes']+result['formal_perturbations']['projected_compact_measurement_bytes']+result['concurrent_temporary_peak']['estimated_graph_bytes']
    result['projected_core_disk_bytes_excluding_models_ledgers_and_optional_dense_cache']=required
    progress=pd.read_csv(WORK/'audit/SLIDE_PROGRESS.tsv',sep='\t');patches=pd.to_numeric(progress.loc[progress.status.eq('verified_features_and_local_dictionary'),'valid_patches'],errors='coerce').dropna()
    pilot=read(WORK/'locks/pilot_plan.json')['patients'];pilot_patches=[len(pd.read_parquet(WORK/'datasets/features'/r['file_id']/'feature_mapping.parquet',columns=['patch_id'])) for r in pilot]
    scale=float(patches.mean()/np.mean(pilot_patches)) if len(patches) else None
    result['patient_size_sensitivity']=dict(observed_verified_slides=len(patches),pilot_patches=pilot_patches,observed_patch_mean=float(patches.mean()),observed_patch_p95=float(patches.quantile(.95)),
        ratio_to_pilot_mean=scale,interpretation='Linear size sensitivity only, not a fitted disk law; compact type counts and graph density need not scale linearly',
        optional_dense_panel_and_intervention_cache_linear_bytes=(full_scopes*n+n*per_patient_state_bound)*float(np.mean(graph_sizes))*scale if scale else None)
    state_gate=WORK/'audit/STATE_ARCHIVE_VALIDATION.json'
    if state_gate.exists() and read(state_gate).get('passed'):
        a=read(state_gate);directory=Path(a['receipt']['path']).parent;measured=size(directory);per_state=measured/a['all_existing_physical_states']
        result['formal_perturbations'].update(measured_compact_plus_dual_model_ledgers_bytes=measured,measured_physical_states=a['all_existing_physical_states'],projected_archive_and_ledger_bytes=n*per_patient_state_bound*per_state,
            projection_based_on_one_of_fixed_three_images=True)
    result['provisional_capacity_margin_bytes']=result['free_disk_bytes']-required
    atomic_json(WORK/'audit/STORAGE_CAPACITY_V2.json',result)
    log('storage_capacity_updated',core_projected_GiB=required/1024**3,free_GiB=result['free_disk_bytes']/1024**3,deep_patient_KiB=deep_mean/1024)


if __name__=='__main__':main()
