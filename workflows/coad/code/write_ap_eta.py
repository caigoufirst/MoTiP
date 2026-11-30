#!/usr/bin/env python3
"""Evidence-based planning ranges; no scientific result or completion claim."""
import datetime,hashlib,json,statistics
from pathlib import Path
from zoneinfo import ZoneInfo
W=Path('/ics/yixuandai/dyx/cross_cancer_runs/COAD_v1')
def read(p):return json.loads(Path(p).read_text())
def artifact(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save(p,r):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending');tmp.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n');tmp.replace(p)

def main():
    progress=read(W/'audit/AP_EXECUTION_PROGRESS.json');timing=read(W/'audit/AP_FORMAL_TIMING_20261105.json')
    gate=read(W/'audit/AP_EXECUTION_VALIDATION.json');boot=read(W/'audit/AP_BOOTSTRAP_VALIDATION.json')
    handoff=read(W/'audit/AP_EXECUTION_CPU_HANDOFF.json');runtime=read(W/'audit/AP_FORMAL_RUNTIME_CHECK.json')
    assert all(r['passed'] for r in (gate,boot,handoff,runtime))
    old=read(W/'audit/IO_EXECUTION_PROGRESS.json');mean_coarse=old['timings']['new_measurement/new_in_memory_coarse']['mean_seconds']
    coarse_service_hours=progress['remaining_coarse_jobs']*mean_coarse/30/3600
    AP_rate=timing['throughput_per_hour_excluding_initial_startup']
    AP_hours=progress['remaining_full_AP_jobs']/AP_rate
    now=datetime.datetime.now(datetime.timezone.utc);local=now.astimezone(ZoneInfo('Asia/Hong_Kong'))
    record=dict(at=now.isoformat(),at_Hong_Kong=local.isoformat(),optimization_deployed=True,full_experiment_complete=False,
        current_stage='C3_training',counts={k:progress[k] for k in ('completed_coarse_jobs','required_coarse_jobs','remaining_coarse_jobs',
            'completed_full_AP_jobs','required_full_AP_jobs','remaining_full_AP_jobs','completed_scopes','total_scopes','formal_outer_models_complete')},
        CPU_measurement_workers=30,original_GPU_sessions_retained=True,analysis_lock_unchanged=True,
        measured_formal_AP=timing,
        complete_training_input_read=progress['post_AP_timings'].get('verified_cache_read/full_AP/fast_committed_full_training_input'),
        measured_prior_complete_input_read=old['timings'].get('verified_cache_read/original_full_or_partial_resume'),
        timings_are_observational_logs_not_paired_same_patient_benchmark=True,
        remaining_work_projection=dict(
            AP_hours_at_observed_current_phase_rate=AP_hours,
            AP_hours_at_half_observed_rate=2*AP_hours,
            coarse_hours_at_prior_mean_service_time_and_30_fully_active_workers=coarse_service_hours,
            coarse_hours_at_15_effective_workers=2*coarse_service_hours,
            coarse_mean_seconds_source=artifact(W/'audit/IO_EXECUTION_PROGRESS.json'),
            C3_other_work='Remaining training-only dictionary fits, nested model tuning, input reuse, motif panel selection, uneven fold completion; included in planning allowance',
            AP_rate_excludes_startup=True,coarse_rate_is_prior_phase_evidence_not_post_AP_steady_throughput=True),
        C3_remaining_planning_hours=[8,16],
        C3_planning_completion_Hong_Kong=[(local+datetime.timedelta(hours=h)).isoformat() for h in (8,16)],
        subsequent_C4_training_calibration_and_patient_experiments_planning_hours=[16,48],
        subsequent_C5_C6_statistics_acceptance_delivery_planning_hours=[8,24],
        whole_workflow_remaining_planning_hours=[48,96],
        whole_workflow_planning_completion_Hong_Kong=[(local+datetime.timedelta(hours=h)).isoformat() for h in (48,96)],
        confidence=dict(C3='moderate, conditional on shared-disk throughput',whole_workflow='low before formal C4 state-count/throughput and C6 timings'),
        whole_range_is_rounded_planning_envelope_not_sum_of_independent_confidence_bounds=True,
        formal_C4_patient_throughput_measured=False,formal_test_responses_used=False,
        conditions=['Keep the authorized CPU allocation and current shared disk available',
                    'No required input repair or unresolved technical failure',
                    'C4 duration depends on the frozen target coverage and distinct physical state counts; no selection is changed to meet ETA',
                    'Independent acceptance must actually pass before successful final delivery'],
        recalibrate_after='First formal C4 patients and their physical-state counts; retain all prior ETA records',
        earlier_C3_12_to_24_hour_estimate_was_overoptimistic=True,
        sources={n:artifact(W/'audit'/n) for n in ('AP_EXECUTION_PROGRESS.json','AP_EXECUTION_VALIDATION.json',
            'AP_BOOTSTRAP_VALIDATION.json','AP_EXECUTION_CPU_HANDOFF.json','AP_FORMAL_RUNTIME_CHECK.json',
            'AP_FORMAL_TIMING_20261105.json','TRAINING_TARGET_PROGRESS_20261105.json','INCREMENTAL_MONITOR_HANDOFF.json')},
        writer=artifact(__file__))
    out=W/'audit/ap_execution/eta'/(now.isoformat().replace(':','-')+'.json');save(out,record)
    save(W/'audit/ETA_AP_OPTIMIZED_20261105.json',dict(record,immutable_record=artifact(out)))
    status=dict(progress,checked_at=now.isoformat(),checked_at_Hong_Kong=local.isoformat(),
                stage='C3_training',formal_outer_models_expected=5,formal_perturbations_started=False,
                AP_numerical_validation_checks=len(gate['checks']),original_scientific_files_unchanged=runtime['original_scientific_files_verified'],
                original_GPU_sessions_preserved=True,latest_ETA=artifact(W/'audit/ETA_AP_OPTIMIZED_20261105.json'),
                model_training_and_formal_experiment_not_complete=True)
    target=W/'audit/progress_updates'/('STATUS_AP_'+now.strftime('%Y%m%d_%H%M%S')+'.json');save(target,status)
    save(W/'audit/CURRENT_PROGRESS_REPORT.json',dict(status,immutable_status_record=str(target)))
    print(json.dumps({k:record[k] for k in ('at_Hong_Kong','counts','C3_remaining_planning_hours','whole_workflow_remaining_planning_hours','whole_workflow_planning_completion_Hong_Kong','remaining_work_projection')}))

if __name__=='__main__':main()
