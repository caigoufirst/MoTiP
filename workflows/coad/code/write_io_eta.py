#!/usr/bin/env python3
"""Transparent planning scenarios, not a scientific endpoint or ETA guarantee."""
from local_method.runtime import *
single_threads()
import statistics
from zoneinfo import ZoneInfo


def main():
    gate=read(WORK/'audit/IO_EXECUTION_VALIDATION.json');handoff=read(WORK/'audit/IO_EXECUTION_CPU_HANDOFF.json')
    assert gate['passed'] and handoff['passed']
    prior=read(WORK/'audit/DEMAND_EXECUTION_CPU_HANDOFF.json');saved=read(Path(prior['receipt']['path']).parent/'CHECKPOINTS_BEFORE.json')['artifacts']
    manifest=read(WORK/'locks/MEASUREMENT_DEMAND_V1.json');demand={s['scope_id']:set(s['measurement_patient_ids']) for s in manifest['scopes']}
    lock=read(WORK/'locks/ANALYSIS_LOCK.json');fidpid={r['file_id']:r['patient_id'] for r in lock['cohort']['selected_slides']}
    dictionaries={Path(a['path']).parent.name:read(a['path'])['input']['scope_id'] for a in saved if Path(a['path']).is_relative_to(WORK/'models/dictionaries')}
    completed=set();extras=set()
    for a in saved:
        p=Path(a['path'])
        for name in ('representations','compact_backbone_inputs_v2'):
            root=WORK/'datasets'/name
            if not p.is_relative_to(root):continue
            rel=p.relative_to(root).parts
            if name=='representations' and p.name!='COARSE_COMPLETE.json':continue
            scope=dictionaries.get(rel[0]);pid=fidpid.get(rel[1]);pair=(scope,pid)
            (completed if scope in demand and pid in demand[scope] else extras).add(pair)
    remaining=manifest['required_scope_patient_tasks']-len(completed)
    real=[t for t in gate['timings'] if t['representation']=='existing_outer0']
    per_task=[t['wall_seconds']+t['patch_assignment_seconds'] for t in real]
    ref=datetime.datetime.now(ZoneInfo('Asia/Hong_Kong'))
    result=dict(at=now(),at_Hong_Kong=ref.isoformat(),optimization_deployed=True,
        full_experiment_complete=False,current_stage='C3_training',
        required_scope_patient_tasks=manifest['required_scope_patient_tasks'],
        previously_verified_required_measurements=len(completed),extra_verified_assets_preserved=len(extras),
        remaining_tasks_upper_bound_before_new_deployment=remaining,measurement_workers=30,
        observed_original_pilot_graph_seconds=[t['wall_seconds'] for t in real],
        observed_pilot_assignment_seconds=[t['patch_assignment_seconds'] for t in real],
        observed_verified_cache_read_seconds=[t['fast_committed_read_seconds'] for t in real],
        planning_model=dict(measured_mean_pilot_graph_plus_assignment_seconds=statistics.mean(per_task),
                            measurement_work_lower_scenario_hours=remaining*statistics.mean(per_task)/30/3600,
                            measurement_work_contention_scenario_hours=remaining*statistics.mean(per_task)/15/3600,
                            scenarios_are_not_formal_steady_throughput=True,
                            overheads='source attestation and basis warmup, remaining original dictionary fits, nested tuning/model selection, full AP measurement, uneven fold completion'),
        C3_planning_remaining_hours=[12,24],
        subsequent_perturbation_statistics_acceptance_planning_hours=[24,72],
        whole_workflow_planning_remaining_hours=[48,96],
        planning_completion_Hong_Kong=[(ref+datetime.timedelta(hours=h)).isoformat() for h in [48,96]],
        confidence='low-to-moderate for C3; low for complete workflow before first formal perturbation throughput',
        conditions=['32 CPU ceiling and current resources remain available','no required data repair or new technical failure',
                    'new I/O path retains pilot equivalence at full cohort scale','C4 time depends on frozen target coverage and distinct physical states; no test-driven change'],
        formal_perturbation_throughput_available=False,
        prior_14_to_21_day_extrapolation_withdrawn=True,
        recalibrate='After at least two newly completed required deep scopes and first formal C4 patient; keep cold cache reads separate',
        sources=dict(numerical_gate=artifact(WORK/'audit/IO_EXECUTION_VALIDATION.json'),dictionary_gate=artifact(WORK/'audit/DICTIONARY_IO_VALIDATION.json'),
                     compact_commit_gate=artifact(WORK/'audit/IO_COMPACT_COMMIT_VALIDATION.json'),handoff=artifact(WORK/'audit/IO_EXECUTION_CPU_HANDOFF.json'),
                     demand=artifact(WORK/'locks/MEASUREMENT_DEMAND_V1.json'),code=artifact(__file__)))
    p=WORK/'audit/io_execution/eta'/(now().replace(':','-')+'.json');atomic_json(p,result)
    atomic_json(WORK/'audit/ETA_IO_OPTIMIZED_20261104.json',dict(result,immutable_record=artifact(p)))
    log('io_optimized_planning_ETA',range_Hong_Kong=result['planning_completion_Hong_Kong'],C3_hours=result['C3_planning_remaining_hours'],whole_hours=[48,96])

if __name__=='__main__':main()
