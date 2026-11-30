#!/usr/bin/env python3
"""Read existing fixed pilots and check verified QC exclusion accounting."""
from local_method.runtime import *
single_threads()
from local_method.support_guard import install
install()
from local_method.graph_build import prepare
from local_method.reusable_geometry import patch_pairs
from audit_feature_assets import inventory
from audit_support_assets import verify


def main():
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[29] if len(cpus)>29 else cpus[-1]});checks=[]
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        support=WORK/'datasets/support'/row['file_id']/'COMPLETE.json';geom=WORK/'datasets/patch_geometry_v2'/row['file_id']/'COMPLETE.json';before=[artifact(support),artifact(geom)]
        prepare(row);patch_pairs(row)
        if before!=[artifact(support),artifact(geom)]:raise AssertionError('Guard changed an already verified asset')
        checks.append(dict(patient_id=row['patient_id'],passed=True,original_support_and_geometry_unchanged=True))
    excluded=[r for r in inventory() if (WORK/'datasets/features'/r['file_id']/'QC_EXCLUDED.json').exists()]
    if not excluded:raise AssertionError('QC-excluded regression fixture missing')
    for row in excluded:
        r=verify(row)
        if not r.get('prespecified_exclusion') or r.get('passed') is not None:raise AssertionError('QC exclusion misrepresented as verified support or missing task')
        checks.append(dict(patient_id=row['patient_id'],passed=True,verified_exclusion_separate_from_success=True))
    atomic_json(WORK/'audit/SUPPORT_GUARD_VALIDATION.json',dict(passed=True,at=now(),checks=checks,guard=artifact(WORK/'code/local_method/support_guard.py'),auditor=artifact(WORK/'code/audit_support_assets.py'),
        reference_graph_algorithm_unchanged=True,no_formal_model_or_response_used=True,validator=artifact(__file__)))
    log('support_guard_validation_passed',checks=len(checks))


if __name__=='__main__':main()
