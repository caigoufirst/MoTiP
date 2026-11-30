#!/usr/bin/env python3
"""Outcome-free support geometry after the complete three-patient CPU gate."""
from local_method.runtime import *
single_threads()
from local_method.support_guard import install
install()
import fcntl
import time
import traceback
from local_method.reusable_geometry import patch_pairs
from audit_feature_assets import inventory,validate_one


def main():
    gate=read(WORK/'audit/REUSABLE_GEOMETRY_VALIDATION.json')
    if not gate['passed'] or not gate['all_three_fixed_pilots']:raise ValueError('Three-patient geometry gate required')
    if gate['code']['sha256']!=sha(WORK/'code/local_method/reusable_geometry.py'):raise ValueError('Geometry source changed after validation')
    lease=(WORK/'locks/geometry_precompute.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[19] if len(cpus)>19 else cpus[-1]});os.nice(10)
    rows=inventory();completed={};failures={}
    while True:
        pending=0;ineligible=0
        for row in rows:
            fid=row['file_id']
            if fid in completed:continue
            if fid in failures:
                resolution=WORK/'audit/geometry_receipt_resolutions'/fid/'COMPLETE.json'
                if resolution.exists() and read(resolution).get('passed'):
                    try:
                        root=patch_pairs(row);receipt=read(root/'COMPLETE.json')
                        completed[fid]=dict(patient_id=row['patient_id'],receipt=artifact(root/'COMPLETE.json'),patches=receipt['patches'],edges=receipt['edges'])
                        atomic_json(WORK/'audit/geometry_failures_resolved'/(fid+'.json'),dict(at=now(),original_failure=failures.pop(fid),resolution=artifact(resolution)))
                    except Exception:pass
                continue
            item=validate_one(row)
            if item['status']=='QC_ineligible_fewer_than_50_patches':ineligible+=1;continue
            if item['status']!='verified_features_and_local_dictionary':pending+=1;continue
            try:
                room();atomic_json(WORK/'audit/GEOMETRY_PRECOMPUTE.json',dict(at=now(),pid=os.getpid(),stage='computing',current_patient=row['patient_id'],current_file_id=fid,verified_geometry=len(completed),failures=failures))
                root=patch_pairs(row);receipt=read(root/'COMPLETE.json')
                completed[fid]=dict(patient_id=row['patient_id'],receipt=artifact(root/'COMPLETE.json'),patches=receipt['patches'],edges=receipt['edges'])
            except Exception as ex:
                failures[fid]=dict(error=repr(ex),traceback=traceback.format_exc(),patient_id=row['patient_id'],at=now())
                atomic_json(WORK/'audit/geometry_failures'/(fid+'.json'),failures[fid])
        atomic_json(WORK/'audit/GEOMETRY_PRECOMPUTE.json',dict(at=now(),pid=os.getpid(),stage='waiting_features' if pending else 'finished',verified_geometry=len(completed),QC_ineligible=ineligible,pending=pending,failures=failures,assets=completed,no_GPU_use=True,no_clinical_data_access=True))
        if pending==0:break
        time.sleep(45)


if __name__=='__main__':main()
