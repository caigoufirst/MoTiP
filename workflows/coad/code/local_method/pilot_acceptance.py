"""Conservative pilot gate: every prerequisite must have actual hashed output."""
from .runtime import *
single_threads()
import numpy as np
import pandas as pd


def verify(rows):
    if not 1<=len(rows)<=3:raise ValueError('Engineering pilot ceiling')
    checks=[];measurements=[]
    for row in rows:
        pid=row['patient_id'];records={}
        for stage,folder in [('pixel_QC','acquisition'),('UNI_encoding','features'),('local_K50','local_dictionary'),('physical_support','support')]:
            p=WORK/'datasets'/folder/row['file_id']/'COMPLETE.json'
            r=read(p) if p.exists() else None
            passed=bool(r and r.get('passed') and reusable(p,r['input']))
            checks.append(dict(patient_id=pid,check=stage,passed=passed,receipt=str(p)))
            if passed:records[stage]=r
        if 'UNI_encoding' in records:
            folder=WORK/'datasets/features'/row['file_id'];x=np.load(folder/'x112_l2.float64.npy',mmap_mode='r')
            frame=pd.read_parquet(folder/'feature_mapping.parquet')
            err=float(abs(np.linalg.norm(x,axis=1)-1).max())
            checks.append(dict(patient_id=pid,check='all_encoded_patch_alignment_and_norm',passed=len(x)==len(frame) and err<1e-12,max_error=err))
        if 'local_K50' in records:
            folder=WORK/'datasets/local_dictionary'/row['file_id'];z=np.load(folder/'descriptors.npy')
            checks.append(dict(patient_id=pid,check='local_K50_descriptor_schema',passed=z.shape==(50,3072) and bool(np.isfinite(z).all())))
        size=sum(p.stat().st_size for sub in ['acquisition','features','local_dictionary','support']
                 for p in (WORK/'datasets'/sub/row['file_id']).rglob('*') if p.is_file())
        measurements.append(dict(patient_id=pid,current_artifact_bytes=size,
            valid_patches=records.get('pixel_QC',{}).get('valid_positions'),
            encoded_patches=records.get('UNI_encoding',{}).get('valid_patches')))
    for name,rel in [('true_chunk_interruption_recovery','audit/ACQUISITION_RECOVERY.json'),
                     ('graph_rebuild_and_perturbation_pilot','audit/PILOT_GRAPH_PERTURBATION.json')]:
        p=WORK/rel;r=read(p) if p.exists() else {}
        checks.append(dict(check=name,passed=r.get('passed') is True,receipt=str(p)))
    passed=all(c['passed'] for c in checks)
    out=dict(passed=passed,at=now(),checks=checks,measurements=measurements,
        pilot_patients=[r['patient_id'] for r in rows],full_cohort_scale_authorized_by_gate=passed,
        is_final_C6_acceptance=False)
    atomic_json(WORK/'audit/PILOT_ACCEPTANCE.json',out)
    log('pilot_acceptance',passed=passed,passed_checks=sum(c['passed'] for c in checks),checks=len(checks))
    return out
