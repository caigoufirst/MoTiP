"""Canonical state-key Gaussian stream, independent of querying method and sigma."""
import hashlib,json
import numpy as np
def key(patient_id,teacher_id,replicate_index,canonical_physical_state_id,master_seed=2026101924):
    return dict(master_seed=int(master_seed),patient_id=str(patient_id),teacher_id=str(teacher_id),
                replicate_index=int(replicate_index),canonical_physical_state_id=str(canonical_physical_state_id))
def draw(k):
    b=json.dumps(k,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    seed=int.from_bytes(hashlib.sha256(b).digest()[:16],'little')
    return np.random.Generator(np.random.PCG64(seed)).standard_normal()
def generate(patient,teacher_ids,state_ids,repeats=512):
    z=np.empty((len(state_ids),len(teacher_ids),repeats))
    for s,state in enumerate(state_ids):
        for t,teacher in enumerate(teacher_ids):
            for r in range(repeats):z[s,t,r]=draw(key(patient,teacher,r,state))
    return z

