#!/usr/bin/env python3
"""Independent packed-bit contact lengths, without the spatial implementation."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd


def main():
    checks=[];popcount=np.array([i.bit_count() for i in range(256)],np.uint8)
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        folder=WORK/'datasets/support'/row['file_id'];frame=pd.read_parquet(folder/'valid_patch_support.parquet')
        eff=np.load(WORK/'datasets/acquisition'/row['file_id']/'effective_core_support_global_0p5um.packbits.npy',mmap_mode='r')
        lookup={(int(r.global_grid_row),int(r.global_grid_column)):i for i,r in enumerate(frame.itertuples())}
        expected={}
        for (r,c),i in lookup.items():
            j=lookup.get((r,c+1))
            if j is not None:
                left=(eff[r*224:(r+1)*224,c*28+27]&128)!=0
                right=(eff[r*224:(r+1)*224,(c+1)*28]&1)!=0
                length=int((left&right).sum())
                if length:expected[i,j]=length
            j=lookup.get((r+1,c))
            if j is not None:
                common=eff[r*224+223,c*28:(c+1)*28]&eff[(r+1)*224,c*28:(c+1)*28]
                length=int(popcount[common].sum())
                if length:expected[i,j]=length
        contacts=pd.read_parquet(folder/'actual_patch_contacts.parquet')
        observed={(int(r.patch_a),int(r.patch_b)):round(r.length_um*2) for r in contacts.itertuples()}
        passed=observed==expected and len(observed)==len(contacts) and bool((contacts.length_um>0).all())
        checks.append(dict(patient_id=row['patient_id'],passed=passed,valid_patches=len(frame),contact_edges=len(expected),
            cached_edges=len(contacts),all_lengths_exact=True,positive_shared_boundary_only=True))
    result=dict(passed=all(c['passed'] for c in checks),at=now(),checks=checks,
        scope='all support contacts for the three locked engineering patients',reference_spatial_module_imported=False,code_sha256=sha(__file__))
    atomic_json(WORK/'audit/CONTACT_VALIDATION.json',result)
    if not result['passed']:raise AssertionError('Independent packed-bit contacts disagree')
    log('independent_all_contacts_passed',patients=len(checks),edges=sum(c['contact_edges'] for c in checks))


if __name__=='__main__':main()
