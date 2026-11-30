#!/usr/bin/env python3
"""Measured three-patient acquisition storage and header-only cohort bounds."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd


def main():
    patients=pd.read_csv(WORK/'audit/patient_intake.tsv',sep='\t');slides=pd.read_csv(WORK/'audit/patient_slide_map.tsv',sep='\t')
    candidate=set(patients.loc[patients.preliminary_survival_candidate,'patient_id'])
    eligible=slides[slides.patient_id.isin(candidate)&slides.primary_diagnostic_slide_eligible&slides.mpp_reference_range_and_isotropy_pass]
    first=eligible.sort_values(['patient_id','selection_sha256']).groupby('patient_id',sort=True).head(1)
    details=[]
    for row in read(WORK/'locks/pilot_plan.json')['patients']:
        a=read(WORK/'datasets/acquisition'/row['file_id']/'COMPLETE.json')
        sizes={folder:sum(p.stat().st_size for p in (WORK/'datasets'/folder/row['file_id']).rglob('*') if p.is_file())
            for folder in ['acquisition','support','features','local_dictionary']}
        details.append(dict(patient_id=row['patient_id'],grid=a['nominal_positions'],valid=a['valid_positions'],
            valid_fraction=a['valid_positions']/a['nominal_positions'],QC_seconds=a['elapsed_seconds'],bytes_by_stage=sizes))
    grid=int(first.full_rectangular_grid_upper_bound.sum());allgrid=int(eligible.full_rectangular_grid_upper_bound.sum())
    fraction=sum(x['valid'] for x in details)/sum(x['grid'] for x in details)
    result=dict(at=now(),measured_pilots=details,scale_candidate_patients=len(first),candidate_slides=len(eligible),
        header_nominal_grid_first_eligible_slide_total=grid,header_nominal_grid_all_alternate_slides_total=allgrid,
        exact_uncompressed_support_upper_bytes_first_slide=grid*224*28*2,
        all_patch_pass_feature_upper_bytes_first_slide=grid*1536*12,
        empirical_three_pilot_valid_fraction=fraction,empirical_feature_bytes_first_slide=round(grid*fraction*1536*12),
        empirical_QC_hours_serial_four_workers=sum(x['QC_seconds'] for x in details)/sum(x['grid'] for x in details)*grid/3600,
        model_graph_perturbation_storage='not measured; full pilot remains incomplete',
        full_scale_gate_passed=False,reserves=room(),CPU_workers_for_measured_QC=4,
        limitations=['Header bounds do not establish final cohort inclusion','Three patients are an engineering sample, not a precision estimate',
                    'Actual full-cohort GPU timing and graph/perturbation storage cannot be claimed before those pilot stages finish'])
    atomic_json(WORK/'audit/RESOURCE_ESTIMATE.json',result);log('resource_estimate_written',candidate_patients=len(first),full_scale_gate_passed=False)


if __name__=='__main__':main()
