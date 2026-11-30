"""Meaningful checks of the new training-only primary-target reservation."""
from pathlib import Path
import numpy as np
from target_selection import reserve_primary, exact_key
from discovery import context_type
from common import write, sha, now


def run(c):
    compositions=[(1,1,2),(3,3,4),(5,5,6)]
    scores=np.array([4.,3.,6.]);sources=[f'T{i%4}' for i in range(40)]
    measurements=[]
    for i in range(40):
        areas=np.full(20,100000+i*7,dtype=np.int64)
        areas[1]=3000000+i*100;areas[3]=4000000+i*200;areas[5]=100000+i*10
        counts={}
        for source,recipient,holders in [(1,2,22),(3,4,30),(5,6,35)]:
            if i<holders:
                counts[exact_key(source,recipient,'PCP')]=i%5+1
                counts[exact_key(source,recipient,'PCC')]=i%3+1
                counts[exact_key(source,recipient,'PPP')]=i%2+1
        measurements.append(dict(type_counts=counts,state_area_pixels=areas,
                                 same_state_P_pair_counts=np.arange(20)+i+1,D_area_mm2=100+i*.1))
    original=[dict(composition=(0,i,i+10),route='N') for i in range(1,6)]
    ids=[f'TRAIN-{i}' for i in range(40)]
    primary,selected,record=reserve_primary(compositions,scores,np.ones(3,bool),measurements,sources,original,ids)
    assert tuple(primary['composition'])==(3,3,4)
    assert primary['training_budget_guaranteed_holders']==30
    assert len(selected)==5 and selected[0]['composition']==(3,3,4)
    assert not any(r['source_state']==5 for r in record['eligible_candidates'])
    p2,s2,_=reserve_primary(compositions,scores,np.ones(3,bool),measurements[::-1],sources[::-1],original,ids[::-1])
    assert p2==primary and s2==selected
    p3,s3,r3=reserve_primary(compositions,scores,np.zeros(3,bool),measurements,sources,original,ids)
    assert p3 is None and s3==original and r3['status']=='no_training_operable_primary'
    for source in range(20):
        for recipient in range(20):
            if source==recipient:continue
            for context in ['PCC','PCP','PPP','0CC','0CP','0PP']:
                assert context_type(exact_key(source,recipient,context),source,recipient)==context
    checks=['reserved_target_not_gated_by_original_five_compositions',
            'coverage_priority_within_training_contribution_pool',
            'budget_sufficient_condition_excludes_small_source_area',
            'patient_order_invariance', 'explicit_no_candidate_retains_secondary_families',
            'all_380_repeated_state_pairs_six_exact_context_encodings_match_independent_decoder']
    result=dict(at=now(),passed=True,synthetic_fixture=True,checks=checks,
                source_sha256=sha(Path(__file__)),selection_source_sha256=sha(Path(__file__).with_name('target_selection.py')))
    write(Path(c['work_root'])/'audit/TARGET_SELECTION_FIXTURES.json',result)
    return result
