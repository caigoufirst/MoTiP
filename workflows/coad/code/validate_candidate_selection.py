#!/usr/bin/env python3
from local_method.runtime import *
single_threads()
import pandas as pd
import numpy as np
from local_method.candidate_selection import select_training_candidates


def main():
    patients=[f'SYNTHETIC_{i:02d}' for i in range(20)];rows=[]
    for comp,score,feasible in [('0_0_1',1.,True),('2_2_3',100.,False),('0_4_5',2.,True),('6_7_8',3.,True)]:
        for p in patients:rows.append(dict(patient_id=p,composition=comp,net_eta_contribution=score,sum_abs_component_eta_contribution=score+1,
            coarse_family_present=True,all_registered_M_seeds_max_budget_nonempty=feasible,
            global_full_plateau_max_budget_nonempty=feasible,fixed_recipient_valid=True,runner_up_recipient_valid=True,
            closed_open_coordinates_registered=True,dictionary_id='synthetic_dictionary',coarse_model_id='synthetic_model',scope_id='synthetic_scope'))
    frame=pd.DataFrame(rows);kw=dict(scope_id='synthetic_scope',dictionary_id='synthetic_dictionary',coarse_model_id='synthetic_model')
    checks=[]
    def ok(name,value):
        assert value,name;checks.append(dict(name=name,passed=True))
    r=select_training_candidates(frame,patients,**kw)
    ok('inoperable_high_score_cannot_be_main_target',r['main_target']['composition']=='0_0_1')
    ok('role_is_repeated_state_and_distinct_receiver',r['main_target']['source_state']==0 and r['main_target']['fixed_recipient_state']==1)
    ok('same_source_shared_group_precedes_other_groups',r['shortlist'][1]['composition']=='0_4_5')
    rr=select_training_candidates(frame.sample(frac=1,random_state=37),patients,**kw)
    ok('row_order_invariant',[c['composition'] for c in r['shortlist']]==[c['composition'] for c in rr['shortlist']])
    for name,bad in [('heldout_patient',pd.concat([frame,frame.iloc[[0]].assign(patient_id='HELDOUT')],ignore_index=True)),
                     ('missing_training_cell',frame.iloc[1:]),('different_dictionary',frame.assign(dictionary_id='other')),
                     ('nonfinite_score',frame.assign(net_eta_contribution=np.nan))]:
        try:select_training_candidates(bad,patients,**kw)
        except ValueError:rejected=True
        else:rejected=False
        ok(name+'_rejected',rejected)
    absent=select_training_candidates(frame.assign(global_full_plateau_max_budget_nonempty=False),patients,**kw)
    ok('no_legal_target_records_unavailable_without_fallback',absent['main_target'] is None and absent['fold_edit_status']=='no_legal_training_candidate')
    tied=frame[frame.composition.isin(['0_0_1','2_2_3'])].copy()
    tied['net_eta_contribution']=1.;tied['sum_abs_component_eta_contribution']=2.;tied['all_registered_M_seeds_max_budget_nonempty']=True;tied['global_full_plateau_max_budget_nonempty']=True
    ok('canonical_state_tie_break',select_training_candidates(tied,patients,**kw)['main_target']['composition']=='0_0_1')
    atomic_json(WORK/'audit/CANDIDATE_SELECTION_VALIDATION.json',dict(at=now(),passed=True,checks=checks,scope='synthetic selection-flow tests; no COAD target selected',code_sha256=sha(WORK/'code/local_method/candidate_selection.py')))
    log('candidate_selection_validation_passed',checks=len(checks))


if __name__=='__main__':main()
