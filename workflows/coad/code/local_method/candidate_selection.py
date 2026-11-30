"""COAD adaptation v1: deterministic training-only triangle/role selection.

The historical snapshot consumes shortlists but omits their generator. The exact
completion rules below are explicitly registered as adaptation details, not
represented as a recovered historical implementation.
"""
from .runtime import *
import math
import numpy as np
import pandas as pd


def select_training_candidates(ledger,training_patient_ids,*,scope_id,dictionary_id,coarse_model_id):
    training=sorted(set(map(str,training_patient_ids)))
    if not training or len(training)!=len(training_patient_ids):raise ValueError('Unique nonempty training population required')
    required={'patient_id','composition','net_eta_contribution','sum_abs_component_eta_contribution',
              'coarse_family_present','all_registered_M_seeds_max_budget_nonempty','global_full_plateau_max_budget_nonempty',
              'fixed_recipient_valid','runner_up_recipient_valid','closed_open_coordinates_registered',
              'dictionary_id','coarse_model_id','scope_id'}
    if not required.issubset(ledger.columns):raise ValueError('Incomplete training selection ledger: '+str(sorted(required-set(ledger.columns))))
    d=ledger.copy()
    if set(d.patient_id.astype(str))!=set(training):raise ValueError('Selection ledger contains heldout patients or misses training patients')
    for field,value in [('scope_id',scope_id),('dictionary_id',dictionary_id),('coarse_model_id',coarse_model_id)]:
        if set(d[field])!={value}:raise ValueError('Selection provenance mismatch: '+field)
    if d.duplicated(['patient_id','composition']).any():raise ValueError('Duplicate patient/composition score')
    bools=['coarse_family_present','all_registered_M_seeds_max_budget_nonempty','global_full_plateau_max_budget_nonempty',
           'fixed_recipient_valid','runner_up_recipient_valid','closed_open_coordinates_registered']
    for c in bools:
        if d[c].isna().any() or not d[c].map(lambda v:isinstance(v,(bool,np.bool_))).all():raise ValueError('Feasibility must be explicitly measured booleans: '+c)
    if not np.isfinite(d[['net_eta_contribution','sum_abs_component_eta_contribution']].to_numpy(float)).all():raise ValueError('Nonfinite score ledger')
    if (d.sum_abs_component_eta_contribution < abs(d.net_eta_contribution)-1e-10).any():raise ValueError('Net/component eta accounting inconsistent')
    threshold=max(10,math.ceil(.1*len(training)));candidates=[]
    for token,group in d.groupby('composition',sort=True):
        group=group.sort_values('patient_id',kind='stable')
        if set(group.patient_id.astype(str))!=set(training):raise ValueError('Missing patient/composition cells are not zero support')
        comp=tuple(map(int,str(token).split('_')))
        if len(comp)!=3 or tuple(sorted(comp))!=comp or not all(0<=s<20 for s in comp):raise ValueError('Noncanonical G20 composition')
        repeat=[s for s in set(comp) if comp.count(s)==2]
        source=repeat[0] if len(set(comp))==2 and repeat else None
        recipient=next((s for s in comp if s!=source),None) if source is not None else None
        support=int(group.coarse_family_present.sum())
        mask=group.coarse_family_present.copy()
        for c in bools[1:]:mask&=group[c]
        operable=int(mask.sum())
        candidates.append(dict(composition=str(token),states=comp,training_support=support,
            training_operable_all_four_arms_at_qmax=operable,source_state=source,fixed_recipient_state=recipient,
            net_score=math.fsum(abs(float(v)) for v in group.net_eta_contribution)/len(training),
            component_score=math.fsum(float(v) for v in group.sum_abs_component_eta_contribution)/len(training),
            shortlist_legal=support>=threshold and bool(group.closed_open_coordinates_registered.all()),
            main_edit_legal=source is not None and operable>=threshold and bool(group.closed_open_coordinates_registered.all())))
    def ranking(c):return (-c['net_score'],-c['component_score'],-c['training_support'],tuple(c['states']))
    eligible=sorted([c for c in candidates if c['shortlist_legal']],key=ranking)
    main_pool=sorted([c for c in eligible if c['main_edit_legal']],key=ranking)
    main=main_pool[0] if main_pool else None
    selected=[]
    if main:
        selected=[main]
        remaining=[c for c in eligible if c['composition']!=main['composition']]
        shared=sorted([c for c in remaining if main['source_state'] in c['states']],key=ranking)
        other=sorted([c for c in remaining if main['source_state'] not in c['states']],key=ranking)
        selected+=(shared+other)[:4]
    else:selected=eligible[:5]
    return dict(version='COAD_CANDIDATE_ADAPTATION_V1',scope_id=scope_id,dictionary_id=dictionary_id,coarse_model_id=coarse_model_id,
        training_patient_ids=training,training_patient_hash=object_sha(training),training_n=len(training),support_threshold=threshold,
        candidates_evaluated=len(candidates),legal_shortlist_candidates=len(eligible),legal_main_edit_candidates=len(main_pool),
        main_target=main,shortlist=selected,candidate_audit=sorted(candidates,key=ranking),
        fold_edit_status='available' if main else 'no_legal_training_candidate',test_patients_used=False,
        test_coverage_or_responses_used=False,at=now(),implementation_sha256=sha(__file__))
