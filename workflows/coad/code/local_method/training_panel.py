"""Bind complete training contributions and physical feasibility to selectors."""
from .runtime import *
single_threads()
from collections import defaultdict
import numpy as np
import pandas as pd
from .backbone_ledger import raw_contributions
from .candidate_selection import select_training_candidates
from .motif_fit import select_AP_panel
from .perturbation_design import triangle_roles
from .query_design import motif_masks,global_masks,SEEDS


def select_panel(provider,tr,coarse_CT):
    tr=np.asarray(tr,int);data=provider(tr);data.verify_scope(tr)
    contributions=raw_contributions(data,coarse_CT['bundle'],tr)
    compositions=sorted({tuple(sorted(k[1:])) for k in data.coarse_keys if k[0]==8})
    cols=defaultdict(list);family_cols=defaultdict(list)
    for j,c in enumerate(contributions['columns']):
        if c['composition'] is not None:cols[tuple(c['composition'])].append(j)
    for j,k in enumerate(data.coarse_keys):
        if k[0]==8:family_cols[tuple(sorted(k[1:]))].append(j)
    rows=[];training_summaries=[]
    for ti,index in enumerate(tr):
        physical=provider.physical(tr,int(index),full=True);training_summaries.append(physical['summary'])
        root=physical['root'];frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet')
        ww=pd.read_parquet(root/'parents/windows.parquet').to_dict('records')
        loci=pd.read_parquet(root/'measurement/loci.parquet').to_dict('records')
        roles=triangle_roles(frame,dict(rows=loci,windows=ww));a=physical['assignment']
        labels=a['labels'];pixels=frame.effective_support_pixels.to_numpy(np.int64);parents=frame.region_id.to_numpy(int);ids=frame.patch_id.to_numpy()
        global_nonempty={}
        for comp in compositions:
            source=next((s for s in comp if comp.count(s)==2),None) if len(set(comp))==2 else None
            role=roles.get(comp);m_ok=False;g_ok=False
            if source is not None:
                if source not in global_nonempty:
                    masks,_=global_masks(labels,pixels,a['runner_up'],a['gap'],source);global_nonempty[source]=masks[-1]['pixels']>0
                g_ok=global_nonempty[source]
                if role:
                    m_ok=all(motif_masks(labels,pixels,parents,ids,role['role_indices'],source,provider.rows[int(index)]['slide_id'],seed)[0][-1]['pixels']>0 for seed in SEEDS)
            values=contributions['contributions'][ti,cols[comp]]
            rows.append(dict(patient_id=data.patient_ids[int(index)],composition='_'.join(map(str,comp)),
                        net_eta_contribution=float(values.sum()),sum_abs_component_eta_contribution=float(abs(values).sum()),
                        coarse_family_present=bool(data.coarse[int(index),family_cols[comp]].sum()>0),
                        all_registered_M_seeds_max_budget_nonempty=bool(m_ok),global_full_plateau_max_budget_nonempty=bool(g_ok),
                        fixed_recipient_valid=source is not None,runner_up_recipient_valid=bool(np.all((a['runner_up']>=0)&(a['runner_up']<20)&(a['runner_up']!=labels))),
                        closed_open_coordinates_registered=True,dictionary_id=data.dictionary_id,coarse_model_id=coarse_CT['procedure_id'],scope_id=object_sha(sorted(data.dictionary_training_patient_ids))))
    ledger=pd.DataFrame(rows)
    if not compositions:
        target=dict(main_target=None,shortlist=[],fold_edit_status='no_legal_training_candidate',candidates_evaluated=0,legal_main_edit_candidates=0,training_n=len(tr),training_patient_ids=[data.patient_ids[i] for i in tr])
    else:
        target=select_training_candidates(ledger,[data.patient_ids[i] for i in tr],scope_id=object_sha(sorted(data.dictionary_training_patient_ids)),dictionary_id=data.dictionary_id,coarse_model_id=coarse_CT['procedure_id'])
    keys=sorted({int(k) for m in training_summaries for k in m['AP_all_counts']})
    counts=np.array([[m['AP_all_counts'].get(str(k),m['AP_all_counts'].get(k,0)) for k in keys] for m in training_summaries],np.int64).reshape(len(tr),len(keys))
    ap=select_AP_panel(counts,np.array([m['area_mm2'] for m in training_summaries]),np.array([m['opportunities'] for m in training_summaries]),
                       keys,data.y[tr],coarse_CT['train_logH'],[data.patient_ids[i] for i in tr])
    return dict(triangle=target,AP=ap,training_ledger=ledger,dictionary_id=data.dictionary_id,
                training_patient_ids=[data.patient_ids[i] for i in tr],coarse_CT_procedure=coarse_CT['procedure_id'])
