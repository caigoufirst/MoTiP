"""Full additive eta ledger and separate nonlinear probability responses."""
from .runtime import *
single_threads()
import numpy as np
import pandas as pd
from .closure_core import effective,ledger_group
from .measurement_binding import motif_arrays


def account(model,baseline,edited,before,after,target,destination):
    from .model_procedure import dump_pickle
    out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    for key in ('patient_id','model_id','dictionary_id','baseline_physical_id'):
        if baseline[key]!=edited[key]:raise ValueError('Mismatched baseline/edited identity: '+key)
    if baseline['coarse_columns']!=edited['coarse_columns'] or baseline['motif_columns']!=edited['motif_columns']:raise ValueError('Edited forward changed frozen coordinate schema')
    identity=dict(model_id=model['model_id'],patient_id=baseline['patient_id'],baseline_receipt=baseline['state_receipt'],edited_receipt=edited['state_receipt'],
                  target=target,code_sha256=sha(__file__))
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(out/'summary.json')
    if rp.exists():raise ValueError('Committed contribution accounting inputs changed')
    delta_eta=float(edited['eta'][0]-baseline['eta'][0]);delta_risk=float(edited['risk730'][0]-baseline['risk730'][0])
    coarse=(edited['coarse_contributions']-baseline['coarse_contributions'])[0];motif=(edited['motif_contributions']-baseline['motif_contributions'])[0]
    fixed=float(edited['fixed_clinical_and_intercept'][0]-baseline['fixed_clinical_and_intercept'][0]);rows=[]
    comp=tuple(sorted(target['states'])) if target else None
    for column,v in zip(baseline['coarse_columns'],coarse):
        c=tuple(column['composition']) if column['composition'] is not None else None
        rows.append(dict(block='coarse',coordinate=object_sha(column),definition=column,target_component=bool(comp and c==comp),delta_eta=float(v)))
    for column,v in zip(baseline['motif_columns'],motif):
        is_target=bool(comp and column.startswith('_'.join(map(str,comp))+'_'))
        rows.append(dict(block='motif',coordinate=column,definition=None,target_component=is_target,delta_eta=float(v)))
    rows.append(dict(block='fixed_clinical_and_intercept',coordinate='fixed',definition=None,target_component=False,delta_eta=fixed))
    if not np.isclose(sum(r['delta_eta'] for r in rows),delta_eta,atol=1e-10,rtol=1e-10):raise AssertionError('Full response ledger does not sum to eta')
    st=model['increment']['state'];raw_delta=(edited['motif_raw']-baseline['motif_raw'])[0];beff,eff=effective(st,model['increment']['model'].coef_)
    if not np.isclose(float(raw_delta@beff),float(motif.sum()),atol=1e-10,rtol=1e-10):raise AssertionError('Standardized and raw motif ledgers disagree')
    cc=[g['states'] for g in st['groups']];b=motif_arrays([before],st['exact_keys'],cc);e=motif_arrays([after],st['exact_keys'],cc);groups=[]
    if not np.array_equal(b['area'],e['area']):raise ValueError('Registered interventions retain total support area')
    for g,coef in zip(st['groups'],eff):
        key=tuple(g['states']);ledger=ledger_group(b['triangle_counts'][key],e['triangle_counts'][key],b['area'],g,coef)
        group_columns=[g['a_col'],*g['x_cols']];expected=float(raw_delta[group_columns]@beff[group_columns])
        if not np.isclose(ledger['total'][0],expected,atol=1e-10,rtol=1e-10):raise AssertionError('Quantity/allocation ledger incomplete')
        groups.append(dict(composition=g['composition'],amount=float(ledger['amount'][0]),allocation=float(ledger['allocation'][0]),total=float(ledger['total'][0]),
                           target_component=bool(comp and key==comp),original_counts=b['triangle_counts'][key][0],edited_counts=e['triangle_counts'][key][0],details=ledger))
    summary=dict(patient_id=baseline['patient_id'],model_id=model['model_id'],baseline_state_id=baseline['state_id'],edited_state_id=edited['state_id'],delta_eta=delta_eta,delta_risk730=delta_risk,delta_risk730_pp=100*delta_risk,
                 target_eta=sum(r['delta_eta'] for r in rows if r['target_component']),companion_eta=sum(r['delta_eta'] for r in rows if not r['target_component']),
                 complete_eta_sum=sum(r['delta_eta'] for r in rows),probability_components_added=False,quantity_allocation=clean(groups),
                 risk730_supported=baseline['risk730_supported'] and edited['risk730_supported'])
    pd.DataFrame([{k:v for k,v in r.items() if k!='definition'} for r in rows]).to_parquet(out/'coordinate_contributions.parquet',index=False)
    dump_pickle(out/'complete_ledger.pkl',dict(coordinates=rows,raw_motif_delta=raw_delta,effective_raw_beta=beff,groups=groups))
    atomic_json(out/'summary.json',summary);atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(out/p) for p in ['coordinate_contributions.parquet','complete_ledger.pkl','summary.json']],at=now()))
    return summary


def four_state(predictions,ledgers):
    """00,10,01,11 share the original patient/model and same original instance."""
    if set(predictions)!={'00','10','01','11'}:raise ValueError('Four-state response incomplete')
    p=predictions;b=p['00']
    for r in p.values():
        for k in ('patient_id','model_id','dictionary_id','baseline_physical_id'):
            if r[k]!=b[k]:raise ValueError('Four-state identity mismatch')
    eta=float((p['11']['eta']-p['01']['eta']-p['10']['eta']+b['eta'])[0])
    risk=float((p['11']['risk730']-p['01']['risk730']-p['10']['risk730']+b['risk730'])[0])
    coarse=(p['11']['coarse_contributions']-p['01']['coarse_contributions']-p['10']['coarse_contributions']+b['coarse_contributions'])[0]
    motif=(p['11']['motif_contributions']-p['01']['motif_contributions']-p['10']['motif_contributions']+b['motif_contributions'])[0]
    fixed=float((p['11']['fixed_clinical_and_intercept']-p['01']['fixed_clinical_and_intercept']-p['10']['fixed_clinical_and_intercept']+b['fixed_clinical_and_intercept'])[0])
    if not np.isclose(eta,coarse.sum()+motif.sum()+fixed,atol=1e-10,rtol=1e-10):raise AssertionError('Four-state interaction ledger mismatch')
    return dict(patient_id=b['patient_id'],model_id=b['model_id'],I_eta=eta,I_risk730=risk,I_risk730_pp=100*risk,
                coarse_interaction=coarse,motif_interaction=motif,fixed_interaction=fixed,
                target_interaction=ledgers['11']['target_eta']-ledgers['01']['target_eta']-ledgers['10']['target_eta'],
                companion_interaction=ledgers['11']['companion_eta']-ledgers['01']['companion_eta']-ledgers['10']['companion_eta'],
                eta_complete=True,risk_parts_not_added=True)
