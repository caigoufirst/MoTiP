"""Resumable heldout-patient perturbations on a frozen response-free design."""
from .runtime import *
single_threads()
import fcntl
import traceback
import numpy as np
import pandas as pd
from .stable_state_store import StateStore
from .query_design import Q,SEEDS
from .structural_queries import factors
from .response_accounting import account,four_state
from .identification_analysis import evaluate as identify
from .input_probes import evaluate as input_evaluate
from .model_procedure import dump_pickle


def unavailable_curves(pid,kind,status,reason):
    rows=[]
    for location in ('motif','global'):
        for rule in ('fixed','next'):
            for seed in (SEEDS if location=='motif' else (-1,)):
                for q in Q:rows.append(dict(patient_id=pid,kind=kind,arm=location+'_'+rule,location=location,replacement=rule,seed=seed,q=q,state_id=None,
                    actual_fraction=None,delta_risk730=None,delta_eta=None,status=status,reason=reason,operable=False,technical_failure=False))
    return rows


def execute_patient(provider,models,fold,design_root,index,*,destination=None,state_output=None):
    design_root=Path(design_root);fr=read(design_root/'COMPLETE.json')
    if not reusable(design_root/'COMPLETE.json',fr['input']) or not fr['frozen']:raise ValueError('Complete response-free fold design must be frozen before predictions')
    tr=np.asarray(fold['train'],int);pid=provider.patient_ids[int(index)]
    if int(index) not in fold['test'] or int(index) in tr:raise ValueError('Patient is not an untouched outer test patient')
    plan=read(design_root/'patients'/(pid+'.json'));store=StateStore(provider,tr,int(index));target=plan['target']
    if state_output is not None:store.output=writable(state_output);store.output.mkdir(parents=True,exist_ok=True)
    if plan['input']['baseline_physical_id']!=store.baseline_id or plan['input']['baseline_receipt']!=store.base_state['receipt']:raise ValueError('Original patient input differs from frozen design')
    identity=dict(plan=artifact(design_root/'patients'/(pid+'.json')),fold_design=artifact(design_root/'COMPLETE.json'),
                  model_ids={k:v['model_id'] for k,v in models.items()},code_sha256=sha(__file__))
    out=writable(destination or WORK/'results/patients'/('fold_'+str(fold['fold']))/pid);out.mkdir(parents=True,exist_ok=True);rp=out/'PATIENT_COMPLETE.json'
    with (out/'run.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if reusable(rp,identity):return read(rp)
        if rp.exists():raise ValueError('Committed patient result changed; no overwrite')
        failures=[];states={store.baseline_id:store.base_state};predictions={};curves=[];physical_aliases={};factor_values={};four_results={};baseline={}
        def attempt(unit,fn):
            try:return fn()
            except Exception as ex:
                error=dict(unit=unit,error=repr(ex),traceback=traceback.format_exc(),at=now(),technical_failure=True)
                failures.append(error);atomic_json(out/'failures'/(object_sha(dict(unit=unit,error=repr(ex)))+'.json'),error)
                log('isolated_patient_task_failure',patient_id=pid,unit=unit,error=repr(ex));return None
        def get_prediction(kind,state):
            key=(kind,state['state_id'])
            if key not in predictions:predictions[key]=store.predict(models[kind],state)
            return predictions[key]
        def measured_factors(state):
            sid=state['state_id']
            if sid not in factor_values:factor_values[sid]=factors(state['root'],state['summary'],target['source_state'],target['fixed_recipient_state'])
            return factor_values[sid]
        for kind in ('CT','T'):
            p=attempt('baseline_'+kind,lambda k=kind:get_prediction(k,store.base_state))
            if p is not None:baseline[kind]=p
        if target:attempt('baseline_factors',lambda:measured_factors(store.base_state))
        design=plan['four_arms'];operable=bool(design and design['operable'])
        if not operable:
            for kind in models:curves+=unavailable_curves(pid,kind,'not_applicable_original_target_absent',plan['coverage']['inoperable_reason'])
        else:
            for alias in design['aliases']:
                logical=alias['state_id'];manifest=design['states'][logical]
                if logical not in physical_aliases:
                    state=attempt('tissue_'+logical,lambda:store.tissue(manifest['indices'],manifest['replacement_labels']))
                    physical_aliases[logical]=state['state_id'] if state else None
                    if state:states[state['state_id']]=state
                sid=physical_aliases[logical];state=states.get(sid)
                for kind,model in models.items():
                    prediction=attempt(kind+'_'+str(sid),lambda:get_prediction(kind,state)) if state and kind in baseline else None
                    response=None
                    if prediction is not None:
                        response=attempt('ledger_'+kind+'_'+str(sid),lambda:account(model,baseline[kind],prediction,store.base['summary'],state['summary'],target,out/'ledgers'/kind/sid))
                    curves.append(dict(patient_id=pid,kind=kind,fold=fold['fold'],arm=alias['location']+'_'+alias['replacement'],
                        **{k:v for k,v in alias.items() if k not in ('patient_id','seed','state_id')},seed=alias['seed'] if alias['seed'] is not None else -1,state_id=sid,
                        delta_eta=response['delta_eta'] if response else None,delta_risk730=response['delta_risk730'] if response else None,
                        technical_failure=response is None,risk730_supported=baseline[kind]['risk730_supported'] if kind in baseline else None,
                        target_eta=response['target_eta'] if response else None,companion_eta=response['companion_eta'] if response else None))
                atomic_json(out/'PROGRESS.json',dict(at=now(),stage='four_arms',logical_paths_done=len(curves),unique_physical_states=len(states),failures=len(failures),GPU_used=False))
            # Real inverse from the largest executed tissue state, never a
            # baseline reload labelled as restoration.
            candidates=[(s['changed_pixels'],physical_aliases.get(k)) for k,s in design['states'].items() if s['changed_pixels']>0 and physical_aliases.get(k)]
            if candidates:
                sid=max(candidates)[1];restored=attempt('actual_tissue_restore',lambda:store.restore(states[sid]))
                if restored:
                    for kind in baseline:
                        def verify_restore(k=kind):
                            p=store.predict(models[k],restored)
                            if not np.array_equal(p['eta'],baseline[k]['eta']) or not np.array_equal(p['risk730'],baseline[k]['risk730']):raise AssertionError('Actual restored prediction differs from unedited patient')
                            return True
                        attempt('restore_forward_'+kind,verify_restore)
        # Every conditional input task uses the unedited patient; failures in
        # one physical tissue edit do not prevent this independent task.
        for kind in baseline:
            attempt('conditional_input_probes_'+kind,lambda k=kind:input_evaluate(models[k],baseline[k],store.base['summary'],out/'input_probes'/k))
        relation=plan['relation'];identification_designs=[]
        def relation_query(q):
            if not q.get('operations'):return dict(state_id=store.baseline_id,status=q['status'],technical_failure=False)
            state=attempt('relation_'+object_sha(q['operations']),lambda:store.relation(q['operations']))
            if not state:return dict(state_id=None,status='technical_failure',technical_failure=True)
            states[state['state_id']]=state;value=attempt('factor_'+state['state_id'],lambda:measured_factors(state))
            return dict(state_id=state['state_id'],status=q['status'],technical_failure=value is None)
        if operable and relation and store.baseline_id in factor_values:
            m=[]
            for q in (.005,.025):
                alias=next(a for a in design['aliases'] if a['location']=='motif' and a['replacement']=='fixed' and a['seed']==20261015 and a['q']==q)
                sid=physical_aliases.get(alias['state_id']);state=states.get(sid);v=attempt('factor_'+str(sid),lambda:measured_factors(state)) if state else None
                m.append(dict(state_id=sid,status=alias['status'],technical_failure=v is None))
            rel=[relation_query(q) for q in relation['queries']]
            identification_designs.append(dict(method='M-ID',seed=20261015,queries=m+rel,supported=True))
            w=[]
            for q in Q:
                alias=next(a for a in design['aliases'] if a['location']=='global' and a['replacement']=='next' and a['q']==q)
                sid=physical_aliases.get(alias['state_id']);state=states.get(sid);v=attempt('factor_'+str(sid),lambda:measured_factors(state)) if state else None
                w.append(dict(state_id=sid,status=alias['status'],technical_failure=v is None))
            identification_designs.append(dict(method='W-ID',seed=-1,queries=w,supported=True))
            for arm in plan['same_permission']['arms']:
                queries=[relation_query(q) for q in arm['relation_queries']]
                identification_designs.append(dict(method=arm['method'],seed=arm['seed'],queries=m+queries,
                    supported=arm['method']!='L-edge' or plan['same_permission']['L_supported_all_five_seeds']))
            calibration=read(design_root/'TRAINING_CALIBRATION_LOCK.json')['calibration']
            attempt('known_rule_identification',lambda:identify(pid,store.baseline_id,factor_values,identification_designs,calibration['factor_scale'],out/'identification'))
        else:atomic_json(out/'identification/NOT_APPLICABLE.json',dict(patient_id=pid,status='not_applicable_original_target_absent' if not operable else 'baseline_factor_technical_failure',coverage=plan['coverage'],at=now()))
        # Registered original PCC/PCP/PPP edge-deletion prognostic responses
        # remain separate from known-rule simulation and the four-state subset.
        graph_rows=[]
        if relation:
            for q in relation['queries']:
                if not q['operations']:
                    graph_rows.extend(dict(patient_id=pid,kind=k,query_slot=q['query_slot'],operation=q['operation'],status=q['status'],delta_eta=None,delta_risk730=None,technical_failure=False) for k in models)
                    continue
                state=attempt('prognostic_relation_'+str(q['query_slot']),lambda:store.relation(q['operations']))
                for kind,model in models.items():
                    response=None
                    if state and kind in baseline:
                        p=attempt('prognostic_relation_forward_'+kind+'_'+str(q['query_slot']),lambda:get_prediction(kind,state))
                        if p is not None:response=attempt('prognostic_relation_ledger_'+kind+'_'+str(q['query_slot']),lambda:account(model,baseline[kind],p,store.base['summary'],state['summary'],target,out/'ledgers'/kind/state['state_id']))
                    graph_rows.append(dict(patient_id=pid,kind=kind,query_slot=q['query_slot'],operation=q['operation'],state_id=state['state_id'] if state else None,
                        status='observed' if response else 'technical_failure',delta_eta=response['delta_eta'] if response else None,delta_risk730=response['delta_risk730'] if response else None,technical_failure=response is None))
        else:graph_rows.extend(dict(patient_id=pid,kind=k,status='no_legal_training_target',delta_eta=None,delta_risk730=None,technical_failure=False) for k in models)
        pd.DataFrame(graph_rows).to_parquet(out/'graph_relation_responses.parquet',index=False)
        # The same-instance population is separately registered and can include
        # patients with PCC but no original PCP tissue-edit role.
        witness=relation.get('four_state') if relation else None
        if witness:
            fs={'00':store.base_state}
            for name,ops in [('10',witness['X']),('01',witness['Z']),('11',witness['X']+witness['Z'])]:
                state=attempt('four_state_'+name,lambda ops=ops:store.relation(ops))
                if state:fs[name]=state
            if len(fs)==4:
                def verify_commutation():
                    entries={s:{(r['window'],r['a'],r['b']):(r['before'],r['after']) for r in read(fs[s]['root']/'windows/applied_operations.json')['operations']} for s in ('10','01','11')}
                    if set(entries['10'])&set(entries['01']) or entries['11']!={**entries['10'],**entries['01']}:raise AssertionError('X/Z do not have disjoint commuting actual window edits')
                    atomic_json(out/'four_state/COMMUTATION.json',dict(passed=True,method='actual_complete_window_edit_maps_disjoint_and_union_equals_11',X_entries=len(entries['10']),Z_entries=len(entries['01']),states={s:fs[s]['receipt'] for s in ('10','01','11')},at=now()))
                attempt('four_state_actual_edit_commutation',verify_commutation)
                for kind,model in models.items():
                    pp={};ll={}
                    for name,state in fs.items():
                        p=attempt('four_state_'+kind+'_'+name,lambda:get_prediction(kind,state))
                        if p is not None:pp[name]=p
                        if name!='00' and p is not None and kind in baseline:
                            result=attempt('four_state_ledger_'+kind+'_'+name,lambda:account(model,baseline[kind],p,store.base['summary'],state['summary'],target,out/'ledgers'/kind/state['state_id']))
                            if result is not None:ll[name]=result
                    if len(pp)==4 and len(ll)==3:
                        result=attempt('four_state_contrast_'+kind,lambda:four_state(pp,ll))
                        if result:
                            atomic_json(out/'four_state'/(kind+'.json'),dict(**result,witness=witness,state_receipts={k:v['receipt'] for k,v in fs.items()}));four_results[kind]=result
                restored=attempt('four_state_true_inverse',lambda:store.restore(fs['11']))
                if restored:
                    for kind in baseline:
                        def verify_relation_restore(k=kind):
                            p=store.predict(models[k],restored)
                            if not np.array_equal(p['eta'],baseline[k]['eta']) or not np.array_equal(p['risk730'],baseline[k]['risk730']):raise AssertionError('Relation inverse predictor differs')
                        attempt('four_state_inverse_'+kind,verify_relation_restore)
                trace={}
                for category in ('AP_all_counts','type_counts'):
                    keys=sorted(set().union(*(v['summary'][category] for v in fs.values())),key=int)
                    trace[category]=pd.DataFrame([dict(key=str(k),**{s:int(v['summary'][category].get(k,0)) for s,v in fs.items()}) for k in keys])
                    trace[category]['interaction']=trace[category]['11']-trace[category]['01']-trace[category]['10']+trace[category]['00']
                    p=out/'four_state'/(category+'.parquet');p.parent.mkdir(exist_ok=True,parents=True);trace[category].to_parquet(p,index=False)
            atomic_json(out/'four_state/DESIGN.json',dict(witness=witness,available_states=list(fs),same_original_instance=True,at=now()))
        else:atomic_json(out/'four_state/NOT_APPLICABLE.json',dict(patient_id=pid,status='original_PCC_witness_absent' if target else 'no_legal_training_target',at=now()))
        for kind in models:
            data=pd.DataFrame([r for r in curves if r['kind']==kind]);data['fold']=fold['fold'];data.to_parquet(out/('curves_'+kind+'.parquet'),index=False)
        atomic_json(out/'physical_state_aliases.json',dict(logical_to_physical=physical_aliases,baseline_id=store.baseline_id,identification_designs=identification_designs,factors=factor_values))
        atomic_json(out/'TASK_STATUS.json',dict(at=now(),patient_id=pid,coverage=plan['coverage'],baseline_kinds=list(baseline),four_state_kinds=list(four_results),failures=failures,
                    required_tasks_accounted=True,all_tasks_successful_or_prespecified_NA=not failures,scientific_advantage_required=False))
        paths=[p for p in out.rglob('*') if p.is_file() and p.name not in ('run.lock','PATIENT_COMPLETE.json','PATIENT_INCOMPLETE.json','PROGRESS.json') and 'failures' not in p.parts]
        result=dict(passed=not failures,input=identity,artifacts=[artifact(p) for p in paths],at=now(),patient_id=pid,fold=fold['fold'],failure_count=len(failures),GPU_used=False)
        atomic_json(rp if not failures else out/'PATIENT_INCOMPLETE.json',result)
        return result
