"""Z4 fixed O0/O1/O2/O3 routing on original predictions; no scenario selection."""
from os_metrics import *
import concurrent.futures,multiprocessing
MODELS=['CT/CLOSURE_FULL111/slot25','CT/EXT16/slot25','T/CLOSURE_FULL111/slot25','T/EXT16/slot25']
def truth(v):return str(v).lower() in ['true','1']
def init_worker():
    i=multiprocessing.current_process()._identity[-1] if multiprocessing.current_process()._identity else 0;os.sched_setaffinity(0,{40+i%8})
def paths(scenario,model):return RUN/'datasets/OS'/scenario/model.replace('/','_')
def original_predictions():
    rr=rows(EXT/'results/ORIGINAL_MODEL_PREDICTIONS.tsv')+rows(RUN/'ORIGINAL_PREDICTIONS_CT_TABLE.tsv')
    return {(r['patient_id'],r['model_identity']):r for r in rr if r.get('status','complete')=='complete' and r.get('risk730') not in [None,'','NA']}
def run_one(task):
    scenario,model=task;dest=paths(scenario,model);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'COMPLETE.json').exists():return read(dest/'COMPLETE.json')
    config=read(RUN/'PLAN_CONFIG.json')['branches']['O']['scenarios'][scenario];mapping=rows(RUN/'TABLE_BASED_MAPPING.tsv');p=original_predictions();legal=sorted([r for r in mapping if truth(r[config['eligible_column']]) and (r['patient_id'],model) in p],key=lambda r:r['patient_id'])
    ids=[r['patient_id'] for r in legal];t=np.array([float(r[config['time_column']]) for r in legal]);e=np.array([int(r['OS_event_recorded']) for r in legal]);risk=np.array([float(p[pid,model]['risk730']) for pid in ids]);surv=np.array([np.asarray(json.loads(p[pid,model]['survival'])).ravel()[-1] for pid in ids]);assert np.allclose(surv,1-risk,atol=1e-15,rtol=0)
    if not ids:
        result=dict(at=now(),scenario=scenario,model_identity=model,status='NA_no_original_predictions',metrics=[]);js(dest/'COMPLETE.json',result);return result
    value=bootstrap(t,e,risk,ids,survival730=surv,calibration=scenario=='O0');reference=independent_library_comparison(t,e,risk)
    for metric,ref in reference.items():
        if ref['status']=='estimated' and np.isfinite(value['point'][metric]):assert abs(value['point'][metric]-ref['value'])<=1e-12,(scenario,model,metric,value['point'][metric],ref)
    np.savez_compressed(dest/'BOOTSTRAP.npz',patient_ids=value['patient_ids'],indices=value['indices'],draws=value['draws'],metric_names=value['metric_names'],calibration_draws=value['calibration_draws'])
    estimates=[dict(v,scenario=scenario,model_identity=model,n=len(ids),events=int(e.sum()),tau=730 if v['metric']!='Harrell_C' else None,evidence_identity='table_recorded_survival',source_semantics_confirmed=False,all_cause_definition_confirmed=False,Harrell_scope='recorded_followup_not_claimed_uniform_full_followup',original_prediction_only=True) for v in value['estimates']]
    point=dict(value['point'],scenario=scenario,model_identity=model,weight_truncation_applied=False,evidence_identity='table_recorded_survival',patient_ids=json.dumps(ids),time_days_sha256=ah(t),event_sha256=ah(e),original_risk_sha256=ah(risk),bootstrap_indices_sha256=ah(value['indices']))
    result=dict(at=now(),scenario=scenario,model_identity=model,status='completed',metrics=estimates,point=point,calibration=[dict(v,model_identity=model,scenario=scenario,evidence_identity='table_recorded_survival') for v in value['calibration']],reference=reference,risk_quantile_boundaries=value['cuts'],patient_ids=ids,source_semantics_confirmed=False)
    js(dest/'COMPLETE.json',result);return clean(result)
def validate_routing():
    mapping=rows(RUN/'TABLE_BASED_MAPPING.tsv');config=read(RUN/'PLAN_CONFIG.json')['branches']['O']['scenarios'];sets={}
    for name,c in config.items():
        d=[r for r in mapping if truth(r[c['eligible_column']])];sets[name]={r['patient_id'] for r in d};assert len(d)==c['n'] and sum(int(r['OS_event_recorded']) for r in d)==127
        for r in d:assert float(r[c['time_column']])==(float(r['time_months_under_convention'])+c['month_shift'])*30.4375
    assert sets['O0']==sets['O2']==sets['O3'] and sets['O0']<sets['O1']
    assert {r['patient_id'] for r in mapping if r['patient_id'] in sets['O1']-sets['O0']}=={'D460008','C746200'}
    assert 23*30.4375<730 and 23.5*30.4375<730 and 24*30.4375>730
    rng=np.random.default_rng(2026102601);a=rng.integers(0,295,(3,295));rng=np.random.default_rng(2026102601);b=rng.integers(0,295,(3,295));assert np.array_equal(a,b)
    original_tree=ast.parse((EXT4/'code/os_metrics.py').read_text());new_tree=ast.parse((RUN/'code/os_metrics.py').read_text())
    functions=['prepare','km_arrays','step','km730','weighted_c','evaluate','bins','independent_library_comparison'];same={}
    for name in functions:
        old=next(n for n in original_tree.body if isinstance(n,ast.FunctionDef) and n.name==name);new=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==name);assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False);same[name]=True
    js(RUN/'results/OS_SCENARIO_ROUTING_ACCEPTANCE.json',dict(at=now(),passed=True,scenario_denominators={k:len(v) for k,v in sets.items()},all_recorded_events=127,monthly_boundary_23_24_checked=True,estimator_AST_unchanged=same,existing_reference_receipt=str(EXT4/'results/OS_STATISTICAL_UNIT_ACCEPTANCE.json'),new_model_calls=0))
def main():
    validate_routing();mapping=rows(RUN/'TABLE_BASED_MAPPING.tsv');config=read(RUN/'PLAN_CONFIG.json')['branches']['O']['scenarios'];p=original_predictions();flow=[];binlock=[]
    for name,c in config.items():
        for model in MODELS:
            for r in mapping:
                elig=truth(r[c['eligible_column']]);available=(r['patient_id'],model) in p;included=elig and available
                flow.append(dict(scenario=name,model_identity=model,patient_id=r['patient_id'],source_row=r['source_row'],raw_time=r['raw_time'],raw_capped36=r['raw_capped36'],time_days=r[c['time_column']],event_recorded=r['OS_event_recorded'],table_eligible=elig,original_prediction_available=available,included=included,reason='included' if included else r['OS_exclusion_reasons'] if not elig else 'technical_missing_original_prediction',source_semantics_confirmed=False,all_cause_definition_confirmed=False,evidence_identity='table_recorded_survival',time_unit_convention='months_x_30.4375',month_shift=c['month_shift'],origin='postoperative_inferred_from_partial_dates_unconfirmed',censoring_rule='recorded_status_duration_with_prespecified_conflict_exclusions',mapping_version=r['mapping_version']))
            if name=='O0':
                ids=sorted(r['patient_id'] for r in mapping if truth(r[c['eligible_column']]) and (r['patient_id'],model) in p);risk=np.array([float(p[pid,model]['risk730']) for pid in ids]);cuts,labels=bins(risk);binlock.append(dict(model_identity=model,patient_ids=ids,original_risk_sha256=ah(risk),boundaries=cuts,groups=labels,locked_before_outcome_association=True,ties_preserved=True))
    table(RUN/'OS_COHORT_FLOW.tsv',flow);js(RUN/'locks/OS_O0_CALIBRATION_BIN_LOCK.json',dict(at=now(),models=binlock,mapping_lock_sha256=sha(RUN/'MAPPING_LOCK.json')))
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,initializer=init_worker) as pool:
        futures={pool.submit(run_one,(s,m)):(s,m) for s in config for m in MODELS}
        for f in concurrent.futures.as_completed(futures):
            try:r=f.result();results.append(r);print(json.dumps(dict(at=now(),scenario=r['scenario'],model=r['model_identity'],status=r['status'])),flush=True)
            except Exception as ex:
                s,m=futures[f];results.append(dict(scenario=s,model_identity=m,status='technical_failure_NA',error=repr(ex),metrics=[]));print(json.dumps(dict(scenario=s,model=m,error=repr(ex))),flush=True)
    mainrows=[];sensitivity=[];calibration=[];support=[]
    for result in results:
        (mainrows if result['scenario']=='O0' else sensitivity).extend(result['metrics'])
        if 'point' in result:support.append(result['point']);calibration.extend(result.get('calibration',[]))
    table(RUN/'OS_METRICS_O0.tsv',mainrows);table(RUN/'OS_SENSITIVITY_O1_O2_O3.tsv',sensitivity);table(RUN/'OS_CALIBRATION_O0.tsv',calibration);table(RUN/'OS_CENSOR_SUPPORT.tsv',support)
    pairs=[];lookup={(r['scenario'],r['model_identity']):r for r in results}
    for a,b in itertools.combinations(MODELS,2):
        aa=lookup['O0',a];bb=lookup['O0',b];common=sorted(set(aa.get('patient_ids',[]))&set(bb.get('patient_ids',[])))
        if not common:pairs.append(dict(model_a=a,model_b=b,n_common=0,status='NA_no_common_original_predictions'));continue
        # Technical failures do not silently change a paired comparison's cohort.
        if aa['patient_ids']!=bb['patient_ids']:
            pairs.append(dict(model_a=a,model_b=b,n_common=len(common),status='NA_requires_explicit_common_cohort_recalculation',reason='model-specific missing originals'));continue
        with np.load(paths('O0',a)/'BOOTSTRAP.npz') as az,np.load(paths('O0',b)/'BOOTSTRAP.npz') as bz:
            assert np.array_equal(az['patient_ids'],bz['patient_ids']) and np.array_equal(az['indices'],bz['indices'])
            for j,name in enumerate(az['metric_names']):
                d=az['draws'][:,j]-bz['draws'][:,j];good=np.isfinite(d);ci=np.quantile(d[good],[.025,.975]) if good.any() else [np.nan,np.nan]
                pairs.append(dict(scenario='O0',model_a=a,model_b=b,metric=str(name),n_common=len(common),difference=aa['point'][str(name)]-bb['point'][str(name)],lower=float(ci[0]),upper=float(ci[1]),confidence=.95,defined_replicates=int(good.sum()),undefined_replicates=int((~good).sum()),same_patients_and_indices=True,status='descriptive_paired_model_difference',primary_model_not_reselected=True,evidence_identity='table_recorded_survival'))
    table(RUN/'OS_MODEL_PAIRS_O0.tsv',pairs)
    for model in MODELS:
        available=[lookup.get((s,model),{}).get('point',{}).get('bootstrap_indices_sha256') for s in ['O0','O2','O3']]
        if all(available):assert len(set(available))==1
    failures=[r for r in results if r['status']!='completed'];js(RUN/'results/OS_ALL_SCENARIOS_COMPLETE.json',dict(at=now(),passed=not failures,groups=len(results),expected_groups=16,failures=failures,O0_n=295,O1_n=297,all_scenario_events=127,new_model_calls=0,source_semantics_confirmed=False,all_cause_definition_confirmed=False))
    stage('Z4','all_fixed_recorded_endpoint_scenarios_completed' if not failures else 'partial_technical_failures_other_scenarios_completed',groups=len(results),failures=len(failures),evidence_identity='table_recorded_survival',source_semantics_confirmed=False)
if __name__=='__main__':main()
