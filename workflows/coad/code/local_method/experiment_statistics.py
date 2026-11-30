"""Final patient-level source tables; no fitting or forward computation."""
from .runtime import *
single_threads()
import pickle
import numpy as np
import pandas as pd
from .statistics import bootstrap_indices,summarize,paired_interval
from .predictor_diagnostics import evaluate as diagnostics
from .cohort_scopes import normalized_clinical
from .input_probes import decode_key


def identified_patient_scores(rows):
    keys=['patient_id','method','prefix','map','sigma'];records=[]
    for values,g in rows.groupby(keys,dropna=False,sort=True):
        row=dict(zip(keys,values));expected=5 if row['method'] in ('R-edge','L-edge') else 1
        valid=len(g)==expected and g.status.eq('observed').all() and g.supported.all()
        row.update(valid=bool(valid),seed_count=len(g),status='observed' if valid else 'not_supported_or_incomplete')
        for field in ('T_correctness','false_structure_claim_rate','structure_answer_coverage','A_correctness','L_correctness'):
            row[field]=float(g[field].mean()) if valid and field in g and g[field].notna().all() else np.nan
        records.append(row)
    out=pd.DataFrame(records)
    nonlinear=out[out.sigma.eq('integrated_log_sigma')&out['map'].isin(['saturation','interaction'])]
    combined=[]
    for values,g in nonlinear.groupby(['patient_id','method','prefix'],sort=True):
        valid=len(g)==2 and g.valid.all();r=dict(zip(['patient_id','method','prefix'],values));r.update(map='nonlinear_mean',sigma='integrated_log_sigma',valid=bool(valid),status='observed' if valid else 'not_supported_or_incomplete')
        for field in ('T_correctness','false_structure_claim_rate'):r[field]=float(g[field].mean()) if valid else np.nan
        combined.append(r)
    return pd.concat([out,pd.DataFrame(combined)],ignore_index=True)


def input_patient_rows(folder,model,pid,fold):
    aliases=pd.read_parquet(folder/'aliases.parquet');states=pd.read_parquet(folder/'states.parquet');data=aliases.merge(states,on=['group','state_id'],how='left',validate='many_to_one')
    target=model['panel']['triangle']['main_target'];main=target['composition'] if target else None
    groups={g['composition']:g['keys'] for g in model['increment']['state']['groups']};groups['AP']=model['increment']['state']['exact_keys']
    rows=[]
    for r in data.to_dict('records'):
        if .5 not in list(r['exact_q_aliases']):continue
        donor=int(r['donor']);recipient=int(r['recipient']);keys=groups[r['group']];transition='quantity'
        if donor>=0 and recipient>=0:
            _,a=decode_key(keys[donor]);_,b=decode_key(keys[recipient]);aa=np.bincount(a,minlength=3);bb=np.bincount(b,minlength=3);delta=bb-aa
            old=np.flatnonzero(delta<0);new=np.flatnonzero(delta>0)
            transition='0CP'[old[0]]+'_to_'+'0CP'[new[0]] if len(old)==len(new)==1 else 'joint_ratio'
        role='AP' if r['group']=='AP' else 'main_triangle' if r['group']==main else 'auxiliary_triangle'
        rows.append(dict(patient_id=pid,fold=fold,kind=model['kind'],selection_role=role,group=r['group'],operation=r['operation'],budget_scope=r['budget_scope'],edge_transition=transition,
                         pair_id=r['pair_id'],state_id=r['state_id'],actual_k=r['actual_k'],original_donor=r['original_donor'],eligible=bool(r['eligible']),status=r['status'],delta_eta=r['delta_eta'],delta_risk730=r['delta_risk730'],risk730_supported=r.get('risk730_supported',False)))
    return rows


def run(lock_path=None):
    lp=Path(lock_path or WORK/'locks/ANALYSIS_LOCK.json');lock=read(lp)
    if not lock.get('complete_analysis_lock') or not lock.get('frozen'):raise ValueError('Sealed formal analysis lock required')
    ids=lock['cohort']['included_patient_ids'];folds=lock['scope_blueprint']['outer'];foldmap={ids[i]:f['fold'] for f in folds for i in f['test']}
    patients=pd.DataFrame(dict(patient_id=ids,fold=[foldmap[p] for p in ids]));indices=bootstrap_indices(ids,patients.fold.to_numpy())
    registry=read(WORK/'models/MODEL_REGISTRY.json');models={}
    for item in registry['folds']:
        a=item['models_pickle']
        if sha(a['path'])!=a['sha256']:raise ValueError('Model registry artifact checksum failure')
        with Path(a['path']).open('rb') as h:models[item['fold']]=pickle.load(h)
    if set(models)!=set(range(5)):raise ValueError('All five outer folds required for final statistics')
    out=WORK/'results/statistics';out.mkdir(exist_ok=True,parents=True);curves={k:[] for k in ('CT','T')};counts=[];ident=[];four=[];graphs=[];conditional=[];baseline_rows=[];receipts=[];pending=[]
    for pid in ids:
        fold=foldmap[pid];folder=WORK/'results/patients'/('fold_'+str(fold))/pid
        status=read(folder/'TASK_STATUS.json');path=folder/('PATIENT_COMPLETE.json' if (folder/'PATIENT_COMPLETE.json').exists() else 'PATIENT_INCOMPLETE.json')
        receipt=read(path)
        if not all(Path(a['path']).is_file() and sha(a['path'])==a['sha256'] for a in receipt['artifacts']):raise ValueError('Patient result artifact changed: '+pid)
        receipts.append(artifact(path))
        if not receipt['passed']:pending.append(pid)
        counts.append(dict(status['coverage'],patient_id=pid,fold=fold,technical_failures=len(status['failures'])))
        alias=read(folder/'physical_state_aliases.json')
        for kind in ('CT','T'):
            curves[kind].append(pd.read_parquet(folder/('curves_'+kind+'.parquet')))
            model=models[fold][kind];base=WORK/'results/forwards'/model['model_id']/pid/alias['baseline_id'];rp=base/'COMPLETE.json'
            if rp.exists() and reusable(rp,read(rp)['input']):
                with (base/'forward.pkl').open('rb') as h:p=pickle.load(h)
                baseline_rows.append(dict(patient_id=pid,fold=fold,kind=kind,model_id=model['model_id'],dictionary_id=model['dictionary_id'],eta=float(p['eta'][0]),risk730=float(p['risk730'][0]),risk730_supported=p['risk730_supported']))
            else:baseline_rows.append(dict(patient_id=pid,fold=fold,kind=kind,model_id=model['model_id'],dictionary_id=model['dictionary_id'],eta=np.nan,risk730=np.nan,risk730_supported=False))
            p=folder/'four_state'/(kind+'.json')
            if p.exists():four.append(dict(patient_id=pid,fold=fold,kind=kind,**{k:v for k,v in read(p).items() if k in ['I_eta','I_risk730','I_risk730_pp','target_interaction','companion_interaction']}))
            p=folder/'input_probes'/kind
            if (p/'COMPLETE.json').exists():conditional+=input_patient_rows(p,model,pid,fold)
        p=folder/'identification/patient_scores.json'
        if p.exists():
            for score in read(p)['scores']:
                if 'map' in score and 'sigma' in score:ident.append(dict(score,patient_id=pid,fold=fold,sigma=str(score['sigma'])))
        p=folder/'graph_relation_responses.parquet'
        if p.exists():graphs.append(pd.read_parquet(p))
    identity=dict(analysis_lock=artifact(lp),model_registry=artifact(WORK/'models/MODEL_REGISTRY.json'),patient_receipts=receipts,
                  code={n:sha(Path(__file__).with_name(n)) for n in ['experiment_statistics.py','statistics.py','predictor_diagnostics.py']})
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(rp)
    if rp.exists():raise ValueError('Committed statistics inputs changed; preserve version before repairing summaries')
    sources=out/'source_tables';sources.mkdir(exist_ok=True);draws={}
    def save(name,frame):frame.to_parquet(sources/(name+'.parquet'),index=False)
    for kind in ('CT','T'):
        curve=pd.concat(curves[kind],ignore_index=True);result=summarize(curve,patients,indices,primary_family=kind=='CT');save('curves_'+kind,curve)
        for name,frame in result.items():
            if name=='bootstrap_draws':draws.update({kind+'|'+k:v for k,v in frame.items()})
            else:save(kind+'_'+name,frame)
    save('coverage',pd.DataFrame(counts));baseline=pd.DataFrame(baseline_rows);save('baseline_predictions',baseline)
    raw=normalized_clinical(pd.read_csv(WORK/'audit/patient_intake.tsv',sep='\t').query('patient_id in @ids')).loc[ids]
    y=np.array(list(zip(raw.event.astype(bool),raw.time)),dtype=[('event',bool),('time',float)]);metric=[]
    for f in folds:
        for kind in ('CT','T'):
            d=baseline[baseline.fold.eq(f['fold'])&baseline.kind.eq(kind)].set_index('patient_id').reindex([ids[i] for i in f['test']]);valid=(d.risk730.notna()&d.risk730_supported.fillna(False).astype(bool)).to_numpy()
            if valid.any():r=diagnostics(models[f['fold']][kind]['training_y'],y[np.asarray(f['test'])[valid]],1-d.risk730.to_numpy()[valid],d.index[valid].tolist(),kind,f['fold'])
            else:r=dict(kind=kind,fold=f['fold'],status='no_valid_baseline_predictions')
            r['expected_test_patients']=len(f['test']);r['missing_baselines']=int(d.risk730.isna().sum());r['risk730_unsupported_baselines']=int((d.risk730.notna()&~d.risk730_supported.fillna(False).astype(bool)).sum());r['effective_baseline_patients']=int(valid.sum());metric.append(r)
    atomic_json(out/'PREDICTOR_DIAGNOSTICS.json',metric)
    mechanisms=[]
    if ident:
        d=pd.DataFrame(ident);save('known_rule_raw_scores',d);pat=identified_patient_scores(d);save('known_rule_patient_scores',pat)
        for (prefix,mapping,sigma),g in pat.groupby(['prefix','map','sigma'],sort=True):
            for control in ('W-ID','R-edge','L-edge'):
                a=g[g.method.eq('M-ID')].set_index('patient_id');b=g[g.method.eq(control)].set_index('patient_id')
                for field in ('T_correctness','false_structure_claim_rate'):
                    value=a[field].reindex(ids).to_numpy()-b[field].reindex(ids).to_numpy();ci,boot=paired_interval(value,indices,.95)
                    mechanisms.append(dict(task='identification',prefix=prefix,map=mapping,sigma=sigma,comparison='M-ID_minus_'+control,field=field,**ci));draws['identification|'+str(prefix)+'|'+mapping+'|'+sigma+'|'+control+'|'+field]=boot
    else:save('known_rule_patient_scores',pd.DataFrame(columns=['patient_id','method','status']))
    if four:
        d=pd.DataFrame(four);save('four_state_patient',d)
        for kind,g in d.groupby('kind'):
            for field in ('I_eta','I_risk730','target_interaction','companion_interaction'):
                ci,boot=paired_interval(g.set_index('patient_id')[field].reindex(ids).to_numpy(),indices,.95);mechanisms.append(dict(task='same_instance_four_state',kind=kind,field=field,**ci));draws['four_state|'+kind+'|'+field]=boot
    if graphs:save('graph_relation_patient_responses',pd.concat(graphs,ignore_index=True))
    if conditional:
        d=pd.DataFrame(conditional);save('conditional_input_qhalf_aliases',d);group=['kind','selection_role','operation','budget_scope','edge_transition'];aggregate=[]
        for values,g in d.groupby(['patient_id',*group],sort=True):
            good=g[g.eligible&g.status.eq('observed')];row=dict(zip(['patient_id',*group],values));row.update(eligible_aliases=len(g[g.eligible]),observed_aliases=len(good),
                delta_eta=float(good.delta_eta.mean()) if len(good) else np.nan,delta_risk730=float(good.delta_risk730.mean()) if len(good) and good.risk730_supported.all() else np.nan)
            aggregate.append(row)
        pat=pd.DataFrame(aggregate);save('conditional_input_patient_qhalf',pat)
        for values,g in pat.groupby(group,sort=True):
            for field in ('delta_eta','delta_risk730'):
                ci,boot=paired_interval(g.set_index('patient_id')[field].reindex(ids).to_numpy(),indices,.95);mechanisms.append(dict(task='conditional_input_descriptive',**dict(zip(group,values)),field=field,**ci))
    save('mechanism_intervals',pd.DataFrame(mechanisms));patients.to_csv(sources/'analysis_patients.tsv',sep='\t',index=False)
    np.save(out/'patient_bootstrap_indices.npy',indices,allow_pickle=False);np.savez_compressed(out/'bootstrap_effect_draws.npz',**draws)
    atomic_json(out/'STATISTICAL_SCOPE.json',dict(at=now(),n_patients=len(ids),bootstrap_patient_unit=True,all_five_folds=True,all_patient_tasks_complete=not pending,technical_incomplete_patients=pending,
                conditional_input_summaries='descriptive only; half-dose exact aliases averaged within patient/operation/direction/budget and training-selected main/auxiliary role; no anatomical equivalence assigned to local state numbers',predictor_calibration_applied=False))
    paths=[p for p in out.rglob('*') if p.is_file() and p!=rp]
    atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(p) for p in paths],at=now(),all_patient_tasks_complete=not pending,full_experiment_accepted=False))
    return read(rp)
