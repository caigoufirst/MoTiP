"""Independent all-patient raw forwards, parents, identities and main statistics."""
from .runtime import *
single_threads()
from collections import defaultdict
import pickle
import gzip
import numpy as np
import pandas as pd
from .independent_forward import evaluate
from .cohort_scopes import normalized_clinical
from .model_identity import fingerprint
from .independent_inputs import verify as verify_inputs


def verify_receipt(path):
    r=read(path)
    if not reusable(path,r['input']):raise ValueError('Incomplete or corrupted receipt: '+str(path))
    return r


def parents_from_original_contacts(root,row):
    frame=pd.read_parquet(root/'parents/patch_region_mapping.parquet');source=pd.read_parquet(WORK/'datasets/features'/row['file_id']/'feature_mapping.parquet')
    if not frame.patch_id.equals(source.patch_id) or not np.array_equal(frame.effective_support_pixels,source.effective_support_pixels):raise ValueError('Physical input mapping changed')
    labels=frame.final_global_state.to_numpy(int);parents=frame.region_id.to_numpy(int);n=len(frame);adj=defaultdict(list)
    for e in pd.read_parquet(WORK/'datasets/support'/row['file_id']/'actual_patch_contacts.parquet').itertuples():
        a,b=int(e.patch_a),int(e.patch_b)
        if labels[a]==labels[b]:adj[a].append(b);adj[b].append(a)
    remaining=set(range(n));expected=[]
    while remaining:
        i=min(remaining);remaining.remove(i);stack=[i];component=[]
        while stack:
            a=stack.pop();component.append(a)
            for b in adj[a]:
                if b in remaining:remaining.remove(b);stack.append(b)
        expected.append(tuple(sorted(component)))
    actual=[tuple(np.flatnonzero(parents==p)) for p in np.unique(parents)]
    if sorted(expected)!=sorted(actual):raise AssertionError('Independent physical parent components disagree')
    return dict(patches=n,parents=len(expected),total_support_pixels=int(frame.effective_support_pixels.sum()))


def patient(models,row,folder,clinical,*,archive_path=None):
    pid=row['patient_id'];pr=verify_receipt(folder/'PATIENT_COMPLETE.json');aliases=read(folder/'physical_state_aliases.json')
    forward_receipts=[artifact(p) for k,m in sorted(models.items()) for p in sorted((WORK/'results/forwards'/m['model_id']/pid).glob('*/COMPLETE.json'))]
    inputs=dict(patient_receipt=artifact(folder/'PATIENT_COMPLETE.json'),models={k:dict(model_id=v['model_id'],parameters=fingerprint(v)) for k,v in models.items()},validator=artifact(__file__),forward=artifact(Path(__file__).with_name('independent_forward.py')),input_validator=artifact(Path(__file__).with_name('independent_inputs.py')),all_forward_receipts=forward_receipts,archive=artifact(archive_path) if archive_path else None)
    out=WORK/'audit/final_independent_patients'/pid/(object_sha(inputs)+'.json')
    for sub in ('features','support'):verify_receipt(WORK/'datasets'/sub/row['file_id']/'COMPLETE.json')
    archive_checks=[]
    if archive_path:
        ar=verify_receipt(archive_path)
        for a in ar['artifacts']:
            state=verify_receipt(a['path']);dest=Path(a['path']).parent;physical=Path(state['input']['physical_receipt']['path']);physical_root=physical.parent if physical.name=='STATE_COMPLETE.json' else physical.parent.parent
            with gzip.open(dest/'features.pkl.gz','rb') as h:summary=pickle.load(h)
            if object_sha(summary)!=object_sha(read(physical_root/'measurement/measurements.json')):raise AssertionError('Archived full feature vector differs')
            for model_reading in read(dest/'MODEL_READINGS.json')['readings']:
                for name in ('forward','ledger'):verify_receipt(model_reading[name]['path'])
                ledger_root=Path(model_reading['ledger']['path']).parent;v=read(ledger_root/'summary.json');total=pd.read_parquet(ledger_root/'coordinate_contributions.parquet').delta_eta.sum()
                if not np.isclose(total,v['delta_eta'],atol=1e-10,rtol=1e-10) or not np.isclose(v['target_eta']+v['companion_eta'],v['delta_eta'],atol=1e-10,rtol=1e-10):raise AssertionError('Archived full ledger failed')
            archive_checks.append(dict(state_id=dest.name,passed=True))
    if out.exists() and read(out).get('passed'):
        cached=read(out)
        for check in cached['raw_forward_checks']:
            a=check['receipt']
            if sha(a['path'])!=a['sha256']:raise ValueError('Previously accepted forward changed')
            verify_receipt(a['path'])
        for root in cached['unique_physical_roots']:
            root=Path(root)
            for rp in [root/sub/'COMPLETE.json' for sub in ('parents','windows','measurement')]+list((root/'windows/chunks').glob('*.json')):verify_receipt(rp)
        return cached
    status=read(folder/'TASK_STATUS.json')
    if status['failures'] or not status['required_tasks_accounted'] or set(status['baseline_kinds'])!={'CT','T'}:raise ValueError('Incomplete registered patient tasks')
    checked_roots={};checks=[];baseline={};input_checks={};max_errors=dict(eta=0.,risk=0.,raw=0.)
    for kind,model in models.items():
        if pid in model['training_patient_ids']:raise ValueError('Fitted patient in formal evaluation')
        forward_dir=WORK/'results/forwards'/model['model_id']/pid
        for rp in sorted(forward_dir.glob('*/COMPLETE.json')):
            r=verify_receipt(rp)
            with (rp.parent/'forward.pkl').open('rb') as h:p=pickle.load(h)
            if p['patient_id']!=pid or p['model_id']!=model['model_id'] or p['dictionary_id']!=model['dictionary_id'] or p['baseline_physical_id']!=aliases['baseline_id']:raise ValueError('Forward patient/model/baseline mismatch')
            sr=Path(p['state_receipt']['path']);root=sr.parent if sr.name=='STATE_COMPLETE.json' else sr.parent.parent
            if sha(sr)!=p['state_receipt']['sha256']:raise ValueError('State identity checksum changed')
            if str(root) not in checked_roots:
                for name in ('parents','windows','measurement'):verify_receipt(root/name/'COMPLETE.json')
                for cp in (root/'windows/chunks').glob('*.json'):verify_receipt(cp)
                checked_roots[str(root)]=parents_from_original_contacts(root,row)
            m=read(root/'measurement/measurements.json');q=evaluate(model,m,clinical)
            if not np.isclose(q['eta'],p['eta'][0],atol=1e-9,rtol=1e-10) or not np.allclose(q['survival'],p['survival'][0],atol=1e-10,rtol=1e-10) or not np.allclose(q['motif_raw'],p['motif_raw'][0],atol=1e-9,rtol=1e-10):raise AssertionError('Independent frozen raw-input prediction disagrees')
            max_errors['eta']=max(max_errors['eta'],float(abs(q['eta']-p['eta'][0])));max_errors['risk']=max(max_errors['risk'],float(abs(q['risk730']-p['risk730'][0])));max_errors['raw']=max(max_errors['raw'],float(abs(q['motif_raw']-p['motif_raw'][0]).max(initial=0.)))
            if p['state_id']==aliases['baseline_id']:baseline[kind]=p
            checks.append(dict(kind=kind,state_id=p['state_id'],passed=True,receipt=artifact(rp)))
        if kind not in baseline:raise ValueError('Unedited baseline missing')
        base_receipt=Path(baseline[kind]['state_receipt']['path']);base_root=base_receipt.parent.parent
        for root_name in checked_roots:
            root=Path(root_name);physical=root/'physical_identity.json'
            if physical.exists() and read(physical).get('kind')=='restore' and object_sha(read(root/'measurement/measurements.json'))!=object_sha(read(base_root/'measurement/measurements.json')):raise AssertionError('Actual restored full measurements differ from original')
        verify_receipt(folder/'input_probes'/kind/'COMPLETE.json')
        input_checks[kind]=verify_inputs(model,baseline[kind],read(base_root/'measurement/measurements.json'),folder/'input_probes'/kind)
        curves=pd.read_parquet(folder/('curves_'+kind+'.parquet'))
        if len(curves)!=40:raise ValueError('All 40 logical four-arm paths must be accounted')
        for curve in curves.to_dict('records'):
            if not curve['operable']:continue
            if curve['technical_failure']:raise ValueError('Technical failure in registered primary path')
            fp=forward_dir/curve['state_id']/'forward.pkl'
            with fp.open('rb') as h:p=pickle.load(h)
            if abs(curve['delta_eta']-float(p['eta'][0]-baseline[kind]['eta'][0]))>1e-10 or abs(curve['delta_risk730']-float(p['risk730'][0]-baseline[kind]['risk730'][0]))>1e-12:raise AssertionError('Curve not linked to its actual frozen forward')
            if not 0<=curve['actual_fraction']<=curve['q']+1e-15:raise AssertionError('Actual edit area exceeds registered budget')
        for path in (folder/'ledgers'/kind).glob('*/summary.json'):
            r=read(path);v=pd.read_parquet(path.parent/'coordinate_contributions.parquet').delta_eta.sum()
            if not np.isclose(v,r['delta_eta'],atol=1e-10,rtol=1e-10) or abs(r['target_eta']+r['companion_eta']-r['delta_eta'])>1e-9:raise AssertionError('Complete response accounting failed')
    result=dict(passed=True,input=inputs,at=now(),patient_id=pid,raw_forward_checks=checks,unique_physical_roots=checked_roots,max_errors=max_errors,
                all_CT_T_baselines=True,production_forward_used=False,actual_parent_components_independently_rebuilt=True,conditional_inputs=input_checks,compact_state_archives=archive_checks)
    atomic_json(out,result);return result


def statistics(lock,*,root=None,audit_path=None):
    """Reconstruct endpoints and intervals without importing production stats."""
    root=Path(root or WORK/'results/statistics');verify_receipt(root/'COMPLETE.json');ids=lock['cohort']['included_patient_ids'];folds=lock['scope_blueprint']['outer'];foldmap={ids[i]:f['fold'] for f in folds for i in f['test']}
    rng=np.random.RandomState(2026103002);blocks=[]
    for f in range(5):
        ii=np.array([j for j,p in enumerate(ids) if foldmap[p]==f]);blocks.append(ii[rng.randint(0,len(ii),(10000,len(ii)))])
    draws=np.concatenate(blocks,axis=1)
    if not np.array_equal(draws,np.load(root/'patient_bootstrap_indices.npy')):raise AssertionError('Independent patient sampling differs')
    arms=('motif_fixed','motif_next','global_fixed','global_next');thresholds=[('risk730_abs_0.001','delta_risk730',.001),('risk730_abs_0.0005','delta_risk730',.0005),('risk730_abs_0.002','delta_risk730',.002),('eta_abs_0.005','delta_eta',.005)];checks=[]
    for kind in ('CT','T'):
        curves=pd.read_parquet(root/'source_tables'/('curves_'+kind+'.parquet'));paths={k:g.to_dict('records') for k,g in curves.groupby(['patient_id','arm','seed'])};stored=pd.read_parquet(root/'source_tables'/(kind+'_intervals.parquet'))
        for endpoint,field,tau in thresholds:
            values=np.full((len(ids),4),np.nan)
            for i,pid in enumerate(ids):
                for j,arm in enumerate(arms):
                    ee=[]
                    for seed in ((20261015,20261016,20261017) if arm.startswith('motif') else (-1,)):
                        path=paths[pid,arm,seed]
                        if not all(r['operable'] for r in path) or any(r['technical_failure'] for r in path) or (field=='delta_risk730' and not all(r['risk730_supported'] for r in path)):ee.append(np.nan);continue
                        if not all(r[field] is not None and np.isfinite(r[field]) for r in path):ee.append(np.nan);continue
                        hit=[r['actual_fraction'] for r in path if abs(r[field])>=tau];ee.append(1-min(hit)/.025 if hit else 0.)
                    if np.isfinite(ee).all():values[i,j]=np.mean(ee)
            mf,mn,gf,gn=values.T
            contrasts=dict(location_fixed=mf-gf,location_next=mn-gn,recipient_motif=mf-mn,recipient_global=gf-gn,interaction=mf-gf-mn+gn,strategy=mf-gn)
            for name,v in contrasts.items():
                confidence=.975 if kind=='CT' and endpoint=='risk730_abs_0.001' and name.startswith('location_') else .95
                valid=np.isfinite(v);sample=v[draws];n=np.isfinite(sample).sum(1);boot=np.divide(np.nansum(sample,axis=1),n,out=np.full(10000,np.nan),where=n>0);finite=boot[np.isfinite(boot)]
                estimate=float(np.mean(v[valid])) if valid.any() else np.nan;lo,hi=np.quantile(finite,[(1-confidence)/2,1-(1-confidence)/2]) if len(finite) else (np.nan,np.nan)
                row=stored[stored.endpoint.eq(endpoint)&stored.contrast.eq(name)].iloc[0]
                if row.n_patients!=int(valid.sum()) or row.confidence!=confidence or not np.allclose([estimate,lo,hi],np.asarray([row.estimate,row.lower,row.upper],float),atol=1e-12,rtol=1e-10,equal_nan=True):raise AssertionError('Independent effect/interval differs: '+kind+' '+endpoint+' '+name)
                checks.append(dict(kind=kind,endpoint=endpoint,contrast=name,passed=True,n_patients=int(valid.sum())))
    result=dict(passed=True,at=now(),checks=checks,bootstrap_draws=10000,all_primary_and_registered_sensitivity_intervals_verified=True,production_statistics_imported=False)
    atomic_json(audit_path or WORK/'audit/FINAL_STATISTICS_INDEPENDENT.json',result);return result


def run():
    lp=WORK/'locks/ANALYSIS_LOCK.json';lock=read(lp)
    if not lock.get('frozen') or not lock.get('complete_analysis_lock'):raise ValueError('Final locked scope required')
    ids=lock['cohort']['included_patient_ids'];rows={r['patient_id']:r for r in lock['cohort']['selected_slides']};raw=pd.read_csv(WORK/'audit/patient_intake.tsv',sep='\t');clinical=normalized_clinical(raw[raw.patient_id.isin(ids)]).loc[ids]
    registry=read(WORK/'models/MODEL_REGISTRY.json');models={}
    for r in registry['folds']:
        a=r['models_pickle']
        if sha(a['path'])!=a['sha256']:raise ValueError('Formal model artifact changed')
        with Path(a['path']).open('rb') as h:models[r['fold']]=pickle.load(h)
    checks=[];failures=[]
    for f in lock['scope_blueprint']['outer']:
        if f['fold'] not in models:failures.append(dict(fold=f['fold'],error='missing_formal_models'));continue
        for kind,m in models[f['fold']].items():
            if set(m['training_patient_ids'])!={ids[i] for i in f['train']}:raise AssertionError('Outer patient training leakage')
        for i in f['test']:
            pid=ids[i]
            try:
                room();result=patient(models[f['fold']],rows[pid],WORK/'results/patients'/('fold_'+str(f['fold']))/pid,clinical.loc[pid].to_dict(),archive_path=WORK/'results/state_archives'/('fold_'+str(f['fold']))/pid/'ARCHIVE_COMPLETE.json');checks.append(result)
            except Exception as ex:failures.append(dict(patient_id=pid,fold=f['fold'],error=repr(ex)))
            atomic_json(WORK/'audit/FINAL_ACCEPTANCE_PROGRESS.json',dict(at=now(),completed_patients=len(checks),expected_patients=len(ids),failures=failures))
    try:stat=statistics(lock)
    except Exception as ex:stat=dict(passed=False,error=repr(ex));failures.append(dict(task='independent_statistics',error=repr(ex)))
    passed=not failures and len(checks)==len(ids) and stat['passed']
    result=dict(passed=passed,status='complete' if passed else 'incomplete',at=now(),full_experiment_completed=passed,all_patient_C6_passed=passed,
                included_patients=len(ids),accepted_patients=len(checks),failures=failures,analysis_lock=artifact(lp),formal_outer_models=len(models),
                independent_forward_checks=sum(len(r['raw_forward_checks']) for r in checks),independent_statistics=stat,
                scientific_advantage_required=False,manuscript_modified=False,
                endpoint='provided GDC-field-derived all-cause survival from initial pathologic diagnosis',clinical_semantics_fully_confirmed=False,
                clinical_limitations=read(WORK/'audit/CLINICAL_DEFINITION_EVIDENCE.json')['limitations'],fully_adjudicated_clinical_dataset_claimed=False,
                validator=artifact(__file__),independent_forward=artifact(Path(__file__).with_name('independent_forward.py')))
    atomic_json(WORK/'audit/FINAL_INDEPENDENT_ACCEPTANCE.json',result);return result
