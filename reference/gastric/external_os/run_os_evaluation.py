"""Y4: original predictions only; CT and OS admission are independent."""
from os_metrics import *
MODELS=['CT/CLOSURE_FULL111/slot25','CT/EXT16/slot25','T/CLOSURE_FULL111/slot25','T/EXT16/slot25']
METRICS=['Uno_C730','Brier730','Harrell_C','KM_risk730','mean_predicted_risk','calibration_difference']
def main():
    admission=read(RUN/'BRANCH_ADMISSION.json');gate=admission['OS'];mapping={r['patient_id']:r for r in rows(RUN/'CLINICAL_MAPPING_VALIDATED.tsv')};ids=read(SOURCE/'locks/EXTERNAL_ANALYSIS_LOCK.json')['original_patient_ids']
    original=rows(EXT/'results/ORIGINAL_MODEL_PREDICTIONS.tsv')+rows(RUN/'ORIGINAL_PREDICTIONS_CT.tsv');pred={(r['patient_id'],r['model_identity']):r for r in original if str(r.get('status','complete')) not in ['pending_source_semantics','technical_failure_NA'] and r.get('risk730') not in [None,'','NA']}
    cohort=[];metrics=[];cal=[];support=[];paired=[];legal={};cache={};binlocks={}
    for model in MODELS:
        keep=[]
        for pid in ids:
            semantic=gate['status']=='admitted' and pid in gate['patients_admitted'];available=(pid,model) in pred
            reason='included' if semantic and available else 'pending_OS_source_semantics' if not semantic else 'CT_mapping_or_prediction_unavailable'
            cohort.append(dict(patient_id=pid,model_identity=model,source_row=mapping[pid]['source_row'],OS_semantics_admitted=semantic,original_prediction_available=available,included=semantic and available,reason=reason,raw_time=mapping[pid].get('raw_time'),time_days=mapping[pid].get('time_days') if semantic else None,event=mapping[pid].get('event') if semantic else None,origin=mapping[pid].get('origin') if semantic else None,censoring_rule=mapping[pid].get('censoring_rule') if semantic else None,mapping_version=mapping[pid].get('mapping_version')))
            if semantic and available:keep.append(pid)
        legal[model]=tuple(sorted(keep))
        if not keep:
            status='pending_OS_source_semantics' if gate['status']!='admitted' else 'NA_no_legal_original_predictions'
            metrics += [dict(model_identity=model,metric=m,n=0,events=None,tau=730 if m!='Harrell_C' else None,value=None,lower=None,upper=None,status=status,confidence=.95,bootstrap_replicates=10000,seed=2026102601,Harrell_scope='unconfirmed_not_assumed_full_followup') for m in METRICS]
            cal.append(dict(model_identity=model,group=None,n=0,status=status,mean_predicted_risk=None,KM_risk730=None,lower=None,upper=None));support.append(dict(model_identity=model,n=0,events=None,at_risk730=None,G730=None,status=status));continue
        # Quantile groups are locked before any outcome association is evaluated.
        risk=np.array([float(pred[pid,model]['risk730']) for pid in keep]);cuts,labels=bins(risk)
        binlocks[model]=dict(patient_ids=keep,quantile_boundaries=cuts,groups=labels,risk_sha256=ah(risk),source='original_risk_only_before_OS_association',ties_preserved=True)
    js(RUN/'locks/OS_CALIBRATION_BIN_LOCK.json',dict(at=now(),mapping_lock_sha256=sha(RUN/'locks/MAPPING_LOCK.json'),models=binlocks,OS_pending=gate['status']!='admitted'))
    def estimate(model,patients):
        key=(model,tuple(patients))
        if key in cache:return cache[key]
        t=np.array([float(mapping[p]['time_days']) for p in patients]);e=np.array([int(mapping[p]['event']) for p in patients]);assert np.isin(e,[0,1]).all()
        r=np.array([float(pred[p,model]['risk730']) for p in patients]);s=np.array([np.asarray(json.loads(pred[p,model]['survival']),float).ravel()[-1] for p in patients]);eta=np.array([float(pred[p,model]['eta']) for p in patients]);assert np.max(abs(s-(1-r)))<=1e-15
        result=bootstrap(t,e,r,patients,survival730=s);result['eta_check']=evaluate(prepare(t,e,eta),survival730=s);result['reference']=independent_library_comparison(t,e,r)
        for measurement,ref in result['reference'].items():
            value=result['point'][measurement]
            if np.isfinite(value) and ref['status']=='estimated':assert abs(value-ref['value'])<=1e-12
        tag=hashlib.sha256((model+'|'+repr(tuple(patients))).encode()).hexdigest()[:20];np.savez_compressed(RUN/'datasets'/('OS_BOOTSTRAP_'+tag+'.npz'),patient_ids=result['patient_ids'],indices=result['indices'],draws=result['draws'],metric_names=result['metric_names'],calibration_draws=result['calibration_draws'])
        cache[key]=result;return result
    for model,patients in legal.items():
        if not patients:continue
        v=estimate(model,patients);point=v['point']
        for row in v['estimates']:metrics.append(dict(row,model_identity=model,n=point['n'],events=point['events'],tau=730 if row['metric']!='Harrell_C' else None,Harrell_scope=gate['followup_scope'],risk_sorting='risk730',eta_sorting_Uno_check=v['eta_check']['Uno_C730']))
        cal += [dict(row,model_identity=model,status='estimated' if np.isfinite(row['KM_risk730']) else 'NA_group_support') for row in v['calibration']]
        support.append(dict(point,model_identity=model,status='support_audited',weight_truncation_applied=False))
        js(RUN/'results'/('OS_REFERENCE_'+model.replace('/','_')+'.json'),v['reference'])
    for a,b in itertools.combinations(MODELS,2):
        common=tuple(sorted(set(legal[a])&set(legal[b])));base=dict(model_a=a,model_b=b,n_common=len(common),patient_ids=json.dumps(common),same_original_patients=True)
        if not common:
            paired.append(dict(base,status='pending_OS_source_semantics' if gate['status']!='admitted' else 'NA_no_common_legal_patients',metric=None,difference=None,lower=None,upper=None));continue
        aa=estimate(a,common);bb=estimate(b,common);assert np.array_equal(aa['indices'],bb['indices'])
        for j,name in enumerate(aa['metric_names']):
            dif=aa['draws'][:,j]-bb['draws'][:,j];ok=np.isfinite(dif);ci=np.quantile(dif[ok],[.025,.975]) if ok.any() else [np.nan,np.nan]
            paired.append(dict(base,metric=name,difference=aa['point'][name]-bb['point'][name],lower=float(ci[0]),upper=float(ci[1]),confidence=.95,defined_replicates=int(ok.sum()),undefined_replicates=int((~ok).sum()),status='descriptive_paired_same_cohort',models_not_relabelled_by_performance=True))
    table(RUN/'OS_COHORT_FLOW.tsv',cohort);table(RUN/'OS_METRICS.tsv',metrics);table(RUN/'OS_CALIBRATION.tsv',cal);table(RUN/'OS_CENSOR_SUPPORT.tsv',support);table(RUN/'OS_PAIRWISE_COMMON_PATIENTS.tsv',paired)
    stage('Y4','OS_original_prediction_evaluation_complete' if gate['status']=='admitted' else 'OS_pending_source_semantics_statistical_implementation_validated',OS_gate=gate['status'],models=4,original_patient_pool=300,metrics_computed=sum(np.isfinite(float(r['value'])) for r in metrics if r.get('value') not in [None,'','NA']),new_model_forwards=0,new_edited_states=0,external_censoring_KM=True)
if __name__=='__main__':main()
