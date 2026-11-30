"""Patient-equal paired inference, conditional on the saved outer fits."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd
from common import read,write,tsv,sha,now,log
from endpoints import path_endpoint,bootstrap_indices,paired_estimate
from scopes import load

def patient_directories(c,lock):
    root=Path(c['output_root'])/'perturbations'/lock['shared_implementation_code_sha256'][:16]
    return [(fold,patient,root/f"fold_{fold['fold']}"/patient) for fold in lock['outer_folds'] for patient in fold['test_ids']]

def survival_performance(c,lock):
    from sksurv.metrics import concordance_index_ipcw,concordance_index_censored,brier_score
    from sksurv.nonparametric import CensoringDistributionEstimator
    from algorithms.model_primitives import calibration
    from modeling import survival_y
    root=Path(c['work_root']);table=pd.read_csv(root/'audit/PATIENTS_FINAL.tsv',sep='\t').set_index('patient_id',drop=False)
    predictions=pd.read_csv(root/'results/OOF_PREDICTIONS.tsv',sep='\t');results=[]
    for fold in lock['outer_folds']:
        train=survival_y(table.loc[fold['training_ids']]);valid=survival_y(table.loc[fold['test_ids']])
        for kind in ['CT','T']:
            pp=predictions[(predictions.fold==fold['fold'])&(predictions.model==kind)].set_index('patient_id').loc[fold['test_ids']]
            record=dict(fold=fold['fold'],model=kind,n_train=len(train),n_test=len(valid),test_events=int(valid['event'].sum()),
                n_risk730_valid=int(np.isfinite(pp.risk730).sum()),risk_calibration_applied=False)
            for name,fn in [('Harrell_C',lambda:concordance_index_censored(valid['event'],valid['time'],pp.eta.to_numpy())[0]),
                            ('C730',lambda:concordance_index_ipcw(train,valid,pp.risk730.to_numpy(),tau=730.)[0]),
                            ('Brier730',lambda:brier_score(train,valid,1-pp.risk730.to_numpy(),np.array([730.]))[1][0])]:
                try:record[name]=float(fn());record[name+'_status']='available'
                except Exception as e:record[name]=None;record[name+'_status']=repr(e)
            try:
                cens=CensoringDistributionEstimator().fit(train);event=valid['event']&(valid['time']<=730);control=valid['time']>730;weight=np.zeros(len(valid))
                weight[event]=1/cens.predict_proba(valid['time'][event]);weight[control]=1/cens.predict_proba([730.])[0]
                if not np.isfinite(weight).all() or not np.isfinite(pp.risk730).all() or not weight.sum():raise RuntimeError('calibration_support_unavailable')
                record.update(calibration(pp.risk730.to_numpy(),valid,weight));record['calibration_n_effective']=int((weight>0).sum())
            except Exception as e:record.update(calibration_status=repr(e),calibration_intercept=None,calibration_slope=None,calibration_n_effective=0)
            results.append(record)
    tsv(root/'results/SURVIVAL_PERFORMANCE_BY_FOLD.tsv',results);return results

def area_endpoints(paths):
    records=[]
    thresholds=[('risk730',.001,'primary'),('risk730',.0005,'sensitivity'),('risk730',.002,'sensitivity'),('eta',.005,'sensitivity')]
    for (pid,fold,kind,location,recipient,seed),frame in paths.groupby(['patient_id','fold','model','location','recipient','seed'],dropna=False):
        points=frame.replace({np.nan:None}).to_dict('records')
        for field,threshold,label in thresholds:
            endpoint=path_endpoint(points,'delta_'+field,threshold)
            records.append(dict(patient_id=pid,fold=int(fold),model=kind,location=location,recipient=recipient,seed=int(seed),field=field,threshold=threshold,endpoint_role=label,**endpoint))
    seed_table=pd.DataFrame(records);patient_rows=[]
    for key,group in seed_table.groupby(['patient_id','fold','model','field','threshold','endpoint_role']):
        pid,fold,kind,field,threshold,label=key
        record=dict(patient_id=pid,fold=fold,model=kind,field=field,threshold=threshold,endpoint_role=label)
        maps={}
        for location in ['motif','global']:
            for recipient in ['fixed','next']:
                frame=group[(group.location==location)&(group.recipient==recipient)].set_index('seed');prefix=location+'_'+recipient;maps[prefix]=frame
                complete=len(frame)==3 and frame.efficiency.notna().all()
                record[prefix+'_E']=float(frame.efficiency.mean()) if complete else np.nan
                record[prefix+'_attainment']=float(frame.attained.astype(float).mean()) if complete else np.nan
                record[prefix+'_status']='complete' if complete else '|'.join(sorted(set(frame.status)))
        for recipient in ['fixed','next']:
            m=maps['motif_'+recipient];g=maps['global_'+recipient];record[recipient+'_E_difference']=record['motif_'+recipient+'_E']-record['global_'+recipient+'_E']
            record[recipient+'_attainment_difference']=record['motif_'+recipient+'_attainment']-record['global_'+recipient+'_attainment']
            complete=len(m)==len(g)==3 and m.efficiency.notna().all() and g.efficiency.notna().all()
            both=(m.attained.fillna(False).astype(bool)&g.attained.fillna(False).astype(bool)) if complete else pd.Series(False,index=m.index)
            record[recipient+'_both_attaining_paths']=int(both.sum());record[recipient+'_conditional_area_difference']=float((m.loc[both,'a_star']-g.loc[both,'a_star']).mean()) if both.any() else np.nan
        record['interaction_E']=record['fixed_E_difference']-record['next_E_difference'];patient_rows.append(record)
    return seed_table,pd.DataFrame(patient_rows)

def independent_bootstrap(values,indices,confidence):
    # Independent count-matrix implementation; no fancy-index sample averaging.
    x=np.asarray(values,float);valid=np.isfinite(x);W=np.zeros((len(indices),len(x)),np.int32)
    for i,row in enumerate(indices):W[i]=np.bincount(row,minlength=len(x))
    num=W@np.where(valid,x,0.);den=W@valid.astype(float);draws=np.divide(num,den,out=np.full(len(W),np.nan),where=den>0)
    finite=draws[np.isfinite(draws)];alpha=(1-confidence)/2
    return np.quantile(finite,[alpha,1-alpha]) if len(finite) else np.array([np.nan,np.nan])

def match_balance(c,lock):
    from matching import COVARIATES
    root=Path(c['work_root']);records=[]
    for fold,pid,directory in patient_directories(c,lock):
        plan=read(directory/'PLAN.json')
        if not plan['controls']['L_supported']:continue
        metadata=read(directory/'MATCH_COVARIATES.json');byid={r['edge_id']:r for r in metadata['rows']};sd=np.asarray(metadata['scale']['sd'],float);seeds=[]
        for arm in plan['controls']['arms']:
            if arm['method']!='L-edge':continue
            delta=[];targets=[];controls=[]
            for q in arm['queries'][2:]:
                if not q.get('state_id'):continue
                a=np.array(byid[q['target_edge_id']]['values'],float);b=np.array(byid[q['edge_id']]['values'],float)
                d=np.divide(a-b,sd,out=np.zeros(49),where=sd>0);delta.append(d);targets.append(a);controls.append(b)
            if delta:seeds.append((np.mean(delta,0),np.mean(targets,0),np.mean(controls,0)))
        if not seeds:continue
        d,a,b=np.mean(np.array(seeds),axis=0)
        for j,name in enumerate(COVARIATES):records.append(dict(patient_id=pid,fold=fold['fold'],covariate=name,paired_standardized_difference=d[j],target_mean=a[j],control_mean=b[j],state_coordinate_scope='fold_specific' if j>=9 else 'common_geometry'))
    table=pd.DataFrame(records)
    table.to_parquet(root/'results/MATCH_BALANCE_PATIENTS.parquet',index=False)
    summaries=[]
    if len(table):
        for (fold,name),group in table.groupby(['fold','covariate']):
            var=(group.target_mean.var(ddof=0)+group.control_mean.var(ddof=0))/2
            smd=(group.target_mean.mean()-group.control_mean.mean())/np.sqrt(var) if var>0 else 0. if np.array_equal(group.target_mean,group.control_mean) else np.nan
            value=float(group.paired_standardized_difference.mean());summaries.append(dict(fold=fold,covariate=name,n_patients=len(group),patient_equal_paired_standardized_difference=value,
                descriptive_abs_point2_balance=abs(value)<=.2,secondary_pooled_marginal_SMD=smd))
    tsv(root/'results/MATCH_BALANCE_BY_FOLD.tsv',summaries,fields=['fold','covariate','n_patients','patient_equal_paired_standardized_difference','descriptive_abs_point2_balance','secondary_pooled_marginal_SMD'])
    return dict(patients=len(set(r['patient_id'] for r in records)),state_coordinates_never_pooled_across_folds=True,
        max_abs_fold_coordinate_SMD=max((abs(r['patient_equal_paired_standardized_difference']) for r in summaries),default=None))

def run(c):
    root=Path(c['work_root']);assert read(root/'audit/PERTURBATIONS_COMPLETE.json')['passed'];lock=read(root/'locks/ANALYSIS_LOCK.json');ids=lock['included_patient_ids']
    fold_by_patient={p:f['fold'] for f in lock['outer_folds'] for p in f['test_ids']};folds=np.array([fold_by_patient[p] for p in ids])
    inference=c['protocol']['inference'];indices=bootstrap_indices(folds,inference['bootstrap'],inference['seed']);np.savez_compressed(root/'results/BOOTSTRAP_INDICES.npz',patient_ids=np.array(ids),folds=folds,indices=indices)
    paths=[];ident=[];same=[];coverage=[];MC={};balance=[];conditional=[]
    for fold,pid,directory in patient_directories(c,lock):
        p=read(directory/'PLAN.json');receipt=read(directory/'COMPLETE.json');assert receipt['passed'];paths.append(pd.read_parquet(directory/'AREA_PATHS.parquet'))
        coverage.append(dict(patient_id=pid,fold=fold['fold'],source_state=p.get('source_state'),recipient_state=p.get('recipient_state'),
            training_candidate=p['candidate'] is not None,motif_operable=p['eligible'],status=p['status'],source_pixels=p.get('source_pixels'),target_parents=p.get('target_parents'),
            L_supported=p['controls']['L_supported'],same_instance_available=p['same_instance']['status']=='available',noise_available=receipt['noise_available']))
        if receipt['noise_available']:
            ident.append(pd.read_parquet(directory/'IDENTIFICATION_PATIENT_SEEDS.parquet'));designs=read(directory/'IDENTIFICATION_DESIGNS.json')['designs']
            with np.load(directory/'NOISE_ARRAYS.npz') as a:
                reps=a['replicate_metrics'];sigmas=a['sigmas']
                for method in ['M-ID','W-ID','R-edge','L-edge']:
                    take=[i for i,d in enumerate(designs) if d['method']==method and d['prefix']==5]
                    if take:MC[(pid,method)]=reps[take].mean(0)
        si=read(directory/'SAME_INSTANCE.json')
        if si['status']=='available':
            for kind,r in si['models'].items():same.append(dict(patient_id=pid,fold=fold['fold'],model=kind,Q_eta=r['Q_eta'],**r['components']))
        probe=read(directory/'CONDITIONAL_PLAN.json');response=pd.read_parquet(directory/'CONDITIONAL_RESPONSES.parquet')
        indexed={(r.model,r.state_id):r._asdict() for r in response.itertuples(index=False)} if len(response) else {}
        from discovery import context_type
        for alias in probe['aliases']:
            is_primary=p['candidate'] is not None and tuple(alias['composition'])==tuple(p['candidate']['composition'])
            half=alias.get('q')==.5 or '1/2' in alias.get('requested_qs',[]) or alias.get('exact_primary_half',False)
            if alias.get('K'):half=half or alias.get('k')==(int(alias['K'])+1)//2
            for kind in ['CT','T']:
                item=dict(patient_id=pid,fold=fold['fold'],model=kind,**alias);item.update(indexed.get((kind,alias.get('state_id')),{}));item['primary_family']=is_primary;item['requested_half']=half
                item['composition']='.'.join(map(str,alias['composition']))
                if is_primary:
                    for role in ['donor','recipient']:
                        item[role+'_context']=context_type(alias[role],p['source_state'],p['recipient_state']) if role in alias else 'all_registered'
                else:item['donor_context']=item['recipient_context']='fold_specific_family'
                conditional.append(item)
    paths=pd.concat(paths,ignore_index=True);seed_table,patient_table=area_endpoints(paths)
    paths.to_parquet(root/'results/AREA_PATHS.parquet',index=False);seed_table.to_parquet(root/'results/AREA_ENDPOINTS_BY_SEED.parquet',index=False);patient_table.to_parquet(root/'results/AREA_ENDPOINTS_BY_PATIENT.parquet',index=False)
    tsv(root/'results/COVERAGE.tsv',coverage);tolerance=0.;ci=[];vectors=[];fold_results=[]
    def infer(values,meta,confidence):
        nonlocal tolerance
        series=pd.Series(values).reindex(ids);vector=series.to_numpy(float);estimate=paired_estimate(vector,indices,confidence)
        independent=independent_bootstrap(vector,indices,confidence)
        if estimate['lower'] is not None:
            error=float(np.max(abs(independent-np.array([estimate['lower'],estimate['upper']]))));tolerance=max(tolerance,error);assert error<1e-10
        row=dict(**meta,**estimate);ci.append(row);vectors.append(dict(**meta,confidence=confidence,values=vector))
        for fold in sorted(set(folds)):
            v=vector[folds==fold];finite=v[np.isfinite(v)];fold_results.append(dict(**meta,confidence=confidence,fold=int(fold),estimate=float(finite.mean()) if len(finite) else None,n_patients=len(finite)))
    for (kind,field,threshold,label),group in patient_table.groupby(['model','field','threshold','endpoint_role']):
        frame=group.set_index('patient_id');primary=kind=='CT' and field=='risk730' and threshold==.001
        for recipient in ['fixed','next']:
            meta=dict(task='area',model=kind,field=field,threshold=threshold,contrast=recipient+'_motif_minus_global',metric='E_difference',role='primary' if primary else 'sensitivity')
            for confidence in ([.975,.9875] if primary else [.95]):infer(frame[recipient+'_E_difference'],meta,confidence)
            for metric in ['attainment_difference','conditional_area_difference']:
                infer(frame[recipient+'_'+metric],dict(meta,metric=metric,role='secondary'),.95)
        infer(frame['interaction_E'],dict(task='area',model=kind,field=field,threshold=threshold,contrast='fixed_minus_next_location_contrast',metric='interaction_E',role='descriptive'),.95)
    if ident:
        detail=pd.concat(ident,ignore_index=True);detail.to_parquet(root/'results/IDENTIFICATION_BY_PATIENT_SEED.parquet',index=False)
        # Method seeds are averaged within each patient; fifteen rules already
        # have equal-family weighting inside each saved patient/seed result.
        numeric=['accuracy','determined_coverage','false_structure_claim_rate','coefficient_mse','coefficient_CI_coverage','uncertain_fraction','nonidentifiable_fraction']
        patient_id=detail.groupby(['patient_id','method','prefix','sigma','factor'],as_index=False)[numeric].mean()
        all_factors=patient_id.groupby(['patient_id','method','prefix','sigma'],as_index=False)[numeric].mean();all_factors['factor']='ALL';all_factors['false_structure_claim_rate']=np.nan
        patient_id=pd.concat([patient_id,all_factors],ignore_index=True);patient_id.to_parquet(root/'results/IDENTIFICATION_BY_PATIENT.parquet',index=False)
        for sigma in sorted(patient_id.sigma.unique()):
            for factor in ['ALL','A','L','T']:
                frame=patient_id[(patient_id.prefix==5)&(patient_id.sigma==sigma)&(patient_id.factor==factor)]
                for metric in ['accuracy','determined_coverage']+(['false_structure_claim_rate'] if factor=='T' else []):
                    pivot=frame.pivot(index='patient_id',columns='method',values=metric)
                    for control in ['W-ID','R-edge','L-edge']:
                        if control in pivot and 'M-ID' in pivot:
                            infer(pivot['M-ID']-pivot[control],dict(task='identification',factor=factor,sigma=float(sigma),contrast='M-ID_minus_'+control,metric=metric,role='secondary'),.95)
        positive=patient_id[(patient_id.prefix==5)&(patient_id.sigma>0)];integrated=[]
        for key,group in positive.groupby(['patient_id','method','factor']):
            group=group.sort_values('sigma');x=np.log10(group.sigma.to_numpy());row=dict(zip(['patient_id','method','factor'],key))
            for metric in numeric:row[metric]=float(np.trapezoid(group[metric],x)/(x[-1]-x[0]))
            integrated.append(row)
        integrated=pd.DataFrame(integrated);integrated.to_parquet(root/'results/NOISE_LOG_SIGMA_INTEGRATED.parquet',index=False)
        for factor in ['ALL','A','L','T']:
            frame=integrated[integrated.factor==factor]
            for metric in ['accuracy','determined_coverage']+(['false_structure_claim_rate'] if factor=='T' else []):
                pivot=frame.pivot(index='patient_id',columns='method',values=metric)
                for control in ['W-ID','R-edge','L-edge']:
                    if control in pivot and 'M-ID' in pivot:infer(pivot['M-ID']-pivot[control],dict(task='noise_integrated',factor=factor,contrast='M-ID_minus_'+control,metric=metric,role='secondary'),.95)
        mcrows=[]
        for control in ['W-ID','R-edge','L-edge']:
            eligible=[p for p in ids if (p,'M-ID') in MC and (p,control) in MC]
            if not eligible:continue
            difference=np.array([MC[(p,'M-ID')]-MC[(p,control)] for p in eligible]).mean(0)
            for si,sigma in enumerate(sigmas):
                for mi,metric in enumerate(['all_factor_accuracy','T_accuracy','T_determined_coverage','T_false_structure_claim_rate','T_uncertain','T_nonidentifiable']):
                    mcrows.append(dict(contrast='M-ID_minus_'+control,sigma=float(sigma),metric=metric,n_patients=len(eligible),estimate=float(difference[si,mi].mean()),MC_standard_error=float(difference[si,mi].std(ddof=1)/np.sqrt(difference.shape[-1]))))
        tsv(root/'results/NOISE_MONTE_CARLO_ERROR.tsv',mcrows)
    same=pd.DataFrame(same);same.to_parquet(root/'results/SAME_INSTANCE_PATIENTS.parquet',index=False)
    if len(same):
        for kind,group in same.groupby('model'):
            for metric in ['Q_eta','target_amount','target_allocation','other_AP_and_compositions','coarse_global','coarse_local_and_flags']:
                if metric in group:infer(group.set_index('patient_id')[metric],dict(task='same_instance',model=kind,contrast='00_minus10_minus01_plus11',metric=metric,role='secondary'),.95)
    conditional=pd.DataFrame(conditional);conditional.to_parquet(root/'results/CONDITIONAL_PATIENT_RESPONSES.parquet',index=False)
    if len(conditional) and 'delta_eta' in conditional:
        primary=conditional[conditional.primary_family&conditional.requested_half&conditional.delta_eta.notna()]
        for key,group in primary.groupby(['model','operation','donor_context','recipient_context'],dropna=False):
            if key[1]=='square':continue
            for subset in ['all_valid','within_training_marginal_ranges']:
                selected=group if subset=='all_valid' else group[group.within_training_marginal_ranges.fillna(False).astype(bool)]
                # Any coincident logical labels are resolved within each patient.
                values=selected.groupby('patient_id').delta_eta.mean()
                infer(values,dict(task='conditional_probe',model=key[0],operation=key[1],contrast=str(key[2])+'_to_'+str(key[3]),metric='delta_eta',
                    subset=subset,requested_dose=.5,role='descriptive'),.95)
    performance=survival_performance(c,lock);balance_summary=match_balance(c,lock);tsv(root/'results/CONFIDENCE_INTERVALS.tsv',ci);tsv(root/'results/FOLD_DIRECTIONS.tsv',fold_results)
    write(root/'results/CI_PATIENT_VECTORS.json',dict(patient_ids=ids,vectors=vectors));write(root/'audit/STATISTICS_COMPLETE.json',dict(at=now(),passed=True,n_patients=len(ids),
        bootstrap_replicates=len(indices),common_indices=True,fold_stratified=True,independent_statistical_max_error=tolerance,
        confidence_intervals=len(ci),conditional_on_saved_outer_models=True,cohort_pooling=False,patient_equal=True,
        number_operable=sum(r['motif_operable'] for r in coverage),number_L_supported=sum(r['L_supported'] for r in coverage),
        number_same_instance=sum(r['same_instance_available'] for r in coverage),performance=performance,matching_balance=balance_summary))
    log('STATISTICS_COMPLETE',patients=len(ids),intervals=len(ci),independent_max_error=tolerance)
