"""Patient-equal census, explicit zeros and pre-existing anchor transfers."""
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c, runner

def distribution(values):
    values=np.asarray(values,dtype=float)
    valid=values[np.isfinite(values)]
    if not len(valid):return {'n':0,'missing':len(values),'zero':0,'mean':None,'p10':None,'median':None,'p90':None,'min':None,'max':None}
    return {'n':len(valid),'missing':len(values)-len(valid),'zero':int((valid==0).sum()),'mean':float(valid.mean()),'p10':float(np.quantile(valid,.1)),'median':float(np.median(valid)),'p90':float(np.quantile(valid,.9)),'min':float(valid.min()),'max':float(valid.max())}

def concentration(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():return {'max_patient_share':None,'HHI':None,'top5_patient_share':None}
    total=values.sum()
    if total==0:return {'max_patient_share':None,'HHI':None,'top5_patient_share':None}
    share=values/total
    return {'max_patient_share':float(share.max()),'HHI':float(np.square(share).sum()),'top5_patient_share':float(np.sort(share)[-5:].sum())}

def census():
    tasks=runner.tasks()
    rows=[];states=[];pairs=[];ledger=[]
    for task in tasks.to_dict('records'):
        out=runner.latest(task['task_id'])
        ledger.append({**task,'status':'complete' if out else 'missing','output_dir':str(out) if out else ''})
        if not out:
            rows.append({**task,'status':'missing'})
            for state in range(20):states.append({**task,'status':'missing','state_id':state})
            for a in range(20):
                for b in range(a+1,20):pairs.append({**task,'status':'missing','state_a':a,'state_b':b})
            continue
        d=c.load_json(out/'geometry/measurability_summary.json')
        source=d.pop('boundary_source_counts',{})
        rows.append({**task,**d,**{'source_'+k:v for k,v in source.items()},'status':'complete','output_dir':str(out)})
        for file,store in [('state_areas.tsv',states),('state_pair_areas.tsv',pairs)]:
            df=pd.read_csv(out/'geometry'/file,sep='\t')
            for record in df.to_dict('records'):store.append({**task,'status':'complete',**record})
    c.write_tsv(c.MANIFEST/'final_task_ledger.tsv',ledger)
    frame=pd.DataFrame(rows)
    source_columns=[col for col in frame if col.startswith('source_')]
    if source_columns:
        complete=frame.status.eq('complete')
        frame.loc[complete,source_columns]=frame.loc[complete,source_columns].fillna(0)
    sf,pf=pd.DataFrame(states),pd.DataFrame(pairs)
    c.write_tsv(c.RESULT/'all_task_measurability.tsv',frame)
    summaries={}
    stats=[]
    baseline=frame[frame.kind.eq('baseline')]
    for role,n in [('training',356),('old_reference',6)]:
        cohort=baseline[baseline.role.eq(role)].copy()
        assert len(cohort)==n
        assert cohort.patient_id.nunique()==n
        # Original cohort is one WSI per patient. Thus WSI rows equal the exact
        # within-patient area sums, and patient rates receive equal weight.
        derived={}
        for col in list(cohort.columns):
            if col.endswith('_area_um2'):derived[col[:-9]+'_area_mm2']=cohort[col]/1e6
            if col.startswith('source_') and col.endswith('_pixels'):
                derived[col[:-7]+'_fraction']=cohort[col]/cohort.pixel_count
                derived[col[:-7]+'_area_mm2']=cohort[col]/4e6
                if 'outer_other' in col:
                    derived[col[:-7]+'_fraction_of_outer_other']=cohort[col]/cohort.exclusion_outer_other_pixels.replace(0,np.nan)
        cohort=pd.concat([cohort,pd.DataFrame(derived,index=cohort.index)],axis=1)
        c.write_tsv(c.RESULT/f'{role}_patient_measurability.tsv',cohort)
        metrics=['area_mm2','core_coverage']+[v for v in cohort.columns if v.endswith('_fraction') or v.endswith('_area_mm2') or v.endswith('_fraction_of_outer_other')]
        metrics=list(dict.fromkeys(metrics))
        ds={metric:distribution(cohort[metric]) for metric in metrics if metric in cohort}
        total=cohort.pixel_count.sum(min_count=n)
        area_weighted={col:cohort[col].sum(min_count=n)/total for col in cohort if col.endswith('_pixels') and not col.startswith('old_')}
        summaries[role]={'patients':n,'complete':int(cohort.status.eq('complete').sum()),'patient_equal':ds,'pooled_area_weighted':area_weighted,'total_area_mm2':cohort.area_mm2.sum(min_count=n)}
        c.write_tsv(c.RESULT/f'{role}_support_upper_bound.tsv',cohort[[k for k in cohort if k in ['patient_id','wsi_id','status','pixel_count','area_mm2','interior_pixels','interior_fraction'] or k.startswith(('support_clearance_upper','support_limit','interior_gap'))]])
        c.write_tsv(c.RESULT/f'{role}_multi_sources.tsv',cohort[[k for k in cohort if k in ['patient_id','wsi_id','status','pixel_count','area_mm2'] or k.startswith(('exclusion_multi','multi_','different_pairs'))]])
        c.write_tsv(c.RESULT/f'{role}_boundary_sources.tsv',cohort[[k for k in cohort if k in ['patient_id','wsi_id','status','pixel_count','area_mm2'] or k.startswith('source_')]])
        for source,keys,value_cols,label in [(sf,['state_id'],['tissue_pixels','interior_pixels','support_clearance_upper_pixels'],'state'),(pf,['state_a','state_b'],['interface_pixels'],'state_pair')]:
            part=source[source.kind.eq('baseline') & source.role.eq(role)].copy()
            part=part.merge(cohort[['patient_id','pixel_count']],on='patient_id',validate='many_to_one')
            for col in value_cols:
                part[col.replace('_pixels','_fraction_of_patient_support')]=part[col]/part.pixel_count
            c.write_tsv(c.RESULT/f'{role}_patient_{label}_areas.tsv',part)
            ag=[]
            for ident,group in part.groupby(keys,sort=True):
                ident=(ident,) if not isinstance(ident,tuple) else ident
                base={**dict(zip(keys,ident)),'patients_denominator':n,'complete':int(group.status.eq('complete').sum())}
                for col in value_cols:
                    values=group[col]
                    prefix=col.removesuffix('_pixels')
                    base[prefix+'_nonzero_patients']=int((values>0).sum())
                    base[prefix+'_zero_patients']=int(values.eq(0).sum())
                    base[prefix+'_missing_patients']=int(values.isna().sum())
                    base[prefix+'_total_area_mm2']=values.sum(min_count=n)/4e6
                    for key,val in distribution(values/4e6).items():base[prefix+'_area_mm2_'+key]=val
                    for key,val in distribution(group[col.replace('_pixels','_fraction_of_patient_support')]).items():base[prefix+'_patient_support_fraction_'+key]=val
                    for key,val in concentration(values).items():base[prefix+'_'+key]=val
                    for key,val in concentration(group[col.replace('_pixels','_fraction_of_patient_support')]).items():base[prefix+'_patient_balanced_'+key]=val
                ag.append(base)
            ag=pd.DataFrame(ag);c.write_tsv(c.RESULT/f'{role}_{label}_summary.tsv',ag)
            stats.append({'role':role,'kind':label,'combinations':len(ag)})
        # Descriptive necessary support bound only: nonzero tissue role area is
        # not motif Q, and does not imply sufficient cells or outcome power.
        si=sf[sf.kind.eq('baseline') & sf.role.eq(role)].pivot(index='patient_id',columns='state_id',values='interior_pixels')
        pi=pf[pf.kind.eq('baseline') & pf.role.eq(role)].pivot(index='patient_id',columns=['state_a','state_b'],values='interface_pixels')
        joint=[]
        for state in range(20):
            for a in range(20):
                for b in range(a+1,20):
                    known=si[state].notna() & pi[(a,b)].notna()
                    joint.append({'interior_state':state,'interface_state_a':a,'interface_state_b':b,'patients_denominator':n,'known_patients':int(known.sum()),'nonzero_both_patients':int(((si[state]>0)&(pi[(a,b)]>0)&known).sum()),'cell_motif_Q_measured':False})
        c.write_tsv(c.RESULT/f'{role}_nonzero_area_joint_support.tsv',joint)
    panel=[]
    manifest=pd.read_csv(c.MANIFEST/'cohort_362.tsv',sep='\t')
    for row in baseline[baseline.wsi_id.isin(manifest[manifest.original_fixed_six].wsi_id)].to_dict('records'):
        comp=baseline[baseline.role.eq(row['role'])]
        for metric in ['interior_fraction','support_clearance_upper_fraction','interface_fraction','core_coverage','exclusion_multi_fraction','exclusion_outer_other_fraction','multi_same_region_pair_fraction']:
            v=row.get(metric,np.nan);values=comp[metric].dropna().to_numpy(float)
            panel.append({'patient_id':row['patient_id'],'wsi_id':row['wsi_id'],'role':row['role'],'metric':metric,'value':v,'comparison_n':len(comp),'available_n':len(values),'strictly_lower':int((values<v).sum()) if np.isfinite(v) else None,'equal':int((values==v).sum()) if np.isfinite(v) else None,'midrank_percentile':float(100*((values<v).sum()+.5*(values==v).sum())/len(values)) if len(values) and np.isfinite(v) else None,'random_sample':False})
    c.write_tsv(c.RESULT/'original_panel_distribution_positions.tsv',panel)
    # Six panel baseline + existing12local + existing18shift, old-reference role
    # remains a separate column and is never silently treated as training.
    deep=frame[frame.geometry_reused.astype(bool)]
    c.write_tsv(c.RESULT/'existing36_geometry_sources.tsv',deep)
    summaries.update(combination_tables=stats,total_tasks=len(tasks),complete_tasks=int(frame.status.eq('complete').sum()),created_UTC=c.now(),all_original_results_unchanged=True,coverage_threshold=None,confirmation_all_WSI_sealed=True)
    c.write_json(c.RESULT/'census_summary.json',summaries)
    return summaries

def perturbations():
    selected=runner.tasks();selected=selected[~selected.kind.eq('baseline')]
    oldroot=c.ROOT/'results/v16_3_candidate_validation_v1/spatial'
    transfers=[];rows=[]
    role_names=['invalid','outer_other','multi','interior','interface']
    for task in selected.to_dict('records'):
        directory=Path(task['existing_region_dir'])
        comparison=c.load_json(directory/'anchor_comparison.json')
        original=next(p for p in sorted((oldroot/'baseline'/task['wsi_id']).glob('attempt*'),reverse=True) if c.load_json(p/'attempt.json')['status']=='complete')
        base=c.load_json(original/'geometry/geometry_summary.json')
        counts=np.array([0,base['exclusion_outer_other_pixels'],base['exclusion_multi_pixels'],base['interior_pixels'],base['interface_pixels']],dtype=np.int64)
        conf=np.array(comparison['role_confusion_counts'],dtype=np.int64)
        # Saved confusion contains only common support. Lost original anchors
        # are recoverable exactly as each original category minus its row sum.
        assert int(conf.sum())==comparison['common_anchor_pixels']
        assert np.all(counts-conf.sum(axis=1)>=0)
        conf[:,0]=counts-conf.sum(axis=1)
        assert int(conf.sum())==comparison['original_anchor_pixels']
        core=int(counts[3:].sum())
        row={**task,**{k:v for k,v in comparison.items() if k!='role_confusion_counts'},'baseline_core_pixels':core,'core_retention':comparison['common_core_pixels']/core if core else None,'same_host_original_core_fraction':comparison['same_core_host_pixels']/core if core else None}
        for origin in [3,4]:
            denominator=int(counts[origin])
            row[role_names[origin]+'_role_retention']=int(conf[origin,origin])/denominator if denominator else None
            row[role_names[origin]+'_core_retention']=int(conf[origin,3:].sum())/denominator if denominator else None
            for dest in range(5):
                transfers.append({**task,'from_role':role_names[origin],'to_role':role_names[dest],'original_role_pixels':denominator,'transfer_pixels':int(conf[origin,dest]),'area_mm2':int(conf[origin,dest])/4e6,'fraction_original_role':int(conf[origin,dest])/denominator if denominator else None,'zero_denominator':'NA' if not denominator else 'valid'})
        rows.append(row)
    data=pd.DataFrame(rows);trans=pd.DataFrame(transfers)
    c.write_tsv(c.RESULT/'perturbation_patient_metrics.tsv',data)
    c.write_tsv(c.RESULT/'perturbation_role_transfers.tsv',trans)
    metrics=['agreement','coverage','role_agreement','core_retention','same_host_original_core_fraction','common_core_host_agreement','interior_role_retention','interface_role_retention','interior_core_retention','interface_core_retention']
    summary=[]
    for (kind,variant),group in data.groupby(['kind','variant']):
        for role in ['all_fixed_six','training','old_reference']:
            sub=group if role=='all_fixed_six' else group[group.role.eq(role)]
            for metric in metrics:summary.append({'kind':kind,'variant':variant,'role':role,'metric':metric,'patients':len(sub),**distribution(sub[metric])})
    c.write_tsv(c.RESULT/'perturbation_patient_equal_summary.tsv',summary)
    ts=[]
    for keys,group in trans.groupby(['kind','variant','from_role','to_role']):
        for role in ['all_fixed_six','training','old_reference']:
            sub=group if role=='all_fixed_six' else group[group.role.eq(role)]
            ts.append({**dict(zip(['kind','variant','from_role','to_role'],keys)),'role':role,**distribution(sub.fraction_original_role),'pooled_area_mm2':sub.area_mm2.sum()})
    c.write_tsv(c.RESULT/'perturbation_transfer_summary.tsv',ts)
    return {'comparisons':len(data),'role_transfers':len(trans),'new_pixel_queries':0,'source':'original exact full-anchor confusion and baseline counts','zero_denominators':int(trans.original_role_pixels.eq(0).sum())}

def all_summaries():
    p=perturbations();c.write_json(c.RESULT/'perturbation_summary.json',p)
    return census()
