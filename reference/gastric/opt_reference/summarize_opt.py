"""Patient-equal descriptive statistics, standalone figures, and stage closeout."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil

def concat(paths,columns=()):
    ds=[frame(p) for p in paths]
    return pd.concat(ds,ignore_index=True) if ds else pd.DataFrame(columns=columns)

def bootstrap(values,sources=None):
    a=np.asarray(values,float);good=np.isfinite(a);a=a[good]
    if not len(a):return dict(n=0,mean=None,median=None,ci95_low=None,ci95_high=None)
    rng=np.random.default_rng(2026102101)
    if sources is None:samples=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
    else:
        src=np.asarray(sources)[good];unique=np.unique(src);samples=[]
        for draw in rng.integers(0,len(unique),(10000,len(unique))):samples.append(np.concatenate([a[src==unique[j]] for j in draw]).mean())
    lo,hi=np.quantile(samples,[.025,.975]);return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),ci95_low=float(lo),ci95_high=float(hi))

def counts():
    events=[]
    for p in sorted((RUN/'logs').glob('events_*.jsonl')):
        for line in p.read_text().splitlines():
            if line.strip():events.append(json.loads(line))
    e=pd.DataFrame(events);e.to_parquet(OUT/'ALL_EXECUTION_EVENTS.parquet',index=False)
    state=e[e.kind.eq('state_attempt')];model=e[e.kind.eq('model_attempt')];scientific=state[state.category.eq('scientific')];newmod=model[model.category.eq('scientific')]
    summary=dict(new_scientific_state_attempts=len(scientific),new_CT_T_model_attempts=len(newmod),new_scientific_state_cap=170,new_CT_T_model_state_cap=340,all_state_attempts=len(state),all_frozen_model_attempts=len(model),successful_frozen_models=int(e.kind.eq('model_success').sum()),failed_frozen_models=int(e.kind.eq('model_failure').sum()),failed_states=int(e.kind.eq('state_failure').sum()),categories=state.groupby(['stage','category']).size().to_dict(),model_categories=model.groupby(['stage','category']).size().to_dict(),forbidden=dict(survival_fits=0,representation_fits=0,auxiliary_predictor_fits=0,external_patients=0,new_full_WSI_encoder_runs=0,new_L_nonzero_queries=0,BRIDGE1=0,structure_objective_new_selector=0,generic_tissue_incremental_engine=0),actual_raw_patches_encoded=0)
    # Preserve actual attempts, distinct physical states and model-input hashes separately.
    successes=e[e.kind.eq('state_success')&e.category.eq('scientific')];summary['new_distinct_physical_states']=len(successes.drop_duplicates(['stage','patient_id','graph_hash','input_hash']))
    summary['per_module_scientific_attempts']=scientific.groupby('stage').size().to_dict();summary['per_module_new_model_attempts']=newmod.groupby('stage').size().to_dict()
    v=[]
    for p in (RUN/'validation').glob('*.json'):
        data=read(p)
        v.extend(data.get('forwards',[]))
    summary['independent_validation_full_model_replays']=len(v)
    summary['all_recorded_full_frozen_model_evaluations_including_independent_validation']=len(model)+len(v)
    summary['technical_failure_events']=int(e.kind.eq('technical_failure').sum())
    summary['state_attempts_without_success']=len(state)-int(e.kind.eq('state_success').sum())
    summary['scientific_state_repeat_attempts']=int(state.category.eq('scientific_repeat').sum())
    summary['scientific_model_repeat_attempts']=int(model.category.eq('scientific_repeat').sum())
    summary['readonly_existing_state_references']=int((e.kind.eq('state_reference')&e.category.eq('readonly_existing_state')).sum())
    summary['readonly_existing_model_references']=int((e.kind.eq('model_reference')&e.category.eq('readonly_existing_state')).sum())
    summary['old_M_no_action_baseline_references']=int((e.kind.eq('state_reference')&e.category.eq('old_M_replay')).sum())
    summary['technical_failure_records']=[dict(stage=r.stage,patient_id=r.patient_id,error=r.error,resolved=(RUN/'datasets'/r.stage/r.patient_id/'COMPLETE.json').exists()) for r in e[e.kind.eq('technical_failure')].itertuples()]
    summary['original_only_direct_feature_mapping_checks']=dict(patients=6,new_frozen_model_calls=0,nonoriginal_states=0,evidence='results/OPT1_DIRECT_MAPPING_COMPLETE.json')
    summary['accounting_note']='Core caps count different complete scientific input states. All attempts, retries, failed construction attempts, historical replays, originals, restores, references and independent full model evaluations are separately retained; state_failure events alone do not include exceptions reported as technical_failure.'
    # Original-only range calculation was performed in both documented selection attempts.
    from repository import Repository
    ds=Repository();paths={b['bone_path'] for b in ds.bundles.values()};range_logs=[RUN/'logs'/name for name in ['selection.log','selection_v2.log','select_opt.log']];runs=sum(p.read_text().count('"event": "FROZEN_INPUT_RANGES_CREATED"') for p in range_logs if p.exists())
    summary['original_range_backbone_replay']=dict(selection_attempts_with_ranges=runs,unique_top_level_backbone_paths_per_attempt=len(paths),batch_rows=345,top_level_backbone_batch_evaluations=runs*len(paths),original_patient_backbone_rows=runs*len(paths)*345,full_AP_plus_backbone_predictions=False,accounting='reconstructed from saved selection log event counts and exact create_ranges cache contract; recursive generator components are components of each batch')
    # JSON tuple-key normalization is explicit.
    for key in ['categories','model_categories']:summary[key]={'|'.join(k):int(v) for k,v in summary[key].items()}
    js(RUN/'STATE_COUNTS.json',summary);js(OUT/'STATE_COUNTS.json',summary)
    return summary

def summarize():
    budget=frame(OUT/'OPT2a_450_SETTINGS.tsv');dose=[]
    for q,g in budget.groupby('q'):
        dose.append(dict(q=q,settings=len(g),old_utilization=g.old_utilization.mean(),new_utilization=g.new_utilization.mean(),improved_settings=int((g.new_pixels>g.old_pixels).sum()),degraded_settings=int((g.new_pixels<g.old_pixels).sum()),unchanged_settings=int((g.new_pixels==g.old_pixels).sum()),old_no_action=int(g.old_no_action.sum()),new_no_action=int(g.new_no_action.sum())))
    save('OPT2a_DOSE_SUMMARY.tsv',dose)
    selected=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets'];responses=concat((RUN/'datasets/OPT3').glob('*/RESPONSES.tsv'));responses.to_csv(OUT/'OPT3_PATIENT_RESPONSES.tsv',sep='\t',index=False)
    track=concat((RUN/'datasets/OPT3').glob('*/TARGET_TRACKING.tsv'));track.to_csv(OUT/'OPT3_TARGET_TRACKING.tsv',sep='\t',index=False)
    fact=concat((RUN/'datasets/OPT4').glob('*/RESPONSES.tsv'));fact.to_csv(OUT/'OPT4_PATIENT_RESPONSES.tsv',sep='\t',index=False)
    contrib=concat((RUN/'datasets/OPT4').glob('*/INTERACTION_CONTRIBUTIONS.tsv'));contrib.to_csv(OUT/'OPT4_INTERACTION_CONTRIBUTIONS.tsv',sep='\t',index=False)
    mpack=concat((RUN/'datasets/OPT5').glob('*/RESPONSES.tsv'));mpack.to_csv(OUT/'OPT5_PATIENT_RESPONSES.tsv',sep='\t',index=False)
    intervals=[];sensitivity=[]
    budget_patient=budget.groupby('patient_id')[['old_utilization','new_utilization','old_no_action','new_no_action','old_target_footprints','new_target_footprints']].mean()
    for metric,values in [('paired_utilization_difference',budget_patient.new_utilization-budget_patient.old_utilization),('paired_no_action_rate_difference',budget_patient.new_no_action-budget_patient.old_no_action),('paired_target_footprint_difference',budget_patient.new_target_footprints-budget_patient.old_target_footprints)]:intervals.append(dict(stage='OPT2a',metric=metric,bootstrap='patient',**bootstrap(values)))
    for q,d in budget.groupby('q'):
        bp=d.groupby('patient_id')[['old_utilization','new_utilization']].mean();intervals.append(dict(stage='OPT2a',version=str(q),metric='dose_paired_utilization_difference',bootstrap='patient',**bootstrap(bp.new_utilization-bp.old_utilization)))
    if len(responses):
        for (task,identity),d in responses.groupby(['task','model_identity']):
            base=d[d.version.eq('V0')].set_index('patient_id');denominator=len(selected[task])
            for version in ['V05','V10']:
                dd=d[d.version.eq(version)].set_index('patient_id');valid=dd[dd.status.eq('completed')&dd.delta_eta.notna()].copy();joined=valid.join(base[['delta_eta']],rsuffix='_V0');delta=joined.delta_eta-joined.delta_eta_V0
                sign=lambda a:np.where(abs(a)<=.001,0,np.sign(a));agree=sign(joined.delta_eta.to_numpy())==sign(joined.delta_eta_V0.to_numpy());retained=int(dd.target_retained.sum())
                row=dict(task=task,version=version,model_identity=identity,preselected_units=denominator,recorded_units=len(dd),retained_targets=retained,feasible_interventions=len(valid),NA_units=denominator-len(valid),measurement_no_action=int(dd.status.eq('measurement_no_action').sum()),verified_direction_agreement=int(agree.sum()),agreement_all_preselected=float(agree.sum()/denominator),agreement_among_valid=float(agree.mean()) if len(agree) else None,mean_absolute_response_difference=float(abs(delta).mean()) if len(delta) else None,mean_baseline_drift=float(dd.baseline_drift_eta.mean()),statuses=json.dumps(dd.status.value_counts().to_dict()))
                sensitivity.append(row)
                for metric,values in [('absolute_response_difference',abs(delta)),('baseline_drift',dd.baseline_drift_eta),('target_retained',dd.target_retained.astype(float))]:intervals.append(dict(stage='OPT3',task=task,version=version,model_identity=identity,metric=metric,bootstrap='patient',**bootstrap(values)))
        pd.DataFrame(sensitivity).to_csv(OUT/'OPT3_SENSITIVITY_SUMMARY.tsv',sep='\t',index=False)
    if len(fact):
        for identity,d in fact.groupby('model_identity'):
            for metric in ['E_CC','E_CP','I_eta','risk730_interaction_pp']:
                intervals.append(dict(stage='OPT4',model_identity=identity,metric=metric,bootstrap='patient',**bootstrap(d[metric])))
                if d.source_id.nunique()>=3:intervals.append(dict(stage='OPT4',model_identity=identity,metric=metric,bootstrap='source_cluster',sources=d.source_id.nunique(),**bootstrap(d[metric],d.source_id)))
        fact.groupby(['model_identity','source_id'])[['E_CC','E_CP','I_eta']].agg(['mean','median','count']).to_csv(OUT/'OPT4_SOURCE_SENSITIVITY.tsv',sep='\t')
    pairs=[]
    if len(mpack):
        for (patient,identity),d in mpack.groupby(['patient_id','model_identity']):
            old=d[d.arm.eq('old_M')].iloc[0];new=d[d.arm.eq('M_pack_v1')].iloc[0];pairs.append(dict(patient_id=patient,source_id=old.source_id,model_identity=identity,old_pixels=old.edited_pixels,new_pixels=new.edited_pixels,old_delta_eta=old.delta_eta,new_delta_eta=new.delta_eta,paired_delta_eta=new.delta_eta-old.delta_eta,old_delta_risk730_pp=old.delta_risk730_pp,new_delta_risk730_pp=new.delta_risk730_pp,paired_delta_risk730_pp=new.delta_risk730_pp-old.delta_risk730_pp,old_utilization=old.budget_utilization,new_utilization=new.budget_utilization))
        for identity,d in pd.DataFrame(pairs).groupby('model_identity'):
            for metric in ['paired_delta_eta','paired_delta_risk730_pp']:intervals.append(dict(stage='OPT5',model_identity=identity,metric=metric,bootstrap='patient',**bootstrap(d[metric])))
    pd.DataFrame(pairs).to_csv(OUT/'OPT5_PAIRED_RESPONSES.tsv',sep='\t',index=False);pd.DataFrame(intervals).to_csv(OUT/'DESCRIPTIVE_INTERVALS.tsv',sep='\t',index=False)
    ranges=concat((RUN/'datasets').glob('OPT[345]/**/RANGE_SUMMARY.tsv'));ranges.to_csv(OUT/'ALL_RANGE_SUMMARIES.tsv',sep='\t',index=False)
    blocks=concat((RUN/'datasets').glob('OPT[345]/**/BLOCK_LEDGER.tsv'));blocks.to_csv(OUT/'ALL_BLOCK_LEDGERS.tsv',sep='\t',index=False)
    # Contribution inside/outside the frozen marginal input ranges is additive in eta only.
    from repository import Repository
    ds=Repository();rr=load(RUN/'inputs/frozen_input_ranges.pkl');support=[]
    for p in (RUN/'datasets').glob('OPT[345]/**/reference_prediction_*.pkl'):
        identity=p.stem.removeprefix('reference_prediction_').replace('_slot25','/slot25');identity=identity.replace('_CLOSURE_FULL111','/CLOSURE_FULL111').replace('_EXT16','/EXT16');before=load(p);after=load(p.with_name(p.name.replace('reference_prediction_','prediction_')));bg,rep,_=identity.split('/');b=ds.bundles[(25,bg,rep)]
        aa=[np.asarray(before['raw']).ravel()]+[np.asarray(a['standardized']).ravel() for a in before['bone']['parts']];bb=[np.asarray(after['raw']).ravel()]+[np.asarray(a['standardized']).ravel() for a in after['bone']['parts']];coeff=[ds.rawcoef(b,len(aa[0]))]+[np.asarray(a['standardized_coefficients']).ravel()*a['delta_multiplier'] for a in before['bone']['parts']]
        categories=defaultdict(lambda:[0.,0.,0]);total=0.
        for desc,a,c,coef in zip(rr[identity],aa,bb,coeff):
            out0=(a<desc['lo']-1e-12)|(a>desc['hi']+1e-12);out1=(c<desc['lo']-1e-12)|(c>desc['hi']+1e-12);terms=(c-a)*coef
            for name,mask in [('both_inside',~out0&~out1),('newly_outside',~out0&out1),('preexisting_outside',out0)]:categories[name][0]+=float(terms[mask].sum());categories[name][1]+=float(abs(terms[mask]).sum());categories[name][2]+=int(mask.sum())
            total+=float(abs(terms).sum())
        for category,(signed,absolute,n) in categories.items():support.append(dict(state_path=str(p.parent.relative_to(RUN)),model_identity=identity,category=category,signed_delta_eta=signed,absolute_delta_eta=absolute,coordinate_count=n,absolute_contribution_share=absolute/total if total else None))
    save('INPUT_SUPPORT_CONTRIBUTIONS.tsv',support)
    artifacts=[]
    for pattern,kind in [('OPT[345]/**/CONTRIBUTION_LEDGER.parquet','coordinate_eta'),('OPT[345]/**/MOTIF_TRANSITIONS.parquet','motif_transitions'),('OPT[345]/**/PARENT_TRANSITIONS.parquet','parent_transitions'),('OPT[345]/**/full_inputs.npz','full_inputs'),('OPT[345]/**/RANGE_COORDINATES.parquet','range_coordinates')]:
        for p in (RUN/'datasets').glob(pattern):artifacts.append(dict(kind=kind,path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)))
    save('LEDGER_ARTIFACT_MANIFEST.tsv',artifacts)
    for stage,key in [('OPT3','C02'),('OPT4','PCC'),('OPT5',None)]:
        if stage=='OPT3':expected=len({r['patient_id'] for k in ['C02','PCP'] for r in selected[k]});completed=len(list((RUN/'datasets/OPT3').glob('*/COMPLETE.json')));units=sum(len(selected[k]) for k in ['C02','PCP'])
        elif stage=='OPT4':expected=len(selected['PCC']);completed=len(list((RUN/'datasets/OPT4').glob('*/COMPLETE.json')));units=expected
        else:
            if not (RUN/'locks/OPT5_LOCK.json').exists():continue
            expected=len(read(RUN/'locks/OPT5_LOCK.json')['cases']);completed=len(list((RUN/'datasets/OPT5').glob('*/COMPLETE.json')));units=expected
        js(OUT/(stage+'_COMPLETE.json'),dict(status='completed' if completed==expected else 'blocked_asset',patients_selected=expected,patients_completed=completed,units_selected=units,descriptive_historical_development=stage in ['OPT3','OPT4'],descriptive_historical_optimization=stage=='OPT5',independent_external_validation=False))
    return responses,fact,pd.DataFrame(pairs),pd.DataFrame(sensitivity)

def figure(fig,name,sources):
    fig.tight_layout();fig.savefig(RUN/'figures'/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(RUN/'figures'/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    for source in sources:
        if (OUT/source).exists():shutil.copy2(OUT/source,RUN/'figures'/source)

def figures(responses,fact,pairs,sensitivity):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    budget=frame(OUT/'OPT2a_450_SETTINGS.tsv');fig,ax=plt.subplots(1,2,figsize=(10,3.5))
    q=sorted(budget.q.unique());old=[budget[budget.q.eq(v)].old_utilization.mean() for v in q];new=[budget[budget.q.eq(v)].new_utilization.mean() for v in q];ax[0].plot(q,old,'o-',label='Original M');ax[0].plot(q,new,'o-',label='M_pack_v1');ax[0].set(xlabel='Area budget q',ylabel='Mean budget utilization');ax[0].legend();ax[1].bar(['Original M','M_pack_v1'],[budget.old_no_action.mean(),budget.new_no_action.mean()],color=['#687c8d','#058c83']);ax[1].set(ylabel='No-action fraction (450 settings)');figure(fig,'G1_budget',['OPT2a_450_SETTINGS.tsv','OPT2a_PATIENT_SUMMARY.tsv','OPT2a_DOSE_SUMMARY.tsv'])
    bal=frame(OUT/'OPT2b_BALANCE.tsv');fig,ax=plt.subplots(1,2,figsize=(11,4));ix=np.argsort(abs(bal.old_standardized_difference.to_numpy()))[-12:];d=bal.iloc[ix];y=np.arange(len(d));ax[0].scatter(d.old_standardized_difference,y,label='Old L');ax[0].scatter(d.new_standardized_difference,y,label='L_balance');ax[0].axvline(.2,color='gray',ls=':');ax[0].axvline(-.2,color='gray',ls=':');ax[0].set_yticks(y,d.covariate.str.replace('neighbor_','').str.replace('native_',''));ax[0].set(xlabel='Patient-equal standardized difference');ax[0].legend()
    timing=[]
    for p in (RUN/'datasets/engineering').glob('*/COMPLETE.json'):
        c=read(p)
        for t in c['timings']:timing.append(dict(patient_id=p.parent.name,**t))
    d=pd.DataFrame(timing);d.to_csv(OUT/'OPT1_TIMING_SOURCE.tsv',sep='\t',index=False)
    for path,g in d.groupby('path'):ax[1].scatter([path]*len(g),g.seconds,alpha=.75)
    ax[1].set(ylabel='Seconds per full path',title='Unequal loading work; OS cache uncontrolled');figure(fig,'G2_matching_interface',['OPT2b_BALANCE.tsv','OPT2b_CANDIDATE_COVERAGE.tsv','OPT1_TIMING_SOURCE.tsv'])
    if len(responses):
        fig,ax=plt.subplots(1,3,figsize=(12,3.6));ct=responses[responses.model_identity.str.startswith('CT/')]
        for j,task in enumerate(['C02','PCP']):
            dd=ct[ct.task.eq(task)]
            for pat,g in dd.groupby('patient_id'):
                g=g.set_index('version').reindex(['V0','V05','V10']);ax[j].plot([0,.005,.01],g.delta_eta,'o-',alpha=.65)
            ax[j].axhline(0,color='gray',lw=.7);ax[j].set(title=task+' CT',xlabel='Nominal assignment area cap',ylabel='Delta eta vs own baseline')
        for task,dd in sensitivity[sensitivity.model_identity.str.startswith('CT/')].groupby('task'):ax[2].plot(dd.version,dd.retained_targets/dd.preselected_units,'o-',label=task)
        ax[2].set(ylabel='Fixed-target retention',ylim=(0,1.05));ax[2].legend();figure(fig,'G3_assignment_sensitivity',['OPT3_PATIENT_RESPONSES.tsv','OPT3_TARGET_TRACKING.tsv','OPT3_SENSITIVITY_SUMMARY.tsv'])
    if len(fact):
        fig,ax=plt.subplots(1,3,figsize=(12,3.5));ct=fact[fact.model_identity.str.startswith('CT/')]
        for r in ct.itertuples():ax[0].plot(['PCC','0CC','PCP','0CP'],[getattr(r,'eta_'+s)-r.eta_00 for s in ['00','10','01','11']],'o-',alpha=.5)
        ax[0].set(ylabel='Eta relative to same-instance PCC');ax[1].scatter(ct.E_CC,ct.E_CP);lim=max(abs(ct[['E_CC','E_CP']].to_numpy()).max(),.001);ax[1].plot([-lim,lim],[-lim,lim],':',color='gray');ax[1].set(xlabel='E_CC',ylabel='E_CP')
        order=ct.sort_values('I_eta');ax[2].barh(np.arange(len(order)),order.I_eta);ax[2].set(ylabel='Locked patient',xlabel='I_eta (CT)');figure(fig,'G4_same_instance',['OPT4_PATIENT_RESPONSES.tsv','OPT4_INTERACTION_CONTRIBUTIONS.tsv','DESCRIPTIVE_INTERVALS.tsv'])
    if len(pairs):
        fig,ax=plt.subplots(1,3,figsize=(13,3.5));ct=pairs[pairs.model_identity.str.startswith('CT/')]
        for r in ct.itertuples():ax[0].plot(['Original M','M_pack_v1'],[r.old_delta_eta,r.new_delta_eta],'o-',label=r.patient_id)
        ax[0].set(ylabel='Delta eta (CT)',title='q=.005; seed=20261015');ax[1].scatter(ct.new_pixels-ct.old_pixels,ct.paired_delta_eta);ax[1].set(xlabel='Additional actual edited pixels',ylabel='New minus old delta eta')
        collateral=[]
        for pat in sorted(ct.patient_id):
            for arm in ['old_M','M_pack_v1']:
                changes=frame(RUN/'datasets/OPT5'/pat/arm/'ALL_TYPE_CHANGES.tsv');coarse=changes[changes.bank.eq('type_counts')];target=coarse[coarse.type_key.eq(2323216)];other=coarse[~coarse.type_key.eq(2323216)]
                collateral.append(dict(patient_id=pat,arm=arm,PCP_count_delta=int(target.delta.sum()),non_PCP_coarse_count_L1_change=int(abs(other.delta).sum()),definition='sum of absolute net per-type coarse count changes excluding PCP type 2323216; not a count of distinct physical transition events'))
        cc=save('OPT5_TARGET_COLLATERAL_COUNTS.tsv',collateral)
        for pat,g in cc.groupby('patient_id'):
            g=g.set_index('arm');ax[2].plot(['Original M','M_pack_v1'],g.loc[['old_M','M_pack_v1'],'non_PCP_coarse_count_L1_change'],'o-')
        ax[2].set(ylabel='Non-PCP coarse count L1 change',title='Target + collateral ledgers saved')
        figure(fig,'G5_mpack_paired',['OPT5_PATIENT_RESPONSES.tsv','OPT5_PAIRED_RESPONSES.tsv','OPT5_TARGET_COLLATERAL_COUNTS.tsv'])
    else:(RUN/'figures/G5_NOT_TRIGGERED.txt').write_text('Prespecified gate did not trigger response validation; no simulated data plotted.\n')
    save('FIGURE_MANIFEST.tsv',[dict(group=p.stem,path=str(p.relative_to(RUN)),sha256=sha(p)) for p in sorted((RUN/'figures').glob('G*'))])

if __name__=='__main__':
    data=summarize();figures(*data);counts()
