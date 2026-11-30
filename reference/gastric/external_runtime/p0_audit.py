"""V1.21 P0: original-only audit, no new nonzero edits or fits."""
from common import *
import shutil, platform, resource
from independent_forward import replay_bundle

H=Path('/data1/yixuandai/baseline_motif_three_evidence_v1_20_20261018_211500')
V113=BASE/'baseline_motif_graph_validation_v1_13_20261017_114452'

def disk_sizes(folder):
    return [(p.name,sum(f.stat().st_size for f in p.rglob('*') if f.is_file())) for p in folder.iterdir() if p.is_dir()]

def main():
    config=read(RUN/'protocol/CONFIG.json')
    assert config['version']=='1.21' and config['execution']['workers_max']==2
    development=frame(RUN/'protocol/CASES_DEVELOPMENT.tsv');evaluation=frame(RUN/'protocol/CASES_EVALUATION.tsv')
    assert len(development)==48 and len(evaluation)==59
    assert development.patient_id.is_unique and evaluation.patient_id.is_unique
    assert set(development.patient_id).isdisjoint(evaluation.patient_id)
    assert int(development.anchor_v119.sum())==6
    protected=[]
    for r in read(RUN/'protocol/SOURCES.json')['protected_files']:
        actual=sha(r['path']);assert actual==r['sha256'],r['path']
        protected.append(dict(path=r['path'],expected_sha256=r['sha256'],actual_sha256=actual,passed=True))
    for r in read(RUN/'protocol/SOURCES.json')['copied_manifests']:
        assert sha(RUN/'protocol'/r['destination'])==r['sha256']
    save('PROTECTED_INPUTS_START.tsv',protected)
    inv=frame(CFG['sources']['graph_inventory']); cohort=frame(CFG['sources']['cohort']).sort_values('row_index')
    actual=[]
    for name,d in [('development48',development),('evaluation59',evaluation)]:
        for r in d.itertuples():
            g=inv[inv.patient_id.eq(r.patient_id)];assert len(g)==1,(r.patient_id,'all included WSI count')
            x=g.iloc[0].to_dict();t=read(x['task_path']);assignment=frame(t['assignment_path'])
            s=frame(Path(t['prepared_dir'])/'valid_patch_support.parquet').set_index('patch_id').loc[assignment.patch_id]
            lab=assignment.probe_state.to_numpy(int);pixels=s.effective_support_pixels.to_numpy(np.int64)
            assert len(assignment)==t['n_patches'] and int(pixels.sum())==t['support_pixels']
            assert cohort.iloc[int(r.row_index)].patient_id==r.patient_id
            if name=='development48':assert json.loads(r.wsi_ids_json)==g.wsi_id.tolist()
            x.update(r._asdict());x.update(cohort=name,selection_rank=int(getattr(r,'selection_rank',r.Index+1)),
                anchor_v119=bool(getattr(r,'anchor_v119',False)),assignment_path=t['assignment_path'],assignment_sha256=sha(t['assignment_path']),
                S02_units=int((lab==2).sum()),S02_support_pixels=int(pixels[lab==2].sum()),S02_area_um2=float(pixels[lab==2].sum()*.25),
                total_support_pixels=int(pixels.sum()),total_area_mm2=float(pixels.sum()*.25/1e6),
                all_included_wsi_json=json.dumps(g.wsi_id.tolist()),inventory_role_is_not_model_partition=True)
            actual.append(x)
        say('P0_SOURCE_COHORT_AUDITED',cohort=name,patients=len(d))
    actual=save('actual_cases.tsv',actual)
    from repository import Repository
    from frozen_forward import FrozenForward
    ds=Repository();ff=FrozenForward(ds)
    roles=[]
    for r in actual.itertuples():
        for key,b in ds.bundles.items():
            training=int(r.row_index) in b['training_rows'];test=int(r.row_index) in b['test_rows']
            assert training != test
            assert training==(r.cohort=='development48') and test==(r.cohort=='evaluation59')
            assert set(map(int,b['test_rows']))==set(evaluation.row_index.astype(int))
            roles.append(dict(patient_id=r.patient_id,source_id=r.source_id,row_index=int(r.row_index),cohort=r.cohort,
                model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]),training=training,test=test,
                training_rows_sha256=ah(b['training_rows']),test_rows_sha256=ah(b['test_rows']),model_sha256=sha(ds.models[ds.models.model_identity.eq('%s/%s/slot%d'%(key[1],key[2],key[0]))].iloc[0].path)))
    save('PATIENT_MODEL_IDENTITY.tsv',roles);save('actual_models.tsv',ds.models)
    primary=ds.bundles[(25,'CT','CLOSURE_FULL111')]
    group=next(g for g in primary['state']['groups'] if g['composition']=='S02_S02_S19')
    pcp_index=group['keys'].index('S02.S02.S19|PCP')
    support=[];scales=[]
    for r in actual.itertuples():
        counts={key.split('|')[1]:int(group['counts'][r.row_index,j]) for j,key in enumerate(group['keys'])}
        candidate=r.S02_support_pixels>0 and counts['PCP']>0
        support.append(dict(patient_id=r.patient_id,source_id=r.source_id,cohort=r.cohort,
            S02_pixels=int(r.S02_support_pixels),original_PCP_count=counts['PCP'],original_target_candidate=candidate,
            actual_footprint_verification='P1_P2_required',primary_eligible_pending_footprint=candidate,
            reason='target_candidate' if candidate else 'no_original_S02' if r.S02_support_pixels==0 else 'no_original_PCP_target',
            **{'N_'+k:v for k,v in counts.items()}))
        if r.cohort=='development48':
            folder=H/'cache'/r.patient_id/'zero'
            with np.load(track(H/'cache'/r.patient_id/'source_array_identity.npz')) as z:
                a=frame(r.assignment_path).set_index('patch_id').loc[z['patch_ids']]
                assert np.array_equal(a.probe_state,z['labels'])
                assert int(z['pixels'].sum())==r.total_support_pixels
            parents=frame(folder/'parents.parquet');pairs=frame(folder/'all_pair_decisions.parquet',columns=['a','b','relation_code'])
            states=dict(zip(parents.parent_id.astype(int),parents.state.astype(int)))
            p=pairs[pairs.relation_code.eq(2)]
            unique={(min(int(a),int(b)),max(int(a),int(b))) for a,b in p[['a','b']].itertuples(index=False,name=None) if states[int(a)]==states[int(b)]==2}
            features=load(folder/'features.pkl.gz')
            from repository import tri_numeric
            for k,v in counts.items():assert int(features['type_counts'].get(tri_numeric('S02.S02.S19|'+k),0))==v,(r.patient_id,k)
            scales.append(dict(patient_id=r.patient_id,source_id=r.source_id,
                A=r.S02_support_pixels/r.total_support_pixels,L=len(unique)/r.total_area_mm2,
                T=(counts['PCP']-counts['PCC'])/(1+sum(counts.values())),unique_physical_P_pairs=len(unique),
                total_area_mm2=r.total_area_mm2,original_identity_verified=True))
    support=save('SUPPORT_AUDIT.tsv',support);scale_data=save('FACTOR_SCALE_SOURCE.tsv',scales)
    factors=[]
    for k in ['A','L','T']:
        v=scale_data[k].to_numpy(float);iqr=float(np.quantile(v,.75)-np.quantile(v,.25));sd=float(np.std(v,ddof=0))
        value=iqr if iqr>0 else sd
        factors.append(dict(factor=k,scale=value,iqr=iqr,sd=sd,sd_ddof=0,method='patient_equal_IQR' if iqr>0 else 'population_SD',estimable=value>0))
    js(OUT/'FACTOR_SCALE_LOCK.json',dict(at=now(),patients=48,factors=factors,all_estimable=all(x['estimable'] for x in factors),new_benchmark_responses_seen=0,source_sha256=sha(OUT/'FACTOR_SCALE_SOURCE.tsv')))
    exposures=[];files=[]
    for run in [V113,BASE/'baseline_motif_heldout_v1_17_20261017_215449',BASE/'baseline_motif_global_channel_v1_19_20261018_185709',BASE/'baseline_motif_value_v1_16_20261017_182608',BASE/'baseline_motif_tissue_roles_v1_15_20261017_154333',H]:
        for name in ['mask_responses.parquet','patient_responses.parquet','mask_responses.tsv','actual_cases.tsv','patient_model_roles.tsv','edit_mask_labels.tsv','locked_aliases.tsv']:
            p=run/'results'/name
            if not p.exists():continue
            d=frame(p)
            if 'patient_id' not in d:continue
            h=sha(p);files.append(dict(path=str(p),sha256=h))
            for patient,q in d.groupby('patient_id'):
                if patient not in set(actual.patient_id):continue
                exposures.append(dict(patient_id=patient,source_run=run.name,source_file=str(p),source_sha256=h,records=len(q),
                    evidence='recorded_operator_or_response' if any(k in q for k in ['mask_id','delta_eta','edited_eta','operation_id']) else 'manifest_inclusion_only'))
    save('EXPOSURE_RECORDS.tsv',exposures)
    ex=[]
    for r in actual.itertuples():
        q=[x for x in exposures if x['patient_id']==r.patient_id]
        ex.append(dict(patient_id=r.patient_id,cohort=r.cohort,prior_operator_or_response_exposed=any(x['evidence']=='recorded_operator_or_response' for x in q),
            evidence_records=len(q),source_runs_json=json.dumps(sorted({x['source_run'] for x in q})),unknown_not_assumed_unexposed=True,new_external_confirmation=False))
    save('EXPOSURE_AUDIT.tsv',ex)
    sourceconf=read(RUN/'protocol/CHANNEL_SOURCE_CONFIG.json');assets=[]
    for name,rel in sourceconf['sources']['frozen_assets_relative_to_route'].items():
        p=Path(sourceconf['sources']['route'])/rel;h=sha(p);assert h==sourceconf['sources']['frozen_assets_sha256'][name]
        assets.append(dict(asset=name,path=str(p),sha256=h))
    save('FROZEN_CHANNEL_ASSETS.tsv',assets)
    sizes=disk_sizes(H/'datasets/states');peak=max(n for _,n in sizes)
    eligible=int(support[(support.cohort=='evaluation59')].original_target_candidate.sum());anchors=6
    nonzero_upper=(eligible+anchors)*28
    # Original snapshots, sham/restore inputs and new-state ledgers receive a separate allowance.
    originals_allowance=(59+6)*peak
    auxiliary_allowance=5*10**9
    estimate=int(1.2*(nonzero_upper*peak+originals_allowance+auxiliary_allowance)+20*10**9)
    disk=shutil.disk_usage(RUN);passed=disk.free>=estimate
    save('HISTORICAL_STATE_SIZES.tsv',[dict(state_id=a,bytes=b) for a,b in sizes])
    gate=dict(passed=passed,at=now(),phase='P0_preliminary_requires_P2_mask_dedup_reestimate',root=str(RUN),
        free_bytes=disk.free,estimated_required_free_bytes=estimate,shortfall_bytes=max(0,estimate-disk.free),
        peak_historical_state_bytes=peak,eligible_candidate_patients=eligible,evaluation_patients_retained=59,
        engineering_anchors=anchors,nonzero_candidate_upper=nonzero_upper,protocol_upper=1820,
        original_snapshot_allowance_bytes=originals_allowance,other_ledger_and_restore_allowance_bytes=auxiliary_allowance,
        margin=1.2,reserve_bytes=20*10**9,workers_max=2,numeric_threads=1,
        available_RAM_bytes=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024)
    js(OUT/'RESOURCE_GATE.json',gate);say('P0_RESOURCE_GATE',**gate)
    # Baseline replay is a small read-only calculation and remains useful even if storage blocks nonzero execution.
    production=ff.replay();original=ff.original_features_all();independent=[]
    for key,b in ds.bundles.items():
        r=replay_bundle(ds,b,original);test=b['test_rows'];error=float(abs(r['survival'][test]-b['heldout_survival']).max(initial=0))
        assert error<=1e-10,(key,'independent final-outer replay',error)
        independent.append(dict(model_identity='%s/%s/slot%d'%(key[1],key[2],key[0]),patients=len(test),all345_original=True,
            max_heldout_survival_error=error,passed=True,implementation='independent_forward.py',training_offset_used=False))
        np.savez_compressed(RUN/'inputs'/('baseline_'+key[1]+'_'+key[2]+'.npz'),eta=r['eta'],survival=r['survival'])
    save('INDEPENDENT_MODEL_REPLAY.tsv',independent)
    js(OUT/'INPUT_AUDIT.json',dict(passed=True,at=now(),development_patients=48,evaluation_patients=59,
        model_identities=4,model_roles_verified=len(roles),all_included_WSI_verified=True,models_frozen=True,
        protected_files_verified=len(protected),frozen_channel_assets=assets,source_code_import_policy='only_isolated_run_code',
        numeric_threads=1,case_workers_max=2,new_nonzero_edits=0,new_fits=0))
    js(OUT/'P0_COMPLETE.json',dict(passed=passed,at=now(),resource_gate_passed=passed,model_identity_passed=True,
        independent_baseline_replay_passed=True,scale_lock_passed=all(x['estimable'] for x in factors),
        evaluation_target_candidates=eligible,new_nonzero_edits=0,stop_reason=None if passed else 'resource_gate'))
    say('P0_COMPLETE',passed=passed,eligible_candidates=eligible,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

if __name__=='__main__':main()
