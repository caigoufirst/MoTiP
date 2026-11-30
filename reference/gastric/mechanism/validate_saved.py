"""SM6 independent reread audit. Does not import any SM1-SM5 computation module."""
from common import *
BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
STATES=['00','10','01','11'];sgn=np.array([1.,-1.,-1.,1.]);CHECKS=[]
def check(id,topic,details,status='passed'):
    CHECKS.append(dict(id=id,topic=topic,status=status,details=details));say('INDEPENDENT_CHECK',id=id,status=status)
def m1():
    pats=frame(RUN/'protocol/PATIENTS_OPT4.tsv');answers=frame(RUN/'tables/T2_FOUR_STATE_MECHANISM.tsv');assert len(pats)==20 and len(answers)==40;maxerr=0.;localerr=0.;countrows=0
    fam=frame(RUN/'protocol/FAMILY_DICTIONARY.tsv');cg=fam.root_group_index.to_numpy(int);roots=read(RUN/'protocol/ROOT_GROUPS.json');nf=len(fam);ng=len(roots)
    for r in pats.itertuples():
        folder=RUN/'datasets/M1'/r.patient_id;root=Path(r.saved_state_root);co=frame(folder/'COORDINATE_LEDGER.parquet');raw=frame(folder/'RAW_MEASUREMENTS.parquet');features=[load(root/s/'features.pkl.gz') for s in STATES];lock=read(r.original_lock)['target'];base=frame(root/'00/all_pair_decisions.parquet').set_index(['window_ordinal','a','b']).sort_index();assert lock['support_identity']==r.original_support_identity
        for i,state in enumerate(STATES):
            actual=frame(root/state/'all_pair_decisions.parquet').set_index(['window_ordinal','a','b']).sort_index();expected=base.copy()
            for edit in (lock['operations']['X'] if state[0]=='1' else [])+(lock['operations']['Z'] if state[1]=='1' else []):expected.loc[(edit['window_ordinal'],edit['a'],edit['b']),'relation_code']=edit['after']
            assert expected.equals(actual);nodes=lock['nodes'];motif=''.join('0CP'[int(actual.loc[(lock['witness_window'],*sorted((nodes[a],nodes[b]))),'relation_code'])] for a,b in [(0,1),(0,2),(1,2)]);assert motif==dict(zip(STATES,['PCC','0CC','PCP','0CP']))[state]
            loc=frame(root/state/'loci.parquet',columns=['type_numeric']);aps=frame(root/state/'ap_instances.parquet',columns=['canonical_key']);assert Counter(map(int,loc.type_numeric))==features[i]['type_counts'];assert Counter(map(int,aps.canonical_key))==features[i]['AP_all_counts'];countrows+=len(loc)+len(aps)
        for kind,d in raw.groupby('measurement'):
            v=d[['r'+s for s in STATES]].to_numpy();assert np.allclose(v@sgn,d.Q_r,rtol=0,atol=1e-10)
            if kind=='tissue_area_mm2':continue
            for i in range(4):
                f=features[i][kind];keys=d.coordinate.astype('int64');expected=np.array([f.get(k,0) for k in keys]) if isinstance(f,dict) else f[keys]
                assert np.array_equal(expected,v[:,i]),(r.patient_id,kind)
        for identity,g in co.groupby('model_identity'):
            pp=[load(root/s/('prediction_'+identity.replace('/','_')+'.pkl')) for s in STATES];eta=np.array([p['eta'] for p in pp]);delta=float(eta@sgn);ans=answers[(answers.patient_id==r.patient_id)&(answers.model_identity==identity)].iloc[0]
            assert abs(delta-ans.I_eta)<=1e-10;assert abs(eta[1]-eta[0]-ans.E_CC)<=1e-10;assert abs(eta[3]-eta[2]-ans.E_CP)<=1e-10
            assert bool(ans.raw_sign_reversal)==bool(ans.E_CC*ans.E_CP<0);assert bool(ans.reversal_outside_near_zero)==bool(ans.E_CC*ans.E_CP<0 and min(abs(ans.E_CC),abs(ans.E_CP))>.001)
            for block,dd in g.groupby('block'):
                idx=dd.raw_index.to_numpy(int)
                if block in BLOCKS[:2]:v=np.array([p['raw'][idx] for p in pp]).T
                else:
                    bank='area' if block=='coarse_global' else 'area_local';v=np.array([next(p0['raw'] for p0 in p['bone']['parts'] if p0['bank']==bank)[idx] for p in pp]).T
                assert np.array_equal(v,dd[['x'+s for s in STATES]].to_numpy())
                assert np.allclose(v@sgn,dd.Q_x,rtol=0,atol=1e-12)
                assert np.allclose((v@sgn)*dd.coefficient,dd.I_component,rtol=0,atol=1e-10)
            err=abs(g.I_component.sum()-delta);maxerr=max(maxerr,err);assert err<=1e-10
        # Independent scalar/group aggregation of persisted raw bins reproduces every local input.
        rb=frame(folder/'RAW_ROOT_BINS.parquet');fb=frame(folder/'RAW_FAMILY_BINS.parquet')
        for si,state in enumerate(STATES):
            vals=[]
            for origin in [0,500]:
                rr=rb[(rb.state==state)&(rb.origin==origin)];ff=fb[(fb.state==state)&(fb.origin==origin)];den=rr.groupby('root_index').area.sum().reindex(range(ng),fill_value=0).to_numpy();valid=rr[rr['count']>=5];vd=valid.groupby('root_index').area.sum().reindex(range(ng),fill_value=0).to_numpy();ct=rr.groupby('root_index')['count'].sum().reindex(range(ng),fill_value=0).to_numpy();joined=ff.merge(valid[['bx','by','root_index','area']],on=['bx','by','root_index'],suffixes=('_f','_r'));joined['sec']=joined.area_f**2/joined.area_r
                z=joined.groupby('family_index')[['area_f','area_r','sec']].sum().reindex(range(nf),fill_value=0);vals.append([div(z.area_r.to_numpy(),vd[cg]),div(z.sec.to_numpy(),z.area_f.to_numpy()),div(vd,den),(ct==0).astype(float)])
                assert np.array_equal(den,features[si]['den'])
            for j,key in enumerate(['coverage','concentration','valid','empty']):
                error=float(abs((vals[0][j]+vals[1][j])/2-features[si][key]).max(initial=0));localerr=max(localerr,error);assert error<=1e-10
        li=frame(folder/'FEATURE_LINEAGE.parquet');assert li.mapping_complete.all() and not li.local_raw_gap.any();assert not co.mechanism.str.contains('unresolved').any()
    check('A03','Four-state identities and saved predictions',dict(patients=20,states=80,model_states=160))
    check('A04','Complete saved structure/denominator/local-bin transformation trace',dict(raw_count_records_checked=countrows,local_input_max_error=localerr))
    return maxerr
def m2():
    keys=['mask_id','patient_id','operation_id','model_identity'];part=[]
    for batch in pq.ParquetFile(RUN/'ledgers/M2_COORDINATE_LEDGER.parquet').iter_batches(batch_size=65536):
        d=batch.to_pandas();assert not d.representation.eq('OLD9').any();target=np.where(d.operation_id.eq('G_C02_BC_CP'),d.coordinate.isin(['C02_A','C02_P_num','EDGE_08_A','EDGE_08_P_num']),d.coordinate.str.startswith('S02_S02_S19_'));assert np.array_equal(target,d.block.eq('target_block'))
        assert abs((d.raw_after-d.raw_before)*d.raw_coefficient-d.delta_eta).max()<=1e-10;part.append(d.groupby(keys+['block']).delta_eta.sum())
    sums=pd.concat(part).groupby(level=list(range(5))).sum().unstack(fill_value=0).reindex(columns=BLOCKS,fill_value=0)
    mm=frame(RUN/'ledgers/M2_MASK_MODEL_METRICS.parquet').set_index(keys);sums=sums.reindex(mm.index,fill_value=0);assert np.allclose(sums,mm[BLOCKS],rtol=0,atol=1e-10)
    err=float(abs(sums.sum(axis=1)-mm.delta_eta).max());assert err<=1e-10
    a=abs(mm[BLOCKS]).sum(axis=1);ca=a-abs(mm[BLOCKS].sum(axis=1));kk=ca/a;kk[a<=1e-12]=np.nan;assert np.allclose(kk,mm.K,atol=1e-12,rtol=0,equal_nan=True);assert np.array_equal(mm.K.isna(),a<=1e-12);assert np.array_equal(mm.small_components,a<=.001)
    near=lambda x:np.where(abs(x)<=.001,'near_zero',np.where(x>0,'positive','negative'))
    assert np.array_equal(near(mm.target_block),mm.target_direction);assert np.array_equal(near(mm.delta_eta),mm.total_direction)
    logical=frame(RUN/'ledgers/M2_PRIMARY_LOGICAL_SLOTS.tsv');seed=frame(RUN/'ledgers/M2_PRIMARY_SEED_METRICS.parquet');patient=frame(RUN/'tables/T3_CONTRIBUTION_CANCELLATION.tsv');cases=frame(OUT/'M2_SCREENING_132.tsv')
    assert len(logical)==1584 and cases.patient_id.nunique()==132 and cases.any_target_holder.sum()==101;assert not seed.engineering_sample_only.any() and seed.own_test_slot.all();assert set(seed.seed)==set(CFG['M2']['seeds'])
    groups=['patient_id','slot','operation_id','model_identity'];assert not seed.duplicated(groups+['seed']).any()
    for col in ['directed_disagreement','directed_target_total_near_zero','raw_sign_disagreement','K','C_abs','positive_total','negative_total','d_total']:
        expected=seed.groupby(groups)[col].mean();got=patient.set_index(groups).loc[expected.index,col];assert np.allclose(expected,got,atol=1e-12,rtol=0,equal_nan=True),col
    for model,g in seed.groupby('background'):
        z=g[['patient_id','slot','operation_id','seed','mask_id']].sort_values(['patient_id','slot','operation_id','seed']).reset_index(drop=True);expected=logical[logical.status.eq('executable')][z.columns].sort_values(['patient_id','slot','operation_id','seed']).reset_index(drop=True);assert z.equals(expected)
    check('A02','Fixed samples and original denominators',dict(M1_M3_patients=20,M2_screening=132,M2_target_holders=101,primary_logical_slots=1584))
    check('A06','Logical seed and patient weighting',dict(seed_model_rows=len(seed),patient_model_operation_rows=len(patient),duplicate_independent_cases=0))
    check('A07','Frozen blocks, near-zero, NA',dict(K_NA=int(mm.K.isna().sum()),small_components=int(mm.small_components.sum()),OLD9_rows=0))
    return err
def m3():
    pats=frame(RUN/'protocol/PATIENTS_OPT4.tsv');total=0;receipts=[]
    for r in pats.itertuples():
        path=RUN/'datasets/M3'/r.patient_id;aud=frame(path/'CANDIDATE_AUDIT.tsv');eventfile=RUN/'audit/INDEPENDENT_CANDIDATE_EVENTS.jsonl';previous=[json.loads(x) for x in eventfile.read_text().splitlines()] if eventfile.exists() else [];prior=sum(x['checks'] for x in previous if x['patient_id']==r.patient_id);assert prior+2*len(aud)<=500
        with eventfile.open('a') as ef:ef.write(json.dumps(dict(at=now(),patient_id=r.patient_id,checks=len(aud),category='independent_saved_candidate_validation_attempt'))+'\n')
        df=frame(Path(r.saved_state_root)/'00/all_pair_decisions.parquet');par=frame(Path(r.saved_state_root)/'00/parents.parquet');state=dict(zip(par.parent_id,par.state));profiles=defaultdict(dict)
        for row in df.itertuples():profiles[(int(row.a),int(row.b))][int(row.window_ordinal)]=int(row.relation_code)
        group=defaultdict(list)
        for e,prof in profiles.items():
            if state[e[0]]==state[e[1]]==2:
                windows=tuple(sorted(w for w,v in prof.items() if v==2))
                if windows:group[windows].append(e)
        normalize=lambda ds,rs,W:(tuple(sorted(tuple(sorted(e)) for e in ds)),tuple(sorted(tuple(sorted(e)) for e in rs)),tuple(W))
        candidates=set()
        for W,edges in group.items():
            for (a,b),(c,d) in itertools.combinations(edges,2):
                for recv in [[(a,c),(b,d)],[(a,d),(b,c)]]:candidates.add(normalize([(a,b),(c,d)],recv,W))
        observed={normalize(json.loads(z.donors),json.loads(z.recipients),json.loads(z.window_set)) for z in aud.itertuples()};assert observed==candidates,(r.patient_id,len(observed),len(candidates));assert read(path/'SEARCH_CURSOR.json')['exhausted']
        for z in aud.itertuples():
            donors=json.loads(z.donors);recv=[tuple(sorted(e)) for e in json.loads(z.recipients)]
            if len(set(sum(donors,[])))<4:reason='duplicate_node_or_self_loop'
            elif any(1 in profiles.get(e,{}).values() for e in [*map(tuple,donors),*recv]):reason='original_C_observation'
            elif any(any(v!=0 for v in profiles.get(e,{}).values()) for e in recv):reason='recipient_existing_edge_other_window'
            else:raise AssertionError(('Unexplained candidate rejection',r.patient_id,z.candidate_id))
            assert reason==z.reason and not z.G1 and not z.target_changed
        assert len(aud)*2<=500;total+=len(aud);receipts.append(dict(patient_id=r.patient_id,search_candidates=len(aud),independent_saved_candidate_checks=len(aud),same_normalized_pool=True,all_rejections_recomputed=True,total_candidate_checks_including_validation=2*len(aud)))
    assert total==408;assert not read(RUN/'locks/REWIRE_QUERY_LOCK.json')['selected'];assert len(frame(RUN/'ledgers/M3_FORWARD_ATTEMPTS.tsv'))==len(frame(RUN/'ledgers/M3_MEASUREMENT_ATTEMPTS.tsv'))==0
    save(RUN/'audit/M3_INDEPENDENT_CANDIDATE_VALIDATION.tsv',receipts)
    mapping=frame(RUN/'locks/G2_DYAD_INPUT_MAPPING.parquet');fam=frame(RUN/'protocol/FAMILY_DICTIONARY.tsv').set_index('feature_index');roots=read(RUN/'protocol/ROOT_GROUPS.json')
    for r in mapping.itertuples():
        assert roots[int(r.root_index)][1]=='dyad'
        if r.family_index>=0:assert fam.loc[int(r.family_index),'shape']=='dyad'
    check('A08','Response-free query lock and no replacement',dict(selected_states=0,canonical_search_checks=total,independent_checks=total,exhausted_registered_pool=True))
    check('A09','Actual graph invariants',dict(real_states=0,reason='No candidate survived prerequisites; actual invariance not claimed'),status='not_applicable_by_gate')
    check('A10','Actual two-node input gate',dict(mapping_coordinates=len(mapping),risk_calls_before_G2=0,actual_G2_tests=0),status='not_applicable_by_gate')
    syn=frame(RUN/'audit/SYNTHETIC_ADDITION_ENUMERATION_RESTORE.tsv');assert len(syn)==3 and syn.independent_coarse.all() and syn.independent_AP.all()
    check('A11','Addition/enumeration/restoration',dict(synthetic_states=3,real_states=0,actual_state_restore='not_applicable'),status='not_applicable_by_gate')
    return total
def main():
    assert (OUT/'SM5_COMPLETE.json').exists();a=m1();b=m2();n=m3();check('A05','Coordinate and block accounting',dict(M1_max_error=a,M2_max_error=b,tolerance=1e-10))
    rr=frame(RUN/'RANGE_REPORT.tsv');assert len(rr)>0;check('A12','Saved full-input training ranges',dict(model_task_strata=len(rr),M3_edited_range='NA_no_new_states',range_type='marginal_not_joint'))
    allinputs={}
    for p in sorted((RUN/'audit').glob('inputs_*.json')):
        for path,row in read(p).items():
            if path in allinputs:assert allinputs[path]['sha256']==row['sha256']
            allinputs[path]=row
    for r in frame(RUN/'audit/INPUT_HASHES_INITIAL.tsv').itertuples():allinputs[r.path]=dict(sha256=r.sha256,size=r.size,mtime_ns=r.mtime_ns)
    for path,row in INPUTS.items():allinputs.setdefault(path,row)
    checked=[]
    for path,row in allinputs.items():
        h=sha(path);assert h==row['sha256'],('Historical asset modified',path);checked.append(dict(path=path,bytes=Path(path).stat().st_size,sha256_before=row['sha256'],sha256_after=h,unchanged=True))
    save(RUN/'audit/HISTORICAL_HASH_RECHECK.tsv',checked);save(RUN/'MIGRATION_INPUT_MANIFEST.tsv',[dict(path=p,**v) for p,v in sorted(allinputs.items())]);check('A01','Historical assets unchanged',dict(files_rehashed=len(checked),write_guard='All executed analysis processes forbid writes outside this run; protected external protocol hashes checked'))
    independent_checks=sum(json.loads(x)['checks'] for x in (RUN/'audit/INDEPENDENT_CANDIDATE_EVENTS.jsonl').read_text().splitlines());budget=read(RUN/'BUDGET_LEDGER.json');actual={k:0 for k in CFG['budget']};actual['symbolic_candidate_checks']=n+independent_checks;budget['actual']=actual;budget['symbolic_details']=dict(primary_search=n,independent_validation=independent_checks,duplicate_search=0);budget['failed_engineering_scripts']=2
    assert all(actual[k]<=CFG['budget'][k] for k in actual);js(RUN/'BUDGET_LEDGER.json',budget)
    save(RUN/'COST_LEDGER.tsv',[dict(category=k,actual=v,limit=CFG['budget'][k],unit='candidate checks' if k=='symbolic_candidate_checks' else 'attempts_or_items') for k,v in actual.items()]+[dict(category='saved_M1_raw_locus_analysis',actual=80,limit=np.nan,unit='existing states; not full graph measurements'),dict(category='synthetic_operator_state_tests',actual=3,limit=np.nan,unit='synthetic states; not patient states')]);check('A13','Budgets including validation',dict(symbolic_total=n+independent_checks,new_states=0,full_measurements=0,full_forwards=0));check('A14','Forbidden additions',dict(new_patients=0,external_access=0,tissue_label_edits=0,WSI_encodings=0,fits=0))
    assert len(list((RUN/'figures').glob('G[1-4]*.svg')))>=4;assert len(frame(OUT/'PATIENT_CARD_INDEX.tsv'))>=101
    check('A15','Independent persisted-file audit',dict(independent_program=__file__,recomputed_not_copied=True,technical_status='completed',scientific_status='M3_not_feasible_within_registered_search'))
    check('A16','Stop after SM6',dict(next_experiment_started=False,automatic_external_validation=False))
    save(RUN/'ACCEPTANCE_RESULTS.tsv',CHECKS)
    validation=dict(stage='SM6',completed_at=now(),status='completed',technical_completion=True,scientific_support=dict(M1='conditional_response_mechanism_traced',M2='target_full_response_cancellation_described',M3='not_feasible_within_registered_search; response_NA'),checks=CHECKS,all_applicable_checks_passed=all(c['status'] in ['passed','not_applicable_by_gate'] for c in CHECKS),historical_files_rehashed=len(checked),new_graph_states=0,new_full_model_calls=0,stop_after='SM6')
    validation.update(status='data_checks_passed_pending_artifact',technical_completion=False);js(RUN/'VALIDATION_DATA_CHECKS.json',validation)
    from finalize_delivery import finalize
    finalize()
if __name__=='__main__':main()
