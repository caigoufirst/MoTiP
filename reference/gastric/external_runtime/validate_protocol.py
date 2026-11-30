"""Independent frozen design, temporal locks, matching and budget audit."""
from common import *
from fractions import Fraction

def main():
    checks=[]
    def check(name,ok,**details):checks.append(dict(check=name,passed=bool(ok),**details))
    saved_design=read(RUN/'validation/SAVED_DESIGN_AUDIT.json');check('independent_saved_design_audit',saved_design['passed'],checks=saved_design['checks'])
    config=read(RUN/'protocol/OPT1_CONFIG.json');b=frame(OUT/'OPT2a_450_SETTINGS.tsv');check('M_450_exact_original_replay',len(b)==450 and b.old_replay_exact.all())
    for (pat,seed),d in b.groupby(['patient_id','seed']):
        previous=set()
        for r in d.sort_values('q').itertuples():
            chosen=set(json.loads(r.new_patch_indices));assert previous<=chosen;previous=chosen;assert Fraction(r.new_pixels,1)<=Fraction(r.budget_num,r.budget_den)
    old=sum((Fraction(int(r.old_pixels),1)/Fraction(int(r.budget_num),int(r.budget_den)) for r in b.itertuples()),Fraction())/450;new=sum((Fraction(int(r.new_pixels),1)/Fraction(int(r.budget_num),int(r.budget_den)) for r in b.itertuples()),Fraction())/450
    gate=new>=old and b.new_no_action.sum()<=b.old_no_action.sum() and (new>old or b.new_no_action.sum()<b.old_no_action.sum()) and bool(b[(b.q==.005)&(b.seed==20261015)].physical_selection_changed.any());check('M_gate_recomputed_exactly',gate==read(OUT/'OPT2a_COMPLETE.json')['OPT5_gate_passed'],exact_old=str(old),exact_new=str(new))
    lroot=Path(config['source_paths']['same_permission_v123']);pool=frame(lroot/'results/CANDIDATE_EDGE_POOL.parquet').set_index('edge_id');sc=read(lroot/'results/MATCH_SCALE_LOCK.json');cov=sc['covariates'];sd=np.array(sc['sd']);support=frame(lroot/'results/L_SUPPORT_LOCK.tsv');ids=set(support[support.L_supported_all_five_seeds].patient_id);selected=frame(OUT/'OPT2b_SELECTED_MATCHES.tsv');coverage=frame(OUT/'OPT2b_CANDIDATE_COVERAGE.tsv');assert len(ids)==25
    check('L_fixed_25_and_full_slots',set(selected.patient_id)==ids and set(map(tuple,selected[['patient_id','seed','slot']].to_numpy()))==set(map(tuple,coverage[['patient_id','seed','slot']].to_numpy())))
    balance=np.zeros(len(cov));patient=[]
    for (pat,seed),d in selected.groupby(['patient_id','seed']):
        assert d.edge_id.nunique()==len(d)
        for r in d.itertuples():
            t=pool.loc[r.target_edge_id];c=pool.loc[r.edge_id];assert t.patient_id==c.patient_id==pat and t.wsi_id==c.wsi_id and r.target_edge_id!=r.edge_id
            a=t[cov].to_numpy(float);z=c[cov].to_numpy(float);assert np.array_equal(np.isnan(a),np.isnan(z));finite=np.isfinite(a)&np.isfinite(z);zero=(sd==0)&finite;assert np.array_equal(a[zero],z[zero]);delta=np.zeros(len(sd));nz=(sd>0)&finite;delta[nz]=(a[nz]-z[nz])/sd[nz];assert abs(delta[:9]).max()<=1;weight=1/(25*5*len(d));assert abs(r.weight-weight)<1e-15;balance+=delta*weight
    check('L_all_covariate_balance_independent',abs(balance).max()<=.2+1e-9,max_abs=float(abs(balance).max()),solver_optimality_proven=False)
    save('OPT6_INDEPENDENT_L_BALANCE.tsv',[dict(covariate=c,standardized_difference=float(balance[j])) for j,c in enumerate(cov)])
    selectedtargets=read(RUN/'locks/ORIGINAL_TARGET_SELECTION_LOCK.json')['targets'];check('patient_caps',len(selectedtargets['C02'])<=10 and len(selectedtargets['PCP'])<=10 and len(selectedtargets['PCC'])<=20)
    # Every model attempt can be checked against an immutable module lock written earlier.
    events=frame(OUT/'ALL_EXECUTION_EVENTS.parquet');science=events[events.kind.eq('model_attempt')&events.category.fillna('').str.startswith('scientific')]
    from datetime import datetime
    for r in science.itertuples():
        if r.stage=='OPT3':
            task='C02' if str(r.state_id).startswith('C02') else 'PCP';p=RUN/'locks'/('OPT3_'+task+'_'+r.patient_id+'_LOCK.json')
        elif r.stage=='OPT4':p=RUN/'locks'/('OPT4_'+r.patient_id+'_LOCK.json')
        else:p=RUN/'locks/OPT5_LOCK.json'
        assert p.exists() and datetime.fromisoformat(read(p)['at'])<datetime.fromisoformat(r.at),(r.stage,r.patient_id,r.state_id,'temporal lock')
        expected='EXT16' if r.stage=='OPT3' and str(r.state_id).startswith('C02') else 'CLOSURE_FULL111';assert '/'+expected+'/' in r.model_identity and r.model_identity.endswith('/slot25')
    check('new_response_temporal_locks_and_model_bindings',True,attempts=len(science))
    # Frozen feature tolerances and additive eta ledgers are recomputed from saved coordinate tables.
    blocks=frame(OUT/'ALL_BLOCK_LEDGERS.tsv');errors=[]
    for p in (RUN/'datasets').glob('OPT[345]/**/CONTRIBUTION_LEDGER.parquet'):
        d=frame(p)
        if not len(d):continue
        btab=frame(p.parent/'BLOCK_LEDGER.tsv').set_index('model_identity')
        for identity,g in d.groupby('model_identity'):errors.append(abs(float(g.delta_eta.sum())-float(btab.loc[identity,'delta_eta'])))
    check('independent_eta_ledger_sums',max(errors,default=0)<=1e-10,max_error=max(errors,default=0))
    c=read(RUN/'STATE_COUNTS.json');check('state_and_model_caps',c['new_scientific_state_attempts']<=170 and c['new_CT_T_model_attempts']<=340 and all(c['per_module_scientific_attempts'].get(s,0)<=cap for s,cap in [('OPT3',100),('OPT4',60),('OPT5',10)]) and all(c['per_module_new_model_attempts'].get(s,0)<=cap for s,cap in [('OPT3',200),('OPT4',120),('OPT5',20)]))
    check('forbidden_modules_not_started',all(v==0 for v in c['forbidden'].values()))
    # End checks cover pre-existing protocol/paper assets and every dynamically tracked read.
    protected=frame(OUT/'PROTECTED_START.tsv');changed=[]
    for r in protected.itertuples():
        if not Path(r.path).is_file() or sha(r.path)!=r.sha256:changed.append(r.path)
    dynamic=read(RUN/'inputs_manifest.json')['inputs'];dynamic_changed=[]
    for p,r in dynamic.items():
        if not Path(p).is_file() or sha(p)!=r['sha256']:dynamic_changed.append(p)
    check('historical_and_plan_hashes_unchanged',not changed and not dynamic_changed,initial_protected_files=len(protected),dynamic_read_files=len(dynamic),changed=changed,dynamic_changed=dynamic_changed)
    js(RUN/'validation/PROTOCOL_AUDIT.json',dict(passed=all(r['passed'] for r in checks),checks=checks));say('INDEPENDENT_PROTOCOL_AUDIT',passed=all(r['passed'] for r in checks))

if __name__=='__main__':main()
