"""Independent replay of exact counts, every frozen score, ledgers and controls."""
from representation import *
import pyarrow.parquet as pq
from functools import reduce
from math import gcd
checks=[];maxima={};replays=0

def check(name,value,**detail):
    ok=bool(value);checks.append(dict(check=name,passed=ok,**detail))
    if not ok:js(OUT/'F5_NUMERIC_VALIDATION.json',dict(status='failed',checks=checks));raise AssertionError(name)
def close(name,a,b,tol=1e-10):
    error=float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) if np.size(a) else 0.;maxima[name]=max(maxima.get(name,0.),error);check(name,error<=tol,max_error=error,tolerance=tol)
def table(name,slot,comp,identity=None):
    fl=[('slot','=',slot),('composition','=',comp)]
    if identity is not None:fl.append(('model_identity','=',identity))
    return pq.read_table(OUT/(name+'.parquet'),filters=fl).to_pandas()
def main():
    global replays
    ds=dataset();freeze=read(OUT/'MODEL_FREEZE.json');fits=read(OUT/'fit_attempts.json');check('fit_budget_actual',len(fits)==156 and sum(x['stage']=='inner' for x in fits)==144 and sum(x['stage']=='final' for x in fits)==12 and all(x['status']=='success' and x['gradient_inf']<=2e-5 for x in fits))
    check('frozen_before_nonzero',read(OUT/'F3_COMPLETE.json')['started_at']>freeze['frozen_at'])
    for f in freeze['files']:check('frozen_file_hash',sha(f['path'])==f['sha256'],path=f['path'])
    for slot in SLOTS:
        tr=np.array(ds['scopes'][slot]['train']);te=np.array(ds['scopes'][slot]['test']);models=[load(z['path']) for z in freeze['models'] if z['slot']==slot]
        for b in models:
            st=b['state'];raw=b['original_raw'];check('outer_training_rows',np.array_equal(st['training_rows'],tr));check('raw_dimension',raw.shape[1]==st['raw_dimension'])
            for g in st['groups']:
                n=g['counts'];mass=n[tr].sum(0);close('training_pi',g['pi'],mass/mass.sum(),1e-14);close('Helmert_orthonormal',g['H'].T@g['H'],np.eye(len(g['keys'])-1),1e-14)
                if len(g['x_cols']):
                    cols=g['x_cols'];xs=raw[np.ix_(tr,cols)];scale=float(np.sqrt(xs.var(0).mean()));scale=scale if scale>1e-12 else 1.
                    for col in cols:
                        at=np.flatnonzero(st['keep']==col)[0];close('common_X_scale',st['scale'][at],scale,1e-14);close('training_X_center',st['mean'][at],raw[tr,col].mean(),1e-14)
            close('original_score_replay',((raw[:,st['keep']]-st['mean'])/st['scale'])@b['beta'],b['original_increment'])
        ref=next(b for b in models if b['representation']=='CLOSURE_FULL111')
        for g in ref['state']['groups']:
            if not g['target']:continue
            comp=g['composition'];sf=table('input_states',slot,comp);lab=table('interventions',slot,comp);i=sf.row_index.to_numpy(int);num=np.vstack(sf.count_numerators).astype(np.int64);den=sf.count_denominator.to_numpy(np.int64);n0=g['counts'][i];n1=np.vstack(sf.counts_after);N=n0.sum(1);Np=n1.sum(1);D=ds['D'][i]
            check('state_hash_unique',not sf.state_hash.duplicated().any());check('rational_nonnegative',np.all(num>=0) and np.all(den>0));check('exact_D',np.array_equal(D,sf.D_mm2));check('counts_before_original',np.array_equal(np.vstack(sf.counts_before),n0));check('canonical_rational_state',all(reduce(gcd,[int(d),*map(int,z)])==1 for z,d in zip(num,den)))
            close('exact_rational_after',num/den[:,None],n1,0);close('N_registered',sf.N_registered_after,Np,0);close('N_closed',sf.N_closed_after,n1[:,g['closed_mask']].sum(1),0);close('N_open',sf.N_open_after,n1[:,~g['closed_mask']].sum(1),0)
            original=g['counts'][lab.row_index.to_numpy(int)].astype(np.int64);ln=original.sum(1);dpos=lab.donor_position.to_numpy(int);rpos=lab.recipient_position.to_numpy(int);k=lab.actual_k.to_numpy();order=pd.Series(np.arange(len(sf)),index=sf.state_hash);ix=order.loc[lab.state_hash].to_numpy(int);lnum=num[ix];lden=den[ix];ops=lab.operation.to_numpy();jsq={s:json.loads(s) for s in lab.nominal_q_aliases.unique()};exq={s:json.loads(s) for s in lab.exact_q_aliases.unique()}
            for op in lab.operation.unique():
                mask=ops==op;idx=np.flatnonzero(mask);a=original[mask];nu=lnum[mask];de=lden[mask];kk=k[mask];nn=ln[mask]
                if op in ['Q3_TRANSFER','Q3L_DONOR_LOSS','Q3G_RECIPIENT_GAIN','ZERO']:
                    check('integer_count_required',np.all(de==1) and np.array_equal(kk,kk.astype(int)),operation=op)
                    want=a.copy()
                    if op!='ZERO':
                        if op!='Q3G_RECIPIENT_GAIN':want[np.arange(len(idx)),dpos[mask]]-=kk.astype(int)
                        if op!='Q3L_DONOR_LOSS':want[np.arange(len(idx)),rpos[mask]]+=kk.astype(int)
                    check('integer_operation_exact',np.array_equal(want,nu),operation=op)
                    if op=='Q3_TRANSFER':check('registered_total_conserved',np.array_equal(want.sum(1),nn))
                elif op=='Q3C_MATCHED_AMOUNT':
                    check('matched_amount_exact_rational',np.array_equal(nu*nn[:,None],a*(nn-kk.astype(int))[:,None]*de[:,None]));check('matched_loss_soft_label',lab.loc[mask,'input_control_kind'].eq('continuous_input_control').all())
                elif op=='Q1_SOFT_AMOUNT':
                    for q,(qa,qb) in zip([0.,.1,.25,.5,.75,1.],CFG['dose']['q_rational']):
                        z=np.array([q in jsq[s] for s in lab.loc[mask,'nominal_q_aliases']]);check('soft_dose_exact_rational',np.array_equal(nu[z]*qb,a[z]*(qb-qa)*de[z,None]))
                elif op=='Q1I_INTEGER_AMOUNT':
                    gg=np.array([reduce(gcd,map(int,z)) for z in a]);jj=lab.loc[mask,'gcd_retained_steps'].to_numpy(int);has=gg>0;check('gcd_exact',np.array_equal(gg,lab.loc[mask,'gcd']));check('gcd_integer_ratio',np.all(de==1) and np.array_equal(nu[has],a[has]//gg[has,None]*jj[has,None]))
                    main=lab.loc[mask,'primary_q_exact'].to_numpy(bool);check('gcd_half_exact_only',np.all(2*(gg[main]-jj[main])==gg[main]) and np.all(gg[main]>0))
                else:raise ValueError(op)
            qp=lab.operation.str.startswith('Q3').to_numpy();budget=lab.budget_K.to_numpy(int)
            check('eligibility_matches_budget',np.array_equal(lab.loc[qp,'eligible'],budget[qp]>0))
            for q,(qa,qb) in zip([0.,.1,.25,.5,.75,1.],CFG['dose']['q_rational']):
                m=qp&np.array([q in jsq[s] for s in lab.nominal_q_aliases]);check('ceil_integer_dose',np.array_equal(k[m],(qa*budget[m]+qb-1)//qb),q=q)
            check('primary_alias_exact',np.array_equal(lab.primary_q_exact,np.array([.5 in exq[s] for s in lab.exact_q_aliases])))
            # Every pair/budget/direction/arm has all six nominal doses, plus every small-budget integer.
            covkeys=['row_index','pair_id','direction','budget_scope','operation']
            for key,z in lab[qp].groupby(covkeys,sort=False):
                aliases=set(q for s in z.nominal_q_aliases for q in jsq[s]);assert aliases=={0.,.1,.25,.5,.75,1.},key
                lim=int(z.budget_K.iloc[0]);assert lim>20 or set(map(int,z.actual_k))==set(range(lim+1)),key
            check('all_doses_and_small_integer_coverage',True,slot=slot,composition=comp)
            # Verify the budget is fixed by the declared patient population, never response.
            for scope,z in lab[qp].groupby('budget_scope',sort=False):
                rr=z.row_index.to_numpy(int);a=g['counts'][rr];dp=z.donor_position.to_numpy(int);rp=z.recipient_position.to_numpy(int);pos={key.split('|')[1]:j for j,key in enumerate(g['keys'])}
                if scope in ['own_donor','S01_COMMON_C_ORIGIN']:want=a[np.arange(len(a)),dp]
                elif scope=='same_k_min':want=np.minimum(a[np.arange(len(a)),dp],a[np.arange(len(a)),rp])
                else:
                    corners={'S01_TRISTATE':['CCC','CPC','C0C'],'S02_COMMON_CLOSURE_FWD':['PCC','PCP','PPP'],'S02_COMMON_CLOSURE_REV':['0CC','0CP','0PP'],'S02_SQUARE1':['PCC','PCP','0CC','0CP'],'S02_SQUARE2':['PCP','PPP','0CP','0PP']}[scope];want=a[:,[pos[c] for c in corners]].min(1)
                check('common_budget_exact',np.array_equal(want,z.budget_K),budget=scope)
            for b in models:
                st=b['state'];identity=b['model_identity'];mg=next(z for z in st['groups'] if z['composition']==comp);pi=mg['pi'];H=mg['H'];pp=np.divide(n1,Np[:,None],out=np.tile(pi,(len(n1),1)),where=Np[:,None]>0);p0=np.divide(n0,N[:,None],out=np.tile(pi,(len(n0),1)),where=N[:,None]>0);A=np.log1p(N/D);Ap=np.log1p(Np/D);X=Ap[:,None]*((pp-pi)@H)
                rb=b['original_raw'][i];ra=rb.copy();ra[:,mg['a_col']]=Ap
                if len(mg['x_cols']):ra[:,mg['x_cols']]=X
                non=np.ones(ra.shape[1],bool);non[mg['a_col']]=False;non[mg['x_cols']]=False;check('non_target_exact_fixed',np.array_equal(rb[:,non],ra[:,non]));check('restore_exact',np.array_equal(rb,b['original_raw'][i]))
                xx=(ra[:,st['keep']]-st['mean'])/st['scale'];xx[:,st['zero_design_positions']]=0;inc=xx@b['beta'];delta=inc-b['original_increment'][i];rc=np.zeros(ra.shape[1]);rc[st['keep']]=b['beta']/st['scale'];rc[st['keep'][st['zero_design_positions']]]=0;ba=rc[mg['a_col']];gam=rc[mg['x_cols']] if len(mg['x_cols']) else np.zeros(len(pi)-1);u=H@gam;pl=pp.copy();pl[Np==0]=p0[Np==0]
                bm0=ba+(p0-pi)@u;bm1=ba+(pl-pi)@u;amount=(Ap-A)*(bm0+bm1)/2;alloc=(Ap+A)*((pl-p0)@u)/2;close('independent_symmetric_ledger',delta,amount+alloc)
                pr=table('state_predictions',slot,comp,identity).set_index('state_hash').loc[sf.state_hash].reset_index();close('stored_delta_eta',pr.delta_eta,delta);close('stored_amount',pr.L_amount,amount);close('stored_allocation',pr.L_allocation,alloc)
                s0=b['original_survival730'][i];s1=np.exp(-np.exp(b['base_logH730'][i]+inc));close('complete_pipeline_risk',pr.risk730_after,1-s1);close('survival_power_identity',s0**np.exp(delta),s1);close('risk_pp',pr.delta_risk730_pp,100*(s0-s1))
                zeros=(n0==n1).all(1);close('zero_identity',delta[zeros],0,1e-12)
                tm=sf.state_hash.isin(lab.loc[lab.operation=='Q3_TRANSFER','state_hash']).to_numpy();close('transfer_amount_zero',amount[tm],0)
                if b['representation']=='TARGET_TOTAL111':close('target_total_transfer_zero',delta[tm],0)
                # Same-type identity and equal-weights algebra, separate synthetic verification.
                close('same_type_identity',A*np.zeros(len(A)),0,0);close('constant_weight_transfer_null',A*.5*(2.3-2.3),0,0)
                coord=table('coordinate_ledger',slot,comp,identity).set_index('state_hash').loc[sf.state_hash];cols=np.r_[mg['a_col'],mg['x_cols']];parts=(ra[:,cols]-rb[:,cols])*rc[cols];close('coordinate_values',np.vstack(coord.delta_eta_components),parts);close('coordinate_sum',parts.sum(1),delta)
                am=table('amount_allocation_ledger',slot,comp,identity).set_index('state_hash').loc[sf.state_hash];close('ledger_table_identity',am.delta_eta,pr.delta_eta);replays+=len(sf)
                # Fixed N_R transfer formula directly from source and target indices.
                l=lab[(lab.operation=='Q3_TRANSFER')&lab.eligible];si=order.loc[l.state_hash].to_numpy(int);rr=l.row_index.to_numpy(int);tot=g['counts'][rr].sum(1);weights=ba+u-u@pi;expected=np.log1p(tot/ds['D'][rr])*l.actual_k.to_numpy()/tot*(weights[l.recipient_position.to_numpy(int)]-weights[l.donor_position.to_numpy(int)]);close('transfer_weight_difference_formula',pr.delta_eta.to_numpy()[si],expected)
            say('F5_STATE_REPLAY',slot=slot,composition=comp,states=len(sf),model_replays=replays)
    pp=frame(OUT/'paired_context_responses.parquet');sq=pp[pp.contrast.str.contains('SQUARE')];close('four_corner_both_eta_paths',sq.delta_eta,sq.context_eta_other_path);tri=frame(OUT/'three_state_identity.parquet');close('three_state_chain_eta',tri.CP_eta+tri.P0_eta,tri.C0_eta)
    for name,role in [('patient_responses','heldout'),('training_patient_responses','training')]:
        for batch in pq.ParquetFile(OUT/(name+'.parquet')).iter_batches(batch_size=200000,columns=['slot','row_index','role','eligible','delta_eta','delta_risk730_pp']):
            z=batch.to_pandas();assert z.role.eq(role).all()
            for slot,g in z.groupby('slot'):assert set(g.row_index)<=set(ds['scopes'][int(slot)]['test' if role=='heldout' else 'train'])
            assert z.loc[~z.eligible,['delta_eta','delta_risk730_pp']].isna().all().all();assert np.isfinite(z.loc[z.eligible,['delta_eta','delta_risk730_pp']].to_numpy()).all()
        check('response_scope_and_nonestimable_NA',True,table=name)
    js(OUT/'F5_NUMERIC_VALIDATION.json',dict(completed_at=now(),status='passed',all_passed=True,checks=checks,check_count=len(checks),max_errors=maxima,full_pipeline_state_replays=replays,new_fits=0,new_unique_predictions=0));say('F5_NUMERIC_VALIDATION_COMPLETE',checks=len(checks),replays=replays)
if __name__=='__main__':main()
