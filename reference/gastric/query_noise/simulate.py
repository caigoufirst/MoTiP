"""S3 patient-streamed, pre-locked Gaussian responses, all original prefixes."""
from common import *
from decoder import prepare,apply
from recover_legacy import recover
from noise import generate

def summarize(ans,beta,lo,hi,ident,coeff,families):
    """Family-weighted summaries and per-replicate metrics; truth only enters here."""
    truth=np.sign(coeff).T[:,:,None];actual=coeff.T[:,:,None];w=family_weights(families)
    determined=np.isin(ans,[-1,0,1]);correct=ans==truth
    score=np.sum(correct*w[None,:,None],axis=1)
    cover=np.sum(determined*w[None,:,None],axis=1)
    uncertain=np.sum((ans==2)*w[None,:,None],axis=1)
    nonident=np.sum((ans==3)*w[None,:,None],axis=1)
    nonstruct=np.isin(families,['abundance','low_order','null']);fw=w*nonstruct;fw/=fw.sum()
    fpr=np.sum(np.isin(ans[2],[-1,1])*fw[:,None],axis=0)
    rows=[]
    for k,factor in enumerate(FACTORS):
        zeros=(truth[k,:,0]==0);zw=w*zeros;zw/=zw.sum()
        nz=(truth[k,:,0]!=0);nw=w*nz;nw/=nw.sum()
        confusion=np.sum(((ans[k]==-truth[k])&nz[:,None])*nw[:,None],axis=0)
        ci=((lo[k]<=actual[k])&(hi[k]>=actual[k]))
        error=beta[k]-actual[k]
        sq=np.mean(np.sum(error**2*w[:,None],axis=0)) if ident[k] else np.nan
        rows.append(dict(factor=factor,accuracy=float(score[k].mean()),algebraic_identifiability=float(ident[k]),
             determined_coverage=float(cover[k].mean()),conditional_accuracy=float(score[k].sum()/cover[k].sum()) if cover[k].sum() else np.nan,
             uncertain_fraction=float(uncertain[k].mean()),nonidentifiable_fraction=float(nonident[k].mean()),
             near_zero_fraction=float(np.mean(np.sum((ans[k]==0)*w[:,None],axis=0))),
             true_zero_identification=float(np.mean(np.sum((ans[k]==0)*zw[:,None],axis=0))),
             sign_confusion=float(confusion.mean()),false_structure_claim_rate=float(fpr.mean()) if k==2 else np.nan,
             coefficient_mse=sq,coefficient_RMSE=float(np.sqrt(sq)) if ident[k] else np.nan,
             coefficient_bias=float(np.mean(np.sum(error*w[:,None],axis=0))) if ident[k] else np.nan,
             coefficient_CI_coverage=float(np.mean(np.sum(ci*w[:,None],axis=0))) if ident[k] else np.nan,
             coefficient_estimation_vectors=int(ident[k])*ans.shape[-1]*ans.shape[1],
             coefficient_estimation_patients=int(ident[k])))
    rep=np.stack([score[2],cover[2],fpr,uncertain[2],nonident[2]])
    return rows,rep

def main():
    check_locks();assert read(OUT/'S2_COMPLETE.json')['passed']
    dl=read(OUT/'OBSERVATION_LOCK.json')['designs'];sl=read(OUT/'SHARED_STATE_ALIAS_LOCK.json')['states']
    states={s['canonical_physical_state_id']:s for s in sl}
    js(OUT/'S3_START.json',dict(at=now(),design_lock_sha256=sha(OUT/'S1_COMPLETE.json'),
        code_lock_sha256=sha(OUT/'CODE_LOCK.json'),decoder_acceptance_sha256=sha(OUT/'S2_COMPLETE.json'),
        first_experimental_noise_generation_follows_this_receipt=True))
    pl=read(OUT/'PATIENT_LOCK.json');ids=sorted(pl['full30']);t,coeff,families=teachers();nr=512
    replicate=np.full((len(ids),4,5,8,5,nr),np.nan)
    summary=[];solvers=[];ledger=[];nstate=0;nbase=0;preparecalls=0;svdcalls=0;zerocalls=0
    for pi,pid in enumerate(ids):
        rules=[]
        designs=[d for d in dl if d['patient_id']==pid]
        baseline=designs[0]['baseline_id'];stateids=[baseline]+sorted({s for d in designs for s in d['state_ids']})
        ix={s:i for i,s in enumerate(stateids)}
        z=generate(pid,t.teacher_id.to_numpy(str),stateids,nr)
        dx=np.array([states[s]['delta_X'] for s in stateids]);mu=dx@coeff.T
        eps=z-z[0:1];assert np.array_equal(eps[0],np.zeros_like(eps[0]))
        nstate+=(len(stateids)-1);nbase+=1
        n=len(designs)
        ansall=np.empty((n,8,3,15,nr),np.int8)
        bmean=np.empty((n,3,15));bnoise=np.empty((n,3,15,nr));V=np.empty((n,3,3));identall=np.empty((n,3),bool)
        localreps=[]
        for di,d in enumerate(designs):
            X=np.array(d['X'],float).reshape(-1,3);m=len(X);C=np.eye(m)+np.ones((m,m));p=prepare(X,C);preparecalls+=1;svdcalls+=int(m>0)
            indexes=[ix[s] for s in d['state_ids']]
            y0=mu[indexes].reshape(m,15);en=eps[indexes].reshape(m,15*nr)
            bm=p['H']@y0;bn=(p['H']@en).reshape(3,15,nr)
            bmean[di]=bm;bnoise[di]=bn;V[di]=p['V'];identall[di]=p['identifiable']
            lx=np.array(d['legacy_X'],float).reshape(-1,3)
            old=recover(lx,lx@coeff.T);zerocalls+=1
            per_sigma=[]
            for si,sigma in enumerate(SIGMAS):
                if si==0:
                    beta=np.repeat(old['beta'][:,:,None],nr,axis=2)
                    ans=np.repeat(np.where(np.isfinite(old['answers']),old['answers'],3).astype(np.int8)[:,:,None],nr,axis=2)
                    lo=beta.copy();hi=beta.copy();ident=old['identifiable']
                else:
                    # GLS has only X, numeric y and known sigma; truth is absent from this interface.
                    y=(y0[:,:,None]+sigma*eps[indexes]).reshape(m,15*nr)
                    b,a,l,h=apply(p,y,sigma)
                    beta=b.reshape(3,15,nr);ans=a.reshape(3,15,nr);lo=l.reshape(3,15,nr);hi=h.reshape(3,15,nr);ident=p['identifiable']
                ansall[di,si]=ans
                sm,rep=summarize(ans,beta,lo,hi,ident,coeff,families)
                per_sigma.append(rep)
                meta={k:d[k] for k in ['patient_id','source_id','method','seed','prefix']};meta.update(sigma=float(sigma),sigma_index=si)
                for row in sm:summary.append(dict(meta,**row))
                for k,factor in enumerate(FACTORS):
                    for j,row in enumerate(t.itertuples()):
                        ar=ans[k,j];err=beta[k,j]-coeff[j,k]
                        rules.append(dict(meta,factor=factor,teacher_id=row.teacher_id,family=row.family,
                            algebraic_identifiable=bool(ident[k]),correct=float(np.mean(ar==np.sign(coeff[j,k]))),
                            negative=float(np.mean(ar==-1)),near_zero=float(np.mean(ar==0)),positive=float(np.mean(ar==1)),
                            uncertain=float(np.mean(ar==2)),nonidentifiable=float(np.mean(ar==3)),
                            coefficient_bias=float(err.mean()) if ident[k] else np.nan,
                            coefficient_mse=float(np.mean(err**2)) if ident[k] else np.nan,
                            coefficient_CI_coverage=float(np.mean((lo[k,j]<=coeff[j,k])&(hi[k,j]>=coeff[j,k]))) if ident[k] else np.nan))
            localreps.append(np.stack(per_sigma))
            solvers.append(dict(design_id=d['design_id'],patient_id=pid,method=d['method'],seed=d['seed'],prefix=d['prefix'],
                                rank=p['rank'],condition_number=p['condition'],retained_condition=p['retained_condition'],
                                singular_values=canon(p['singular_values'].tolist()),coordinate_residuals=canon(p['coordinate_residual'].tolist()),
                                A_identifiable=bool(p['identifiable'][0]),L_identifiable=bool(p['identifiable'][1]),T_identifiable=bool(p['identifiable'][2]),
                                unique_nonbaseline_observations=m,zero_factor_rows=int(np.sum(np.all(X==0,axis=1))),
                                T_SE_sigma1=float(np.sqrt(max(p['V'][2,2],0))) if p['identifiable'][2] else np.nan))
        localreps=np.stack(localreps)
        for mi,method in enumerate(METHODS):
            for prefix in range(1,6):
                take=[i for i,d in enumerate(designs) if d['method']==method and d['prefix']==prefix]
                if take:replicate[pi,mi,prefix-1]=localreps[take].mean(axis=0)
        out=RUN/'datasets'/pid;out.mkdir(exist_ok=True)
        pd.DataFrame(rules).to_parquet(out/'RULE_SUMMARY.parquet',index=False,compression='zstd')
        np.savez_compressed(out/'STATE_NOISE.npz',state_ids=np.array(stateids),teacher_ids=t.teacher_id.to_numpy(str),
                            delta_X=dx,true_delta_g=mu,standard_normal=z,replicate_indices=np.arange(nr))
        np.savez_compressed(out/'RECOVERY.npz',design_ids=np.array([d['design_id'] for d in designs]),
                            beta_mean=bmean,beta_noise_unit=bnoise,covariance_unit=V,identifiable=identall,answers=ansall,sigmas=SIGMAS)
        ledger.append(dict(patient_id=pid,unique_nonbaseline_states=len(stateids)-1,baseline_states=1,design_prefixes=n,
            gaussian_standard_normal_draws=z.size,new_positive_noise_delta_response_values=(len(stateids)-1)*15*nr*7,
            coefficient_mapping_preparations=n,coefficient_mapping_SVD_solves=sum(len(d['X'])>0 for d in designs),legacy_anchor_SVD_solves=n,
            positive_noise_coefficient_vectors=n*15*nr*7,positive_noise_factor_answers=n*15*nr*7*3,
            zero_noise_unique_coefficient_vectors=n*15,zero_noise_answers_deterministic_replicated=True,
            state_file=str((out/'STATE_NOISE.npz').relative_to(RUN)),recovery_file=str((out/'RECOVERY.npz').relative_to(RUN))))
        log('S3_PATIENT_COMPLETE',patient=pid,states=len(stateids),design_prefixes=n,
            peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    np.savez_compressed(RUN/'datasets/REPLICATE_METRICS.npz',values=replicate,patient_ids=np.array(ids),methods=np.array(METHODS),
                        sigmas=SIGMAS,metrics=np.array(['T_accuracy','T_determined_coverage','T_false_structure_claim_rate','T_uncertain','T_nonidentifiable']))
    save('PATIENT_SEED_NOISE_SUMMARY.parquet',summary)
    save('GLS_SOLVERS.tsv',solvers);save('SIMULATION_LEDGER.tsv',ledger)
    finish('S3',patients=30,L_patients=25,full_designs=335,GLS_mapping_preparations=preparecalls,GLS_mapping_SVD_solves=svdcalls,legacy_anchor_SVD_solves=zerocalls,
           unique_nonbaseline_states=nstate,shared_baseline_states=nbase,new_positive_noise_delta_response_values=nstate*15*nr*7,
           positive_noise_coefficient_vectors=preparecalls*15*nr*7,positive_noise_factor_answers=preparecalls*15*nr*7*3,
           new_physical_masks=0,new_graph_reconstruction=0,new_tissue_edits=0,new_OS_forwards=0,
           new_survival_or_representation_training=0,new_auxiliary_predictor_training=0)
if __name__=='__main__':main()
