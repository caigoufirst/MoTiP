"""Joint AP fits for each fold, original correct inner scopes; no backbone fits."""
from representation import *

def sameold(a,b):
    for k in ['training_rows','keep','mean','scale','penalty']:assert np.array_equal(a[k],b[k]),k
def rankrows(ds,slot,tr,stage,rep,raw,st):
    rows=[];xx=transform110(raw,st)[tr];sing=np.linalg.svd(xx,compute_uv=False);rank=np.linalg.matrix_rank(xx);cor=np.corrcoef(xx,rowvar=False) if xx.shape[1]>1 else np.zeros((1,1));np.fill_diagonal(cor,0)
    rows.append(dict(slot=slot,fit_scope=stage,representation=rep,composition='ALL_JOINT_AP',n_training=len(tr),columns=xx.shape[1],rank=int(rank),nullity=xx.shape[1]-rank,min_singular=float(sing[-1]),max_abs_correlation=float(np.nanmax(abs(cor))),singular_values=json.dumps(sing.tolist()),interpretation='ridge retains all new columns; correlated directions not independent member mechanisms'))
    for g in st['groups']:
        cols=g['x_cols'];x=raw[np.ix_(tr,cols)];x=x-x.mean(0);sv=np.linalg.svd(x,compute_uv=False) if len(cols) else np.array([]);rank=np.linalg.matrix_rank(x) if len(cols) else 0
        rows.append(dict(slot=slot,fit_scope=stage,representation=rep,composition=g['composition'],n_training=len(tr),columns=len(cols),rank=int(rank),nullity=len(cols)-rank,min_singular=float(sv[-1]) if len(sv) else None,max_abs_correlation=None,singular_values=json.dumps(sv.tolist()),interpretation='K=1 amount only' if not len(cols) else 'allocation block rank; common block scaling; no PCA or arbitrary column deletion'))
    return rows

def main():
    assert read(OUT/'F1_COUNT_IDENTITY_COMPLETE.json')['all_passed'];ds=dataset();offsets=read(RUN/'inputs/offset_index.json');inners=read(RUN/'inputs/inner_splits.json')
    manifest=[];scores=[];attempts=[];models=[];evaluations=[];projection=[];weights=[];ranks=[];originals=[];reuse=[];metriccache={};innerindexes=[]
    def record(slot,bg,rep,stage,fid,mode,tr,va,off,lam,path,gradient=None):manifest.append(dict(slot=slot,background=bg,representation=rep,fit_stage=stage,fit_id=fid,new_or_reused=mode,training_rows_hash=rh(tr),validation_rows_hash=rh(va),offset_hash=ah(off),lambda_value=float(lam),status='success',asset_path=str(path),asset_sha256=sha(track(path)),gradient_inf=gradient))
    def fit(slot,bg,rep,stage,raw,st,rows,offset,lam,validation,inner=None):
        path=RUN/f'models/s{slot}_{bg}_{rep}_{stage}{inner if inner is not None else ""}_lambda{float(lam)}.pkl'
        event=dict(slot=slot,background=bg,representation=rep,stage=stage,inner=inner,lambda_value=float(lam),started_at=now(),status='started');attempts.append(event);js(OUT/'fit_attempts.json',attempts)
        try:
            x=transform110(raw,st);m=methods.RidgeCox(lam).fit(x[rows],ds['y'][rows],st['penalty'],offset)
            assert np.all(m.coef_[st.get('zero_design_positions',[]) ]==0)
            event.update(status='success',completed_at=now(),gradient_inf=float(m.gradient_inf_),optimizer_iterations=m.n_iter_,newton_polished=m.polished_)
        except Exception as ex:event.update(status='failed',completed_at=now(),error=repr(ex));js(OUT/'fit_attempts.json',attempts);raise
        dump(path,dict(model=m,state=st,beta=m.coef_,training_rows=rows,validation_rows=validation,training_offset=offset,slot=slot,bg=bg,representation=rep,lambda_value=float(lam)));js(OUT/'fit_attempts.json',attempts)
        record(slot,bg,rep,stage,f'{slot}_{bg}_{rep}_{stage}{inner}_lambda{lam}','new',rows,validation,offset,lam,path,m.gradient_inf_);return m,path
    for slot in SLOTS:
        s=ds['scopes'][slot];tr=np.array(s['train']);te=np.array(s['test']);split=inners[str(slot)]['splits'];canreuse=inners[str(slot)]['C23_exact_identity']
        for bg in BG:
            oldpath=C23/f'models/final/s{slot}/{bg}_OLD9.pkl';old=load(oldpath)
            candidate_reps=REPS;sc={rep:np.zeros((4,3)) for rep in candidate_reps};innerpaths={rep:{} for rep in candidate_reps}
            for j,q in enumerate(split):
                a=np.array(q['train']);v=np.array(q['validation']);off=load(offsets[str(slot)][bg][j]['receipt_path']);assert np.array_equal(off['training_rows'],a) and np.array_equal(off['validation_rows'],v)
                for rep in candidate_reps:
                    raw,st=fit_state(ds,slot,a,rep);x=transform110(raw,st);ranks+=[dict(background=bg,**r) for r in rankrows(ds,slot,a,f'inner{j}',rep,raw,st)]
                    for li,lam in enumerate(LAM):
                        m,path=fit(slot,bg,rep,'inner',raw,st,a,off['train_offset'],lam,v,j)
                        sv=anchor(off['base_survival'],x[v]@m.coef_);met,_,_=metric(ds['y'][a],ds['y'][v],sv);sc[rep][li,j]=met['C730'];innerpaths[rep][j,li]=str(path);scores.append(dict(slot=slot,background=bg,representation=rep,inner=j,lambda_value=float(lam),**met,used_outer_heldout=False))
                say('F2_INNER_SCOPE_DONE',slot=slot,background=bg,inner=j,actual_new_fits=len(attempts))
            bundles={};chosen={}
            for rep in candidate_reps:
                li,decision=oneSE(sc[rep]);lam=LAM[li];chosen[rep]=li
                for z,l in enumerate(LAM):scores.append(dict(slot=slot,background=bg,representation=rep,inner='selection',lambda_value=float(l),mean_C730=decision['means'][z],paired_loss=decision['paired_loss'][z],paired_SE=decision['paired_SE'][z],eligible_one_SE=bool(decision['eligible'][z]),selected=z==li,used_outer_heldout=False))
                raw,st=fit_state(ds,slot,tr,rep);ranks+=[dict(background=bg,**r) for r in rankrows(ds,slot,tr,'outer_final',rep,raw,st)]
                m,path=fit(slot,bg,rep,'final',raw,st,tr,old['training_offset'],lam,te);b=dict(beta=m.coef_,model=m,state=st,training_rows=tr,test_rows=te,training_offset=old['training_offset'],base_survival=old['base_survival'],bone_path=old['bone_path'],lambda_value=float(lam))
                b.update(inner_selection=dict(scores=sc[rep],selected_index=li,decision=decision));bundles[rep]=b
                for j in range(3):innerindexes.append(dict(slot=slot,background=bg,representation=rep,inner=j,selected_lambda=float(lam),asset_path=innerpaths[rep][j,li],asset_sha256=sha(innerpaths[rep][j,li]),interpretation='overlapping training-scope sensitivity, not independent validation'))
            for rep in REPS:
                b=bundles[rep];raw,st=fit_state(ds,slot,tr,rep)
                x=transform110(raw,b['state']);inc=x@b['beta'];sv=anchor(b['base_survival'],inc[te]);base=np.empty(len(raw));base[tr]=b['training_offset'];base[te]=np.log(-np.log(b['base_survival'][:,-1]));sall=np.exp(-np.exp(base+inc));sall[te]=sv[:,-1]
                braw,eff=effective(b['state'],b['beta']);identity=f'{bg}/{rep}/slot{slot}';b.update(model_identity=identity,slot=slot,bg=bg,representation=rep,raw_coefficients=braw,effective_groups=eff,original_raw=raw,original_increment=inc,base_logH730=base,original_survival730=sall,heldout_survival=sv,freeze_candidate_selection='original five compositions; no inner reselection',source_asset=None)
                path=RUN/f'models/s{slot}_{bg}_{rep}_frozen.pkl';dump(path,b);mi=dict(slot=slot,background=bg,representation=rep,model_identity=identity,path=str(path),sha256=sha(path),lambda_value=float(b['lambda_value']),raw_columns=st['raw_dimension'],retained_columns=len(st['keep']),backbone_path=b['bone_path'],backbone_sha256=sha(track(b['bone_path'])),training_rows_hash=rh(tr),heldout_rows_hash=rh(te));models.append(mi)
                met,ew,br=metric(ds['y'][tr],ds['y'][te],sv);cal=calibration(1-sv[:,-1],ds['y'][te],calweights(ds['y'][tr],ds['y'][te]));num,den=pair_matrices(ds['y'][te],1-sv[:,-1],ew);metriccache[identity]=dict(rows=te,Cnum=num,Cden=den,brier_grid=br,IBS_patient=np.trapezoid(br,GRID,axis=1)/(GRID[-1]-GRID[0]),original_fold_weight=len(te)/185)
                evaluations.append(dict(slot=slot,model_identity=identity,background=bg,representation=rep,training_n=len(tr),heldout_n=len(te),training_sources=ds['co'].source_id.iloc[tr].nunique(),heldout_sources=ds['co'].source_id.iloc[te].nunique(),heldout_events=int(ds['y'][te]['event'].sum()),fixed_fold_weight=len(te)/185,lambda_value=float(b['lambda_value']),**met,**cal,heldout_used_for_selection=False,validation_label=CFG['selection']['confirmation_status']))
                for i in range(len(raw)):originals.append(dict(slot=slot,model_identity=identity,background=bg,representation=rep,row_index=i,patient_id=ds['co'].patient_id.iloc[i],source_id=ds['co'].source_id.iloc[i],role='heldout' if i in set(te) else 'training',risk730=float(1-sall[i]),base_logH730=float(base[i]),original_increment=float(inc[i]),status='source_group_holdout' if i in set(te) else 'AP_in_sample_on_crossfit_background_offset'))
                for j,col in enumerate(st['raw_columns'][:st['raw_dimension']]):
                    pos=np.flatnonzero(st['keep']==j);projection.append(dict(slot=slot,background=bg,representation=rep,coordinate=col,raw_column=j,block='original_AP' if j<18 else 'amount' if j<23 else 'allocation',retained=bool(len(pos)),retained_position=int(pos[0]) if len(pos) else None,training_mean=float(st['mean'][pos[0]]) if len(pos) else None,training_scale=float(st['scale'][pos[0]]) if len(pos) else None,standardized_coefficient=float(b['beta'][pos[0]]) if len(pos) else None,effective_raw_coefficient=float(braw[j]),scaling='legacy original18' if j<18 else 'population SD per A' if j<23 else 'one common block scale per composition, no whitening/PCA'))
                for g in eff:
                    for key,bm,pi,u in zip(g['keys'],g['b_m'],g['pi'],g['u']):weights.append(dict(slot=slot,background=bg,representation=rep,model_identity=identity,composition=g['composition'],canonical_key=key,effective_subtype_weight=float(bm),effective_amount_coefficient=float(g['beta_A']),effective_allocation_u=float(u),training_mass_reference=float(pi),contrast_identifiability='K1_amount_only' if len(g['keys'])==1 else 'conditional ridge representation; see rank audit'))
            say('F2_BACKGROUND_DONE',slot=slot,background=bg,new_fit_attempts=len(attempts),selected_lambdas={rep:LAM[li] for rep,li in chosen.items()})
    assert len(attempts)==156 and sum(a['stage']=='inner' for a in attempts)==144 and sum(a['stage']=='final' for a in attempts)==12 and all(a['status']=='success' for a in attempts)
    save('training_manifest.tsv',manifest);save('inner_selection.tsv',scores);save('A_EVALUATION.tsv',evaluations);save('representation_projection.tsv',projection);save('model_rank_audit.tsv',ranks);save('subtype_weights.tsv',weights);save('original_predictions.parquet',originals);save('model_index.tsv',models);save('inner_model_index.tsv',innerindexes);js(OUT/'MATCH9_REUSE_IDENTITY.json',reuse);dump(OUT/'A_metric_cache.pkl',metriccache)
    priorcache=load(MEMBERS/'results/A_metric_cache.pkl');priorA=frame(MEMBERS/'results/A_EVALUATION.tsv');refeval=[]
    for slot in SLOTS:
        for bg in BG:
            for rep in ['OLD9','TRI_COMPOSITION110']:
                identity=f'{bg}/{rep}/slot{slot}';q=priorcache[identity].copy();q['original_fold_weight']=len(q['rows'])/185;metriccache[identity]=q
                z=priorA[(priorA.slot==slot)&(priorA.background==bg)&(priorA.representation==rep)].iloc[0].to_dict();z['fixed_fold_weight']=len(q['rows'])/185;z['reference_only']=True;refeval.append(z)
    dump(OUT/'A_metric_cache.pkl',metriccache);save('A_reference_evaluation.tsv',refeval)
    evaluations.extend(refeval);save('A_EVALUATION.tsv',evaluations)
    A=pd.DataFrame(evaluations);summary=[]
    for (bg,rep),z in A.groupby(['background','representation'],sort=False):
        w=z.fixed_fold_weight.to_numpy();assert abs(w.sum()-1)<1e-12;summary.append(dict(background=bg,representation=rep,n_unique_heldout=185,folds=3,weight_rule='fixed prescribed heldout_n/185',**{c:float(z[c]@w) for c in ['C730','Brier730','IBS','calibration_intercept','calibration_slope']}))
    save('A_fixed_weight_summary.tsv',summary)
    freeze=dict(frozen_at=now(),models=models,files=[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'models').glob('*.pkl'))],actual_new_inner_AP_fits=144,actual_new_final_AP_fits=12,new_backbone_fits=0,failed_fits=0,MATCH9_new_fits=0,backbone_new_fits=0,design_lock_sha256=sha(OUT/'DESIGN_LOCK.json'),dataset_sha256=sha(RUN/'inputs/dataset.pkl'),preprocessing_sha256=sha(OUT/'representation_projection.tsv'),original_predictions_sha256=sha(OUT/'original_predictions.parquet'),A_evaluation_sha256=sha(OUT/'A_EVALUATION.tsv'),all_doses_share_models=True,heldout_selection=False,stop_after='F5')
    js(OUT/'MODEL_FREEZE.json',freeze);js(RUN/'locks/MODEL_FREEZE.json',freeze);js(OUT/'F2_COMPLETE.json',dict(completed_at=now(),actual_new_inner_AP_fits=144,actual_new_final_AP_fits=12,new_backbone_fits=0,failed_fits=0,frozen=True,model_views=12));say('F2_FROZEN',new_inner=144,new_final=12,views=12)
if __name__=='__main__':main()
