"""Untouched held-out A diagnostics, paired comparison, then full model freeze."""
from common import *
from c1 import calibration
from sksurv.nonparametric import CensoringDistributionEstimator
def calweights(ytrain,ytest):
    c=CensoringDistributionEstimator().fit(ytrain);w=np.zeros(len(ytest));case=ytest['event']&(ytest['time']<=730.);control=ytest['time']>730.
    w[case]=1/c.predict_proba(ytest['time'][case]);w[control]=1/float(c.predict_proba([730.])[0]);return w
def cvalue(y,r,w):
    a,b=h.pair_matrices(y,r,w);return float(a.sum()/b.sum())
def main():
    index=pd.read_csv(OUT/'model_index.tsv',sep='\t');assert len(index)==180
    d=data();risk=np.zeros((2,3,6,345));brs=np.zeros_like(risk);uno=np.zeros((6,345));calw=np.zeros_like(uno);folds=[];patients=[];replays=[];support=[];corr={}
    for slot,s in enumerate(d['scopes']):
        tr=np.array(s['train']);te=np.array(s['test']);ri=s['repeat'] if slot<25 else 5;ev='development' if slot<25 else 'source';cw=calweights(d['y'][tr],d['y'][te]);calw[ri,te]=cw
        for scope,rows in [('outer',tr)]+[(f'inner{j}',np.array(q['train'])) for j,q in enumerate(json.loads((RUN/'inputs/inner_splits.json').read_text())[str(slot)]['splits'])]:
            raw=d['raw16'][rows];sd=raw.std(0)
            with np.errstate(divide='ignore',invalid='ignore'):corr[f's{slot:02d}_{scope}']=np.corrcoef(raw,rowvar=False)
            for j,name in enumerate(TYPES):
                pr=d['counts'][rows,j]>0
                support.append(dict(slot=slot,scope=scope,type=name,training_n=len(rows),holders=int(pr.sum()),sources=d['patients'].source_id.iloc[rows[pr]].nunique(),count_min=float(d['counts'][rows,j].min()),count_max=float(d['counts'][rows,j].max()),A_min=float(raw[:,j].min()),A_max=float(raw[:,j].max()),P_num_min=float(raw[:,j+16].min()),P_num_max=float(raw[:,j+16].max()),A_zero_variance=bool(sd[j]<=1e-12),P_zero_variance=bool(sd[j+16]<=1e-12)))
        for bi,bg in enumerate(BG):
            for rj,rep in enumerate(REPS):
                path=RUN/f'models/final/s{slot:02d}/{bg}_{rep}.pkl';b=load(path);raw=d['raw16'] if rep=='EXT16' else d['raw'];x=transform(raw,b['state']);inc=x[te]@b['beta'];sv=anchor(b['base_survival'],inc)
                err=float(abs(sv-b['heldout_survival']).max());assert err<1e-10
                met,ew,br=metric(d['y'][tr],d['y'][te],sv);cal=calibration(1-sv[:,-1],d['y'][te],cw)
                risk[bi,rj,ri,te]=1-sv[:,-1];brs[bi,rj,ri,te]=br[:,-1];uno[ri,te]=ew
                folds.append(dict(slot=slot,bg=bg,representation=rep,evaluation=ev,repeat=ri,patients=len(te),**met,**cal))
                replays.append(dict(slot=slot,bg=bg,representation=rep,probability_error=err,status='passed'))
                for k,pi in enumerate(te):patients.append(dict(slot=slot,bg=bg,representation=rep,evaluation=ev,repeat=ri,row_index=int(pi),patient_id=d['patients'].patient_id.iloc[pi],source_id=d['patients'].source_id.iloc[pi],time=float(d['y']['time'][pi]),event=bool(d['y']['event'][pi]),risk730=float(1-sv[k,-1]),AP_increment=float(inc[k]),base_risk730=float(1-b['base_survival'][k,-1]),combined_logH730=float(b['base_logH'][k]+inc[k]),Uno_event_weight=float(ew[k]),IPCW_Brier730=float(br[k,-1]),calibration_weight=float(cw[k])))
        say('A_FOLD_EVALUATED',slot=slot)
    save('A_validation.tsv',folds);save('original_predictions.parquet',patients);save('A_replay_validation.tsv',replays);save('training_type_support.tsv',support);np.savez_compressed(OUT/'training_correlations.npz',**corr)
    pooled=[];summary=[];paired=[];sources=np.asarray(d['patients'].source_id);labels=np.unique(sources);srcidx=np.searchsorted(labels,sources)
    for bi,bg in enumerate(BG):
        for ev,rr in [('development',range(5)),('source',[5])]:
            vals=[]
            for rj,rep in enumerate(REPS):
                records=[]
                for ri in rr:
                    r=risk[bi,rj,ri];cal=calibration(r,d['y'],calw[ri]);record=dict(bg=bg,representation=rep,evaluation=ev,repeat=ri,C730=cvalue(d['y'],r,uno[ri]),Brier730=float(brs[bi,rj,ri].mean()),**cal);pooled.append(record);records.append(record)
                summary.append(dict(bg=bg,representation=rep,evaluation=ev,C730=float(np.mean([x['C730'] for x in records])),Brier730=float(np.mean([x['Brier730'] for x in records])),calibration_intercept=float(np.mean([x['calibration_intercept'] for x in records])),calibration_slope=float(np.mean([x['calibration_slope'] for x in records])),repeats=len(records),interpretation='per_repeat_OOF_risk_and_patient_training_fold_censor_weights; average_repeat_metrics'))
            for sampling in ['patient','source_cluster']:
                rng=np.random.default_rng(CFG['seeds']['bootstrap']);n=345 if sampling=='patient' else len(labels);counts=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float);mult=counts if sampling=='patient' else counts[:,srcidx]
                bootstrapC=np.zeros((3,2000));bootstrapB=np.zeros_like(bootstrapC)
                for rj in range(3):
                    for ri in rr:
                        a,b=h.pair_matrices(d['y'],risk[bi,rj,ri],uno[ri]);num=np.einsum('bi,ij,bj->b',mult,a,mult,optimize=True);den=np.einsum('bi,ij,bj->b',mult,b,mult,optimize=True)
                        bootstrapC[rj]+=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)/len(rr);bootstrapB[rj]+=mult@brs[bi,rj,ri]/mult.sum(1)/len(rr)
                for lhs,rhs in [(1,0),(2,1),(2,0)]:
                    for metric_name,arr in [('C730',bootstrapC),('Brier730',bootstrapB)]:
                        v=arr[lhs]-arr[rhs];ok=np.isfinite(v)
                        paired.append(dict(bg=bg,evaluation=ev,comparison=REPS[lhs]+'-'+REPS[rhs],metric=metric_name,resampling=sampling,mean_bootstrap_delta=float(v[ok].mean()),CI_low=float(np.quantile(v[ok],.025)),CI_high=float(np.quantile(v[ok],.975)),valid_replicates=int(ok.sum()),bootstrap_replicates=2000,conditional_on_frozen_fits=True,statistical_equivalence_margin='not_prespecified_no_equivalence_claim'))
            say('A_POOLED_AND_PAIRED',bg=bg,evaluation=ev)
    save('A_pooled_validation.tsv',pooled);save('A_summary.tsv',summary);save('A_paired_comparisons.tsv',paired)
    np.savez_compressed(RUN/'inputs/original_prediction_arrays.npz',risk730=risk,Brier730=brs,Uno_weights=uno,calibration_weights=calw)
    files=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sorted((RUN/'models').rglob('*.pkl'))]
    for row in index.itertuples():assert sha(row.path)==row.sha256
    js(RUN/'locks/MODEL_FREEZE.json',dict(frozen_at=now(),phases_C0_C1_passed=True,new_final_AP_fits=120,new_inner_AP_fits=1440,final_model_views=180,all_doses_use_same_final_fit=True,files=files,inner_splits_sha256=sha(RUN/'inputs/inner_splits.json'),inner_backbone_rule_sha256=sha(RUN/'protocol/INNER_BACKBONE_RULE.json'),A_validation_sha256=sha(OUT/'A_validation.tsv'),prediction_performance_not_a_tuning_gate=True))
    js(OUT/'C1_COMPLETE.json',dict(status='passed',completed_at=now(),new_final_AP_fits=120,final_views=180,scope_audit_passed=True,A_diagnostics_completed=True,max_prediction_replay_error=max(x['probability_error'] for x in replays),models_frozen=True))
    say('C1_COMPLETE',final_views=180,new_final_AP_fits=120)
if __name__=='__main__':main()
