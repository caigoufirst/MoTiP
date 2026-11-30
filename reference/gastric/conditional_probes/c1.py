from common import *
from backbone_offsets import split,config,inner_fixed,audit_model,audit_outer
from scipy.special import expit
from scipy.optimize import minimize
from sksurv.nonparametric import CensoringDistributionEstimator
def calibration(risk,y,w):
    z=np.log(np.clip(risk,1e-6,1-1e-6)/(1-np.clip(risk,1e-6,1-1e-6)));x=np.c_[np.ones(len(z)),z];label=(y['event']&(y['time']<=730.)).astype(float)
    def fun(b):
        eta=x@b;return float(np.sum(w*(np.logaddexp(0,eta)-label*eta))/w.sum()),x.T@(w*(expit(eta)-label))/w.sum()
    res=minimize(fun,[0.,1.],jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000});gradient=float(abs(fun(res.x)[1]).max())
    assert np.isfinite(res.x).all() and gradient<1e-6
    return dict(calibration_intercept=float(res.x[0]),calibration_slope=float(res.x[1]),calibration_gradient=gradient,calibration_diagnostic_only=True)
def worker(slot):
    d=data();s=d['scopes'][slot];tr=np.asarray(s['train']);te=np.asarray(s['test']);grouped=slot>=25
    inner=json.loads((RUN/'inputs/inner_splits.json').read_text())[str(slot)]['splits'];scores=[];prov=[];audit=[];final=[]
    for bg in BG:
        old=old_bundle(d,slot,bg);audit+=audit_outer(d,slot,bg,old)
        raw9=d['raw'];raw16=d['raw16'];off=[]
        for j,q in enumerate(inner):
            a=np.array(q['train']);v=np.array(q['validation']);seed=CFG['seeds']['inner_split']+100003*slot+1009*j
            bone=inner_fixed(d,a,v,seed,bg,grouped,te,v)
            for record in bone['provenance']:
                prov.append(dict(slot=slot,bg=bg,inner=j,origin='necessary_rebuild_fixed_registered_original_configuration',**record))
                forbidden=set(te)|set(v)
                if record['role']=='AP_inner_training_crossfit':forbidden|=set(record['validation_rows'])
                audit+=audit_model(record['model_path'],record['training_rows'],forbidden)
            off.append(bone)
        for rep,raw in [('MATCH9',raw9),('EXT16',raw16)]:
            arr=[]
            for j,q in enumerate(inner):
                a=np.array(q['train']);v=np.array(q['validation']);st=state(raw,a);x=transform(raw,st);bone=off[j];cs=[]
                for lam in LAM:
                    model=h.RidgeCox(lam).fit(x[a],d['y'][a],st['penalty'],bone['train_offset']);inc=model.predict(x[v]);sv=anchor(bone['base_survival'],inc);met,ew,br=metric(d['y'][a],d['y'][v],sv)
                    assert np.isfinite(met['C'])
                    cs.append(met['C']);scores.append(dict(slot=slot,bg=bg,representation=rep,inner=j,lambda_value=lam,C730=met['C'],Brier730=met['Brier_730'],gradient_inf=model.gradient_inf_,training_n=len(a),validation_n=len(v),status='success',feature_count=len(st['keep'])))
                    dump(RUN/f'models/AP_inner/s{slot:02d}/{bg}/{rep}/i{j}_lambda{lam}.pkl',dict(model=model,state=st,training_rows=a,validation_rows=v,inner_offset_path=bone['model_path'],training_offset=bone['train_offset'],selection_score=met['C']))
                arr.append(cs)
            sc=np.array(arr).T;means=sc.mean(1);best=max(range(4),key=lambda k:(means[k],LAM[k]));diff=sc[best]-sc;se=diff.std(1,ddof=1)/np.sqrt(3);eligible=diff.mean(1)<=se+1e-12;chosen=max(np.flatnonzero(eligible),key=lambda k:LAM[k]);lam=LAM[chosen]
            for k,l in enumerate(LAM):scores.append(dict(slot=slot,bg=bg,representation=rep,inner='selection',lambda_value=l,mean_C730=means[k],mean_paired_loss=diff[k].mean(),paired_SE=se[k],eligible_one_SE=bool(eligible[k]),selected=bool(k==chosen),status='success'))
            st=state(raw,tr);x=transform(raw,st);model=h.RidgeCox(lam).fit(x[tr],d['y'][tr],st['penalty'],old['train_offset']);beta=model.coef_;inc=model.predict(x[te]);sv=anchor(old['base_survival'],inc)
            assert np.max(abs((raw[te]-st['raw_mean'])@rawcoef(st,beta,raw.shape[1])-inc))<1e-10
            bundle=dict(model=model,beta=beta,state=st,training_rows=tr,test_rows=te,training_offset=old['train_offset'],base_survival=old['base_survival'],base_logH=old['validation_offset'],heldout_survival=sv,increment=inc,lambda_value=lam,bg=bg,representation=rep,slot=slot,types=OLDTYPES if rep=='MATCH9' else TYPES,raw_coefficients=rawcoef(st,beta,raw.shape[1]),inner_selection=dict(scores=sc,selected_index=int(chosen),eligible=eligible),bone_path=old['bone_path'],fit_count_for_B=1)
            path=RUN/f'models/final/s{slot:02d}/{bg}_{rep}.pkl';dump(path,bundle);final.append(dict(slot=slot,bg=bg,representation=rep,path=str(path),sha256=sha(path),lambda_value=lam,gradient_inf=model.gradient_inf_,feature_count=len(st['keep'])))
        st=old['state'];raw=raw9;x=transform(raw,st);inc=x[te]@old['beta'];sv=anchor(old['base_survival'],inc)
        olds=dict(beta=old['beta'],state=st,training_rows=tr,test_rows=te,training_offset=old['train_offset'],base_survival=old['base_survival'],base_logH=old['validation_offset'],heldout_survival=sv,increment=inc,lambda_value=old['lambda_value'],bg=bg,representation='OLD9',slot=slot,types=OLDTYPES,raw_coefficients=rawcoef(st,old['beta'],18),bone_path=old['bone_path'],AP_path=old['AP_path'],fit_count_for_B=0)
        path=RUN/f'models/final/s{slot:02d}/{bg}_OLD9.pkl';dump(path,olds);final.append(dict(slot=slot,bg=bg,representation='OLD9',path=str(path),sha256=sha(path),lambda_value=old['lambda_value'],feature_count=len(st['keep'])))
    save(f'training_selection_s{slot:02d}.tsv',scores)
    js(RUN/f'inputs/offset_provenance_s{slot:02d}.json',prov);save(f'training_scope_audit_s{slot:02d}.tsv',audit)
    js(RUN/f'inputs/worker_s{slot:02d}_inputs.json',h.INPUTS)
    js(RUN/f'locks/final_s{slot:02d}.json',dict(slot=slot,completed_at=now(),models=final,new_final_AP_fits=4,inner_AP_fits=48))
    say('C1_FOLD_TRAINED',slot=slot,models=6,new_final_fits=4)
    return final
def setup():
    d=data();inners={};rules={}
    for bg in BG:rules[bg]=config(bg)
    for slot,s in enumerate(d['scopes']):
        seed=CFG['seeds']['inner_split']+1009*slot
        inners[str(slot)]=dict(seed=seed,rule='StratifiedGroupKFold3' if slot>=25 else 'StratifiedKFold3',splits=split(d,s['train'],seed,slot>=25),training_rows=s['train'],outer_test=s['test'])
    js(RUN/'inputs/inner_splits.json',inners)
    js(RUN/'protocol/INNER_BACKBONE_RULE.json',dict(locked_at=now(),configurations=rules,rule='T rank4 lambda0.003 area; CT first preregistered CT_WEAK_LOCAL_ON candidate (strongest fusion/local regularization); fixed independent of every new inner-validation outcome',selection='no new backbone tuning',outer_final_backbones='exact corresponding original frozen backbone',inner_offsets='necessary original-method reconstruction because new seeded inner scopes differ from caches',AP_inner_source_groups=True,internal_clinical_crossfit='original patient-stratified procedure within allowed scope; no ancestor held-out patient/source',inner_seed_base=CFG['seeds']['inner_split']))
    say('C1_RULES_AND_SPLITS_LOCKED',scopes=30,configurations=rules)
def train(workers):
    assert (OUT/'C0_COMPLETE.json').exists();assert (RUN/'inputs/inner_splits.json').exists()
    import multiprocessing as mp
    todo=[slot for slot in range(30) if not (RUN/f'locks/final_s{slot:02d}.json').exists()]
    with mp.get_context('spawn').Pool(workers) as pool:
        for result in pool.imap_unordered(worker,todo):say('C1_PROGRESS',new_complete_scope=result[0]['slot'])
    models=[m for slot in range(30) for m in json.loads((RUN/f'locks/final_s{slot:02d}.json').read_text())['models']]
    assert len(models)==180 and sum(m['representation']!='OLD9' for m in models)==120
    save('model_index.tsv',models);save('training_selection.tsv',pd.concat([pd.read_csv(OUT/f'training_selection_s{slot:02d}.tsv',sep='\t') for slot in range(30)],ignore_index=True))
    prov=[r for slot in range(30) for r in json.loads((RUN/f'inputs/offset_provenance_s{slot:02d}.json').read_text())]
    for r in prov:
        for k in ['training_rows','validation_rows','configuration']:r[k]=json.dumps(r[k])
    save('offset_provenance.tsv',prov)
    say('C1_TRAINING_COMPLETE',new_final_AP_fits=120)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['setup','train']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    setup() if args.stage=='setup' else train(args.workers)
