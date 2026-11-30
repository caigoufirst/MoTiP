"""V1.6 isolated scientific runtime. Normal training, immutable historical assets."""
import os,sys
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
import importlib.util,json,hashlib,pickle,datetime
RUN=Path(__file__).resolve().parents[1];BASE=RUN.parent;OUT=RUN/'results'
PRIOR=BASE/'baseline_motif_perturbation_v1_5_P0_P1_20261016_140048'
PLAN=BASE/'baseline_motif_perturbation_plan_20261015'
CFG=json.loads((RUN/'protocol/C02_C03_CONFIG.json').read_text())
spec=importlib.util.spec_from_file_location('v16_audit_helpers',BASE/'baseline_A_to_B_audit_20261015/code/audit.py')
A=importlib.util.module_from_spec(spec);sys.modules[spec.name]=A;spec.loader.exec_module(A)
h,ia,np,pd=A.h,A.ia,A.np,A.pd
A.RUN=RUN;A.OUT=OUT;h.RUN=RUN;h.OUT=OUT;ia.RUN=RUN;ia.OUT=OUT
os.environ['MPLCONFIGDIR']=str(RUN/'cache/matplotlib')
BG=['T','CT'];REPS=['OLD9','MATCH9','EXT16'];Q=CFG['dose']['q'];LAM=[10.,1.,.1,.01]
OLDTYPES=CFG['representation']['old_types'];TYPES=OLDTYPES+CFG['representation']['new_types']
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def say(event,**kw):h.stamp(event,time=now(),**kw)
def js(p,obj):h.write(p,obj)
def load(p):return h.load(p)
def dump(p,obj):h.dump(p,obj)
def sha(p):return h.sha(p)
def track(p):return h.track(p)
def save(name,rows):
    df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows);p=OUT/name
    if name.endswith('.parquet'):df.to_parquet(p,index=False,compression='zstd')
    else:df.to_csv(p,sep='\t',index=False)
    return df
def state(raw,tr):
    mu=raw[tr].mean(0);sd=raw[tr].std(0);keep=[];projection=[]
    for j in range(raw.shape[1]):
        if sd[j]<=1e-12:projection.append(dict(column=j,reason='zero_training_variance',maps_to=None));continue
        duplicate=next((k for k in keep if np.array_equal(raw[tr,j],raw[tr,k])),None)
        if duplicate is not None:projection.append(dict(column=j,reason='duplicate_training_column',maps_to=duplicate))
        else:keep.append(j)
    return dict(training_rows=np.asarray(tr),keep=np.array(keep),mean=mu[keep],scale=sd[keep],penalty=np.ones(len(keep)),raw_mean=mu,raw_scale=sd,projection=projection)
def transform(raw,st):return (raw[:,st['keep']]-st['mean'])/st['scale']
def rawcoef(st,beta,ncols):
    out=np.zeros(ncols);out[st['keep']]=beta/st['scale'];return out
def raw_from_counts(counts,D,op,orders):
    den=op[:,orders];assert np.all(counts>=0) and np.array_equal(counts,np.floor(counts));assert not np.any((counts>0)&(den<=0))
    return np.column_stack([np.log1p(counts/D[:,None]),np.sqrt(np.divide(counts,den,out=np.zeros_like(counts,dtype=float),where=den>0))])
def data():
    d=ia.data();bank=load(CFG['data']['complete_combination_bank']);m=d['m']
    assert np.array_equal(bank['patients'],m['patients']) and np.array_equal(bank['sites'],m['sites'])
    keys=np.r_[m['fixed_keys'],np.array(CFG['representation']['new_exact_keys'],dtype=np.uint64)]
    ix=np.searchsorted(bank['keys'],keys);assert np.array_equal(bank['keys'][ix],keys)
    counts=bank['instances'][:,ix].toarray().astype(float);assert np.array_equal(counts[:,:9],d['n'])
    orders=(keys>>np.uint64(60)).astype(int)-4;raw=raw_from_counts(counts,m['areas'],m['opportunities'],orders)
    assert np.array_equal(raw[:,:9],d['raw'][:,:9]) and np.array_equal(raw[:,16:25],d['raw'][:,9:18])
    d.update(counts=counts,raw16=raw,keys16=keys,orders16=orders)
    return d
def old_bundle(d,slot,bg):
    s=d['scopes'][slot];tr=np.asarray(s['train']);te=np.asarray(s['test']);folder=f'r{s["repeat"]}_f{s["fold"]}' if slot<25 else f'site_f{s["fold"]}'
    if bg=='T':
        sel=h.read(h.EXT/f'selections/{folder}/T_AP.json');c=load(h.EXT/f'models/{sel["scope"]}/T/AP/candidates.pkl');proc=load(BASE/f'models/backbones/{c["backbone_scope"]}/fitted_procedure.pkl');b=load(proc['model_path']);chosen=sel['on']['candidate'];st=c['state'];beta=np.zeros(len(st['keep'])) if chosen=='OFF' else c['fits'][chosen]['model'].coef_
        result=dict(state=st,beta=beta,base_survival=c['survival']['OFF'],train_offset=c['backbone_training_logH'],validation_offset=c['backbone_validation_logH'],bone_procedure=proc,bone_path=proc['model_path'],AP_path=str(h.EXT/f'models/{sel["scope"]}/T/AP/candidates.pkl'),lambda_value=chosen)
    else:
        g=load(h.PEAK/f'folds/{folder}/backbones/CT/current_frozen.pkl');full=load(g['full_fit_path']);bone=load(full['model_path'])
        p=ia.PREVIOUS/f'results/fits/s{slot:02d}/models.pkl' if slot<25 else A.VALID/f'source/fold{s["fold"]}/model.pkl';ap=load(p)
        if slot<25:ap=ap['CT_PEAK_PLUS_AP_ON'];st=ap['feature_state'];base=ap['baseline_curves'];off=ap['baseline_training_offset']
        else:st=ap['state'];base=ap['baseline']['survival'];off=ap['baseline']['train']
        assert np.max(abs(base-full['survival'][te]))<1e-10 and np.array_equal(off,g['train'])
        result=dict(state=st,beta=ap['beta'],base_survival=base,train_offset=off,validation_offset=full['z'][te],bone_procedure=g,bone_path=full['model_path'],AP_path=str(p),lambda_value=ap['lambda_value'])
    assert np.array_equal(result['state']['training_rows'],tr)
    result.update(training_rows=tr,test_rows=te);return result
def anchor(base,eta):return h.anchor(base,eta)
def projected_survival(base,inc0,de):
    # Preserve the frozen base probabilities, but never raise an already
    # rounded/subnormal final probability to a second power.
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        logh=np.log(-np.log(base))+inc0[:,None]+de[:,None]
        out=np.exp(-np.exp(logh))
    out[base==0]=0.;out[base==1]=1.
    assert np.isfinite(out).all()
    return out
def metric(ytrain,ytest,sv):
    # Original Uno and IPCW Brier definitions. The library unnecessarily asks
    # G(ytest.time) beyond tau; administrative censoring just after tau avoids
    # unsupported tail extrapolation without changing any <=730 readout.
    risk=1-sv[:,-1];ew=h.event_weights(ytrain,ytest,730.);num,den=h.pair_matrices(ytest,risk,ew)
    assert den.sum()>0
    c=float(num.sum()/den.sum());assert abs(c-h.concordance_index_ipcw(ytrain,ytest,risk,tau=730.)[0])<1e-12
    br=np.column_stack([v[2] for v in h.secondary_rows(ytrain,ytest,sv,h.GRID)]);bs=br.mean(0)
    yc=ytest.copy();late=yc['time']>730.;yc['time'][late]=np.nextafter(730.,np.inf);yc['event'][late]=False
    assert np.allclose(bs,h.brier_score(ytrain,yc,sv,h.GRID)[1],rtol=1e-12,atol=1e-12)
    return dict(C=c,Brier_730=float(bs[-1]),IBS=float(np.trapezoid(bs,h.GRID)/(h.GRID[-1]-h.GRID[0])),library_Brier_check='equivalent_administrative_censoring_just_after_730'),ew,br
def delta_risk(r,de):
    v=100*(-np.expm1(np.log1p(-r)*np.exp(de))-r);return np.where(de==0,0,v)
def dose_states(n):
    vals={int(n-np.floor((1-q)*n)) for q in Q}
    if n<=20:vals.update(range(int(n)+1))
    return [(k,[q for q in Q if int(n-np.floor((1-q)*n))==k]) for k in sorted(vals)]
