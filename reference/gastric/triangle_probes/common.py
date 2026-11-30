"""V1.11 isolated AP-only training and frozen input experiment runtime."""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
RUN=Path(__file__).resolve().parents[1];OUT=RUN/'results';BASE=RUN.parent
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS']:os.environ[k]='1'
for k,v in {'TMPDIR':'cache/tmp','MPLCONFIGDIR':'cache/matplotlib','XDG_CACHE_HOME':'cache/xdg'}.items():
    os.environ[k]=str(RUN/v);(RUN/v).mkdir(parents=True,exist_ok=True)
import json,pickle,hashlib,datetime,atexit,math
IP=RUN/'inputs_manifest.json';INPUTS=json.loads(IP.read_text()).get('inputs',{}) if IP.exists() else {};READS=set();WRITES=set()
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).absolute();flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
        if flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            if not p.is_relative_to(RUN) and not str(p).startswith('/dev/'):raise PermissionError('Historical/out-of-run write forbidden: '+str(p))
            WRITES.add(str(p))
        elif not p.is_relative_to(RUN) and (p.is_relative_to(BASE) or str(p).startswith(('/data1/yixuandai/','/data/yixuandai/tissue_'))):READS.add(str(p))
    elif event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.symlink','os.link'):
        for p in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(p,(str,bytes,os.PathLike)):continue
            q=Path(os.fsdecode(p)).absolute()
            if event=='os.mkdir' and q.is_dir():continue
            if not q.is_relative_to(RUN):raise PermissionError('Mutation forbidden: '+str(q))
    elif event=='sqlite3.connect' and '?mode=ro&immutable=1' not in str(args[0]):raise PermissionError('Only immutable read-only SQLite allowed')
sys.addaudithook(guard)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def track(p):
    p=Path(p).resolve()
    if not p.is_relative_to(RUN) and str(p) not in INPUTS:
        st=p.stat();INPUTS[str(p)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p))
    return p
def read(p):return json.loads(track(p).read_text())
def load(p):
    with track(p).open('rb') as f:return pickle.load(f)
sys.path.insert(0,'/data1/yixuandai/contextmotifsurv_v16_tissue_targeted_three_v2_20260923/source')
import methods
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.metrics import concordance_index_ipcw,brier_score
from tissue_stage1_prediction import event_weights,secondary_rows,pair_matrices
CFG=read(RUN/'protocol/TRIANGLE_CLOSEOUT_CONFIG.json')
TRI=Path(CFG['sources']['triangle_run']);PREP=Path(CFG['sources']['triangle_prepare_run']);C23=Path(CFG['sources']['c02_c03_run'])
PILOT=Path(CFG['sources']['triangle_pilot_run']);BG=['CT','T'];REPS=['TARGET_TOTAL111','CLOSURE_FULL111'];NAMES={'CT':'CT_PEAK_PLUS_AP_ON','T':'T_EXT_AP_ON'};SLOTS=CFG['selection']['slots'];MEMBERS=Path(CFG['sources']['triangle_member_run'])
GRID=np.linspace(730/12,730,12);LAM=CFG['models']['ridge_candidates'];PAIRS=[(0,1),(0,2),(1,2)]
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)):return [clean(v) for v in x]
    if isinstance(x,Path):return str(x)
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def js(p,x):Path(p).write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def save(name,x):
    df=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x);p=OUT/name
    if p.suffix=='.parquet':df.to_parquet(p,index=False,compression='zstd')
    else:df.to_csv(p,sep='\t',index=False)
    return df
def frame(p,**kw):
    p=track(p)
    return pd.read_parquet(p,**kw) if p.suffix=='.parquet' else pd.read_csv(p,sep='\t',**kw)
def dump(p,x):
    with Path(p).open('wb') as f:pickle.dump(x,f,protocol=5)
def ah(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def rh(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def say(event,**kw):print(json.dumps(clean(dict(event=event,time=now(),**kw)),ensure_ascii=False),flush=True)
def persist():
    import fcntl
    for p in list(READS):
        if Path(p).is_file():track(p)
    with (RUN/'logs/input_manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if IP.exists():
            for path,record in json.loads(IP.read_text()).get('inputs',{}).items():INPUTS.setdefault(path,record)
        js(IP,dict(updated_at=now(),inputs=INPUTS,historical_assets_read_only=True))
        fcntl.flock(lock,fcntl.LOCK_UN)
    js(RUN/f'logs/runtime_{Path(sys.argv[0]).stem}_{os.getpid()}.json',dict(writes=sorted(WRITES),asset_count=len(INPUTS)))
atexit.register(persist)
def legacy_state(raw,tr):
    mu=raw[tr].mean(0);sd=raw[tr].std(0);keep=[];projection=[]
    for j in range(raw.shape[1]):
        if sd[j]<=1e-12:projection.append(dict(column=j,reason='zero_training_variance',maps_to=None));continue
        dup=next((k for k in keep if np.array_equal(raw[tr,j],raw[tr,k])),None)
        if dup is None:keep.append(j)
        else:projection.append(dict(column=j,reason='duplicate_training_column',maps_to=dup))
    return dict(training_rows=np.asarray(tr),keep=np.array(keep),mean=mu[keep],scale=sd[keep],penalty=np.ones(len(keep)),raw_mean=mu,raw_scale=sd,projection=projection)
def transform(raw,st):return (raw[:,st['keep']]-st['mean'])/st['scale']
def rawcoef(st,beta,n):
    v=np.zeros(n);v[st['keep']]=beta/st['scale'];return v
def anchor(base,inc):
    with np.errstate(over='ignore',under='ignore',divide='ignore',invalid='ignore'):
        ans=np.exp(-np.exp(np.log(-np.log(base))+np.asarray(inc)[:,None]))
    ans[base==0]=0;ans[base==1]=1;ans[np.asarray(inc)==0]=base[np.asarray(inc)==0]
    assert np.isfinite(ans).all();return ans
def metric(yt,yv,sv):
    risk=1-sv[:,-1];ew=event_weights(yt,yv,730.);num,den=pair_matrices(yv,risk,ew)
    assert den.sum()>0
    c=float(num.sum()/den.sum());assert abs(c-concordance_index_ipcw(yt,yv,risk,tau=730.)[0])<1e-12
    br=np.column_stack([v[2] for v in secondary_rows(yt,yv,sv,GRID)]);bs=br.mean(0)
    yc=yv.copy();late=yc['time']>730;yc['time'][late]=np.nextafter(730.,np.inf);yc['event'][late]=False
    assert np.allclose(bs,brier_score(yt,yc,sv,GRID)[1],atol=1e-12,rtol=1e-12)
    return dict(C730=c,Brier730=float(bs[-1]),IBS=float(np.trapezoid(bs,GRID)/(GRID[-1]-GRID[0]))),ew,br
def calweights(yt,yv):
    cen=CensoringDistributionEstimator().fit(yt);w=np.zeros(len(yv));case=yv['event']&(yv['time']<=730);control=yv['time']>730
    w[case]=1/cen.predict_proba(yv['time'][case]);w[control]=1/float(cen.predict_proba([730.])[0]);return w
def calibration(risk,y,w):
    z=np.log(np.clip(risk,1e-6,1-1e-6)/(1-np.clip(risk,1e-6,1-1e-6)));x=np.c_[np.ones(len(z)),z];lab=(y['event']&(y['time']<=730)).astype(float)
    def fun(b):
        eta=x@b;return float(np.sum(w*(np.logaddexp(0,eta)-lab*eta))/w.sum()),x.T@(w*(expit(eta)-lab))/w.sum()
    res=minimize(fun,[0.,1.],jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000});g=float(abs(fun(res.x)[1]).max())
    return dict(calibration_intercept=float(res.x[0]),calibration_slope=float(res.x[1]),calibration_gradient=g,calibration_status='estimable_diagnostic_only' if g<1e-6 else 'unstable_diagnostic_only',calibration_applied_to_predictions=False)
def oneSE(scores):
    scores=np.asarray(scores);means=scores.mean(1);best=max(range(len(LAM)),key=lambda j:(means[j],LAM[j]));diff=scores[best]-scores;se=diff.std(1,ddof=1)/np.sqrt(3);eligible=diff.mean(1)<=se+1e-12;chosen=max(np.flatnonzero(eligible),key=lambda j:LAM[j])
    return int(chosen),dict(best=int(best),means=means,paired_loss=diff.mean(1),paired_SE=se,eligible=eligible,chosen=int(chosen))
def bootweights(n,source,seed):
    rng=np.random.default_rng(seed);w=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
    labels,ix=np.unique(source,return_inverse=True);c=rng.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=2000).astype(float)
    return w,c[:,ix]
def weighted_ci(values,w):
    a=np.asarray(values,float);good=np.isfinite(a);den=w@good.astype(float);v=np.divide(w@np.nan_to_num(a),den,out=np.full(len(w),np.nan),where=den>0);ok=np.isfinite(v)
    if not ok.any():return (None,None),0
    return (float(np.quantile(v[ok],.025)),float(np.quantile(v[ok],.975))),int(ok.sum())
